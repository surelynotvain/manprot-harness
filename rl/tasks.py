"""Programmatic verifiable agentic tool-use tasks and dense reward scoring for MP-02 GRPO RL.

Every task creates a real temporary workspace (files, planted bugs, or offline web pages) and verifies
completion objectively using compilers (gcc), Python execution, file assertions, or exact extracted facts.
Train vs held-out eval split is strictly separated by seed range (train: 0..99999, eval: 100000..100199).
"""
from __future__ import annotations

import ast, dataclasses, random
from typing import Callable

from rl.tools import ToolSandbox


@dataclasses.dataclass
class AgentTask:
    task_id: str
    family: str
    effort: str
    prompt: str
    files: dict[str, str]
    web_docs: list[dict]
    verifier: Callable[[ToolSandbox, str], tuple[float, dict]]
    reference_calls: list[dict]
    reference_answer: str


def call(name: str, **arguments) -> dict:
    return {"name": name, "arguments": arguments}


def make_task(seed: int) -> AgentTask:
    rng = random.Random(seed)
    family = rng.choice(["inspect_files", "write_c", "fix_c_bug", "fix_py_bug", "build_html", "web_research"])

    if family == "inspect_files":
        port = rng.randint(4000, 9999)
        code = f"MP-{rng.randint(100, 999)}"
        sub = rng.choice(["config", "src/settings", "deploy/env"])
        fname = rng.choice(["service.ini", "app.conf", "server.toml"])
        files = {
            "README.md": "Project layout: check subdirectories for service settings.",
            f"{sub}/{fname}": f"host = 127.0.0.1\nport = {port}\nbuild_tag = {code}\nworkers = 4\n",
            "notes/todo.txt": "Remember to keep tests green.\n",
        }
        prompt = "Look around the workspace files and report the exact settings in the format 'port=<port> build_tag=<tag>'."

        def verify(sb: ToolSandbox, final_answer: str):
            used_read = any(h["name"] in ("list_dir", "read_file", "run_shell") and h["ok"] for h in sb.history)
            hit_port = f"port={port}" in final_answer.split()
            hit_code = f"build_tag={code}" in final_answer.split()
            score = (0.2 if used_read else 0.0) + (0.4 if hit_port else 0.0) + (0.4 if hit_code else 0.0)
            return score, {"used_read": used_read, "hit_port": hit_port, "hit_code": hit_code}

        return AgentTask(f"inspect-{seed}", family, "low", prompt, files, [], verify, [
            call("list_dir", path="."), call("list_dir", path=sub.split("/")[0]),
            call("read_file", path=f"{sub}/{fname}"),
        ], f"port={port} build_tag={code}")

    if family == "write_c":
        a, b = rng.randint(10, 90), rng.randint(10, 90)
        op_kind = rng.choice(["sum_range", "factorial", "gcd"])
        if op_kind == "sum_range":
            n = rng.randint(10, 50)
            expected = str(n * (n + 1) // 2)
            spec = f"reads no input and prints the sum of integers from 1 to {n} followed by a newline"
            body = f"int result = 0; for (int i = 1; i <= {n}; ++i) result += i;"
        elif op_kind == "factorial":
            n = rng.randint(5, 10)
            f = 1
            for i in range(2, n + 1): f *= i
            expected = str(f)
            spec = f"prints {n}! (factorial of {n}) followed by a newline"
            body = f"int result = 1; for (int i = 2; i <= {n}; ++i) result *= i;"
        else:
            import math
            expected = str(math.gcd(a * 6, b * 6))
            spec = f"prints the greatest common divisor (GCD) of {a * 6} and {b * 6} followed by a newline"
            body = f"int result = {a * 6}, b = {b * 6}; while (b) {{ int r = result % b; result = b; b = r; }}"

        prompt = f"Create a C11 program `sol.c` that {spec}. Compile it with `gcc -std=c11 -Wall -Wextra sol.c -o sol`, run `./sol` to verify it, and report the output."

        def verify(sb: ToolSandbox, final_answer: str):
            c_file = sb._safe_path("sol.c")
            if not c_file.exists():
                return 0.0, {"file_exists": False}
            comp = sb.run_workspace_command(["gcc", "-std=c11", "-Wall", "-Wextra", "sol.c", "-o", "sol_verify"])
            if comp.returncode != 0:
                return 0.15, {"file_exists": True, "compiled": False}
            run = sb.run_workspace_command(["./sol_verify"])
            passed = run.returncode == 0 and run.stdout.strip() == expected
            ran_shell = any(h["name"] == "run_shell" and h["ok"] for h in sb.history)
            score = (0.3 if comp.returncode == 0 else 0.0) + (0.5 if passed else 0.0) + (0.2 if ran_shell and expected in final_answer else 0.0)
            return score, {"compiled": True, "passed": passed, "got": run.stdout.strip(), "expected": expected}

        source = f'#include <stdio.h>\n\nint main(void) {{\n    {body}\n    printf("%d\\n", result);\n    return 0;\n}}\n'
        return AgentTask(f"writec-{seed}", family, "medium", prompt, {}, [], verify, [
            call("write_file", path="sol.c", content=source),
            call("run_shell", command="gcc -std=c11 -Wall -Wextra sol.c -o sol && ./sol"),
        ], f"The program compiled successfully and printed `{expected}`.")

    if family == "fix_c_bug":
        k = rng.randint(3, 12)
        buggy_c = (
            "#include <stdio.h>\n"
            "int sum_squares(int n) {\n"
            "    int total = 0;\n"
            "    for (int i = 1; i < n; i++) { /* BUG: off-by-one, should include n */\n"
            "        total += i * i;\n"
            "    }\n"
            "    return total;\n"
            "}\n"
            "int main(void) {\n"
            f"    printf(\"%d\\n\", sum_squares({k}));\n"
            "    return 0;\n"
            "}\n"
        )
        expected = str(sum(i * i for i in range(1, k + 1)))
        prompt = "Inspect `math_util.c`, fix the bug so `sum_squares(n)` sums `1^2 + 2^2 + ... + n^2` inclusive, compile and run it, and report the corrected output."

        def verify(sb: ToolSandbox, final_answer: str):
            c_file = sb._safe_path("math_util.c")
            if not c_file.exists():
                return 0.0, {"file_exists": False}
            comp = sb.run_workspace_command(["gcc", "-std=c11", "math_util.c", "-o", "mu_v"])
            if comp.returncode != 0:
                return 0.1, {"compiled": False}
            run = sb.run_workspace_command(["./mu_v"])
            passed = run.returncode == 0 and run.stdout.strip() == expected
            score = (0.75 if passed else 0.1) + (0.25 if passed and expected in final_answer else 0.0)
            return score, {"passed": passed, "got": run.stdout.strip(), "expected": expected}

        return AgentTask(f"fixc-{seed}", family, "medium", prompt, {"math_util.c": buggy_c}, [], verify, [
            call("read_file", path="math_util.c"),
            call("edit_file", path="math_util.c",
                 old_text="i < n; i++) { /* BUG: off-by-one, should include n */",
                 new_text="i <= n; i++) {"),
            call("run_shell", command="gcc -std=c11 -Wall -Wextra math_util.c -o math_util && ./math_util"),
        ], f"The loop now includes n. The corrected program printed `{expected}`.")

    if family == "fix_py_bug":
        nums = [rng.randint(1, 30) for _ in range(6)]
        expected = str(sum(x for x in nums if x % 2 == 0))
        buggy_py = (
            "def sum_evens(xs):\n"
            "    return sum(x for x in xs if x % 2 == 1)  # BUG: sums odds instead of evens\n\n"
            "if __name__ == '__main__':\n"
            f"    print(sum_evens({nums!r}))\n"
        )
        prompt = "Read `stats.py`, fix `sum_evens` so it returns the sum of even numbers, run `python3 stats.py` to verify, and report the output."

        def verify(sb: ToolSandbox, final_answer: str):
            py_file = sb._safe_path("stats.py")
            if not py_file.exists():
                return 0.0, {"file_exists": False}
            try:
                ast.parse(py_file.read_text(encoding="utf-8"))
            except SyntaxError:
                return 0.05, {"syntax_ok": False}
            run = sb.run_workspace_command(["python3", "stats.py"])
            passed = run.returncode == 0 and run.stdout.strip() == expected
            score = (0.75 if passed else 0.1) + (0.25 if passed and expected in final_answer else 0.0)
            return score, {"passed": passed, "got": run.stdout.strip(), "expected": expected}

        return AgentTask(f"fixpy-{seed}", family, "low", prompt, {"stats.py": buggy_py}, [], verify, [
            call("read_file", path="stats.py"),
            call("edit_file", path="stats.py", old_text="x % 2 == 1)  # BUG: sums odds instead of evens",
                 new_text="x % 2 == 0)"),
            call("run_shell", command="python3 stats.py"),
        ], f"`sum_evens` now selects even numbers. The script printed `{expected}`.")

    if family == "build_html":
        title = rng.choice(["Focus Timer", "Unit Converter", "Task Board", "Color Picker", "Budget Tracker"])
        accent = rng.choice(["#2563eb", "#10b981", "#f59e0b", "#8b5cf6"])
        prompt = f"Create a complete, self-contained responsive webpage `index.html` titled '{title}' with embedded `<style>` using accent color `{accent}`, a heading `<h1>{title}</h1>`, and an interactive `<script>` with a working `<button>`."

        def verify(sb: ToolSandbox, final_answer: str):
            p = sb._safe_path("index.html")
            if not p.exists():
                return 0.0, {"exists": False}
            html = p.read_text(encoding="utf-8", errors="ignore")
            checks = {
                "doctype": "<!doctype html" in html.lower() or "<html" in html.lower(),
                "style": "<style" in html.lower() and "</style>" in html.lower(),
                "script": "<script" in html.lower() and "</script>" in html.lower(),
                "title": title.lower() in html.lower(),
                "accent": accent.lower() in html.lower(),
                "button": "<button" in html.lower(),
            }
            score = sum(checks.values()) / len(checks)
            return score, checks

        html = f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
body {{ font: 1rem system-ui; max-width: 32rem; margin: 3rem auto; padding: 1rem; }}
button {{ border: 0; padding: .75rem 1rem; background: {accent}; color: #101010; }}
</style>
<main>
  <h1>{title}</h1>
  <button type="button" aria-expanded="false" aria-controls="details">Show details</button>
  <p id="details" hidden>{title} is ready.</p>
</main>
<script>
const button = document.querySelector("button");
const details = document.querySelector("#details");
button.addEventListener("click", () => {{
  details.hidden = !details.hidden;
  button.textContent = details.hidden ? "Show details" : "Hide details";
  button.setAttribute("aria-expanded", String(!details.hidden));
}});
</script>
</html>
"""
        return AgentTask(f"html-{seed}", family, "low", prompt, {}, [], verify, [
            call("write_file", path="index.html", content=html),
        ], f"Created `index.html` for {title}. The button shows and hides the details.")

    # web_research
    topic_id = rng.randint(100, 999)
    codename = rng.choice(["Nebula", "Kestrel", "Boreal", "Solstice", "Vanguard"]) + f"-{topic_id}"
    metric_val = f"{rng.randint(12, 95)}.{rng.randint(1, 9)}%"
    url = f"https://research.manprot.local/reports/{codename.lower()}"
    web_docs = [{
        "url": url,
        "title": f"Release Benchmark Report for {codename}",
        "text": f"The {codename} release achieved an accuracy of {metric_val} with 4096 context and Apache-2.0 weights. Primary contact: ops@manprot.local.",
    }]
    prompt = f"Use `web_search` and `web_fetch` to look up the release benchmark report for `{codename}`, save a short summary containing its accuracy and license to `summary.md`, and report the accuracy."

    def verify(sb: ToolSandbox, final_answer: str):
        used_web = (
            any(h["name"] == "web_search" and h["ok"] and url in h["output"] for h in sb.history)
            and any(h["name"] == "web_fetch" and h["ok"] and h["arguments"].get("url") == url for h in sb.history)
        )
        p = sb._safe_path("summary.md")
        report = p.read_text(encoding="utf-8", errors="ignore") if p.is_file() else ""
        file_ok = metric_val in report and "Apache-2.0" in report and url in report
        ans_ok = metric_val in final_answer
        score = (0.25 if used_web else 0.0) + (0.45 if file_ok else 0.0) + (0.30 if ans_ok else 0.0)
        return score, {"used_web": used_web, "file_ok": file_ok, "ans_ok": ans_ok}

    return AgentTask(f"web-{seed}", family, "low", prompt, {}, web_docs, verify, [
        call("web_search", query=f"{codename} release benchmark"),
        call("web_fetch", url=url),
        call("write_file", path="summary.md", content=f"# {codename}\n\nAccuracy: {metric_val}\nLicense: Apache-2.0\nSource: {url}\n"),
    ], f"The report records {metric_val} accuracy. I saved the summary to `summary.md`.")


def score_episode(task: AgentTask, sb: ToolSandbox, raw_turns: list[str], final_answer: str) -> tuple[float, dict]:
    """Combine objective task verification (75%) + clean tool-use format discipline (25%)."""
    try:
        task_score, info = task.verifier(sb, final_answer)
    except (OSError, ValueError) as error:
        return 0.0, {"verification_error": str(error)}
    # Format & discipline bonus
    invalid_calls = sum(1 for h in sb.history if not h["ok"])
    used_any_tool = len(sb.history) > 0
    # Penalize hallucinated <|tool|> blocks inside assistant output
    hallucinated_tool_resp = any("<|tool|>" in t for t in raw_turns)
    fmt = 0.0
    if used_any_tool:
        fmt += 0.15
    if invalid_calls == 0 and used_any_tool:
        fmt += 0.10
    if hallucinated_tool_resp:
        fmt -= 0.25
    total = max(0.0, min(1.0, 0.75 * task_score + fmt))
    return total, {"task_score": round(task_score, 3), "format_bonus": round(fmt, 3), "n_calls": len(sb.history), "invalid_calls": invalid_calls, **info}
