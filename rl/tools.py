"""Sandboxed 7-tool environment for MP-02 agentic RL training and interactive deployment.

Tools:
  1. web_search(query: str)
  2. web_fetch(url: str)
  3. list_dir(path: str = ".")
  4. read_file(path: str, start_line: int = 1, end_line: int = 200)
  5. write_file(path: str, content: str)
  6. edit_file(path: str, old_text: str, new_text: str)
  7. run_shell(command: str)

In RL mode (`live_web=False`), all filesystem and shell operations are strictly jailed inside an isolated
temporary workspace directory per episode (5s shell timeout, truncated output), and `web_search`/`web_fetch`
query a fast, deterministic offline web corpus so rollouts are 100% reproducible, fast, and rate-limit-free.
In interactive mode (`live_web=True`), `web_search` and `web_fetch` can query live HTTP endpoints.
"""
from __future__ import annotations

import json, os, sys, re, shutil, subprocess, tempfile, urllib.parse, urllib.request
from pathlib import Path
from portability import link, relative_path

TOOL_SPEC_TEXT = """Available tools (invoke with <|tool_call|>{"name": "...", "arguments": {...}}<|/tool_call|>):
- web_search(query: str): Search the web and return matching titles, URLs, and snippets.
- web_fetch(url: str): Fetch readable text from a URL.
- list_dir(path: str = "."): List files and subdirectories inside the workspace.
- read_file(path: str, start_line: int = 1, end_line: int = 200): Read numbered lines of a file.
- write_file(path: str, content: str): Create or overwrite a file in the workspace.
- edit_file(path: str, old_text: str, new_text: str): Replace an exact substring in a file.
- run_shell(command: str): Run a shell command in the workspace (e.g. gcc, python3, grep, ls)."""

VALID_TOOLS = {"web_search", "web_fetch", "list_dir", "read_file", "write_file", "edit_file", "run_shell"}

# Deterministic offline web corpus used during RL rollouts (expanded dynamically by rl/tasks.py per episode)
BASE_WEB_DOCS = [
    {
        "url": "https://docs.manprot.local/c11-memory",
        "title": "C11 Dynamic Memory Best Practices",
        "text": "Always check malloc/realloc return values for NULL. When resizing with realloc, store into a temporary pointer so the original pointer is not leaked on failure. Compile with gcc -std=c11 -Wall -Wextra -fsanitize=address,undefined.",
    },
    {
        "url": "https://docs.manprot.local/http-status",
        "title": "HTTP Status Codes Reference",
        "text": "200 OK, 201 Created, 204 No Content, 301 Moved Permanently, 400 Bad Request, 401 Unauthorized, 403 Forbidden, 404 Not Found, 429 Too Many Requests, 500 Internal Server Error, 503 Service Unavailable.",
    },
    {
        "url": "https://docs.manprot.local/css-grid-guide",
        "title": "Modern CSS Grid & Responsive Breakpoints",
        "text": "Use grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)) for responsive card grids without heavy media queries. Define theme colors on :root with CSS custom properties.",
    },
    {
        "url": "https://docs.manprot.local/pytorch-amp",
        "title": "PyTorch Mixed Precision & Gradient Clipping",
        "text": "Wrap forward pass in torch.autocast(device_type='cuda', dtype=torch.bfloat16). Clip gradients after backward with torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0) before optimizer.step().",
    },
]

class ToolSandbox:
    workspace_scope: str | None = None
    shell_enabled = sys.platform == "linux"

    def __init__(self, root_dir: str | Path | None = None, web_docs: list[dict] | None = None, live_web: bool = False,
                 *, limit_processes: bool = False):
        self._tmp = None
        if root_dir is None:
            self._tmp = tempfile.TemporaryDirectory(prefix="mp02_rl_ws_")
            self.root = Path(self._tmp.name).resolve()
        else:
            self.root = Path(root_dir).resolve()
            self.root.mkdir(parents=True, exist_ok=True)
        self.web_docs = list(BASE_WEB_DOCS) + list(web_docs or [])
        self.live_web = live_web
        self.limit_processes = limit_processes
        self.history: list[dict] = []

    def close(self):
        if self._tmp is not None:
            self._tmp.cleanup()
            self._tmp = None

    def _safe_path(self, rel_path: str) -> Path:
        if not rel_path or rel_path.strip() == "":
            rel_path = "."
        rel = Path(rel_path)
        if not relative_path(rel):
            raise ValueError(f"Use a relative workspace path: {rel_path}")
        p = self.root
        for component in rel.parts:
            p = p / component
            if link(p):
                raise ValueError(f"Workspace file tools do not follow symlinks: {rel_path}")
        if p != self.root and self.root not in p.parents:
            raise ValueError(f"Path escapes sandbox: {rel_path}")
        return p

    def execute(self, name: str, arguments: dict) -> tuple[bool, str]:
        """Execute a tool call inside the sandbox. Returns (ok, result_text)."""
        if name not in VALID_TOOLS:
            out = f"Error: unknown tool '{name}'. Valid tools: {sorted(VALID_TOOLS)}"
            self.history.append({"name": name, "arguments": arguments, "ok": False, "output": out})
            return False, out
        if not isinstance(arguments, dict):
            out = "Error: tool arguments must be a JSON object."
            self.history.append({"name": name, "arguments": arguments, "ok": False, "output": out})
            return False, out
        try:
            fn = getattr(self, f"_tool_{name}")
            out = fn(**arguments)
            ok = not out.startswith("Error:")
        except TypeError as e:
            ok, out = False, f"Error: invalid arguments for {name}: {e}"
        except Exception as e:
            ok, out = False, f"Error: {type(e).__name__}: {e}"
        if len(out) > 4000:
            out = out[:3950] + "\n...[truncated]"
        self.history.append({"name": name, "arguments": arguments, "ok": ok, "output": out})
        return ok, out

    def _tool_list_dir(self, path: str = ".") -> str:
        p = self._safe_path(path)
        if not p.exists():
            return f"Error: directory not found: {path}"
        if not p.is_dir():
            return f"Error: not a directory: {path}"
        entries = sorted(p.iterdir(), key=lambda entry: entry.name)
        lines = []
        for entry in entries[:100]:
            if entry.is_symlink():
                lines.append(f"{entry.name} (symlink)")
            elif entry.is_dir():
                lines.append(f"{entry.name}/")
            else:
                lines.append(f"{entry.name} ({entry.stat().st_size} B)")
        return "\n".join(lines) if lines else "(empty directory)"

    def _tool_read_file(self, path: str, start_line: int = 1, end_line: int = 200) -> str:
        p = self._safe_path(path)
        if not p.exists() or not p.is_file():
            return f"Error: file not found: {path}"
        if p.stat().st_size > 1_048_576:
            return f"Error: file exceeds 1 MiB: {path}"
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        s = max(1, int(start_line))
        e = min(len(lines), max(s, int(end_line)))
        numbered = [f"{i}: {lines[i - 1]}" for i in range(s, e + 1)]
        return "\n".join(numbered) if numbered else "(empty file)"

    def _tool_write_file(self, path: str, content: str) -> str:
        p = self._safe_path(path)
        data = content.encode("utf-8")
        if len(data) > 1_048_576 or (p.exists() and not p.is_file()):
            return "Error: choose a regular file and keep its contents under 1 MiB."
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return f"Wrote {len(data)} bytes to {p.relative_to(self.root)}"

    def _tool_edit_file(self, path: str, old_text: str, new_text: str) -> str:
        p = self._safe_path(path)
        if not p.exists() or not p.is_file():
            return f"Error: file not found: {path}"
        if p.stat().st_size > 1_048_576:
            return f"Error: file exceeds 1 MiB: {path}"
        src = p.read_text(encoding="utf-8")
        if old_text not in src:
            return f"Error: old_text not found in {path}"
        updated = src.replace(old_text, new_text, 1)
        if len(updated.encode("utf-8")) > 1_048_576:
            return f"Error: edited file exceeds 1 MiB: {path}"
        p.write_bytes(updated.encode("utf-8"))
        return f"Updated {p.relative_to(self.root)} (1 replacement)"

    _bwrap_ok: bool | None = None

    @classmethod
    def _can_bwrap(cls) -> bool:
        if cls._bwrap_ok is not None:
            return cls._bwrap_ok
        bwrap = shutil.which("bwrap")
        if not bwrap:
            cls._bwrap_ok = False
            return False
        try:
            r = subprocess.run([bwrap, "--unshare-all", "--ro-bind", "/", "/", "--", "/bin/true"], capture_output=True, timeout=3)
            cls._bwrap_ok = (r.returncode == 0)
        except Exception:
            cls._bwrap_ok = False
        return cls._bwrap_ok

    @classmethod
    def check_workspace_isolation(cls, **kwargs) -> None:
        sandbox = cls(**kwargs)
        try:
            result = sandbox.run_workspace_command(["/bin/true"])
        finally:
            sandbox.close()
        if result.returncode:
            raise RuntimeError(f"Workspace isolation failed: {result.stderr.strip()}")

    def run_workspace_command(self, argv: list[str]) -> subprocess.CompletedProcess:
        """Use the same isolated executor for policy actions and task verification."""
        if not self.shell_enabled:
            return subprocess.CompletedProcess(argv, 125, "", "Shell execution is disabled on this system.")
        prlimit = shutil.which("prlimit")
        bwrap = shutil.which("bwrap")
        if not bwrap or not prlimit or not self._can_bwrap():
            return subprocess.CompletedProcess(argv, 125, "", "Workspace isolation is unavailable.")
        command = [
            bwrap, "--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL",
            "--clearenv", "--setenv", "PATH", "/usr/local/bin:/usr/bin:/bin",
            "--setenv", "HOME", "/workspace", "--setenv", "TMPDIR", "/tmp",
            "--setenv", "LC_ALL", "C.UTF-8", "--ro-bind", "/usr", "/usr",
        ]
        for directory in ("/bin", "/sbin", "/lib", "/lib64"):
            if Path(directory).is_symlink():
                command += ["--symlink", os.readlink(directory), directory]
            elif Path(directory).is_dir():
                command += ["--ro-bind", directory, directory]
        if Path("/etc/alternatives/ld").exists():
            command += ["--ro-bind", "/etc/alternatives", "/etc/alternatives"]
        limits = [prlimit, "--cpu=4:4", "--fsize=1048576:1048576", "--nofile=64:64", "--core=0"]
        if not self.limit_processes:
            limits.append("--as=536870912:536870912")
        command += [
            "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
            "--bind", str(self.root), "/workspace", "--chdir", "/workspace", "--",
            *limits, "--", *argv,
        ]
        if self.limit_processes:
            systemd_run = shutil.which("systemd-run")
            if not systemd_run:
                return subprocess.CompletedProcess(argv, 125, "", "The workspace requires systemd-run resource limits.")
            command[1:1] = ["--unshare-user", "--disable-userns"]
            # A desktop app may own the isolated command. Keep its separate resource
            # limits while tying its lifetime to that instance's systemd scope.
            owner = []
            if self.workspace_scope:
                scope = self.workspace_scope.replace("\\", "\\\\")
                owner = ["--slice-inherit", "-p", f"BindsTo={scope}", "-p", f"After={scope}"]
            command = [
                systemd_run, "--user", "--pipe", "--wait", "--collect", "--quiet", *owner,
                "-p", "TasksMax=24", "-p", "MemoryMax=1G", "-p", "MemorySwapMax=0", "-p", "RuntimeMaxSec=5",
                "-p", "TimeoutStopSec=1", "-p", "NoNewPrivileges=yes", "--", *command,
            ]
            # A waiting systemd-run client would otherwise keep the owner scope alive.
            if owner and (setpriv := shutil.which("setpriv")):
                command = [setpriv, "--pdeathsig=KILL", "--", *command]
        with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
            try:
                result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                        timeout=8 if self.limit_processes else 5)
            except subprocess.TimeoutExpired:
                return subprocess.CompletedProcess(argv, 124, "", "Command timed out after 5s.")
            stdout.seek(0)
            stderr.seek(0)
            return subprocess.CompletedProcess(
                argv, result.returncode, stdout.read(4000).decode(errors="replace"),
                stderr.read(4000).decode(errors="replace"),
            )

    def _tool_run_shell(self, command: str) -> str:
        r = self.run_workspace_command(["/bin/bash", "--noprofile", "--norc", "-c", command])
        out = f"{'Error: ' if r.returncode else ''}exit_code={r.returncode}\n"
        if r.stdout:
            out += f"stdout:\n{r.stdout}"
        if r.stderr:
            out += f"\nstderr:\n{r.stderr}"
        return out.strip()

    def _tool_web_search(self, query: str) -> str:
        if self.live_web:
            try:
                q = urllib.parse.quote_plus(query)
                req = urllib.request.Request(f"https://html.duckduckgo.com/html/?q={q}", headers={"User-Agent": "MP-02-Agent/1.0"})
                html = urllib.request.urlopen(req, timeout=8).read().decode("utf-8", errors="ignore")
                links = re.findall(r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', html)
                res = []
                for href, title in links[:5]:
                    clean_t = re.sub(r"<[^>]+>", "", title).strip()
                    res.append({"title": clean_t, "url": href})
                if res:
                    return json.dumps(res, ensure_ascii=False, indent=2)
            except Exception as e:
                return f"Error: live web_search failed: {e}"
        q_words = set(re.findall(r"[a-z0-9]+", query.lower()))
        scored = []
        for doc in self.web_docs:
            blob = (doc["title"] + " " + doc["text"]).lower()
            words = set(re.findall(r"[a-z0-9]+", blob))
            overlap = len(q_words & words)
            if overlap > 0:
                scored.append((overlap, doc))
        scored.sort(key=lambda x: -x[0])
        if not scored:
            return "No results found."
        results = [{"title": d["title"], "url": d["url"], "snippet": d["text"][:220]} for _, d in scored[:4]]
        return json.dumps(results, ensure_ascii=False, indent=2)

    def _tool_web_fetch(self, url: str) -> str:
        for doc in self.web_docs:
            if doc["url"] == url:
                return f"Title: {doc['title']}\n\n{doc['text']}"
        if self.live_web and url.startswith(("http://", "https://")):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "MP-02-Agent/1.0"})
                raw = urllib.request.urlopen(req, timeout=8).read().decode("utf-8", errors="ignore")
                text = re.sub(r"<script.*?</script>|<style.*?</style>", " ", raw, flags=re.S | re.I)
                text = re.sub(r"<[^>]+>", " ", text)
                text = re.sub(r"\s+", " ", text).strip()
                return text[:3500]
            except Exception as e:
                return f"Error: web_fetch failed: {e}"
        return f"Error: URL not found in offline corpus: {url}"
