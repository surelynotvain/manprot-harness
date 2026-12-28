"""Export executed tool trajectories from the MP-02 training task generators."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rl.tasks import make_task, score_episode
from rl.tools import TOOL_SPEC_TEXT, ToolSandbox


REASONING = {
    "list_dir": "Inspect the directory to locate the workspace files.",
    "read_file": "Read the file before using or changing its contents.",
    "write_file": "Save the requested artifact in the workspace.",
    "edit_file": "Apply the specific change to the source file.",
    "run_shell": "Run the workspace command and check the actual output.",
    "web_search": "Find a source for the requested facts.",
    "web_fetch": "Read the source before writing the report.",
}


def build_row(seed: int) -> dict:
    task = make_task(seed)
    sandbox = ToolSandbox(web_docs=task.web_docs)
    effort = "off" if seed % 4 == 0 else task.effort
    messages = [
        {"role": "system", "content": TOOL_SPEC_TEXT},
        {"role": "user", "content": task.prompt},
    ]
    try:
        for path, content in task.files.items():
            sandbox._tool_write_file(path, content)
        for action in task.reference_calls:
            name = action["name"]
            ok, result = sandbox.execute(name, action["arguments"])
            if not ok:
                raise RuntimeError(f"{task.task_id}: {name} failed: {result}")
            messages.extend([
                {"role": "assistant", "content": "", "effort": effort,
                 "reasoning": REASONING[name] if effort != "off" else "", "tool_calls": [action]},
                {"role": "tool", "content": result},
            ])
        reward, details = score_episode(task, sandbox, [], task.reference_answer)
        if reward != 1.0:
            raise RuntimeError(f"{task.task_id}: reward={reward} {details}")
        messages.append({
            "role": "assistant", "content": task.reference_answer, "effort": effort,
            "reasoning": "The tool results provide the evidence needed to answer the request."
            if effort != "off" else "",
        })
    finally:
        sandbox.close()
    return {"id": f"tool-sft-{task.task_id}", "slice": task.family, "messages": messages}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=600)
    args = parser.parse_args()
    if not 1 <= args.count <= 10000:
        parser.error("--count must be between 1 and 10000")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    counts = Counter()
    with gzip.open(tmp, "wt", encoding="utf-8") as output:
        for seed in range(20000, 20000 + args.count):
            row = build_row(seed)
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            counts[row["slice"]] += 1
    tmp.replace(args.out)
    print(json.dumps({"rows": sum(counts.values()), "families": counts}))


if __name__ == "__main__":
    main()
