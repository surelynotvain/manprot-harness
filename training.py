"""Training data and scores for MP-02: graded tool episodes and packs."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from rl.build_tool_sft import build_row
from rl.tasks import make_task, score_episode
from rl.tools import ToolSandbox

from common import ENGINE
from engine import SYSTEM, EpisodeIncomplete, turn
from providers import HarnessError
from sandbox import HarnessSandbox, workspace


def train_messages(messages):
    output = []
    for message in messages:
        row = {key: value for key, value in message.items() if key not in ('reasoning_details', 'tool_call_id')}
        if 'tool_calls' in row:
            row['tool_calls'] = [{k: v for k, v in call.items() if k != 'id'} for call in row['tool_calls']]
        output.append(row)
    return output


def evaluate(backend, seeds, token_cap, max_turns):
    HarnessSandbox.check_workspace_isolation(limit_processes=True)
    for seed in seeds:
        backend.torch.manual_seed(seed)
        task = make_task(seed)
        messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': task.prompt}]
        with workspace(task, interactive=True) as sandbox:
            try:
                answer, usage = turn(backend, sandbox, messages, 'off', token_cap, max_turns, lambda *_: None)
            except HarnessError as error:
                answer, usage = '', {}
                failure = str(error)
            else:
                failure = None
            reward, checks = score_episode(task, sandbox, [m['content'] for m in messages if m['role'] == 'assistant'], answer)
            yield {'task': task.task_id, 'family': task.family, 'prompt': task.prompt, 'answer': answer,
                   'reward': reward, 'checks': checks, 'failure': failure, 'usage': usage,
                   'tools': [{'name': event['name'], 'ok': event['ok']} for event in sandbox.history]}


def collect(backend, start_seed, count, destination, effort, budget, max_turns):
    if not 0 <= start_seed < start_seed + count <= 100_000:
        raise HarnessError('Choose a seed range below 100000; higher seeds are held out for evaluation.')
    ToolSandbox.check_workspace_isolation()
    destination.parent.mkdir(parents=True, exist_ok=True)
    tally = Counter()
    with destination.open('x', encoding='utf-8') as output:
        for seed in range(start_seed, start_seed + count):
            if backend is None:
                row = build_row(seed)
                row.update(source='manprot_harness_reference', provenance={'provider': 'reference', 'seed': seed,
                                                                           'reward': 1.0})
            else:
                task = make_task(seed)
                backend.reset()
                messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': task.prompt}]
                with workspace(task) as sandbox:
                    try:
                        answer, usage = turn(backend, sandbox, messages, effort, budget, max_turns,
                                             lambda _kind, _text: None)
                    except EpisodeIncomplete as error:
                        print(f'{task.task_id}: dropped ({error})', flush=True)
                        tally['dropped'] += 1
                        continue
                    reward, checks = score_episode(task, sandbox, [m['content'] for m in messages if m['role'] == 'assistant'], answer)
                if reward < 1:
                    print(f'{task.task_id}: dropped ({reward:.2f})', flush=True)
                    tally['dropped'] += 1
                    continue
                row = {'id': f'tool-sft-{task.task_id}', 'source': 'manprot_harness_openrouter', 'slice': task.family,
                       'messages': train_messages(messages), 'provenance': {
                           'provider': backend.provider, 'model': backend.model, 'seed': seed,
                           'usage': usage, 'reward': reward, 'checks': checks,
                       }}
            output.write(json.dumps(row, ensure_ascii=False) + '\n')
            output.flush()
            tally['saved'] += 1
            print(f'{row["id"]}: saved', flush=True)
    return dict(tally)


def pack(args):
    if args.out.exists():
        raise HarnessError('Choose a new directory for the training pack.')
    if not 1 <= args.val_per_mille <= 999:
        raise HarnessError('--val-per-mille must be between 1 and 999.')
    command = [sys.executable, str(ENGINE / 'scripts/pack_sft.py'), '--tokenizer',
               str(ENGINE / 'tokenizer/tokenizer.json'), '--seq-len', '4096',
               '--val-per-mille', str(args.val_per_mille), '--split-salt', 'manprot-harness-sft-v1']
    for source in args.src:
        command.extend(('--src', str(source)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as temp:
        staged = Path(temp) / 'pack'
        subprocess.run([*command, '--out', str(staged)], check=True)
        staged.rename(args.out)
