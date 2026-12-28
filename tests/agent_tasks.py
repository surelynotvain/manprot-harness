"""Small workspace tasks for Agent mode, run with the real model and checked by running the result.

  python -B tests/agent_tasks.py --samples 3            # the set used while tuning prompts
  python -B tests/agent_tasks.py --samples 3 --held-out # never tune on these
  … --app DIRECTORY compares another copy of the harness, --show prints each transcript.

Every task gets its own temporary workspace. No saved chat is read or written, and web access is off.
"""
import argparse
import collections
import json
from pathlib import Path
import re
import sys
import tempfile
import time

parser = argparse.ArgumentParser()
parser.add_argument('--samples', type=int, default=3)
parser.add_argument('--held-out', action='store_true')
parser.add_argument('--only', default='')
parser.add_argument('--device', choices=('auto', 'gpu', 'cpu'), default='auto')
parser.add_argument('--app', type=Path, default=Path(__file__).resolve().parents[1])
parser.add_argument('--show', action='store_true')
args = parser.parse_args()

sys.path.insert(0, str(args.app))
import chat_core                                        # noqa: E402
from providers import HarnessError, LocalModel          # noqa: E402
from engine import interactive_turn                     # noqa: E402
try:
    from sandbox import workspace                       # noqa: E402
except ImportError:                                     # a copy of the harness from before the split
    from engine import workspace                        # noqa: E402

from harness import DEFAULT_RELEASE as RELEASE


def prints(command, expected):
    """The command succeeds and its output is exactly this, ignoring trailing space."""
    def check(run, root, answer):
        code, out = run(command)
        return code == 0 and [line.rstrip() for line in out.strip().splitlines()] == expected.splitlines()
    return check


def says(pattern):
    return lambda run, root, answer: bool(re.search(pattern, answer, re.I))


def file_has(name, *patterns, lacks=()):
    def check(run, root, answer):
        path = root / name
        text = path.read_text() if path.is_file() else ''
        return bool(text) and all(re.search(p, text, re.M) for p in patterns) and not any(re.search(p, text, re.M) for p in lacks)
    return check


TUNE = [
    ('hello', 'Create hello.py that prints Hello, Manprot! and run it.', {}, prints('python3 hello.py', 'Hello, Manprot!')),
    ('fizzbuzz', 'Write fizzbuzz.py that prints FizzBuzz for the numbers 1 to 15, one per line.', {},
     prints('python3 fizzbuzz.py', '1\n2\nFizz\n4\nBuzz\nFizz\n7\n8\nFizz\nBuzz\n11\nFizz\n13\n14\nFizzBuzz')),
    ('primes-c', 'Write primes.c, a C program that prints all prime numbers below 30, one per line. Compile it with gcc and run it.', {},
     prints('gcc primes.c -o check_primes -lm && ./check_primes', '2\n3\n5\n7\n11\n13\n17\n19\n23\n29')),
    ('fix-add', 'The test in test_add.py fails. Fix add.py so that python3 test_add.py passes.',
     {'add.py': 'def add(a, b):\n    return a - b\n', 'test_add.py': 'from add import add\nassert add(2, 3) == 5\nprint("ok")\n'},
     prints('python3 test_add.py', 'ok')),
    ('port', 'Change the port in config.json from 8000 to 9000.', {'config.json': '{\n  "host": "localhost",\n  "port": 8000\n}\n'},
     file_has('config.json', r'"port": 9000', r'"host": "localhost"', lacks=['8000'])),
    ('total', 'What total does report.txt give?', {'report.txt': 'Sales report\nNorth: 120\nSouth: 341\nTotal: 461\n'}, says(r'\b461\b')),
    ('syntax', 'app.py does not start. Find the error, fix it and run it.', {'app.py': 'def main()\n    print("started")\n\nmain()\n'},
     prints('python3 app.py', 'started')),
    ('words', 'Write count.py that prints the number of words in input.txt.', {'input.txt': 'one two three\nfour five\nsix seven\n'},
     lambda run, root, answer: run('python3 count.py')[0] == 0 and '7' in re.findall(r'\d+', run('python3 count.py')[1])),
    ('list', 'Create shopping.md with a bullet list of three fruits.', {}, lambda run, root, answer:
     (root / 'shopping.md').is_file() and len(re.findall(r'^\s*[-*] \w+', (root / 'shopping.md').read_text(), re.M)) == 3),
    ('lines', 'How many lines does log.txt have?', {'log.txt': ''.join(f'event {i}\n' for i in range(37))}, says(r'\b37\b')),
]
HELD_OUT = [
    ('square', 'Create square.py that prints the squares of 1 to 5, one per line, and run it.', {}, prints('python3 square.py', '1\n4\n9\n16\n25')),
    ('sum-c', 'Write sum.c, a C program that prints the sum of the numbers from 1 to 100. Compile it and run it.', {},
     lambda run, root, answer: run('gcc sum.c -o check_sum -lm')[0] == 0 and '5050' in run('./check_sum')[1]),
    ('fix-max', 'python3 test_largest.py fails. Fix largest.py so the test passes.',
     {'largest.py': 'def largest(values):\n    best = 0\n    for v in values:\n        if v < best:\n            best = v\n    return best\n',
      'test_largest.py': 'from largest import largest\nassert largest([3, 9, 4]) == 9\nprint("passed")\n'},
     prints('python3 test_largest.py', 'passed')),
    ('color', 'In settings.ini, change the color from red to blue.', {'settings.ini': '[theme]\ncolor = red\nsize = 12\n'},
     file_has('settings.ini', r'^color = blue$', r'^size = 12$', lacks=['red'])),
    ('capital', 'Read notes.txt and tell me when the meeting is.', {'notes.txt': 'Notes\nThe meeting is on Thursday at 14:30.\nBring the slides.\n'},
     says(r'thursday')),
    ('missing-semicolon', 'main.c does not compile. Fix it, then compile and run it.',
     {'main.c': '#include <stdio.h>\n\nint main(void) {\n    printf("ready\\n")\n    return 0;\n}\n'},
     prints('gcc main.c -o check_main && ./check_main', 'ready')),
    ('evens', 'Write evens.py that prints the even numbers from 2 to 10, one per line.', {}, prints('python3 evens.py', '2\n4\n6\n8\n10')),
    ('csv', 'Write total.py that adds up the numbers in the amount column of data.csv and prints the total.',
     {'data.csv': 'name,amount\na,10\nb,25\nc,7\n'},
     lambda run, root, answer: run('python3 total.py')[0] == 0 and bool(re.search(r'\b42(\.0)?\b', run('python3 total.py')[1]))),
    ('todo', 'Create todo.txt with the lines: buy milk, call Anna, water plants. One per line.', {},
     lambda run, root, answer: (root / 'todo.txt').is_file()
     and [line.strip(' -*').lower() for line in (root / 'todo.txt').read_text().strip().splitlines()] == ['buy milk', 'call anna', 'water plants']),
    ('greet', 'Add a function goodbye(name) to greet.py that returns "Goodbye, " followed by the name. Keep hello as it is.',
     {'greet.py': 'def hello(name):\n    return "Hello, " + name\n'},
     prints('python3 -c "from greet import *; print(hello(\'A\')); print(goodbye(\'B\'))"', 'Hello, A\nGoodbye, B')),
]

tasks = [task for task in (HELD_OUT if args.held_out else TUNE) if not args.only or task[0] in args.only.split(',')]
model = LocalModel(RELEASE, device=args.device, tuned=True)
turns = getattr(chat_core, 'AGENT_TURNS', 8)
total, started = collections.Counter(), time.monotonic()
for name, prompt, files, check in tasks:
    results = []
    for sample in range(args.samples):
        model.torch.manual_seed(1000 + sample)
        events = []
        messages = [{'role': 'system', 'content': chat_core.system_prompt('agent')}, {'role': 'user', 'content': prompt}]
        with tempfile.TemporaryDirectory(dir='/var/tmp') as folder, workspace(interactive=True, root=folder, seed=False) as sandbox:
            for path, text in files.items():
                (sandbox.root / path).write_text(text)
            sandbox.verify_writes = True
            failure = answer = ''
            try:
                answer, _ = interactive_turn(model, sandbox, messages, 'off', 1500, turns, lambda *event: events.append(event))
            except HarnessError as error:
                failure = str(error)

            def run(command):
                done = sandbox.run_workspace_command(['/bin/bash', '--noprofile', '--norc', '-c', command])
                return done.returncode, done.stdout

            passed = bool(check(run, sandbox.root, answer))
        # A turn that ends in an error is dropped from the chat, whatever is left in the folder.
        results.append('pass' if passed and not failure else 'lost' if passed else 'error' if failure else 'wrong')
        total[results[-1]] += 1
        if args.show:
            print(f'\n===== {name} #{sample}: {results[-1]}  {failure}')
            for kind, text in events:
                if kind in ('tool', 'observation', 'status'):
                    print(f'  {kind}: {text[:500]!r}')
            print(f'  answer: {answer[:400]!r}')
    print(f'{name:<18} {" ".join(results)}', flush=True)
count = sum(total.values())
print(json.dumps({'passed': total['pass'], 'of': count, **total, 'seconds': round(time.monotonic() - started)}))
