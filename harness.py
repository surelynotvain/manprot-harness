#!/usr/bin/env python3
"""Manprot Harness for sandboxed coding and MP-02 tool training data."""

from __future__ import annotations

import argparse
from getpass import getpass
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MODES

import console
from providers import HarnessError, LocalModel, PROVIDERS, Teacher, key_from_environment
import training

import model_store

DEFAULT_RELEASE = model_store.MODELS / model_store.DEFAULT


def connect(provider, model):
    """A provider's model that writes training examples."""
    if not model:
        raise HarnessError('Supply the provider model ID.')
    key = key_from_environment(provider)
    if not key:
        if not sys.stdin.isatty():
            raise HarnessError(f'Set {PROVIDERS[provider][1]} before starting a noninteractive run.')
        key = getpass(f'{provider} API key: ').strip()
    if not key:
        raise HarnessError('No API key was entered.')
    return Teacher(provider, model, key, distill=True)


def open_desktop():
    """Replace this process with the desktop app."""
    gui = os.environ.get('MANPROT_QT_PYTHON', sys.executable)
    command = [gui, '-B', str(Path(__file__).with_name('desktop.py')), sys.executable, *sys.argv[2:]]
    # Plasma identifies the application from its escaped desktop ID. A scope
    # keeps the caller's environment and PID, including when started by hand.
    runner = shutil.which('systemd-run')
    if (runner and sys.platform == 'linux' and os.environ.get('XDG_RUNTIME_DIR')
            and (Path(os.environ['XDG_RUNTIME_DIR']) / 'systemd/private').is_socket()):
        app = r'app-manprot\x2dharness'
        scope = f'{app}-{uuid.uuid4().hex}.scope'
        os.environ['MANPROT_HARNESS_SCOPE'] = scope
        command = [runner, '--user', '--scope', '--collect', '--quiet', '--expand-environment=no',
                   '--description=Manprot Harness', f'--slice={app}.slice', f'--unit={scope}', '--', *command]
    if sys.platform == 'win32':
        raise SystemExit(subprocess.call(command))
    os.execv(command[0], command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    # What a chat can be started with, in the app and in the line mode.
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument('--release', type=Path, help='Model export directory or local inference.pt.')
    shared.add_argument('--device', choices=('auto', 'gpu', 'cpu'), default='auto',
                        help='auto measures the GPU and the CPU once and uses the faster.')
    shared.add_argument('--import', dest='import_file', type=Path, action='append', default=[])
    shared.add_argument('--effort', choices=MODES, default='off')
    shared.add_argument('--max-tokens', type=int, help='Cap each generation. Omit for the model limit.')
    shared.add_argument('--memory', choices=('off', '1', 'all'), default='1')
    shared.add_argument('--web', action=argparse.BooleanOptionalAction, default=True)
    shared.add_argument('--max-turns', type=int, default=8)
    shared.add_argument('-c', '--continue', dest='cont', action='store_true', help='Resume the most recent session.')

    site = commands.add_parser('desktop', aliases=['web'], parents=[shared],
                               help='Open the desktop app (web for the optional browser UI)')
    site.add_argument('--pipe', action='store_true', help=argparse.SUPPRESS)
    site.add_argument('--port', type=int, default=8420)
    site.add_argument('--browser', action=argparse.BooleanOptionalAction, default=True, help='Open the page at start.')
    site.set_defaults(generation='live')
    lines = commands.add_parser('chat', parents=[shared], help='Chat as plain lines, for scripts and pipes')
    lines.add_argument('--generation', choices=('live', 'final'), default='live')
    lines.add_argument('--resume', nargs='?', const='', metavar='ID',
                       help='Resume a saved session by id or list number; without one, choose from a list.')
    lines.add_argument('--plain', action='store_true', help=argparse.SUPPRESS)      # the only mode now; old scripts pass it
    lines.set_defaults(tuned=True)
    teacher = commands.add_parser('collect', help='Export graded, executed coding examples')
    teacher.add_argument('--provider', choices=('reference', 'openrouter'), default='reference')
    teacher.add_argument('--model')
    teacher.add_argument('--count', type=int, required=True)
    teacher.add_argument('--start-seed', type=int, default=40000)
    teacher.add_argument('--out', type=Path, required=True)
    teacher.add_argument('--effort', choices=MODES, default='off')
    teacher.add_argument('--max-tokens', type=int, default=1024)
    teacher.add_argument('--max-turns', type=int, default=8)
    verify = commands.add_parser('verify', help='Score held-out coding and tool tasks for a local checkpoint')
    verify.add_argument('--release', required=True, type=Path)
    verify.add_argument('--seed', type=int, action='append', required=True)
    verify.add_argument('--device', choices=('auto', 'cpu'), default='auto')
    verify.add_argument('--max-tokens', type=int, default=768)
    verify.add_argument('--max-turns', type=int, default=8)
    packing = commands.add_parser('pack', help='Create an MP-02 SFT pack from tool data and optional replay')
    packing.add_argument('--src', type=Path, action='append', required=True)
    packing.add_argument('--out', type=Path, required=True)
    packing.add_argument('--val-per-mille', type=int, default=100)
    args = parser.parse_args()
    for flag in ('count', 'max_tokens', 'max_turns', 'epochs'):
        value = getattr(args, flag, None)
        if value is not None and value < 1:
            parser.error(f'--{flag.replace("_", "-")} must be positive')
    try:
        if args.command == 'chat':
            args.release = args.release or DEFAULT_RELEASE
            console.run(args)
        elif args.command == 'desktop':
            if args.pipe:
                from desktop_worker import run
                run(args)
            else:
                open_desktop()
        elif args.command == 'web':
            from webui import serve
            serve(args)
        elif args.command == 'collect':
            if args.out.exists():
                raise HarnessError('Choose a new JSONL output file.')
            backend = None if args.provider == 'reference' else connect(args.provider, args.model)
            print(json.dumps(training.collect(backend, args.start_seed, args.count, args.out,
                                              args.effort, args.max_tokens, args.max_turns)))
        elif args.command == 'verify':
            if any(not 100_000 <= seed < 100_200 for seed in args.seed):
                raise HarnessError('Choose evaluation seeds in 100000–100199.')
            backend = LocalModel(args.release, device=args.device)
            for result in training.evaluate(backend, args.seed, args.max_tokens, args.max_turns):
                print(json.dumps(result, ensure_ascii=False), flush=True)
        elif args.command == 'pack':
            training.pack(args)
    except (HarnessError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
