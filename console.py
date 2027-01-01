"""Line mode: the chat as plain lines, for scripts, pipes and a quick question in a terminal."""

from __future__ import annotations

from getpass import getpass
import sys

from chat_core import Chat
from common import CONTROL


THINK = '\x1b[3;38;2;133;136;145m'
RESET = '\x1b[0m'
ACCENT = '\x1b[1;38;2;130;169;238m'


class Console:
    """Print the events of a chat."""

    def __init__(self):
        self.phase = None
        self.pending = ''

    def emit(self, kind, value=''):
        if kind == 'draft':             # the line mode shows a file once it is saved
            return
        text = CONTROL.sub('', value)
        colour = sys.stdout.isatty()
        if kind != self.phase and self.phase:
            print((RESET if colour else '') + '\n', flush=True)
            self.phase = None
            self.pending = ''
        if kind in ('end', 'user', 'clear'):
            return
        if kind in ('status', 'info', 'error', 'final', 'promote'):
            label = {'final': 'Model  ', 'promote': 'Model  ', 'error': 'Error  '}.get(kind, '')
            if colour and label:
                label = f'{ACCENT}{label}{RESET}'
            print(label + text + ('' if kind == 'status' else '\n'), flush=True)
            return
        if kind in ('tool', 'observation'):
            label = 'Tool' if kind == 'tool' else 'Result'
            print(f'{ACCENT if colour else ""}{label}{RESET if colour else ""}  {text[:900]}', flush=True)
            return
        if not self.phase:
            text = text.lstrip()
            if not text:
                return
            if kind == 'thinking':
                heading = (THINK if colour else '') + 'Thinking  '
            else:
                heading = f'{ACCENT}Model{RESET}  ' if colour else 'Model  '
            print(heading, end='', flush=True)
            self.phase = kind
        line = text.rstrip()
        if line:
            print(self.pending + line, end='', flush=True)
            self.pending = ''
        self.pending += text[len(line):]


def run(args):
    console = Console()

    def ask(prompt, secret):
        if secret and not sys.stdin.isatty():
            return ''
        console.emit('end')
        try:
            return getpass(f'{prompt}: ') if secret else input(f'{prompt} › ')
        except (EOFError, KeyboardInterrupt):
            print()
            return ''

    chat = Chat(args, console.emit, ask)
    title = f'{ACCENT}Manprot Harness{RESET}' if sys.stdout.isatty() else 'Manprot Harness'
    print(f'{title}  ·  {chat.label}')
    print(f'Thinking {chat.mode} · Memory {chat.memory} · Web {"online" if chat.web else "offline"} · /help\n', flush=True)
    chat.start(resume=args.resume or None, cont=args.cont)
    try:
        if args.resume == '':
            chat.handle('/resume')
        while not chat.closed:
            try:
                line = input('You  › ')
            except (EOFError, KeyboardInterrupt):
                print()
                break
            try:
                chat.handle(line)
            except KeyboardInterrupt:
                console.emit('end')
                print('Canceled.\n')
    finally:
        session = chat.session
        chat.close()
        if session and session.data['transcript']:
            print(f'Session saved: {session.id}')
