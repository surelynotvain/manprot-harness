"""Shows a file or a command while the model is still writing it. The event is ('draft', {tool, target, text}) with the newest
piece of text; the finished tool call follows as usual and takes its place."""

from __future__ import annotations

import json
import re

BODY = {'write_file': 'content', 'edit_file': 'new_text', 'run_shell': 'command'}      # the argument worth watching
NAME = re.compile(r'"name"\s*:\s*"(\w+)"')
PATH = re.compile(r'"path"\s*:\s*"((?:[^"\\]|\\.)*)"')
WHOLE = re.compile(r'(?:[^"\\]|\\(?:u[0-9a-fA-F]{4}|[^u]))*', re.S)                    # text up to an unfinished escape
HALF = re.compile(r'\\u[dD][89abAB][0-9a-fA-F]{2}$')                                   # the first half of a character


class CallDraft:
    """Reads the JSON of one tool call piece by piece."""

    def __init__(self, emit, name=''):
        self.emit, self.name = emit, name
        self.raw, self.at, self.target, self.done = '', None, '', False

    def add(self, piece: str):
        self.raw += piece
        if self.done:
            return
        if self.at is None:
            if not self.name and (found := NAME.search(self.raw)):
                self.name = found[1]
            if self.name not in BODY:
                return
            body = re.search(rf'"{BODY[self.name]}"\s*:\s*"', self.raw)
            if not body:
                return
            self.at = body.end()
            path = PATH.search(self.raw[:body.start()])
            self.target = _plain(path[1]) if path else ''
        ready = WHOLE.match(self.raw, self.at)[0]
        self.done = self.raw[self.at + len(ready):self.at + len(ready) + 1] == '"'
        if not self.done and HALF.search(ready):
            ready = ready[:-6]
        self.at += len(ready)
        if ready:
            self.emit('draft', {'tool': self.name, 'target': self.target, 'text': _plain(ready)})


def _plain(text: str) -> str:
    try:
        return json.loads(f'"{text}"', strict=False)
    except ValueError:
        return text


def watch(emit, path: str, only_html=False):
    """A listener for complete() that shows a reply which is itself the text of a file."""
    held, going = '', False

    def listen(kind, piece):
        nonlocal held, going
        if kind == 'draft':
            emit(kind, piece)
        if kind != 'reply':
            return
        if not going:
            held += piece
            start = held.lstrip()
            if start.startswith('```'[:len(start)]) and '\n' not in start:
                return                                      # the line that opens a code block is not part of the file
            if start.startswith('```'):
                start = start.split('\n', 1)[1]
            if only_html and not start.startswith('<'):
                return
            going, piece = True, start
        if piece:
            emit('draft', {'tool': 'write_file', 'target': path, 'text': piece})
    return listen
