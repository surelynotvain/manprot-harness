"""The model's own files: who it is, what it knows and how it works, as Markdown the user can edit.

  ~/.manprot-harness/model/
    Manprot.md          where to find what               in every system prompt
    Soul.md             who the model is, how it talks   in every system prompt
    knowledge-base/     facts, one subject per file      listed in the prompt, read when needed
    skills/             how to do a kind of task         listed in the prompt, read when needed
    utilities/          the tools that are not files, such as the calculator

To the model this folder and the files of the chat are one place: list_dir shows Manprot.md, Soul.md, current-sandbox/,
knowledge-base/, skills/ and utilities/. It can write only in current-sandbox.
"""

from __future__ import annotations

from pathlib import Path
from portability import link, relative_path
import re
import unicodedata

import sessions as S

SANDBOX = 'current-sandbox'
FOLDERS = ('knowledge-base', 'skills', 'utilities')
CORE = ('Soul.md', 'Manprot.md')
CORE_CHARS = 1500               # of each core file in the system prompt
INDEX_ROWS = 40                 # files named in the system prompt
FILE_BYTES = 256_000
PASSAGE = 1600                  # MP-02 copies longer passages instead of answering from them
MARK = '\n\n# Your files\n'     # starts this part of the system prompt

DEFAULTS = {
    'Manprot.md': '''# Where to find what

- current-sandbox/ holds the files of this chat. Work and save here.
- knowledge-base/ holds facts. Read the file about a subject before you answer about it.
- skills/ holds instructions. Read the matching file before you start that kind of task.
- utilities/ describes your calculator.
''',
    'Soul.md': '''# Who you are

You are MP-02, a small language model made by the Manprot team. You run on the user's own computer.
You are friendly, direct and brief. You say when you do not know something.
''',
    'knowledge-base/mp-02.md': '''# MP-02, the model

- Name: MP-02. This version is MP-02 40801 (full name MP-02-500M-40801).
- Made by: the Manprot team.
- Architecture: Looped Menro, a decoder-only transformer that runs its twelve core blocks twice.
- Size: 490.8 million parameters.
- Context window: 16,384 tokens.
- Languages: English, Polish and French.
- Released: 20 December 2026.
''',
    'knowledge-base/manprot-harness.md': '''# Manprot Harness, the app

- The app the user talks to MP-02 in. It runs on this computer, and chats stay here.
- Agent (works on files) and Dungeon (text adventures) are in Settings, under Developer.
- Commands start with a slash. /help lists them.
- Commands the model runs have no network and can change only current-sandbox.
- Web search can be turned on or off under the message box.
''',
    'skills/write-a-program.md': '''# Write a program

1. Save the whole program in one file in current-sandbox.
2. Run it, for example python3 name.py.
3. If it fails, read the last line of the error, fix that line and run it again.
4. Tell the user the file name and what it printed.
''',
    'skills/fix-a-program.md': '''# Fix a program

1. Read the file.
2. Run it or its test and find the line that fails.
3. Change only what is wrong.
4. Run it again and say what you changed.
''',
    'utilities/calculator.md': '''# Calculator

Use the calculator tool for arithmetic. It works step by step and is always exact.
Example: {"name": "calculator", "arguments": {"expression": "(12 + 8) * 3"}}
It knows + - * / ^, brackets, percentages and square roots.
''',
}

_THINGS = r'(?:files?|folders?|skills?|knowledge[- ]?base|pliki|umiej[eę]tno[sś]ci|fichiers|comp[eé]tences)'
LISTING = re.compile(
    rf'\W*(?:(?:please )?(?:run |do )?ls|(?:please )?(?:list|show)(?: me)?(?: all)?(?: of)?(?: the| your| my)? {_THINGS}'
    rf'|(?:what|which) {_THINGS} (?:do you have|can you see|are (?:there|here)|are in (?:the |your |current-)?sandbox)'
    rf'|what(?: is|’s|\'s) in your {_THINGS}|jakie masz {_THINGS}|poka[zż] {_THINGS}|quels? {_THINGS} as[- ]tu)\W*', re.I)
COMMON_WORDS = set('a an and any are as at be can could did do does for from give has have how i in is it its me my of on or our '
             'please say show so some tell that the their them there these they this to us use was we were what when where '
             'which who why will with would you your about explain know write make '
             'co czy jak jest o w z i na to do kto gdzie kiedy est le la les un une des de du et que qui quoi quel quelle'.split())


def folder() -> Path:
    """The library, made with its default files on first use. Files the user deletes later stay deleted."""
    root = S.HOME / 'model'
    if not root.exists():
        S.private_dir(S.HOME)
        for name in FOLDERS:
            (root / name).mkdir(parents=True, exist_ok=True)
        for name, text in DEFAULTS.items():
            (root / name).write_text(text, encoding='utf-8')
    return root


def locate(path: str) -> Path | None:
    """The library file or folder a relative path names, or None. Links are not followed."""
    parts = Path(path).parts
    if not parts or parts[0] not in (*FOLDERS, *CORE) or not relative_path(Path(path)):
        return None
    found = folder()
    for part in parts:
        found = found / part
        if link(found):
            return None
    return found if found.exists() else None


def personal(path: str) -> bool:
    """Whether a library path shows something the user wrote, rather than a default file."""
    found = locate(path)
    if found is None:
        return False
    inside = [found] if found.is_file() else [p for p in found.rglob('*') if p.is_file()]
    return any(DEFAULTS.get(p.relative_to(folder()).as_posix()) != _read(p) for p in inside)


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding='utf-8', errors='replace') if path.stat().st_size <= FILE_BYTES else ''
    except OSError:
        return ''


def files():
    """(path the model uses, title) of every Markdown file outside the core ones."""
    root, rows = folder(), []
    for name in FOLDERS:
        for path in sorted((root / name).rglob('*.md')) if (root / name).is_dir() else ():
            relative = path.relative_to(root).as_posix()
            if locate(relative) and path.is_file():
                heading = re.search(r'^#\s+(.+)$', _read(path), re.M)
                rows.append((relative, heading.group(1).strip()[:80] if heading else path.stem))
    return rows


def prompt() -> str:
    """The part of the system prompt that comes from the library."""
    root = folder()
    core = [_read(root / name).strip()[:CORE_CHARS] for name in CORE if locate(name)]
    rows = files()
    index = '\n'.join(f'- {path}: {title}' for path, title in rows[:INDEX_ROWS])
    if len(rows) > INDEX_ROWS:
        index += f'\n- and {len(rows) - INDEX_ROWS} more: use list_dir'
    return MARK + '\n\n'.join(part for part in (*core, index) if part)


def _words(text):
    plain = unicodedata.normalize('NFKD', text.casefold().replace('ł', 'l'))
    plain = ''.join(c for c in plain if not unicodedata.combining(c))
    return {re.sub(r'(?:ing|es|s|e)$', '', word) if len(word) > 3 else word for word in re.findall(r'[^\W_]+', plain)}


def listing(request: str):
    """The folder a request asks to see: '.', 'skills' or 'knowledge-base', or None."""
    if not LISTING.fullmatch(request):
        return None
    if re.search(r'skill|umiej|comp[eé]t', request, re.I):
        return 'skills'
    return 'knowledge-base' if re.search('knowledge', request, re.I) else '.'


def describe(path: str, seen: str) -> str:
    """The reply to such a request, from what is really there. seen: the result of list_dir."""
    if path == '.':
        return f'Here is what I have:\n\n```files\n{seen}\n```'
    rows = [f'- **{title}** (`{name}`)' for name, title in files() if name.startswith(path + '/')]
    return '\n'.join([f'This is in my `{path}` folder:', '', *rows]) if rows else f'My `{path}` folder is empty.'


def find(request: str):
    """The passage a question is about: (path, first line, last line), or None. Skills count when the request says so.

    A small model rarely opens a file by itself, so the harness opens the one whose title and text have most of the
    question's words. At least one has to be in the title, a heading or the file name."""
    place = 'skills/' if re.search(r'\bskills?\b', request, re.I) else 'knowledge-base/'
    asked = _words(request) - _words(' '.join(COMMON_WORDS)) - _words('skill knowledge base read steps file')
    if not 1 <= len(asked) <= 20:
        return None
    best = None
    for path, title in files():
        if not path.startswith(place):
            continue
        lines = _read(folder() / path).splitlines()
        named = _words(f'{Path(path).stem} {title}')
        starts = [i for i, line in enumerate(lines) if re.match(r'#{1,6}\s', line)] or [0]
        for start, end in zip(starts, [*starts[1:], len(lines)]):
            headed = named | _words(lines[start] if lines else '')
            hits = asked & (headed | _words('\n'.join(lines[start:end])))
            if not asked & headed or len(hits) * 3 < len(asked) * 2:
                continue
            score = (len(hits), len(asked & headed), start == 0)
            if best is None or score > best[0]:
                size, stop = 0, start
                for last in range(start, end):
                    size += len(lines[last]) + 1
                    if size > PASSAGE:
                        break
                    stop = last
                best = score, path, start + 1, stop + 1
    return best and best[1:]
