"""Saved transcripts, model context, settings and per-chat workspaces.

Sessions live in ~/.manprot-harness/sessions (or $MANPROT_HARNESS_HOME/sessions), one private JSON file each.
"""

from __future__ import annotations

from datetime import datetime
import json
import heapq
import os
from pathlib import Path
from portability import link, relative_path
import re
import shutil
import tempfile
import uuid

HOME = Path(os.environ.get('MANPROT_HARNESS_HOME') or Path.home() / '.manprot-harness')
SESSIONS = HOME / 'sessions'
WORKSPACES = HOME / 'workspaces'
SESSION_ID = re.compile(r'[0-9]{8}-[0-9]{6}-(?:[0-9a-f]{4}|[0-9a-f]{16})')


def private_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    path.chmod(0o700)
    return path


def write_private(path: Path, text: str):
    private_dir(path.parent)
    temp = path.with_name(f'.{path.name}.{uuid.uuid4().hex[:8]}.tmp')
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as stream:
        stream.write(text)
    temp.replace(path)


def is_story(data: dict) -> bool:
    """An adventure of Dungeon. It has its own list, and it is never training data."""
    settings = data.get('settings')
    return isinstance(settings, dict) and settings.get('mode') == 'dungeon'


class Session:
    def __init__(self, data: dict):
        if not isinstance(data, dict) or not SESSION_ID.fullmatch(str(data.get('id', ''))):
            raise ValueError('Invalid chat ID.')
        self.data = data

    @classmethod
    def new(cls, model: str, provider: str, settings: dict) -> 'Session':
        now = datetime.now()
        return cls({'id': f'{now:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:16]}', 'title': '', 'created': now.isoformat(timespec='microseconds'),
                    'updated': now.isoformat(timespec='seconds'), 'model': model, 'provider': provider,
                    'settings': settings, 'context': [], 'transcript': [], 'feedback': {}, 'shared': []})

    @property
    def id(self) -> str:
        return self.data['id']

    @property
    def family(self) -> str:
        key = self.data.get('family')
        return key if isinstance(key, str) and SESSION_ID.fullmatch(key) else self.id

    def select_version(self):
        # A navigation preference must never change message timestamps or transcript files.
        write_private(HOME / 'versions' / self.family, self.id)

    def selected_version(self):
        try:
            key = (HOME / 'versions' / self.family).read_text()
            if SESSION_ID.fullmatch(key) and key != self.id:
                target = Session.load(SESSIONS / f'{key}.json')
                if target.family == self.family:
                    return target
        except (OSError, ValueError):
            pass
        return self

    @property
    def path(self) -> Path:
        return SESSIONS / f'{self.id}.json'

    @property
    def folder(self) -> Path:
        return WORKSPACES / self.id

    def workspace(self, source: Path | None = None) -> Path:
        """Restore legacy text snapshots once. Forks copy regular files, never links or devices."""
        private_dir(HOME)
        private_dir(WORKSPACES)
        if link(self.folder):
            raise ValueError('Invalid chat workspace.')
        if not self.folder.exists():
            with tempfile.TemporaryDirectory(dir=WORKSPACES) as tmp:
                root = Path(tmp) / 'files'
                root.mkdir(mode=0o700)
                if source is not None:
                    for parent, dirs, names in os.walk(source):
                        dirs[:] = [d for d in dirs if not link(Path(parent) / d)]
                        target = root / Path(parent).relative_to(source)
                        target.mkdir(exist_ok=True)
                        for name in names:
                            path = Path(parent) / name
                            if not link(path) and path.is_file():
                                shutil.copy2(path, target / name)
                else:
                    for name, content in self.data.get('files', {}).items():
                        path = Path(name)
                        if not relative_path(path) or not path.parts:
                            raise ValueError('Invalid saved file path.')
                        dest = root / path
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_text(content, encoding='utf-8')
                root.rename(self.folder)
        self.data.pop('files', None)
        return self.folder

    def delete(self):
        if link(self.folder):
            raise ValueError('Invalid chat workspace.')
        if self.folder.exists():
            shutil.rmtree(self.folder)
        self.path.unlink(missing_ok=True)

    def finish(self, settings):
        self.data['settings'] = settings
        self.save()
        if not self.path.exists():
            try:
                self.folder.rmdir()  # discard only an unused, empty directory
            except OSError:
                pass

    @property
    def title(self) -> str:
        return self.data['title'] or next((m['content'] for m in self.data['transcript'] if m['role'] == 'user'), '')

    def label(self) -> str:
        title = ' '.join(self.title.split()) or 'Untitled chat'
        return title if len(title) <= 60 else title[:57] + '…'

    def record(self, new_messages: list[dict], context: list[dict], settings: dict):
        self.data['transcript'].extend(new_messages)
        self.data['context'] = context
        self.data['settings'] = settings
        self.save(new_messages=bool(new_messages))

    def save(self, *, new_messages=False):
        if not self.data['transcript'] and not self.data['title'] and not (
                self.folder.is_dir() and not self.folder.is_symlink() and any(self.folder.iterdir())):
            return                                  # nothing worth keeping yet
        # Sidebar recency tracks conversation activity. Switching chats also saves settings.
        if new_messages or not self.path.exists():
            self.data['updated'] = datetime.now().isoformat(timespec='microseconds')
        write_private(self.path, json.dumps(self.data, ensure_ascii=False))

    @classmethod
    def load(cls, path: Path) -> 'Session':
        if path.is_symlink():
            raise ValueError('Invalid session file.')
        session = cls(json.loads(path.read_text(encoding='utf-8')))
        if path.stem != session.id:
            raise ValueError('Mismatched chat ID.')
        return session


def _saved():
    for path in SESSIONS.glob('*.json'):
        try:
            yield Session.load(path)
        except (OSError, ValueError, KeyError):
            continue


def recent(limit: int | None = None, stories=True) -> list[Session]:
    def updated(session):
        return session.data.get('updated', ''), session.id
    if limit:
        return heapq.nlargest(limit, (s for s in _saved() if stories or not is_story(s.data)), key=updated)
    return sorted((s for s in _saved() if stories or not is_story(s.data)), key=updated, reverse=True)


def find(key: str) -> Session:
    """A session by its number in the /sessions list (1 = newest) or by an id prefix."""
    sessions = recent()
    if key.isdigit() and 1 <= int(key) <= len(sessions) and len(key) < 6:
        return sessions[int(key) - 1]
    matches = [s for s in sessions if s.id.startswith(key)]
    if len(matches) == 1:
        return matches[0]
    raise LookupError(f'No single session matches {key!r}. Use /sessions to list them.' if not matches else
                      f'{len(matches)} sessions start with {key!r}; type more of the id.')


def listing(limit: int = 15) -> list[str]:
    rows = []
    for number, session in enumerate(recent(limit), 1):
        when = session.data.get('updated', '')[:16].replace('T', ' ')
        turns = sum(1 for m in session.data['transcript'] if m['role'] == 'user')
        shared = ' · shared' if session.data.get('shared') else ''
        rows.append(f'{number:>2}. {when}  {session.label()}  ({turns} prompts · {session.data["model"]}{shared})  {session.id}')
    return rows
