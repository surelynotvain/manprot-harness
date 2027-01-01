"""Manprot models for the harness: the ones on this computer, the ones Manprot has published, and downloads.

Everything comes from the public Hugging Face repositories of the Manprot organisation, without a token. The list
of published models is fetched only when asked for (the Discover tab) and kept in ~/.manprot-harness/models.json.
A download is pinned to one revision, and each file is checked against the checksum published for that revision
before it is used. Only config.json, tokenizer.json and model.safetensors are ever fetched: no code and no pickles.
Downloads are stored in ~/.manprot-harness/models.

A model Manprot Lab trained on the user's chats is listed first when there is one.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import threading
import time
import urllib.error
import urllib.request

from providers import HarnessError, run_name
import sessions as S

HUB = (os.environ.get('HF_ENDPOINT') or 'https://huggingface.co').rstrip('/')     # a mirror can be set the usual way
ORG = 'Manprot'
MODELS = S.HOME / 'models'
CACHE = S.HOME / 'models.json'
TRAINED = 'MP-02-trained-in-Lab'                                   # its name here stays the same from round to round
FILES = ('config.json', 'tokenizer.json', 'model.safetensors')     # in this order: the settings are checked first
LIMITS = {'config.json': 200_000, 'tokenizer.json': 64 << 20, 'model.safetensors': 64 << 30}
NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,95}')
REVISION = re.compile(r'[0-9a-f]{40}')
CONTROL = re.compile(r'[\x00-\x1f\x7f-\x9f]')
TOKENIZER = '76ddaa25449efd9f803c6ae3f9b644ebd19ac3a5cfbe671993b5fe44311171be'
AGENT = {'User-Agent': 'manprot-harness'}

# Checkpoints whose revision and checksums are written here, so they can be fetched and trusted without asking the
# hub what it holds today. `thinking: False` marks a checkpoint that was not trained to think before it answers.
PINNED = {
    'MP-02-500M-40801': {
        'repo': 'Manprot/MP-02-500M-40801',
        'revision': '5c5a6b6c3e65cb699492936bbcb1bd8d93ab986e',
        'created': '2026-12-20',
        'thinking': False,
        'facts': {'title': 'MP-02-500M-40801', 'step': 40801, 'tokens': 21391474688, 'context': 16384,
                  'stage': 'base checkpoint after the 2026-12-20 chat and tool fix-up (pretraining, no SFT)'},
        'files': {
            'config.json': [885, 'sha256:63d5d8d9ccbd880a914e86ce4a20ec8dced0865174157c3a1df69f1b2949ccdd'],
            'tokenizer.json': [4730206, 'sha256:' + TOKENIZER],
            'model.safetensors': [981605232, 'sha256:480dc4d498597614498b28fd88ae9ed5885814e29af7997a50d030f99f984ddc'],
        },
    },
    'MP-02-500M-28321': {
        'repo': 'Manprot/MP-02-500M-28321',
        'revision': '5ebb841a13cc45546bcbe8a5fd760016fad78904',
        'created': '2026-12-08',
        'thinking': False,
        'facts': {'title': 'MP-02-500M-28321', 'step': 28321, 'tokens': 14848360448, 'context': 4096,
                  'stage': 'base checkpoint after the 2026-12-08 day-run cooldown'},
        'files': {
            'config.json': [805, 'sha256:22e0c6cdce8dbad1959cebea5efc8365a36219c01d3f10086881bbf7b8addbad'],
            'tokenizer.json': [4730206, 'sha256:' + TOKENIZER],
            'model.safetensors': [981605232, 'sha256:08f795ebe3174cf7cb8d90d7fa999c6afeca18d6ed8b9db8407a5fbc0163dfe4'],
        },
    },
}
DEFAULT = 'MP-02-500M-40801'
# What a short test in this harness showed (two prompts each, 2026-12-20).
NOTES = {
    'MP-02-500M-Preview': 'Early base model. In a short test it did not answer chat prompts.',
    'MP-02-500M-Chat-Preview': 'First chat version. In a short test its answers were weaker than later checkpoints.',
}
FORMATS = {'vbq': 'VBQ, the MP-01 architecture', 'transformers': 'transformers', 'pytorch': 'PyTorch'}

_lock = threading.RLock()
_hub = {'loading': False, 'error': '', 'fetched': None, 'models': None}      # the published list, as last fetched
_scan = {'at': 0.0, 'found': {}}                                             # model folders on this computer


def entry(name: str) -> dict | None:
    """What is written here about a pinned checkpoint."""
    item = PINNED.get(name)
    return {'name': name, **item} if item else None


def tuned(release: Path) -> bool:
    """Whether a local .pt release came out of SFT, which trains low and medium thinking. Told by its path, as the
    trainers name their files: a base checkpoint can sit in the same folder."""
    if release.suffix != '.pt':
        return False
    return ('sft' in release.stem.lower() or release.parent.name == 'sft'
            or re.fullmatch(r'epoch_\d+_inference', release.stem) is not None
            or (release.stem == 'inference' and (release.parent / 'epoch_1_inference.pt').is_file()))


def thinking(name: str, release: Path) -> bool | None:
    """Whether the local model was trained to think before it answers. None when that is not known."""
    return True if tuned(release) else PINNED.get(name, {}).get('thinking')


# ---- the hub ---------------------------------------------------------------------------------------------------------
def _get(url: str, limit: int = 4_000_000) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=20) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise HarnessError('The hub sent more than expected.')
    return data


def _reason(error: Exception) -> str:
    if isinstance(error, urllib.error.HTTPError):
        return f'Hugging Face answered with error {error.code}.'
    if isinstance(error, (urllib.error.URLError, TimeoutError, ConnectionError)):
        return 'Hugging Face could not be reached. Check the internet connection.'
    return str(error) or type(error).__name__


def _text(value, limit: int) -> str:
    return CONTROL.sub(' ', value).strip()[:limit] if isinstance(value, str) else ''


def _count(value) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and 0 <= value < 10**15 else 0


def facts(config: dict) -> dict:
    """The few settings of a model's config.json that the page shows."""
    settings = config.get('model_cfg') if isinstance(config.get('model_cfg'), dict) else {}
    return {'title': _text(config.get('display_name'), 80),
            'step': _count(config.get('train_step')) or _count(config.get('base_train_step')),
            'tokens': _count(config.get('tokens_trained')) or _count(config.get('base_tokens_trained')),
            'context': _count(settings.get('context')),
            'stage': _text(config.get('stage'), 300)}


def compatible(config) -> str:
    """Empty when this harness can load a model with this config.json, otherwise the reason it cannot."""
    settings = config.get('model_cfg') if isinstance(config, dict) else None
    if not isinstance(settings, dict):
        return 'Its config.json has no Menro model settings.'
    arch = settings.get('arch', 'menro-loop')
    if arch != 'menro-loop':
        return f'It uses the {_text(str(arch), 40)} architecture, which this harness does not run.'
    from dataclasses import fields
    from menro.model import MenroConfig
    unknown = sorted(set(settings) - {field.name for field in fields(MenroConfig)})
    if unknown:
        return 'It needs a newer harness (model settings it does not know: ' + _text(', '.join(unknown[:4]), 120) + ').'
    try:
        MenroConfig.from_dict(settings)
    except (TypeError, ValueError) as error:
        return f'Its model settings are not valid ({_text(str(error), 120)}).'
    return ''


def _why(item: dict, files: set) -> str:
    """Why a published repository is not something this harness loads."""
    library = item.get('library_name') if isinstance(item.get('library_name'), str) else ''
    if item.get('gated'):
        return 'Gated on Hugging Face. It needs an account, and the harness downloads without one.'
    if item.get('pipeline_tag') == 'reinforcement-learning':
        return 'A game-playing agent, not a language model.'
    if any(name.endswith('.mnr') for name in files):
        return 'An 8-bit file for the engine of the MP RP phone app.'
    if library == 'menro':
        return 'Its repository lacks one of config.json, tokenizer.json and model.safetensors.'
    kinds = [FORMATS.get(library, _text(library, 30))] if library else []
    if any(name.endswith('.gguf') for name in files):
        kinds.append('GGUF')
    if not kinds:
        return 'Not in the Menro format this harness loads.'
    return f'Published as {" and ".join(kinds)}, which this harness does not load.'


def _describe(row: dict):
    """Add the file sizes, checksums and settings of a Menro repository at its listed revision."""
    try:
        tree = json.loads(_get(f'{HUB}/api/models/{row["repo"]}/tree/{row["revision"]}'))
        listed = {e.get('path'): e for e in tree if isinstance(e, dict) and e.get('type') == 'file'}
        files = {}
        for name in FILES:
            item = listed[name]
            size, large = item.get('size'), item.get('lfs')
            if not isinstance(size, int) or isinstance(size, bool) or not 0 < size <= LIMITS[name]:
                raise ValueError(f'{name} has an unexpected size')
            if isinstance(large, dict) and re.fullmatch(r'[0-9a-f]{64}', str(large.get('oid'))):
                files[name] = [size, 'sha256:' + large['oid']]
            elif re.fullmatch(r'[0-9a-f]{40}', str(item.get('oid'))):
                files[name] = [size, 'git:' + item['oid']]
            else:
                raise ValueError(f'{name} has no checksum')
        data = _get(f'{HUB}/{row["repo"]}/resolve/{row["revision"]}/config.json', LIMITS['config.json'])
        if len(data) != files['config.json'][0] or _digest_bytes(data, files['config.json'][1]) is False:
            raise ValueError('config.json does not match its checksum')
        config = json.loads(data)
        row['files'], row['facts'] = files, facts(config)
        problem = compatible(config)
        if problem:
            row['runs'], row['why'] = False, problem
    except (OSError, ValueError, LookupError, HarnessError, http.client.HTTPException) as error:
        row['runs'], row['why'] = False, f'Its files could not be read just now ({_reason(error)}). Refresh to try again.'


def _published() -> list[dict]:
    listing = json.loads(_get(f'{HUB}/api/models?author={ORG}&limit=100&full=true'))
    if not isinstance(listing, list):
        raise HarnessError('Hugging Face sent an unexpected list.')
    rows = []
    for item in listing:
        if not isinstance(item, dict) or item.get('private'):
            continue
        repo, revision = item.get('id'), item.get('sha')
        if not isinstance(repo, str) or not isinstance(revision, str) or not REVISION.fullmatch(revision):
            continue
        owner, _, name = repo.partition('/')
        if owner != ORG or not NAME.fullmatch(name):
            continue
        files = {s.get('rfilename') for s in item.get('siblings') or () if isinstance(s, dict)}
        files.discard(None)
        runs = item.get('library_name') == 'menro' and files >= set(FILES) and not item.get('gated')
        rows.append({'name': name, 'repo': repo, 'revision': revision, 'created': _text(item.get('createdAt'), 30),
                     'downloads': _count(item.get('downloads')), 'likes': _count(item.get('likes')),
                     'runs': bool(runs), 'why': '' if runs else _why(item, files)})
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(_describe, [row for row in rows if row['runs']]))
    return rows


def _valid(row) -> bool:
    """A row of the saved list is used only if it still has the shape this code writes."""
    try:
        if not (NAME.fullmatch(row['name']) and row['repo'] == f'{ORG}/{row["name"]}' and REVISION.fullmatch(row['revision'])
                and isinstance(row['runs'], bool) and isinstance(row['why'], str) and isinstance(row['created'], str)):
            return False
        if row['runs']:
            for name in FILES:
                size, checksum = row['files'][name]
                if not (isinstance(size, int) and 0 < size <= LIMITS[name]
                        and re.fullmatch(r'sha256:[0-9a-f]{64}|git:[0-9a-f]{40}', checksum)):
                    return False
            if not isinstance(row['facts'], dict):
                return False
        return True
    except (KeyError, TypeError, ValueError):
        return False


def _cached() -> list[dict]:
    with _lock:
        if _hub['models'] is None:
            _hub['models'] = []
            try:
                saved = json.loads(CACHE.read_text())
                if isinstance(saved.get('models'), list) and isinstance(saved.get('fetched'), (int, float)):
                    _hub['models'] = [row for row in saved['models'] if isinstance(row, dict) and _valid(row)]
                    _hub['fetched'] = saved['fetched']
            except (OSError, ValueError, AttributeError):
                pass
        return _hub['models']


def hub() -> dict:
    """When the published list was last fetched, and whether a fetch is running or failed."""
    _cached()
    return {'fetched': _hub['fetched'], 'loading': _hub['loading'], 'error': _hub['error']}


def refresh(changed=lambda: None) -> bool:
    """Fetch the published list in the background. False when a fetch is already running."""
    with _lock:
        if _hub['loading']:
            return False
        _hub['loading'], _hub['error'] = True, ''

    def run():
        try:
            found = _published()
            moment = time.time()
            S.write_private(CACHE, json.dumps({'fetched': moment, 'models': found}, indent=1))
            with _lock:
                _hub['models'], _hub['fetched'] = found, moment
        except (OSError, ValueError, HarnessError, http.client.HTTPException) as error:
            _hub['error'] = _reason(error)
        finally:
            _hub['loading'] = False
            changed()

    threading.Thread(target=run, daemon=True, name='models-refresh').start()
    changed()
    return True


# ---- this computer ---------------------------------------------------------------------------------------------------
def invalidate():
    _scan['at'] = 0.0


def _trained() -> dict[str, tuple[Path, dict]]:
    """The model Manprot Lab trained on the user's chats, as its latest.json names it."""
    lab = Path(os.environ.get('MANPROT_LAB_HOME') or Path.home() / '.manprot-lab')
    try:
        latest = json.loads((lab / 'learn/latest.json').read_text(encoding='utf-8'))
        folder = Path(latest['path'])
        if not folder.is_absolute() or not all((folder / name).is_file() for name in FILES):
            return {}
        config = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
        if compatible(config):
            return {}
        number, base = _count(latest.get('round')), _text(latest.get('base'), 60)
        return {TRAINED: (folder, {**facts(config), 'label': 'MP-02 trained in Lab', 'detail': f'Round {number}' if number else '',
                                   'note': 'Trained on your chats in Manprot Lab' + (f', round {number}' if number else '')
                                           + (f', from {short_name(base)}' if base else '') + '.'})}
    except (OSError, ValueError, LookupError, TypeError, AttributeError):
        return {}


def name_of(release: Path) -> str:
    """The name a model has in the list, from its folder or file."""
    if release.is_dir() or release.suffix == '.pt':
        for name, (path, _) in _folders().items():
            if path == release:
                return name
    return run_name(release) if release.suffix == '.pt' else release.name


def _folders() -> dict[str, tuple[Path, dict]]:
    """Complete models by name: the one trained in Lab, then the harness's downloads."""
    with _lock:
        if time.monotonic() - _scan['at'] < 3 and _scan['found'] is not None:
            return _scan['found']
        found = _trained()
        for root in (MODELS,):
            try:
                folders = sorted(path for path in root.iterdir() if path.is_dir())
            except OSError:
                continue
            for folder in folders:
                if folder.name in found or not NAME.fullmatch(folder.name):
                    continue
                try:
                    if not all((folder / name).is_file() for name in FILES):
                        continue
                    config = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
                except (OSError, ValueError):
                    continue
                found[folder.name] = (folder, facts(config) if isinstance(config, dict) else {})
        _scan['found'], _scan['at'] = found, time.monotonic()
        return found


def locate(name: str) -> Path | None:
    """The folder holding a complete copy of a model (a file for an SFT checkpoint), or None."""
    found = _folders().get(name)
    return found[0] if found else None


def _records(current: Path | None = None) -> list[dict]:
    """The user's own models, then published ones (newest first), then the others on this computer."""
    local = _folders()
    bare = {'repo': '', 'revision': '', 'created': '', 'downloads': 0, 'likes': 0, 'runs': True, 'why': '', 'published': False}
    own = [name for name, (_, known) in local.items() if known.get('label')]
    records, seen = [{**bare, 'name': name, 'facts': local[name][1], 'folder': local[name][0]} for name in own], set(own)
    published = {row['name']: row for row in _cached()}
    for name, pin in PINNED.items():         # the pinned revision and checksums win over what the hub lists today
        base = published.get(name, {'name': name, 'downloads': 0, 'likes': 0})
        published[name] = {**base, 'repo': pin['repo'], 'revision': pin['revision'], 'runs': True, 'why': '',
                           'files': pin['files'], 'facts': pin['facts'], 'created': base.get('created') or pin['created']}
    for row in sorted(published.values(), key=lambda row: row['created'], reverse=True):
        folder = local.get(row['name'])
        records.append({**row, 'published': True, 'folder': folder[0] if folder else None})
        seen.add(row['name'])
    extra = {name: value for name, value in local.items() if name not in seen}
    if current is not None and current.is_dir() and all(found[0] != current for found in local.values()):
        try:                                 # started with --release from some other place
            config = json.loads((current / 'config.json').read_text(encoding='utf-8'))
            extra[current.name] = (current, facts(config) if isinstance(config, dict) else {})
        except (OSError, ValueError):
            pass
    for name, (folder, known) in sorted(extra.items()):
        records.append({**bare, 'name': name, 'facts': known, 'folder': folder})
    return records


def find(name: str, current: Path | None = None) -> dict | None:
    return next((record for record in _records(current) if record['name'] == name), None)


def short_name(name: str) -> str:
    """'MP-02-500M-40801' reads 'MP-02 40801'. The models that run here are all one size, so the size is left out."""
    match = re.fullmatch(r'(MP-\d+)-\d+(?:\.\d+)?[MB]-(.+)', name)
    return f'{match.group(1)} {match.group(2).replace("-", " ")}' if match else name


def rows(current: Path | None = None) -> list[dict]:
    """What the page lists. `label` is the short name to show; two models never share one."""
    out, newest = [], True
    records = _records(current)
    shorts = Counter(short_name(record['name']) for record in records if record['runs'])
    for record in records:
        short = short_name(record['name'])
        known = record.get('facts') or {}
        folder = record['folder']
        files = record.get('files')
        pin = PINNED.get(record['name'], {})
        out.append({
            'name': record['name'], 'detail': known.get('detail', ''),
            'label': known.get('label') or (short if record['runs'] and shorts[short] == 1 else record['name']),
            'published': record['published'], 'runs': record['runs'], 'why': record['why'],
            'url': f'https://huggingface.co/{record["repo"]}' if record['repo'] else '',
            'step': known.get('step') or 0, 'tokens': known.get('tokens') or 0, 'context': known.get('context') or 0,
            'stage': known.get('stage', ''), 'note': known.get('note') or NOTES.get(record['name'], ''),
            'bytes': sum(size for size, _ in files.values()) if files else folder.stat().st_size if folder and folder.is_file() else None,
            'created': record['created'][:10], 'downloads': record['downloads'], 'likes': record['likes'],
            'latest': bool(record['published'] and record['runs'] and newest),
            'thinking': pin.get('thinking'),
            'installed': folder is not None, 'path': str(folder) if folder else '',
            'removable': folder is not None and folder.parent == MODELS and not folder.is_symlink(),
        })
        if record['published'] and record['runs']:
            newest = False
    return out


def remove(name: str):
    """Delete a model the harness downloaded. Models anywhere else are never touched."""
    if not NAME.fullmatch(name):
        raise HarnessError('Unknown model.')
    folder = MODELS / name
    if folder.is_symlink() or not folder.is_dir():
        raise HarnessError(f'{name} is not in the harness model folder, so it was left alone.')
    for path in folder.iterdir():
        if path.name == 'source.json' or path.name in FILES or (path.suffix == '.part' and path.name.split('.part')[0]):
            if path.is_file() or path.is_symlink():
                path.unlink()
    try:
        folder.rmdir()
    except OSError:
        pass                                 # something else was put in the folder: it stays
    invalidate()


# ---- downloads -------------------------------------------------------------------------------------------------------
class Download:
    """One background download with progress, cancel and resume."""

    def __init__(self, name: str, changed=lambda: None):
        record = find(name)
        if record is None or not record['published']:
            raise HarnessError(f'Unknown model {name}.')
        if not record['runs'] or not record.get('files'):
            raise HarnessError(f'{name} cannot be downloaded here. {record["why"]}'.strip())
        self.item = record
        self.name = name
        self.total = sum(size for size, _ in record['files'].values())
        self.done = 0
        self.speed = 0.0
        self.state = 'running'          # running, done, failed, canceled
        self.error = ''
        self.changed = changed
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True, name=f'download-{name}')

    def start(self):
        self.thread.start()
        return self

    def cancel(self):
        self._stop.set()

    def progress(self) -> dict:
        return {'name': self.name, 'state': self.state, 'done': self.done, 'total': self.total,
                'speed': round(self.speed), 'error': self.error}

    def _run(self):
        folder = S.private_dir(MODELS) / self.name
        files = self.item['files']
        try:
            folder.mkdir(mode=0o700, exist_ok=True)
            have = sum(path.stat().st_size for path in folder.iterdir() if path.is_file() and path.name != 'source.json')
            free = shutil.disk_usage(folder).free
            if free < self.total - min(have, self.total) + (64 << 20):
                raise HarnessError(f'Not enough free disk space: {self.name} takes {self.total / 1e9:.2f} GB and '
                                   f'{free / 1e9:.2f} GB is free in {MODELS}.')
            finished = 0
            for file in FILES:
                size, checksum = files[file]
                self._fetch(folder, file, size, checksum, finished)
                finished += size
                if file == 'config.json':
                    self._check_config(folder)
                elif file == 'tokenizer.json':
                    self._check_tokenizer(folder)
            S.write_private(folder / 'source.json', json.dumps({
                'repo': self.item['repo'], 'revision': self.item['revision'], 'files': files,
                'downloaded': datetime.now().isoformat(timespec='seconds')}, indent=1))
            self.done, self.state = self.total, 'done'
        except _Canceled:
            self.state = 'canceled'
        except (OSError, ValueError, HarnessError, http.client.HTTPException) as error:
            self.state, self.error = 'failed', _reason(error)
        if self.state != 'done':
            try:
                folder.rmdir()              # only when nothing was saved; part files stay so a retry resumes
            except OSError:
                pass
        invalidate()
        self.changed()

    def _check_config(self, folder: Path):
        config = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
        problem = compatible(config)
        if problem:
            raise HarnessError(f'{self.name} cannot run here. {problem}')
        self.tokenizer = config.get('tokenizer_sha256') if isinstance(config, dict) else None

    def _check_tokenizer(self, folder: Path):
        expected = getattr(self, 'tokenizer', None)
        if isinstance(expected, str) and _digest(folder / 'tokenizer.json', 'sha256', self._stop) != expected:
            (folder / 'tokenizer.json').unlink(missing_ok=True)
            raise HarnessError('tokenizer.json is not the tokenizer this model names in its config, so it was deleted.')

    def _fetch(self, folder: Path, file: str, length: int, checksum: str, before: int):
        kind, _, digest = checksum.partition(':')
        target = folder / file
        part = folder / f'{file}.{digest[:12]}.part'         # a part file belongs to one exact version of the file
        for stale in folder.glob(f'{file}.*part'):
            if stale != part:
                stale.unlink(missing_ok=True)
        if target.is_file() and target.stat().st_size == length and _digest(target, kind, self._stop) == digest:
            part.unlink(missing_ok=True)
            self.done = before + length
            return
        have = part.stat().st_size if part.is_file() else 0
        if have > length:
            part.unlink()
            have = 0
        self.done = before + have           # a resumed download carries on from what is already on disk
        self.changed()
        url = f'{HUB}/{self.item["repo"]}/resolve/{self.item["revision"]}/{file}'
        failures = 0
        while have < length:
            if self._stop.is_set():
                raise _Canceled()
            request = urllib.request.Request(url, headers={**AGENT, 'Range': f'bytes={have}-'})
            try:
                with urllib.request.urlopen(request, timeout=30) as response, open(part, 'ab' if have else 'wb') as out:
                    if have and response.status != 206:      # the server ignored the range: start this file again
                        out.truncate(0)
                        have = 0
                    mark, counted = time.monotonic(), 0
                    while True:
                        if self._stop.is_set():
                            raise _Canceled()
                        chunk = response.read(1 << 20)
                        if not chunk:
                            break
                        have += len(chunk)
                        if have > length:
                            raise HarnessError(f'{file} is larger than published, so the download was stopped.')
                        out.write(chunk)
                        counted += len(chunk)
                        self.done = before + have
                        now = time.monotonic()
                        if now - mark >= 0.5:
                            self.speed, mark, counted = counted / (now - mark), now, 0
                            self.changed()
                failures = 0
            except urllib.error.HTTPError as error:
                if error.code in (401, 403, 404, 416):
                    part.unlink(missing_ok=True)
                    raise HarnessError(f'{file} is not available from Hugging Face (error {error.code}). '
                                       'Refresh the model list and try again.') from None
                failures += 1
                if failures > 5:
                    raise HarnessError(f'Download of {file} keeps failing: {_reason(error)}') from None
                time.sleep(2)
            except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException) as error:
                failures += 1
                if failures > 5:
                    raise HarnessError(f'Download of {file} keeps failing: {_reason(error)}') from None
                time.sleep(2)
        if part.stat().st_size != length or _digest(part, kind, self._stop) != digest:
            part.unlink(missing_ok=True)
            raise HarnessError(f'{file} did not match its published checksum, so it was deleted. Try the download again.')
        part.replace(target)


class _Canceled(Exception):
    pass


def _hasher(kind: str, size: int):
    # A small file in a git repository is named by the SHA-1 of a short header and its bytes; a large one by SHA-256.
    return hashlib.sha1(b'blob %d\0' % size) if kind == 'git' else hashlib.sha256()


def _digest(path: Path, kind: str, stop: threading.Event) -> str:
    digest = _hasher(kind, path.stat().st_size)
    with open(path, 'rb') as stream:
        while chunk := stream.read(1 << 22):
            if stop.is_set():
                raise _Canceled()
            digest.update(chunk)
    return digest.hexdigest()


def _digest_bytes(data: bytes, checksum: str) -> bool:
    kind, _, digest = checksum.partition(':')
    hasher = _hasher(kind, len(data))
    hasher.update(data)
    return hasher.hexdigest() == digest


def display_name(folder: Path) -> str:
    try:
        return json.loads((folder / 'config.json').read_text())['display_name']
    except (OSError, ValueError, KeyError):
        return folder.name
