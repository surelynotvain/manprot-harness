"""Private, offline MP-02 export. No prompt previews, raw JSONL, model calls or uploads."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

from engine import SYSTEM
from model_store import TOKENIZER
from providers import HarnessError
import sessions as S
from share import Redactor, clean_messages

WIDTH = 4097
OVERLAP = 512
SALT = 'manprot-harness-feedback-v1'
TOKENIZER_FILE = Path(__file__).resolve().parent / 'tokenizer/tokenizer.json'


class ExportRedactor(Redactor):
    """Also cover credentials stored as separate fields in structured tool arguments."""

    def value(self, value):
        if not isinstance(value, dict):
            return super().value(value)
        out = {}
        for key, child in value.items():
            if key.lower().replace('-', '_') in {'authorization', 'password', 'passwd', 'secret', 'api_key',
                                                 'apikey', 'access_token', 'refresh_token', 'cookie', 'token'}:
                self.counts['credential fields'] = self.counts.get('credential fields', 0) + 1
                out[key] = '[secret]'
            else:
                out[key] = self.value(child)
        return out


def _encode(data, tok, redactor, seen, group):
    """Use exactly the trainer's ChatML encoding. Retain all turns in the token archive."""
    from menro.chat import encode_conversation
    messages = data['transcript']
    starts = [i for i, row in enumerate(messages) if row['role'] == 'user']
    if not starts:
        return None
    system = {'role': 'system', 'content': redactor.text(data.get('system') or SYSTEM)}
    ids, mask = encode_conversation(tok, [system])
    turns = []
    prefix = hashlib.sha256()
    keys = []
    feedback = data.get('feedback', {})
    for start, end in zip(starts, starts[1:] + [len(messages)]):
        rows = clean_messages(messages[start:end], redactor)
        tokens, loss = encode_conversation(tok, rows)
        vote = feedback.get(str(start), 0)
        if type(vote) is not int or vote not in (-1, 0, 1):
            vote = 0
        # A fork repeats the history it inherited. Supervise each distinct exchange once,
        # even if the original chat has subsequently been deleted.
        prefix.update(json.dumps(tokens).encode())
        key = (group, prefix.digest())
        repeated = key in seen
        turns.append({'start': len(ids), 'vote': vote, 'repeated': repeated})
        if vote < 0 or repeated:
            loss = [0] * len(tokens)
        keys.append(key)
        ids.extend(tokens)
        mask.extend(loss)
    seen.update(keys)
    return ids, mask, turns


def _windows(ids, mask, records):
    """Prefer whole exchanges. Split oversized exchanges with masked overlap, losing no targets."""
    for record in records:
        offset, size = record['offset'], record['length']
        boundaries = [turn['start'] for turn in record['turns'][1:]]
        start = 0
        while start < size:
            left = max(0, start - OVERLAP)
            end = min(size, left + WIDTH)
            if end < size:
                end = max((b for b in boundaries if start < b <= end), default=end)
            if mask[offset + start:offset + end].any():
                loss = mask[offset + left:offset + end].copy()
                loss[:start - left] = 0
                # pack_split uses Python sum(). A NumPy uint8 accumulator would wrap at 256 targets.
                yield ids[offset + left:offset + end], loss.tolist()
            start = end


def _pack(out, split, examples, special):
    """Use the existing packer in bounded batches so a large history stays cheap to export."""
    from scripts.pack_sft import pack_split
    from itertools import islice
    totals = Counter(rows=0, examples=0, dropped_too_long=0, supervised_tokens=0, total_tokens=0)
    with tempfile.TemporaryDirectory(dir=out) as tmp, (out / f'{split}_ids.bin').open('wb') as ids, \
            (out / f'{split}_mask.bin').open('wb') as mask:
        while batch := list(islice(examples, 256)):
            totals.update(pack_split(batch, WIDTH - 1, special['pad'], special['eos'], Path(tmp), split))
            ids.write((Path(tmp) / f'{split}_ids.bin').read_bytes())
            mask.write((Path(tmp) / f'{split}_mask.bin').read_bytes())
    return dict(totals)


def build(destination: Path, release: Path) -> dict:
    """Only numeric data, anonymous offsets, checksums and counts leave this function."""
    import numpy as np
    from menro.chat import special_ids
    from scripts.pack_sft import sha256_file
    from tokenizers import Tokenizer

    tokenizer = TOKENIZER_FILE if TOKENIZER_FILE.is_file() else release / 'tokenizer.json'
    if not tokenizer.is_file() or sha256_file(tokenizer) != TOKENIZER:
        raise HarnessError('The verified MP-02 tokenizer is missing. Install an MP-02 model first.')
    tok = Tokenizer.from_file(str(tokenizer))
    special = special_ids(tok)
    redactor = ExportRedactor()
    records, groups, seen = [], {}, set()
    counts = Counter(chats=0, skipped=0, tokens=0, likes=0, dislikes=0, targets=0)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        out = Path(tmp)
        # One uint16 stream includes every conversation, even an entirely disliked one.
        # The second stream is temporary and supplies the trainer's assistant-only masks.
        with (out / 'conversations.bin').open('wb') as raw, (out / 'loss.tmp').open('wb') as losses:
            for path in sorted(S.SESSIONS.glob('*.json')):
                try:
                    data = S.Session.load(path).data
                    if S.is_story(data):
                        continue
                    group = groups.setdefault(data.get('family') or data['id'], len(groups))
                    result = _encode(data, tok, redactor, seen, group)
                except (ValueError, KeyError, TypeError, AttributeError, OSError, OverflowError):
                    result = None
                if not result:
                    counts['skipped'] += 1
                    continue
                ids, mask, turns = result
                if max(ids) > 65535 or min(ids) < 0:
                    raise HarnessError('This conversation is incompatible with the MP-02 vocabulary.')
                records.append({'group': group, 'offset': counts['tokens'], 'length': len(ids), 'turns': turns,
                                'targets': sum(mask)})
                counts.update(chats=1, tokens=len(ids), targets=sum(mask),
                              likes=sum(t['vote'] == 1 for t in turns if not t['repeated']),
                              dislikes=sum(t['vote'] == -1 for t in turns if not t['repeated']))
                np.asarray(ids, dtype='<u2').tofile(raw)
                np.asarray(mask, dtype=np.uint8).tofile(losses)
        if not records:
            raise HarnessError('No saved conversations with messages to prepare.')
        counts['redactions'] = sum(redactor.counts.values())
        eligible = {r['group'] for r in records if r['targets']}
        # Keep all versions together and never copy training rows into validation.
        order = sorted((hashlib.sha256((SALT + name).encode()).digest(), n)
                       for name, n in groups.items() if n in eligible)
        holdout = {group for _, group in order[:max(1, len(order) // 10)]} if len(order) > 1 else set()
        for row in records:
            row['split'] = 'val' if row['group'] in holdout else 'train'
        raw = np.memmap(out / 'conversations.bin', mode='r', dtype='<u2')
        losses = np.memmap(out / 'loss.tmp', mode='r', dtype=np.uint8)
        meta = {'tokenizer': 'tokenizer/tokenizer.json', 'tokenizer_sha256': TOKENIZER,
                'seq_len': WIDTH - 1, 'row_width': WIDTH, 'split_salt': SALT,
                'pad_id': special['pad'], 'eos_id': special['eos'], 'special_ids': special, 'stats': dict(counts)}
        for split in ('train', 'val'):
            subset = [r for r in records if r['split'] == split]
            meta[split] = _pack(out, split, _windows(raw, losses, subset), special)
        if sum(meta[s]['supervised_tokens'] for s in ('train', 'val')) != counts['targets']:
            raise HarnessError('The training mask failed verification. No ZIP was created.')
        meta['sha256'] = {p.name: sha256_file(p) for p in out.glob('*_*.bin')}
        (out / 'meta.json').write_text(json.dumps(meta, indent=2))
        (out / 'conversations.json').write_text(json.dumps({
            'format': 'mp02-chatml-uint16-le-v1', 'sha256': sha256_file(out / 'conversations.bin'),
            'conversations': records}))
        with ZipFile(destination, 'x', compression=ZIP_DEFLATED, compresslevel=4) as archive:
            for name in [*meta['sha256'], 'meta.json', 'conversations.json', 'conversations.bin']:
                archive.write(out / name, name)
        destination.chmod(0o600)
        return {**counts, 'families': len({r['group'] for r in records}),
                'bytes': destination.stat().st_size, 'train': meta['train']['rows'],
                'val': meta['val']['rows'], 'name': destination.name}
