"""/send-data: share chosen harness sessions with the Manprot team as a pull request on a public dataset.

Nothing leaves the machine until the user has read the summary, can open the redacted preview file, and types
"share". The pull request is opened with the user's own Hugging Face login and is publicly visible.
"""

from __future__ import annotations

from datetime import date
import getpass
import json
import re
import socket
import uuid

from sessions import HOME, is_story, private_dir, write_private

REPO = 'Manprot/MP-Harness-Shared'
LICENSE = 'CC-BY-4.0'
HARNESS_VERSION = '2026.12.08'
SHARED = HOME / 'shared'

SECRET_PATTERNS = [
    ('private key', re.compile(r'-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----', re.S)),
    ('API key', re.compile(r'\b(?:sk-or-v1-[A-Za-z0-9]{20,}|sk-(?:proj-|ant-)?[A-Za-z0-9_\-]{20,})')),
    ('API key', re.compile(r'\bhf_[A-Za-z0-9]{30,}\b')),
    ('API key', re.compile(r'\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b|\bgithub_pat_[A-Za-z0-9_]{40,}\b')),
    ('API key', re.compile(r'\bxox[abprs]-[A-Za-z0-9-]{10,}\b')),
    ('API key', re.compile(r'\bAKIA[0-9A-Z]{16}\b|\bAIza[0-9A-Za-z_\-]{35}\b')),
    ('token', re.compile(r'\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b')),
]
ASSIGNED_SECRET = re.compile(r'(?i)\b(api[_-]?key|secret|token|password|passwd|bearer)\b(["\']?\s*[:=]\s*|\s+)(["\']?)([^\s"\']{8,})')
EMAIL = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b')
HOME_PATH = re.compile(r'(/home/|/Users/|[A-Za-z]:\\Users\\)[^/\\\s"\']+')
# Account and machine names that are ordinary words; redacting them would damage normal text.
GENERIC_NAMES = {'admin', 'administrator', 'user', 'root', 'ubuntu', 'debian', 'fedora', 'arch', 'pi', 'home',
                 'test', 'guest', 'dev', 'localhost', 'desktop', 'laptop', 'computer', 'server', 'linux', 'mac'}
IPV4 = re.compile(r'\b(?!127\.)(?:25[0-5]|2[0-4]\d|1?\d?\d)(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}\b')


class Redactor:
    def __init__(self):
        self.counts = {}
        names = {getpass.getuser(), socket.gethostname().split('.')[0]}
        self.names = [re.compile(rf'\b{re.escape(n)}\b', re.I) for n in names
                      if n and len(n) >= 3 and n.lower() not in GENERIC_NAMES]

    def _sub(self, pattern, label, text, replacement):
        text, n = pattern.subn(replacement, text)
        if n:
            self.counts[label] = self.counts.get(label, 0) + n
        return text

    def text(self, value: str) -> str:
        for label, pattern in SECRET_PATTERNS:
            value = self._sub(pattern, f'{label}s', value, f'[{label}]')
        value = self._sub(ASSIGNED_SECRET, 'assigned secrets', value, lambda m: f'{m[1]}{m[2]}{m[3]}[secret]')
        value = self._sub(EMAIL, 'email addresses', value, '[email]')
        value = self._sub(HOME_PATH, 'home paths', value, '~')
        value = self._sub(IPV4, 'IP addresses', value, '[ip]')
        for pattern in self.names:
            value = self._sub(pattern, 'user or host names', value, '[name]')
        return value

    def value(self, value):
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, list):
            return [self.value(v) for v in value]
        if isinstance(value, dict):
            return {k: self.value(v) for k, v in value.items()}
        return value


def clean_messages(messages: list[dict], redactor: Redactor) -> list[dict]:
    """The SFT message format of training.train_messages, redacted."""
    rows = []
    for message in messages:
        row = {k: v for k, v in message.items() if k not in ('reasoning_details', 'tool_call_id')}
        if 'tool_calls' in row:
            row['tool_calls'] = [{k: v for k, v in call.items() if k != 'id'} for call in row['tool_calls']]
        rows.append(redactor.value(row))
    return rows


def prepare(sessions, system_prompt: str) -> dict:
    """Build the submission and write the redacted preview. Returns a summary; nothing is uploaded."""
    redactor = Redactor()
    submission = f'{date.today():%Y%m%d}-{uuid.uuid4().hex[:10]}'
    rows, skipped = [], []
    for session in sessions:
        data = session.data
        if data.get('provider') != 'local':
            skipped.append((session, 'external provider: its terms may not allow training on its outputs'))
            continue
        if is_story(data):
            skipped.append((session, 'adventures stay on this computer'))
            continue
        if data.get('personal'):
            skipped.append((session, 'the model read your own knowledge or skill files in it'))
            continue
        if not any(m['role'] == 'user' for m in data['transcript']):
            skipped.append((session, 'empty'))
            continue
        messages = [{'role': 'system', 'content': data.get('system') or system_prompt}, *data['transcript']]
        rows.append({'id': f'{submission}-{len(rows):03d}', 'source': 'manprot_harness_shared', 'submission': submission,
                     'harness': HARNESS_VERSION, 'model': data['model'], 'date': data['created'][:10],
                     'license': LICENSE, 'messages': clean_messages(messages, redactor)})
    body = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows)
    preview = SHARED / f'{submission}.jsonl'
    if rows:
        write_private(preview, body)
    return {'submission': submission, 'rows': rows, 'body': body, 'preview': preview, 'skipped': skipped,
            'redactions': redactor.counts, 'sessions': [s for s in sessions if all(s is not x for x, _ in skipped)],
            'messages': sum(len(r['messages']) - 1 for r in rows), 'characters': len(body)}


def consent_text(summary: dict) -> str:
    found = ', '.join(f'{n} {label}' for label, n in sorted(summary['redactions'].items())) or 'nothing'
    return (
        f'This publishes {len(summary["rows"])} conversation(s), {summary["messages"]} messages, as a pull request on the '
        f'public dataset {REPO}, under your Hugging Face account. Anyone can read pull requests on a public dataset. '
        'The Manprot team reviews each one and may use merged conversations to train and evaluate Manprot models. '
        f'Shared conversations are licensed {LICENSE.replace("-", " ")}. Share only what you wrote or may share, and nothing '
        f'personal or confidential. Automatic redaction replaced: {found}. It can miss things, so read the preview first: '
        f'{summary["preview"]}'
    )


def upload(summary: dict, token: str) -> str:
    from huggingface_hub import CommitOperationAdd, HfApi
    api = HfApi(token=token)
    path = f'submissions/{summary["submission"][:6]}/{summary["submission"]}.jsonl'
    stats = {'conversations': len(summary['rows']), 'messages': summary['messages'],
             'models': sorted({r['model'] for r in summary['rows']}), 'harness': HARNESS_VERSION,
             'redactions': summary['redactions']}
    info = api.create_commit(
        repo_id=REPO, repo_type='dataset', create_pr=True,
        operations=[CommitOperationAdd(path_in_repo=path, path_or_fileobj=summary['body'].encode('utf-8'))],
        commit_message=f'Harness share: {len(summary["rows"])} conversation(s)',
        commit_description=('Shared with the Manprot Harness /send-data command. The submitter read the terms in the '
                            f'dataset card and confirmed them before sending (license {LICENSE}).\n\n'
                            f'```json\n{json.dumps(stats, indent=2)}\n```'))
    log = SHARED / 'log.jsonl'
    private_dir(SHARED)
    with open(log, 'a', encoding='utf-8') as stream:
        stream.write(json.dumps({'submission': summary['submission'], 'pr': info.pr_url,
                                 'sessions': [s.id for s in summary['sessions']]}) + '\n')
    for session in summary['sessions']:
        session.data.setdefault('shared', []).append(info.pr_url)
        session.save()
    return info.pr_url
