#!/usr/bin/env python3
"""Drive harness chats turn by turn from the shell with a model served by Unsloth Studio, and export them as MP-02 SFT.

Every command is a separate process; the conversation lives in a session file of the harness, in its own home
(default ~/.manprot-harness-drive, never ~/.manprot-harness). Each turn runs through the real
harness path (Chat.turn -> interactive_turn) with the `unsloth` provider, so tools run in the harness sandbox.

  drive.py new --mode chat --web on --think off --tag CATEGORY     prints a short id
  drive.py say ID "message" [--think off|low|medium]               one full turn
  drive.py show ID [--full] | list [--tag T] | rate ID TURN like|dislike|clear
  drive.py export --out FILE.jsonl [--tag T]                        SFT rows for `launch.sh pack`
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
DEFAULT_HOME = Path.home() / '.manprot-harness-drive'
DEFAULT_MODEL = 'HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive'
EFFORTS = ('off', 'low', 'medium')
SEQ_WIDTH = 4097                # a conversation must fit one pack row (pack_sft drops longer ones)


def fail(message: str, code: int = 1):
    print(f'error: {" ".join(str(message).split())}', file=sys.stderr, flush=True)
    sys.exit(code)


def setup(home: Path):
    """Point the harness at the driver's own home before any harness module reads it."""
    os.environ['MANPROT_HARNESS_HOME'] = str(home)
    sys.path.insert(0, str(HERE))
    from common import ENGINE
    sys.path.insert(1, str(ENGINE))


# ---- sessions ---------------------------------------------------------------------------------------------------------
def driven():
    """The driver's sessions, newest first."""
    import sessions as S
    return [s for s in S.recent() if isinstance(s.data.get('driver'), dict)]


def find(key: str):
    key = key.strip()
    if not re.fullmatch(r'[0-9a-f-]{4,40}', key):
        fail(f'invalid session id {key!r}')
    matches = [s for s in driven() if s.data['driver'].get('short', '').startswith(key) or s.id.startswith(key)]
    if len(matches) != 1:
        fail(f'no session matches {key}' if not matches else f'{len(matches)} sessions match {key}; give more of the id')
    return matches[0]


def persist(session):
    import sessions as S
    S.write_private(session.path, json.dumps(session.data, ensure_ascii=False))


class Lock:
    """One process at a time per session."""

    def __init__(self, key):
        import sessions as S
        S.private_dir(S.HOME / 'locks')
        self.stream = open(S.HOME / 'locks' / key, 'w')

    def __enter__(self):
        try:
            fcntl.flock(self.stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fail('this session is busy with another command; wait for it to finish')
        return self

    def __exit__(self, *_):
        fcntl.flock(self.stream, fcntl.LOCK_UN)
        self.stream.close()


def exchanges(transcript):
    """(user index, messages of that exchange) for each turn."""
    starts = [i for i, row in enumerate(transcript) if row['role'] == 'user']
    return [(start, transcript[start:end]) for start, end in zip(starts, starts[1:] + [len(transcript)])]


def one_line(text, width):
    text = ' '.join(str(text).split())
    return text if len(text) <= width else text[:width - 1] + '…'


# ---- chat -------------------------------------------------------------------------------------------------------------
class Events:
    def __init__(self):
        self.quiet = True           # replay on resume is not shown
        self.tools, self.statuses, self.errors = [], [], []

    def emit(self, kind, value=''):
        if kind == 'draft':
            return
        if self.quiet:
            return
        if kind == 'tool':
            self.tools.append([value, None])
        elif kind == 'observation' and self.tools:
            self.tools[-1][1] = value
        elif kind == 'status' and value:
            self.statuses.append(value)
        elif kind == 'error':
            self.errors.append(value or 'Canceled.')


def open_chat(settings, model, events, *, max_turns):
    """A Chat in this process with the unsloth provider connected and MP-02's local weights never loaded."""
    from chat_core import Chat
    from providers import HarnessError, Teacher, key_from_environment
    from sandbox import HarnessSandbox

    key = key_from_environment('unsloth')
    if not key:
        fail('no Unsloth Studio API key: set UNSLOTH_API_KEY')
    args = argparse.Namespace(effort=settings.get('effort', 'off'), memory='all', max_tokens=settings.get('budget'),
                              web=True, generation='final', release=Path('/nonexistent'), import_file=[],
                              max_turns=max_turns, device='cpu', tuned=False)
    chat = Chat(args, events.emit, lambda *_: '')
    chat.announce_setup = False
    try:
        HarnessSandbox.check_workspace_isolation(limit_processes=True)
    except HarnessError as error:
        fail(f'the harness sandbox is unavailable: {error}')
    chat.backend = Teacher('unsloth', model, key, check_cancel=chat.check_cancel)
    return chat


def cmd_new(a):
    with Lock('new'):
        events = Events()
        settings = {'effort': a.think, 'budget': a.max_tokens}
        chat = open_chat(settings, a.model, events, max_turns=a.max_turns)
        chat.mode, chat.memory, chat.budget, chat.web = a.think, 'all', a.max_tokens, a.web == 'on'
        chat.new_session()
        chat.set_interaction(a.mode)
        session = chat.session
        short = session.id.rsplit('-', 1)[1][:8]
        session.data.update(model=a.model, provider='unsloth', settings=chat.settings(), driver={
            'tag': a.tag, 'short': short, 'max_turns': a.max_turns, 'turns': {}, 'last_error': None, 'errors': 0})
        persist(session)
        chat.close()
    print(short)


def cmd_say(a):
    session = find(a.id)
    with Lock(session.id):
        import sessions as S
        session = S.Session.load(session.path)          # fresh copy now that we hold the lock
        meta = session.data['driver']
        if session.data.get('provider') != 'unsloth':
            fail('this session was not made with the unsloth provider')
        events = Events()
        chat = open_chat(session.data.get('settings', {}), session.data['model'], events,
                         max_turns=meta.get('max_turns', 8))
        chat.resume(session)
        chat.memory = 'all'
        default = chat.mode
        if a.think:
            chat.mode = a.think
        effort = chat.mode
        events.quiet = False
        index = len(session.data['transcript'])
        timer = threading.Timer(a.timeout, chat.cancel.set)
        timer.daemon = True
        started = time.monotonic()
        timer.start()
        try:
            ok = chat.turn(a.message)
        except KeyboardInterrupt:
            ok = False
            events.errors.append('Interrupted.')
        finally:
            timer.cancel()
        seconds = time.monotonic() - started
        chat.mode = default                             # --think applies to this turn only
        if not ok:
            reason = (events.errors[-1] if events.errors else
                      f'the turn was stopped after {a.timeout:g} s' if chat.cancel.is_set() else 'the turn failed')
            meta['last_error'] = one_line(reason, 300)
            meta['errors'] = meta.get('errors', 0) + 1
            chat.close()
            persist(session)
            fail(reason)
        new = session.data['transcript'][index:]
        assistants = [m for m in new if m['role'] == 'assistant']
        reasoning = sum(len(m.get('reasoning') or '') for m in assistants)
        truncated = any('token cap' in s or 'context limit' in s for s in events.statuses)
        number = sum(1 for m in session.data['transcript'] if m['role'] == 'user')
        meta['turns'][str(index)] = {'seconds': round(seconds, 1), 'tokens': chat.generated, 'effort': effort,
                                     'thinking_chars': reasoning,
                                     'tools': len(events.tools), 'truncated': truncated,
                                     'statuses': events.statuses[-5:]}
        meta['last_error'] = None
        chat.close()
        persist(session)
    reply = new[-1]['content'] if new and new[-1]['role'] == 'assistant' else ''
    thinking = f'yes ({reasoning:,} chars, {effort})' if reasoning else f'no (think {effort})'
    tokens = f' · {chat.generated:,} tokens' if chat.generated else ''
    print(f'turn {number} · {seconds:.1f}s{tokens} · thinking: {thinking} · tools: {len(events.tools)}'
          + (' · TRUNCATED at token cap' if truncated else ''))
    for call, result in events.tools:
        print(f'  tool {one_line(call, 140)}')
        print(f'    -> {one_line(result or "(no result)", 160)}')
    for status in events.statuses:
        if 'token cap' not in status:
            print(f'  note: {one_line(status, 160)}')
    print('reply:')
    print(reply)


def cmd_show(a):
    session = find(a.id)
    data, meta = session.data, session.data['driver']
    settings = data.get('settings', {})
    feedback = data.get('feedback', {})
    turns = exchanges(data['transcript'])
    print(f'{meta["short"]} · tag {meta["tag"]} · {settings.get("mode")} · web {"on" if settings.get("web") else "off"} '
          f'· think {settings.get("effort")} · {len(turns)} turns · {data["model"]}')
    width = 100000 if a.full else 400
    for number, (start, rows) in enumerate(turns, 1):
        vote = {1: ' [liked]', -1: ' [disliked]'}.get(feedback.get(str(start), 0), '')
        info = meta.get('turns', {}).get(str(start), {})
        extra = f' · {info["seconds"]}s' if info else ''
        print(f'\n[{number}]{vote}{extra} user: {one_line(rows[0]["content"], width)}')
        for row in rows[1:]:
            if row['role'] == 'assistant':
                if row.get('reasoning'):
                    print(f'  thinking ({row.get("effort")}, {len(row["reasoning"]):,} chars): '
                          f'{one_line(row["reasoning"], 160 if not a.full else width)}')
                for call in row.get('tool_calls') or ():
                    print(f'  tool {call["name"]} {one_line(json.dumps(call["arguments"], ensure_ascii=False), 120)}')
                if row.get('content') and not row.get('tool_calls'):
                    print(f'  reply: {row["content"] if a.full else one_line(row["content"], width)}')
            elif row['role'] == 'tool':
                print(f'    -> {one_line(row["content"], 140)}')
    if meta.get('last_error'):
        print(f'\nlast error: {meta["last_error"]}')


def cmd_list(a):
    rows = [s for s in driven() if not a.tag or s.data['driver'].get('tag') in a.tag]
    if not rows:
        print('no sessions')
        return
    for s in rows:
        meta, settings = s.data['driver'], s.data.get('settings', {})
        votes = list(s.data.get('feedback', {}).values())
        turns = sum(1 for m in s.data['transcript'] if m['role'] == 'user')
        rated = f' +{votes.count(1)}/-{votes.count(-1)}' if votes else ''
        error = f'  last error: {one_line(meta["last_error"], 70)}' if meta.get('last_error') else ''
        print(f'{meta["short"]}  {meta["tag"]:<12} {settings.get("mode", "?"):<7} think {settings.get("effort", "?"):<6} '
              f'web {"on " if settings.get("web") else "off"} {turns:>2} turns{rated}  '
              f'{one_line(s.title or "(empty)", 48)}{error}')


def cmd_rate(a):
    session = find(a.id)
    with Lock(session.id):
        import sessions as S
        session = S.Session.load(session.path)
        turns = exchanges(session.data['transcript'])
        if not 1 <= a.turn <= len(turns):
            fail(f'turn must be between 1 and {len(turns)}' if turns else 'this session has no turns yet')
        start = turns[a.turn - 1][0]
        feedback = session.data.setdefault('feedback', {})    # the harness ratings, keyed by the prompt's index
        if a.vote == 'clear':
            feedback.pop(str(start), None)
        else:
            feedback[str(start)] = 1 if a.vote == 'like' else -1
        persist(session)
    print(f'turn {a.turn}: {a.vote}')


# ---- export -----------------------------------------------------------------------------------------------------------
# Names of other models and their makers. The first group always means one; the second (Claude Monet, the Bard, a llama,
# the Mistral wind, the Gemini constellation) only near words about AI.
OTHER_MODEL = re.compile(
    r'\b(?:Gemma|ChatGPT|Anthropic|DeepMind|OpenAI)\b'
    r'|\b(?:Gemini|Claude|Llama|Qwen|Mistral|Bard)\b(?=[^.!?\n]{0,40}\b(?:models?|AI|LLMs?|assistants?|chatbots?|Google|Meta)\b)'
    r'|\b(?:models?|AI|LLMs?|assistants?|chatbots?|Google|Meta)\b[^.!?\n]{0,40}\b(?:Gemini|Claude|Llama|Qwen|Mistral|Bard)\b', re.I)
_FAMILY = r"(?:Gemma|Gemini|Bard|Claude|ChatGPT|GPT-?\d\w*|Llama|Qwen|Mistral|LFM\d*|DeepSeek|GLM|Kimi|Phi-?\d|Neutrino-\d|Bonsai-\d)\b"
SELF_CLAIM = re.compile(
    r"\b(?:I am|I'm|I was|as an?|my name is|call me)\s+(?!not\b)(?:an?\s+|the\s+)?(?:[\w-]+\s+){0,4}?" + _FAMILY +
    r"|\b(?:I|I'm|I am|me|my|myself)\b[^.!?\n]{0,80}?(?<!not )(?<!n't )\b(?:built|based|trained|running|derived|fine-?tuned)\s+(?:on|upon|from)\s+(?:an?\s+|the\s+)?" + _FAMILY +
    r"|\b(?:I|I'm|I am|me|my|myself)\b[^.!?\n]{0,80}?\b(?:trained|made|created|developed|built|designed|owned)\s+by\s+"
    r"(?:Google|DeepMind|Anthropic|OpenAI|Meta|Alibaba|Mistral|Liquid(?:\s+AI)?\b|Fermion|DeepSeek|Moonshot|Prism)"
    r"|\b(?:I am not|I'm not|I am actually|I'm actually)\s+(?:MP-02|made by Manprot)"
    r"|(?:^|[.!?]\s+)As\s+(?:Gemma|Gemini|Claude|ChatGPT|Llama|Qwen)\s*,", re.I)


def identity_problem(rows):
    """Why an exchange contradicts the MP-02 identity, or ''. A model name the user or a tool result brought up is fine
    to repeat; one the assistant brings up by itself is not. Thinking is checked too: it is trained in the think rows."""
    given = ' '.join(r.get('content') or '' for r in rows if r['role'] in ('user', 'tool'))
    for row in rows:
        if row['role'] != 'assistant':
            continue
        for field in ('content', 'reasoning'):
            text = row.get(field) or ''
            claim = SELF_CLAIM.search(text)
            if claim:
                return f'identity claim in {field}: "{one_line(claim.group(0), 60)}"'
            for found in OTHER_MODEL.finditer(text):
                names = re.findall(r'Gemma|ChatGPT|Anthropic|DeepMind|OpenAI|Gemini|Claude|Llama|Qwen|Mistral|Bard',
                                   found.group(0), re.I)
                unprompted = [n for n in names if not re.search(rf'\b{n}\b', given, re.I)]
                if unprompted:
                    return f'mentions {unprompted[0]} unprompted in {field}'
    return ''


REPEAT = re.compile(r'(?:Error: )?this exact call already ran', re.I)


def drop_repeats(rows):
    """(rows, removed): rows without the tool calls the harness refused as exact repeats, and without their refusals.
    The repeat is a copy of a call whose result is already in the exchange, so nothing the answer used is lost; a step
    left with no call and no text goes too."""
    refused = {row.get('tool_call_id') for row in rows if row['role'] == 'tool' and REPEAT.match(row['content'])}
    if not refused or None in refused:
        return rows, 0
    out = []
    for row in rows:
        if row['role'] == 'tool' and row.get('tool_call_id') in refused:
            continue
        if row['role'] == 'assistant' and row.get('tool_calls'):
            calls = [call for call in row['tool_calls'] if call.get('id') not in refused]
            if len(calls) != len(row['tool_calls']):
                if not calls and not (row.get('content') or '').strip():
                    continue
                row = {**row, 'tool_calls': calls} if calls else {k: v for k, v in row.items() if k != 'tool_calls'}
        out.append(row)
    return out, len(refused)


# The model's own folders and files. A stand-in no longer sees them listed, and the training rows never show them, so a
# turn that opens them unasked teaches MP-02 to read files it can't know about.
OWN_FILES = re.compile(r'(?<![\w.-])(?:knowledge-base|skills|utilities)(?![\w.-])|(?<![\w-])(?:Soul|Manprot)\.md\b', re.I)
ASKED_FOR_OWN = re.compile(r'knowledge[- ]?base|\bskills?\s*(?:/|folder|director|files?\b)|\butilities\s*(?:/|folder|director)'
                           r'|\bsoul(?:\.md)?\b|\bmanprot\.md\b|\byour (?:own )?files\b', re.I)


def own_files_read(rows):
    """The first tool call of an exchange that opens one of the model's own files or folders, or ''."""
    for row in rows:
        for call in row.get('tool_calls') or () if row['role'] == 'assistant' else ():
            if call['name'] in ('web_search', 'web_fetch', 'calculator'):
                continue
            text = ' '.join(str(v) for v in call.get('arguments', {}).values() if isinstance(v, str))
            if OWN_FILES.search(text):
                return f'{call["name"]} {one_line(text, 50)}'
    return ''


def exchange_problem(start, rows, feedback, meta, asked=''):
    """(reason, detail) when an exchange must stay out of training, else None. asked: the user's messages so far."""
    if feedback.get(str(start)) == -1:
        return 'disliked', 'disliked'
    last = rows[-1]
    if last['role'] != 'assistant' or last.get('tool_calls') or not (last.get('content') or '').strip():
        return 'empty', 'no final answer'
    if (meta.get('turns', {}).get(str(start)) or {}).get('truncated'):
        return 'truncated', 'cut at the token cap'
    for row in rows[1:]:
        if row['role'] == 'assistant' and not (row.get('content') or '').strip() and not row.get('tool_calls'):
            return 'empty', 'empty assistant message'
        # Calls the harness refused: training on them would teach MP-02 to make them. Other tool errors (a 404, a
        # failing program) stay, since recovering from them is worth learning.
        if row['role'] == 'tool' and REPEAT.match(row['content']):
            return 'repeated_call', 'repeated an identical tool call (not removable)'
        if row['role'] == 'tool' and 'web access is turned off in this chat' in row['content']:
            return 'web_off_call', 'called the web while web access was off'
    opened = own_files_read(rows)
    if opened and not ASKED_FOR_OWN.search(asked or rows[0].get('content') or ''):
        return 'own_files', f'read the model\'s own files unasked ({opened})'
    problem = identity_problem(rows)
    return ('identity', problem) if problem else None


def training_system(data):
    """The stand-in's prompt (providers.stand_in_system), as the model was sent it except that the tools keep MP-02's
    text syntax: identity and facts, tools, instructions, date, the web-off line; never the model's own files."""
    from engine import SYSTEM
    import library
    from common import WEB_OFF_NOTE
    from providers import stand_in_system
    system = (data.get('system') or SYSTEM).partition(library.MARK)[0]
    settings = data.get('settings') or {}
    if settings.get('web') is False and settings.get('mode', 'chat') != 'dungeon' and WEB_OFF_NOTE not in system:
        system += WEB_OFF_NOTE                      # recorded before the note existed: as the prompt reads now
    return stand_in_system(system)


def cmd_export(a):
    from menro.chat import encode_conversation
    from tokenizers import Tokenizer
    from common import ENGINE
    from training import train_messages

    out = Path(a.out)
    if out.exists():
        fail(f'{out} exists; choose a new file')
    tok = Tokenizer.from_file(str(ENGINE / 'tokenizer/tokenizer.json'))
    tally = {'conversations': 0, 'rows_think': 0, 'rows_nothink': 0, 'skipped_sessions': 0,
             'exchanges_kept': 0, 'exchanges_dropped': 0, 'repeats_removed': 0, 'reasons': {}, 'turns_lost': {},
             'tokens': 0}
    report = []
    rows_out = []
    for session in reversed(driven()):                 # oldest first
        data, meta = session.data, session.data['driver']
        tag = meta.get('tag', '')
        if (a.tag and tag not in a.tag) or (not a.tag and tag == 'test') or data.get('provider') != 'unsloth':
            continue
        feedback = data.get('feedback', {})
        system = {'role': 'system', 'content': training_system(data)}
        turns = exchanges(data['transcript'])
        kept, why = [], ''
        for number, (start, rows) in enumerate(turns, 1):
            rows, removed = drop_repeats(rows)
            tally['repeats_removed'] += removed
            asked = ' '.join(r['content'] for _, earlier in turns[:number] for r in earlier[:1])
            problem = exchange_problem(start, rows, feedback, meta, asked)
            if problem:
                # Later turns were written after this one and can't be supervised without it: stop here.
                why = f'turn {number}: {problem[1]}' + (f' (+{len(turns) - number} later turns)' if number < len(turns) else '')
                tally['reasons'][problem[0]] = tally['reasons'].get(problem[0], 0) + 1
                tally['turns_lost'][problem[0]] = tally['turns_lost'].get(problem[0], 0) + len(turns) - number + 1
                break
            kept.append((start, rows))
        tally['exchanges_dropped'] += len(turns) - len(kept)

        def variant(think, count):
            messages = [system, *train_messages([m for _, rows in kept[:count] for m in rows])]
            if not think:
                messages = [{**m, 'reasoning': '', 'effort': 'off'} if m['role'] == 'assistant' else m for m in messages]
            return messages, len(encode_conversation(tok, messages)[0])

        count = len(kept)
        while count and max(variant(True, count)[1], variant(False, count)[1]) > SEQ_WIDTH:
            count -= 1                              # keep whole exchanges that fit one pack row
        if count < len(kept):
            tally['exchanges_dropped'] += len(kept) - count
            tally['reasons']['too_long'] = tally['reasons'].get('too_long', 0) + 1
            why = (why + '; ' if why else '') + f'kept {count} of {len(kept)} clean turns to fit {SEQ_WIDTH - 1} tokens'
        if why:
            report.append(f'{meta["short"]}: {why}')
        if not count:
            tally['skipped_sessions'] += 1
            continue
        tally['conversations'] += 1
        tally['exchanges_kept'] += count
        has_reasoning = any(m.get('reasoning') for _, rows in kept[:count] for m in rows if m['role'] == 'assistant')
        settings = data.get('settings', {})
        for think in ((True, False) if has_reasoning else (False,)):
            messages, tokens = variant(think, count)
            name = 'think' if think else 'nothink'
            tally[f'rows_{name}'] += 1
            tally['tokens'] += tokens
            # Both variants share one id, so pack_sft puts them on the same side of the train/validation split.
            rows_out.append({'id': f'mp02-gemma-sft-{session.id}', 'source': 'manprot_harness_unsloth', 'slice': tag,
                             'variant': name, 'messages': messages, 'provenance': {
                                 'provider': 'unsloth', 'model': data.get('model'), 'session': session.id,
                                 'tag': tag, 'mode': settings.get('mode'), 'web': settings.get('web'),
                                 'thinking': name, 'turns': count, 'tokens': tokens,
                                 'likes': sum(feedback.get(str(start)) == 1 for start, _ in kept[:count])}})
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', encoding='utf-8') as stream:
        for row in rows_out:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    for line in report:
        print(f'  dropped: {line}')
    print(json.dumps(tally))


# ---- command line -----------------------------------------------------------------------------------------------------
def interrupt(*_):
    raise KeyboardInterrupt


def main(argv=None):
    parser = argparse.ArgumentParser(prog='drive', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--home', type=Path, default=Path(os.environ.get('MANPROT_DRIVE_HOME') or DEFAULT_HOME),
                        help='Harness home for driven chats (default %(default)s).')
    sub = parser.add_subparsers(dest='command', required=True)
    new = sub.add_parser('new', help='Start a conversation; prints its short id')
    new.add_argument('--mode', choices=('chat', 'agent', 'dungeon'), default='chat')
    new.add_argument('--web', choices=('on', 'off'), default='on')
    new.add_argument('--think', choices=EFFORTS, default='off')
    new.add_argument('--tag', required=True, type=lambda t: re.sub(r'[^\w.-]', '-', t)[:40] or 'untagged',
                     help='Category of the conversation (use "test" for trials; export skips it by default).')
    new.add_argument('--model', default=DEFAULT_MODEL)
    new.add_argument('--max-tokens', type=int, default=3072, help='Cap per model reply (thinking gets 2048 more).')
    new.add_argument('--max-turns', type=int, default=8, help='Model steps (tool rounds) allowed in one turn.')
    say = sub.add_parser('say', help='Run one turn and print the reply')
    say.add_argument('id')
    say.add_argument('message')
    say.add_argument('--think', choices=EFFORTS, help='Thinking for this turn only.')
    say.add_argument('--timeout', type=float, default=600, help='Seconds before the turn is stopped.')
    show = sub.add_parser('show', help='Print a conversation')
    show.add_argument('id')
    show.add_argument('--full', action='store_true')
    listing = sub.add_parser('list', help='List conversations')
    listing.add_argument('--tag', action='append')
    rate = sub.add_parser('rate', help='Like or dislike a turn (disliked turns stay out of training)')
    rate.add_argument('id')
    rate.add_argument('turn', type=int)
    rate.add_argument('vote', choices=('like', 'dislike', 'clear'))
    export = sub.add_parser('export', help='Write SFT JSONL rows (thinking on and off) for launch.sh pack')
    export.add_argument('--out', required=True)
    export.add_argument('--tag', action='append', help='Only these tags (default: every tag except "test").')
    a = parser.parse_args(argv)
    if getattr(a, 'message', None) is not None and not a.message.strip():
        fail('the message is empty')
    for flag in ('max_tokens', 'max_turns', 'timeout'):
        if getattr(a, flag, 1) is not None and getattr(a, flag, 1) <= 0:
            fail(f'--{flag.replace("_", "-")} must be positive')
    setup(a.home.expanduser().resolve())
    signal.signal(signal.SIGTERM, interrupt)        # a caller's timeout stops the turn cleanly, nothing half-saved
    from providers import HarnessError
    try:
        {'new': cmd_new, 'say': cmd_say, 'show': cmd_show, 'list': cmd_list, 'rate': cmd_rate,
         'export': cmd_export}[a.command](a)
    except (HarnessError, OSError, ValueError, LookupError) as error:
        fail(f'{type(error).__name__}: {error}' if not isinstance(error, HarnessError) else error)


if __name__ == '__main__':
    main()
