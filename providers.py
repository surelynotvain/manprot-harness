"""Teacher providers and the local Menro model for Manprot Harness."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import time
import urllib.error
import urllib.request
import uuid

from common import LINUX_MARK, WEB_OFF_NOTE, WEB_TOOLS
from drafting import CallDraft
import library
import tool_json


PROVIDERS = {
    'openrouter': ('https://openrouter.ai/api/v1/chat/completions', 'OPENROUTER_API_KEY'),
    'opencode-go': ('https://opencode.ai/inference/go/openai/v1/chat/completions', 'OPENCODE_GO_API_KEY'),
    # A model served on this computer by Unsloth Studio, answering as MP-02 to make MP-02 training data.
    'unsloth': (os.environ.get('UNSLOTH_URL', 'http://127.0.0.1:8888/v1').rstrip('/') + '/chat/completions',
                'UNSLOTH_API_KEY'),
}
# Providers that answer in MP-02's place: they keep MP-02's identity and see what local MP-02 would see. Manprot Lab adds
# the provider "lab", the model it is running, when it starts the harness.
MP02_STAND_INS = {'unsloth', 'lab'}


def key_from_environment(provider):
    """The API key set for a provider, or None."""
    _, name = PROVIDERS[provider]
    return os.environ.get(name) or (os.environ.get('OPENCODE_API_KEY') if provider == 'opencode-go' else None)


def schema(name, description, required=(), **properties):
    return {'type': 'function', 'function': {
        'name': name, 'description': description,
        'parameters': {'type': 'object', 'properties': {
            key: {'type': kind, 'description': text} for key, (kind, text) in properties.items()
        }, 'required': list(required), 'additionalProperties': False},
    }}


TOOLS = [
    schema('list_dir', 'List the files and folders in a folder of the workspace.',
           path=('string', 'Relative folder, for example "src". Leave it out for the main folder.')),
    schema('read_file', 'Read a file of the workspace. Every line comes with its number.', ('path',),
           path=('string', 'Relative file name, for example "src/main.py".'),
           start_line=('integer', 'First line to read. Leave it out to start at the top.'), end_line=('integer', 'Last line to read.')),
    schema('write_file', 'Create a file in the workspace, or replace the whole of an existing one.', ('path', 'content'),
           path=('string', 'Relative file name, for example "primes.py".'), content=('string', 'The complete text of the file.')),
    schema('edit_file', 'Change one passage of a file in the workspace.', ('path', 'old_text', 'new_text'),
           path=('string', 'Relative file name.'), old_text=('string', 'The text to replace, copied exactly from the file, without line numbers.'),
           new_text=('string', 'The text to put in its place.')),
    schema('run_shell', 'Run a command in the workspace, for example a program or a test. It has 5 seconds, no internet and no keyboard input.', ('command',),
           command=('string', 'A bash command, for example "python3 primes.py".')),
    schema('web_search', 'Search the web. Returns a list of pages with title, address and the passage that fits the query, often with its date.', ('query',),
           query=('string', 'What to look for, in a few plain words without quotation marks. Add the month and year for something recent.'),
           offset=('integer', 'Leave it out at first. 24 gives more results for the same query, then 48.')),
    schema('web_fetch', 'Read one web page. Use it on a search result to get the details.', ('url',),
           url=('string', 'An address from a search result, from a page or from the user. Not a guessed one.')),
    schema('calculator', 'Work out arithmetic exactly and list each step in the order of operations.', ('expression',),
           expression=('string', 'For example "4817 * 326 - 19". It knows + - * / // % ** brackets, sqrt() and abs().')),
]

LINUX_SHELL = schema('run_shell', 'Run a command as root in your own small Linux, in the folder that holds the files of this chat.', ('command',),
                     command=('string', 'A bash command, for example "python3 primes.py".'))


class HarnessError(Exception):
    """An actionable failure that can be shown at the prompt."""


class IncompleteGeneration(HarnessError):
    """Local generation stopped before producing a usable reply."""


class BrokenCall(HarnessError):
    """A connected model wrote a tool call that cannot be read. Nothing ran, so it can be asked again."""


def cut_repeat(text):
    """Where a chat reply starts repeating, or None. Digit runs are left alone. Not for text inside a tool call."""
    cut = None
    run = re.search(r'([^\W\d_])\1{7,}', text)
    if run:
        cut = run.start() + 1
    seen, pos = {}, 0
    lines = text.splitlines(keepends=True)
    for index, line in enumerate(lines):
        key = line.strip()
        start = pos
        pos += len(line)
        incomplete = index == len(lines) - 1 and not text.endswith('\n')
        if len(key) >= 24 and key in seen:
            cut = start if cut is None else min(cut, start)
            break
        if len(key) >= 24 and not incomplete:
            seen[key] = start
    window = text[-1200:]
    phrase = re.search(r'(.{16,180}?)\1\1', window, re.S)
    if phrase:
        at = len(text) - len(window) + phrase.start() + len(phrase.group(1))
        cut = at if cut is None else min(cut, at)
    if cut is None or cut >= len(text):
        return None
    return text[:cut].rstrip()


@dataclass
class Reply:
    content: str = ''
    reasoning: str = ''
    calls: list[dict] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    reasoning_details: list[dict] = field(default_factory=list)
    finish_reason: str = 'stop'


TEXT_CALLS = ('To call a tool, write only this, with the tool\'s name and its arguments, and wait for the result:\n'
              '<|tool_call|>{"name": "calculator", "arguments": {"expression": "2 + 2"}}<|/tool_call|>')
NATIVE_TOOLS = 'Use the supplied functions for ordinary workspace coding and verification. Report actual results from the tools.'
IDENTITY = 'You are MP-02, made by Manprot.'
# What the model's own files (Soul.md, knowledge-base/mp-02.md) tell local MP-02 about itself. A stand-in gets these
# facts instead of the files, because its training rows can't show the files.
STAND_IN_FACTS = (' You are a small language model that runs on the user\'s own computer. You speak English, Polish and '
                  'French. You are friendly, direct and brief, and you say when you do not know something.')


def stand_in_system(content):
    """The system prompt of a stand-in for MP-02, and of its training rows: MP-02's prompt (identity, tools,
    instructions, date, web-off line) without the section on the model's own files, with the facts it gave."""
    content = content.partition(library.MARK)[0]
    return content if STAND_IN_FACTS in content else content.replace(IDENTITY, IDENTITY + STAND_IN_FACTS, 1)


def parts(text, images):
    """A message with pictures in the form chat servers read. The pictures come first, which most models were trained on."""
    return [*({'type': 'image_url', 'image_url': {'url': url}} for url in images), *([{'type': 'text', 'text': text}] if text.strip() else [])]


def text_messages(messages, alone=False):
    """The chat for a model whose template knows no tools: MP-02's own text syntax for calls, results as the user's
    messages, and strict turns. alone: its template knows no system message either, so that text opens the chat."""
    wire, names, seen = [], {}, []                  # seen: the pictures of each message
    for row in messages:
        role, content, images = row['role'], row['content'], row.get('images') or []
        if role == 'system':
            content = stand_in_system(content)
            role = 'user' if alone else role
        elif role == 'tool':
            role, content = 'user', f'Result of {names.get(row.get("tool_call_id"), "the tool")}:\n{content}'
        for call in row.get('tool_calls') or ():
            names[call['id']] = call['name']
            text = json.dumps({'name': call['name'], 'arguments': call['arguments']}, ensure_ascii=False)
            content = f'{content}\n<|tool_call|>{text}<|/tool_call|>'.strip()
        if wire and wire[-1]['role'] == role:
            wire[-1]['content'] += f'\n\n{content}'
            seen[-1] += images
        else:
            wire.append({'role': role, 'content': content})
            seen.append([*images])
    return [{**item, 'content': parts(item['content'], images)} if images else item for item, images in zip(wire, seen)]


def api_messages(messages, provider):
    wire = []
    asked = max((i for i, row in enumerate(messages) if row['role'] == 'user'), default=0)
    for index, row in enumerate(messages):
        item = {'role': row['role'], 'content': parts(row['content'], row['images']) if row.get('images') else row['content']}
        if row['role'] == 'system' and 'Available tools (invoke with' in row['content']:
            if provider in MP02_STAND_INS:
                # Keep the whole MP-02 prompt (identity, instructions, date, the model's files) and swap only the
                # text tool syntax for the native function list, so the stand-in answers as MP-02 would.
                item['content'] = re.sub(r'Available tools \(invoke with .*?\n\n', NATIVE_TOOLS + '\n\n',
                                         stand_in_system(row['content']), count=1, flags=re.S)
            else:
                _, mark, own = row['content'].partition(library.MARK)
                linux = re.search(re.escape(LINUX_MARK) + '[^\n]*', row['content'])
                item['content'] = (NATIVE_TOOLS + (WEB_OFF_NOTE if WEB_OFF_NOTE in row['content'] else '')
                                   + (linux[0] if linux else '') + mark + own)
        if row.get('tool_calls'):
            item['tool_calls'] = [
                {'id': call['id'], 'type': 'function', 'function': {
                    'name': call['name'], 'arguments': json.dumps(call['arguments'], ensure_ascii=False),
                }} for call in row['tool_calls']
            ]
        if row['role'] == 'tool':
            item['tool_call_id'] = row['tool_call_id']
        if provider == 'openrouter' and row.get('reasoning_details'):
            item['reasoning_details'] = row['reasoning_details']
        if provider == 'lab' and index > asked and row.get('tool_calls') and row.get('reasoning'):
            item['reasoning_content'] = row['reasoning']        # what it was thinking before the tools it just used
        wire.append(item)
    return wire


class Teacher:
    def __init__(self, provider, model, key, *, distill=False, check_cancel=lambda: None, url=None, options=None,
                 opener=None, system=''):
        """url: another address than the provider's usual one. options: effort -> what to add to each request.
        opener: opens the request instead of urlopen, for a caller that wants to cut it.
        system: a system prompt to send in place of the chat's own, which stays the one that is recorded."""
        if distill and provider != 'openrouter':
            raise HarnessError('Teacher collection uses OpenRouter’s distillation routing.')
        self.provider = provider
        self.model = model
        self.key = key
        self.distill = distill
        self.check_cancel = check_cancel
        self.url, self.options, self.opener, self.system = url or PROVIDERS[provider][0], options, opener, system
        self.here = provider in MP02_STAND_INS      # a server on this computer: asking again costs nothing
        self.whole = False                          # a chat that is too long is an error, for a caller that can compact it
        self.level = 0                              # what its chat template can do: 0 tools, 1 no tools, 2 no system message either
        if provider in MP02_STAND_INS:
            # Web pages are cut to what local MP-02 is given, so the saved chats fit its context and its training rows.
            # Manprot Lab's models are there to answer well first, and its training takes longer examples.
            import web_tools
            self.page_chars = web_tools.GUEST_PAGE_CHARS if provider == 'lab' else web_tools.LOCAL_PAGE_CHARS
        self.reset()

    THINKING_ROOM = 2048        # unsloth: tokens added to a reply cap for the model's thinking, which counts against it
    TRIES = 3                   # requests for one reply, when a model on this computer writes a call that cannot be read

    def reset(self):
        self.session = f'ses_{uuid.uuid4().hex}'

    def complete(self, messages, effort, budget, emit, *, tools=True):
        broken = 0
        while True:
            try:
                return self._ask(messages, effort, budget, emit, tools)
            except BrokenCall as error:
                broken += 1
                if not self.here or broken >= self.TRIES:
                    raise
                emit('end', '')
                emit('status', f'{error} Asking again.')
            except ServerRefused as error:
                users = [i for i, row in enumerate(messages) if row['role'] == 'user']
                if error.full and len(users) > 1 and not self.whole:
                    # Whole old exchanges go, as for local MP-02. The caller's list stays as it is.
                    messages = [*messages[:users[0]], *messages[users[1]:]]
                    emit('status', 'The chat is longer than this model can read, so its oldest messages were left out.')
                elif error.template and self.level < 2:
                    self.level += 1
                else:
                    raise

    def _payload(self, messages, effort, budget, tools):
        sent = messages
        if self.system and messages[0]['role'] == 'system':
            sent = [{**messages[0], 'content': f'{self.system}\n\n{TEXT_CALLS}' if self.level and tools else self.system}, *messages[1:]]
        payload = {'model': self.model, 'stream': True,
                   'messages': text_messages(sent, self.level == 2) if self.level else api_messages(sent, self.provider)}
        if tools and not self.level:
            # A chat with web access off says so in its system prompt; then the web tools are not offered at all.
            web_off = any(row['role'] == 'system' and WEB_OFF_NOTE in (row.get('content') or '') for row in messages)
            linux = any(row['role'] == 'system' and LINUX_MARK in (row.get('content') or '') for row in messages)
            from sandbox import HarnessSandbox
            hidden = set(WEB_TOOLS) if web_off else set()
            if not HarnessSandbox.shell_enabled and not linux:
                hidden.add('run_shell')
            payload['tools'] = [LINUX_SHELL if linux and tool['function']['name'] == 'run_shell' else tool
                                for tool in TOOLS if tool['function']['name'] not in hidden]
        if budget is not None:
            payload['max_tokens'] = budget
        headers = {'Authorization': f'Bearer {self.key}', 'Content-Type': 'application/json',
                   'Accept': 'text/event-stream', 'User-Agent': 'Manprot-Harness/0.1'}
        if self.options is not None:
            payload['stream_options'] = {'include_usage': True}
            payload.update(self.options.get(effort) or {})
        elif self.provider == 'opencode-go':
            headers['x-opencode-session'] = self.session
        elif self.provider == 'unsloth':
            # Studio's own server-side tools (web search, code execution) stay out: only the harness tools are offered.
            payload['enable_tools'] = False
            payload['stream_options'] = {'include_usage': True}
            # Studio's switch for the chat template's thinking; reasoning comes back as reasoning_content.
            payload['enable_thinking'] = effort != 'off'
            if effort != 'off':
                payload['reasoning_effort'] = effort
                if budget is not None:
                    payload['max_tokens'] = budget + self.THINKING_ROOM
        else:
            payload['provider'] = {'require_parameters': True}
            if self.distill:
                payload['provider']['enforce_distillable_text'] = True
            if effort != 'off':
                payload['reasoning'] = {'effort': effort}
            if self.provider == 'lab':
                payload['stream_options'] = {'include_usage': True}
        return payload, headers

    def _ask(self, messages, effort, budget, emit, tools):
        payload, headers = self._payload(messages, effort, budget, tools)
        request = urllib.request.Request(self.url, data=json.dumps(payload).encode(), headers=headers)
        self.check_cancel()
        # Text that may be a tool call is not shown until that is clear.
        held = tool_json.Held(lambda text: emit('reply', text))

        def show(kind, text):
            nonlocal held
            if kind == 'reply':
                held.add(text)
            elif kind == 'restart':
                held = tool_json.Held(lambda text: emit('reply', text))
            else:
                emit(kind, text)
        try:
            with (self.opener or urllib.request.urlopen)(request, timeout=900 if self.here else 120) as response:
                reply = parse_stream(response, show, self.check_cancel)
        except urllib.error.HTTPError as error:
            hints = {401: 'check the API key', 402: 'check the account balance',
                     403: 'check access to this model', 404: 'check the model ID',
                     429: 'the provider usage limit was reached'}
            hint = hints.get(error.code, 'check the model and its tool support')
            if self.here:
                # A server on this computer: its own message says what is wrong (e.g. no model loaded).
                try:
                    detail = json.loads(error.read() or b'{}').get('error') or {}
                    detail = detail.get('message') if isinstance(detail, dict) else str(detail)
                except (ValueError, OSError, AttributeError):
                    detail = ''
                hint = re.sub(r'sk-[A-Za-z0-9_-]{8,}', '[key]', ' '.join(str(detail or hint).split()))[:300].rstrip('.')
                if error.code in (400, 413, 422, 500):
                    raise ServerRefused(f'{self.provider} returned HTTP {error.code}; {hint}.', hint) from None
            raise HarnessError(f'{self.provider} returned HTTP {error.code}; {hint}.') from None
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError) as error:
            self.check_cancel()                     # a stopped request ends like a lost connection
            where = f' at {self.url.rsplit("/v1/", 1)[0]} (is Unsloth Studio running?)' if self.provider == 'unsloth' else ''
            raise HarnessError(f'{self.provider} connection failed{where}: {type(error).__name__}.') from None
        written = reply.content
        if not reply.calls and tools:
            reply.content, found = tool_json.find_calls(reply.content)
            reply.calls = [{**call, 'id': call_id()} for call in found]
        elif not tools:
            reply.calls = []                        # asked for its answer: a call here would never run
            reply.content = tool_json.find_calls(reply.content)[0]
        reply.calls = [{**call, 'arguments': tool_json.tidy(call['name'], call['arguments'])} for call in reply.calls]
        held.finish(reply.content if reply.content != written else written)
        return reply


class ServerRefused(HarnessError):
    """A server on this computer turned a request down. full: the chat is too long. template: its chat template failed."""

    def __init__(self, text, detail):
        super().__init__(text)
        self.full = bool(re.search(r'context (?:size|length|window)|exceeds? the available context|too many tokens|n_ctx', detail, re.I))
        self.template = not self.full and bool(re.search(r'templat|jinja|\brole|\btools?\b|alternat', detail, re.I))


def call_id():
    """Nine letters and digits: some models' chat templates accept nothing else."""
    return uuid.uuid4().hex[:9]


class Thoughts:
    """Takes thinking out of the text of a model whose server leaves it there: <think> at the start opens it. Some models
    write only the closing tag, even with thinking off; then all text before it was thinking."""
    TAG = re.compile(r'</?think>')

    def __init__(self):
        self.held, self.inside, self.any, self.last = '', False, False, ''

    def split(self, chunk, last=False):
        """(kind, text) pairs; kind 'restart' says that the text so far was no answer."""
        self.held += chunk
        while mark := self.TAG.search(self.held):
            before, tag, self.held = self.held[:mark.start()], mark.group(), self.held[mark.end():]
            quoted = (before or self.last)[-1:] in ('`', '"', "'")
            yield from self._give(before)
            if quoted:
                yield from self._give(tag)          # a model that writes about the tag
            elif tag == '</think>':
                if not self.inside:
                    yield 'restart', ''
                self.inside, self.any = False, False
            elif self.any:
                yield from self._give(tag)
            else:
                self.inside = True
        keep = 0 if last else next((n for n in range(min(len(self.held), 7), 0, -1) if any(tag.startswith(self.held[-n:]) for tag in ('<think>', '</think>'))), 0)
        ready, self.held = self.held[:len(self.held) - keep], self.held[len(self.held) - keep:]
        yield from self._give(ready)

    def _give(self, text):
        if text:
            self.last = text[-1]
            self.any = self.any or not self.inside and bool(text.strip())
            yield 'thinking' if self.inside else 'reply', text


def parse_stream(response, emit, check_cancel=lambda: None):
    text, reasoning, details, fragments, slots, drafts = [], [], [], [], {}, {}
    thoughts, early = Thoughts(), ''

    def take(content, last=False):
        nonlocal early
        for kind, piece in thoughts.split(content, last):
            if kind == 'restart':
                early = ''.join(text).strip()
                text.clear()
            else:
                (reasoning if kind == 'thinking' else text).append(piece)
            emit(kind, piece)
    usage = {}
    finished = False
    stopped = 'stop'
    for raw in response:
        check_cancel()
        line = raw.decode('utf-8').strip()
        if not line.startswith('data:'):
            continue
        data = line[5:].strip()
        if data == '[DONE]':
            finished = True
            break
        try:
            event = json.loads(data)
        except ValueError:
            raise HarnessError('Provider returned an invalid streaming event.') from None
        if event.get('error'):
            detail = event['error'].get('message') if isinstance(event['error'], dict) else event['error']
            detail = re.sub(r'sk-[A-Za-z0-9_-]{8,}', '[key]', ' '.join(str(detail or '').split()))[:300].rstrip('.')
            raise HarnessError('The provider stopped generation with an error' + (f': {detail}.' if detail else '.'))
        if isinstance(event.get('usage'), dict):
            usage.update({k: v for k, v in event['usage'].items() if isinstance(v, (int, float))})
        if isinstance(event.get('timings'), dict):                  # llama.cpp: the time spent writing, without reading the prompt
            usage['writing_ms'] = event['timings'].get('predicted_ms') or 0
            usage['written'] = event['timings'].get('predicted_n') or 0
        for choice in event.get('choices') or []:
            if choice.get('index', 0) != 0:
                continue
            finished = finished or bool(choice.get('finish_reason'))
            if choice.get('finish_reason') == 'length':
                stopped = 'length'              # the reply reached max_tokens: it may be cut short
            delta = choice.get('delta') or {}
            reason = delta.get('reasoning') or delta.get('reasoning_content')
            content = delta.get('content')
            if isinstance(reason, str) and reason:
                reasoning.append(reason)
                emit('thinking', reason)
            if isinstance(content, str) and content:
                take(content)
            details.extend(delta.get('reasoning_details') or [])
            for call in delta.get('tool_calls') or []:
                index, function = call.get('index') or 0, call.get('function') or {}
                current = slots.get(index)
                if current is None or (call.get('id') and function.get('name') and current['id'] not in ('', call['id'])):
                    # Some servers number every call of a reply 0 and tell them apart only by their ids.
                    current = slots[index] = {'id': '', 'name': '', 'arguments': ''}
                    fragments.append(current)
                    drafts[id(current)] = CallDraft(emit)
                current['id'] = current['id'] or call.get('id') or ''       # both come once, or again with every piece
                if function.get('name') and current['name'] != function['name']:
                    current['name'] += function['name']
                given = function.get('arguments')
                given = given if isinstance(given, str) else json.dumps(given) if given is not None else ''
                current['arguments'] += given
                if current['name']:
                    drafts[id(current)].name = current['name']
                    drafts[id(current)].add(given)
    take('', last=True)
    if not finished:
        check_cancel()
        raise HarnessError('The model stopped before its reply was finished.')
    calls = []
    for call in fragments:
        arguments = tool_json.arguments(call['arguments'], call['name'])
        if arguments is None or not call['name']:
            raise BrokenCall('The tool call was cut off at the token limit.' if stopped == 'length' else
                             'The model wrote a tool call that cannot be read.')
        calls.append({'name': call['name'], 'arguments': arguments, 'id': call['id'] or call_id()})
    answer = ''.join(text).strip()
    if early and not answer and not calls:
        answer = early
    elif early and early != answer:                 # LFM3 writes its answer, the tag and the same answer again
        reasoning.insert(0, early + '\n')
    return Reply(answer, ''.join(reasoning).strip(), calls, usage, details, finish_reason=stopped)


def run_name(release: Path) -> str:
    """The training run a .pt file came from: the nearest folder with a name of its own."""
    plain = {'checkpoints', 'checkpoint', 'out', 'run', 'runs', 'sft', 'fast', 'model', 'benchmarks'}
    return next((folder.name for folder in release.parents if folder.name and folder.name.lower() not in plain), release.stem)


@contextmanager
def unfilled(init):
    """Builds a network without random starting weights. The checkpoint replaces every one of them, and drawing half a
    billion random numbers three times took most of the loading time."""
    names = ('normal_', 'uniform_', 'kaiming_uniform_', 'constant_')
    old = {name: getattr(init, name) for name in names}
    for name in names:
        setattr(init, name, lambda tensor, *args, **options: tensor)
    try:
        yield
    finally:
        for name, function in old.items():
            setattr(init, name, function)


class LocalModel:
    provider = 'local'

    FORMATS = {'fp32': 'float32', 'bf16': 'bfloat16', 'fp16': 'float16'}
    FORMAT_NAMES = {'fp32': '32-bit', 'bf16': '16-bit (bf16)', 'fp16': '16-bit (fp16)'}
    BENCH_TEXT = 'The harness measures how fast this computer writes text. '
    wrote, writing = 0, 0.0             # tokens written after each reply's first one, and the seconds they took

    def __init__(self, release: Path, device='auto', progress=lambda text: None, threads=None, tuned=False,
                 check_cancel=lambda: None):
        """device: 'auto' uses the GPU when it has room; 'gpu' and 'cpu' force one; 'benchmark' takes whichever
        writes faster. tuned: measure this computer once (number formats on the GPU, thread counts on the CPU),
        use the fastest settings, and remember them in ~/.manprot-harness/device.json. Without tuning,
        'benchmark' acts as 'auto' and the CPU uses `threads` (default 2 when forced to the CPU, otherwise 4)."""
        from menro.chat import decode_tokens_readable, encode_conversation, parse_tool_calls, special_ids
        from menro.model import Menro, MenroConfig
        from tokenizers import Tokenizer
        from tokenizers.decoders import DecodeStream
        import torch
        import fastgen

        self.check_cancel = check_cancel
        check_cancel()
        self.torch = torch
        self.fastgen = fastgen
        self.decode = decode_tokens_readable
        self.encode = encode_conversation
        self.parse_calls = parse_tool_calls
        self.decoder = DecodeStream
        if release.is_file() and release.suffix == '.pt':
            checkpoint = torch.load(release, map_location='cpu', mmap=True, weights_only=True)
            tok_path = Path(__file__).resolve().parent / 'tokenizer/tokenizer.json'
            if hashlib.sha256(tok_path.read_bytes()).hexdigest() != checkpoint.get('tokenizer_sha256'):
                raise HarnessError('This checkpoint uses a different tokenizer.')
            config = checkpoint['model_cfg']
            weights = checkpoint['model']
            self.model = f'MP-02 · {run_name(release)} step {checkpoint["step"]:,}'
            del checkpoint
        else:
            bundle = json.loads((release / 'config.json').read_text())
            tok_path = release / 'tokenizer.json'
            config = bundle['model_cfg']
            weights = self._read(release / 'model.safetensors')
            self.model = bundle['display_name']
        self.tokenizer = Tokenizer.from_file(str(tok_path))
        self.special = special_ids(self.tokenizer)
        self.release = release
        self.measured = None            # what tune() found on this computer
        self.mode = None                # the tune() mode in use, when tuned
        self.format = 'fp32'
        self.device = torch.device('cpu')
        with unfilled(torch.nn.init):
            self.network = Menro(MenroConfig.from_dict(config))
        self._fill(weights)
        self.network.eval()
        del weights
        self._rope = (self.network.rope_cos.clone(), self.network.rope_sin.clone())    # exact tables, see place()
        fastgen.prepare(self.network)
        self.fast = fastgen.Decoder(self.network)
        if tuned:
            self.tune('benchmark' if device == 'auto' else device, progress)
        else:
            gpu = device != 'cpu' and self.gpu_available()
            if device == 'gpu' and not gpu:
                raise HarnessError(self.NO_GPU)
            self.fast.prompt_threads = self.fast.decode_threads = threads or (2 if device == 'cpu' else 4)
            self.place(gpu)

    # ---- device ------------------------------------------------------------------------------------------------------
    NO_GPU = 'No usable GPU was found (PyTorch sees none, or it has under 2 GB free). Choose the CPU or automatic.'

    def gpu_available(self) -> bool:
        torch = self.torch
        return torch.cuda.is_available() and (self.device.type == 'cuda' or torch.cuda.mem_get_info()[0] >= 2**31)

    def gpu_name(self) -> str:
        return self.torch.cuda.get_device_name() if self.torch.cuda.is_available() else ''

    def device_label(self) -> str:
        return self.gpu_name() if self.device.type == 'cuda' else 'CPU'

    def place(self, gpu: bool, fmt: str | None = None):
        """Move the network to the GPU (bf16 unless a format is given; fp16 on cards without bf16) or to the CPU
        (fp32). Values are never taken from a rounded copy: leaving a 16-bit format reloads the weights from the
        file, and the position tables are always restored from their 32-bit originals."""
        torch = self.torch
        if not gpu:
            fmt = 'fp32'
        elif fmt is None:
            fmt = 'bf16' if torch.cuda.is_bf16_supported() else 'fp16'
        target = torch.device('cuda' if gpu else 'cpu')
        self.fast.reset()
        try:
            self.network.to(device=target, dtype=getattr(torch, self.FORMATS[fmt]))
            if self.format not in ('fp32', fmt):
                self.network.load_state_dict(self._weights())
            with torch.no_grad():
                self.network.rope_cos.copy_(self._rope[0])
                self.network.rope_sin.copy_(self._rope[1])
        except RuntimeError:            # out of GPU memory part-way: return to a state that works, then report it
            self.network.to(device='cpu', dtype=torch.float32)
            self.network.load_state_dict(self._weights())
            with torch.no_grad():
                self.network.rope_cos.copy_(self._rope[0])
                self.network.rope_sin.copy_(self._rope[1])
            self.device, self.format = torch.device('cpu'), 'fp32'
            torch.cuda.empty_cache()
            raise
        self.device, self.format = target, fmt
        if gpu:
            self.fastgen.set_threads(4)
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _read(self, path):
        """The tensors of a file, read one at a time so that loading can be canceled between them."""
        from safetensors import safe_open
        weights = {}
        with safe_open(str(path), framework='pt') as file:
            for name in file.keys():
                self.check_cancel()
                weights[name] = file.get_tensor(name)
        return weights

    def _fill(self, weights):
        own = self.network.state_dict()
        if {k: v.shape for k, v in own.items()} != {k: v.shape for k, v in weights.items()}:
            self.network.load_state_dict(weights)               # says what does not fit
            return
        with self.torch.no_grad():
            for name, tensor in own.items():
                self.check_cancel()
                tensor.copy_(weights[name])

    def _weights(self):
        if self.release.is_file():
            return self.torch.load(self.release, map_location='cpu', mmap=True, weights_only=True)['model']
        from safetensors.torch import load_file
        return load_file(str(self.release / 'model.safetensors'))

    def _bench_ids(self, count):
        return self.tokenizer.encode(self.BENCH_TEXT * (count // 8 + 1), add_special_tokens=False).ids[:count]

    def speed(self, seconds=2.5, limit=8.0) -> float:
        """Tokens written per second with the current device and settings, after a warm-up step."""
        torch = self.torch
        cuda = self.device.type == 'cuda'
        with torch.inference_mode():
            stream = self.fast.generate(self._bench_ids(32), max_new_tokens=2000, temperature=0.2, top_k=40, top_p=0.95)
            next(stream), next(stream)              # the prompt pass and the first cached step
            if cuda:
                torch.cuda.synchronize()
            start, count = time.perf_counter(), 0
            for _ in stream:
                count += 1
                elapsed = time.perf_counter() - start
                if (count >= 4 and elapsed >= seconds) or elapsed >= limit:
                    break
            if cuda:
                torch.cuda.synchronize()
            stream.close()
        return count / max(time.perf_counter() - start, 1e-6)

    def reading_speed(self) -> float:
        """Prompt tokens read per second with the current device and thread setting."""
        torch = self.torch
        ids = self._bench_ids(64)
        self.fast.reset()
        with torch.inference_mode():
            start = time.perf_counter()
            self.fast._step(torch.tensor([ids], device=self.device), 0)
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
        self.fast.reset()
        return len(ids) / max(elapsed, 1e-6)

    def _check(self):
        """The network's top choice at each position of three short texts, or None when its output is not finite."""
        torch = self.torch
        probes = [
            self._bench_ids(48),
            self.tokenizer.encode('def total(rows):\n    return sum(float(r[2]) for r in rows if r)\n\n'
                                  'print(total([["a", "b", "3.5"]]))  # wynik: 3,5 ; résultat : 3,5\n',
                                  add_special_tokens=False).ids[:64],
            torch.randint(0, self.network.c.vocab_size, (64,), generator=torch.Generator().manual_seed(0)).tolist(),
        ]
        choices = []
        with torch.inference_mode():
            for ids in probes:
                logits = self.network(torch.tensor([ids], device=self.device))[0]
                if not bool(torch.isfinite(logits).all()):
                    return None
                choices.extend(logits.argmax(-1).tolist())
        return choices

    def _formats(self, rejected=()) -> list[str]:
        torch = self.torch
        found = []
        if torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() >= 3.5 * 2**30:
            found.append('fp32')
        if torch.cuda.is_bf16_supported():
            found.append('bf16')
        return [fmt for fmt in found + ['fp16'] if fmt not in rejected]

    def _measure_gpu(self, progress, rejected=()) -> dict:
        """Tokens per second for each number format this GPU runs correctly. The first format that works (the most
        exact one that fits) is the reference: a later format must give the same top choices nearly everywhere."""
        results, reference = {}, None
        for fmt in self._formats(rejected):
            self.check_cancel()
            progress(f'Testing this computer’s speed, only once: {self.gpu_name()}, {self.FORMAT_NAMES[fmt]}')
            try:
                self.place(True, fmt)
                check = self._check()
                if check is None:
                    continue
                if reference is None:
                    reference = check
                elif sum(a == b for a, b in zip(check, reference)) < 0.9 * len(reference):
                    continue                    # this format changes what the model writes: not usable here
                results[fmt] = round(self.speed(), 1)
            except RuntimeError:                # out of memory, or the driver cannot run this format
                continue
        return results

    def _measure_cpu(self, progress, full: bool) -> dict:
        """[tokens written per second, prompt tokens read per second] for each thread count tried."""
        self.place(False)
        cores = self.fastgen.physical_cores()          # hyperthreads are not tried: they do not help this work
        counts = sorted(n for n in {1, 2, 4, 8, cores} if n <= cores) if full else [1]
        results, best_write, best_read = {}, 0.0, 0.0
        for count in counts:
            self.check_cancel()
            progress(f'Testing this computer’s speed, only once: CPU, {count} thread{"s" if count > 1 else ""}')
            self.fastgen.set_threads(count)
            read = self.reading_speed()
            self.fast.prompt_threads = self.fast.decode_threads = count
            write = self.speed(seconds=2.0)
            results[str(count)] = [round(write, 2), round(read, 1)]
            if write < 0.9 * best_write and read < 0.9 * best_read:
                break                           # more threads stopped helping
            best_write, best_read = max(best_write, write), max(best_read, read)
        return results

    def _tuning(self):
        """(everything saved, this computer's key, this computer's record) from device.json."""
        import sessions
        try:
            saved = json.loads((sessions.HOME / 'device.json').read_text())
        except (OSError, ValueError):
            saved = {}
        if not isinstance(saved, dict):
            saved = {}
        # Speed depends on the size of the network, not on what it learned: one measurement serves every checkpoint of
        # about this size. The card is known by its chip, because drivers do not always know its name.
        size = sum(p.numel() for p in self.network.parameters()) / 1e6
        card = self.torch.cuda.get_device_properties(0) if self.torch.cuda.is_available() else None
        card = f'{getattr(card, "gcnArchName", "") or card.name} {card.total_memory / 2**30:.0f} GB' if card else 'no GPU'
        here = (f'torch {self.torch.__version__}', f'{os.cpu_count()} threads')
        rest = '|'.join((card, *here))
        alike = [name for name in saved if re.fullmatch(r'\d+M\|' + re.escape(rest), name) and .8 < int(name.split('M')[0]) / size < 1.25]
        key = alike[0] if alike else f'{size:.0f}M|{rest}'
        found = saved.get(key)
        if not isinstance(found, dict) and self.model.startswith('MP-02'):      # measured before, under a model's name
            old = [row for name, row in saved.items() if isinstance(row, dict) and name.startswith('MP-02')
                   and f'|{self.torch.__version__}|' in name and name.endswith(here[1]) and bool(row.get('gpu')) == (card != 'no GPU')]
            found = max(old, key=lambda row: str(row.get('when')), default=None)
        return saved, key, found if isinstance(found, dict) else {}

    def _save_tuning(self, saved):
        import sessions
        sessions.write_private(sessions.HOME / 'device.json', json.dumps(saved, indent=1))

    def tune(self, mode='benchmark', progress=lambda text: None, fresh=False):
        """Use the fastest settings for this computer. mode: 'benchmark' (GPU or CPU, whichever writes faster),
        'gpu' or 'cpu'. What is measured is remembered, so later starts only read the saved answer."""
        self.mode = mode
        saved, key, found = self._tuning()
        gpu_ok = self.gpu_available()
        if mode == 'gpu' and not gpu_ok:
            raise HarnessError(self.NO_GPU)
        gpu = dict(found.get('gpu') or {})              # format -> tokens written per second
        cpu = dict(found.get('cpu') or {})              # threads -> [tokens written, prompt tokens read] per second
        swept = bool(found.get('cpu_swept'))
        rejected = list(found.get('rejected') or [])    # formats that failed in real use
        new = False
        if gpu_ok and mode != 'cpu' and (fresh or not gpu):
            gpu, new = self._measure_gpu(progress, rejected), True
        usable = gpu if gpu_ok and mode != 'cpu' else {}
        best_gpu = max(usable.values(), default=0.0)
        if mode != 'gpu':
            full = mode == 'cpu' or not usable or swept
            if fresh or not cpu or (full and not swept):
                cpu, swept, new = self._measure_cpu(progress, full), full, True
            if not swept and max(row[0] for row in cpu.values()) * 3 >= best_gpu:    # the CPU is close: tune it fully
                cpu, swept, new = self._measure_cpu(progress, True), True, True
        write_threads = max(cpu, key=lambda n: cpu[n][0], default='1')
        read_threads = max(cpu, key=lambda n: cpu[n][1], default='1')
        best_cpu = cpu[write_threads][0] if cpu else 0.0
        fmt = None
        if usable:
            usual = 'bf16' if 'bf16' in usable else 'fp16' if 'fp16' in usable else next(iter(usable))
            fastest = max(usable, key=usable.get)
            fmt = usual if usable[usual] >= 0.95 * usable[fastest] else fastest      # change format only for a real gain
        if mode == 'gpu' and not usable:
            raise HarnessError('The GPU could not run the model (out of memory, or a driver fault). Choose the CPU.')
        use_gpu = bool(usable) and (mode == 'gpu' or best_gpu >= best_cpu)
        if use_gpu:
            try:
                self.place(True, fmt)
            except RuntimeError:
                if mode == 'gpu':
                    raise HarnessError('The GPU ran out of memory while loading the model. Close other programs '
                                       'that use it, or choose the CPU.') from None
                use_gpu = False
        if not use_gpu:
            self.place(False)
            self.fast.prompt_threads, self.fast.decode_threads = int(read_threads), int(write_threads)
        if new:
            saved[key] = {'gpu': gpu, 'cpu': cpu, 'cpu_swept': swept, 'rejected': rejected,
                          'when': time.strftime('%Y-%m-%d %H:%M')}
            self._save_tuning(saved)
        self.measured = {'gpu': max(gpu.values(), default=0.0), 'cpu': best_cpu, 'cached': not new, 'format': fmt,
                         'threads': int(write_threads), 'read_threads': int(read_threads), 'formats': gpu,
                         'cpu_threads': cpu}

    def _tokens(self, prompt, limit, stops, emit, banned=(), temperature=0.2, top_p=None, avoid=None):
        """The reply's tokens. If fp16 arithmetic overflows on this GPU, that format is retired for good on this
        computer and the reply carries on from the same token in the next best format."""
        produced = []
        while True:
            self.check_cancel()
            try:
                for token in self.fast.generate(prompt + produced, max_new_tokens=limit - len(produced),
                                                temperature=temperature, top_k=40, top_p=0.95 if top_p is None else top_p,
                                                stop_ids=stops, banned=banned, pause=self.check_cancel,
                                                avoid=avoid and (avoid[0], [*avoid[1], *produced], avoid[2])):
                    # Tool arguments and unfinished text may never reach the renderer.
                    self.check_cancel()
                    produced.append(token)
                    yield token
                return
            except self.fastgen.NumericFault:
                if self.device.type != 'cuda' or self.format != 'fp16' or self.mode is None:
                    raise HarnessError('The model produced numbers that are not finite, so the reply was stopped.') from None
                saved, key, found = self._tuning()
                found.setdefault('gpu', {}).pop('fp16', None)
                found['rejected'] = sorted({*found.get('rejected', []), 'fp16'})
                saved[key] = found
                self._save_tuning(saved)
                self.tune(self.mode)
                emit('status', f'16-bit (fp16) arithmetic overflowed on this GPU, so the model now uses '
                               f'{self.FORMAT_NAMES[self.format] if self.device.type == "cuda" else "the CPU"}.')

    def reset(self):
        pass

    WORN = .6                       # how much less likely a word of a story becomes each time it is used

    def _fresh(self, text):
        """For fastgen: the phrases and the words of this text that the next part of a story should not wear out."""
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        words = {token: self.tokenizer.decode([token]).strip() for token in set(ids)}
        return 5, ids, {token: self.WORN for token, word in words.items() if len(word) > 3 and word.isalpha() and word.islower()
                        and word not in ('your', 'with', 'that', 'this', 'from', 'into', 'they', 'them', 'their', 'have', 'were', 'says')}

    def count(self, messages, effort='off'):
        """Tokens of a chat as the model reads it."""
        return len(self.encode(self.tokenizer, messages, add_generation_prompt=True, effort=effort)[0])

    def complete(self, messages, effort, budget, emit, *, html=False, tools=True, story=False, start='', opening=None,
                 until=None, temperature=0.2, top_p=None, fresh=''):
        """tools=False rules out the token that opens a tool call, so the reply can only be text.
        story: a scene. It ends at the first full sentence after this many characters (True: 280, and it opens with "You").
        start: text the reply begins with; the model continues from it (thinking is off for such a reply).
        opening: (tool, arguments, next argument) opens that tool call, and the model continues with the next argument.
        until: a compiled pattern that ends the reply as soon as the latest text matches it.
        fresh: text the reply may not copy phrases of five tokens from."""
        history = messages
        banned = () if tools else (self.special['tool_call_start'],)
        avoid = self._fresh(fresh) if fresh else None
        prefix = '<!doctype html>\n' if html else ''
        if story is True and effort == 'off' and re.search(r'\b(?:I|the|my|adventure|start|you)\b', messages[-1]['content'], re.I):
            # Start an English scene in second person so MP-02 narrates to the player.
            prefix = 'You'
        if start:
            prefix, effort = start, 'off'
            emit('reply', start)
        prefix_ids = self.tokenizer.encode(prefix, add_special_tokens=False).ids if prefix else []
        if opening:
            name, arguments, following = opening
            effort = 'off'
            text = json.dumps({'name': name, 'arguments': arguments}, ensure_ascii=False)[:-2] + f', "{following}":'
            prefix_ids = [self.special['tool_call_start'], *self.tokenizer.encode(text, add_special_tokens=False).ids]
        while True:
            tokens, _ = self.encode(self.tokenizer, history, add_generation_prompt=True, effort=effort)
            tokens.extend(prefix_ids)
            room = self.network.c.context - len(tokens)
            # Shrink whole old exchanges and preserve the current user request and its tool calls.
            if room >= min(768, budget or 768):
                break
            users = [i for i, row in enumerate(history) if row['role'] == 'user']
            if len(users) < 2:
                break
            history = [*history[:users[0]], *history[users[1]:]]
        room = self.network.c.context - len(tokens)
        if room < 32:
            raise HarnessError('The conversation is near the model context limit. Use /reset for a fresh workspace.')
        stops = {self.special['im_end'], self.special['im_start'], self.special['eos']}
        limit = min(budget, room) if budget else room
        finish_reason = 'context' if limit == room else 'length'
        thinking = effort != 'off'
        in_call = bool(opening)
        decoder = self.decoder()
        draft = CallDraft(emit)
        if opening:
            draft.add(text)
        reasoning, answer = [], []
        html_suffix = scene = tail = shown = ''
        trimmed = None
        last = 0.0
        with self.torch.inference_mode():
            for token in self._tokens(tokens, limit, stops, emit, banned, temperature, top_p, avoid):
                now = time.monotonic()
                if last:                    # writing speed: each token after a reply's first, and the time between them
                    self.wrote, self.writing = self.wrote + 1, self.writing + now - last
                last = now
                if token in stops:
                    finish_reason = 'stop'
                    break
                if thinking and token == self.special['think_end']:
                    thinking, decoder = False, self.decoder()
                    continue
                if thinking and token == self.special['tool_call_start']:
                    thinking, decoder = False, self.decoder()     # a tool call ends unfinished thinking
                if thinking:
                    reasoning.append(token)
                    chunk = decoder.step(self.tokenizer, token)
                    if chunk:
                        emit('thinking', chunk)
                    continue
                answer.append(token)
                if token == self.special['tool_call_start']:
                    in_call, decoder, draft = True, self.decoder(), CallDraft(emit)
                elif token == self.special['tool_call_end']:
                    in_call, decoder = False, self.decoder()
                elif in_call:
                    draft.add(decoder.step(self.tokenizer, token) or '')
                else:
                    chunk = decoder.step(self.tokenizer, token)
                    if chunk:
                        kept = cut_repeat(shown + chunk)
                        if kept is None:
                            shown += chunk
                            emit('reply', chunk)
                        else:
                            # Text already shown stays. Only a repeat that begins inside this chunk is held back.
                            extra = kept[len(shown):] if len(kept) > len(shown) else ''
                            if extra:
                                emit('reply', extra)
                                shown += extra
                            trimmed = shown
                            finish_reason = 'stop'
                            break
                        if story:
                            scene += chunk
                            if len(scene) >= (280 if story is True else story) and re.search(r'[.!?…]["”’]?\s*$', scene):
                                finish_reason = 'stop'
                                break
                        if until is not None:
                            tail = (tail + chunk)[-600:]
                            if until.search(tail):
                                finish_reason = 'stop'
                                break
                        if html:
                            html_suffix = (html_suffix + chunk)[-32:]
                            if re.search(r'</html\s*>', html_suffix, re.I):
                                finish_reason = 'stop'
                                break
        if in_call:
            raise IncompleteGeneration('MP-02 stopped inside a tool call.')
        lead = prefix if (story or start) else ''
        if (story or start or opening) and prefix_ids:
            # Decode the opening with the rest so a leading space or contraction survives.
            answer = prefix_ids + answer
            prefix = ''
        response = self.decode(self.tokenizer, answer)
        calls = [(call['name'] == '__invalid_json__' and tool_json.repair(call['arguments']['raw'])) or call
                 for call in self.parse_calls(response)]
        if response.count('<|tool_call|>') != len(calls):
            raise IncompleteGeneration('MP-02 emitted an invalid tool call.')
        content = re.sub(r'<\|tool_call\|>.*?<\|/tool_call\|>', '', response, flags=re.S).strip()
        if trimmed is not None and not calls:
            content = (lead + trimmed).strip()
        usage = {'prompt_tokens': len(tokens), 'completion_tokens': len(answer) + len(reasoning)}
        if thinking:
            salvaged = self.decode(self.tokenizer, reasoning).strip()
            if finish_reason != 'stop' or not salvaged:
                raise IncompleteGeneration('MP-02 reached the generation limit while thinking. '
                                           'Use /tokens unlimited or /think off.')
            # The model wrote its answer inside the thinking block and ended the turn: use that text as the reply.
            emit('promote', salvaged)
            return Reply(prefix + salvaged, '', [], usage, finish_reason=finish_reason)
        return Reply(prefix + content, self.decode(self.tokenizer, reasoning).strip(), calls,
                     usage, finish_reason=finish_reason)
