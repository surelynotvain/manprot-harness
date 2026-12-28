"""Teacher providers and the local Menro model for Manprot Harness."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import time
import urllib.error
import urllib.request
import uuid

from common import WEB_OFF_NOTE, WEB_TOOLS
import library
import tool_json


PROVIDERS = {
    'openrouter': ('https://openrouter.ai/api/v1/chat/completions', 'OPENROUTER_API_KEY'),
    'opencode-go': ('https://opencode.ai/inference/go/openai/v1/chat/completions', 'OPENCODE_GO_API_KEY'),
    # A model served on this computer by Unsloth Studio, answering as MP-02 to make MP-02 training data.
    'unsloth': (os.environ.get('UNSLOTH_URL', 'http://127.0.0.1:8888/v1').rstrip('/') + '/chat/completions',
                'UNSLOTH_API_KEY'),
}
# Providers that answer in MP-02's place: they keep MP-02's identity and see what local MP-02 would see.
MP02_STAND_INS = {'unsloth'}


def key_from_environment(provider):
    """The API key set for a provider, or None."""
    _, name = PROVIDERS[provider]
    return os.environ.get(name) or (os.environ.get('OPENCODE_API_KEY') if provider == 'opencode-go' else None)


def schema(name, description, required=(), **properties):
    return {'type': 'function', 'function': {
        'name': name, 'description': description,
        'parameters': {'type': 'object', 'properties': {
            key: {'type': kind} for key, kind in properties.items()
        }, 'required': list(required), 'additionalProperties': False},
    }}


TOOLS = [
    schema('list_dir', 'List a workspace directory.', path='string'),
    schema('read_file', 'Read numbered lines of a workspace file.', ('path',),
           path='string', start_line='integer', end_line='integer'),
    schema('write_file', 'Create or replace a workspace file.', ('path', 'content'), path='string', content='string'),
    schema('edit_file', 'Replace one exact substring in a workspace file.', ('path', 'old_text', 'new_text'),
           path='string', old_text='string', new_text='string'),
    schema('run_shell', 'Run a coding or test command inside the isolated workspace.', ('command',), command='string'),
    schema('web_search', 'Search the available web index for sources.', ('query',), query='string'),
    schema('web_fetch', 'Read a document at a URL returned by search.', ('url',), url='string'),
    schema('calculator', 'Work out arithmetic exactly and list each step in the order of operations.', ('expression',),
           expression='string'),
]


class HarnessError(Exception):
    """An actionable failure that can be shown at the prompt."""


class IncompleteGeneration(HarnessError):
    """Local generation stopped before producing a usable reply."""


@dataclass
class Reply:
    content: str = ''
    reasoning: str = ''
    calls: list[dict] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    reasoning_details: list[dict] = field(default_factory=list)
    finish_reason: str = 'stop'


NATIVE_TOOLS = 'Use the supplied functions for ordinary workspace coding and verification. Report actual results from the tools.'
IDENTITY = 'You are MP-02, made by Manprot.'
# What the model's own files (Soul.md, knowledge-base/mp-02.md) tell local MP-02 about itself. A stand-in gets these
# facts instead of the files, because its training rows can't show the files.
STAND_IN_FACTS = (' You are a small language model that runs on the user\'s own computer. You speak English, Polish and '
                  'French. You are friendly, direct and brief, and you say when you do not know something.')


def stand_in_system(content):
    """The system prompt of a stand-in for MP-02, and of its training rows: MP-02's prompt (identity, tools,
    instructions, date, web-off line) without the section on the model's own files, with the facts it gave."""
    return content.partition(library.MARK)[0].replace(IDENTITY, IDENTITY + STAND_IN_FACTS, 1)


def api_messages(messages, provider):
    wire = []
    for row in messages:
        item = {'role': row['role'], 'content': row['content']}
        if row['role'] == 'system' and 'Available tools (invoke with' in row['content']:
            if provider in MP02_STAND_INS:
                # Keep the whole MP-02 prompt (identity, instructions, date, the model's files) and swap only the
                # text tool syntax for the native function list, so the stand-in answers as MP-02 would.
                item['content'] = re.sub(r'Available tools \(invoke with .*?\n\n', NATIVE_TOOLS + '\n\n',
                                         stand_in_system(row['content']), count=1, flags=re.S)
            else:
                _, mark, own = row['content'].partition(library.MARK)
                item['content'] = NATIVE_TOOLS + (WEB_OFF_NOTE if WEB_OFF_NOTE in row['content'] else '') + mark + own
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
        wire.append(item)
    return wire


class Teacher:
    def __init__(self, provider, model, key, *, distill=False, check_cancel=lambda: None):
        if distill and provider != 'openrouter':
            raise HarnessError('Teacher collection uses OpenRouter’s distillation routing.')
        self.provider = provider
        self.model = model
        self.key = key
        self.distill = distill
        self.check_cancel = check_cancel
        if provider in MP02_STAND_INS:
            # Web pages are cut to what local MP-02 is given, so the saved chats fit its context and its training rows.
            import web_tools
            self.page_chars = web_tools.LOCAL_PAGE_CHARS
        self.reset()

    THINKING_ROOM = 2048        # unsloth: tokens added to a reply cap for the model's thinking, which counts against it

    def reset(self):
        self.session = f'ses_{uuid.uuid4().hex}'

    def complete(self, messages, effort, budget, emit, *, tools=True):
        url, _ = PROVIDERS[self.provider]
        payload = {'model': self.model, 'messages': api_messages(messages, self.provider), 'stream': True}
        if tools:
            # A chat with web access off says so in its system prompt; then the web tools are not offered at all.
            web_off = any(row['role'] == 'system' and WEB_OFF_NOTE in (row.get('content') or '') for row in messages)
            from sandbox import HarnessSandbox
            hidden = set(WEB_TOOLS) if web_off else set()
            if not HarnessSandbox.shell_enabled:
                hidden.add('run_shell')
            payload['tools'] = [tool for tool in TOOLS if tool['function']['name'] not in hidden]
        if budget is not None:
            payload['max_tokens'] = budget
        headers = {'Authorization': f'Bearer {self.key}', 'Content-Type': 'application/json',
                   'Accept': 'text/event-stream', 'User-Agent': 'Manprot-Harness/0.1'}
        if self.provider == 'opencode-go':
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
        request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
        self.check_cancel()
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return parse_stream(response, emit, self.check_cancel)
        except urllib.error.HTTPError as error:
            hints = {401: 'check the API key', 402: 'check the account balance',
                     403: 'check access to this model', 404: 'check the model ID',
                     429: 'the provider usage limit was reached'}
            hint = hints.get(error.code, 'check the model and its tool support')
            if self.provider == 'unsloth':
                # A server on this computer: its own message says what is wrong (e.g. no model loaded).
                try:
                    detail = json.loads(error.read() or b'{}').get('error') or {}
                    detail = detail.get('message') if isinstance(detail, dict) else str(detail)
                except (ValueError, OSError, AttributeError):
                    detail = ''
                hint = re.sub(r'sk-[A-Za-z0-9_-]{8,}', '[key]', ' '.join(str(detail or hint).split()))[:300].rstrip('.')
            raise HarnessError(f'{self.provider} returned HTTP {error.code}; {hint}.') from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            where = f' at {url.rsplit("/v1/", 1)[0]} (is Unsloth Studio running?)' if self.provider == 'unsloth' else ''
            raise HarnessError(f'{self.provider} connection failed{where}: {type(error).__name__}.') from None


def parse_stream(response, emit, check_cancel=lambda: None):
    text, reasoning, details, fragments = [], [], [], {}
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
            raise HarnessError('The provider stopped generation with an error.')
        if isinstance(event.get('usage'), dict):
            usage = {k: v for k, v in event['usage'].items() if isinstance(v, (int, float))}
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
                text.append(content)
                emit('reply', content)
            details.extend(delta.get('reasoning_details') or [])
            for call in delta.get('tool_calls') or []:
                current = fragments.setdefault(call.get('index', 0), {'id': '', 'name': '', 'arguments': ''})
                current['id'] += call.get('id') or ''
                for field_name in ('name', 'arguments'):
                    current[field_name] += (call.get('function') or {}).get(field_name) or ''
    if not finished:
        raise HarnessError('Provider stream ended before generation finished.')
    calls = []
    for _, call in sorted(fragments.items()):
        try:
            arguments = json.loads(call['arguments'])
        except ValueError:
            raise HarnessError('The provider returned an incomplete tool call.') from None
        if not call['name'] or not isinstance(arguments, dict):
            raise HarnessError('The provider returned an invalid tool call.')
        calls.append({'name': call['name'], 'arguments': arguments, 'id': call['id'] or f'call_{uuid.uuid4().hex}'})
    return Reply(''.join(text).strip(), ''.join(reasoning).strip(), calls, usage, details, finish_reason=stopped)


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
        from safetensors.torch import load_file
        from tokenizers import Tokenizer
        from tokenizers.decoders import DecodeStream
        import torch
        import fastgen

        self.check_cancel = check_cancel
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
            self.model = f'MP-02 · {release.parent.name} step {checkpoint["step"]:,}'
            del checkpoint
        else:
            bundle = json.loads((release / 'config.json').read_text())
            tok_path = release / 'tokenizer.json'
            config = bundle['model_cfg']
            weights = load_file(str(release / 'model.safetensors'))
            self.model = bundle['display_name']
        self.tokenizer = Tokenizer.from_file(str(tok_path))
        self.special = special_ids(self.tokenizer)
        self.release = release
        self.measured = None            # what tune() found on this computer
        self.mode = None                # the tune() mode in use, when tuned
        self.format = 'fp32'
        self.device = torch.device('cpu')
        self.network = Menro(MenroConfig.from_dict(config))
        self.network.load_state_dict(weights)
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
            progress(f'Tuning for this computer: {self.gpu_name()}, {self.FORMAT_NAMES[fmt]}')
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
            progress(f'Tuning for this computer: CPU, {count} thread{"s" if count > 1 else ""}')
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
        key = '|'.join((self.model, self.torch.__version__, self.gpu_name() or 'no GPU', f'{os.cpu_count()} threads'))
        return saved, key, saved[key] if isinstance(saved.get(key), dict) else {}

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

    def _tokens(self, prompt, limit, stops, emit, banned=(), temperature=0.2):
        """The reply's tokens. If fp16 arithmetic overflows on this GPU, that format is retired for good on this
        computer and the reply carries on from the same token in the next best format."""
        produced = []
        while True:
            self.check_cancel()
            try:
                for token in self.fast.generate(prompt + produced, max_new_tokens=limit - len(produced),
                                                temperature=temperature, top_k=40, top_p=0.95, stop_ids=stops,
                                                banned=banned):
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

    def complete(self, messages, effort, budget, emit, *, html=False, tools=True, story=False, start='', opening=None,
                 until=None, temperature=0.2):
        """tools=False rules out the token that opens a tool call, so the reply can only be text.
        start: text the reply begins with; the model continues from it (thinking is off for such a reply).
        opening: (tool, arguments, next argument) opens that tool call, and the model continues with the next argument.
        until: a compiled pattern that ends the reply as soon as the latest text matches it."""
        history = messages
        banned = () if tools else (self.special['tool_call_start'],)
        prefix = '<!doctype html>\n' if html else ''
        if story and effort == 'off' and re.search(r'\b(?:I|the|my|adventure|start|you)\b', messages[-1]['content'], re.I):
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
        reasoning, answer = [], []
        html_suffix = scene = tail = ''
        last = 0.0
        with self.torch.inference_mode():
            for token in self._tokens(tokens, limit, stops, emit, banned, temperature):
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
                    in_call, decoder = True, self.decoder()
                elif token == self.special['tool_call_end']:
                    in_call, decoder = False, self.decoder()
                elif not in_call:
                    chunk = decoder.step(self.tokenizer, token)
                    if chunk:
                        emit('reply', chunk)
                        if story:
                            scene += chunk
                            if len(scene) >= 280 and re.search(r'[.!?…]["”’]?\s*$', scene):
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
