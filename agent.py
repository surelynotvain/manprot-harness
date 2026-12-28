"""Agent mode: work through a task with tools, check the result, and always end with an answer.

MP-02 can write short programs and read files, but it plans poorly: it answers from a file name without opening the
file, explains code instead of saving it, or repeats a failed edit. So for the local model the harness plans the parts
that can be decided from the request and the folder, and the model fills in the contents:

  look      read the files the request names (or list the folder)
  write     have the model draft each requested file as an ordinary code block, which it does far better than inside
            a tool call, and save that with write_file
  check     parse every program that was written, and run it when the request asks for that
  again     draft a file that fails its check again, with the error in view and more variation, a few times
  answer    after planned work, a report of what was saved and what it printed; otherwise the model's closing reply

Every step is a real tool call, shown in the chat and saved with it. A connected provider plans for itself and only
gets the checks and the orderly ending.
"""

from __future__ import annotations

from collections import Counter
import json
import re
import shlex
import time
import uuid

from providers import HarnessError, IncompleteGeneration

STEPS = 16                      # model replies in one turn
DRAFTS = (0.2, 0.4, 0.6, 0.8)   # the temperature of each attempt at one file
DRAFT_TOKENS = 2048
DRAFT_SECONDS = 60              # no further attempt after this long: on a CPU one draft can take a minute
READ_LINES = 200                # a longer file is not rewritten from memory
CALLS_AT_ONCE = 4

FILE = re.compile(r'(?<![\w/.-])(?:[\w-][\w.-]*/)*[\w-][\w.-]*\.[A-Za-z][A-Za-z0-9]{0,5}(?![\w/])')
MAKE = re.compile(r'\b(?:create|write|make|build|generate|save|put|add|implement|need|'
                  r'stw[oó]rz|utw[oó]rz|napisz|zr[oó]b|zapisz|dodaj|cr[eé]e[rz]?|[eé]cri[st]?|[eé]crire|ajoute|enregistre)\b', re.I)
CHANGE = re.compile(r'\b(?:fix|repair|correct|change|replace|edit|update|rename|remove|delete|add|modify|set|refactor|'
                    r'popraw|napraw|zmie[nń]|zamie[nń]|usu[nń]|dodaj|zaktualizuj|'
                    r'corrige[rz]?|r[eé]pare[rz]?|change[rz]?|remplace[rz]?|modifie[rz]?|supprime[rz]?|ajoute[rz]?)\b', re.I)
RUN = re.compile(r'\b(?:run|runs|execute|test|tests|passes|pass|compile|try|start|starts|'
                 r'uruchom|przetestuj|skompiluj|ex[eé]cute[rz]?|lance[rz]?|teste[rz]?|compile[rz]?)\b', re.I)
EXPLAIN = re.compile(r"^\s*(?:how\b|explain\b|show me\b|what does\b|why\b|don'?t (?:save|run)|jak\b|dlaczego\b|comment\b|pourquoi\b)", re.I)
COMMAND = re.compile(r'(?<![\w./-])(?:python3?|node|bash|sh)\s+[\w./-]+\.(?:py|js|mjs|sh)(?![\w/])')
PRINTS = re.compile(r'\b(?:prints?|outputs?|shows?|displays?|wypisz\w*|wy[sś]wietl\w*|affiche\w*)\b', re.I)
GIVEN = re.compile(r'["“„«‘:]|\b(?:containing|contents?|text|exactly|o tre[sś]ci|contenant)\b', re.I)
LANGUAGE = {'.py': 'python', '.c': 'c', '.h': 'c', '.js': 'javascript', '.mjs': 'javascript', '.sh': 'bash', '.json': 'json',
            '.css': 'css', '.html': 'html', '.java': 'java', '.cpp': 'cpp', '.rs': 'rust', '.go': 'go', '.ts': 'typescript',
            '.sql': 'sql', '.yaml': 'yaml', '.yml': 'yaml', '.toml': 'toml', '.ini': 'ini', '.xml': 'xml', '.csv': 'csv',
            '.md': 'markdown', '.txt': 'text'}
PROSE = ('.md', '.txt')
FENCE_END = re.compile(r'\n[ \t]*```')
LOOP = re.compile(r'(\n.{4,100}?)\1{4}', re.S)         # the same lines five times in a row: the model is stuck
DRAFT_END = re.compile(f'{LOOP.pattern}|{FENCE_END.pattern}')
# Failures that say nothing about the program: it waits for input, or needs a package the sandbox lacks.
INCONCLUSIVE = re.compile(r'Shell execution is disabled|EOFError|ModuleNotFoundError|second limit|timed out|command not found')
REMOVE = re.compile(r'\b(?:remove|delete|rename|replace|shorten|simplify|refactor|rewrite|usu[nń]|zamie[nń]|supprime[rz]?|remplace[rz]?)\b', re.I)
DEFINED = re.compile(r'^[ \t]*(?:async\s+)?(?:def|class|function)\s+(\w+)', re.M)
DOMAIN = re.compile(r'\.(?:com|org|net|io|dev|fr|pl|eu|ai|co)$', re.I)


class Plan:
    """What the request asks for, as far as its wording and the folder show it."""

    def __init__(self, request, root):
        self.request = request
        text = re.sub(r'https?://\S+', ' ', request)
        names = [n for n in dict.fromkeys(m.group().rstrip('.') for m in FILE.finditer(text)) if not DOMAIN.search(n)]
        self.present = [n for n in names if (root / n).is_file() and not (root / n).is_symlink()]
        explain = bool(EXPLAIN.search(request))
        self.create = [] if explain or not MAKE.search(text) else [n for n in names if not (root / n).exists()][:4]
        self.change = None
        if not explain and self.present and not self.create and CHANGE.search(text):
            tests = [n for n in self.present if re.search(r'(?:^|/)(?:test_|.*[._-]test\.)', n)]
            self.change = next((n for n in self.present if n not in tests), None)
        self.commands = [] if explain else list(dict.fromkeys(m.group() for m in COMMAND.finditer(text)))
        self.runs = bool(self.commands) or bool(RUN.search(text))

    def command(self, target):
        """How to run the result: the command in the request, or the usual one for this kind of file. A program that
        should print something is run too, so that the closing answer reports what it really printed."""
        if self.commands:
            return ' && '.join(self.commands)
        if not (self.runs or PRINTS.search(self.request)):
            return ''
        name = shlex.quote(target)
        if target.endswith('.py'):
            return f'python3 {name}'
        if target.endswith('.c'):
            out = shlex.quote(target[:-2])
            return f'gcc {name} -o {out} -lm && ./{out}'
        if target.endswith('.sh'):
            return f'bash {name}'
        if target.endswith(('.js', '.mjs')):
            return f'node {name}'
        return ''


class Agent:
    def __init__(self, backend, sandbox, messages, effort, budget, emit, steps=STEPS):
        self.backend, self.sandbox, self.messages = backend, sandbox, messages
        self.effort, self.budget, self.emit, self.steps = effort, budget, emit, steps
        self.local = backend.provider == 'local'
        self.usage = Counter()
        self.seen = set()
        self.repeats = 0
        self.ran = None                 # (command, whether it worked, its result) of the last check
        self.contents = {}              # what the files the request names held at the start
        self.failed = self.problem = ''  # the check that failed last, until one passes

    # ---- one tool call -------------------------------------------------------------------------------------------------
    def use(self, name, arguments, call_id=None):
        """Run a tool the harness chose, and record it like one the model asked for."""
        call = {'id': call_id or f'call_{uuid.uuid4().hex}', 'name': name, 'arguments': arguments}
        self.messages.append({'role': 'assistant', 'content': '', 'effort': 'off', 'reasoning': '', 'tool_calls': [call]})
        return self.run(call)

    def run(self, call):
        name, arguments = call['name'], call['arguments']
        self.emit('tool', f'{name} {json.dumps(arguments, ensure_ascii=False)}')
        key = (name, json.dumps(arguments, sort_keys=True))
        if key in self.seen:
            self.repeats += 1
            ok, result = False, ('Error: this exact call already ran and its result is above. '
                                 'Answer from that result or try something different.')
        else:
            self.seen.add(key)
            ok, result = self.sandbox.execute(name, arguments)
            if ok and name in ('write_file', 'edit_file', 'run_shell'):
                # The folder may have changed: looking again and running again are meaningful now.
                self.seen = {k for k in self.seen if k[0] not in ('list_dir', 'read_file', 'run_shell') or k == key}
        self.emit('observation', ('OK ' if ok else 'Error ') + result)
        self.messages.append({'role': 'tool', 'content': result, 'tool_call_id': call['id']})
        return ok, result

    # ---- one reply -----------------------------------------------------------------------------------------------------
    def reply(self, budget=None, **options):
        answer = self.backend.complete(self.messages, self.effort, budget or self.budget, self.emit, **options)
        self.emit('end', '')
        self.usage.update(answer.usage)
        if len(answer.calls) > CALLS_AT_ONCE:
            raise HarnessError('The model requested more than four tools in one reply.')
        return answer

    def record(self, answer, calls=()):
        row = {'role': 'assistant', 'content': answer.content, 'effort': self.effort if answer.reasoning else 'off',
               'reasoning': answer.reasoning}
        if answer.reasoning_details:
            row['reasoning_details'] = answer.reasoning_details
        if calls:
            row['tool_calls'] = calls
        self.messages.append(row)

    def draft(self, path, attempt, error, original):
        """The contents of one file, asked for as a plain code block outside the tool format."""
        suffix = _suffix(path)
        request = self.plan.request
        if suffix in PROSE and original is None and GIVEN.search(request) and not attempt:
            # Given text is copied well by the tool call MP-02 was trained on.
            answer = self.hidden(self.messages, opening=('write_file', {'path': path}, 'content'))
            call = answer.calls[0] if answer and answer.calls else None
            content = call['arguments'].get('content') if call and call['name'] == 'write_file' else None
            if isinstance(content, str) and content.strip():
                return content
        fence = '```' + LANGUAGE.get(suffix, '') + '\n'
        parts = []
        if original is not None:
            for name, text in self.contents.items():
                if name != path and not error:
                    parts.append(f'{name}:\n\n```{LANGUAGE.get(_suffix(name), "")}\n{text.rstrip()}\n```')
            parts.append(f'{path}:\n\n{fence}{original.rstrip()}\n```')
        parts.append(request)
        if error:
            parts.append(error)
        if original is not None:
            parts.append(f'Corrected {path}:')
        answer = self.hidden([{'role': 'user', 'content': '\n\n'.join(parts)}], start=fence, tools=False,
                             until=DRAFT_END, temperature=DRAFTS[attempt])
        if answer is None or (suffix not in PROSE and LOOP.search(answer.content[-600:])):
            return None
        body = FENCE_END.split(answer.content.partition('\n')[2], maxsplit=1)[0]
        body = _unloop(body) if suffix in PROSE else body
        return body.rstrip() + '\n' if body.strip() else None

    def hidden(self, messages, **options):
        """A reply that is not shown: its text becomes a file, which is."""
        try:
            answer = self.backend.complete(messages, 'off', min(self.budget or DRAFT_TOKENS, DRAFT_TOKENS),
                                           lambda *_: None, **options)
        except IncompleteGeneration:
            return None
        self.usage.update(answer.usage)
        return answer

    def make(self, path, original=None, error=''):
        """Write one file and check it, drafting it again while it fails. Returns whether a file was saved."""
        saved, tried, started = False, set(), time.monotonic()
        for attempt in range(len(DRAFTS)):
            if attempt and time.monotonic() - started > DRAFT_SECONDS:
                break
            self.emit('busy', f'Trying {path} again…' if tried else f'Writing {path}…')
            content = self.draft(path, attempt, error, original)
            if content is None or content in tried or (original is not None and self.unusable(content, original)):
                continue
            tried.add(content)
            ok, result = self.use('write_file', {'path': path, 'content': content})
            if not ok and path not in self.sandbox.problems:
                return saved                        # not saved at all, for example because the folder is full
            saved = True
            last = path == (self.plan.create or [path])[-1]         # run the result once all its files are there
            problem = result if not ok else self.verify(path) if last else ''
            self.failed = path if problem else '' if self.failed == path else self.failed
            self.problem = _last_error(problem) if not ok else problem
            if not problem:
                break
            if original is not None:
                error = self.problem
        if original is not None and saved and self.failed:
            self.use('write_file', {'path': path, 'content': original})
        return saved

    # ---- the turn ------------------------------------------------------------------------------------------------------
    def look(self, plan):
        looked = False
        for path in plan.present[:3]:
            text = _text(self.sandbox.root / path)
            if text is not None and text.count('\n') < READ_LINES:
                self.contents[path] = text
                self.use('read_file', {'path': path})
                looked = True
        if not looked and not plan.create and any(self.sandbox.root.iterdir()):
            self.use('list_dir', {'path': '.'})

    def unusable(self, content, original):
        """A new version that changes nothing, or that drops functions or most of the file without being asked to."""
        if content.strip() == original.strip():
            return True
        if REMOVE.search(self.plan.request):
            return False
        return bool(set(DEFINED.findall(original)) - set(DEFINED.findall(content))) \
            or content.count('\n') * 2 < original.count('\n')

    def verify(self, target):
        """Run the result when the request asks for that. Returns what went wrong, or nothing."""
        command = self.plan.command(target)
        if not command:
            return ''
        self.seen = {k for k in self.seen if k[0] != 'run_shell'}
        ok, result = self.use('run_shell', {'command': command})
        self.ran = command, ok, result
        if ok:
            printed = result.partition('stdout:')[2].strip()
            return '' if printed or not PRINTS.search(self.plan.request) else 'the program printed nothing'
        return '' if INCONCLUSIVE.search(result) else _last_error(result)

    def plan_and_do(self):
        """The part the harness can plan. Returns True when only the closing answer is left."""
        plan = self.plan
        self.look(plan)
        if plan.create:
            return all([self.make(path) for path in plan.create])
        original = self.contents.get(plan.change)
        if original is None:
            return False
        error = self.verify(plan.change) if plan.runs else ''
        if error:
            self.failed, self.problem = plan.change, error
        return self.make(plan.change, original, error) or bool(error)

    def go(self, request):
        self.plan = Plan(request, self.sandbox.root)
        if self.local and self.plan_and_do():
            return self.say(self.report())
        if not self.local and any(self.sandbox.root.iterdir()):
            self.use('list_dir', {'path': '.'})
        for _ in range(self.steps):
            try:
                answer = self.reply()
            except IncompleteGeneration as error:
                self.emit('end', '')
                self.emit('status', str(error))
                break
            if not answer.calls:
                if not answer.content:
                    break
                self.record(answer)
                self.note(answer)
                return answer.content, dict(self.usage)
            calls = [{'id': call.get('id') or f'call_{uuid.uuid4().hex}', 'name': call['name'],
                      'arguments': call['arguments']} for call in answer.calls]
            self.record(answer, calls)
            for call in calls:
                ok, _ = self.run(call)
                if call['name'] == 'run_shell':
                    self.failed = '' if ok else str(call['arguments'].get('command', ''))
            if self.repeats >= 2:
                self.emit('status', 'The model repeated the same step, so it was asked for its answer.')
                break
        else:
            self.emit('status', f'Stopped after {self.steps} steps.')
        return self.close()

    def close(self):
        """The last reply: text only. If the model has nothing to say, the harness reports what was done."""
        answer = None
        try:
            answer = self.reply(tools=False)
        except IncompleteGeneration:
            self.emit('end', '')
        if answer is None or not answer.content.strip() or answer.calls:
            return self.say(self.summary())
        self.record(answer)
        self.note(answer)
        return answer.content, dict(self.usage)

    def note(self, answer=None):
        """Say so when the work did not pass its check, whatever the reply claims."""
        if self.failed:
            self.emit('status', f'Not working yet: the last check ({self.failed[:80]}) failed. Open the step above to see why.')
        if answer is not None and answer.finish_reason in ('length', 'context'):
            self.emit('status', 'The reply reached the length limit.' if answer.finish_reason == 'length'
                      else 'The reply reached the model’s context limit.')

    def say(self, text):
        """End the turn with a reply the harness wrote."""
        self.emit('reply', text)
        self.emit('end', '')
        self.messages.append({'role': 'assistant', 'content': text, 'effort': 'off', 'reasoning': ''})
        return text, dict(self.usage)

    def report(self):
        """What the planned work came to, taken from the tool results."""
        files = ', '.join(f'`{path}`' for path in self.plan.create or [self.plan.change])
        if self.failed:
            shown = f'\n\n```\n{self.problem}\n```'
            if self.plan.create:
                which = 'it' if len(self.plan.create) == 1 else f'`{self.failed}`'
                return f'I saved {files}, but {which} does not work yet.{shown}'
            return f'I could not fix {files}, so the file is as it was. The last check failed with this:{shown}'
        text = ('Created ' if self.plan.create else 'Changed ') + files
        if not self.ran or not self.ran[1]:
            return text + '.' + (' I could not test it here: it waits for input or needs something the sandbox does not have.' if self.ran else '')
        printed = self.ran[2].partition('stdout:')[2].partition('\nstderr:')[0].strip('\n')
        if not printed.strip():
            return f'{text} and ran `{self.ran[0]}`. It finished without printing anything.'
        lines = printed.splitlines()
        shown = '\n'.join(lines[:30]) + ('\n…' if len(lines) > 30 else '')
        return f'{text} and ran `{self.ran[0]}`. It printed:\n\n```output\n{shown}\n```'

    def summary(self):
        done = []
        for event in self.sandbox.history[-40:]:
            path = str(event['arguments'].get('path', '')) if isinstance(event['arguments'], dict) else ''
            if event['ok'] and event['name'] in ('write_file', 'edit_file') and path not in done:
                done.append(path)
        if not done:
            return 'I did not get this done. No file was changed.'
        return 'Saved ' + ', '.join(f'`{path}`' for path in done) + '.'


def _suffix(path):
    return '.' + path.rpartition('.')[2].lower()


def _text(path):
    try:
        return path.read_text(encoding='utf-8') if path.stat().st_size <= 65_536 else None
    except (OSError, UnicodeError):
        return None


def _last_error(result):
    """The failing line and the message, from the end of a traceback or from a compiler's output."""
    lines = [line for line in result.partition('stderr:')[2].strip().splitlines() if line.strip()]
    if not lines:
        lines = result.splitlines()[1:] or [result]
    places = [i for i, line in enumerate(lines) if line.startswith('  File ')]
    if places and places[-1] + 1 < len(lines):
        return f'This line fails: {lines[places[-1] + 1].strip()}\n{lines[-1].strip()}'[:400]
    start = next((i for i, line in enumerate(lines) if 'error' in line.lower()), 0)
    return 'Error: ' + '\n'.join(lines[start:start + 4])[:400]


def _unloop(text):
    """A list that starts to repeat itself ends before the first repeated line."""
    seen, kept = set(), []
    for line in text.splitlines():
        key = line.strip().lower()
        if len(key) > 3 and key in seen:
            break
        seen.add(key)
        kept.append(line)
    return '\n'.join(kept)


def agent_turn(backend, sandbox, messages, effort, budget, emit, steps=STEPS):
    request = next((m['content'] for m in reversed(messages) if m['role'] == 'user'), '')
    return Agent(backend, sandbox, messages, effort, budget, emit, steps).go(request)
