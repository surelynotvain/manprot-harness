"""Recover a tool call whose JSON is almost right, or that was written into the reply as text. Small models often do either."""
import ast
import json
import re
import shlex

# The text arguments of each tool, in the order the model writes them.
ARGUMENTS = {
    'write_file': ('path', 'content'), 'edit_file': ('path', 'old_text', 'new_text'), 'run_shell': ('command',),
    'read_file': ('path',), 'list_dir': ('path',), 'web_search': ('query',), 'web_fetch': ('url',),
    'calculator': ('expression',),
}

TAKES = {**ARGUMENTS, 'read_file': ('path', 'start_line', 'end_line'), 'web_search': ('query', 'offset')}
# What models that learned other tools call these arguments.
ALSO = {
    'path': ('file_path', 'filepath', 'file', 'filename', 'file_name', 'directory', 'dir', 'folder'), 'content': ('contents', 'text', 'file_text', 'file_content', 'code'),
    'old_text': ('old_string', 'old_str', 'old', 'search'), 'new_text': ('new_string', 'new_str', 'new', 'replace', 'replacement'),
    'command': ('cmd', 'commands', 'script', 'code'), 'query': ('q', 'queries', 'search_query', 'search_queries', 'search'), 'url': ('urls', 'link', 'uri', 'address', 'href'),
    'expression': ('expr', 'input', 'equation', 'calculation', 'formula'), 'start_line': ('start', 'from_line', 'line_start'), 'end_line': ('end', 'to_line', 'line_end'),
}


def tidy(name, given):
    """The arguments under the names this harness uses, without empty and unknown ones, which would only fail the call."""
    if name not in TAKES or not isinstance(given, dict):
        return given
    given = {key: value for key, value in given.items() if value is not None}
    out = {}
    for key in TAKES[name]:
        value = next((given[k] for k in (key, *ALSO.get(key, ())) if k in given), None)
        if value is None:
            continue
        if key in ('start_line', 'end_line', 'offset'):
            if isinstance(value, str) and value.strip().isdigit() or isinstance(value, float):
                value = int(value)
        elif isinstance(value, list) and value and all(isinstance(v, str) for v in value) and key in ('query', 'url', 'command', 'path'):
            value = ' '.join(value) if key == 'query' else shlex.join(value) if key == 'command' and len(value) > 1 else value[0]
        elif key == 'content' and not isinstance(value, str):
            value = json.dumps(value, ensure_ascii=False, indent=2)         # a JSON file given as an object
        out[key] = value
    return out


def _text(raw):
    """The value of a string literal's inside, whose quotes may not be escaped."""
    escaped = re.sub(r'(?<!\\)((?:\\\\)*)"', r'\1\\"', raw)
    try:
        return json.loads(f'"{escaped}"', strict=False)
    except ValueError:
        return None


def repair(raw):
    """{'name', 'arguments'} for a broken call that can only be read one way, else None."""
    try:
        call = json.loads(raw, strict=False)        # raw line breaks inside a string
        if isinstance(call, dict) and isinstance(call.get('name'), str) and isinstance(call.get('arguments'), dict):
            return {'name': call['name'], 'arguments': call['arguments']}
    except ValueError:
        pass
    head = re.match(r'\s*\{\s*"name"\s*:\s*"(\w+)"\s*,\s*"arguments"\s*:\s*\{', raw)
    if not head or head.group(1) not in ARGUMENTS:
        return None
    keys = ARGUMENTS[head.group(1)]
    pattern = r'\s*,\s*'.join(rf'"{key}"\s*:\s*"(.*)"' for key in keys)
    body = re.fullmatch(rf'\s*{pattern}\s*\}}\s*\}}?\s*', raw[head.end():], re.S)
    if not body:
        return None
    values = [_text(value) for value in body.groups()]
    if any(value is None for value in values):
        return None
    return {'name': head.group(1), 'arguments': dict(zip(keys, values))}


# ---- calls written as text -------------------------------------------------------------------------------------------
# Models without native tool support, and small ones that forget it, write the call into their reply. Each of these
# opens such a call, with what closes it.
MARKS = {'<|tool_call|>': '<|/tool_call|>', '<tool_call>': '</tool_call>', '<|tool_call_start|>': '<|tool_call_end|>',
         '<function_call>': '</function_call>', '<tool_code>': '</tool_code>', '[TOOL_CALLS]': None, '<function=': None, '```': '```'}
NAMES, VALUES = ('name', 'tool', 'tool_name', 'function'), ('arguments', 'parameters', 'args', 'input')
LANGUAGES = ('', 'json', 'tool_call', 'tool_code', 'tool')      # of a code block that can be a call
_XML = re.compile(r'<function=([\w.:-]+)>(.*?)(?:</function>|\Z)', re.S)
_XML_VALUE = re.compile(r'<parameter=([\w-]+)>\n?(.*?)\n?(?:</parameter>|(?=<parameter=)|\Z)', re.S)


def _known(name, strict=True):
    """The harness's name of a tool, whatever is written before it (functions.write_file), or None. Not strict: any name,
    so the model is told which tools there are."""
    name = re.split(r'[.:]', name)[-1].strip() if isinstance(name, str) else ''
    return name if name in ARGUMENTS or not strict and re.fullmatch(r'\w[\w-]*', name) else None


def arguments(raw, name=''):
    """The arguments of a call as an object, or None. raw is what a provider sent: JSON text, sometimes empty, sometimes
    JSON inside a JSON string, sometimes with unescaped quotes."""
    if isinstance(raw, dict):
        return raw
    if raw is None or not str(raw).strip():
        return {}
    for _ in range(2):
        try:
            raw = json.loads(raw, strict=False)
        except ValueError:
            break
        if isinstance(raw, dict):
            return raw
        if not isinstance(raw, str):
            return None
    fixed = repair(json.dumps({'name': name, 'arguments': 0})[:-2] + raw + '}') if isinstance(raw, str) else None
    return fixed and fixed['arguments']


def _object(value, strict):
    """{'name', 'arguments'} from the forms models use for a call, or None."""
    if not isinstance(value, dict):
        return None
    inner = value.get('function')
    if isinstance(inner, dict):
        value = inner
    name = next((_known(value[key], strict) for key in NAMES if _known(value.get(key), strict)), None)
    if not name:
        return None
    given = next((value[key] for key in VALUES if key in value), {})
    given = arguments(given, name)
    return None if given is None else {'name': name, 'arguments': given}


def _python(text):
    """Calls written as Python: [read_file(path="a.py"), list_dir()]"""
    try:
        tree = ast.parse(text.strip(), mode='eval').body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    out = []
    for node in tree.elts if isinstance(tree, (ast.List, ast.Tuple)) else [tree]:
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'print' and len(node.args) == 1:
            node = node.args[0]                     # Gemma's tool_code prints its call
        if not isinstance(node, ast.Call):
            return None
        name = _known(ast.unparse(node.func))
        if not name or len(node.args) > len(ARGUMENTS[name]):
            return None
        try:
            given = dict(zip(ARGUMENTS[name], map(ast.literal_eval, node.args)))
            given.update({k.arg: ast.literal_eval(k.value) for k in node.keywords if k.arg})
        except (ValueError, TypeError, SyntaxError):
            return None
        out.append({'name': name, 'arguments': given})
    return out or None


def _body(raw, strict=True):
    """The calls in the inside of a mark, or None."""
    raw = raw.strip()
    if not raw:
        return None
    if '<function=' in raw:
        out = []
        for name, inside in _XML.findall(raw):
            if not _known(name, strict):
                return None
            given = {}
            for key, value in _XML_VALUE.findall(inside):
                try:                                # numbers and lists come as JSON, text as it is
                    given[key] = json.loads(value) if key in ('start_line', 'end_line', 'offset') else value
                except ValueError:
                    given[key] = value
            out.append({'name': _known(name, strict), 'arguments': given})
        return out or None
    if raw[0] in '{[':
        try:
            value, end = json.JSONDecoder(strict=False).raw_decode(raw)
            values = [value] if isinstance(value, dict) else value
            while isinstance(value, dict) and raw[end:].strip()[:1] in ('{', ',', ';'):         # one call after another
                raw = raw[end:].strip().lstrip(',;').strip()
                value, end = json.JSONDecoder(strict=False).raw_decode(raw)
                values.append(value)
            calls = [_object(value, strict) for value in values]
            if calls and all(calls):
                return calls
        except ValueError:
            fixed = repair(raw)
            if fixed:
                return [fixed]
    named = re.match(r'([\w.]+)\s*(?:\[ARGS\]\s*)?(\{.*)', raw, re.S)     # Mistral: read_file[ARGS]{"path": "a"}
    if named and _known(named.group(1)):
        given = arguments(named.group(2), _known(named.group(1)))
        return None if given is None else [{'name': _known(named.group(1)), 'arguments': given}]
    return _python(raw)


def find_calls(text):
    """(the reply without them, [{'name', 'arguments'}]) for the tool calls a model wrote into its reply as text.
    Only calls of the harness's own tools count, so an example in an answer stays an example unless it is one of these."""
    calls, rest, at = [], [], 0
    while True:
        found = min(((text.find(mark, at), mark) for mark in MARKS if mark in text[at:]), default=None)
        if not found:
            break
        start, mark = found
        inside = start if mark == '<function=' else start + len(mark)
        end = text.find(MARKS[mark], inside) if MARKS[mark] else -1
        if mark == '<function=' and (closed := text.find('</function>', inside)) >= 0:
            stop = end = closed + len('</function>')
        else:
            stop = end + len(MARKS[mark]) if end >= 0 else len(text)
        raw = text[inside:end if end >= 0 else len(text)]
        if mark == '```':
            language, _, raw = raw.partition('\n') if '\n' in raw else ('', '', raw)
            got = _body(raw) if language.strip().lower() in LANGUAGES else None
        else:
            got = _body(raw, strict=False)
        rest.append(text[at:start] if got else text[at:stop])
        calls += got or []
        at = stop
    rest.append(text[at:])
    if not calls and text.strip()[:1] in ('{', '[') or not calls and re.match(r'\s*\w+\(', text):
        got = _body(text)                           # the whole reply is one call
        if got:
            return '', got
    return ''.join(rest).strip() if calls else text, calls


class Held:
    """Shows a reply while it is written, but keeps back what may turn out to be a tool call."""
    OPEN = re.compile('|'.join(re.escape(mark) for mark in MARKS))
    # A code block or a bare reply is a call only when it starts like one.
    CALL = re.compile(r'[{\[\s]*"(?:%s)"\s*:' % '|'.join((*NAMES, *VALUES, 'type', 'id')))

    def __init__(self, show):
        self.show, self.text, self.shown = show, '', 0

    def _start(self):
        """Where text that must wait begins, or None."""
        if not self.shown and self._may_be(self.text):
            return 0
        for mark in self.OPEN.finditer(self.text, self.shown):
            if mark.group() != '```':
                return mark.start()
            language, line, body = self.text[mark.end():].partition('\n')
            if not line:
                if any(name.startswith(language.strip().lower()) for name in LANGUAGES):
                    return mark.start()
            elif language.strip().lower() in LANGUAGES and self._may_be(body):
                return mark.start()
        for size in range(min(len(self.text) - self.shown, 20), 0, -1):           # the start of a mark at the very end
            if any(mark.startswith(self.text[-size:]) for mark in MARKS):
                return len(self.text) - size
        return None

    def _may_be(self, body):
        body = body.lstrip()
        if body.startswith(('{', '[')):
            return bool(self.CALL.match(body)) or len(body) < 24 and '"' not in body[:-14]
        return not body or bool(re.match(r'(?:print\()?(?:[\w.]*\Z|(?:\w+\.)*(?:%s)\()' % '|'.join(ARGUMENTS), body))

    def add(self, chunk):
        self.text += chunk
        start = self._start()
        self._until(len(self.text) if start is None else start)

    def _until(self, end):
        if end > self.shown:
            self.show(self.text[self.shown:end])
            self.shown = end

    def finish(self, rest):
        """The reply is complete, and rest is what is left of it without the calls."""
        if self.text.startswith(rest) and len(rest) > self.shown:
            self._until(len(rest))
        elif rest == self.text.strip():
            self._until(len(self.text))
        elif rest.startswith(lead := self.text[:self.shown].strip()):       # words after the call
            self.show(rest[len(lead):])
