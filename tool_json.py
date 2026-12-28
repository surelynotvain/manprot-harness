"""Recover a tool call whose JSON is almost right. Small models often forget to escape a quote inside a string."""
import json
import re

# The text arguments of each tool, in the order the model writes them.
ARGUMENTS = {
    'write_file': ('path', 'content'), 'edit_file': ('path', 'old_text', 'new_text'), 'run_shell': ('command',),
    'read_file': ('path',), 'list_dir': ('path',), 'web_search': ('query',), 'web_fetch': ('url',),
    'calculator': ('expression',),
}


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
