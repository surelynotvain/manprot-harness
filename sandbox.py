"""The workspace a chat works in: a folder, the tools that act on it, and the limits on both."""

from __future__ import annotations

from contextlib import contextmanager
import glob
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile
import time
import uuid

from rl.tools import ToolSandbox

import calculator
from common import WEB_TOOLS
import library
from providers import HarnessError
import web_tools


# What one command the model runs may use, and what its folder may hold. The first four are set in rl/tools.py
# (systemd-run and prlimit); the folder limits are kept here.
LIMITS = {'seconds': 5, 'memory': '1 GB', 'processes': 24, 'file': '1 MiB', 'folder': '256 MB', 'entries': 20_000}
WORKSPACE_BYTES = 256 << 20
WORKSPACE_ENTRIES = LIMITS['entries']
# What a web tool answers in a chat whose web access is switched off.
WEB_OFF = ('Error: web access is turned off in this chat, so nothing was searched or fetched. '
           'Answer from what you already know, and say that you could not check it online.')
# Fedora's crash reporter hooks into Python and complains about its own missing settings inside the sandbox.
NOISE = re.compile(r"^Can't open '/etc/abrt/[^\n]*\n?", re.M)


def quiet(text):
    return NOISE.sub('', text)


def scratch():
    """Where chat workspaces are made: on disk. /tmp is memory on many systems, and files a runaway command
    leaves behind should not be able to use it up."""
    return '/var/tmp' if os.path.isdir('/var/tmp') and os.access('/var/tmp', os.W_OK | os.X_OK) else None


class HarnessSandbox(ToolSandbox):
    workspace_scope = os.environ.get('MANPROT_HARNESS_SCOPE')
    _slices = set()                 # the systemd slices of the workspaces whose commands can be ended

    def __init__(self, *, public_web=False, cancellable=False, **kwargs):
        """cancellable: cancel() ends a command that is running, instead of leaving it until its time limit."""
        self._slice, self.canceled = '', False
        if cancellable and not self.workspace_scope and shutil.which('systemctl'):
            # rl/tools.py binds each command to this unit. systemd starts it with the first command, and stopping it
            # stops the command at once.
            self._slice = self.workspace_scope = f'manprot{uuid.uuid4().hex[:16]}.slice'
        self._folder = None
        self.preview_key = uuid.uuid4().hex   # invalidate all old file views on a chat switch
        self.guarded = bool(kwargs.get('limit_processes'))     # interactive use: the folder is on disk and capped
        if self.guarded and kwargs.get('root_dir') is None:
            self._folder = tempfile.TemporaryDirectory(prefix='manprot-harness-', dir=scratch())
            kwargs['root_dir'] = self._folder.name
        super().__init__(**kwargs)
        self.public_web = public_web
        self.verify_writes = False      # Agent mode: read a written file back and check that it parses
        self.problems = {}              # path -> why the version saved last does not parse
        self.library = False            # a chat: the model also sees its own files, see library.py
        self.personal = False           # it was shown something the user wrote there
        self.fixtures = kwargs.get('web_docs') is not None      # a generated task brings its own offline pages
        self.request = ''               # the user's request and the last search query: they pick the relevant
        self.query = ''                 # part of a long page
        self.linux = None               # the model's own Linux, where its commands run when it is set up (testground.py)
        self.stopped = lambda: False    # the user pressed Stop
        self.page_chars = None          # how much of a fetched page the model in use is given

    def execute(self, name, arguments):
        if self.library and isinstance(arguments, dict):
            return self._from_home(name, arguments)
        return self._execute(name, arguments)

    @property
    def roomy(self):
        """The model in use can read more than MP-02, whose results keep the lengths it was trained with."""
        return (self.page_chars or 0) > web_tools.LOCAL_PAGE_CHARS

    def _execute(self, name, arguments):
        # rl/tools.py cuts every result at 4,000 characters, wherever that is. These two keep to a length themselves.
        whole = {'read_file': self._read_whole} if self.roomy else {}
        if self.public_web:
            whole.update(web_search=self._tool_web_search, web_fetch=self._tool_web_fetch)
        if name in whole and isinstance(arguments, dict):
            try:
                out = whole[name](**arguments)
            except TypeError as error:
                out = f'Error: invalid arguments for {name}: {error}'
            except Exception as error:
                out = f'Error: {error}' if self.roomy else f'Error: {type(error).__name__}: {error}'
            return self._record(name, arguments, out, not out.startswith('Error:'))
        if name != 'calculator':
            return super().execute(name, arguments)
        if not isinstance(arguments, dict) or set(arguments) - {'expression'}:
            ok, out = False, 'Error: calculator takes one argument, expression.'
        else:
            out = calculator.calculate(arguments.get('expression', ''))
            ok = not out.startswith('Error')
        self.history.append({'name': name, 'arguments': arguments, 'ok': ok, 'output': out})
        return ok, out

    # ---- the model's own files ---------------------------------------------------------------------------------------
    def _from_home(self, name, arguments):
        """Show the library and the workspace as one place: ls lists both, and only current-sandbox can be written."""
        path = arguments.get('path', '.')
        command = arguments.get('command')
        if name == 'run_shell' and isinstance(command, str):
            simple = re.fullmatch(r'\s*(ls|cat)((?:\s+-[A-Za-z]+)*)(?:\s+([\w./-]+))?\s*', command)
            target = os.path.normpath(simple.group(3) or '.') if simple else ''
            if simple and simple.group(1) == 'ls' and target == '.':
                path, name, arguments = '.', 'list_dir', {}
            elif simple and simple.group(3) and self._library_path(target):
                path, name = target, 'list_dir' if simple.group(1) == 'ls' else 'read_file'
                arguments = {'path': path}
            elif re.search(rf'(?<![\w./-])(?:\./)?{library.SANDBOX}/', command) and not (self.root / library.SANDBOX).exists():
                # Commands already start inside current-sandbox.
                command = re.sub(rf'(?<![\w./-])(?:\./)?{library.SANDBOX}/', './', command)
                return self._execute(name, {**arguments, 'command': command})
        if name not in ('list_dir', 'read_file', 'write_file', 'edit_file') or not isinstance(path, str):
            return self._execute(name, arguments)
        path = os.path.normpath(path or '.')
        if name == 'list_dir' and path == '.':
            return self._record(name, arguments, self._home())
        parts = Path(path).parts
        if parts and parts[0] == library.SANDBOX and not (self.root / library.SANDBOX).exists():
            return self._execute(name, {**arguments, 'path': '/'.join(parts[1:]) or '.'})
        if not self._library_path(path):
            return self._execute(name, arguments)
        if name in ('write_file', 'edit_file'):
            return self._record(name, arguments, f'Error: {parts[0]} is read-only. Save files in {library.SANDBOX}.')
        if library.locate(path) is None:
            return self._record(name, arguments, f'Error: {path} was not found. Use list_dir on {parts[0]}.')
        self.personal = self.personal or library.personal(path)
        ok, out = ToolSandbox(library.folder()).execute(name, {**arguments, 'path': path})
        return self._record(name, arguments, out, ok)

    def _library_path(self, path):
        """The user's own folder of the same name in this chat comes first."""
        parts = Path(path).parts
        first = parts[0] if parts else ''
        return first in (*library.FOLDERS, *library.CORE) and not (self.root / first).exists()

    def _home(self):
        ok, own = self._execute('list_dir', {'path': '.'})
        self.history.pop()
        own = [] if not ok or own == '(empty directory)' else own.splitlines()
        rows = [name for name in library.CORE if library.locate(name)]
        rows += [f'{library.SANDBOX}/' + ('' if own else ' (empty)'), *(f'{library.SANDBOX}/{row}' for row in own)]
        return '\n'.join(rows + [f'{name}/' for name in library.FOLDERS if library.locate(name)])

    def _record(self, name, arguments, out, ok=None):
        ok = not out.startswith('Error') if ok is None else ok
        self.history.append({'name': name, 'arguments': arguments, 'ok': ok, 'output': out})
        return ok, out

    # ---- ending a command ----------------------------------------------------------------------------------------------
    @staticmethod
    def _stop_units(units):
        if units:
            subprocess.run(['systemctl', '--user', 'stop', '--no-block', *units], stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)

    def run_workspace_command(self, argv):
        if self.canceled:
            return subprocess.CompletedProcess(argv, 130, '', 'Stopped.')
        if self._slice:
            self._slices.add(self._slice)
        return super().run_workspace_command(argv)

    def cancel(self):
        """End the command that is running, if any, and start no other."""
        self.canceled = True
        if self._slice in self._slices:
            self._stop_units([self._slice])

    @classmethod
    def end_all(cls):
        """End the commands of every workspace: this program is about to stop."""
        cls._stop_units(sorted(cls._slices))

    def close(self):
        super().close()
        if self._slice in self._slices:
            self._slices.discard(self._slice)
            self._stop_units([self._slice])
        if self._folder is not None:
            self._folder.cleanup()
            self._folder = None

    def _offline(self):
        """Tasks and training runs read their fixed offline pages. A chat with web access off reads nothing."""
        return self.fixtures or not self.guarded

    @property
    def web_off(self):
        """A chat whose web access the user switched off."""
        return not self.public_web and not self._offline()

    def _tool_web_search(self, query, offset=0):
        if self.public_web:
            if isinstance(query, str):
                self.query = query
            return web_tools.search(query, offset, 450, 9000) if self.roomy else web_tools.search(query, offset, 240, 3900)
        return super()._tool_web_search(query) if self._offline() else WEB_OFF

    def _tool_web_fetch(self, url):
        if self.public_web:
            return web_tools.fetch(url, f'{self.request} {self.query}', self.page_chars)
        return super()._tool_web_fetch(url) if self._offline() else WEB_OFF

    def _read_whole(self, path, start_line=1, end_line=None):
        """read_file for a model with more room: whole lines, and what to ask for to read on."""
        start = max(1, int(start_line or 1))
        text = self._tool_read_file(path, start, int(end_line or start + 399))
        if text.startswith('Error:') or text == '(empty file)':
            return text
        lines, shown, used = text.split('\n'), [], 0
        for line in lines:
            if shown and used + len(line) > 9000:
                break
            shown.append(line[:4000] + ('…' if len(line) > 4000 else ''))
            used += len(shown[-1]) + 1
        total = len(self._safe_path(path).read_text(encoding='utf-8', errors='replace').splitlines())
        last = start + len(shown) - 1
        more = last < total and (len(shown) < len(lines) or not end_line)
        return '\n'.join(shown) + (f'\n[The file has {total:,} lines. To read on, call read_file with start_line {last + 1}.]' if more else '')

    # ---- the folder's size ---------------------------------------------------------------------------------------
    def _entries(self):
        """Every file and folder inside the workspace with its size. Links are counted, never followed."""
        sizes = {}
        for parent, folders, names in os.walk(self.root):
            for name in (*folders, *names):
                path = os.path.join(parent, name)
                try:
                    info = os.lstat(path)
                except OSError:
                    continue
                folder = stat.S_ISDIR(info.st_mode)         # a link to a folder is a file here
                sizes[path] = (0 if folder else info.st_size, folder)
        return sizes

    def _trim(self, before):
        """After a command: if the folder is over its limits, delete what that command made or enlarged."""
        after = self._entries()
        total = sum(size for size, _ in after.values())
        if total <= WORKSPACE_BYTES and len(after) <= WORKSPACE_ENTRIES:
            return ''
        fresh = [path for path, (size, folder) in after.items()
                 if not folder and (path not in before or before[path][0] < size)]
        fresh.sort(key=lambda path: after[path][0], reverse=True)
        removed, count = 0, len(after)
        for path in fresh:
            if total <= WORKSPACE_BYTES and count <= WORKSPACE_ENTRIES:
                break
            try:
                os.unlink(path)             # removes a link itself, never what it points to
            except OSError:
                continue
            total -= after[path][0]
            count -= 1
            removed += 1
        if count > WORKSPACE_ENTRIES:       # then folders the command made, deepest first, once they are empty
            for path in sorted((p for p, (_, folder) in after.items() if folder and p not in before),
                               key=len, reverse=True):
                if count <= WORKSPACE_ENTRIES:
                    break
                try:
                    os.rmdir(path)
                except OSError:
                    continue
                count -= 1
                removed += 1
        return (f'note: the workspace is limited to {LIMITS["folder"]} and {WORKSPACE_ENTRIES:,} files and folders, '
                f'so {removed:,} that this command made {"was" if removed == 1 else "were"} removed.')

    def _tool_run_shell(self, command):
        if not self.guarded:
            return super()._tool_run_shell(command)
        before = self._entries()
        linux = self.linux is not None and self.linux.ready
        started = time.monotonic()
        out, notes = self._in_linux(command) if linux else (quiet(super()._tool_run_shell(command)), [])
        out = re.sub(r'\n+stderr:\n\s*\Z', '', out + '\n').rstrip('\n')
        elapsed = time.monotonic() - started
        code = re.match(r'(?:Error: )?exit_code=(\d+)', out)
        code = int(code.group(1)) if code else 0
        if linux:
            if code == 137 and not notes:
                notes.append(f'note: the command was killed, most likely for using over {self.linux.memory} GB of memory.')
        elif code and elapsed >= LIMITS['seconds'] - 0.2:
            notes.append(f'note: the command was stopped at the {LIMITS["seconds"]} second limit.')
        elif code == 153:
            notes.append(f'note: the command was stopped after writing more than {LIMITS["file"]} to one file or as output.')
        elif code == 137:
            notes.append(f'note: the command was killed for using over 4 seconds of processor time or {LIMITS["memory"]} of memory.')
        trimmed = self._trim(before)
        if trimmed:
            notes.append(trimmed)
        if len(out) + sum(map(len, notes)) > 3800:      # much output: its beginning, and the error message in any case
            shown, mark, wrong = out.partition('\nstderr:\n')
            wrong = wrong if len(wrong) <= 1500 else '…' + wrong[-1500:]
            room = 3700 - len(wrong) - sum(map(len, notes))
            if len(shown) > room:
                shown = shown[:room] + '\n...[truncated]'
            out = shown + mark + wrong
        if not notes:
            return out
        notes = '\n'.join(notes)
        if len(out) + len(notes) > 3900:      # the caller cuts a result at 4,000 characters: keep the notes in view
            out = out[:3880 - len(notes)] + '\n...[truncated]'
        return f'{out}\n{notes}'

    def _in_linux(self, command):
        def full():
            return sum(size for size, _ in self._entries().values()) > WORKSPACE_BYTES
        code, shown, wrong, why = self.linux.run(command, self.root, self.stopped, full)
        out = f"{'Error: ' if code else ''}exit_code={code}\n" + (f'stdout:\n{shown}' if shown else '') + (f'\nstderr:\n{wrong}' if wrong else '')
        return out.strip(), [f'note: the command was {why}.'] if why else []

    def _tool_write_file(self, path, content):
        if self.guarded and isinstance(content, str):
            entries = self._entries()
            if (sum(size for size, _ in entries.values()) + len(content.encode('utf-8')) > WORKSPACE_BYTES
                    or len(entries) >= WORKSPACE_ENTRIES):
                return f'Error: the workspace is full ({LIMITS["folder"]} or {WORKSPACE_ENTRIES:,} files). Delete files first.'
        result = super()._tool_write_file(path, content)
        if self.verify_writes and not result.startswith('Error'):
            if self._safe_path(path).read_bytes() != content.encode('utf-8'):
                return 'Error: the saved file differs from the requested content. Read it and retry.'
            return self._parsed(path, result)
        return result

    def _tool_edit_file(self, path, old_text, new_text):
        if not self.verify_writes:
            result = super()._tool_edit_file(path, old_text, new_text)
            if self.roomy and result.startswith('Error: old_text not found'):
                result += '. Read the file again and copy the text exactly, without the line numbers.'
            return result
        p = self._safe_path(path)
        if not p.is_file():
            return f'Error: {path} does not exist. To create it call write_file with path and content.'
        if p.stat().st_size > 1_048_576:
            return 'Error: file exceeds 1 MiB.'
        expected = p.read_text(encoding='utf-8').replace(old_text, new_text, 1)
        result = super()._tool_edit_file(path, old_text, new_text)
        if result.startswith('Error'):
            return result
        if self._safe_path(path).read_bytes() != expected.encode('utf-8'):
            return 'Error: the saved edit could not be verified.'
        return self._parsed(path, result)

    # How to parse a file without running it, by its ending.
    PARSERS = {
        '.py': ['python3', '-c', 'import ast, sys\ntry:\n    ast.parse(open(sys.argv[1]).read())\nexcept SyntaxError as e:\n'
                                 '    sys.exit(f"line {e.lineno}: {e.msg}: {(e.text or str()).strip()}")'],
        '.json': ['python3', '-c', 'import json, sys\ntry:\n    json.load(open(sys.argv[1]))\nexcept ValueError as e:\n    sys.exit(str(e))'],
        '.c': ['gcc', '-fsyntax-only', '-fno-diagnostics-show-caret'], '.h': ['gcc', '-fsyntax-only', '-fno-diagnostics-show-caret'],
        '.js': ['node', '--check'], '.mjs': ['node', '--check'], '.sh': ['bash', '-n'],
    }

    def _parsed(self, path, result):
        """After a write in Agent mode: the usual result, or what is wrong with the saved file."""
        self.problems.pop(path, None)
        saved = self._safe_path(path)
        cache = saved.parent / '__pycache__'
        if saved.suffix == '.py' and cache.is_dir() and not cache.is_symlink():
            # Python trusts its cache when size and second match, so a quick fix like - to + would not take effect.
            for old in cache.glob(f'{glob.escape(saved.stem)}.*.pyc'):
                old.unlink()
        parser = self.PARSERS.get(Path(path).suffix.lower())
        if parser is None:
            return result
        done = self.run_workspace_command(['/usr/bin/env', *parser, f'./{path}'])
        if done.returncode in (0, 124, 125, 126, 127):      # fine, or the program that parses it is not available
            return result
        reason = '\n'.join(quiet(done.stderr or done.stdout).strip().splitlines()[:6])[:600]
        self.problems[path] = reason or 'it does not parse'
        return f'Error: {path} was saved, but it has a syntax error.\n{self.problems[path]}'


@contextmanager
def workspace(task=None, imports=(), interactive=False, public_web=False, root=None, seed=True, cancellable=False):
    sandbox = HarnessSandbox(root_dir=root, web_docs=task.web_docs if task else None, cancellable=cancellable,
                             limit_processes=interactive, public_web=public_web and task is None)
    try:
        for path, content in (task.files.items() if task and seed else ()):
            sandbox._tool_write_file(path, content)
        for file in imports:
            file = Path(file)
            if file.is_symlink() or not file.is_file() or file.stat().st_size > 64_000:
                raise HarnessError(f'Import a regular UTF-8 file of up to 64 KB: {file}')
            target = sandbox._safe_path(file.name)
            if target.exists():
                raise HarnessError(f'Workspace already has a file called {file.name}.')
            try:
                sandbox._tool_write_file(file.name, file.read_text(encoding='utf-8'))
            except UnicodeError:
                raise HarnessError(f'Cannot import {file}: expected UTF-8 text.') from None
        yield sandbox
    finally:
        sandbox.close()


def export_workspace(sandbox, destination):
    destination = Path(destination).expanduser().resolve()
    if destination.exists():
        raise HarnessError('Choose a new directory for the workspace export.')
    files = []
    for path in sorted(sandbox.root.rglob('*')):
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_048_576:
            continue
        try:
            content = path.read_text(encoding='utf-8')
        except UnicodeError:
            continue
        if '\x00' not in content:
            files.append((path.relative_to(sandbox.root), content))
    destination.mkdir(parents=True, exist_ok=False)
    for relative, content in files:
        path = destination / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding='utf-8')
    return len(files)
