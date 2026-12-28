"""State and worker of the graphical harness, shared by the desktop app and the web page.

Both send the page's requests to App.get and App.post, and pass on what the hub sends: the desktop over a private pipe
(desktop_worker.py), the browser over a loopback web server (webui.py). One worker thread loads and runs the model.
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
import gc
import hmac
from importlib import metadata
import json
from pathlib import Path
import platform
import secrets
import tempfile
import threading
import time
from urllib.parse import parse_qs
import uuid

from catalog import SessionCatalog
from chat_core import Chat, Interrupted
from commands import COMMANDS
from common import CONTROL, MODES
import model_store
from providers import HarnessError
from sandbox import HarnessSandbox, LIMITS, scratch
from sandbox_check import check_sandbox
import sessions as S
from transcript import Hub


PREFS = S.HOME / 'webui.json'
# Commands the page has its own controls for. They still work when typed, but its command menu leaves them out.
HAS_BUTTON = {'/new', '/clear', '/reset', '/sessions', '/resume', '/rename', '/think', '/memory', '/web', '/workspace', '/exit'}


@dataclass(frozen=True)
class Revision:
    session: str
    index: int
    prompt: str


class App:
    def __init__(self, args, server, token, prefs):
        self.args, self.server, self.token, self.prefs = args, server, token, prefs
        port = server.server_address[1] if server else None
        self.hosts = {f'127.0.0.1:{port}', f'localhost:{port}'}
        self.origins = {f'http://{host}' for host in self.hosts}
        self.hub = Hub()
        self.catalog = SessionCatalog()
        self.state_lock = threading.Lock()      # states reach the page in the order they were read
        self.pending = threading.Condition()
        self.queued: deque[str | Revision] = deque()
        self.model_job = None
        self.model_activity = ''
        self.worker_thread = None
        self.work = threading.Lock()            # protects the chat and its workspace, not model startup
        self.running = ''                       # '', 'prompt', 'switch' or 'task'
        self.question = None
        self.download = None
        self.export = None
        self.export_dir = None
        self.last = None                        # tokens and seconds of the last reply
        self.stopping = False
        self.checkup = {'running': False, 'when': '', 'results': []}     # the sandbox self-check
        self.check_thread = None
        self.engine = runtime_facts()
        self.chat = Chat(args, self.emit, self.ask, self.changed)
        self.chat.on_reply = lambda index: self.hub.actions(self.chat.session, index)
        self.chat.replay_limit = None
        self.chat.announce_setup = False        # the UI shows the chat, device and runtime measurements

    # ---- state -------------------------------------------------------------------------------------------------------
    def installed(self) -> bool:
        release = self.args.release
        return release.is_file() or (release / 'model.safetensors').is_file()

    def state(self) -> dict:
        chat, local = self.chat, self.chat.local
        session = chat.session
        question = self.question
        models = model_store.rows(self.args.release)
        label = next((row['label'] for row in models if row['name'] == self.args.release.name), chat.model_name)
        return {
            'busy': 'Preparing dataset' if self.running == 'task' else chat.busy or self.model_activity,
            'running': self.running,
            'canceling': self.running == 'prompt' and chat.cancel.is_set(),
            'queued': self.pending_messages(),
            'model': {
                'activity': self.model_activity,
                'name': chat.model_name, 'label': label if chat.provider == 'local' else chat.model_name,
                'provider': chat.provider, 'installed': self.installed(),
                'ready': local is not None, 'device': local.device_label() if local else '',
                'gpu': bool(local and local.device.type == 'cuda'),
                'gpu_name': local.gpu_name() if local else '',
                'measured': local.measured if local else None,
                'format': local.FORMAT_NAMES[local.format] if local else '',
                'context': local.network.c.context if local else None,
                'path': str(self.args.release),
                'thinking': (model_store.entry(chat.model_name) or {}).get('thinking') if chat.provider == 'local' else None,
            },
            'device': self.args.device,
            'settings': {**chat.settings(), 'web': bool(chat.sandbox and chat.sandbox.public_web)},
            'thinking_note': chat.thinking_note().strip(),
            'session': {'id': session.id if session else '',
                        'family': session.family if session else '',
                        'title': session.label() if session and (session.title or session.data['transcript']) else ''},
            'tokens': chat.generated,
            'last': self.last,
            'models': models,
            'hub': model_store.hub(),
            'runtime': self.engine,
            'sandbox': {'shell': HarnessSandbox.shell_enabled, 'folder': str(chat.sandbox.root) if chat.sandbox else '', 'limits': LIMITS,
                        'check': self.checkup},
            'download': self.download.progress() if self.download else None,
            'question': ({'id': question['id'], 'prompt': question['prompt'], 'secret': question['secret']}
                         if question else None),
            'home': str(S.HOME),
            'preview': chat.sandbox.preview_key if chat.sandbox else '',
        }

    def changed(self):
        with self.state_lock:
            self.hub.send({'op': 'state', 'state': self.state()})

    def emit(self, kind, text=''):
        # Keep status messages outside a reply out of the transcript.
        if kind == 'status' and self.running != 'prompt':
            self.notice(text)
        else:
            self.hub.emit(kind, text)

    def notice(self, text):
        self.hub.send({'op': 'notice', 'text': CONTROL.sub('', text).strip()})

    def pending_messages(self):
        with self.pending:
            return [item.prompt if isinstance(item, Revision) else item for item in self.queued]

    @contextmanager
    def edit_chat(self):
        if not self.work.acquire(blocking=False):
            if self.running == 'prompt':
                raise HarnessError('Wait for the reply to finish, or stop it first.')
            if self.running == 'task':
                raise HarnessError('The dataset is being prepared. Try again when it is ready.')
            if self.running == 'switch':
                raise HarnessError('Switching models. Try again when the new chat opens.')
            raise HarnessError('The chat is being updated. Try again in a moment.')
        try:
            if self.queued:
                raise HarnessError('A message is queued. Press Stop to cancel it first.')
            if self.model_activity == 'Switching':
                raise HarnessError('Switching models. Try again when the new chat opens.')
            yield
        finally:
            self.work.release()

    def queue_prompt(self, item):
        with self.pending:
            self.queued.append(item)
            self.pending.notify()
        self.changed()

    def prepare_model(self, activity, job):
        with self.pending:
            if self.model_job is not None:
                raise HarnessError('Model setup is already in progress.')
            self.model_activity = activity
            self.model_job = job
            self.pending.notify()
        self.changed()

    # ---- worker ------------------------------------------------------------------------------------------------------
    def worker(self):
        while True:
            with self.pending:
                self.pending.wait_for(lambda: self.stopping or self.model_job or self.queued)
                if self.stopping:
                    return
                setup = self.model_job
            # Loading weights and measuring speed use the inference worker, never the chat.
            # An explicit model switch is different because it also opens a fresh workspace.
            if setup:
                switch = self.model_activity == 'Switching'
                if switch:
                    self.work.acquire()
                    self.running = 'switch'
                try:
                    self.changed()
                    setup()
                except Exception as error:
                    self.notice(str(error) if isinstance(error, HarnessError) else
                                f'Could not prepare the model: {load_problem(error)}.')
                finally:
                    with self.pending:
                        self.model_job = None
                        self.model_activity = ''
                    if switch:
                        self.running = ''
                        self.work.release()
                self.changed()
                if switch:
                    self.hub.send({'op': 'sessions'})
                continue
            with self.work:
                with self.pending:
                    if self.stopping or not self.queued or self.model_job:
                        continue
                    job = self.queued.popleft()
                    # Reset before publishing the running job, under the same lock as Stop.
                    self.chat.cancel.clear()
                    self.running = 'prompt'
                self.changed()
                before, started, pace = self.chat.generated, time.monotonic(), self.pace()
                try:
                    if isinstance(job, Revision):
                        if self.chat.session.id != job.session:
                            raise HarnessError('This chat has changed. Try again.')
                        self.chat.regenerate(job.index, job.prompt)
                    else:
                        self.chat.handle(job)
                except Interrupted:
                    self.hub.emit('status', 'Stopped.')
                except HarnessError as error:
                    self.hub.emit('error', str(error))
                except Exception as error:             # keep the page alive and say what went wrong
                    self.hub.emit('error', f'{type(error).__name__}: {error}')
                finally:
                    self.hub.emit('end')
                    produced = self.chat.generated - before
                    if produced:
                        wrote, writing = (now - then for now, then in zip(self.pace(), pace))
                        self.last = {'tokens': produced, 'seconds': round(time.monotonic() - started, 1),
                                     'rate': round(wrote / writing, 1) if wrote >= 8 and writing > 0 else None}
                    self.running = ''
            self.changed()
            self.hub.send({'op': 'sessions'})
            if self.chat.closed and not self.stopping:
                self.quit()
                return

    def pace(self):
        """Tokens the local model has written, and the seconds that took, so a reply's own speed can be shown."""
        local = self.chat.local
        return (local.wrote, local.writing) if local is not None else (0, 0.0)

    def ask(self, prompt, secret):
        *above, last = prompt.rstrip().split('\n')
        if above:
            self.hub.emit('info', '\n'.join(above))
        self.question = {'id': uuid.uuid4().hex[:8], 'prompt': last, 'secret': bool(secret),
                         'done': threading.Event(), 'answer': ''}
        self.changed()
        self.question['done'].wait()
        answer, self.question = self.question['answer'], None
        self.changed()
        return answer

    # ---- actions from the page -----------------------------------------------------------------------------------------
    def post(self, path, body):
        routes = {'/api/send': self.send, '/api/stop': self.stop, '/api/answer': self.answer,
                  '/api/settings': self.settings, '/api/session': self.session, '/api/model': self.model,
                  '/api/sandbox': self.sandbox, '/api/upload': self.upload, '/api/quit': self.quit,
                  '/api/reply': self.reply, '/api/dataset': self.dataset}
        if path not in routes or not isinstance(body, dict):
            raise HarnessError('Unknown request.')
        return routes[path](body)

    def dataset(self, body):
        if body.get('action') != 'prepare':
            raise HarnessError('Choose Prepare to dataset to create a local ZIP.')
        with self.edit_chat():
            import dataset
            self.running = 'task'
            try:
                self.changed()
                if self.export_dir is None:
                    self.export_dir = tempfile.TemporaryDirectory(prefix='manprot-dataset-', dir=scratch())
                target = Path(self.export_dir.name) / f'MP-02-{datetime.now():%Y%m%d}-{secrets.token_hex(6)}.zip'
                result = dataset.build(target, self.args.release)
                if self.export:
                    self.export.unlink(missing_ok=True)
                self.export = target
                return result
            except HarnessError:
                raise
            except Exception:
                # Never surface tokenizer exceptions that may contain private message text.
                raise HarnessError('Could not prepare the dataset. Check free disk space and the MP-02 installation.') from None
            finally:
                self.running = ''
                self.changed()

    def archive(self, name):
        if self.export is None or self.export.name != name:
            raise HarnessError('Prepare the dataset again to save a new ZIP.')
        return self.export

    def reply(self, body):
        with self.edit_chat():
            session = self.chat.session
            index = body.get('index')
            rows = session.data['transcript']
            if (session.id != body.get('session') or type(index) is not int or not 0 <= index < len(rows)
                    or rows[index]['role'] != 'user'):
                raise HarnessError('This chat has changed. Try again.')
            action = body.get('action')
            if action == 'rate':
                vote = body.get('vote')
                if type(vote) is not int or vote not in (-1, 0, 1):
                    raise HarnessError('Invalid rating.')
                feedback = session.data.setdefault('feedback', {})
                if vote:
                    feedback[str(index)] = vote
                else:
                    feedback.pop(str(index), None)
                session.save()
                self.hub.rating(session.id, index, vote)
            elif action in ('edit', 'regenerate'):
                prompt = body.get('text') if action == 'edit' else rows[index]['content']
                if not isinstance(prompt, str) or not 0 < len(prompt.strip()) <= 200_000:
                    raise HarnessError('Enter a prompt of up to 200,000 characters.')
                # This is always a prompt. An edit starting with / cannot dispatch a command.
                self.queue_prompt(Revision(session.id, index, prompt.strip()))
            else:
                raise HarnessError('Unknown reply action.')
            return {}

    def send(self, body):
        text = str(body.get('text', '')).strip()
        if not text:
            raise HarnessError('Write a message first.')
        if len(text) > 200_000:
            raise HarnessError('That message is too long.')
        if not text.startswith('/') and not self.installed() and self.chat.provider == 'local':
            raise HarnessError(f'Download {self.chat.model_name} first.')
        self.queue_prompt(text)
        return {}

    def stop(self, body):
        with self.pending:
            dropped = self.pending_messages()
            self.queued.clear()
            if self.running == 'prompt':
                self.chat.cancel.set()
        if self.question:
            self.question['done'].set()
        self.changed()
        return {'queued': dropped}

    def answer(self, body):
        question = self.question
        if question and body.get('id') == question['id']:
            question['answer'] = '' if body.get('cancel') else str(body.get('text', ''))
            question['done'].set()
        return {}

    def settings(self, body):
        chat = self.chat
        with self.edit_chat():
            if 'mode' in body:
                chat.set_interaction(body['mode'])
            if 'effort' in body:
                if body['effort'] not in MODES:
                    raise HarnessError('Thinking is off, low or medium.')
                chat.mode = body['effort']
            if 'memory' in body:
                if body['memory'] not in ('off', '1', 'all'):
                    raise HarnessError('Memory is off, 1 or all.')
                chat.memory = body['memory']
                chat._retain()
            if 'budget' in body:
                budget = body['budget']
                if budget is not None and not (isinstance(budget, int) and 16 <= budget <= 1_000_000):
                    raise HarnessError('The reply cap is a number of tokens from 16 up, or empty for no cap.')
                chat.budget = budget
            if 'web' in body:
                chat.web = bool(body['web'])
                chat.sandbox.public_web = chat.web and chat.task is None and chat.interaction != 'dungeon'
        self.changed()
        return {}

    def session(self, body):
        action, key = body.get('action'), str(body.get('id', ''))
        chat = self.chat
        if action in ('open', 'rename', 'delete', 'version') and not S.SESSION_ID.fullmatch(key):
            raise HarnessError('Unknown session.')
        if action == 'version':
            with self.edit_chat():
                if chat.session.id != body.get('from'):
                    raise HarnessError('This chat has changed. Try again.')
                target = S.Session.load(S.SESSIONS / f'{key}.json')
                if target.family != chat.session.family:
                    raise HarnessError('This version belongs to a different chat.')
                chat.resume(target)
                target.select_version()
            self.hub.send({'op': 'sessions'})
            return {}
        if action == 'rename':
            title = ' '.join(str(body.get('title', '')).split())[:120]
            if not title:
                raise HarnessError('Give the chat a name.')
            if chat.session and chat.session.id == key:
                with self.edit_chat():
                    chat.session.data['title'] = title
                    chat.session.save()
            else:
                target = S.Session.load(S.SESSIONS / f'{key}.json')
                target.data['title'] = title
                target.save()
            self.changed()
            self.hub.send({'op': 'sessions'})
            return {}

        def new():
            chat.new_session()
            self.hub.emit('clear')

        def open_():
            target = S.Session.load(S.SESSIONS / f'{key}.json')
            if chat.session and chat.session.family == target.family:
                return
            chat.resume(target.selected_version())

        def delete():
            target = S.Session.load(S.SESSIONS / f'{key}.json')
            members = self.catalog.groups().get(target.family, [])
            if len(members) != body.get('count', 1):
                raise HarnessError('The versions of this chat have changed. Check them before deleting.')
            if chat.session and chat.session.family == target.family:
                new()
            for row in reversed(members):
                S.Session.load(S.SESSIONS / (row['id'] + '.json')).delete()
            (S.HOME / 'versions' / target.family).unlink(missing_ok=True)

        jobs = {'new': new, 'reset': new, 'open': open_, 'delete': delete}
        if action not in jobs:
            raise HarnessError('Unknown action.')
        with self.edit_chat():
            jobs[action]()
            self.hub.emit('end')
        self.changed()
        self.hub.send({'op': 'sessions'})
        return {}

    def model(self, body):
        action, chat = body.get('action'), self.chat
        name = str(body.get('name', ''))
        if action == 'refresh':
            model_store.refresh(self.changed)
        elif action == 'download':
            if self.download and self.download.state == 'running':
                raise HarnessError(f'{self.download.name} is still downloading.')
            if model_store.locate(name):
                raise HarnessError(f'{name} is already on this computer.')
            self.download = model_store.Download(name, self.download_changed).start()
        elif action == 'cancel':
            if self.download:
                self.download.cancel()
        elif action == 'use':
            folder = model_store.locate(name)
            if folder is None:
                raise HarnessError(f'Download {name} first.')
            with self.edit_chat():
                self.prepare_model('Switching', lambda: self.use(folder))
        elif action == 'remove':
            folder = model_store.locate(name)
            if self.download and self.download.state == 'running' and self.download.name == name:
                raise HarnessError(f'{name} is still downloading. Cancel the download first.')
            if folder is not None and folder == self.args.release:
                raise HarnessError(f'{name} is the model in use. Switch to another model first.')
            model_store.remove(name)
            if self.download and self.download.name == name:
                self.download = None
        elif action in ('device', 'benchmark'):
            device = 'benchmark' if action == 'benchmark' else body.get('device')
            if device not in ('benchmark', 'gpu', 'cpu'):
                raise HarnessError('Choose automatic, GPU or CPU.')
            with self.edit_chat():
                self.prepare_model('Tuning', lambda: self.set_device(device, fresh=action == 'benchmark'))
        else:
            raise HarnessError('Unknown action.')
        self.changed()
        return {}

    def sandbox(self, body):
        if body.get('action') != 'check':
            raise HarnessError('Unknown action.')
        self.check_sandbox()
        return {}

    def check_sandbox(self):
        """Run the sandbox self-check in the background (about five seconds) and show the result on the page."""
        if not HarnessSandbox.shell_enabled or self.checkup['running']:
            return
        self.checkup = {**self.checkup, 'running': True}
        self.changed()

        def run():
            try:
                port = self.server.server_address[1] if self.server else None
                results = check_sandbox(port, S.private_dir(S.HOME))
            except Exception as error:
                results = [{'id': 'error', 'title': 'The check could not run', 'ok': False,
                            'detail': f'{type(error).__name__}: {error}'}]
            self.checkup = {'running': False, 'when': datetime.now().isoformat(timespec='seconds'), 'results': results}
            if not self.stopping:
                self.changed()

        self.check_thread = threading.Thread(target=run, daemon=True, name='sandbox-check')
        self.check_thread.start()

    def download_changed(self):
        download = self.download
        if download and download.state == 'done':
            self.notice(f'{download.name} downloaded and checked against its published checksums.')
            folder = model_store.locate(download.name)
            # Nothing is loaded yet: start the model that was just fetched, if it is the chosen one or the chosen one is absent.
            if folder and self.chat.local is None and (folder == self.args.release or not self.installed()):
                if not self.model_job:
                    self.prepare_model('Loading', lambda: self.use(folder, fresh_session=False))
        elif download and download.state == 'failed':
            self.notice(f'The download failed: {download.error}')
        self.changed()

    def load(self):
        if self.installed():
            self.chat.load_local()

    def unload(self):
        chat = self.chat
        old, chat.local = chat.local, None
        if chat.backend is old:
            chat.backend = None
        if old is not None:
            torch = old.torch
            del old
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def use(self, folder: Path, fresh_session=True):
        chat = self.chat
        if chat.local is not None and self.args.release == folder:
            return
        previous = self.args.release
        self.unload()                           # first, so two models are never in memory at once
        self.args.release = folder
        try:
            chat.load_local()
        except Exception as error:              # e.g. a checkpoint this engine cannot build: go back to the last model
            self.args.release = previous
            self.unload()
            back = previous != folder and self.installed()
            if back:
                chat.load_local()
            raise HarnessError(f'{folder.name} could not be loaded: {load_problem(error)}.'
                               + (f' {chat.model_name} is in use again.' if back else '')) from None
        self.prefs['model'] = folder.name
        save_prefs(self.prefs)
        if fresh_session:
            chat.switch_provider(chat.local)

    def set_device(self, device, fresh=False):
        chat, local = self.chat, self.chat.local
        self.args.device = device
        self.prefs['device'] = device
        save_prefs(self.prefs)
        if local is None:
            self.load()
            return

        def progress(text):
            chat.busy = text
            self.changed()
        try:
            local.tune(device, progress, fresh=fresh)
        finally:
            chat.busy = ''

    def workspace(self, key):
        sandbox = self.chat.sandbox
        if not isinstance(key, str) or not key.isascii() or not hmac.compare_digest(key, sandbox.preview_key):
            raise HarnessError('This file view has expired. Reopen Files.')
        return sandbox

    def files(self, key):
        root = self.workspace(key).root
        rows = []
        for path in sorted(root.rglob('*')):
            if len(rows) >= 500:
                break
            if path.is_symlink() or not path.is_file():
                continue
            rows.append({'path': path.relative_to(root).as_posix(), 'size': path.stat().st_size})
        return {'files': rows}

    def file(self, relative: str, key: str) -> Path:
        try:
            path = self.workspace(key)._safe_path(relative)
        except ValueError as error:
            raise HarnessError(str(error)) from None
        if path.is_symlink() or not path.is_file():
            raise HarnessError('No such file in the workspace.')
        if path.stat().st_size > 1_048_576:
            raise HarnessError('That file is over 1 MB.')
        return path

    def get(self, url):
        query = parse_qs(url.query)
        if url.path == '/api/commands':
            return {'commands': [{'name': name, 'args': args, 'text': text} for name, args, text in COMMANDS
                                 if name not in HAS_BUTTON]}
        if url.path == '/api/sessions':
            return {'sessions': self.catalog.rows(self.chat.session.id)}
        key = query.get('key', [''])[0]
        if url.path == '/api/files':
            return self.files(key)
        if url.path == '/api/file':
            name = query.get('path', [''])[0]
            try:
                return {'path': name, 'content': self.file(name, key).read_bytes().decode('utf-8')}
            except UnicodeError:
                raise HarnessError('That file is not text.') from None
        raise HarnessError('Unknown request.')

    def upload(self, body):
        name, content = Path(str(body.get('name', ''))).name, body.get('content')
        if not name or name.startswith('.') or not isinstance(content, str):
            raise HarnessError('Choose a text file.')
        if len(content.encode('utf-8')) > 256_000 or '\x00' in content:
            raise HarnessError('Add UTF-8 text files of up to 256 KB.')
        with self.edit_chat():
            result = self.workspace(body.get('key'))._tool_write_file(name, content)
            if result.startswith('Error'):
                raise HarnessError(result)
            self.chat.session.save()
        self.hub.send({'op': 'sessions'})
        return {'path': name}

    def quit(self, body=None):
        with self.pending:
            self.stopping = True
            self.pending.notify_all()
        self.chat.cancel.set()
        if self.question:
            self.question['done'].set()
        self.hub.send({'op': 'stopped'})
        if self.server:
            threading.Thread(target=self.server.shutdown, daemon=True).start()
        return {}

    def close(self):
        with self.pending:
            self.stopping = True
            self.pending.notify_all()
        self.chat.cancel.set()
        if self.download:
            self.download.cancel()
        self.hub.shutdown()
        if self.worker_thread:
            self.worker_thread.join(timeout=5)
        self.chat.close()
        if self.export_dir is not None:
            self.export_dir.cleanup()
        if self.check_thread is not None:
            # The self-check removes its temporary sandbox and canary in its finally block.
            self.check_thread.join(timeout=6)


def load_problem(error: Exception) -> str:
    """A one-line reason a model failed to load (PyTorch lists every mismatched weight, which no one needs to read)."""
    text = str(error).strip()
    if any(sign in text for sign in ('size mismatch', 'Missing key', 'Unexpected key')):
        return 'its weights do not fit the settings in its config.json'
    line = text.splitlines()[0].rstrip('.:') if text else type(error).__name__
    return line if len(line) <= 200 else line[:199] + '…'


def runtime_facts() -> dict:
    """The engine that runs the model, read from the installed package without loading it."""
    try:
        version = metadata.version('torch')
    except metadata.PackageNotFoundError:
        version = ''
    number, _, build = version.partition('+')
    if build.startswith('rocm'):
        backend = 'ROCm ' + build[4:] + ' (AMD graphics cards)'
    elif build.startswith('cu') and build[2:].isdigit():
        backend = f'CUDA {build[2:-1]}.{build[-1]} (NVIDIA graphics cards)'
    elif build == 'cpu':
        backend = 'processor only'
    else:
        backend = ''
    return {'name': 'PyTorch', 'version': number, 'backend': backend, 'python': platform.python_version()}


def load_prefs() -> dict:
    try:
        prefs = json.loads(PREFS.read_text())
        return prefs if isinstance(prefs, dict) else {}
    except (OSError, ValueError):
        return {}


def save_prefs(prefs: dict):
    S.write_private(PREFS, json.dumps(prefs, indent=1))


def configure(args):
    prefs = load_prefs()
    if args.device == 'auto':
        args.device = prefs.get('device') if prefs.get('device') in ('benchmark', 'gpu', 'cpu') else 'benchmark'
    args.tuned = True
    if args.release is None:                    # the model chosen on the page last time, else the default
        chosen = prefs.get('model') if isinstance(prefs.get('model'), str) else ''
        args.release = (model_store.locate(chosen) or model_store.locate(model_store.DEFAULT)
                        or model_store.MODELS / model_store.DEFAULT)
    return prefs


def start(app):
    app.chat.start(cont=app.args.cont)
    if app.installed():
        app.prepare_model('Loading', app.load)
    app.worker_thread = threading.Thread(target=app.worker, daemon=True, name='harness-worker')
    app.worker_thread.start()
    app.check_sandbox()
