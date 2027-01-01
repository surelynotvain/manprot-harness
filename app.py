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
import sys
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
import library
import sessions as S
from story import LENGTHS, MOVES
import testground
from transcript import Hub


PREFS = S.HOME / 'webui.json'
# Commands the page has its own controls for. They still work when typed, but its command menu leaves them out.
HAS_BUTTON = {'/new', '/clear', '/reset', '/sessions', '/resume', '/rename', '/think', '/memory', '/web', '/workspace', '/exit'}


@dataclass(frozen=True)
class Revision:
    session: str
    index: int
    prompt: str


@dataclass(frozen=True)
class Move:
    """What the player does next in a story: do, say, story or guide with a text, or continue or retry."""
    session: str
    kind: str
    text: str = ''

    @property
    def prompt(self) -> str:
        return self.text


# What the settings window changes, with the value it starts with and what it may be.
PREFERENCES = {
    'send': ('enter', ('enter', 'ctrl')),               # the key that sends a message
    'size': ('normal', ('small', 'normal', 'large')),   # of the text
    'resume': (False, (False, True)),                   # open the last chat at start
    'autoload': (True, (False, True)),                  # load the model at start
    'web': (True, (False, True)),                       # of new chats, like the next two
    'memory': ('1', ('off', '1', 'all')),
    'budget': (None, None),
    'blur': (False, (False, True)),                     # the names of adventures
    'length': ('medium', tuple(LENGTHS)),               # of a story's parts
    'world': (False, (False, True)),                    # the persistent world
    'linux': (False, (False, True)),                    # commands run in the model's own Linux
    'linux_size': (8, testground.SIZES),                # GB of disk for it, of memory for one command, and its internet
    'linux_memory': (2, testground.MEMORY),
    'linux_net': (False, (False, True)),
}


def valid_budget(budget) -> bool:
    return budget is None or type(budget) is int and 16 <= budget <= 1_000_000


def complete(release: Path) -> bool:
    return release.is_file() or (release / 'model.safetensors').is_file()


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
        self.queued: deque[str | Revision | Move] = deque()
        self.model_job = None
        self.model_activity = ''
        self.model_next = None                  # what to load after the load that is being canceled
        self.settled = args.release             # the last model that loaded, and the chat that was open when it was left
        self.left = ''
        self.worker_thread = None
        self.work = threading.Lock()            # protects the chat and its workspace, not model startup
        self.running = ''                       # '', 'prompt' or 'task'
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
        self.chat.dev = prefs.get('dev') is True
        self.chat.on_reply = lambda index: self.hub.actions(self.chat.session, index)
        self.chat.replay_limit = None
        self.chat.stage = self.hub
        self.linux = testground.TestGround(self.linux_changed)
        self.follow_prefs()
        self.chat.announce_setup = False        # the UI shows the chat, device and runtime measurements

    # ---- preferences -------------------------------------------------------------------------------------------------
    def pref(self, key):
        default, allowed = PREFERENCES[key]
        value = self.prefs.get(key, default)
        fits = valid_budget(value) if allowed is None else any(value == option and type(value) is type(option) for option in allowed)
        return value if fits else default

    def follow_prefs(self):
        self.chat.length = self.pref('length')
        self.chat.persistent = self.chat.dev and self.pref('world')
        self.linux.memory, self.linux.internet = self.pref('linux_memory'), self.pref('linux_net')
        if not self.running:                    # a reply that is being written keeps what it began with
            self.chat.use_linux(self.linux if self.chat.dev and self.pref('linux') and self.linux.ready else None)

    def linux_changed(self):
        if not self.linux.busy:
            self.follow_prefs()
        self.changed()

    def fresh_chat(self, story=False):
        """An empty chat as the settings want it, or the start of an adventure."""
        self.chat.new_session(mode='dungeon' if story else 'chat')      # first: it saves the chat that is left, with its own choices
        self.use_defaults()
        self.hub.emit('clear')

    def use_defaults(self):
        chat = self.chat
        chat.web, chat.memory, chat.budget = self.args.web and self.pref('web'), self.pref('memory'), self.pref('budget')
        if chat.sandbox:
            chat.sandbox.public_web = chat.web and chat.task is None and chat.interaction != 'dungeon'

    # ---- state -------------------------------------------------------------------------------------------------------
    def installed(self) -> bool:
        return complete(self.args.release)

    def state(self) -> dict:
        chat, local = self.chat, self.chat.local
        session = chat.session
        question = self.question
        models = model_store.rows(self.args.release)
        label = next((row['label'] for row in models if row['path'] == str(self.args.release) or row['name'] == self.args.release.name), chat.model_name)
        return {
            'busy': 'Preparing dataset' if self.running == 'task' else chat.busy or self.model_activity,
            'running': self.running,
            'canceling': self.running == 'prompt' and chat.cancel.is_set(),
            'queued': self.pending_messages(),
            'model': {
                'activity': self.model_activity,
                'canceling': chat.halt.is_set(),
                'name': chat.model_name, 'label': label if chat.provider == 'local' else chat.model_name,
                'provider': chat.provider, 'installed': self.installed(),
                'ready': local is not None, 'device': local.device_label() if local else '',
                'gpu': bool(local and local.device.type == 'cuda'),
                'gpu_name': local.gpu_name() if local else '',
                'measured': local.measured if local else None,
                'format': local.FORMAT_NAMES[local.format] if local else '',
                'context': local.network.c.context if local else None,
                'path': str(self.args.release),
                'thinking': model_store.thinking(chat.model_name, self.args.release) if chat.provider == 'local' else None,
            },
            'device': self.args.device,
            'dev': chat.dev,
            'prefs': {key: self.pref(key) for key in PREFERENCES},
            'story': chat.story_state(),
            'linux': self.linux.state(),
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
            return [item if isinstance(item, str) else item.prompt for item in self.queued]

    @contextmanager
    def edit_chat(self):
        if not self.work.acquire(blocking=False):
            if self.running == 'prompt':
                raise HarnessError('Wait for the reply to finish, or stop it first.')
            if self.running == 'task':
                raise HarnessError('The dataset is being prepared. Try again when it is ready.')
            raise HarnessError('The chat is being updated. Try again in a moment.')
        try:
            if self.queued:
                raise HarnessError('A message is queued. Press Stop to cancel it first.')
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
            if self.model_job is None:
                self.model_activity, self.model_job = activity, job
                self.pending.notify()
            elif self.model_activity == activity == 'Loading':      # another model was chosen: stop loading this one
                self.model_next = job
                self.chat.halt.set()
            else:
                raise HarnessError('Model setup is already in progress.')
        self.changed()

    # ---- worker ------------------------------------------------------------------------------------------------------
    def worker(self):
        while True:
            with self.pending:
                self.pending.wait_for(lambda: self.stopping or self.model_job or self.queued)
                if self.stopping:
                    return
                setup = self.model_job
            # Loading weights and measuring speed use the inference worker, never the chat: other chats can be opened meanwhile.
            if setup:
                canceled = False
                try:
                    self.changed()
                    setup()
                except Interrupted:
                    canceled = True                     # by the person, who sees it on the page
                except Exception as error:
                    self.notice(str(error) if isinstance(error, HarnessError) else
                                f'Could not prepare the model: {load_problem(error)}.')
                finally:
                    with self.pending:
                        self.model_job, self.model_next = self.model_next, None
                        self.model_activity = 'Loading' if self.model_job else ''
                        canceled = canceled or self.chat.halt.is_set()          # it may come when loading is just done
                        self.chat.halt.clear()
                if canceled:
                    self.unload()                       # what was read so far
                self.changed()
                continue
            with self.work:
                with self.pending:
                    if self.stopping or not self.queued or self.model_job:
                        continue
                    job = self.queued.popleft()
                    # Reset before publishing the running job, under the same lock as Stop.
                    self.chat.cancel.clear()
                    self.follow_prefs()
                    self.running = 'prompt'
                self.changed()
                before, started, pace = self.chat.generated, time.monotonic(), self.pace()
                try:
                    if isinstance(job, Revision):
                        if self.chat.session.id != job.session:
                            raise HarnessError('This chat has changed. Try again.')
                        self.chat.regenerate(job.index, job.prompt)
                    elif isinstance(job, Move):
                        self.play(job)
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

    def play(self, move):
        """The next part of the story. When it is stopped or fails, the story is as before and the text goes back to its box."""
        try:
            if self.chat.session.id != move.session:
                raise HarnessError('Another chat is open now.')
            self.chat.play(move.kind, move.text)
        except Exception as error:
            self.hub.send({'op': 'unsent', 'queued': [move.text] if move.text else [], 'kind': move.kind})
            if not isinstance(error, Interrupted):
                self.notice(str(error) if isinstance(error, HarnessError) else f'{type(error).__name__}: {error}')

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
                  '/api/reply': self.reply, '/api/dataset': self.dataset, '/api/story': self.story,
                  '/api/linux': self.linux_space}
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

    def story(self, body):
        chat, action = self.chat, body.get('action')
        if chat.interaction != 'dungeon' or chat.session.id != body.get('session'):
            raise HarnessError('Another chat is open now. Try again.')
        if action == 'move':
            kind, text = body.get('kind'), str(body.get('text', '')).strip()
            if kind not in (*MOVES, 'continue', 'retry'):
                raise HarnessError('Unknown move.')
            if kind in MOVES and not text:
                raise HarnessError('Write what you do first.')
            if len(text) > 20_000:
                raise HarnessError('That text is too long.')
            if not self.installed() and chat.provider == 'local':
                raise HarnessError(f'Download {chat.model_name} first.')
            self.queue_prompt(Move(chat.session.id, kind, text))
            return {}
        with self.edit_chat():
            if action == 'begin':
                chat.begin_story(str(body.get('text', ''))[:20_000])
                self.hub.send({'op': 'sessions'})
            elif action == 'edit':
                chat.edit_story(body.get('index'), body.get('text'))
            elif action == 'erase':
                chat.erase_story()
            elif action == 'notes':
                chat.note_story(body.get('text'))
            elif action == 'world':
                chat.set_world(body.get('world'))
            else:
                raise HarnessError('Unknown action.')
        self.changed()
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
        if 'prefs' in body:
            self.change_prefs(body['prefs'])
        if 'soul' in body:
            text = body['soul']
            if text is not None and (not isinstance(text, str) or len(text) > library.CORE_CHARS):
                raise HarnessError(f'Keep this under {library.CORE_CHARS:,} characters, so the model can read all of it.')
            (library.folder() / 'Soul.md').write_text(library.DEFAULTS['Soul.md'] if text is None else text.strip() + '\n', encoding='utf-8')
        if 'dev' in body:
            self.prefs['dev'] = chat.dev = body['dev'] is True
            save_prefs(self.prefs)
            self.follow_prefs()
            if not chat.dev and chat.interaction == 'dungeon' and not self.running:
                with self.leave_chat():                 # its list is hidden now, so the story closes too
                    self.fresh_chat()
                self.hub.send({'op': 'sessions'})
            elif not chat.dev and chat.interaction != 'chat' and not chat.session.data['transcript']:
                body = {**body, 'mode': 'chat'}         # a chat that was begun in another mode stays in it
        if not body.keys() - {'dev', 'prefs', 'soul'}:
            self.changed()
            return {}
        with self.edit_chat():
            if 'mode' in body:
                if body['mode'] == 'agent' and not chat.dev:
                    raise HarnessError('Agent is part of Developer mode. Turn it on in Settings, under Developer.')
                if body['mode'] not in ('chat', 'agent') or chat.interaction == 'dungeon':
                    raise HarnessError('Adventures have their own list. Open Dungeon in the sidebar.')
                chat.set_interaction(body['mode'])
            if 'effort' in body:
                if body['effort'] not in MODES:
                    raise HarnessError('Thinking is off, low or medium.')
                if body['effort'] != 'off' and not chat.dev:
                    raise HarnessError('Thinking is part of Developer mode. Turn it on in Settings, under Developer.')
                chat.mode = body['effort']
            if 'memory' in body:
                if body['memory'] not in ('off', '1', 'all'):
                    raise HarnessError('Memory is off, 1 or all.')
                chat.memory = body['memory']
                chat._retain()
            if 'budget' in body:
                if not valid_budget(body['budget']):
                    raise HarnessError('The reply cap is a number of tokens from 16 up, or empty for no cap.')
                chat.budget = body['budget']
            if 'web' in body:
                chat.web = bool(body['web'])
                chat.sandbox.public_web = chat.web and chat.task is None and chat.interaction != 'dungeon'
        self.changed()
        return {}

    def change_prefs(self, changes):
        """Settings that hold for every chat. Those for new chats also reach an open chat that is still empty."""
        if not isinstance(changes, dict) or not changes or changes.keys() - PREFERENCES.keys():
            raise HarnessError('Unknown setting.')
        before = dict(self.prefs)
        self.prefs.update(changes)
        if wrong := [key for key in changes if self.pref(key) != changes[key] or type(self.pref(key)) is not type(changes[key])]:
            self.prefs.clear()
            self.prefs.update(before)
            raise HarnessError('The reply cap is a number of tokens from 16 up, or empty for no cap.' if wrong == ['budget']
                               else 'That setting cannot have this value.')
        save_prefs(self.prefs)
        self.follow_prefs()
        chat = self.chat
        if changes.keys() & {'web', 'memory', 'budget'} and chat.interaction == 'chat' and not chat.session.data['transcript'] and not self.queued:
            self.use_defaults()

    @contextmanager
    def leave_chat(self):
        """edit_chat for opening another chat. Messages that still wait for the model go back to the message box."""
        with self.pending:
            waiting = list(self.queued) if self.model_job is not None and not self.running else []
            if waiting:
                self.queued.clear()
        try:
            with self.edit_chat():
                yield [item if isinstance(item, str) else item.prompt for item in waiting]
        except Exception:
            with self.pending:
                self.queued.extendleft(reversed(waiting))
                self.pending.notify()
            raise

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
            if body.get('story') and not chat.dev:
                raise HarnessError('Dungeon is part of Developer mode. Turn it on in Settings, under Developer.')
            self.fresh_chat(story=body.get('story') is True)

        def clear():
            groups = [rows for rows in self.catalog.groups().values() if rows[0]['story'] is (body.get('story') is True)]
            if len(groups) != body.get('count'):
                raise HarnessError('The list has changed. Check it before deleting.')
            if any(row['id'] == chat.session.id for rows in groups for row in rows):
                self.fresh_chat(story=body.get('story') is True)
            for rows in groups:
                for row in reversed(rows):
                    S.Session.load(S.SESSIONS / (row['id'] + '.json')).delete()
                (S.HOME / 'versions' / rows[0]['family']).unlink(missing_ok=True)

        def open_():
            chat.resume(S.Session.load(S.SESSIONS / f'{key}.json').selected_version())

        def delete():
            target = S.Session.load(S.SESSIONS / f'{key}.json')
            members = self.catalog.groups().get(target.family, [])
            if len(members) != body.get('count', 1):
                raise HarnessError('The versions of this chat have changed. Check them before deleting.')
            if chat.session and chat.session.family == target.family:
                self.fresh_chat(story=S.is_story(target.data))
            for row in reversed(members):
                S.Session.load(S.SESSIONS / (row['id'] + '.json')).delete()
            (S.HOME / 'versions' / target.family).unlink(missing_ok=True)

        jobs = {'new': new, 'reset': new, 'open': open_, 'delete': delete, 'clear': clear}
        if action not in jobs:
            raise HarnessError('Unknown action.')
        if action == 'open' and chat.session and chat.session.family == S.Session.load(S.SESSIONS / f'{key}.json').family:
            return {}
        with self.edit_chat() if action in ('delete', 'clear') else self.leave_chat() as waiting:
            jobs[action]()
            self.hub.emit('end')
        self.changed()
        self.hub.send({'op': 'sessions'})
        return {'queued': waiting or []}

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
            if folder is None and self.installed() and name == model_store.name_of(self.args.release):
                folder = self.args.release       # started with --release from some other place
            if folder is None:
                raise HarnessError(f'Download {name} first.')
            with self.leave_chat() as waiting:
                self.switch(folder)
            self.changed()
            return {'queued': waiting}
        elif action == 'remove':
            folder = model_store.locate(name)
            if self.download and self.download.state == 'running' and self.download.name == name:
                raise HarnessError(f'{name} is still downloading. Cancel the download first.')
            if folder is not None and folder == self.args.release:
                raise HarnessError(f'{name} is the model in use. Switch to another model first.')
            model_store.remove(name)
            if self.download and self.download.name == name:
                self.download = None
        elif action == 'unload':
            self.unload_model()
        elif action in ('device', 'benchmark'):
            device = 'benchmark' if action == 'benchmark' else body.get('device')
            if device not in ('benchmark', 'gpu', 'cpu'):
                raise HarnessError('Choose automatic, GPU or CPU.')
            with self.edit_chat():
                self.prepare_model('Testing this computer’s speed', lambda: self.set_device(device, fresh=action == 'benchmark'))
        else:
            raise HarnessError('Unknown action.')
        self.changed()
        return {}

    def sandbox(self, body):
        if body.get('action') != 'check':
            raise HarnessError('Unknown action.')
        self.check_sandbox()
        return {}

    def linux_space(self, body):
        action, size = body.get('action'), body.get('size')
        if action == 'cancel':
            self.linux.cancel()
            return {}
        if not self.chat.dev:
            raise HarnessError('This is part of Developer mode. Turn it on in Settings, under Developer.')
        if self.running and self.chat.linux:
            raise HarnessError('Wait until the reply is finished, or stop it.')
        if action == 'setup':
            self.linux.setup(size)
        elif action == 'resize':
            self.linux.resize(size)
        elif action == 'remove':
            self.linux.remove()
        else:
            raise HarnessError('Unknown action.')
        self.change_prefs({'linux': False} if action == 'remove' else {'linux_size': size, **({'linux': True} if action == 'setup' else {})})
        self.changed()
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
                    self.args.release = folder
                    self.prepare_model('Loading', lambda: self.use(folder))
        elif download and download.state == 'failed':
            self.notice(f'The download failed: {download.error}')
        self.changed()

    def load(self):
        if self.installed():
            self.chat.load_local()
            self.finish_load()

    def finish_load(self):
        if self.chat.halt.is_set():             # canceled when it was just done
            raise Interrupted()
        self.settled = self.args.release

    def unload(self):
        chat = self.chat
        old, chat.local = chat.local, None
        if chat.backend is old:
            chat.backend = None
        torch = old.torch if old is not None else sys.modules.get('torch')
        del old
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def drop_load(self):
        """Stop the load that is going on. This comes before args.release names another model, or that load could pick it up."""
        with self.pending:
            if self.model_job is not None:
                self.model_next = None
                self.chat.halt.set()

    def unload_model(self):
        """Free the memory of the model, or stop loading one. After a wrong click, the model and the chat from before come back."""
        chat, back = self.chat, self.settled
        if self.model_activity != 'Loading':
            if self.model_job is not None:
                raise HarnessError('This computer is being measured. Try again when it is done.')
            with self.edit_chat():
                self.unload()
            return
        self.drop_load()
        if back == self.args.release or not complete(back):     # nothing to go back to: no model is loaded until the next message
            return
        self.args.release = back
        self.prepare_model('Loading', lambda: self.use(back))
        if self.left and not chat.session.data['transcript'] and not self.queued:
            with self.edit_chat():
                chat.resume(S.Session.load(S.SESSIONS / f'{self.left}.json').selected_version())
                self.hub.emit('end')
            self.hub.send({'op': 'sessions'})

    def switch(self, folder: Path):
        """Open a new chat with this model at once, and load the model behind it. A model that is still loading is dropped."""
        chat, same = self.chat, self.args.release == folder
        story = chat.interaction == 'dungeon'           # a story goes on with the new model; a chat starts anew
        if same and (chat.local is not None or self.model_activity == 'Loading'):
            if chat.provider != 'local':
                chat.switch_provider(chat.local)
            return
        if self.model_job is not None and self.model_activity != 'Loading':
            raise HarnessError('This computer is being measured. Try again when it is done.')
        if same:
            self.prepare_model('Loading', self.load)
            return
        self.left = chat.session.id if chat.session.data['transcript'] and not story else ''
        self.drop_load()
        self.unload()                           # first, so two models are never in memory at once
        self.args.release = folder
        if story:
            chat.backend = None
        else:
            chat.switch_provider(None)
        self.prepare_model('Loading', lambda: self.use(folder))
        self.hub.send({'op': 'sessions'})

    def use(self, folder: Path):
        """Load this model. If that fails, the last one that worked is loaded again."""
        chat, previous = self.chat, self.settled
        try:
            chat.load_local()
            self.finish_load()
        except Interrupted:
            raise
        except Exception as error:              # e.g. a checkpoint this engine cannot build: go back to the last model
            self.unload()
            back = previous != folder and complete(previous)
            if back:
                self.args.release = previous
                chat.load_local()
            raise HarnessError(f'{model_store.name_of(folder)} could not be loaded: {load_problem(error)}.'
                               + (f' {chat.model_name} is in use again.' if back else '')) from None
        self.prefs['model'] = model_store.name_of(folder)
        save_prefs(self.prefs)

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
        if url.path == '/api/soul':
            try:
                text = (library.folder() / 'Soul.md').read_text(encoding='utf-8')
            except (OSError, UnicodeError):
                text = ''
            return {'text': text, 'limit': library.CORE_CHARS}
        if url.path == '/api/data':
            groups = self.catalog.groups()
            stories = {family for family, rows in groups.items() if rows[0]['story']}
            size = {True: 0, False: 0}
            for family, rows in groups.items():
                for row in rows:
                    size[family in stories] += disk_use(S.SESSIONS / (row['id'] + '.json')) + disk_use(S.WORKSPACES / row['id'])
            return {'chats': len(groups) - len(stories), 'stories': len(stories), 'chat_bytes': size[False], 'story_bytes': size[True]}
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
        self.linux.close()
        self.hub.shutdown()
        if self.worker_thread:
            self.worker_thread.join(timeout=5)
        self.chat.close()
        if self.export_dir is not None:
            self.export_dir.cleanup()
        if self.check_thread is not None:
            # The self-check removes its temporary sandbox and canary in its finally block.
            self.check_thread.join(timeout=6)


def disk_use(path: Path) -> int:
    if path.is_symlink() or not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(file.lstat().st_size for file in path.rglob('*') if not file.is_symlink() and file.is_file())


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
    app.use_defaults()
    if app.args.memory != '1' or app.args.max_tokens:          # given on the command line
        app.chat.memory, app.chat.budget = app.args.memory, app.args.max_tokens
    app.chat.start(cont=app.args.cont or app.pref('resume'))
    if app.installed() and app.pref('autoload'):
        app.prepare_model('Loading', app.load)
    app.worker_thread = threading.Thread(target=app.worker, daemon=True, name='harness-worker')
    app.worker_thread.start()
    app.check_sandbox()
