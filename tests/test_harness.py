"""Offline regression tests. Run with the model venv. Never use a real chat directory."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import harness
import app as state
import dataset
from chat_core import Interrupted
from menro.chat import encode_conversation
import calculator
import engine
import model_store
from providers import HarnessError, LocalModel, Reply, cut_repeat, parse_stream
from sandbox import HarnessSandbox
import sessions as S
import tool_json
import web_tools


class Model:
    provider = 'local'
    model = 'MP-02-500M-40801'
    fail = False
    device = SimpleNamespace(type='cpu')
    network = SimpleNamespace(c=SimpleNamespace(context=4096))
    measured = None
    format = 'fp32'
    FORMAT_NAMES = {'fp32': '32-bit'}
    wrote = writing = 0
    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))

    def device_label(self):
        return 'CPU'

    def gpu_name(self):
        return ''

    def reset(self):
        pass

    def complete(self, messages, effort, budget, emit, **kwargs):
        self.seen = [m['content'] for m in messages if m['role'] == 'user']
        if self.fail:
            raise HarnessError('Synthetic failure')
        emit('reply', 'A test answer.')
        return Reply('A test answer.', usage={'completion_tokens': 3})


class TestHarness(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        root = Path(home.name)
        self.root = root
        # The paths are also used by the desktop and web adapters.
        p = patch.multiple(S, HOME=root, SESSIONS=root / 'sessions', WORKSPACES=root / 'workspaces')
        p.start()
        self.addCleanup(p.stop)
        prefs = patch.object(state, 'PREFS', root / 'webui.json')
        prefs.start()
        self.addCleanup(prefs.stop)
        self.args = SimpleNamespace(release=harness.DEFAULT_RELEASE, device='cpu', effort='off', memory='all',
                                    max_tokens=50, max_turns=3, generation='live', web=False, import_file=[])
        self.app = state.App(self.args, None, None, {})
        installed = patch.object(self.app, 'installed', return_value=True)
        installed.start()
        self.addCleanup(installed.stop)
        self.chat = self.app.chat
        self.chat.start()
        self.addCleanup(self.app.close)
        self.chat.backend = Model()

    def start_worker(self):
        self.events = self.app.hub.subscribe(self.app.state)
        self.app.worker_thread = threading.Thread(target=self.app.worker, daemon=True)
        self.app.worker_thread.start()

    def wait_state(self, predicate):
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            event = self.events.get(timeout=max(0.01, deadline - time.monotonic()))
            if event['op'] == 'state' and predicate(event['state']):
                return
        self.fail('Timed out waiting for the worker')

    def test_chat_controls_while_loading(self):
        app, chat = self.app, self.chat
        chat.handle('saved question')
        saved = chat.session
        chat.backend = None
        started, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def delayed_model(*args, **kwargs):
            kwargs['progress']('Tuning for this computer: CPU')
            started.set()
            if not release.wait(10):
                raise AssertionError('The UI waited on model startup')
            return Model()

        with patch('chat_core.LocalModel', delayed_model):
            app.prepare_model('Loading', app.load)
            self.start_worker()
            self.assertTrue(started.wait(5))
            self.assertEqual(app.state()['running'], '')
            app.session({'action': 'new'})
            self.assertNotEqual(chat.session.id, saved.id)
            app.session({'action': 'open', 'id': saved.id})
            app.session({'action': 'rename', 'id': saved.id, 'title': 'Updated'})
            app.settings({'memory': '1'})
            app.upload({'key': chat.sandbox.preview_key, 'name': 'demo.txt', 'content': 'sample'})
            app.reply({'action': 'rate', 'session': saved.id, 'index': 0, 'vote': 1})
            self.assertEqual(S.Session.load(saved.path).title, 'Updated')
            self.assertEqual(chat.session.data['feedback'], {'0': 1})
            app.reply({'action': 'edit', 'session': saved.id, 'index': 0, 'text': 'queued edit'})
            self.assertEqual(app.state()['queued'], ['queued edit'])
            # Another chat can be opened. The message that waited comes back to the page.
            app.session({'action': 'open', 'id': saved.id})                     # the open chat: nothing changes
            self.assertEqual(app.state()['queued'], ['queued edit'])
            self.assertEqual(app.session({'action': 'new'})['queued'], ['queued edit'])
            self.assertEqual(app.state()['queued'], [])
            app.send({'text': 'waiting'})
            with patch.object(chat, 'resume', side_effect=HarnessError('external')), self.assertRaises(HarnessError):
                app.session({'action': 'open', 'id': saved.id})
            self.assertEqual(app.state()['queued'], ['waiting'])                # not lost when the other chat cannot be opened
            self.assertEqual(app.session({'action': 'open', 'id': saved.id})['queued'], ['waiting'])
            self.assertEqual(chat.session.id, saved.id)
            app.send({'text': 'queued again'})
            self.assertEqual(app.stop({})['queued'], ['queued again'])
            self.assertEqual(app.state()['model']['activity'], 'Loading')
            app.send({'text': 'next prompt'})
            self.assertEqual(app.state()['queued'], ['next prompt'])
            release.set()
            self.wait_state(lambda state: not state['running'] and state['last'] is not None)
        self.assertEqual(chat.session.id, saved.id)
        self.assertEqual(chat.local.seen, ['saved question', 'next prompt'])
        self.assertEqual(app.state()['model']['activity'], '')
        self.assertEqual(app.state()['queued'], [])

    def slow_models(self):
        """Loading waits at a gate for each model, and can be canceled there, as the real one can between its tensors."""
        gates, loaded = {}, []

        def model(release, check_cancel, **_):
            gate = gates.setdefault(release, threading.Event())
            for _ in range(1000):
                check_cancel()
                if gate.wait(.01):
                    break
            if release.name == 'broken':
                raise RuntimeError('size mismatch')
            loaded.append(release)
            return Model()
        folders = {name: self.root / name for name in ('first', 'second', 'third', 'broken')}
        for folder in folders.values():
            folder.mkdir()
            (folder / 'model.safetensors').touch()
        self.args.release = self.app.settled = folders['first']
        for p in (patch('chat_core.LocalModel', model), patch.object(model_store, 'locate', folders.get)):
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(lambda: [gate.set() for gate in gates.values()])
        return folders, gates, loaded

    def test_another_model_loads_behind_an_open_chat(self):
        app, chat = self.app, self.chat
        folders, gates, loaded = self.slow_models()
        chat.local = chat.backend
        chat.handle('saved question')
        saved = chat.session
        self.start_worker()
        app.model({'action': 'use', 'name': 'second'})
        self.assertNotEqual(chat.session.id, saved.id)                          # a new chat at once, with nothing loaded yet
        self.assertIsNone(chat.local)
        self.assertEqual((app.state()['running'], app.state()['model']['activity']), ('', 'Loading'))
        app.model({'action': 'use', 'name': 'second'})                          # pressed twice: nothing changes
        app.session({'action': 'open', 'id': saved.id})
        app.send({'text': 'next prompt'})
        gates.setdefault(folders['second'], threading.Event()).set()
        self.wait_state(lambda state: not state['running'] and state['last'] is not None)
        self.assertEqual((chat.session.id, chat.local.seen), (saved.id, ['saved question', 'next prompt']))
        self.assertEqual((self.args.release, json.loads(state.PREFS.read_text())['model']), (folders['second'], 'second'))
        # One that cannot be loaded gives way to the one before it.
        gates[folders['broken']] = gates[folders['second']]
        app.model({'action': 'use', 'name': 'broken'})
        self.wait_state(lambda state: not state['model']['activity'] and state['model']['ready'])
        self.assertEqual((self.args.release, loaded), (folders['second'], [folders['second']] * 2))

    def test_loading_can_be_canceled(self):
        app, chat = self.app, self.chat
        folders, gates, loaded = self.slow_models()
        idle = lambda state: not state['model']['activity'] and not state['model']['canceling']
        chat.local = chat.backend
        chat.handle('saved question')
        saved = chat.session
        self.start_worker()
        gates[folders['first']] = threading.Event()
        gates[folders['first']].set()
        # A wrong click: the model and the chat from before come back.
        app.model({'action': 'use', 'name': 'second'})
        self.assertNotEqual(chat.session.id, saved.id)
        app.model({'action': 'unload'})
        self.assertEqual(chat.session.id, saved.id)
        self.wait_state(lambda state: idle(state) and state['model']['ready'])
        self.assertEqual((self.args.release, loaded), (folders['first'], [folders['first']]))
        # Another model can be chosen instead, with a message waiting. Only the last one is loaded.
        gates[folders['third']] = gates[folders['first']]
        app.model({'action': 'use', 'name': 'second'})
        app.send({'text': 'waiting'})
        self.assertEqual(app.model({'action': 'use', 'name': 'third'})['queued'], ['waiting'])
        self.wait_state(lambda state: idle(state) and state['model']['ready'] and state['model']['path'] == str(folders['third']))
        self.assertEqual((self.args.release, loaded), (folders['third'], [folders['first'], folders['third']]))
        # Unload, load again, and stop that: no model is loaded, and the next message loads it.
        app.model({'action': 'unload'})
        self.assertEqual((chat.local, app.state()['model']['ready']), (None, False))
        gates[folders['third']] = threading.Event()
        session = chat.session
        app.model({'action': 'use', 'name': 'third'})
        self.assertIs(chat.session, session)
        app.model({'action': 'unload'})
        self.wait_state(idle)
        self.assertIsNone(chat.local)
        gates[folders['third']].set()
        app.send({'text': 'hello again'})
        self.wait_state(lambda state: not state['running'] and state['last'] is not None)
        self.assertEqual(chat.local.seen, ['hello again'])

    def test_developer_mode(self):
        app, chat = self.app, self.chat
        asked = []

        def complete(messages, effort, *_, **__):
            asked.append(effort)
            return Reply('Yes.')
        chat.local = chat.backend
        self.assertFalse(app.state()['dev'])
        for run in (lambda: app.settings({'mode': 'agent'}), lambda: app.settings({'effort': 'low'}),
                    lambda: app.session({'action': 'new', 'story': True})):
            with self.assertRaisesRegex(HarnessError, 'Developer mode'):
                run()
        app.settings({'mode': 'chat', 'effort': 'off'})
        with patch.object(chat.backend, 'complete', complete):
            app.settings({'dev': True})
            self.assertEqual((app.state()['dev'], json.loads(state.PREFS.read_text())['dev']), (True, True))
            app.settings({'effort': 'low', 'mode': 'agent'})
            app.settings({'dev': False})
            self.assertEqual(chat.interaction, 'chat')                          # nothing was written in it yet
            chat.handle('Is water wet?')                                        # the chat's own setting is kept, not used
            app.settings({'dev': True})
            chat.handle('Is ice cold?')
            self.assertEqual((asked, app.state()['settings']['effort']), (['off', 'low'], 'low'))
            app.session({'action': 'new', 'story': True})
            self.assertEqual(chat.interaction, 'dungeon')
            app.settings({'dev': False})                                        # the list of adventures goes, and the open one with it
            self.assertEqual(chat.interaction, 'chat')
        self.assertTrue(state.App(self.args, None, None, {'dev': True}).chat.dev)

    def test_a_stuck_turn_answers_from_what_it_found(self):
        asked = []
        pages = {'https://a.example/': (True, 'Source: https://a.example/\n\nOpus 5.6 is the latest model.'), 'https://b.example/': (False, 'Error: closed')}
        calls = iter([('web_search', {'query': 'latest model'}), ('web_fetch', {'url': 'https://a.example/'}),
                      *[('web_fetch', {'url': 'https://b.example/'})] * 3])

        def complete(messages, effort, budget, emit, tools=True, **_):
            asked.append((effort, messages))
            if not tools:
                return Reply('Opus 5.6.')
            name, arguments = next(calls)
            return Reply('', calls=[{'name': name, 'arguments': arguments}])

        box = SimpleNamespace(request='', query='', page_chars=1600, web_off=False, root=self.root, verify_writes=False,
                              execute=lambda name, a: (True, '[{"title": "News"}]') if name == 'web_search' else pages[a['url']])
        messages, said = [{'role': 'system', 'content': 's'}, {'role': 'user', 'content': 'What is the latest model?'}], []
        answer, _ = engine.chat_turn(SimpleNamespace(provider='local', complete=complete), box, messages, 'low', 50, 8, lambda *event: said.append(event))
        self.assertEqual(answer, 'Opus 5.6.')
        # Thinking stops at the first repeated call, and the answer is written from the page and the results, not from memory.
        self.assertEqual([effort for effort, _ in asked], ['low', 'low', 'low', 'low', 'off', 'off'])
        last = asked[-1][1]
        self.assertEqual(len(last), 2)
        self.assertTrue(last[1]['content'].startswith('Source: https://a.example/'))
        self.assertIn('[{"title": "News"}]', last[1]['content'])
        self.assertNotIn('closed', last[1]['content'])
        self.assertTrue(last[1]['content'].endswith('What is the latest model?'))
        self.assertEqual(messages[1]['content'], 'What is the latest model?')
        self.assertIn('from what it had found', ' '.join(text for kind, text in said if kind == 'status'))

    def test_a_follow_up_about_something_new_searches_first(self):
        box = SimpleNamespace(web_off=False)
        before = [{'role': 'system', 'content': 'benchmark'}, {'role': 'user', 'content': "What's Anthropic's latest AI model?"},
                  {'role': 'assistant', 'content': '', 'tool_calls': [{'id': '1', 'name': 'web_search', 'arguments': {'query': 'Anthropic latest AI model release'}}]},
                  {'role': 'tool', 'content': '[{"title": "Introducing Claude Opus 5.6"}]', 'tool_call_id': '1'},
                  {'role': 'assistant', 'content': 'Claude Opus 5.6, released on 21 December 2026.'}]

        def more(text, rows=before):
            return engine.asks_more(box, [*rows, {'role': 'user', 'content': text}])

        self.assertEqual(more("how are the Opus 5.6 benchmark's looking?"), ('Opus 5.6 benchmark', ['benchmark'], ''))
        self.assertEqual(more('how much does it cost?'), ('Claude Opus 5.6 cost', ['cost'], 'Claude Opus 5.6'))
        for text in ('When they released?', 'thanks!', 'explain it in simpler words', 'Why is the sky blue?', 'What is Opus 5.6?',
                     'can you make a table of that?', 'write a python script for it', 'save it to a file?'):
            self.assertIsNone(more(text), text)
        self.assertIsNone(more('how much does it cost?', before[:2]))           # the web was not used here
        # With "The last exchange" as its memory, the link in the last answer shows that it came from the web.
        last = [before[0], {'role': 'user', 'content': 'When they released?'},
                {'role': 'assistant', 'content': '- **Opus 5.6:** 21 December 2026.\n\nSource: [anthropic.com](https://www.anthropic.com/x)'}]
        self.assertEqual(more('how much does it cost?', last), ('Opus 5.6 cost', ['cost'], 'Opus 5.6'))
        box.web_off = True
        self.assertIsNone(more('how much does it cost?'))

        asked, ran = [], []
        found = json.dumps([{'title': 'Pricing', 'url': 'https://a.example/', 'snippet': 'Opus 5.6 costs $4.'},
                            {'title': 'News', 'url': 'https://b.example/', 'snippet': 'Nothing here.'},
                            {'title': 'Cost', 'url': 'https://c.example/', 'snippet': 'The cost is $4.'}]) + '\n[8 results]'

        def execute(name, arguments):
            ran.append((name, *arguments.values()))
            if name == 'web_search':
                return bool(found), found or 'Error: no results'
            return (False, 'Error: closed') if 'a.example' in arguments['url'] else (True, 'Source: https://c.example/\n\nCosts $4.')

        def complete(messages, effort, budget, emit, tools=True, **_):
            asked.append((messages, tools))
            return Reply('It costs $4.')
        box = SimpleNamespace(web_off=False, root=self.root, execute=execute)
        messages = [*before, {'role': 'user', 'content': 'how much does it cost?'}]
        answer, _ = engine.chat_turn(SimpleNamespace(provider='local', complete=complete), box, messages, 'off', 50, 8, lambda *_: None)
        self.assertEqual(ran, [('web_search', 'Claude Opus 5.6 cost'), ('web_fetch', 'https://a.example/'), ('web_fetch', 'https://c.example/')])
        (sent, tools), = asked
        self.assertEqual(([row['role'] for row in sent], tools), (['system', 'user'], False))
        self.assertTrue(sent[1]['content'].startswith('Source: https://c.example/'))
        self.assertNotIn('Nothing here', sent[1]['content'])
        self.assertTrue(sent[1]['content'].endswith('how much does it cost? (about Claude Opus 5.6)'))
        self.assertEqual([row['role'] for row in messages[len(before):]], ['user', *['assistant', 'tool'] * 3, 'assistant'])
        self.assertEqual((answer, messages[-1]['content']), ('It costs $4.', 'It costs $4.'))
        found = ''                                                              # nothing came back: the model goes on by itself
        asked.clear()
        engine.chat_turn(SimpleNamespace(provider='local', complete=complete), box, [*before, {'role': 'user', 'content': 'how much does it cost?'}], 'off', 50, 8, lambda *_: None)
        self.assertEqual([tools for _, tools in asked], [True])

    def test_stuck_tools_end_in_an_answer(self):
        chat, asked = self.chat, []

        def complete(messages, effort, budget, emit, tools=True, **_):
            asked.append(tools)
            if tools:
                return Reply('', calls=[{'name': 'calculate_mass', 'arguments': {'amount': 4}}])
            self.assertEqual(messages[-1]['role'], 'user')
            return Reply('About 926 grams.')

        chat.backend.complete = complete
        # Nothing here needs a tool, so none is offered.
        chat.handle('What does 4 mol of iron oxide weigh?')
        self.assertEqual((chat.messages[-1]['content'], asked), ('About 926 grams.', [False]))
        # With a file in the folder it might, and getting stuck still ends in an answer.
        asked.clear()
        (chat.sandbox.root / 'notes.txt').write_text('x')
        chat.handle('What does 4 mol of iron oxide weigh?')
        self.assertEqual((chat.messages[-1]['content'], asked), ('About 926 grams.', [True, True, True, False]))
        # About the folder, an answer without tools could claim work that was not done.
        for request in ('Rename every file here', 'Run the tests', 'Create todo.py that prints hi'):
            asked.clear()
            count = len(chat.messages)
            chat.handle(request)
            self.assertNotIn(False, asked, request)
            self.assertNotIn('About 926 grams.', [m['content'] for m in chat.messages[count:]])

    def test_active_reply_still_protects_session(self):
        app = self.app
        started, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def slow_reply(*args):
            started.set()
            release.wait(8)

        with patch.object(self.chat, 'handle', slow_reply):
            self.start_worker()
            app.send({'text': 'test'})
            self.assertTrue(started.wait(5))
            with self.assertRaisesRegex(HarnessError, 'reply'):
                app.session({'action': 'new'})
            app.stop({})
            self.assertTrue(self.chat.cancel.is_set())
            self.assertTrue(app.state()['canceling'])
            release.set()
            self.wait_state(lambda state: not state['running'] and not state['queued'])
            app.session({'action': 'new'})

    def test_stop_after_worker_claim(self):
        # Stop arrives between publishing "running" and entering Chat.handle.
        original = self.chat.handle
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def delayed(text):
            entered.set()
            release.wait(5)
            original(text)

        with patch.object(self.chat, 'handle', delayed):
            self.start_worker()
            self.app.send({'text': 'cancel before the first token'})
            self.assertTrue(entered.wait(5))
            self.wait_state(lambda state: state['running'] == 'prompt')
            self.app.stop({})
            release.set()
            self.wait_state(lambda state: not state['running'])
        self.assertEqual(self.chat.session.data['transcript'], [])
        self.app.send({'text': 'normal message'})
        self.wait_state(lambda state: state['last'] is not None and not state['running'])
        self.assertEqual(self.chat.backend.seen, ['normal message'])

    def test_stop_during_hidden_html_retry(self):
        retrying = threading.Event()
        attempts = []

        def incomplete(messages, effort, budget, emit, **kwargs):
            attempts.append(kwargs)
            if not kwargs.get('html'):
                emit('reply', 'partial')
                return Reply('partial')
            retrying.set()
            self.chat.cancel.wait(5)
            emit('reply', '<html>')
            raise AssertionError('Hidden HTML generation ignored Stop')

        self.chat.set_interaction('agent')
        self.chat.backend.complete = incomplete
        self.start_worker()
        self.app.send({'text': 'write me a website'})
        self.assertTrue(retrying.wait(5))
        self.wait_state(lambda state: state['running'] == 'prompt')
        self.app.stop({})
        self.wait_state(lambda state: not state['running'])
        self.assertEqual(attempts, [{}, {'html': True, 'tools': False}])
        self.assertEqual(self.chat.session.data['transcript'], [])
        self.assertFalse((self.chat.session.folder / 'index.html').exists())
        self.assertFalse(any(b['kind'] in ('reply', 'error') for b in self.app.hub.blocks))
        self.assertEqual(self.app.hub.blocks[-1]['text'], 'Stopped.')
        self.assertFalse(self.app.state()['canceling'])

    def test_stop_mid_regeneration_restores_original(self):
        self.chat.handle('initial prompt')
        original = self.chat.session
        (original.folder / 'note.txt').write_text('original')
        started = threading.Event()

        def stream(messages, effort, budget, emit, **kwargs):
            (self.chat.session.folder / 'note.txt').write_text('new content')
            emit('reply', 'unfinished')
            started.set()
            self.chat.cancel.wait(5)
            emit('reply', 'should never be emitted')
            return Reply('wrong answer')

        self.chat.backend.complete = stream
        self.start_worker()
        self.app.reply({'action': 'regenerate', 'session': original.id, 'index': 0})
        self.assertTrue(started.wait(5))
        self.wait_state(lambda state: state['running'] == 'prompt')
        self.app.stop({})
        self.wait_state(lambda state: not state['running'])
        self.assertIs(self.chat.session, original)
        self.assertEqual([s.id for s in S.recent()], [original.id])
        self.assertEqual((self.chat.session.folder / 'note.txt').read_text(), 'original')
        self.assertEqual(list(S.WORKSPACES.iterdir()), [original.folder])
        self.assertEqual([b['text'] for b in self.app.hub.blocks if b['kind'] == 'reply'], ['A test answer.'])

    def test_stop_without_visible_token(self):
        # Tool-call fragments produce neither a reply nor a thinking update.
        def fragments(*args, **kwargs):
            yield 1
            self.chat.cancel.set()
            yield 2
            self.fail('Model advanced past a canceled token')

        model = LocalModel.__new__(LocalModel)
        model.check_cancel = self.chat.check_cancel
        model.fast = SimpleNamespace(generate=fragments)
        model.fastgen = SimpleNamespace(NumericFault=ArithmeticError)
        tokens = model._tokens([], 4, set(), self.fail)
        self.assertEqual(next(tokens), 1)
        with self.assertRaises(Interrupted):
            next(tokens)
        with self.assertRaises(Interrupted):
            parse_stream([b': heartbeat', b'data: [DONE]'], self.fail, self.chat.check_cancel)

    def test_graphical_model_setup_is_silent(self):
        model = Model()
        model.measured = {'cpu': 12, 'gpu': 0, 'threads': 2, 'cached': True}
        self.chat.backend = None
        with patch('chat_core.LocalModel', return_value=model), patch('app.save_prefs'), \
                patch.object(model, 'tune', create=True), patch.object(self.app, 'notice') as notice:
            self.app.load()
            self.app.set_device('cpu', fresh=True)
            notice.assert_not_called()
        self.assertEqual(self.app.state()['model']['measured'], model.measured)

    def test_failed_setup_does_not_leave_chat_busy(self):
        app = self.app
        self.chat.backend = None
        with patch('chat_core.LocalModel', side_effect=HarnessError('Synthetic load failure')):
            app.prepare_model('Loading', app.load)
            self.start_worker()
            self.wait_state(lambda state: not state['model']['activity'])
        state = app.state()
        self.assertFalse(state['model']['ready'])
        self.assertFalse(state['running'] or state['busy'] or state['queued'])
        app.session({'action': 'new'})
        app.settings({'budget': 32})
        self.assertEqual(self.chat.budget, 32)

    def test_browsing_chats_preserves_message_order(self):
        app, chat = self.app, self.chat
        chat.local = chat.backend
        ids = []
        for prompt in ('oldest', 'middle', 'newest'):
            app.session({'action': 'new'})
            chat.handle(prompt)
            ids.append(chat.session.id)

        def order():
            return [(row['id'], row['updated']) for row in app.catalog.rows()]

        original = order()
        self.assertEqual([key for key, _ in original], ids[::-1])
        for key in (ids[0], ids[1], ids[0]):
            app.session({'action': 'open', 'id': key})
            self.assertEqual(order(), original)
        app.settings({'budget': 32})
        app.session({'action': 'rename', 'id': ids[0], 'title': 'Renamed'})
        app.reply({'action': 'rate', 'session': ids[0], 'index': 0, 'vote': 1})
        app.session({'action': 'new'})
        self.assertEqual(order(), original)
        self.assertEqual(S.recent(1)[0].id, ids[2])
        app.session({'action': 'open', 'id': ids[0]})
        self.assertEqual(chat.budget, 32)
        self.assertEqual(chat.session.title, 'Renamed')
        self.assertEqual(chat.session.data['feedback'], {'0': 1})
        chat.handle('follow-up')
        self.assertEqual([key for key, _ in order()], [ids[0], ids[2], ids[1]])
        self.assertEqual(S.recent(1)[0].id, ids[0])

    def test_versions_group_nested_branches_and_restore_selection(self):
        app, chat = self.app, self.chat
        chat.local = chat.backend
        chat.handle('first')
        chat.handle('second')
        root = chat.session
        (root.folder / 'note.txt').write_text('root')
        chat.regenerate(2, 'second again')
        other = chat.session
        # Older saved versions have only 'family' and 'prefix'.
        other.data.pop('parent')
        other.save()
        (other.folder / 'note.txt').write_text('other')
        chat.handle('continue')
        chat.regenerate(4, 'another ending')
        nested = chat.session
        chat.regenerate(2, 'third version')
        newest = chat.session

        def nav():
            rows = app.catalog.rows(chat.session.id)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['count'], 4)
            return rows[0]['versions']

        def step(index, direction):
            app.session({'action': 'version', 'from': chat.session.id, 'id': nav()[index][direction]})

        self.assertEqual(set(nav()), {'2'})
        self.assertEqual(nav()['2']['number'], 3)
        self.assertEqual(nav()['2']['total'], 3)
        step('2', 'previous')
        self.assertEqual(chat.session.id, other.id)
        self.assertEqual(nav()['4']['total'], 2)
        step('4', 'next')
        self.assertEqual(chat.session.id, nested.id)
        self.assertEqual(nav()['2']['number'], 2)
        self.assertEqual(nav()['4']['number'], 2)
        step('2', 'previous')
        self.assertEqual(chat.session.id, root.id)
        self.assertEqual((chat.sandbox.root / 'note.txt').read_text(), 'root')
        step('2', 'next')
        self.assertEqual((chat.sandbox.root / 'note.txt').read_text(), 'other')
        app.session({'action': 'new'})
        app.session({'action': 'open', 'id': root.id})
        self.assertEqual(chat.session.id, other.id)
        self.assertEqual(newest.selected_version().id, other.id)
        with self.assertRaises(HarnessError):
            app.session({'action': 'delete', 'id': root.id, 'count': 1})
        app.session({'action': 'delete', 'id': root.id, 'count': 4})
        self.assertEqual(app.catalog.rows(), [])
        self.assertFalse(any(s.folder.exists() for s in (root, other, nested, newest)))

    def test_every_command_reaches_its_code(self):
        def run(*argv):
            with patch.object(sys, 'argv', ['harness.py', *map(str, argv)]), patch('builtins.print'):
                harness.main()

        out = self.root / 'rows.jsonl'
        run('collect', '--count', 1, '--out', out)                      # a real reference episode in the sandbox
        self.assertEqual(json.loads(out.read_text())['source'], 'manprot_harness_reference')
        with patch('harness.LocalModel'), patch('training.evaluate', return_value=[{}]) as evaluate:
            run('verify', '--release', self.root, '--seed', 100_000)
        self.assertEqual(evaluate.call_args.args[1], [100_000])
        with patch('training.subprocess.run') as command, patch('training.Path.rename'):
            run('pack', '--src', out, '--out', self.root / 'pack')
        self.assertIn('--val-per-mille', command.call_args.args[0])
        with self.assertRaises(SystemExit):
            run('train', '--pack', self.root / 'missing', '--profile', 'x', '--budget', 1)
        with patch('console.run') as lines:
            run('chat', '--plain', '--no-web', '--resume')              # --plain is accepted from older scripts
        self.assertEqual((lines.call_args.args[0].release, lines.call_args.args[0].resume), (harness.DEFAULT_RELEASE, ''))
        with patch('webui.serve') as serve:
            run('web', '--no-browser', '--device', 'cpu')
        self.assertFalse(serve.call_args.args[0].browser)
        with patch('desktop_worker.run') as worker:
            run('desktop', '--pipe', '--continue')
        self.assertTrue(worker.call_args.args[0].cont)

    def test_own_files_reach_the_model_but_not_shared_chats(self):
        import library, share
        chat = self.chat
        chat.local = chat.backend
        (library.folder() / 'Soul.md').write_text('You are Captain Kowalski.')
        seen = []
        def answer(messages, *_, **options):
            seen.append([row['content'] for row in messages])
            return Reply('Fish.')
        with patch.object(chat.backend, 'complete', side_effect=answer):
            chat.handle('Tell me something')
            self.assertIn('Captain Kowalski', seen[-1][0])
            self.assertNotIn('Kowalski', json.dumps(chat.session.data))
            with patch.object(share, 'SHARED', self.root / 'shared'):
                self.assertEqual(len(share.prepare([chat.session], '')['rows']), 1)
                (library.folder() / 'knowledge-base/cat.md').write_text('# My cat Luna\n\nLuna eats fish.')
                chat.handle('What does Luna eat?')
                self.assertIn('Luna eats fish.', seen[-1][-1])
                self.assertEqual(chat.session.data['transcript'][-1]['content'], 'Fish.')
                shared = share.prepare([chat.session], '')
        self.assertEqual((shared['rows'], len(shared['skipped'])), ([], 1))
        self.app.settings({'dev': True})
        self.app.session({'action': 'new', 'story': True})
        self.assertFalse(chat.sandbox.library)
        self.assertNotIn('Kowalski', chat.messages[0]['content'])

    def test_chat_modes(self):
        app, chat = self.app, self.chat
        chat.local = chat.backend
        app.settings({'dev': True})
        app.settings({'mode': 'agent'})
        call = {'name': 'write_file', 'arguments': {'path': 'test.txt', 'content': 'sample'}}
        with patch.object(chat.backend, 'complete', side_effect=[Reply(calls=[call]), Reply('Done.')]):
            chat.handle('Create a text file')
        self.assertEqual((chat.sandbox.root / 'test.txt').read_text(), 'sample')
        self.assertEqual(chat.session.data['transcript'][-1]['content'], 'Done.')
        original = chat.session
        app.session({'action': 'new'})
        self.assertEqual(chat.interaction, 'chat')
        with self.assertRaisesRegex(HarnessError, 'own list'):
            app.settings({'mode': 'dungeon'})
        app.session({'action': 'new', 'story': True})
        scene = 'A gate opens, and a cold wind blows out the candle in your hand.'
        with patch.object(chat.backend, 'complete', return_value=Reply(scene)) as model:
            with patch.object(chat.sandbox, 'execute', side_effect=AssertionError('Adventure used a tool')):
                chat.handle('You stand in a forest.')
                chat.handle('Step through the gate')
            self.assertFalse(model.call_args.kwargs['tools'])
            self.assertIn(scene, [r['content'] for r in model.call_args.args[0]])
        story = chat.session
        app.session({'action': 'open', 'id': original.id})
        self.assertEqual(chat.interaction, 'agent')
        self.assertTrue(chat.sandbox.verify_writes)
        app.session({'action': 'open', 'id': story.id})
        self.assertEqual(chat.interaction, 'dungeon')
        self.assertFalse(chat.sandbox.public_web)
        with self.assertRaises(HarnessError):
            app.settings({'mode': 'unknown'})

    def test_story_ends_at_a_complete_sentence(self):
        from prompts import story_scene
        first = 'You hear the gate swing open behind you.'
        reply = Reply(f'{first} A light flickers. {first} You see a', finish_reason='length')
        self.assertEqual(story_scene(reply), f'{first} A light flickers.')

    @staticmethod
    @contextmanager
    def no_services(answers=None):
        """The free search services answer from `answers` (host -> text) or turn every request away. Yields the hosts that were asked."""
        asked = []

        def service(host, tool, arguments):
            asked.append(host)
            if host not in (answers or {}):
                raise web_tools.TurnedAway(600)
            return answers[host]
        with patch.object(web_tools, '_service', side_effect=service), patch.dict(web_tools._resting, clear=True):
            yield asked

    BOT_CHECK = '<html><script src="//duckduckgo.com/anomaly.js"></script></html>'
    EXA = ('Title: Blender 5.3 &amp; more\nURL: https://www.blender.org/releases/5-3/\nPublished: 2026-12-08T00:00:00.000Z\nAuthor: N/A\nHighlights:\n'
           '# Releases\n\nBlender is free software.\n\n---\n\nThe [latest version](https://x.org/a) of **Blender** is 5.3.1.\n\n---\n\n'
           'Title: Blender\nURL: http://example.com/blender\nPublished: N/A\nAuthor: N/A\nHighlights:\nAbout Blender.\n')

    def test_free_services_answer_when_duckduckgo_wants_a_human(self):
        pages = []

        def public(url):
            pages.append(urlsplit(url).hostname)
            return self.BOT_CHECK, 'text/html', url
        with patch.object(web_tools, 'get_public_text', side_effect=public), self.no_services({'mcp.exa.ai': self.EXA}) as asked:
            rows = json.loads(web_tools.search('"latest Blender version"'))
            self.assertEqual([r['url'] for r in rows], ['https://www.blender.org/releases/5-3/', 'https://example.com/blender'])
            self.assertEqual(rows[0]['title'], 'Blender 5.3 & more')
            self.assertTrue(rows[0]['snippet'].startswith('2026-12-08: '))
            self.assertIn('The latest version of Blender is 5.3.1.', rows[0]['snippet'])
            self.assertEqual(rows[1]['snippet'], 'About Blender.')
            self.assertEqual({r['via'] for r in rows}, {'exa.ai'})           # Manprot Lab goes by this
            web_tools.search('another question')
        self.assertEqual(asked, ['mcp.exa.ai'] * 2)
        self.assertEqual(pages, ['html.duckduckgo.com'])                    # left alone after its first bot check
        found = json.dumps({'results': [{'url': 'https://a.org/b', 'title': 'A', 'publish_date': None, 'excerpts': ['One.', 'Two 2.']}]})
        with patch.object(web_tools, 'get_public_text', side_effect=public), self.no_services({'mcp.parallel.ai': found}):
            self.assertEqual(json.loads(web_tools.search('some thing')), [{'title': 'A', 'url': 'https://a.org/b', 'snippet': 'One. Two 2.', 'via': 'parallel.ai'}])

    def test_news_without_a_subject_comes_from_news_sites(self):
        at = time.strftime('%a, %d %b %Y %H:%M:%S GMT', time.gmtime(time.time() - 3600))

        def public(url):
            host = urlsplit(url).hostname
            if 'duckduckgo' in host:
                return self.BOT_CHECK, 'text/html', url
            return (f'<rss><channel><item><title>Story of {host}</title><link>https://{host}/1?from=rss</link><pubDate>{at}</pubDate><description>It happened.</description></item>'
                    f'<item><title>Old</title><link>https://{host}/2</link><pubDate>Mon, 05 Jan 2015 10:00:00 GMT</pubDate></item></channel></rss>'), 'text/xml', url
        with patch.object(web_tools, 'get_public_text', side_effect=public), self.no_services({'mcp.exa.ai': self.EXA}) as asked:
            for query, host in (('What has happened lately in the world?', 'feeds.bbci.co.uk'), ('co się dzieje na świecie', 'tvn24.pl')):
                rows = json.loads(web_tools.search(query))
                self.assertEqual(len(rows), 2)                              # one of each site, nothing old
                self.assertEqual(rows[0]['url'], f'https://{host}/1')
                self.assertRegex(rows[0]['snippet'], r'^\d{4}-\d\d-\d\d: It happened\.$')
            self.assertEqual(asked, [])
            web_tools.search('news about Blender')
            web_tools.search('latest version')
            self.assertEqual(asked, ['mcp.exa.ai'] * 2)

    def test_search_says_when_nothing_can_be_reached(self):
        with patch.object(web_tools, 'get_public_text', side_effect=OSError('down')), self.no_services():
            with self.assertRaisesRegex(OSError, 'No search service'):
                web_tools.search('capital of Peru')

    def test_results_are_never_cut_in_the_middle(self):
        rows = [{'title': f'T{i}', 'url': f'https://a.org/{i}', 'snippet': 'word ' * 45} for i in range(24)]
        with patch.object(web_tools, '_search', return_value=rows):
            short = json.loads(web_tools.search('x', most=3900))
        self.assertTrue(10 < len(short) < 24)
        box = HarnessSandbox(public_web=True)
        try:
            with patch.object(web_tools, 'search', return_value='x' * 9000), patch.object(web_tools, 'fetch', return_value='y' * 6000):
                self.assertEqual([len(box.execute('web_search', {'query': 'a'})[1]), len(box.execute('web_fetch', {'url': 'b'})[1])], [9000, 6000])
            (box.root / 'long.txt').write_text('\n'.join(f'line {i} of a long file' for i in range(1, 901)))
            box.page_chars = web_tools.GUEST_PAGE_CHARS
            ok, first = box.execute('read_file', {'path': 'long.txt'})
            said = first.splitlines()[-1]
            self.assertRegex(said, r'^\[The file has 900 lines\. To read on, call read_file with start_line \d+\.\]$')
            start = int(said.split()[-1].rstrip('.]'))
            self.assertTrue(box.execute('read_file', {'path': 'long.txt', 'start_line': start})[1].startswith(f'{start}: line {start} '))
            self.assertEqual(box.execute('read_file', {'path': 'long.txt', 'start_line': 5, 'end_line': 6})[1], '5: line 5 of a long file\n6: line 6 of a long file')
            box.page_chars = web_tools.LOCAL_PAGE_CHARS                     # MP-02 gets what it was trained with
            self.assertTrue(box.execute('read_file', {'path': 'long.txt'})[1].endswith('...[truncated]'))
        finally:
            box.close()

    def test_arguments_with_other_names(self):
        tidy = tool_json.tidy
        self.assertEqual(tidy('read_file', {'file_path': 'a.py', 'start_line': '3', 'end_line': None, 'why': 'x'}), {'path': 'a.py', 'start_line': 3})
        self.assertEqual(tidy('edit_file', {'path': 'a', 'old_string': 'x', 'new_string': ''}), {'path': 'a', 'old_text': 'x', 'new_text': ''})
        self.assertEqual(tidy('write_file', {'path': 'a.json', 'content': {'b': 1}}), {'path': 'a.json', 'content': '{\n  "b": 1\n}'})
        self.assertEqual(tidy('web_search', {'queries': ['a b', 'c'], 'num_results': 5}), {'query': 'a b c'})
        self.assertEqual(tidy('run_shell', {'cmd': ['bash', '-c', 'ls -l'], 'timeout': 5}), {'command': "bash -c 'ls -l'"})
        self.assertEqual(tidy('unknown', {'x': None}), {'x': None})

    def test_publisher_search_fallback(self):
        def public(url):
            if 'duckduckgo.com' in url:
                return '<html><script src="//duckduckgo.com/anomaly.js"></script></html>', 'text/html', url
            if '/api/models?' in url:
                return json.dumps([{'id': 'SimilarLab/Test'}, {'id': 'Lab/Text-01'}]), 'application/json', url
            if url == 'https://huggingface.co/Lab':
                return ('<p>Recent Activity</p><p>Organization Card</p><p>Open model research</p>'
                        '<p>Training language models</p>'), 'text/html', url
            if 'wikipedia.org' in url:
                return '{"pages":[]}', 'application/json', url
            raise AssertionError(url)

        with patch.object(web_tools, 'get_public_text', side_effect=public), self.no_services() as asked:
            result = json.loads(web_tools.search('what is lab?'))
            self.assertEqual([r['url'] for r in result], ['https://huggingface.co/Lab'])
            self.assertIn('Open model research', result[0]['snippet'])
            self.assertNotIn('Recent Activity', web_tools.fetch(result[0]['url']))
            self.assertEqual(json.loads(web_tools.search('similar')), [])
            self.assertEqual(json.loads(web_tools.search('Lab Text-01'))[0]['title'], 'Lab/Text-01')
            self.assertEqual(json.loads(web_tools.search('Lab weather')), [])
            self.assertEqual(asked, ['mcp.exa.ai', 'mcp.parallel.ai'])       # both turned it away, so neither is asked again

    def test_isolation(self):
        app, chat = self.app, self.chat
        first = chat.session
        key = chat.sandbox.preview_key
        app.upload({'name': 'index.html', 'key': key, 'content': 'FIRST'})
        (first.folder / 'private.bin').write_bytes(b'\x00' * 300000)
        chat.handle('/new')
        second = chat.session
        self.assertNotEqual(first.folder, second.folder)
        self.assertEqual(list(second.folder.iterdir()), [])
        with self.assertRaises(HarnessError):
            app.file('index.html', key)
        with self.assertRaises(HarnessError):
            app.upload({'name': 'index.html', 'key': key, 'content': 'stale'})
        app.upload({'name': 'index.html', 'key': chat.sandbox.preview_key, 'content': 'SECOND'})
        (second.folder / 'link').symlink_to(first.folder)
        self.assertFalse(chat.sandbox.execute('read_file', {'path': 'link/index.html'})[0])
        ok, result = chat.sandbox.execute('run_shell', {'command': 'cat index.html; test ! -f link/index.html'})
        self.assertTrue(ok, result)
        self.assertIn('SECOND', result)
        chat.resume(S.Session.load(first.path))
        self.assertEqual(app.file('index.html', chat.sandbox.preview_key).read_text(), 'FIRST')
        self.assertEqual((chat.sandbox.root / 'private.bin').stat().st_size, 300000)
        chat.handle('/clear')
        self.assertFalse(list(chat.sandbox.root.iterdir()))
        app.session({'action': 'delete', 'id': second.id})
        self.assertFalse(second.folder.exists())
        self.assertFalse(second.path.exists())
        self.assertEqual((first.folder / 'index.html').read_text(), 'FIRST')

    def test_old_snapshot_restored_once(self):
        old = S.Session.new('model', 'local', {'web': False})
        old.data.update(id='20261215-101010-cafe', title='legacy', files={'index.html': 'old'})
        old.save()
        self.chat.resume(S.Session.load(old.path))
        self.assertEqual((old.folder / 'index.html').read_text(), 'old')
        (old.folder / 'index.html').unlink()
        self.chat.new_session()
        self.chat.resume(S.Session.load(old.path))
        self.assertFalse((old.folder / 'index.html').exists())

    def test_edit_preserves_original_and_votes(self):
        app, chat = self.app, self.chat
        original = chat.session
        for line in ['earlier', 'change me', 'future']:
            chat.handle(line)
        (original.folder / 'index.html').write_text('kept')
        self.assertEqual(sum(b['kind'] == 'actions' for b in app.hub.blocks), 3)
        app.reply({'session': original.id, 'index': 2, 'action': 'rate', 'vote': -1})
        self.assertEqual(S.Session.load(original.path).data['feedback'], {'2': -1})
        app.reply({'session': original.id, 'index': 2, 'action': 'edit', 'text': '/new'})
        self.start_worker()
        self.wait_state(lambda state: not state['running'] and state['last'] is not None)
        self.assertEqual(chat.backend.seen, ['earlier', '/new'])
        self.assertNotEqual(chat.session.id, original.id)
        self.assertEqual(chat.session.data['feedback'], {})
        self.assertEqual(len(S.Session.load(original.path).data['transcript']), 6)
        self.assertEqual(len(chat.session.data['transcript']), 4)
        self.assertEqual((chat.session.folder / 'index.html').read_text(), 'kept')
        (chat.session.folder / 'index.html').write_text('different')
        self.assertEqual((original.folder / 'index.html').read_text(), 'kept')
        with self.assertRaises(HarnessError):
            app.reply({'session': original.id, 'index': 2, 'action': 'rate', 'vote': 1})
        chat.resume(S.Session.load(original.path))
        self.assertEqual([b['vote'] for b in app.hub.blocks if b['kind'] == 'actions'], [0, -1, 0])

    def test_failed_retry(self):
        self.chat.handle('one')
        session = self.chat.session
        self.chat.backend.fail = True
        with self.assertRaisesRegex(HarnessError, 'Synthetic failure'):
            self.chat.regenerate(0, 'different')
        self.assertEqual(self.chat.session, session)
        self.assertEqual([s.id for s in S.recent()], [session.id])
        self.assertEqual(list(S.WORKSPACES.iterdir()), [session.folder])

    def test_export(self):
        chat = self.chat
        chat.handle('a synthetic message with address demo@example.org')
        chat.handle('negative')
        self.app.reply({'session': chat.session.id, 'action': 'rate', 'index': 2, 'vote': -1})
        (chat.session.folder / 'index.html').write_text('THIS_MUST_NEVER_APPEAR')
        chat.regenerate(2, 'second try')
        chat.new_session()
        rows = [{'role': 'user', 'content': 'inspect'},
                {'role': 'assistant', 'content': '', 'tool_calls': [{'name': 'list_dir', 'arguments': {
                    'path': '.', 'api_key': 'synthetic-secret-value'}}]},
                {'role': 'tool', 'content': 'file.txt'},
                {'role': 'assistant', 'content': 'long result ' * 5500, 'reasoning': 'count', 'effort': 'low'}]
        chat.session.record(rows, [], {})
        with patch('socket.create_connection', side_effect=AssertionError('Network access')):
            info = self.app.dataset({'action': 'prepare'})
        self.assertEqual((info['chats'], info['dislikes']), (3, 1))
        self.assertTrue(info['train'] and info['val'])
        with ZipFile(self.app.archive(info['name'])) as archive:
            self.assertIsNone(archive.testzip())
            self.assertEqual(set(archive.namelist()), {'train_ids.bin', 'val_ids.bin', 'train_mask.bin', 'val_mask.bin',
                                                       'meta.json', 'conversations.json', 'conversations.bin'})
            meta = json.loads(archive.read('meta.json'))
            index = json.loads(archive.read('conversations.json'))
            raw = archive.read('conversations.bin')
            self.assertEqual(index['sha256'], hashlib.sha256(raw).hexdigest())
            for name, digest in meta['sha256'].items():
                self.assertEqual(digest, hashlib.sha256(archive.read(name)).hexdigest())
            for split in ['train', 'val']:
                self.assertEqual(len(archive.read(split+'_ids.bin')), 2 * 4097 * meta[split]['rows'])
                mask = np.frombuffer(archive.read(split+'_mask.bin'), dtype=np.uint8)
                self.assertEqual(int(mask.sum()), meta[split]['supervised_tokens'])
                self.assertFalse(mask.reshape(-1, 4097)[:, 0].any())
            from tokenizers import Tokenizer
            tok = Tokenizer.from_file(str(dataset.TOKENIZER_FILE))
            text = tok.decode(np.frombuffer(raw, dtype='<u2').tolist())
            self.assertNotIn('THIS_MUST_NEVER_APPEAR', text)
            self.assertNotIn('demo@example.org', text)
            self.assertNotIn('synthetic-secret-value', text)
            self.assertIn('negative', text)
            self.assertIn('[email]', text)
            self.assertIn('list_dir', text)
            self.assertNotIn(str(self.root), json.dumps(meta))
            rows[1]['tool_calls'][0]['arguments']['api_key'] = '[secret]'
            target_count = sum(encode_conversation(tok, rows)[1])
            target_count += 2 * sum(encode_conversation(tok, [{'role': 'assistant', 'content': 'A test answer.'}])[1])
            self.assertEqual(info['targets'], target_count)
            self.assertEqual(sum(record['turns'][0]['repeated'] for record in index['conversations']), 1)

    def test_thinking_is_offered_for_sft_releases_only(self):
        folder = self.root / 'checkpoints'
        folder.mkdir()
        self.chat.backend.model = 'MP-02 · checkpoints step 414'
        for name, known in (('inference.pt', None), ('epoch_1_inference.pt', True), ('epoch_2_inference.pt', True),
                            ('inference.pt', True), ('fix_sft_inference.pt', True), ('base_40801.pt', None),
                            ('fix_pretrain_inference.pt', None), ('inference_step_028321.pt', None)):
            self.args.release = folder / name
            self.args.release.touch()
            self.assertIs(self.app.state()['model']['thinking'], known, name)
        self.args.release = folder / 'epoch_2_inference.pt'
        self.app.settings({'dev': True})
        for effort in ('off', 'low', 'medium'):
            self.app.settings({'effort': effort})
            state = self.app.state()
            self.assertEqual((state['settings']['effort'], state['thinking_note']), (effort, ''))
        with self.assertRaises(HarnessError):
            self.app.settings({'effort': 'high'})
        self.chat.backend = None                 # the same before the checkpoint has loaded
        self.assertIs(self.app.state()['model']['thinking'], True)
        self.assertEqual(self.app.state()['thinking_note'], '')
        self.chat.backend = Model()
        for name in ('MP-02-500M-40801', 'MP-02-500M-28321'):
            self.args.release, self.chat.backend.model = self.root / name, name
            state = self.app.state()
            self.assertIs(state['model']['thinking'], False)
            self.assertIn('was not trained to think', state['thinking_note'])

    def test_one_conversation(self):
        self.chat.handle('only')
        info = self.app.dataset({'action': 'prepare'})
        self.assertEqual((info['train'], info['val']), (1, 0))
        self.app.reply({'session': self.chat.session.id, 'action': 'rate', 'index': 0, 'vote': -1})
        info = self.app.dataset({'action': 'prepare'})
        self.assertEqual((info['train'], info['val'], info['chats']), (0, 0, 1))

    def test_exactly_256_supervised_tokens(self):
        from menro.chat import special_ids
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(dataset.TOKENIZER_FILE))
        examples = dataset._windows(np.arange(257), np.array([0] + [1]*256, dtype=np.uint8),
                                    [{'offset': 0, 'length': 257, 'turns': []}])
        meta = dataset._pack(self.root, 'train', examples, special_ids(tok))
        self.assertEqual(meta['supervised_tokens'], 256)


class TestLookup(unittest.TestCase):
    """Ranking, several sites, a failed page, and the power phrase. No desktop app."""

    def test_year_does_not_drop_the_project_site(self):
        rows = [
            {'title': 'Fedora Linux', 'url': 'https://fedoraproject.org/', 'snippet': 'The Fedora Project'},
            {'title': 'Fedora Linux', 'url': 'https://en.wikipedia.org/wiki/Fedora_Linux', 'snippet': 'A Linux distribution'},
            {'title': 'Unrelated weather', 'url': 'https://example.com/weather', 'snippet': 'rain'},
        ]
        ranked = web_tools._rank('fedora latest version release date 2026', rows)
        hosts = [urlsplit(row['url']).hostname for row in ranked]
        self.assertIn('fedoraproject.org', hosts)
        self.assertIn('en.wikipedia.org', hosts)
        self.assertNotIn('example.com', hosts)

    def test_one_url_per_site(self):
        rows = [
            {'url': 'https://en.wikipedia.org/wiki/Fedora_Linux'},
            {'url': 'https://en.wikipedia.org/wiki/Fedora'},
            {'url': 'https://fedoraproject.org/'},
            {'url': 'http://fedoraproject.org/insecure'},
        ]
        self.assertEqual(web_tools.diverse_urls(rows), [
            'https://en.wikipedia.org/wiki/Fedora_Linux', 'https://fedoraproject.org/'])

    def test_links_come_from_the_page_source(self):
        page = '''<html><head><title>Fedora Linux 43</title>
            <meta name="description" content="Download Fedora Linux."></head>
            <body><a href="/static/logo.png">logo</a>
            <a href="https://example.com/elsewhere">elsewhere</a>
            <a href="/releases/">releases</a>
            <a href="/workstation/download">download</a></body></html>'''
        self.assertEqual(web_tools.source_lines(page), 'Title: Fedora Linux 43\nDownload Fedora Linux.')
        links = web_tools.same_site_links(page, 'https://fedoraproject.org/')
        self.assertEqual(links, [
            'https://fedoraproject.org/releases/', 'https://fedoraproject.org/workstation/download'])
        self.assertEqual(web_tools.pick_links(links, 'latest fedora release')[0], 'https://fedoraproject.org/releases/')

    def test_search_lists_results_and_the_model_chooses_the_page(self):
        """Search no longer opens pages on its own. The model fetches the result it wants."""

        class Script:
            provider = 'local'

            def __init__(self):
                self.calls = 0

            def complete(self, messages, effort, budget, emit, tools=True, **_):
                self.calls += 1
                if self.calls == 1:
                    return Reply('', calls=[{'name': 'web_search', 'arguments': {'query': 'latest fedora'}}])
                if self.calls == 2:
                    self.seen = [dict(row) for row in messages]
                    return Reply('', calls=[{'name': 'web_fetch', 'arguments': {'url': 'https://fedoraproject.org/releases/latest'}}])
                emit('reply', 'Fedora Linux 43.')
                return Reply('Fedora Linux 43.')

        events, messages = [], [{'role': 'user', 'content': 'latest fedora'}]
        script = Script()
        fetched = []
        box = SimpleNamespace(request='latest fedora', query='', page_chars=1600, web_off=False)

        def execute(name, arguments):
            if name == 'web_search':
                return True, json.dumps([
                    {'title': 'Fedora', 'url': 'https://fedoraproject.org/', 'snippet': 'Fedora'},
                    {'title': 'Fedora Linux', 'url': 'https://fedoraproject.org/releases/latest', 'snippet': 'Current release'},
                ])
            fetched.append(arguments['url'])
            return True, 'Source: https://fedoraproject.org/releases/latest\n\nFedora Linux 43 is the current release.'

        box.execute = execute
        answer, _usage = engine.turn(script, box, messages, 'off', 50, 4, lambda kind, text: events.append((kind, text)))
        self.assertEqual((answer, script.calls, fetched), ('Fedora Linux 43.', 3, ['https://fedoraproject.org/releases/latest']))
        seen = '\n'.join(row['content'] for row in script.seen if row['role'] == 'tool')
        self.assertIn('fedoraproject.org/releases/latest', seen)
        self.assertNotIn('web_fetch', seen)
        self.assertEqual(box.page_chars, 1600)

    def test_a_reply_with_more_than_four_calls_runs_them_all(self):
        urls = [f'https://example.com/{n}' for n in range(7)]
        ran, asked = [], []

        def complete(messages, effort, budget, emit, **_):
            asked.append([dict(row) for row in messages])
            if len(asked) == 1:
                return Reply('', calls=[{'name': 'web_fetch', 'arguments': {'url': url}} for url in urls])
            return Reply('Read all seven.')

        def execute(name, arguments):
            ran.append(arguments['url'])
            return True, 'page ' + arguments['url']

        box = SimpleNamespace(request='', query='', page_chars=1600, web_off=False, execute=execute)
        messages = [{'role': 'user', 'content': 'compare these pages'}]
        answer, _usage = engine.turn(SimpleNamespace(provider='local', complete=complete), box, messages, 'off', 50, 2,
                                     lambda *_: None, stop_repeats=True)
        self.assertEqual((answer, ran, len(asked)), ('Read all seven.', urls, 2))
        # The model sees every result, in order and matched to its call.
        self.assertEqual([call['id'] for call in asked[1][1]['tool_calls']], [row['tool_call_id'] for row in asked[1][2:]])
        self.assertEqual([row['content'] for row in asked[1][2:]], ['page ' + url for url in urls])

    def test_a_large_batch_still_stops_on_repeats_and_on_the_turn_budget(self):
        def run(urls, **options):
            ran = []

            def execute(name, arguments):
                ran.append(arguments['url'])
                return True, 'page'

            def complete(*_, **__):
                return Reply('', calls=[{'name': 'web_fetch', 'arguments': {'url': url}} for url in urls])

            box = SimpleNamespace(request='', query='', page_chars=1600, web_off=False, execute=execute)
            with self.assertRaises(engine.EpisodeIncomplete) as stopped:
                engine.turn(SimpleNamespace(provider='local', complete=complete), box, [{'role': 'user', 'content': 'x'}],
                            'off', 50, 2, lambda *_: None, **options)
            return str(stopped.exception), ran

        message, ran = run(['a'] * 6, stop_repeats=True)
        self.assertIn('kept repeating', message)
        self.assertEqual(ran, ['a'])
        message, ran = run(list('abcdef'))
        self.assertIn('tool-turn limit', message)
        self.assertEqual(ran, list('abcdef') * 2)

    def test_duckduckgo_page_lists_twenty_four_and_the_next_offset(self):
        rows = []
        for number in range(1, 25):
            rows.append(
                f'<a class="result__a" href="https://duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fitem-{number}">'
                f'Item {number} controller</a><a class="result__snippet">Snippet {number}</a>')
        page = '<html>' + ''.join(rows) + '</html>'
        parsed = web_tools._parse_ddg(page)
        self.assertEqual(len(parsed), 24)
        self.assertEqual(parsed[0]['url'], 'https://example.com/item-1')
        self.assertEqual(parsed[23]['title'], 'Item 24 controller')
        self.assertIsNone(web_tools._parse_ddg('<html><script src="//duckduckgo.com/anomaly.js"></script></html>'))

        def public(url):
            self.assertIn('html.duckduckgo.com/html/', url)
            if 's=48' in url:
                return '<html><script src="//duckduckgo.com/anomaly.js"></script></html>', 'text/html', url
            if 's=24' in url:
                body = ('<a class="result__a" href="https://duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fmore">'
                        'More controller</a><a class="result__snippet">Next page</a>')
                return '<html>' + body + '</html>', 'text/html', url
            return page, 'text/html', url

        with patch.object(web_tools, 'get_public_text', side_effect=public), TestHarness.no_services():
            first = json.loads(web_tools.search('steam controller specs'))
            more = json.loads(web_tools.search('steam controller specs', 24))
            empty = json.loads(web_tools.search('steam controller specs', 48))
        self.assertEqual(len(first), 24)
        self.assertEqual(more[0]['url'], 'https://example.com/more')
        self.assertEqual(empty, [])

    def test_menu_line_does_not_keep_the_language_list(self):
        lines = ['Install Steam', 'English', 'Deutsch', 'Français', 'Español', 'Polski', '日本語']
        kept = web_tools._without_lists(lines, web_tools._words('steam controller'))
        self.assertEqual(kept, [])

    def test_fetch_shows_links_from_the_page(self):
        page = '''<html><head><title>Warhammer 40,000</title></head><body>
            <p>Warhammer 40,000 is a science-fiction setting.</p>
            <a href="/wiki/Warhammer_40,000:_Space_Marine">Space Marine</a>
            <a href="/wiki/Special:UserLogin">Log in</a>
            </body></html>'''

        def public(url):
            return page, 'text/html', url

        with patch.object(web_tools, 'get_public_text', side_effect=public):
            shown = web_tools.fetch('https://en.wikipedia.org/wiki/Warhammer_40,000', 'protagonist space marine')
        self.assertIn('science-fiction setting', shown)
        self.assertIn('Links:', shown)
        self.assertIn('https://en.wikipedia.org/wiki/Warhammer_40,000:_Space_Marine', shown)
        self.assertNotIn('UserLogin', shown)

    def test_power_phrase(self):
        self.assertIn('77760000000000', calculator.calculate('600 to the power of 5'))
        self.assertEqual(calculator.find_expression('whats 600 to the power of 5'), '600 ** 5')
        self.assertIn('1024', calculator.calculate('2 do potęgi 10'))

    def test_reply_loop_is_cut(self):
        line = 'Gemini 4 Neon: a model with four listed functions and a made-up size.'
        self.assertEqual(cut_repeat(line + '\n' + line), line)
        self.assertEqual(cut_repeat('Plot.\n' + '魔' * 12), 'Plot.\n魔')
        self.assertIsNone(cut_repeat('The account number is 00000000.'))


if __name__ == '__main__':
    unittest.main()
