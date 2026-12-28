"""Offline regression tests. Run with the model venv. Never use a real chat directory."""
import hashlib
import json
from pathlib import Path
import sys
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
from providers import HarnessError, LocalModel, Reply, parse_stream
import sessions as S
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
            with self.assertRaisesRegex(HarnessError, 'queued'):
                app.session({'action': 'new'})
            self.assertEqual(app.stop({})['queued'], ['queued edit'])
            self.assertEqual(app.state()['model']['activity'], 'Loading')
            app.send({'text': 'next prompt'})
            self.assertEqual(app.state()['queued'], ['next prompt'])
            release.set()
            self.wait_state(lambda state: not state['running'] and state['last'] is not None)
        self.assertEqual(chat.session.id, saved.id)
        self.assertEqual(chat.local.seen, ['saved question', 'next prompt'])
        self.assertEqual(app.state()['model']['activity'], '')
        self.assertEqual(app.state()['queued'], [])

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
        self.app.settings({'mode': 'dungeon'})
        self.assertFalse(chat.sandbox.library)
        self.assertNotIn('Kowalski', chat.messages[0]['content'])

    def test_chat_modes(self):
        app, chat = self.app, self.chat
        chat.local = chat.backend
        app.settings({'mode': 'agent'})
        call = {'name': 'write_file', 'arguments': {'path': 'test.txt', 'content': 'sample'}}
        with patch.object(chat.backend, 'complete', side_effect=[Reply(calls=[call]), Reply('Done.')]):
            chat.handle('Create a text file')
        self.assertEqual((chat.sandbox.root / 'test.txt').read_text(), 'sample')
        self.assertEqual(chat.session.data['transcript'][-1]['content'], 'Done.')
        original = chat.session
        app.session({'action': 'new'})
        self.assertEqual(chat.interaction, 'chat')
        app.settings({'mode': 'dungeon'})
        with patch.object(chat.backend, 'complete', return_value=Reply('A gate opens.')) as model:
            with patch.object(chat.sandbox, 'execute', side_effect=AssertionError('Adventure used a tool')):
                chat.handle('Enter the forest')
                chat.handle('Step through the gate')
            self.assertFalse(model.call_args.kwargs['tools'])
            self.assertIn('A gate opens.', [r['content'] for r in model.call_args.args[0]])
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
        from chat_core import story_scene
        first = 'You hear the gate swing open behind you.'
        reply = Reply(f'{first} A light flickers. {first} You see a', finish_reason='length')
        self.assertEqual(story_scene(reply), f'{first} A light flickers.')

    def test_publisher_search_fallback(self):
        def public(url):
            if 'www.bing.com' in url:
                return '<rss><channel/></rss>', 'text/xml', url
            if '/api/models?' in url:
                return json.dumps([{'id': 'SimilarLab/Test'}, {'id': 'Lab/Text-01'}]), 'application/json', url
            if url == 'https://huggingface.co/Lab':
                return ('<p>Recent Activity</p><p>Organization Card</p><p>Open model research</p>'
                        '<p>Training language models</p>'), 'text/html', url
            if 'wikipedia.org' in url:
                return '{"pages":[]}', 'application/json', url
            raise AssertionError(url)

        with patch.object(web_tools, 'get_public_text', side_effect=public):
            result = json.loads(web_tools.search('what is lab?'))
            self.assertEqual([r['url'] for r in result], ['https://huggingface.co/Lab'])
            self.assertIn('Open model research', result[0]['snippet'])
            self.assertNotIn('Recent Activity', web_tools.fetch(result[0]['url']))
            self.assertEqual(json.loads(web_tools.search('similar')), [])
            self.assertEqual(json.loads(web_tools.search('Lab Text-01'))[0]['title'], 'Lab/Text-01')
            self.assertEqual(json.loads(web_tools.search('Lab weather')), [])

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


if __name__ == '__main__':
    unittest.main()
