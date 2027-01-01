"""Dungeon: adventures, their moves and world, the settings, and files that are shown while they are written."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_harness as base
import app as state
import dataset
import drafting
from providers import HarnessError, Reply
import sessions as S
import share
import story
import world

OPENING = ('You are Ada, a ranger from the northern woods. You carry a hunting bow, a lantern and your brother’s silver ring.\n\n'
           'Now you stand before the broken gate of Harrowgate. Somewhere behind the walls a bell rings once.')
SCENES = ['The door gives way and a cold wind reaches your face. Something moves in the dark.',
          'A woman lifts her lamp. “I am Maren,” she says. “I want the bell back.” She hands you a rusty iron key.',
          'The stairs end at the water. Far below, a second light answers yours.',
          'A dog barks twice and falls silent. The snow on the step shows no prints but your own.']


class TestStory(unittest.TestCase):
    setUp_base = base.TestHarness.setUp
    wait_state = base.TestHarness.wait_state

    def setUp(self):
        self.setUp_base()
        self.chat.local = self.chat.backend
        self.app.settings({'dev': True})
        self.scenes = list(SCENES)
        self.asked = []

        def complete(messages, effort, budget, emit, **options):
            self.asked.append((messages, effort, options))
            scene = self.scenes.pop(0)
            if isinstance(scene, Exception):
                raise scene
            for word in scene.split(' '):
                emit('reply', word + ' ')
            return Reply(scene, usage={'completion_tokens': 20})
        p = patch.object(self.chat.backend, 'complete', complete)
        p.start()
        self.addCleanup(p.stop)
        self.app.worker_thread = None

    def send(self, action, **fields):
        return self.app.story({'action': action, 'session': self.chat.session.id, **fields})

    def move(self, kind, text=''):
        """What the worker does with a move of the page."""
        self.send('move', kind=kind, text=text)
        self.app.play(self.app.queued.popleft())
        self.chat.cancel.clear()

    def begin(self, **fields):
        self.app.session({'action': 'new', 'story': True})
        self.send('begin', **(fields or {'text': OPENING}))

    def texts(self):
        return [row['content'] for row in self.chat.rows]

    def shown(self):
        return [(block['index'], block['text']) for block in self.app.hub.blocks if block['kind'] == 'part']

    def same(self):
        self.assertEqual(self.shown(), list(enumerate(self.texts())))

    def test_a_turn_reads_like_a_story(self):
        for kind, text, wanted in (
                ('do', 'open the door', 'You open the door.'), ('do', 'I take my bow and I hide', 'You take your bow and you hide.'),
                ('do', 'You run!', 'You run!'), ('do', "I'm hiding", 'You are hiding.'), ('say', '"who are you?"', 'You say “who are you?”'),
                ('say', 'come out', 'You say “come out.”'), ('story', ' Night falls. ', 'Night falls.'), ('guide', 'a storm begins', 'a storm begins')):
            self.assertEqual(story.written(kind, text), wanted)
        polish = 'Stoisz przed starą bramą. Deszcz pada na twoją twarz, a w ręku trzymasz latarnię.'
        self.assertEqual(story.written('do', 'wchodzę do środka', polish), 'Wchodzę do środka.')

    def test_take_a_turn_continue_retry_edit_and_erase(self):
        self.begin()
        self.assertEqual(self.texts(), [OPENING])
        self.assertEqual(self.chat.session.label(), 'You are Ada, a ranger from the northern woods')
        self.move('do', 'push the gate')
        self.assertEqual(self.texts()[1:], ['You push the gate.', SCENES[0]])
        messages, effort, options = self.asked[-1]
        self.assertEqual((effort, options['tools'], [row['role'] for row in messages]), ('off', False, ['system', 'user', 'assistant', 'user']))
        self.move('continue')
        self.assertEqual(self.texts()[3:], [SCENES[1]])
        self.assertEqual(self.asked[-1][0][-1], {'role': 'user', 'content': 'Continue.'})
        self.move('retry')                                              # only the last part is written again
        self.assertEqual(self.texts()[3:], [SCENES[2]])
        self.assertIn(SCENES[1], self.asked[-1][2]['fresh'])
        self.same()
        self.send('edit', index=3, text='The stairs are gone.')
        self.assertEqual(self.texts()[3], 'The stairs are gone.')
        self.same()
        self.send('erase')
        self.send('erase')
        self.assertEqual(self.texts()[1:], ['You push the gate.'])
        self.move('retry')                                              # the move is still there, so it is answered anew
        self.assertEqual(self.texts()[1:], ['You push the gate.', SCENES[3]])
        self.same()
        saved = S.Session.load(self.chat.session.path).data
        self.assertEqual([row['content'] for row in saved['transcript']], self.texts())
        for _ in range(2):
            self.send('erase')
        with self.assertRaisesRegex(HarnessError, 'Only the beginning'):
            self.send('erase')
        with self.assertRaisesRegex(HarnessError, 'Write some text'):
            self.send('edit', index=0, text=' ')
        with self.assertRaisesRegex(HarnessError, 'nothing to retry'):
            self.chat.play('retry')

    def test_a_guide_steers_one_part_and_is_not_told(self):
        self.begin(text='You wake up in a tent. It is snowing.')
        self.assertEqual(self.chat.session.label(), 'You wake up in a tent')
        self.move('guide', 'a wolf comes')
        self.assertIn('this happens: a wolf comes', self.asked[-1][0][-1]['content'])
        self.assertEqual(self.chat.rows[1]['move'], 'guide')
        self.move('do', 'look up')
        self.assertNotIn('wolf', json.dumps(self.asked[-1][0]))
        self.send('erase')
        self.send('erase')
        self.send('erase')                                              # takes the wish with the part it was for
        self.assertEqual(len(self.chat.rows), 1)

    def test_a_stopped_or_failed_turn_leaves_the_story_as_it_was(self):
        self.begin()
        self.move('do', 'wait')
        before, client = self.texts(), self.app.hub.subscribe(self.app.state)
        self.scenes = [HarnessError('The server is gone.')]
        self.move('do', 'run away')
        self.assertEqual(self.texts(), before)
        self.same()
        sent = []
        while not client.empty():
            sent.append(client.get())
        self.assertIn({'op': 'unsent', 'queued': ['run away'], 'kind': 'do'}, sent)
        self.scenes = [HarnessError('The server is gone.')]
        self.move('retry')
        self.assertEqual(self.texts(), before)
        self.same()

        def stop(messages, effort, budget, emit, **_):
            for piece in ('The bell rings again. ', 'You see a ', 'hand'):
                if piece == 'hand' or not keep:
                    self.chat.cancel.set()
                emit('reply', piece)
        for keep in (True, False):
            with patch.object(self.chat.backend, 'complete', stop):
                self.move('do', 'listen')
            self.assertEqual(self.texts()[len(before):], ['You listen.', 'The bell rings again.'])   # whole sentences stay, a stop before that changes nothing
            self.same()

    def test_repeated_sentences_are_left_out_and_asked_again(self):
        self.begin()
        self.move('continue')
        self.scenes = [SCENES[0], SCENES[1]]
        self.move('continue')
        self.assertEqual(self.texts()[1:], SCENES[:2])
        self.same()
        self.assertEqual(story.tidy('Sure, here is the next part: **Snow falls.** What do you do next?', ''), 'Snow falls.')

    def test_adventures_have_their_own_list_and_are_no_training_data(self):
        self.chat.session.data.update(title='A chat', transcript=[{'role': 'user', 'content': 'Hello'}, {'role': 'assistant', 'content': 'Hi.'}])
        plain = self.chat.session
        plain.save()
        self.begin()
        self.move('do', 'wait')
        adventure = self.chat.session
        self.assertEqual({row['title']: row['story'] for row in self.app.catalog.rows()}, {'A chat': False, 'You are Ada, a ranger from the northern woods': True})
        self.assertEqual([row.id for row in S.recent(stories=False)], [plain.id])
        with patch.object(share, 'SHARED', self.root / 'shared'):
            shared = share.prepare([adventure, plain], '')
        self.assertEqual((len(shared['rows']), shared['skipped'][0][1]), (1, 'adventures stay on this computer'))
        from urllib.parse import urlsplit
        counts = self.app.get(urlsplit('/api/data'))
        self.assertEqual((counts['chats'], counts['stories']), (1, 1))
        self.app.session({'action': 'open', 'id': plain.id})
        self.app.session({'action': 'open', 'id': adventure.id})
        self.assertEqual(self.chat.interaction, 'dungeon')
        self.same()
        with self.assertRaisesRegex(HarnessError, 'list has changed'):
            self.app.session({'action': 'clear', 'story': True, 'count': 2})
        self.app.session({'action': 'clear', 'story': True, 'count': 1})
        self.assertEqual([row['title'] for row in self.app.catalog.rows()], ['A chat'])
        self.assertFalse(adventure.path.exists())
        self.assertEqual((self.chat.interaction, self.chat.rows), ('dungeon', []))

    def test_another_model_goes_on_with_the_story(self):
        self.begin()
        folder = self.root / 'other'
        folder.mkdir()
        self.app.switch(folder)
        self.assertEqual((self.chat.interaction, self.chat.backend, len(self.chat.rows)), ('dungeon', None, 1))

    def test_persistent_world(self):
        self.begin()
        self.assertIsNone(self.app.state()['story']['world'])
        with self.assertRaisesRegex(HarnessError, 'no world'):
            self.send('world', world={})
        self.app.settings({'prefs': {'world': True}})
        facts = self.app.state()['story']['world']
        self.assertEqual((facts['name'], facts['items'], facts['place'], facts['condition']),
                         ('Ada', ['hunting bow', 'lantern', 'silver ring'], 'broken gate of Harrowgate', 'unhurt'))
        self.scenes = [SCENES[1], 'The wolf sinks its teeth into your arm. Blood runs down to your hand.']
        self.move('say', 'Who is there?')
        facts = self.app.state()['story']['world']
        self.assertIn('rusty iron key', facts['items'])
        self.assertEqual((facts['people'][0]['name'], facts['people'][0]['goal']), ('Maren', 'I want the bell back'))
        self.move('do', 'attack the wolf with Maren')
        system = self.asked[-1][0][0]['content']
        self.assertIn('rusty iron key', system)
        self.assertIn('Maren’s goal', system)
        self.assertEqual(self.app.state()['story']['world']['health'], 85)
        edited = {**self.app.state()['story']['world'], 'health': 40, 'items': ['a spoon']}
        self.send('world', world=edited)
        self.assertEqual((self.app.state()['story']['world']['health'], self.app.state()['story']['world']['items']), (40, ['a spoon']))
        self.send('erase')                                              # takes back what the part changed
        self.assertEqual(self.app.state()['story']['world']['health'], 100)
        self.send('notes', text='It never stops raining.')
        self.scenes = [SCENES[2]]
        self.move('continue')
        self.assertIn('It never stops raining.', self.asked[-1][0][0]['content'])

    def test_world_rules(self):
        after = lambda move, text, kind='do', start=None: world.observe(start or world.empty(), move, text, kind)
        for text, health in (('The arrow pierces your shoulder.', 70), ('The blade barely misses your head.', 100), ('You cut the rope.', 100),
                             ('The wolf bites the man.', 100), ('You die.', 0), ('You hear a shot. It hits you in the leg.', 85)):
            self.assertEqual(after('', text)['health'], health, text)
        hurt = {**world.empty(), 'health': 40}
        self.assertEqual(after('You sleep.', 'The night is quiet.', start=hurt)['health'], 55)
        self.assertEqual(after('', 'She bandages your arm.', start=hurt)['health'], 70)
        have = {**world.empty(), 'items': ['silver ring', 'rope']}
        self.assertEqual(after('You give the old man the silver ring.', 'He nods.', start=have)['items'], ['rope'])
        self.assertEqual(after('', 'You take a seat. You take the stairs.', start=have)['items'], ['silver ring', 'rope'])
        self.assertEqual(after('You ask Tom to come with you.', 'Tom nods.')['party'], ['Tom'])
        self.assertEqual(after('', 'You reach the village of Ashford.')['place'], 'village of Ashford')
        self.assertEqual(world.clean({'health': 'x', 'items': [1, ' ', 'a'], 'people': [{'name': ''}, 3], 'deeds': None})['items'], ['a'])

    def test_settings(self):
        app, chat = self.app, self.chat
        self.assertEqual(app.state()['prefs']['length'], 'medium')
        app.settings({'prefs': {'length': 'short', 'blur': True, 'web': False, 'memory': 'all', 'budget': 200}})
        self.assertEqual(json.loads(state.PREFS.read_text())['blur'], True)
        self.assertEqual((chat.length, chat.memory, chat.budget), ('short', 'all', 200))
        for wrong in ({'length': 'huge'}, {'blur': 1}, {'budget': 5}, {'unknown': True}, {'dev': True}, {}, None):
            with self.assertRaises(HarnessError):
                app.settings({'prefs': wrong})
        self.assertEqual(app.state()['prefs']['length'], 'short')
        broken = state.App(self.args, None, None, {'length': 7, 'blur': 'yes', 'budget': True})
        self.assertEqual((broken.pref('length'), broken.pref('blur'), broken.pref('budget')), ('medium', False, None))
        import library
        app.settings({'soul': 'You are a pirate.'})
        self.assertIn('pirate', (library.folder() / 'Soul.md').read_text())
        self.assertIn('pirate', chat._system())
        with self.assertRaisesRegex(HarnessError, 'under'):
            app.settings({'soul': 'x' * 5000})
        app.settings({'soul': None})
        self.assertEqual((library.folder() / 'Soul.md').read_text(), library.DEFAULTS['Soul.md'])


class TestDrafts(unittest.TestCase):
    def read(self, text, step, name=''):
        seen = []
        draft = drafting.CallDraft(lambda kind, value: seen.append((kind, value)), name)
        for i in range(0, len(text), step):
            draft.add(text[i:i + step])
        return ''.join(value['text'] for _, value in seen), {(kind, value['tool'], value['target']) for kind, value in seen}

    def test_a_file_is_shown_while_it_is_written(self):
        page = '<h1 class="a">Cats \\ é 🐈</h1>\n\t<p>"Hi"</p>\n'
        for ascii_only in (True, False):
            call = json.dumps({'name': 'write_file', 'arguments': {'path': 'index.html', 'content': page}}, ensure_ascii=ascii_only)
            for step in (1, 3, 7, 1000):
                self.assertEqual(self.read(call, step), (page, {('draft', 'write_file', 'index.html')}))
        self.assertEqual(self.read('{"command": "ls -la"}', 2, 'run_shell'), ('ls -la', {('draft', 'run_shell', '')}))
        self.assertEqual(self.read('{"name": "web_search", "arguments": {"query": "cats"}}', 2), ('', set()))

    def test_a_reply_that_is_a_file(self):
        for only_html, text, wanted in ((False, '```python\nprint(1)\n', 'print(1)\n'), (True, 'I will write it.', ''),
                                        (True, '<!doctype html><p>', '<!doctype html><p>'), (True, '```html\n<p>', '<p>')):
            seen = []
            listen = drafting.watch(lambda kind, value: seen.append(value['text']), 'a', only_html)
            for letter in text:
                listen('reply', letter)
            self.assertEqual(''.join(seen), wanted)

    def test_the_finished_step_replaces_the_draft(self):
        from transcript import Hub
        hub = Hub()
        for piece in ('one\n', 'two'):
            hub.emit('draft', {'tool': 'write_file', 'target': 'a.txt', 'text': piece})
        self.assertEqual([(b['kind'], b['text']) for b in hub.blocks], [('draft', 'one\ntwo')])
        hub.emit('tool', 'write_file {}')
        self.assertEqual([b['kind'] for b in hub.blocks], ['tool'])

    def test_a_connected_model_shows_its_file_too(self):
        from providers import parse_stream
        arguments = json.dumps({'path': 'a.py', 'content': 'print("hi")\n'})
        pieces = [{'id': 'x', 'function': {'name': 'write_file', 'arguments': ''}}] + [
            {'function': {'arguments': arguments[i:i + 5]}} for i in range(0, len(arguments), 5)]
        lines = [b'data: ' + json.dumps({'choices': [{'delta': {'tool_calls': [{'index': 0, **piece}]}}]}).encode() for piece in pieces]
        seen = []
        reply = parse_stream([*lines, b'data: [DONE]'], lambda kind, value: seen.append((kind, value)))
        self.assertEqual(''.join(value['text'] for kind, value in seen if kind == 'draft'), 'print("hi")\n')
        self.assertEqual(reply.calls[0]['arguments']['content'], 'print("hi")\n')


if __name__ == '__main__':
    unittest.main()
