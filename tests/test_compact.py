"""A chat that gets too long is compacted, with every kind of model. Offline, with scripted servers."""
import json
from pathlib import Path
import sys
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_connected import Box, Server, native, refusal                         # noqa: E402  sets the paths
import compact                                                                  # noqa: E402
from compact import Compacting, bare, by_hand, request, tidy, with_notes, written_out      # noqa: E402
import engine                                                                   # noqa: E402
from providers import HarnessError, Reply, Teacher, api_messages, text_messages            # noqa: E402

NOTES = '- wants the price of three bikes\n- the red one costs 412 euros'
FULL = 'the request exceeds the available context size'


def user(text, **more):
    return {'role': 'user', 'content': text, **more}


def said(text):
    return {'role': 'assistant', 'content': text, 'reasoning': '', 'effort': 'off'}


class Tools(Box):
    """Every search gives a long result."""
    def execute(self, name, arguments):
        return True, f'result {json.dumps(arguments)} ' + 'word ' * 700


def server(*replies):
    """Writes the notes when it is asked for them, else gives the next reply. Refuses what is too long, like a real one."""
    asked, notes, replies = [], [], list(replies)

    def answer(request, timeout):
        body = json.loads(request.data)
        asked.append(body)
        if len(json.dumps(body['messages'])) > answer.most:
            raise refusal(FULL, 400)
        if 'Write notes now' in str(body['messages'][-1]['content']):
            notes.append(body)
            return Server((answer.notes,))(request, timeout)
        return Server(replies.pop(0) if len(replies) > 1 else replies[0])(request, timeout)
    answer.asked, answer.written, answer.notes, answer.most = asked, notes, NOTES, 10**9
    return answer


def guest(opener, context, told=lambda *_: None):
    compact.rates.clear()
    return Compacting(Teacher('lab', 'm', 'k', url='http://127.0.0.1:1/v1/chat/completions', opener=opener), context, told)


class Small:
    """Stands for MP-02: it counts its tokens exactly, one for four characters."""
    provider, model = 'local', 'MP-02'

    def __init__(self, notes=NOTES):
        self.asked, self.notes = [], notes

    def count(self, rows, effort='off'):
        return sum(len(r['content']) for r in rows) // 4

    def complete(self, rows, effort, budget, emit, **options):
        self.asked.append((rows, options))
        if 'Write notes now' in rows[-1]['content']:
            if isinstance(self.notes, Exception):
                raise self.notes
            return Reply(self.notes)
        return Reply('done')


class Long(unittest.TestCase):
    def test_a_short_chat_is_sent_as_it_is(self):
        line, rows = server(('hi',)), [user('hello')]
        self.assertEqual(guest(line, 16384).complete(rows, 'off', None, compact.quiet).content, 'hi')
        self.assertEqual(line.asked[0]['messages'], [{'role': 'user', 'content': 'hello'}])

    def test_old_messages_make_room_for_notes(self):
        told, line = [], server(('412 euros',))
        rows = [{'role': 'system', 'content': 'be brief'}]
        for i in range(12):
            rows += [user(f'question {i} ' + 'a ' * 1500), said(f'answer {i} ' + 'b ' * 1500)]
        rows.append(user('what does the red one cost?'))
        before = [dict(r) for r in rows]
        model = guest(line, 16384, lambda *a: told.append(a))
        self.assertEqual(model.complete(rows, 'off', None, compact.quiet).content, '412 euros')
        self.assertEqual(rows, before)                                          # the caller's chat stays whole
        first, last = line.asked[0]['messages'], line.asked[-1]['messages']
        self.assertEqual(([m['role'] for m in first[-3:]], len(first)), (['user', 'assistant', 'user'], 26))     # all it has read, and no two questions in a row
        self.assertEqual(line.asked[0]['tools'], line.asked[-1]['tools'])       # the same beginning: the engine need not read it again
        self.assertEqual(last[0]['content'], 'be brief')
        self.assertTrue(last[1]['content'].startswith(compact.HEAD) and NOTES in last[1]['content'])
        self.assertEqual(last[-1]['content'], 'what does the red one cost?')
        self.assertLess(sum(len(m['content']) for m in last) * compact.GUESS, 16384 * .5)
        text, row, steps, written = told[0]
        self.assertEqual((text, steps, written), (NOTES, 0, True))
        self.assertIs(row, next(r for r in rows if bare(last[1]['content']) == r['content']))
        model.complete(rows, 'off', None, compact.quiet)                        # the notes are used again
        self.assertEqual((len(line.written), line.asked[-1]['messages']), (1, last))

    def test_in_the_middle_of_a_long_piece_of_work(self):
        told, seen, calls = [], [], [(native('web_search', {'query': f'bike {i}'}, key=f'c{i}'),) for i in range(9)]
        line = server(*calls, ('The red one costs 412 euros.',))
        rows = [{'role': 'system', 'content': 's'}, user('Compare three bikes')]
        model = guest(line, 8192, lambda *a: told.append(a))
        answer, _ = engine.turn(model, Tools(), rows, 'off', None, 12, lambda k, v='': seen.append((k, v)), stop_repeats=True)
        self.assertEqual(answer, 'The red one costs 412 euros.')
        self.assertEqual(sum(r['role'] == 'tool' for r in rows), 9)             # what is recorded has every step
        self.assertGreaterEqual(len(told), 1)
        self.assertTrue(all(t[2] > 0 and t[1]['content'] == 'Compare three bikes' for t in told))
        self.assertIn(('status', 'Compacting the chat'), seen)
        for body in line.asked:
            sent = body['messages']
            self.assertEqual((sent[0]['role'], sent[1]['role']), ('system', 'user'))
            made = [c['id'] for m in sent for c in m.get('tool_calls') or ()]
            self.assertEqual(made, [m['tool_call_id'] for m in sent if m['role'] == 'tool'])        # no result without its call
            self.assertLess(sum(len(str(m['content'])) for m in sent) * .25, 8192)
        last = line.asked[-1]['messages'][1]['content']
        self.assertEqual((last.count(compact.HEAD), bare(last)), (1, 'Compare three bikes'))         # new notes take the place of the old ones

    def test_an_engine_that_says_it_is_too_long(self):
        line = server(('fine',))
        line.most = 12_000
        rows = [user('one ' + 'a ' * 4000), said('b ' * 4000), user('two')]
        told = []
        model = guest(line, 100_000, lambda *a: told.append(a))                 # nobody knew how little it can read
        model.context = 9000
        compact.rates['m'] = .2
        self.assertEqual(model.complete(rows, 'off', None, compact.quiet).content, 'fine')
        self.assertEqual((len(told), line.asked[-1]['messages'][-1]['content'].endswith('two')), (1, True))

    def test_without_anything_to_leave_out_the_error_is_shown(self):
        line = server(('fine',))
        line.most = 100
        with self.assertRaises(HarnessError):
            guest(line, 1000).complete([user('a ' * 4000)], 'off', None, compact.quiet)

    def test_notes_with_a_tool_call_in_them_are_asked_for_again(self):
        line = server(('fine',))
        first = []

        def notes(request, timeout):
            body = json.loads(request.data)
            if 'Write notes now' in str(body['messages'][-1]['content']) and not first:
                first.append(body)
                return Server((native('web_search', {'query': 'x'}),))(request, timeout)
            return line(request, timeout)
        told = []
        guest(notes, 4000, lambda *a: told.append(a)).complete([user('a ' * 4000), said('b ' * 2000), user('now')], 'off', None, compact.quiet)
        self.assertNotIn('tools', line.written[0])
        self.assertTrue(line.written[0]['messages'][-1]['content'].startswith('The chat so far:'))
        self.assertEqual(told[0][0], NOTES)

    def test_a_stop_while_the_notes_are_written(self):
        class Stop(HarnessError):
            canceled = True
        small = Small(Stop('Stopped.'))
        with self.assertRaises(Stop):
            Compacting(small, 1000).complete([user('a ' * 2000), said('b'), user('now')], 'off', None, compact.quiet)


class Mine(unittest.TestCase):
    ROWS = [user('My dog is called Bruno. ' + 'a ' * 1200), said('Nice. ' + 'b ' * 600), user('What is he called?')]

    def test_mp02_gets_a_short_text_and_keeps_what_the_user_said(self):
        small, told = Small(), []
        Compacting(small, 1000, lambda *a: told.append(a)).complete(self.ROWS, 'off', None, compact.quiet)
        (asked, options), (sent, _) = small.asked
        self.assertEqual((asked[0]['content'], options), (compact.KEEPER, {'tools': False}))
        self.assertLess(len(asked[1]['content']), compact.OWN_ROOM + 1500)
        self.assertTrue(NOTES in sent[0]['content'] and 'My dog is called Bruno' in sent[0]['content'])
        self.assertTrue(told[0][3])

    def test_notes_nobody_could_write(self):
        small, told = Small(HarnessError('no')), []
        self.assertEqual(Compacting(small, 1000, lambda *a: told.append(a)).complete(self.ROWS, 'off', None, compact.quiet).content, 'done')
        self.assertFalse(told[0][3])
        self.assertIn('My dog is called Bruno', small.asked[-1][0][0]['content'])

    def test_text_and_tidy(self):
        rows = [user('u' * 9000), {**said(''), 'tool_calls': [{'id': '1', 'name': 'web_search', 'arguments': {'query': 'q'}}]}, {'role': 'tool', 'content': 'r' * 9000, 'tool_call_id': '1'}, user('look', images=['x', 'y'])]
        for room in (30_000, 9000, 3000, 300):
            self.assertLessEqual(len(written_out(rows, room)), room + 4)
        text = request(rows, 5000)[1]['content']
        for part in ('Assistant used web_search: {"query": "q"}', 'Result of web_search: rrr', '[2 pictures] look'):
            self.assertIn(part, text)
        self.assertEqual(tidy('- one is a point that is long enough\n- one is a point that is long enough\n- two'), '- one is a point that is long enough\n- two')
        self.assertEqual((tidy('ok'), tidy('<|tool_call|>{"name": "x"} and much more text after it')), ('', ''))
        self.assertIn('What your tools gave last:\nrrr', by_hand(rows))
        self.assertEqual(bare(with_notes(with_notes(user('hi'), 'a'), 'b')['content']), 'hi')


class Seen(unittest.TestCase):
    ROWS = [{'role': 'system', 'content': 's'}, user('What is this?', images=['data:image/png;base64,AA'], n=0)]
    PARTS = [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AA'}}, {'type': 'text', 'text': 'What is this?'}]

    def test_pictures_go_to_the_model_in_both_forms(self):
        self.assertEqual(api_messages(self.ROWS, 'lab')[1], {'role': 'user', 'content': self.PARTS})
        self.assertEqual(text_messages(self.ROWS), [{'role': 'system', 'content': 's'}, {'role': 'user', 'content': self.PARTS}])
        joined = text_messages(self.ROWS, alone=True)
        self.assertEqual((len(joined), joined[0]['content'][1]['text']), (1, 's\n\nWhat is this?'))
        self.assertEqual(engine.as_notes(self.ROWS)[-1]['images'], self.ROWS[1]['images'])


if __name__ == '__main__':
    unittest.main()
