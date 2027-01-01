"""Agent mode without a model: a script stands in for its replies, the workspace and its checks are real."""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from agent import DRAFTS, Plan, agent_turn                      # noqa: E402
from providers import IncompleteGeneration, Reply               # noqa: E402
from sandbox import workspace                                   # noqa: E402
import tool_json                                                # noqa: E402

BUG = 'def add(a, b):\n    return a - b\n'
TEST = 'from add import add\nassert add(2, 3) == 5\nprint("ok")\n'


class Script:
    """Gives the prepared replies in order. A draft is given as the file it should contain."""
    model = 'script'

    def __init__(self, *replies, provider='local'):
        self.replies, self.provider, self.asked = list(replies), provider, []

    def complete(self, messages, effort, budget, emit, **options):
        self.asked.append((messages, options))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, str) and options.get('start'):
            return Reply(options['start'] + reply + '\n```')
        return Reply(reply) if isinstance(reply, str) else reply


def call(name, **arguments):
    return Reply(calls=[{'name': name, 'arguments': arguments}])


class TestAgent(unittest.TestCase):
    def run_turn(self, request, *replies, files=None, provider='local'):
        made = workspace(interactive=True, seed=False)
        self.sandbox = made.__enter__()
        self.addCleanup(made.__exit__, None, None, None)
        self.sandbox.verify_writes = True
        for name, text in (files or {}).items():
            (self.sandbox.root / name).write_text(text)
        self.events, self.backend = [], Script(*replies, provider=provider)
        self.messages = [{'role': 'system', 'content': ''}, {'role': 'user', 'content': request}]
        return agent_turn(self.backend, self.sandbox, self.messages, 'off', 500, lambda *e: self.events.append(e))[0]

    def tools(self):
        return [text.split(' ')[0] for kind, text in self.events if kind == 'tool']

    def test_new_program_is_written_run_and_reported(self):
        answer = self.run_turn('Write hi.py that prints hi.', "print('hi')")
        self.assertEqual(self.tools(), ['write_file', 'run_shell'])
        self.assertIn('```output\nhi\n```', answer)
        self.assertEqual(self.messages[-1]['content'], answer)

    def test_draft_with_an_error_is_written_again_with_more_variation(self):
        answer = self.run_turn('Write hi.py that prints hi.', "print('hi'", 'raise SystemExit(3)', "print('hi')")
        self.assertIn('It printed', answer)
        self.assertEqual([text for kind, text in self.events if kind == 'busy'][:2], ['Writing hi.py…', 'Trying hi.py again…'])
        self.assertEqual([options['temperature'] for _, options in self.backend.asked], list(DRAFTS[:3]))

    def test_unfinished_work_is_not_called_done(self):
        answer = self.run_turn('Write hi.py that prints hi.', *(f"print('{i}'" for i in range(len(DRAFTS))))
        self.assertIn('does not work yet', answer)

    def test_fix_is_checked_with_the_command_in_the_request(self):
        answer = self.run_turn('Fix add.py so that python3 test_add.py passes.', BUG.replace('-', '+'),
                               files={'add.py': BUG, 'test_add.py': TEST})
        self.assertIn('Changed `add.py`', answer)
        self.assertIn('This line fails: assert add(2, 3) == 5', self.backend.asked[0][0][0]['content'])
        self.assertEqual((self.sandbox.root / 'add.py').read_text(), BUG.replace('-', '+'))

    def test_failed_fix_puts_the_original_back(self):
        wrong = [f'def add(a, b):\n    return {i}' for i in range(len(DRAFTS))]
        answer = self.run_turn('Fix add.py so that python3 test_add.py passes.', *wrong,
                               files={'add.py': BUG, 'test_add.py': TEST})
        self.assertIn('could not fix', answer)
        self.assertEqual((self.sandbox.root / 'add.py').read_text(), BUG)

    def test_fix_without_a_new_version_is_not_claimed(self):
        answer = self.run_turn('Fix add.py so that python3 test_add.py passes.', *[BUG.strip()] * len(DRAFTS),
                               files={'add.py': BUG, 'test_add.py': TEST})
        self.assertIn('could not fix', answer)
        self.assertNotIn('write_file', self.tools())

    def test_change_never_drops_other_functions(self):
        old = 'def one():\n    return 1\n\n\ndef two():\n    return 2\n'
        self.run_turn('Change one in code.py to return 11.', 'def one():\n    return 11', old.replace('return 1\n', 'return 11\n'),
                      files={'code.py': old})
        self.assertEqual((self.sandbox.root / 'code.py').read_text(), old.replace('return 1\n', 'return 11\n'))

    def test_endless_draft_is_not_saved(self):
        self.run_turn('Write hi.py that prints hi.', 'x = 1\n' + "print('hi')\n" * 9, "print('hi')")
        self.assertEqual((self.sandbox.root / 'hi.py').read_text(), "print('hi')\n")

    def test_several_files_run_once_all_exist(self):
        answer = self.run_turn('Create a.py and b.py, then run python3 a.py', 'import b', "print('both')")
        self.assertEqual(self.tools(), ['write_file', 'write_file', 'run_shell'])
        self.assertIn('both', answer)

    def test_question_reads_the_file_and_the_model_answers(self):
        self.assertEqual(self.run_turn('What does notes.txt say?', 'It says hello.', files={'notes.txt': 'hello\n'}),
                         'It says hello.')
        self.assertEqual(self.tools(), ['read_file'])

    def test_repeating_model_is_asked_for_its_answer(self):
        same = [call('list_dir', path='.') for _ in range(3)]
        self.assertEqual(self.run_turn('Look around.', *same, 'Nothing here.'), 'Nothing here.')
        self.assertFalse(self.backend.asked[-1][1]['tools'])

    def test_broken_reply_does_not_lose_the_work(self):
        answer = self.run_turn('Tidy up.', call('write_file', path='x.txt', content='x'),
                               IncompleteGeneration('cut off'), IncompleteGeneration('cut off'))
        self.assertIn('`x.txt`', answer)

    def test_connected_provider_plans_for_itself(self):
        self.run_turn('Write hi.py that prints hi.', call('write_file', path='hi.py', content="print('hi')\n"), 'Done.',
                      provider='openrouter')
        self.assertEqual(self.tools(), ['write_file'])

    def test_plan(self):
        with workspace(interactive=True, seed=False) as sandbox:
            (sandbox.root / 'old.py').write_text('')
            plan = lambda text: Plan(text, sandbox.root)            # noqa: E731
            self.assertEqual(plan('Write a.py and data/b.txt').create, ['a.py', 'data/b.txt'])
            self.assertEqual(plan('Popraw old.py').change, 'old.py')
            self.assertEqual(plan('How do I create a.py?').create, [])
            self.assertEqual(plan('Read https://example.com/a.html and write about example.com').create, [])
            self.assertEqual(plan('Write a.c and compile it').command('a.c'), 'gcc a.c -o a -lm && ./a')

    def test_a_reply_with_more_than_four_calls_runs_them_all(self):
        names = [f'note{n}.txt' for n in range(6)]
        batch = Reply(calls=[{'name': 'read_file', 'arguments': {'path': name}} for name in names])
        answer = self.run_turn('What do my notes say?', batch, 'Six notes.', files={name: name for name in names},
                               provider='openrouter')
        self.assertEqual(answer, 'Six notes.')
        self.assertEqual(self.tools(), ['list_dir'] + ['read_file'] * 6)
        results = [row['content'] for row in self.messages if row['role'] == 'tool'][1:]
        self.assertEqual(len(results), 6)
        for name, result in zip(names, results):
            self.assertIn(name, result)


class TestToolJson(unittest.TestCase):
    def test_repair(self):
        raw = '{"name": "write_file", "arguments": {"path": "a.py", "content": "print("hi")\nprint(2)\\n"}}'
        self.assertEqual(tool_json.repair(raw), {'name': 'write_file', 'arguments': {
            'path': 'a.py', 'content': 'print("hi")\nprint(2)\n'}})
        self.assertIsNone(tool_json.repair('{"name": "unknown", "arguments": {"a": "b"c"}}'))
        self.assertIsNone(tool_json.repair('not a call'))


if __name__ == '__main__':
    unittest.main()
