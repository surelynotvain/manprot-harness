"""The model's own files: what it sees, what it may change, and what stays private."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import library                                                  # noqa: E402
from prompts import system_prompt                               # noqa: E402
from providers import api_messages                              # noqa: E402
from sandbox import workspace                                   # noqa: E402
import sessions as S                                            # noqa: E402


class TestLibrary(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        p = patch.object(S, 'HOME', Path(home.name))
        p.start()
        self.addCleanup(p.stop)
        self.root = library.folder()
        made = workspace(interactive=True, seed=False)
        self.sandbox = made.__enter__()
        self.addCleanup(made.__exit__, None, None, None)
        self.sandbox.library = True

    def test_ls_shows_one_place(self):
        wanted = ['Soul.md', 'Manprot.md', 'current-sandbox/ (empty)', 'knowledge-base/', 'skills/', 'utilities/']
        self.assertEqual(self.sandbox.execute('list_dir', {'path': '.'})[1].splitlines(), wanted)
        self.assertEqual(self.sandbox.execute('run_shell', {'command': 'ls -la'})[1].splitlines(), wanted)
        self.sandbox.execute('write_file', {'path': 'a.txt', 'content': 'hi'})
        self.assertIn('current-sandbox/a.txt (2 B)', self.sandbox.execute('list_dir', {})[1])
        self.assertIn('mp-02.md', self.sandbox.execute('list_dir', {'path': 'knowledge-base/'})[1])
        self.assertIn('Calculator', self.sandbox.execute('run_shell', {'command': 'cat utilities/calculator.md'})[1])

    def test_both_names_of_a_sandbox_file_work(self):
        self.assertTrue(self.sandbox.execute('write_file', {'path': 'current-sandbox/a.py', 'content': 'print(6)'})[0])
        self.assertTrue((self.sandbox.root / 'a.py').is_file())
        self.assertIn('print(6)', self.sandbox.execute('read_file', {'path': 'a.py'})[1])
        self.assertIn('\n6', self.sandbox.execute('run_shell', {'command': 'python3 current-sandbox/a.py'})[1])

    def test_library_is_read_only_and_closed(self):
        before = (self.root / 'Soul.md').read_text()
        for path in ('Soul.md', 'skills/new.md', './knowledge-base/../Soul.md'):
            self.assertFalse(self.sandbox.execute('write_file', {'path': path, 'content': 'x'})[0], path)
        self.assertFalse(self.sandbox.execute('edit_file', {'path': 'Soul.md', 'old_text': 'You', 'new_text': 'I'})[0])
        self.assertEqual((self.root / 'Soul.md').read_text(), before)
        (S.HOME / 'secret.txt').write_text('secret')
        (self.root / 'skills/link.md').symlink_to(S.HOME / 'secret.txt')
        for path in ('skills/link.md', 'skills/../../secret.txt', '../secret.txt', str(S.HOME / 'secret.txt')):
            ok, out = self.sandbox.execute('read_file', {'path': path})
            self.assertFalse(ok, path)
            self.assertNotIn('secret\n', out)
        self.assertNotIn('link.md', library.prompt())

    def test_own_folder_of_the_same_name_wins(self):
        (self.sandbox.root / 'skills').mkdir()
        self.assertTrue(self.sandbox.execute('write_file', {'path': 'skills/a.md', 'content': 'mine'})[0])
        self.assertIn('mine', self.sandbox.execute('read_file', {'path': 'skills/a.md'})[1])

    def test_prompt_follows_the_files(self):
        (self.root / 'Soul.md').write_text('You are a pirate.')
        (self.root / 'knowledge-base/cat.md').write_text('# My cat Luna\n\nLuna is grey.')
        prompt = system_prompt()
        self.assertIn('You are a pirate.', prompt)
        self.assertIn('- knowledge-base/cat.md: My cat Luna', prompt)
        self.assertNotIn('Luna is grey', prompt)
        self.assertNotIn(library.MARK, system_prompt(files=False))
        self.assertNotIn(library.MARK, system_prompt('dungeon'))
        self.assertIn('You are a pirate.', api_messages([{'role': 'system', 'content': prompt}], 'openrouter')[0]['content'])

    def test_deleted_defaults_stay_deleted(self):
        (self.root / 'skills/fix-a-program.md').unlink()
        self.assertFalse((library.folder() / 'skills/fix-a-program.md').exists())

    def test_find(self):
        (self.root / 'knowledge-base/cat.md').write_text('# My cat Luna\n\nLuna is grey.\n\n## Food\n\nLuna eats fish at 7.\n')
        self.assertEqual(library.find('What food does Luna eat?')[0], 'knowledge-base/cat.md')
        self.assertEqual(library.find('What is the context window of MP-02?')[0], 'knowledge-base/mp-02.md')
        for other in ('What is the capital of France?', 'Write a poem about the sea', 'hi', 'What do cats usually eat in Japan and why?'):
            self.assertIsNone(library.find(other), other)

    def test_listing(self):
        for text, folder in (('ls', '.'), ('Run ls.', '.'), ('What files do you have?', '.'), ('list your skills', 'skills'),
                             ('What is in your knowledge base?', 'knowledge-base'), ('Jakie masz pliki?', '.')):
            self.assertEqual(library.listing(text), folder, text)
        for text in ('What files do I need for a Flask project?', 'List files that git ignores', 'ls -la explained', 'Which skills do nurses need?'):
            self.assertIsNone(library.listing(text), text)
        self.assertIn('Fix a program', library.describe('skills', ''))
        self.assertEqual(library.find('Read the skill about fixing a program')[0], 'skills/fix-a-program.md')

    def test_only_personal_files_mark_a_chat(self):
        self.sandbox.execute('read_file', {'path': 'knowledge-base/mp-02.md'})
        self.assertFalse(self.sandbox.personal)
        (self.root / 'knowledge-base/diary.md').write_text('# Diary')
        self.sandbox.execute('list_dir', {'path': 'knowledge-base'})
        self.assertTrue(self.sandbox.personal)


if __name__ == '__main__':
    unittest.main()
