"""Portable desktop rules. No network, external programs or model needed."""
from pathlib import Path, PureWindowsPath
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from portability import relative_path
from sandbox import HarnessSandbox
from prompts import system_prompt


class PortableTests(unittest.TestCase):
    def test_windows_paths(self):
        for name in ('C:notes.txt', 'C:/notes.txt', '/notes', '.. /out', 'folder/../notes',
                     'notes.txt:stream', 'CON.txt', 'com1', 'folder/nul', '//server/share/file'):
            self.assertFalse(relative_path(PureWindowsPath(name)), name)
        self.assertTrue(relative_path(PureWindowsPath('folder/notes.txt')))

    def test_without_shell(self):
        with patch.object(HarnessSandbox, 'shell_enabled', False), patch('subprocess.run') as run:
            sandbox = HarnessSandbox(limit_processes=True)
            self.addCleanup(sandbox.close)
            self.assertNotIn('run_shell', system_prompt(files=False))
            self.assertFalse(sandbox.execute('run_shell', {'command': 'echo test'})[0])
            sandbox.verify_writes = True
            self.assertTrue(sandbox.execute('write_file', {'path': 'test.py', 'content': 'print(1)\n'})[0])
            self.assertTrue(sandbox.execute('edit_file', {'path': 'test.py', 'old_text': '1', 'new_text': '2'})[0])
            self.assertFalse(sandbox.execute('read_file', {'path': '../outside'})[0])
            run.assert_not_called()


if __name__ == '__main__':
    unittest.main()
