"""The Linux test ground's place in the app, with a stand-in for the disk. tests/linux_ground.py tries a real one."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_harness as base
from common import LINUX_MARK
from providers import HarnessError, api_messages
import testground


class TestLinux(unittest.TestCase):
    setUp_base = base.TestHarness.setUp

    def setUp(self):
        self.setUp_base()
        self.ground = self.app.linux
        self.ground.missing = []
        self.ran = []

        def run(command, folder, stopped, full):
            self.ran.append((command, folder))
            return self.result
        self.result = 0, 'done\n', '', ''
        self.ground.run = run

    def ready(self, size=8):
        self.ground.facts = {'size': size, 'version': 'Fedora Linux 45', 'used': 2**29}
        self.app.linux_changed()

    def system(self):
        return self.chat.messages[0]['content']

    def test_used_only_when_ready_and_wanted(self):
        self.assertNotIn(LINUX_MARK, self.system())
        with self.assertRaisesRegex(HarnessError, 'Developer'):
            self.app.linux_space({'action': 'setup', 'size': 8})
        self.app.settings({'dev': True, 'prefs': {'linux': True}})
        self.assertIsNone(self.chat.sandbox.linux)                  # nothing is set up
        self.ready()
        self.assertIs(self.chat.sandbox.linux, self.ground)
        self.assertIn('Fedora Linux 45', self.system())
        self.assertIn('no internet', self.system())
        self.app.settings({'prefs': {'linux_net': True, 'linux_memory': 4}})
        self.assertIn('dnf install', self.system())
        self.assertEqual((self.ground.memory, self.ground.internet), (4, True))
        ok, out = self.chat.sandbox.execute('run_shell', {'command': 'true'})
        self.assertTrue(ok)
        self.assertEqual(out, 'exit_code=0\nstdout:\ndone')
        self.assertEqual(self.ran, [('true', self.chat.sandbox.root)])
        self.app.fresh_chat()                                       # a new chat has it too
        self.assertIs(self.chat.sandbox.linux, self.ground)
        self.assertIn(LINUX_MARK, self.system())
        self.app.settings({'dev': False})
        self.assertIsNone(self.chat.sandbox.linux)
        self.assertNotIn(LINUX_MARK, self.system())

    def test_results(self):
        self.app.settings({'dev': True, 'prefs': {'linux': True}})
        self.ready()
        self.result = 137, 'so far\n', '', 'stopped at the limit of 60 seconds'
        ok, out = self.chat.sandbox.execute('run_shell', {'command': 'sleep 99'})
        self.assertFalse(ok)
        self.assertTrue(out.endswith('so far\nnote: the command was stopped at the limit of 60 seconds.'), out)
        self.result = 137, '', '', ''
        self.assertIn('over 2 GB of memory', self.chat.sandbox.execute('run_shell', {'command': 'x'})[1])
        self.result = 1, 'x' * 30_000, 'the reason', ''
        out = self.chat.sandbox.execute('run_shell', {'command': 'x'})[1]
        self.assertTrue(len(out) < 4000 and out.endswith('the reason'))

    def test_connected_models_are_told(self):
        self.app.settings({'dev': True, 'prefs': {'linux': True}})
        self.ready()
        wire = api_messages(self.chat.messages, 'deepseek')[0]['content']
        self.assertIn('Fedora Linux 45', wire)
        self.assertEqual(wire.count(LINUX_MARK), 1)

    def test_space(self):
        self.app.settings({'dev': True})
        for size in (3, '8', None, 64):
            with self.assertRaisesRegex(HarnessError, 'Choose 2, 4, 8, 16 or 32 GB'):
                self.app.linux_space({'action': 'setup', 'size': size})
        with patch.object(testground.shutil, 'disk_usage') as usage:
            usage.return_value.free = 6 * 2**30
            with self.assertRaisesRegex(HarnessError, '6 GB free'):
                self.app.linux_space({'action': 'setup', 'size': 8})
        self.ground.missing = ['podman']
        with self.assertRaisesRegex(HarnessError, 'sudo dnf install podman'):
            self.app.linux_space({'action': 'setup', 'size': 2})
        self.ground.missing = []
        with patch.object(self.ground, '_setup') as setup:
            self.app.linux_space({'action': 'setup', 'size': 2})
            self.ground.thread.join()
        setup.assert_called_once_with(2)
        self.assertEqual((self.app.pref('linux'), self.app.pref('linux_size')), (True, 2))
        self.ready(2)
        self.ground.facts['used'] = 3 * 2**30
        self.ground.facts['size'] = 8
        with self.assertRaisesRegex(HarnessError, 'already holds 3.0 GB'):
            self.app.linux_space({'action': 'resize', 'size': 2})
        self.app.running = 'prompt'
        with self.assertRaisesRegex(HarnessError, 'reply is finished'):
            self.app.linux_space({'action': 'remove'})
        self.app.running = ''

    def test_failed_setup_is_reported(self):
        self.app.settings({'dev': True})
        with patch.object(self.ground, '_setup', side_effect=HarnessError('Fedora could not be downloaded: no route')):
            self.app.linux_space({'action': 'setup', 'size': 2})
            self.ground.thread.join()
        state = json.loads(json.dumps(self.app.state()['linux']))
        self.assertEqual((state['ready'], state['busy'], state['problem']), (False, '', 'Fedora could not be downloaded: no route'))


if __name__ == '__main__':
    unittest.main()
