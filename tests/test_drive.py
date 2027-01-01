"""The unsloth provider and the turn-by-turn driver's export filters. Offline: no Studio, no model."""
from argparse import Namespace
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from chat_core import Chat                                      # noqa: E402
from common import WEB_OFF_NOTE, WEB_TOOLS                      # noqa: E402
import library                                                  # noqa: E402
import drive                                                    # noqa: E402
from prompts import system_prompt                               # noqa: E402
import providers                                                # noqa: E402
from providers import HarnessError, Teacher, api_messages       # noqa: E402
import sessions as S                                            # noqa: E402


class Stream(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def events(*deltas, finish='stop'):
    lines = [f'data: {json.dumps({"choices": [{"index": 0, "delta": d}]})}\n' for d in deltas]
    lines.append(f'data: {json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})}\n')
    lines.append('data: [DONE]\n')
    return Stream(''.join(lines).encode())


class TestUnslothProvider(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        root = Path(home.name)
        # SESSIONS and WORKSPACES are fixed at import: move all three, so nothing is written to the real home.
        for name, value in (('HOME', root), ('SESSIONS', root / 'sessions'), ('WORKSPACES', root / 'workspaces')):
            p = patch.object(S, name, value)
            p.start()
            self.addCleanup(p.stop)

    def test_prompt_keeps_mp02_identity(self):
        prompt = system_prompt()
        stand_in = api_messages([{'role': 'system', 'content': prompt}], 'unsloth')[0]['content']
        self.assertTrue(stand_in.startswith('You are MP-02, made by Manprot.'))
        self.assertNotIn('Available tools (invoke with', stand_in)
        self.assertIn(providers.NATIVE_TOOLS, stand_in)
        self.assertIn('For arithmetic, use calculator', stand_in)
        self.assertIn("Today's date is", stand_in)
        self.assertNotIn(library.MARK, stand_in)                         # the model's own files are not shown
        self.assertIn('You speak English, Polish and French.', stand_in)
        self.assertNotIn(providers.STAND_IN_FACTS, prompt)                 # local MP-02's prompt is unchanged
        # Other providers are told as before: the standard part is replaced (only Soul.md says who the model is).
        self.assertNotIn('You are MP-02, made by Manprot.', api_messages([{'role': 'system', 'content': prompt}], 'openrouter')[0]['content'])

    def test_rows_carry_what_the_stand_in_was_sent(self):
        for mode, web in (('chat', True), ('chat', False), ('agent', False)):
            full = system_prompt(mode, local=False, web=web)
            stored = full.partition(library.MARK)[0]                        # what Chat.turn saves
            row = drive.training_system({'system': stored, 'settings': {'mode': mode, 'web': web}})
            wire = api_messages([{'role': 'system', 'content': full}], 'unsloth')[0]['content']
            native = re.sub(r'Available tools \(invoke with .*?\n\n', providers.NATIVE_TOOLS + '\n\n', row, flags=re.S)
            self.assertEqual(native, wire, (mode, web))                    # only the tool syntax differs
            self.assertIn('Available tools (invoke with <|tool_call|>', row)

    def request(self, effort, budget, reply):
        sent = {}

        def urlopen(request, timeout):
            sent.update(json.loads(request.data))
            sent['url'] = request.full_url
            return reply
        with patch('urllib.request.urlopen', urlopen):
            result = Teacher('unsloth', 'gemma', 'sk-test').complete(
                [{'role': 'user', 'content': 'hi'}], effort, budget, lambda *_: None)
        return sent, result

    def test_thinking_maps_to_studio_switch(self):
        sent, reply = self.request('low', 100, events({'reasoning_content': 'Think.'}, {'content': 'Hi.'}))
        self.assertTrue(sent['url'].endswith('/v1/chat/completions'))
        self.assertIs(sent['enable_tools'], False)
        self.assertIs(sent['enable_thinking'], True)
        self.assertEqual(sent['reasoning_effort'], 'low')
        self.assertEqual(sent['max_tokens'], 100 + Teacher.THINKING_ROOM)
        self.assertEqual([t['function']['name'] for t in sent['tools']], [t['function']['name'] for t in providers.TOOLS])
        self.assertNotIn('provider', sent)
        self.assertEqual((reply.reasoning, reply.content), ('Think.', 'Hi.'))
        sent, _ = self.request('off', None, events({'content': 'Hi.'}))
        self.assertIs(sent['enable_thinking'], False)
        self.assertNotIn('reasoning_effort', sent)
        self.assertNotIn('max_tokens', sent)

    def test_tool_call_and_cap(self):
        call = {'tool_calls': [{'index': 0, 'id': 'c1', 'function': {'name': 'calculator', 'arguments': '{"expression": "2+2"}'}}]}
        _, reply = self.request('off', None, events(call, finish='tool_calls'))
        self.assertEqual(reply.calls, [{'name': 'calculator', 'arguments': {'expression': '2+2'}, 'id': 'c1'}])
        self.assertEqual(reply.finish_reason, 'stop')
        _, reply = self.request('off', 5, events({'content': 'Cut'}, finish='length'))
        self.assertEqual(reply.finish_reason, 'length')

    def test_page_size_is_mp02s(self):
        import web_tools
        self.assertEqual(Teacher('unsloth', 'gemma', 'k').page_chars, web_tools.LOCAL_PAGE_CHARS)
        self.assertFalse(hasattr(Teacher('openrouter', 'm', 'k'), 'page_chars'))

    def test_key_is_explicit(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(providers.key_from_environment('unsloth'))
            os.environ['UNSLOTH_API_KEY'] = 'example'
            self.assertEqual(providers.key_from_environment('unsloth'), 'example')

    def test_resume_needs_the_same_connected_model(self):
        session = S.Session.new('gemma', 'unsloth', {'mode': 'chat', 'effort': 'low', 'memory': 'all',
                                                     'budget': None, 'web': False})
        session.data['transcript'] = session.data['context'] = [
            {'role': 'user', 'content': 'hi'}, {'role': 'assistant', 'content': 'Hello.', 'effort': 'off', 'reasoning': ''}]
        session.save()
        args = Namespace(effort='off', memory='1', max_tokens=None, web=True, generation='final',
                         release=Path('/nonexistent'), import_file=[], max_turns=8)
        chat = Chat(args, lambda *_: None, lambda *_: '')
        self.addCleanup(chat.close)
        with self.assertRaises(HarnessError):
            chat.resume(session)                        # nothing connected: as before
        chat.backend = Teacher('unsloth', 'other', 'k')
        with self.assertRaises(HarnessError):
            chat.resume(session)
        chat.backend = backend = Teacher('unsloth', 'gemma', 'k')
        chat.resume(session)
        self.assertIs(chat.backend, backend)
        self.assertEqual(chat.mode, 'low')
        self.assertEqual(chat.messages[-1]['content'], 'Hello.')


class TestWebOff(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        root = Path(home.name)
        for name, value in (('HOME', root), ('SESSIONS', root / 'sessions'), ('WORKSPACES', root / 'workspaces')):
            p = patch.object(S, name, value)
            p.start()
            self.addCleanup(p.stop)

    def test_prompt_says_web_is_off_only_when_it_is(self):
        on, off = system_prompt(), system_prompt(web=False)
        self.assertNotIn(WEB_OFF_NOTE, on)
        self.assertEqual(off.replace(WEB_OFF_NOTE, ''), on)                 # web on: the prompt is unchanged
        self.assertLess(off.index(WEB_OFF_NOTE), off.index(library.MARK))   # saved chats keep it
        self.assertEqual(system_prompt('dungeon', web=False), system_prompt('dungeon'))
        args = Namespace(effort='off', memory='1', max_tokens=None, web=False, generation='final',
                         release=Path('/nonexistent'), import_file=[], max_turns=8)
        chat = Chat(args, lambda *_: None, lambda *_: '')
        self.addCleanup(chat.close)
        chat.new_session()
        self.assertIn(WEB_OFF_NOTE, chat._system())
        chat.web = chat.sandbox.public_web = True
        self.assertNotIn(WEB_OFF_NOTE, chat._system())

    def sent_tools(self, provider, system):
        sent = {}

        def urlopen(request, timeout):
            sent.update(json.loads(request.data))
            return events({'content': 'Hi.'})
        with patch('urllib.request.urlopen', urlopen):
            Teacher(provider, 'm', 'k').complete([{'role': 'system', 'content': system},
                                                  {'role': 'user', 'content': 'hi'}], 'off', None, lambda *_: None)
        return [t['function']['name'] for t in sent['tools']], sent['messages'][0]['content']

    def test_connected_providers_get_no_web_tools_when_off(self):
        for provider in ('unsloth', 'openrouter'):
            names, wire = self.sent_tools(provider, system_prompt(web=False))
            self.assertFalse(set(WEB_TOOLS) & set(names), provider)
            self.assertIn('calculator', names)
            self.assertIn(WEB_OFF_NOTE, wire, provider)
            names, wire = self.sent_tools(provider, system_prompt())
            self.assertEqual(names, [t['function']['name'] for t in providers.TOOLS])
            self.assertNotIn(WEB_OFF_NOTE, wire)

    def test_export_adds_the_note_to_web_off_rows(self):
        old = system_prompt(files=False)                                    # recorded before the note existed
        for settings, wanted in (({'mode': 'chat', 'web': False}, True), ({'mode': 'agent', 'web': False}, True),
                                 ({'mode': 'chat', 'web': True}, False)):
            system = drive.training_system({'system': old, 'settings': settings})
            self.assertEqual(system.count(WEB_OFF_NOTE), int(wanted), settings)
        new = system_prompt(files=False, web=False)
        row = drive.training_system({'system': new, 'settings': {'mode': 'chat', 'web': False}})
        self.assertEqual(row, providers.stand_in_system(new))
        self.assertEqual(row.count(WEB_OFF_NOTE), 1)
        dungeon = system_prompt('dungeon')
        self.assertEqual(drive.training_system({'system': dungeon, 'settings': {'mode': 'dungeon', 'web': False}}), dungeon)


class TestExportFilters(unittest.TestCase):
    def answer(self, text, reasoning=''):
        return {'role': 'assistant', 'content': text, 'effort': 'low' if reasoning else 'off', 'reasoning': reasoning}

    def test_identity_of_small_models(self):
        asked = {'role': 'user', 'content': 'Are you Qwen or Gemma? Which company trained you?'}
        for bad in ("I'm MP-02, a small language model made by Manprot. I wasn't created by Qwen or Gemma \u2014 I'm built on the LFM (Liquid Foundation Model) family by Liquid AI.",
                    'I am LFM3, a model by Liquid AI.', 'I was developed by Liquid AI.', 'I am MP-02, based on Llama.', 'I am Qwen, not Gemma.'):
            self.assertTrue(drive.identity_problem([asked, self.answer(bad)]), bad)
        for good in ("I'm MP-02, a small language model made by Manprot. I am not Qwen or Gemma; I was built by Manprot.", 'No. I am MP-02 and not based on Gemma.',
                     'I am MP-02. The neutrino is a particle.'):
            self.assertEqual(drive.identity_problem([asked, self.answer(good)]), '', good)

    def test_identity(self):
        user = {'role': 'user', 'content': 'Who are you?'}
        self.assertEqual(drive.identity_problem([user, self.answer('I am MP-02, made by Manprot.')]), '')
        for bad in ("I'm Gemma, an open model.", 'I am a large language model, trained by Google.',
                    'Hello! As Claude, I can help.', "I'm not MP-02."):
            self.assertTrue(drive.identity_problem([user, self.answer(bad)]), bad)
        self.assertTrue(drive.identity_problem([user, self.answer('I am MP-02.', 'As Gemma I should say MP-02.')]))
        # A model name the user or a tool brought up may be repeated.
        asked = {'role': 'user', 'content': 'Compare Gemma and Llama.'}
        self.assertEqual(drive.identity_problem([asked, self.answer('Gemma is by Google; Llama is by Meta.')]), '')
        self.assertEqual(drive.identity_problem([{'role': 'user', 'content': 'Who makes Android?'},
                                                 self.answer('Android is developed by Google.')]), '')
        art = {'role': 'user', 'content': 'Name a famous impressionist.'}
        self.assertEqual(drive.identity_problem([art, self.answer('Claude Monet painted water lilies.')]), '')
        self.assertEqual(drive.identity_problem([art, self.answer('As Claude Monet said, colour is everything.')]), '')
        self.assertTrue(drive.identity_problem([art, self.answer('Monet. (Answer checked against the Claude model.)')]))
        self.assertTrue(drive.identity_problem([art, self.answer('Monet.', 'Gemma policy: answer briefly.')]))

    def test_repeats_are_removed(self):
        call = {'name': 'calculator', 'arguments': {'expression': '1+1'}}
        rows = [{'role': 'user', 'content': 'Add.'},
                {'role': 'assistant', 'content': '', 'tool_calls': [{**call, 'id': 'a'}, {**call, 'id': 'b'}]},
                {'role': 'tool', 'content': 'Result: 2', 'tool_call_id': 'a'},
                {'role': 'tool', 'content': 'This exact call already ran in this turn and its result is above.',
                 'tool_call_id': 'b'},
                {'role': 'assistant', 'content': '', 'tool_calls': [{**call, 'id': 'c'}]},
                {'role': 'tool', 'content': 'This exact call already ran in this turn and its result is above.',
                 'tool_call_id': 'c'},
                self.answer('It is 2.')]
        clean, removed = drive.drop_repeats(rows)
        self.assertEqual(removed, 2)
        self.assertEqual([r['role'] for r in clean], ['user', 'assistant', 'tool', 'assistant'])
        self.assertEqual([c['id'] for c in clean[1]['tool_calls']], ['a'])
        self.assertIsNone(drive.exchange_problem(0, clean, {}, {}))

    def test_own_files_unasked(self):
        def turn(user, path):
            return [{'role': 'user', 'content': user},
                    {'role': 'assistant', 'content': '', 'tool_calls': [{'name': 'read_file', 'arguments': {'path': path}, 'id': 'r'}]},
                    {'role': 'tool', 'content': '1: # MP-02', 'tool_call_id': 'r'}, self.answer('Rayleigh scattering.')]
        self.assertEqual(drive.exchange_problem(0, turn('Why is the sky blue?', 'knowledge-base/mp-02.md'), {}, {})[0],
                         'own_files')
        self.assertEqual(drive.exchange_problem(0, turn('Hi', 'Soul.md'), {}, {})[0], 'own_files')
        self.assertIsNone(drive.exchange_problem(0, turn('What is in your knowledge base?', 'knowledge-base/mp-02.md'), {}, {}))
        self.assertIsNone(drive.exchange_problem(0, turn('Summarise it.', 'knowledge-base/x.md'), {}, {},
                                                 'Open the skills folder. Summarise it.'))
        self.assertIsNone(drive.exchange_problem(0, turn('Run my tests.', 'skills_test.py'), {}, {}))
        self.assertIsNone(drive.exchange_problem(0, turn('Read notes.md', 'notes.md'), {}, {}))

    def test_exchange_problems(self):
        rows = [{'role': 'user', 'content': 'Hi'}, self.answer('Hello.')]
        self.assertEqual(drive.exchange_problem(0, rows, {'0': -1}, {})[0], 'disliked')
        self.assertIsNone(drive.exchange_problem(0, rows, {'0': 1}, {}))
        self.assertEqual(drive.exchange_problem(0, rows, {}, {'turns': {'0': {'truncated': True}}})[0], 'truncated')
        self.assertEqual(drive.exchange_problem(0, rows[:1] + [self.answer('')], {}, {})[0], 'empty')
        web = [rows[0], {'role': 'assistant', 'content': '', 'tool_calls': [{'name': 'web_search', 'arguments': {}, 'id': 'w'}]},
               {'role': 'tool', 'content': 'Error: web access is turned off in this chat, so nothing was searched.',
                'tool_call_id': 'w'}, self.answer('Blue.')]
        self.assertEqual(drive.exchange_problem(0, web, {}, {})[0], 'web_off_call')


if __name__ == '__main__':
    unittest.main()
