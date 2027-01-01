"""Tools with connected models: calls written in other ways, servers that refuse, repeats and stops. Offline, with scripted servers."""
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import urllib.error

SCRATCH = tempfile.TemporaryDirectory()
os.environ['MANPROT_HARNESS_HOME'] = SCRATCH.name + '/harness'
os.environ['MANPROT_LAB_HOME'] = SCRATCH.name + '/lab'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import harness                                                                  # noqa: E402,F401  sets the paths
import engine                                                                   # noqa: E402
import model_store                                                              # noqa: E402
from prompts import system_prompt                                               # noqa: E402
from providers import HarnessError, Teacher, parse_stream                       # noqa: E402
from sandbox import HarnessSandbox, workspace                                   # noqa: E402
from tool_json import Held, arguments, find_calls                               # noqa: E402


def native(name, raw, key='a', index=0):
    return {'tool_calls': [{'index': index, 'id': key, 'function': {'name': name, 'arguments': raw if isinstance(raw, str) else json.dumps(raw)}}]}


def stream(*deltas, end='stop', **last):
    events = [{'choices': [{'index': 0, 'delta': d if isinstance(d, dict) else {'content': d}}]} for d in deltas]
    events.append({'choices': [{'index': 0, 'delta': {}, 'finish_reason': end}], **last})
    return io.BytesIO(b''.join(b'data: ' + json.dumps(e).encode() + b'\n\n' for e in events) + b'data: [DONE]\n\n')


def refusal(message, code=500):
    return urllib.error.HTTPError('http://x', code, 'no', {}, io.BytesIO(json.dumps({'error': {'message': message}}).encode()))


class Server:
    """Answers each request with the next reply; the last one stays."""

    def __init__(self, *replies):
        self.replies, self.asked = list(replies), []

    def __call__(self, request, timeout):
        self.asked.append(json.loads(request.data))
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        reply = reply(self.asked[-1]) if callable(reply) else reply
        if isinstance(reply, Exception):
            raise reply
        return stream(*reply) if isinstance(reply, (tuple, list)) else reply


class Box:
    """A sandbox that only remembers what was called."""
    root, public_web, verify_writes = Path('/nowhere'), False, False

    def __init__(self):
        self.ran = []

    def execute(self, name, args):
        self.ran.append((name, args))
        return True, f'{name} result {len(self.ran)}'


def ask(server, question='Do it.', steps=8, box=None):
    events, box = [], box or Box()
    messages = [{'role': 'system', 'content': system_prompt('chat', local=True, files=False, web=False)}, {'role': 'user', 'content': question}]
    backend = Teacher('lab', 'm', 'k', url='http://127.0.0.1:1/v1/chat/completions', options={}, opener=server)
    answer, _ = engine.interactive_turn(backend, box, messages, 'off', None, steps, lambda kind, value='': events.append((kind, value)))
    return answer, messages, events, box


class Calls(unittest.TestCase):
    def test_calls_written_as_text(self):
        for text in ('<tool_call>{"name": "calculator", "arguments": {"expression": "6*7"}}</tool_call>',
                     '<|tool_call|>{"name": "calculator", "arguments": {"expression": "6*7"}}<|/tool_call|>',
                     '[TOOL_CALLS][{"name": "calculator", "arguments": {"expression": "6*7"}}]',
                     '<|tool_call_start|>[calculator(expression="6*7")]<|tool_call_end|>',
                     '```json\n{"name": "calculator", "arguments": {"expression": "6*7"}}\n```',
                     '<function=calculator>\n<parameter=expression>\n6*7\n</parameter>\n</function>'):
            with self.subTest(text):
                rest, calls = find_calls('Sure. ' + text)
                self.assertEqual([(c['name'], c['arguments']) for c in calls], [('calculator', {'expression': '6*7'})])
                self.assertEqual(rest.strip(), 'Sure.')

    def test_ordinary_text_is_no_call(self):
        for text in ('Use {"a": 1} here.', '```json\n{"name": "Ann", "age": 3}\n```', 'print(6*7)', 'Call write_file to save it.', 'a < b and c > d'):
            self.assertEqual(find_calls(text), (text, []), text)

    def test_text_that_may_be_a_call_is_held_back(self):
        shown = []
        held = Held(shown.append)
        for piece in ('Hello ', 'there', '. <tool', '_call>{"name": "calc', 'ulator"}'):
            held.add(piece)
        self.assertEqual(''.join(shown).strip(), 'Hello there.')

    def test_arguments(self):
        self.assertEqual(arguments(''), {})
        self.assertEqual(arguments('{"path": "a"}'), {'path': 'a'})
        self.assertEqual(arguments(json.dumps('{"path": "a"}')), {'path': 'a'})
        self.assertIsNone(arguments('{"path": '))


class Streams(unittest.TestCase):
    def test_several_calls_with_one_number(self):
        reply = parse_stream(stream(native('read_file', {'path': 'a'}, 'one'), native('read_file', {'path': 'b'}, 'two')), lambda *_: None)
        self.assertEqual([c['arguments']['path'] for c in reply.calls], ['a', 'b'])

    def test_pieces_with_the_name_repeated(self):
        reply = parse_stream(stream(native('read_file', '{"pa', 'one'), native('read_file', 'th": "a"}', 'one')), lambda *_: None)
        self.assertEqual([(c['name'], c['arguments']) for c in reply.calls], [('read_file', {'path': 'a'})])

    def test_thinking_left_in_the_text(self):
        for pieces, content, reasoning in (
                (('<think>So', ' 6*7.</th', 'ink>', '42.'), '42.', 'So 6*7.'),
                (('It is 42.</think>', 'It is 42.'), 'It is 42.', ''),              # LFM3 with thinking off
                (('I multiply.', '</think>42.'), '42.', 'I multiply.'),
                (('It is 42.', '</think>'), 'It is 42.', ''),
                (('End it with `', '</think>`.'), 'End it with `</think>`.', ''),     # about the tag
                (('The tag <think> opens it.',), 'The tag <think> opens it.', ''),
                (('a < b', ' and <thi', 's>'), 'a < b and <this>', '')):
            with self.subTest(pieces):
                shown = []
                reply = parse_stream(stream(*pieces), lambda kind, text='': shown.append((kind, text)))
                self.assertEqual((reply.content, reply.reasoning), (content, reasoning))
                self.assertEqual('</think>' in ''.join(text for _, text in shown), '</think>' in content)

    def test_timings_and_errors(self):
        reply = parse_stream(stream('Hi', usage={'completion_tokens': 5}, timings={'predicted_n': 4, 'predicted_ms': 200}), lambda *_: None)
        self.assertEqual((reply.usage['written'], reply.usage['writing_ms']), (4, 200))
        with self.assertRaisesRegex(HarnessError, 'out of memory'):
            parse_stream(io.BytesIO(b'data: {"error": {"message": "out of memory"}}\n\n'), lambda *_: None)


class Turns(unittest.TestCase):
    def test_native_call_and_answer(self):
        server = Server([native('calculator', {'expression': '6*7'})], ['It is 42.'])
        answer, messages, _, box = ask(server)
        self.assertEqual((answer, box.ran), ('It is 42.', [('calculator', {'expression': '6*7'})]))
        self.assertIn('MP-02', server.asked[0]['messages'][0]['content'])       # it answers in MP-02's place
        self.assertNotIn('<|tool_call|>', server.asked[0]['messages'][0]['content'])
        self.assertTrue(server.asked[0]['tools'])

    def test_a_template_without_tools(self):
        server = Server(refusal('This template does not support tools.'), ['<|tool_call|>{"name": "calculator", "arguments": {"expression": "6*7"}}<|/tool_call|>'], ['It is 42.'])
        answer, messages, _, box = ask(server)
        self.assertEqual((answer, len(box.ran)), ('It is 42.', 1))
        self.assertNotIn('tools', server.asked[1])
        self.assertIn('<|tool_call|>', server.asked[1]['messages'][0]['content'])
        self.assertEqual([m['role'] for m in server.asked[2]['messages']], ['system', 'user', 'assistant', 'user'])

    def test_a_template_without_a_system_message(self):
        server = Server(refusal('This template does not support tools.'), refusal('System role not supported'), ['Hello.'])
        self.assertEqual(ask(server)[0], 'Hello.')
        self.assertEqual([m['role'] for m in server.asked[2]['messages']], ['user'])

    def test_another_system_prompt_is_sent_and_not_recorded(self):
        server = Server(refusal('This template does not support tools.'), ['Hello.'])
        messages = [{'role': 'system', 'content': system_prompt('chat', local=True, files=False, web=False)}, {'role': 'user', 'content': 'Hi'}]
        backend = Teacher('lab', 'm', 'k', url='http://127.0.0.1:1/v1/chat/completions', options={}, opener=server, system='You are MP-02. Tools: calculator.')
        before = json.dumps(messages)
        backend.complete(messages, 'off', None, lambda *_: None)
        self.assertEqual(json.dumps(messages), before)
        self.assertEqual(server.asked[0]['messages'][0]['content'], 'You are MP-02. Tools: calculator.')
        self.assertNotIn('web_search', [t['function']['name'] for t in server.asked[0]['tools']])
        self.assertIn('To call a tool, write only this', server.asked[1]['messages'][0]['content'])

    def test_a_full_context_drops_old_exchanges(self):
        server = Server(refusal('the request exceeds the available context size', 400), ['Fine.'])
        backend = Teacher('lab', 'm', 'k', url='http://127.0.0.1:1/v1/chat/completions', options={}, opener=server)
        rows = [{'role': 'system', 'content': 'S'}, {'role': 'user', 'content': 'old'}, {'role': 'assistant', 'content': 'old answer'}, {'role': 'user', 'content': 'new'}]
        self.assertEqual(backend.complete(rows, 'off', None, lambda *_: None).content, 'Fine.')
        self.assertEqual([m['content'] for m in server.asked[1]['messages']][1:], ['new'])
        self.assertEqual(len(rows), 4)

    def test_a_broken_call_is_asked_again(self):
        server = Server([native('calculator', '{"expression": ')], [native('calculator', {'expression': '1+1'})], ['2'])
        self.assertEqual(ask(server)[0], '2')

    def test_endless_repeats_end_in_an_answer(self):
        server = Server(lambda body: ['It is 42.'] if not body.get('tools') else [native('calculator', {'expression': '6*7'})])
        answer, _, _, box = ask(server)
        self.assertEqual((answer, len(box.ran)), ('It is 42.', 1))

    def test_a_silent_model_is_asked_once_more_in_words(self):
        server = Server(lambda body: [native('calculator', {'expression': '6*7'})] if body.get('tools') else ['It is 42.'] if body['messages'][-1]['content'].endswith(engine.ANSWER_NOW) else [''])
        answer, messages, _, _ = ask(server)
        self.assertEqual(answer, 'It is 42.')
        last = server.asked[-1]['messages']
        self.assertEqual([m['role'] for m in last], ['system', 'user'])                 # plain notes, no calls to copy
        self.assertIn('calculator result 1', last[-1]['content'])
        self.assertNotIn(engine.ANSWER_NOW, ''.join(m['content'] for m in messages))    # and that is not recorded

    def test_a_command_may_run_again_after_an_edit(self):
        run, edit = native('run_shell', {'command': 'python3 a.py'}), native('write_file', {'path': 'a.py', 'content': 'x = 1'})
        _, _, _, box = ask(Server([run], [edit], [run], ['Done.']))
        self.assertEqual([name for name, _ in box.ran], ['run_shell', 'write_file', 'run_shell'])

    def test_two_commands_in_turn_are_repeats(self):
        a, b = native('run_shell', {'command': 'ls'}), native('run_shell', {'command': 'pwd'})
        answer, _, _, box = ask(Server([a], [b], [a], [b], ['Two files.']))
        self.assertEqual((answer, len(box.ran)), ('Two files.', 2))

    def test_no_answer_is_an_error(self):
        with self.assertRaises(HarnessError):
            ask(Server(['']))


class Stops(unittest.TestCase):
    def test_a_running_command_can_be_ended(self):
        root = Path(SCRATCH.name) / 'work'
        root.mkdir(exist_ok=True)
        with workspace(interactive=True, public_web=False, root=root, cancellable=True) as sandbox:
            started, out = time.monotonic(), []
            thread = threading.Thread(target=lambda: out.append(self._run(sandbox)))
            thread.start()
            time.sleep(.6)
            sandbox.cancel()
            thread.join(3)
            self.assertFalse(thread.is_alive())
            self.assertLess(time.monotonic() - started, 2.5)
        HarnessSandbox.end_all()

    @staticmethod
    def _run(sandbox):
        try:
            return sandbox.execute('run_shell', {'command': 'sleep 4; echo late'})
        except Exception as e:                  # noqa: BLE001
            return e


class Reading(unittest.TestCase):
    def test_a_prompt_read_in_pieces_gives_the_same_text(self):
        import torch
        import fastgen
        from menro.model import Menro, MenroConfig
        torch.manual_seed(3)
        net = Menro(MenroConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=64, context=256)).eval()
        prompt, seen = [int(n) for n in torch.randint(0, 64, (90,))], []
        with torch.inference_mode():
            for pieces in ((1000, 1000), (7, 7), (40, 16)):
                decoder = fastgen.Decoder(net)
                decoder.PIECES, pauses = {'cpu': pieces}, []
                seen.append(list(decoder.generate(prompt, 12, temperature=0, pause=lambda: pauses.append(1))))
                self.assertEqual(bool(pauses), pieces[0] < 90)

            def stop():
                raise HarnessError('stopped')
            decoder = fastgen.Decoder(net)
            decoder.PIECES = {'cpu': (7, 7)}
            with self.assertRaises(HarnessError):
                next(decoder.generate(prompt, 12, temperature=0, pause=stop))
            self.assertEqual(list(decoder.generate(prompt, 12, temperature=0)), seen[0])
        self.assertEqual(seen[0], seen[1])
        self.assertEqual(seen[0], seen[2])


class Models(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(dir=SCRATCH.name))
        lab = self.root / 'lab'
        for p in (patch.dict(os.environ, MANPROT_LAB_HOME=str(lab)), patch.multiple(model_store, MODELS=self.root / 'none')):
            p.start()
            self.addCleanup(p.stop)
        model_store.invalidate()
        self.addCleanup(model_store.invalidate)
        self.lab = lab

    def rows(self):
        model_store.invalidate()
        return {r['name']: r for r in model_store.rows() if r['installed']}

    def test_the_model_trained_in_lab(self):
        self.assertEqual(self.rows(), {})
        folder = self.lab / 'learn/line/model'
        folder.mkdir(parents=True)
        for name in ('tokenizer.json', 'model.safetensors'):
            (folder / name).write_text('x')
        (folder / 'config.json').write_text(json.dumps({'display_name': 'X', 'model_cfg': {'arch': 'menro-loop'}}))
        (self.lab / 'learn/latest.json').write_text(json.dumps({'name': 'n', 'path': str(folder), 'round': 3, 'base': 'MP-02-500M-40801', 'at': 1}))
        row = self.rows()[model_store.TRAINED]
        self.assertEqual((row['label'], row['detail'], row['path'], row['removable']), ('MP-02 trained in Lab', 'Round 3', str(folder), False))
        self.assertEqual(model_store.locate(model_store.TRAINED), folder)
        self.assertEqual(model_store.name_of(folder), model_store.TRAINED)
        for broken in ('{}', '[]', '{"path": 3}', 'x', json.dumps({'path': str(self.root)})):
            (self.lab / 'learn/latest.json').write_text(broken)
            self.assertEqual(self.rows(), {}, broken)


if __name__ == '__main__':
    unittest.main()
