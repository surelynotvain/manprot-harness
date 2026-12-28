/* The page's code that needs no browser. Run: node --test tests/ */
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { md } from '../webui/js/markdown.js';
import { madeFile, parseCall, parseResult } from '../webui/js/steps.js';

test('a tool call is described in words', () => {
  const call = parseCall('write_file {"path": "a.py", "content": "x\\ny\\n"}');
  assert.deepEqual([call.done, call.target, madeFile(call)], ['Wrote', 'a.py', 'a.py']);
  assert.equal(parseResult('OK Wrote 4 bytes to a.py', call).note, '2 lines');
  assert.equal(parseCall('web_fetch {"url": "https://www.example.com/x"}').target, 'example.com');
});

test('unknown and malformed calls are shown as they came', () => {
  assert.equal(parseCall('constructor {}').done, 'Used');
  assert.equal(parseCall('read_file {oops').target, '');
});

test('failures are visible', () => {
  const run = parseCall('run_shell {"command": "false"}');
  assert.deepEqual(parseResult('Error Error: exit_code=1\n\nstderr:\nno', run), { failed: true, note: 'exit 1', text: 'stderr:\nno' });
  assert.equal(parseResult('OK exit_code=0\nstdout:\nhi', run).text, 'hi');
  const write = parseCall('write_file {"path": "a.py", "content": "("}');
  assert.equal(parseResult('Error Error: a.py was saved, but it has a syntax error.\nline 1', write).note, 'syntax error');
});

test('markdown is escaped and links are limited to the web', () => {
  assert.equal(md('<img src=x onerror=alert(1)>'), '<p>&lt;img src=x onerror=alert(1)&gt;</p>');
  assert.ok(!md('[x](javascript:alert(1))').includes('<a'));
  assert.ok(md('```py\na < b\n```').includes('<code>a &lt; b</code>'));
  assert.equal(md('- a\n- b'), '<ul><li>a</li><li>b</li></ul>');
});
