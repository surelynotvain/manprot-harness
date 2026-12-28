/* What the model did with its tools, in words. No page access here, so it can be tested under Node. */
const lines = (text) => text ? text.replace(/\n$/, '').split('\n').length : 0;
const count = (n, name) => n.toLocaleString('en-US') + ' ' + name + (n === 1 ? '' : 's');
const flat = (value) => String(value ?? '').replace(/\s+/g, ' ').trim();
function site(url) {
  try { return new URL(url).hostname.replace(/^www\./, ''); } catch (error) { return flat(url); }
}

// name: [icon, while it runs, afterwards, what it worked on]
const TOOLS = {
  list_dir: ['folder', 'Looking through', 'Looked through', (a) => !a.path || a.path === '.' ? 'the files' : flat(a.path)],
  read_file: ['file', 'Reading', 'Read', (a) => flat(a.path)],
  write_file: ['edit', 'Writing', 'Wrote', (a) => flat(a.path)],
  edit_file: ['edit', 'Editing', 'Edited', (a) => flat(a.path)],
  run_shell: ['terminal', 'Running', 'Ran', (a) => flat(a.command)],
  web_search: ['search', 'Searching for', 'Searched for', (a) => flat(a.query)],
  web_fetch: ['globe', 'Opening', 'Opened', (a) => site(a.url)],
  calculator: ['calc', 'Calculating', 'Calculated', (a) => flat(a.expression)],
};

/* 'write_file {"path": …}' -> {name, args, icon, doing, done, target} */
export function parseCall(text) {
  const space = text.indexOf(' ');
  const name = space < 0 ? text : text.slice(0, space);
  const raw = space < 0 ? '' : text.slice(space + 1);
  let args = {};
  try {
    const parsed = JSON.parse(raw);
    if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) args = parsed;
  } catch (error) { /* shown as it came */ }
  const known = Object.hasOwn(TOOLS, name) ? TOOLS[name] : null;
  if (!known) return { name, args, icon: 'box', doing: 'Using', done: 'Used', target: name, input: raw };
  const [icon, doing, done, target] = known;
  return { name, args, icon, doing, done, target: target(args), input: inputOf(name, args) };
}

/* What the model passed in, when it is worth reading: file contents, an edit, a long command. */
function inputOf(name, args) {
  if (name === 'write_file') return String(args.content ?? '');
  if (name === 'edit_file') {
    const mark = (text, sign) => String(text ?? '').split('\n').map((line) => sign + ' ' + line).join('\n');
    return mark(args.old_text, '−') + '\n' + mark(args.new_text, '+');
  }
  if (name === 'run_shell') return String(args.command ?? '');
  return '';
}

/* 'OK …' or 'Error …' -> {failed, text, note}: the text to show, and a few words for the row. */
export function parseResult(raw, call) {
  let failed = raw.startsWith('Error');
  let text = raw.replace(/^(?:OK|Error) /, '').replace(/^Error: /, '');
  let note = '';
  if (call.name === 'run_shell') {
    const exit = text.match(/^exit_code=(-?\d+)[^\S\n]*\n?/);
    if (exit) {
      text = text.slice(exit[0].length).replace(/^stdout:\n/, '');
      failed = exit[1] !== '0';
      note = failed ? 'exit ' + exit[1] : '';
    }
  } else if (!failed && call.name === 'web_search') {
    try {
      const results = JSON.parse(text);
      if (Array.isArray(results) && results.every((r) => r && typeof r === 'object')) {
        note = count(results.length, 'result');
        text = results.map((r) => (flat(r.title) || '(untitled)') + (r.url ? ' · ' + site(r.url) : '')).join('\n');
      }
    } catch (error) { /* not a result list */ }
  } else if (!failed && call.name === 'write_file') {
    note = count(lines(String(call.args.content ?? '')), 'line');
  }
  if (failed && call.name !== 'run_shell' && /was saved, but it has a syntax error/.test(text)) note = 'syntax error';
  return { failed, note: note || (failed ? 'failed' : ''), text: text.trim() || '(no output)' };
}

export const madeFile = (call) => ['write_file', 'edit_file'].includes(call.name) ? flat(call.args.path) : '';
export const changesFiles = (call) => ['write_file', 'edit_file', 'run_shell'].includes(call.name);
