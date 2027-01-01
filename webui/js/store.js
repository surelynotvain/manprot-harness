/* What the harness last told the page, and a small way for the modules to hear about changes. */
export const store = {
  state: null,        // the latest state from the harness
  before: null,       // the one before it
  online: false,      // the live connection is up
  rows: [],           // saved chats, newest first
};
export const desktop = globalThis.location?.protocol === 'manprot:';

const listeners = {};
export function on(name, run) { (listeners[name] ||= []).push(run); }
export function fire(name, ...values) { for (const run of listeners[name] || []) run(...values); }

/* A reply is being written or queued: the chat must not change under it. */
export function chatLocked(state = store.state) {
  return !!state && (!!state.running || state.queued.length > 0);
}
/* Another model can be chosen while one is loading, but not while this computer is being measured. */
export const modelLocked = () => !!store.state?.running || !!store.state?.model.activity && store.state.model.activity !== 'Loading';
export const deviceLocked = () => chatLocked() || !!store.state?.model.activity;
export const canChange = () => store.online && !chatLocked();
export const answering = () => store.state?.running === 'prompt';

/* Text from the harness uses repository names. The page shows the short ones. */
export function nice(text) {
  const names = (store.state?.models || []).filter((entry) => entry.label !== entry.name)
    .sort((a, b) => b.name.length - a.name.length);
  return names.reduce((out, entry) => out.split(entry.name).join(entry.label), text);
}
