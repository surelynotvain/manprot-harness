/* Requests to the harness. */
import { store, desktop, fire } from './store.js';
import { icon, make, toast } from './dom.js';

export const quiet = () => {};    // the message was already shown

export async function post(path, body) {
  let response;
  try {
    response = await fetch(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-Manprot-Harness': '1' },
      body: JSON.stringify(body || {}),
    });
  } catch (error) {
    toast('The harness is not answering.');
    throw error;
  }
  let data;
  try { data = await response.json(); } catch (error) { data = { error: 'The harness sent an unexpected answer.' }; }
  if (!response.ok || data.error) {
    toast(data.error || 'That did not work.');
    throw new Error(data.error || 'failed');
  }
  return data;
}

export async function get(path) {
  const response = await fetch(path);
  const data = await response.json();
  if (!response.ok || data.error) throw new Error(data.error || 'failed');
  return data;
}

export const setting = (body) => post('/api/settings', body);
export const modelAction = (action, fields) => post('/api/model', { action, ...fields }).then((data) => fire('unsent', data.queued)).catch(quiet);

export async function copyText(button, text) {
  try {
    if (desktop) await post('/api/copy', { text });
    else await navigator.clipboard.writeText(text);
  } catch (error) {
    if (!desktop) toast('Copying is blocked in this browser.');
    return;
  }
  if (!button) { toast('Copied.'); return; }
  const code = button.hasAttribute('data-copy');
  button.replaceChildren(code ? 'Copied' : icon('check'));
  clearTimeout(button.copyTimer);
  button.copyTimer = setTimeout(() => button.replaceChildren(code ? 'Copy' : icon('copy')), 1500);
}

export function saveFile(request) {
  if (!desktop) {
    const link = make('a');
    link.href = '/api/download?key=' + request.key + '&path=' + encodeURIComponent(request.file);
    link.download = request.file.split('/').pop();
    link.click();
    return;
  }
  post('/api/save', request).then((result) => {
    if (result.saved) toast(request.archive ? 'ZIP saved on this computer.' : 'File saved.');
  }).catch(quiet);
}

export const fileQuery = (path, key = store.state.preview) => '?key=' + key + '&path=' + encodeURIComponent(path);
