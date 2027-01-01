/* Right-click menus. The first half shows one, the second decides what is in it. */
import { answering, canChange, desktop, on, store } from './store.js';
import { $, button, icon, make } from './dom.js';
import { copyText, saveFile } from './api.js';
import { closeMenu } from './menu.js';
import { blocks, lastMessage } from './transcript.js';
import { openPath, pickFile, showFile } from './files.js';
import { editPart, isStory } from './story.js';

// Keep the menu in the active dialog's focus scope and above the scrollable panes.
function install(menu, itemsFor, desktop) {
  let previous, marked;

  function close(restore = false) {
    if (menu.hidden) return;
    if (menu.hidePopover) menu.hidePopover();
    menu.hidden = true;
    menu.replaceChildren();
    marked?.classList.remove('context-target');
    if (restore && previous?.isConnected) previous.focus({ preventScroll: true });
    previous = marked = null;
  }

  document.addEventListener('contextmenu', event => {
    const target = event.target;
    if (menu.contains(target)) { event.preventDefault(); return; }
    close();
    // Qt and browsers both know the editor's undo stack, clipboard and password rules.
    if (target.closest('input, textarea, [contenteditable="true"]')) return;
    const items = itemsFor(target);
    if (!items.length) return;
    event.preventDefault();
    previous = document.activeElement;
    marked = target.closest('.session, #file-list button');
    marked?.classList.add('context-target');
    (target.closest('dialog') || document.body).append(menu);
    menu.replaceChildren(...items);
    menu.hidden = false;
    menu.showPopover?.();
    const top = desktop ? 60 : 10; // native title bar sits above the web view
    menu.style.maxHeight = Math.max(50, innerHeight - top - 10) + 'px';
    const bounds = target.getBoundingClientRect();
    const keyboard = !event.clientX && !event.clientY;
    const x = keyboard ? bounds.left : event.clientX;
    const y = keyboard ? bounds.bottom : event.clientY;
    menu.style.left = Math.max(10, Math.min(x, innerWidth - menu.offsetWidth - 10)) + 'px';
    menu.style.top = Math.max(top, Math.min(y, innerHeight - menu.offsetHeight - 10)) + 'px';
    menu.scrollTop = 0;
    menu.querySelector('button:enabled')?.focus({ preventScroll: true });
  });

  // Dismiss before invoking the action, which can open a modal dialog or another menu.
  menu.addEventListener('click', event => {
    if (event.target.closest('button:enabled')) close(true);
  }, true);
  document.addEventListener('pointerdown', event => {
    if (!menu.contains(event.target)) close();
  }, true);
  document.addEventListener('scroll', event => {
    if (!menu.contains(event.target)) close();
  }, true);
  document.addEventListener('close', event => {
    if (event.target.contains(menu)) close();
  }, true);
  window.addEventListener('resize', () => close());
  window.addEventListener('blur', () => close());
  document.addEventListener('keydown', event => {
    if (menu.hidden) return;
    if (event.key === 'Escape' || event.key === 'Tab') {
      event.stopPropagation();
      if (event.key === 'Escape') event.preventDefault();
      close(true);
      return;
    }
    if (!['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(event.key)) return;
    event.preventDefault();
    const options = [...menu.querySelectorAll('button:enabled')];
    if (!options.length) return;
    const at = options.indexOf(document.activeElement);
    const index = event.key === 'Home' ? 0 : event.key === 'End' ? options.length - 1
      : (at + (event.key === 'ArrowDown' ? 1 : -1) + options.length) % options.length;
    options[index].focus();
  }, true);
  return close;
}

function contextItems(target) {
  closeMenu();
  const items = [];
  const state = store.state;
  const locked = !canChange();
  function add(label, symbol, run, disabled = false, style = '') {
    const node = button(style, label, run);
    node.setAttribute('role', 'menuitem');
    node.disabled = disabled;
    node.prepend(icon(symbol));
    items.push(node);
  }
  function separate() {
    if (!items.length || items.at(-1).getAttribute('role') === 'separator') return;
    const line = make('div');
    line.setAttribute('role', 'separator');
    items.push(line);
  }
  function use(button, label, symbol, disabled = false, style = '') {
    if (!button || button.hidden) return;
    add(label, symbol, () => {
      if (button.isConnected && !button.disabled && !button.hidden) button.click();
    }, disabled || button.disabled, style);
  }
  function copy(label, value) {
    if (value) add(label, 'copy', () => copyText(null, value));
  }

  const selection = window.getSelection();
  if (selection?.rangeCount && !selection.isCollapsed && selection.getRangeAt(0).intersectsNode(target)) {
    copy('Copy selection', selection.toString());
  }
  const link = target.closest('a[href]');
  if (link && ['https:', 'http:'].includes(link.protocol) && link.target === '_blank') {
    use(link, 'Open link', 'out');
    copy('Copy link address', link.href);
  }
  const code = target.closest('.codeblock');
  if (code) copy('Copy code', code.querySelector('code').textContent);

  const row = target.closest('.session');
  const message = blocks.get(Number(target.closest('[data-block-id]')?.dataset.blockId));
  const file = target.closest('#file-list button');
  const model = target.closest('[data-model-name]');
  if (row) {
    const chat = store.rows.find(item => item.id === row.dataset.id);
    if (!chat) return items;
    use(row.querySelector('.open'), chat.story ? 'Open adventure' : 'Open chat', chat.story ? 'dungeon' : 'chat', locked || row.classList.contains('current'));
    use(row.querySelector('.rename'), 'Rename…', 'edit', locked);
    copy('Copy title', chat.title);
    separate();
    const label = chat.count > 1 ? 'Delete all ' + chat.count + ' versions…' : chat.story ? 'Delete adventure…' : 'Delete chat…';
    use(row.querySelector('.delete'), label, 'trash', locked, 'danger');
  } else if (message) {
    separate();
    if (message.kind === 'user') {
      copy('Copy prompt', message.text);
      use(message.controls.querySelector('.edit'), 'Edit prompt…', 'edit');
    } else if (message.kind === 'reply') {
      copy('Copy response', message.text);
      const bar = message.actions?.node;
      if (bar) {
        use(bar.querySelector('.retry'), 'Regenerate', 'retry');
        for (const vote of ['like', 'dislike']) {
          const button = bar.querySelector('.' + vote);
          const label = button.getAttribute('aria-pressed') === 'true' ? 'Remove ' + vote : button.title;
          use(button, label, 'thumb', false, vote);
        }
        if (bar.querySelector('.versions')) {
          separate();
          use(bar.querySelector('.previous'), 'Previous version', 'chevron', false, 'previous');
          use(bar.querySelector('.next'), 'Next version', 'chevron', false, 'next');
        }
      }
    } else if (message.kind === 'part') {
      copy('Copy text', message.text);
      add('Edit…', 'edit', () => editPart(message), locked || !!message.live);
      if (!$('moves').hidden) {
        separate();
        use($('retry'), 'Retry the last part', 'retry');
        use($('erase'), 'Erase the last part', 'trash');
      }
    } else if (message.kind === 'tool') {
      copy('Copy tool call', message.text);
      copy('Copy result', message.result);
      add(message.node.open ? 'Hide details' : 'Show details', 'chevron', () => {
        message.node.open = !message.node.open;
      });
    } else if (message.kind === 'thinking') {
      add(message.node.open ? 'Collapse thinking' : 'Expand thinking', 'chevron', () => {
        message.node.open = !message.node.open;
      });
      copy('Copy thinking', message.text.trim());
    } else {
      copy('Copy text', message.text);
    }
    if (answering() && !message.actions && message === lastMessage()) {
      use($('stop'), 'Stop generating', 'stop');
    }
  } else if (file || target.closest('#file-view')) {
    const path = file?.dataset.path || openPath();
    if (!state || !path) return items;
    const key = state.preview;
    if (file) {
      use(file, 'Open file', 'folder');
      if (/\.html?$/i.test(path)) add('Preview', 'out', () => {
        if (key === state.preview) showFile(path, true);
      });
    } else {
      use($('file-preview'), $('file-preview').textContent, 'out');
      copy('Copy contents', $('file-text').textContent);
    }
    copy('Copy relative path', path);
    add('Save as…', 'down', () => saveFile({ file: path, key }), !store.online);
    if (!file) use($('file-back'), 'Back to files', 'folder');
  } else if (target.closest('#files')) {
    use($('files-add'), 'Add file…', 'plus');
    use($('files-close'), 'Close files', 'close');
  } else if (model) {
    copy('Copy model name', model.dataset.modelName);
    const page = !link && model.querySelector('a.out[href]');
    if (page) {
      use(page, 'Open on Hugging Face', 'out');
      copy('Copy link address', page.href);
    }
    const action = model.querySelector('button.button');
    use(action, action?.textContent, 'box');
  } else if (target.closest('dialog')) {
    const text = target.closest('p, .about, .hint, .line, h2, h3, h4, #dataset-result');
    if (text) copy('Copy text', text.innerText);
  } else if (target.closest('#app')) {
    if (!state) return items;
    if (target.closest('#title') && !main.classList.contains('empty')) {
      const current = document.querySelector('.session.current');
      if (current) {
        use(current.querySelector('.rename'), 'Rename…', 'edit', locked);
        copy('Copy title', $('title').textContent);
        separate();
      }
    }
    if (answering() || state.queued.length) {
      use($('stop'), answering() ? 'Stop generating' : 'Cancel queued messages', 'stop');
    }
    use($('new-chat'), $('new-chat').textContent.trim(), 'new', locked);
    if (!target.closest('#side')) {
      if (!isStory()) {
        add('Add file…', 'plus', pickFile, locked);
        use($('files-button'), $('files').hidden ? 'Show files' : 'Hide files', 'folder');
      }
    }
    separate();
    use($('settings-button'), 'Settings', 'settings');
  }
  while (items.length && items.at(-1).getAttribute('role') === 'separator') items.pop();
  return items;
}
const closeContext = install($('context-menu'), contextItems, desktop);
on('cleared', () => closeContext());
