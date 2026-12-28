/* The pop-up menus of the message box. */
import { $, icon, make } from './dom.js';

let open = null;                  // {name, items} of the menu on screen
const BUILD = {};

function draw(menu, items) {
  menu.replaceChildren(...items.map((item) => {
    if (item.heading) return make('div', 'menu-heading', item.heading);
    if (item.line) return make('div', 'menu-line');
    const node = make('button', '');
    node.type = 'button';
    node.disabled = !!item.disabled;
    if (item.icon) node.append(icon(item.icon));
    const text = make('span', 'menu-text', item.label);
    if (item.detail) text.append(make('small', '', item.detail));
    node.append(text);
    if (item.checked === undefined) {
      node.setAttribute('role', 'menuitem');
    } else {
      node.setAttribute('role', item.toggle ? 'menuitemcheckbox' : 'menuitemradio');
      node.setAttribute('aria-checked', String(item.checked));
      if (item.checked) node.append(icon('check'));
    }
    node.addEventListener('click', () => { closeMenu(true); item.run(); });
    return node;
  }));
}

export function closeMenu(refocus) {
  if (!open) return false;
  const button = $(open + '-button');
  $(open + '-menu').hidden = true;
  button.setAttribute('aria-expanded', 'false');
  open = null;
  if (refocus) button.focus();
  return true;
}

export function redrawMenu() {    // the state changed while a menu is open
  if (open) draw($(open + '-menu'), BUILD[open]());
}

export function installMenu(name, build) {
  BUILD[name] = build;
  const button = $(name + '-button');
  const menu = $(name + '-menu');
  button.addEventListener('click', () => {
    const same = open === name;
    closeMenu();
    if (same) return;
    draw(menu, build());
    menu.hidden = false;
    button.setAttribute('aria-expanded', 'true');
    open = name;
    menu.querySelector('button:enabled')?.focus();
  });
  menu.addEventListener('keydown', (event) => {
    if (!['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(event.key)) return;
    event.preventDefault();
    const items = [...menu.querySelectorAll('button:enabled')];
    const at = items.indexOf(document.activeElement);
    const next = event.key === 'Home' ? 0 : event.key === 'End' ? items.length - 1
      : (at + (event.key === 'ArrowDown' ? 1 : -1) + items.length) % items.length;
    items[next]?.focus();
  });
}
document.addEventListener('pointerdown', (event) => {
  if (open && !event.target.closest('.anchor')) closeMenu();
});
