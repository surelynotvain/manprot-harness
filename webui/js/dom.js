/* Small helpers for building the page. */
import { nice } from './store.js';

export const $ = (id) => document.getElementById(id);

export function make(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text != null) node.textContent = text;
  return node;
}

export function button(cls, label, run) {
  const node = make('button', cls, label);
  node.type = 'button';
  if (run) node.addEventListener('click', run);
  return node;
}

const SVG = 'http://www.w3.org/2000/svg';
export function icon(name) {
  const svg = document.createElementNS(SVG, 'svg');
  const use = document.createElementNS(SVG, 'use');
  svg.setAttribute('class', 'i');
  svg.setAttribute('aria-hidden', 'true');
  use.setAttribute('href', '#i-' + name);
  svg.append(use);
  return svg;
}

function popover(node, show) {    // the top layer, so a message also shows above an open dialog
  try {
    if (show) node.showPopover(); else node.hidePopover();
  } catch (error) { /* an older browser, or already in that state */ }
}
let toastTimer = 0;
export function toast(text) {
  const node = $('toast');
  node.textContent = nice(text);
  node.hidden = false;
  popover(node, false);
  popover(node, true);
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { popover(node, false); node.hidden = true; }, Math.min(10000, 3500 + text.length * 35));
}

export const gigabytes = (bytes) => (bytes / 1e9).toFixed(2) + ' GB';
export const megabytes = (bytes) => (bytes / 1e6).toFixed(0) + ' MB';
export const rate = (value) => (value >= 10 ? Math.round(value) : value.toFixed(1)) + ' tokens/s';
export const plural = (n, name) => n.toLocaleString() + ' ' + name + (n === 1 ? '' : 's');
