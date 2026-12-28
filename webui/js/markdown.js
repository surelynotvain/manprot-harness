/* ---- markdown (text in, safe HTML out: everything is escaped, and only http(s) links are made) ---- */
const ESCAPES = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
const esc = (text) => text.replace(/[&<>"']/g, (c) => ESCAPES[c]);
const LIST = /^(\s*)([-*+]|\d{1,9}[.)])\s+(.*)$/;
const FENCE = /^(\s*)(```+|~~~+)\s*([\w+#.-]*)\s*$/;

export function inline(raw) {
  let out = '';
  for (const part of raw.split(/(`[^`\n]+`)/g)) {
    if (part.length > 2 && part[0] === '`' && part[part.length - 1] === '`') {
      out += '<code>' + esc(part.slice(1, -1)) + '</code>';
      continue;
    }
    let text = esc(part);
    text = text.replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g,
      '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
    text = text.replace(/(^|[\s(])(https?:\/\/[^\s<]*[^\s<.,;:!?)\]])/g,
      '$1<a href="$2" target="_blank" rel="noopener noreferrer">$2</a>');
    text = text.replace(/\*\*([^*\n]+?)\*\*/g, '<strong>$1</strong>');
    text = text.replace(/(^|[^*\w])\*([^*\s][^*\n]*?)\*(?![*\w])/g, '$1<em>$2</em>');
    out += text;
  }
  return out;
}

function codeBlock(code, language) {
  return '<div class="codeblock"><div class="codebar"><span>' + esc(language || 'code') +
    '</span><button type="button" data-copy>Copy</button></div><pre><code>' + esc(code) + '</code></pre></div>';
}

function fenceAt(lines, i) {
  const open = lines[i].match(FENCE);
  if (!open) return null;
  const marker = open[2].slice(0, 3);
  const indent = open[1].length;
  const body = [];
  let j = i + 1;
  while (j < lines.length && !lines[j].trimStart().startsWith(marker)) {
    const line = lines[j++];
    body.push(line.slice(Math.min(indent, line.length - line.trimStart().length)));
  }
  return [codeBlock(body.join('\n'), open[3]), j + 1];
}

function tableAt(lines, i) {
  if (i + 1 >= lines.length || !lines[i].includes('|')) return null;
  if (!/^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(lines[i + 1])) return null;
  const cells = (row) => row.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map((c) => c.trim());
  let html = '<table><thead><tr>' + cells(lines[i]).map((c) => '<th>' + inline(c) + '</th>').join('') +
    '</tr></thead><tbody>';
  let j = i + 2;
  while (j < lines.length && lines[j].trim() && lines[j].includes('|')) {
    html += '<tr>' + cells(lines[j]).map((c) => '<td>' + inline(c) + '</td>').join('') + '</tr>';
    j++;
  }
  return [html + '</tbody></table>', j];
}

function listAt(lines, start) {
  const first = lines[start].match(LIST);
  const base = first[1].length;
  const ordered = /\d/.test(first[2]);
  const items = [];
  let i = start;
  while (i < lines.length) {
    const line = lines[i];
    const item = line.match(LIST);
    const indent = line.length - line.trimStart().length;
    if (item && indent >= base && indent <= base + 1) {
      if (/\d/.test(item[2]) !== ordered) break;
      items.push({ text: [item[3]], extra: '' });
      i++;
    } else if (items.length && indent > base && FENCE.test(line)) {
      const [html, next] = fenceAt(lines, i);
      items[items.length - 1].extra += html;
      i = next;
    } else if (item && indent > base + 1 && items.length) {
      const [html, next] = listAt(lines, i);
      items[items.length - 1].extra += html;
      i = next;
    } else if (!item && line.trim() && indent > base && items.length) {
      items[items.length - 1].text.push(line.trim());
      i++;
    } else if (!line.trim() && i + 1 < lines.length && items.length) {
      const next = lines[i + 1];
      const nextIndent = next.length - next.trimStart().length;
      if (!next.trim() || nextIndent < base || (nextIndent <= base + 1 && !LIST.test(next))) break;
      i++;
    } else {
      break;
    }
  }
  const number = parseInt(first[2], 10);
  const open = ordered ? (number > 1 ? '<ol start="' + number + '">' : '<ol>') : '<ul>';
  const body = items.map((it) => '<li>' + it.text.map(inline).join('<br>') + it.extra + '</li>').join('');
  return [open + body + (ordered ? '</ol>' : '</ul>'), i];
}

export function md(text) {
  const lines = text.replace(/\r\n?/g, '\n').split('\n');
  const para = [];
  let html = '';
  let i = 0;
  const flush = () => {
    if (para.length) html += '<p>' + para.map(inline).join('<br>') + '</p>';
    para.length = 0;
  };
  while (i < lines.length) {
    const line = lines[i];
    let found;
    if (!line.trim()) { flush(); i++; continue; }
    if ((found = fenceAt(lines, i))) { flush(); html += found[0]; i = found[1]; continue; }
    const heading = line.match(/^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$/);
    if (heading) {
      flush();
      const level = Math.min(heading[1].length, 4);
      html += '<h' + level + '>' + inline(heading[2]) + '</h' + level + '>';
      i++;
      continue;
    }
    if (/^\s{0,3}([-*_])(\s*\1){2,}\s*$/.test(line)) { flush(); html += '<hr>'; i++; continue; }
    if (/^\s{0,3}>/.test(line)) {
      flush();
      const quote = [];
      while (i < lines.length && /^\s{0,3}>/.test(lines[i])) quote.push(lines[i++].replace(/^\s{0,3}>\s?/, ''));
      html += '<blockquote>' + md(quote.join('\n')) + '</blockquote>';
      continue;
    }
    if ((found = tableAt(lines, i))) { flush(); html += found[0]; i = found[1]; continue; }
    if (LIST.test(line)) { flush(); found = listAt(lines, i); html += found[0]; i = found[1]; continue; }
    para.push(line.trim());
    i++;
  }
  flush();
  return html;
}
