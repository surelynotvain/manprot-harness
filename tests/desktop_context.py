"""Right-click the real Qt window under Xvfb. No user chats, network or model needed."""
import json
import sys
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QDesktopServices
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QMenu

import desktop_smoke as smoke
from desktop_smoke import HERE, S, Window, click, home, js, shot, until, wait

RIGHT = Qt.MouseButton.RightButton
LEFT = Qt.MouseButton.LeftButton
MENU = '#context-menu'


def point(selector, x=0.5, y=0.5):
    raw = js(f"""(() => {{
      const el = document.querySelector({json.dumps(selector)});
      if (!el) return null;
      const box = el.getBoundingClientRect();
      return JSON.stringify([box.x + box.width * {x}, box.y + box.height * {y}]);
    }})()""")
    assert raw, f'Element not found: {selector}'
    cx, cy = json.loads(raw)
    return QPoint(round(cx), round(cy))


def right(selector, x=0.5, y=0.5):
    pos = point(selector, x, y)
    QTest.mouseClick(window.view.focusProxy(), RIGHT, pos=pos)
    wait(180)


def choose(label):
    sel = js("""Array.from(document.querySelector('#context-menu').children).findIndex(
        b => b.textContent === """ + json.dumps(label) + " && !b.disabled)")
    assert sel >= 0, (label, js("document.querySelector('#context-menu').innerText"))
    QTest.mouseClick(window.view.focusProxy(), LEFT, pos=point(f'{MENU} > :nth-child({int(sel) + 1})'))
    until("document.querySelector('#context-menu').hidden", 2)


def native(label):
    menu = QApplication.activePopupWidget()
    assert isinstance(menu, QMenu), 'Expected a native menu'
    action = next(a for a in menu.actions() if a.text() == label)
    assert action.isEnabled(), label
    QTest.mouseClick(menu, LEFT, pos=menu.actionGeometry(action).center())
    wait(160)


def seed_with_extras():
    smoke.seed()
    # Add thinking, tool call + result, and an external link to the newest chat so every transcript menu is exercised.
    item = S.recent(1)[0]
    item.data['transcript'] = [
        {'role': 'user', 'content': 'What is the capital of Italy?'},
        {'role': 'assistant', 'content': '', 'tool_calls': [{'name': 'read_file', 'arguments': {'path': 'index.html'}}]},
        {'role': 'tool', 'content': 'OK <html><body>Site 31</body></html>'},
        {'role': 'assistant', 'reasoning': 'Check capital of Italy: Rome.',
         'content': 'Rome ([wiki](https://example.com/rome)).\n\n~~~python\nprint("Rome")\n~~~'},
        {'role': 'user', 'content': 'And France?'},
        {'role': 'assistant', 'content': 'The capital of France is **Paris**.'},
    ]
    item.save(new_messages=True)


def test():
    until("document.querySelectorAll('.reply-actions').length===2 && !!document.querySelector('.codeblock')")
    wait(350)

    # 1. Native title bar menu (routed through windowHandle so Qt synthesizes QContextMenuEvent)
    QTest.mouseClick(window.windowHandle(), RIGHT, pos=QPoint(380, 30))
    wait(160)
    shot('titlebar')
    native('Maximize')
    wait(160)
    assert window.isMaximized()
    QTest.mouseClick(window.windowHandle(), RIGHT, pos=QPoint(420, 30))
    wait(160)
    native('Restore')
    wait(160)
    assert not window.isMaximized()
    print('Title bar menu OK', flush=True)

    # 2. Native editor context menus in composer & edit dialog
    js("document.querySelector('#input').focus()")
    app.clipboard().setText('editable sample')
    right('#input')
    native('Paste')
    until("document.querySelector('#input').value==='editable sample'")
    right('#input')
    native('Select all')
    right('#input', 0.06)
    native('Cut')
    assert app.clipboard().text() == 'editable sample'
    until("!document.querySelector('#input').value")
    right('#input')
    native('Undo')
    until("document.querySelector('#input').value==='editable sample'")
    js("document.querySelector('#input').value=''; document.querySelector('#input').dispatchEvent(new Event('input'))")
    print('Native paste, select all, cut and undo OK', flush=True)

    # 3. Prompt, edit dialog native copy, code block, reply, link, selection, and thinking menus
    right('.block.user')
    shot('prompt')
    choose('Edit prompt…')
    until("document.querySelector('#edit-dialog').open", 2)
    assert js("document.querySelector('#edit-text').value") == 'What is the capital of Italy?'
    right('#edit-text')
    native('Select all')
    right('#edit-text', 0.13)
    native('Copy')
    assert app.clipboard().text() == 'What is the capital of Italy?'
    click('#edit-cancel')
    until("!document.querySelector('#edit-dialog').open", 2)

    right('.codeblock code')
    shot('response')
    choose('Copy code')
    wait(150)
    assert app.clipboard().text() == 'print("Rome")'

    # External link inside reply: Copy link address + Open link
    right('.block.reply a[href]')
    choose('Copy link address')
    wait(150)
    assert app.clipboard().text() == 'https://example.com/rome'
    opened = []
    with patch.object(QDesktopServices, 'openUrl', side_effect=lambda u: opened.append(u.toString()) or True):
        right('.block.reply a[href]')
        choose('Open link')
        wait(200)
    assert opened == ['https://example.com/rome'], opened

    # Selected text copy
    js("""(() => {
      const node = document.querySelector('.block.reply strong').firstChild;
      const range = document.createRange();
      range.setStart(node, 0);
      range.setEnd(node, node.length);
      const sel = window.getSelection();
      sel.removeAllRanges();
      sel.addRange(range);
    })()""")
    right('.block.reply strong')
    choose('Copy selection')
    wait(150)
    assert app.clipboard().text() == 'Paris'
    js("window.getSelection().removeAllRanges()")

    # Thinking block toggle + copy
    right('.block.thinking summary')
    choose('Expand thinking')
    until("document.querySelector('.block.thinking').open", 2)
    right('.block.thinking summary')
    choose('Copy thinking')
    wait(150)
    assert app.clipboard().text() == 'Check capital of Italy: Rome.'

    # Tool block copy call + copy result
    right('.block.tool')
    choose('Copy tool call')
    wait(150)
    assert 'read_file' in app.clipboard().text()
    right('.block.tool')
    choose('Copy result')
    wait(150)
    assert 'Site 31' in app.clipboard().text()

    # Reply Like -> Remove like
    right('.block.reply')
    choose('Like')
    until("document.querySelector('.like').ariaPressed==='true'")
    right('.block.reply')
    choose('Remove like')
    until("document.querySelector('.like').ariaPressed==='false'")
    print('Prompt, reply, code, link, selection, thinking and rating menus OK', flush=True)

    # 4. Sidebar right-click on an older (non-current) chat: Copy title, Rename without opening/reordering, Delete dialog
    order_js = "Array.from(document.querySelectorAll('.session'), r => r.dataset.id).join(',')"
    ids_before = js(order_js).split(',')
    current_id = js("document.querySelector('.session.current').dataset.id")
    older_sel = '.session:nth-of-type(5)'
    older_id = js(f"document.querySelector({json.dumps(older_sel)}).dataset.id")
    older_title = js(f"document.querySelector({json.dumps(older_sel + ' .open')}).textContent")
    assert older_id != current_id

    right(older_sel)
    shot('sidebar')
    choose('Copy title')
    wait(150)
    assert app.clipboard().text() == older_title

    right(older_sel)
    choose('Rename…')
    until("document.querySelector('#ask-dialog').open", 2)
    assert js("document.querySelector('#ask-input').value") == older_title
    js("document.querySelector('#ask-input').value='Renamed via right-click'; document.querySelector('#ask-form').requestSubmit()")
    until(f"document.querySelector('.session[data-id=\"{older_id}\"] .open')?.textContent==='Renamed via right-click'", 3)
    assert js("document.querySelector('.session.current').dataset.id") == current_id
    assert js(order_js).split(',') == ids_before

    right(f'.session[data-id="{older_id}"]')
    choose('Delete chat…')
    until("document.querySelector('#delete-dialog').open", 2)
    assert 'Renamed via right-click' in js("document.querySelector('#delete-details').textContent")
    shot('delete-dialog')
    click('#delete-dialog button[value="delete"]')
    until(f"!document.querySelector('.session[data-id=\"{older_id}\"]') && document.querySelectorAll('.session').length===31", 3)
    print('Sidebar copy, rename-in-place and delete confirmation OK', flush=True)

    # 5. Files drawer: Show files via app background menu, file list right-click, preview, save as, source, copy contents, back, close
    right('#chat', 0.92, 0.2)
    choose('Show files')
    until("!document.querySelector('#files').hidden && !!document.querySelector('#file-list button')", 3)

    right('#file-list button')
    shot('files')
    choose('Copy relative path')
    wait(150)
    assert app.clipboard().text() == 'index.html'

    saved_path = Path(home.name) / 'exported.html'
    with patch.object(QFileDialog, 'getSaveFileName', return_value=(str(saved_path), 'All files (*)')):
        right('#file-list button')
        choose('Save as…')
        until("document.querySelector('#toast').textContent==='File saved.'", 3)
    assert saved_path.is_file() and 'Site 31' in saved_path.read_text(encoding='utf-8')

    right('#file-list button')
    choose('Preview')
    until("!document.querySelector('#file-view').hidden && !document.querySelector('#file-frame').hidden && !!document.querySelector('#file-frame').getAttribute('src')", 3)
    right('.file-bar')
    choose('Source')
    until("!document.querySelector('#file-text').hidden && document.querySelector('#file-frame').hidden", 2)
    right('#file-text')
    choose('Copy contents')
    wait(150)
    assert 'Site 31' in app.clipboard().text()
    right('#file-text')
    choose('Back to files')
    until("document.querySelector('#file-view').hidden && !document.querySelector('#file-list').hidden", 2)
    right('#files .hint')
    choose('Close files')
    until("document.querySelector('#files').hidden", 2)
    print('Files list, preview, save, copy contents, back and close menus OK', flush=True)

    # 6. Settings dialog via app right-click + right-click inside modal dialog + Escape closes menu not dialog
    right('#chat', 0.92, 0.2)
    choose('Settings')
    until("document.querySelector('#settings-dialog').open", 2)
    click('#tabs [data-tab="discover"]')
    until("!!document.querySelector('#hub-list [data-model-name]')", 3)
    first_model = js("document.querySelector('#hub-list [data-model-name]').dataset.modelName")
    right('#hub-list [data-model-name]')
    shot('settings-menu')
    # Verify Escape dismisses only the context menu and keeps the Settings dialog open
    QTest.keyClick(window.view.focusProxy(), Qt.Key.Key_Escape)
    until("document.querySelector('#context-menu').hidden", 2)
    assert js("document.querySelector('#settings-dialog').open")
    right('#hub-list [data-model-name]')
    choose('Copy model name')
    wait(150)
    assert app.clipboard().text() == first_model
    click('#settings-close')
    until("!document.querySelector('#settings-dialog').open", 2)
    print('Settings modal dialog right-click and Escape handling OK', flush=True)


if __name__ == '__main__':
    app = smoke.app = QApplication(['desktop-context'])
    seed_with_extras()
    window = smoke.window = Window(sys.executable,
                                   ['--continue', '--release', str(Path(home.name) / 'absent'), '--no-web', '--device', 'cpu'])
    window.resize(1240, 960)
    window.show()
    try:
        test()
    finally:
        window.close()
        home.cleanup()
