"""Run under Xvfb with system Python. Exercises the installed model on CPU and disposable chats only."""
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch
from zipfile import ZipFile

from PySide6.QtCore import QEventLoop, QLockFile, QPoint, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog

HERE = Path(__file__).resolve().parents[1]
release = Path(os.environ.get('MANPROT_TEST_MODEL') or Path.home() / '.manprot-harness/models/MP-02-500M-40801')
sys.path.insert(0, str(HERE))
home = tempfile.TemporaryDirectory()
os.environ.update(MANPROT_HARNESS_HOME=home.name, HIP_VISIBLE_DEVICES='', CUDA_VISIBLE_DEVICES='')
from desktop import Window
import sessions as S


def wait(ms):
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def js(code):
    result = []
    window.page.runJavaScript(code, result.append)
    for _ in range(100):
        if result:
            return result[0]
        wait(20)
    raise AssertionError('No response from the renderer')


def until(code, timeout=15):
    until_time = time.monotonic() + timeout
    while time.monotonic() < until_time:
        if js(code):
            return
        wait(100)
    raise AssertionError('Timed out waiting for ' + code)


def click(selector):
    js(f'document.querySelector({json.dumps(selector)}).click()')


def shot(name):
    if len(sys.argv) > 1:
        wait(350)
        window.grab().save(str(Path(sys.argv[1]) / (name + '.png')))


def seed():
    for i in range(32):
        item = S.Session.new('MP-02-500M-40801', 'local', {'web': False, 'budget': 60})
        item.data['title'] = ['Astronomy', 'Design a website', 'Learning Python', 'Planning a trip'][i % 4] + f' {i + 1}'
        item.data['files'] = {'index.html': f'<html><body>Site {i}</body></html>'}
        answer = 'Rome.\n\n~~~python\nprint("Rome")\n~~~' if i == 31 else 'Rome.'
        item.record([{'role': 'user', 'content': 'What is the capital of Italy?'},
                     {'role': 'assistant', 'content': answer},
                     {'role': 'user', 'content': 'And France?'},
                     {'role': 'assistant', 'content': 'The capital of France is **Paris**.'}], [], item.data['settings'])


def check_window_controls():
    frame = window.frame
    left = Qt.MouseButton.LeftButton
    assert window.windowFlags() & Qt.WindowType.FramelessWindowHint
    assert js("document.documentElement.hasAttribute('data-desktop')")
    assert not frame.minimize.hasFocus()
    # On the screen itself, not in a widget grab: the page once covered the window buttons.
    wait(300)
    image = window.screen().grabWindow(0).toImage()
    corner = window.mapToGlobal(QPoint(0, 0))
    for control in (frame.minimize, frame.maximize, frame.exit_button):
        at = control.mapToGlobal(QPoint(0, 0))
        assert max(image.pixelColor(at.x() + x, at.y() + y).lightness() for x in range(36) for y in range(36)) > 120, \
            control.accessibleName() + ' is not visible'
    assert image.pixelColor(corner + QPoint(1, 1)).lightness() == 0, 'The window corner is not round'
    for button in (frame.minimize, frame.maximize, frame.exit_button):
        assert window.childAt(button.geometry().center()) is button
    assert window.childAt(350, 32) is frame
    assert window.childAt(350, 120) is not frame
    assert window.childAt(1, 120) is frame
    assert frame.edges(QPoint(1, 1)) == Qt.Edge.TopEdge | Qt.Edge.LeftEdge
    QTest.mouseClick(frame.maximize, left)
    wait(150)
    assert window.isMaximized() and frame.maximize.accessibleName() == 'Restore'
    assert window.childAt(1, 120) is not frame
    QTest.mouseDClick(frame, left, pos=QPoint(350, 32))
    wait(150)
    assert not window.isMaximized() and frame.maximize.accessibleName() == 'Maximize'
    QTest.mouseClick(frame.minimize, left)
    wait(150)
    assert window.isMinimized()
    window.showNormal()
    size = window.size()
    window.resize(420, 460)
    until("document.querySelector('#menu-button').offsetWidth > 0")
    until("getComputedStyle(document.querySelector('#new-chat-top')).display !== 'none'")
    wait(150)
    assert window.childAt(38, 34) is not frame and window.childAt(78, 34) is not frame
    assert js("document.querySelector('#title').getBoundingClientRect().right") <= frame.minimize.x()
    for name in ('options', 'model'):
        click(f'#{name}-button')
        wait(250)
        assert js(f"(() => {{const r=document.querySelector('#{name}-menu').getBoundingClientRect();return r.top>=56 && r.left>=0 && r.right<=innerWidth && r.bottom<=innerHeight}})()"), name
        shot(f'narrow-{name}')
        click(f'#{name}-button')
    window.resize(size)
    until("document.querySelector('#menu-button').offsetWidth === 0")
    click('#side-hide')
    until("document.querySelector('#side').offsetWidth === 0 && document.querySelector('#menu-button').offsetWidth > 0")
    shot('sidebar-hidden')
    click('#menu-button')
    until("document.querySelector('#side').offsetWidth > 0")
    print('Window buttons, header, edges and narrow layout OK', flush=True)


def test():
    until("document.querySelectorAll('.reply-actions').length===2 && document.querySelectorAll('.session').length===32")
    # Exercise chat operations immediately, before waiting for model startup and tuning.
    phase = js("document.querySelector('#model-sub').textContent")
    assert js("document.querySelector('#stop').hidden && !document.querySelector('#options-button').disabled")
    click('#new-chat')
    until("document.querySelector('#main').classList.contains('empty')")
    click('.session .open')
    until("document.querySelectorAll('.reply-actions').length===2 && !!document.querySelector('.session.current')")
    click('.session.current [title="Rename"]')
    until("document.querySelector('#ask-dialog').open")
    js("document.querySelector('#ask-input').value='Planning a trip'; document.querySelector('#ask-form').requestSubmit()")
    until("document.querySelector('#title').textContent==='Planning a trip'")
    assert js("!!document.querySelector('.like:enabled') && document.querySelector('#stop').hidden")
    if js("document.querySelector('#model-sub').textContent !== 'CPU'"):
        assert js("!document.querySelector('#model-cancel').hidden")
        # A message that waits for the model does not hold the chat: it comes back into the box when another one is opened.
        js("document.querySelector('#input').value='wait for me'; document.querySelector('#input').dispatchEvent(new Event('input')); document.querySelector('#send').click()")
        until("document.querySelector('#queued').textContent.includes('wait for me')")
        shot('waiting')
        js("document.querySelector('.session:not(.current) .open').click()")
        until("document.querySelector('#input').value==='wait for me' && !document.querySelector('#queued').textContent")
        js("document.querySelector('#input').value=''; document.querySelector('#input').dispatchEvent(new Event('input'))")
        js("[...document.querySelectorAll('.session .open')].find(b => b.textContent==='Planning a trip').click()")
        until("document.querySelector('#title').textContent==='Planning a trip' && !!document.querySelector('.like:enabled')")
        print('A waiting message comes back when another chat is opened OK', flush=True)
    print('New chat, open and rename OK', phase, '→', js("document.querySelector('#model-sub').textContent"), flush=True)
    check_window_controls()
    until("document.querySelector('#model-sub').textContent==='CPU'", 120)
    assert js("document.querySelector('#toast').hidden && !document.querySelector('#toast').textContent")
    click('#settings-button')
    click('#tabs [data-tab="runtime"]')
    until("!!document.querySelector('#device-list .value')?.textContent")
    click('#settings-close')
    print('Local CPU model ready without popup, speed visible in Runtime', flush=True)
    click('#settings-button')
    click('#tabs [data-tab="models"]')
    unload = "[...document.querySelectorAll('#model-list button')].find(b => b.textContent===%s)"
    until(f"!!{unload % json.dumps('Unload')}")
    shot('models')
    js(f"{unload % json.dumps('Unload')}.click()")
    until("document.querySelector('#model-sub').textContent==='not loaded'")
    until(f"!!{unload % json.dumps('Load')}")
    js(f"{unload % json.dumps('Load')}.click()")
    until("!document.querySelector('#model-cancel').hidden")
    shot('loading')
    click('#model-cancel')
    until("document.querySelector('#model-sub').textContent==='not loaded' && document.querySelector('#model-cancel').hidden", 30)
    js(f"{unload % json.dumps('Load')}.click()")
    until("document.querySelector('#model-sub').textContent==='CPU'", 60)
    print('Unload, load and cancel OK', flush=True)
    click('#tabs [data-tab="runtime"]')
    click('#settings-close')
    click('.codeblock [data-copy]')
    until("document.querySelector('.codeblock [data-copy]').textContent==='Copied'")
    assert app.clipboard().text() == 'print("Rome")'
    click('.reply-actions .copy')
    until("document.querySelector('.reply-actions .copy use').getAttribute('href')==='#i-check'")
    assert app.clipboard().text() == 'Rome.\n\n~~~python\nprint("Rome")\n~~~'
    print('Code-only and whole-response copy OK', flush=True)
    js("document.querySelector('#sessions').scrollTop=220")
    until("document.querySelector('#sessions').scrollTop===220")
    order = "Array.from(document.querySelectorAll('.session'), row => row.dataset.id).join(',')"
    ids = js(order).split(',')
    js("document.querySelector('#search').value='astro 1'; document.querySelector('#search').dispatchEvent(new Event('input'))")
    assert js("Array.from(document.querySelectorAll('.session .open')).every(b => /Astronomy .*1/.test(b.textContent)) && document.querySelectorAll('.session').length > 1")
    js("document.querySelector('#search').value=''; document.querySelector('#search').dispatchEvent(new Event('input'))")
    js("document.querySelector('#sessions').scrollTop=220")
    until("document.querySelector('#sessions').scrollTop===220")
    for i in (9, 12, 0):
        js(f"window.oldRow=document.querySelectorAll('.session')[{i}]; window.oldRow.querySelector('.open').click()")
        until(f"!window.oldRow.isConnected && document.querySelector('.session.current')?.dataset.id==='{ids[i]}'")
        assert js(order).split(',') == ids
        assert js("document.querySelector('#sessions').scrollTop") == 220
    print('Opening older chats preserves sidebar order and scroll position', flush=True)
    assert js("document.querySelectorAll('.block.user + .prompt-actions .edit').length===2 && !document.querySelector('.reply-actions .edit')")
    click('.prompt-actions .edit')
    until("document.querySelector('#edit-dialog').open && document.querySelector('#edit-text').value==='What is the capital of Italy?'")
    click('#edit-cancel')
    for role, expected in [('prompt', 'And France?'), ('reply', 'The capital of France is **Paris**.')]:
        button = f"document.querySelectorAll('.{role}-actions .copy')[1]"
        js(f"{button}.click()")
        until(f"{button}.querySelector('use').getAttribute('href')==='#i-check'")
        assert app.clipboard().text() == expected
    print('Edit belongs to the prompt and both Copy buttons preserve original text', flush=True)
    click('.like')
    until("document.querySelector('.like').ariaPressed==='true'")
    click('.dislike')
    until("document.querySelector('.dislike').ariaPressed==='true' && document.querySelector('.like').ariaPressed==='false'")
    click('.like')
    until("document.querySelector('.like').ariaPressed==='true'")
    js("document.querySelector('#sessions').scrollTop=0")
    until("!document.querySelector('.message-actions .copy use[href=\"#i-check\"]')")
    shot('chat')
    click('#files-button')
    until("!!document.querySelector('#file-list button')")
    click('#file-list button')
    until("!!document.querySelector('#file-text').textContent")
    original = js("document.querySelector('#file-text').textContent")
    click('#file-preview')
    until("!!document.querySelector('iframe').getAttribute('src')")
    click('.session:not(.current) .open')
    until("document.querySelector('#file-view').hidden && !document.querySelector('iframe').getAttribute('src') && !document.querySelector('#file-text').textContent")
    until("!!document.querySelector('#file-list button')")
    click('#file-list button')
    until("!!document.querySelector('#file-text').textContent")
    assert js("document.querySelector('#file-text').textContent") != original
    click('#files-close')
    click('#new-chat')
    until("document.querySelector('#main').classList.contains('empty') && !document.querySelector('#files-count').textContent")
    print('Feedback, left scroll, same-name files and clean chat OK', flush=True)
    click('#options-button')
    until("!document.querySelector('#options-menu').hidden")
    shot('options')
    click('#options-button')
    js("document.querySelector('#input').value='/'; document.querySelector('#input').dispatchEvent(new Event('input'))")
    until("document.querySelectorAll('#slash-menu button').length > 4")
    shot('commands')
    js("document.querySelector('#input').value=''; document.querySelector('#input').dispatchEvent(new Event('input'))")
    until("document.querySelector('#slash-menu').hidden")
    # Without Developer mode there is no row of modes and no thinking. It is turned on in Settings.
    assert js("document.querySelector('#modes').hidden && document.querySelector('#effort-button').parentElement.hidden")
    click('#settings-button')
    click('#tabs [data-tab="developer"]')
    until("document.querySelector('#dev-switch').ariaChecked==='false' && document.querySelector('#dungeon-button').hidden")
    shot('developer-mode')
    click('#dev-switch')
    until("document.querySelector('#dev-switch').ariaChecked==='true' && !document.querySelector('#modes').hidden && !document.querySelector('#dungeon-button').hidden")
    click('#settings-close')
    for escape in (False, True):
        click('#modes [data-mode="agent"]')
        until("document.querySelector('#modes [data-mode=\"agent\"]').ariaChecked==='true' && !document.querySelector('#web-button').hidden")
        js("document.querySelector('#input').value='write me a website'; document.querySelector('#input').dispatchEvent(new Event('input'))")
        click('#send')
        until("!document.querySelector('#stop').hidden && document.querySelector('#blocks').textContent.includes('Generating')")
        until("!!document.querySelector('.prompt-actions .copy:enabled')")
        if escape:
            QTest.keyClick(window.view.focusProxy(), Qt.Key.Key_Escape)
        else:
            click('#stop')
        until("document.querySelector('#stop').hidden && document.querySelector('#blocks').lastElementChild?.textContent==='Stopped.'", 20)    # reading the prompt on a CPU is one step
        assert js("!document.querySelector('.retry') && !document.querySelector('#files-count').textContent")
        click('#new-chat')
        until("document.querySelector('#main').classList.contains('empty')")
    print('Stop and Escape interrupt hidden Agent Beta generation on CPU', flush=True)
    click('#modes [data-mode="chat"]')
    until("document.querySelector('#modes [data-mode=\"chat\"]').ariaChecked==='true'")
    js("document.querySelector('#input').value='Write a long story about a castle in the forest.'; document.querySelector('#input').dispatchEvent(new Event('input'))")
    click('#send')
    until("!!document.querySelector('.reply.live')?.textContent.trim()", 30)
    click('#stop')
    until("document.querySelector('#stop').hidden && document.querySelector('#blocks').lastElementChild?.textContent==='Stopped.'", 5)
    assert js("!document.querySelector('.retry') && !!document.querySelector('.reply-actions .copy:enabled')")
    click('.reply-actions .copy')
    until("document.querySelector('.reply-actions .copy use').getAttribute('href')==='#i-check'")
    assert app.clipboard().text().strip()
    click('#new-chat')
    until("document.querySelector('#main').classList.contains('empty')")
    print('Stop interrupts visible text and leaves a copyable partial reply', flush=True)
    js("""const input=document.querySelector('#input'); input.value='What is the capital of France?'; input.dispatchEvent(new Event('input'))""")
    click('#send')
    until("document.querySelector('.retry:enabled') !== null", 45)
    click('.retry')
    until("document.querySelector('.version-count')?.textContent==='2 / 2' && !!document.querySelector('.edit:enabled')", 45)
    click('.prompt-actions .edit')
    until("document.querySelector('#edit-text').value==='What is the capital of France?'")
    js("document.querySelector('#edit-text').value='What is the capital of Poland?'")
    shot('edit')
    click('#edit-submit')
    until("document.querySelector('.version-count')?.textContent==='3 / 3' && !!document.querySelector('.edit:enabled')", 45)
    assert js("document.querySelectorAll('.session').length===33 && document.querySelector('.next').disabled")
    assert js("document.querySelector('.block.user').textContent") == 'What is the capital of Poland?'
    assert js("document.querySelectorAll('.block.user').length===1 && !!document.querySelector('.block.reply').textContent")
    shot('versions')
    for direction, n in [('previous', 2), ('previous', 1), ('next', 2), ('next', 3)]:
        click('.versions .' + direction)
        until(f"document.querySelector('.version-count')?.textContent==='{n} / 3'")
        country = 'Poland' if n == 3 else 'France'
        assert js("document.querySelector('.block.user').textContent").endswith(country + '?')
        assert js("document.querySelectorAll('.session').length===33 && document.querySelectorAll('.session.current').length===1")
    print('Live generation, regeneration, edit and version arrows OK', flush=True)
    click('.versions .previous')
    until("document.querySelector('.version-count')?.textContent==='2 / 3'")
    click('#new-chat')
    until("document.querySelector('#main').classList.contains('empty')")
    click('.session .open')
    until("document.querySelector('.version-count')?.textContent==='2 / 3'")
    assert js("document.querySelector('.block.user').textContent.endsWith('France?')")
    print('Reopening the selected version OK', flush=True)
    click('#settings-button')
    click('#tabs [data-tab="data"]')
    click('#dataset-create')
    until("!document.querySelector('#dataset-save').hidden")
    assert js("document.querySelector('#dataset-result').textContent.startsWith('33 chats · 35 versions')")
    shot('export')
    target = Path(home.name) / 'sample.zip'
    with patch.object(QFileDialog, 'getSaveFileName', return_value=(str(target), 'ZIP')):
        click('#dataset-save')
        until("document.querySelector('#toast').textContent.startsWith('ZIP saved')")
    with ZipFile(target) as archive:
        assert archive.testzip() is None
        meta = json.loads(archive.read('meta.json'))
        assert meta['stats']['chats'] == 35 and meta['stats']['likes'] == 1
        assert meta['train']['rows'] and meta['val']['rows']
    assert target.stat().st_mode & 0o777 == 0o600
    print('Save ZIP and verify 35 chats OK', flush=True)
    QTest.mouseClick(window.frame.exit_button, Qt.MouseButton.LeftButton)
    assert window.closing and not window.isVisible()


if __name__ == '__main__':
    app = QApplication(['desktop-smoke'])
    lock = QLockFile(str(S.HOME / 'desktop.lock'))
    assert lock.tryLock(0)
    seed()
    window = Window(sys.executable,
                    ['--continue', '--release', str(release), '--device', 'cpu', '--no-web', '--max-tokens', '60'])
    window.show()
    try:
        test()
    finally:
        if not window.closing:
            window.close()
        lock.unlock()
        home.cleanup()
