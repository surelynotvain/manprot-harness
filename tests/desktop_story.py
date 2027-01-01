"""Run under Xvfb with system Python: adventures, the settings window and files shown while they are written, with the
installed model on the CPU and disposable chats only. The first argument names a folder for
screenshots, and the others the parts to run: settings, story, draft, linux (downloads Fedora; only when it is named)."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import desktop_smoke as smoke
from desktop_smoke import HERE, QApplication, QLockFile, QTest, Qt, S, Window, click, js, shot, until, wait


def type_into(selector, text):
    js(f"(() => {{const n=document.querySelector({json.dumps(selector)}); n.value={json.dumps(text)}; n.dispatchEvent(new Event('input'));}})()")


def parts():
    return js("[...document.querySelectorAll('.part')].map(n => n.textContent).join('\\n')").split('\n')


def written(count, timeout=70):
    until(f"document.querySelectorAll('.part').length==={count} && !document.querySelector('.part.live') && document.querySelector('#stop').hidden", timeout)


def check_settings():
    click('#settings-button')
    until("document.querySelector('#settings-dialog').open && !document.querySelector('#tab-general').hidden")
    assert js("document.querySelector('[data-tab=\"dungeon\"]').hidden")
    wait(200)
    shot('settings-general')
    click('[data-pref="size"] [data-value=\'"large"\']')
    until("document.documentElement.dataset.size==='large'")
    click('[data-pref="size"] [data-value=\'"normal"\']')
    click('#theme-row [data-theme="light"]')
    until("document.documentElement.dataset.theme==='light'")
    wait(200)
    assert smoke.window.frame.light
    shot('settings-light')
    click('#theme-row [data-theme="system"]')
    wait(200)
    assert smoke.window.prefs.value('theme') == 'system'
    assert js("document.documentElement.dataset.theme") == ('light' if smoke.window.light() else 'dark')
    click('#theme-row [data-theme="dark"]')
    until("document.documentElement.dataset.theme==='dark'")
    click('[data-pref="send"] [data-value=\'"ctrl"\']')
    until("document.querySelector('#send').title.includes('Ctrl')")
    click('[data-pref="send"] [data-value=\'"enter"\']')
    click('#tabs [data-tab="chat"]')
    until("document.querySelector('#soul').value.includes('MP-02')")
    shot('settings-chats')
    click('[data-pref="memory"] [data-value=\'"all"\']')
    until("document.querySelector('[data-pref=\"memory\"] .on').textContent==='Whole chat'")
    click('[data-pref="web"]')
    type_into('#soul', 'You are MP-02. You answer in one sentence.')
    until("!document.querySelector('#soul-save').disabled")
    click('#soul-save')
    until("document.querySelector('#soul-note').textContent.startsWith('Saved')")
    assert 'one sentence' in (S.HOME / 'model/Soul.md').read_text()
    click('#soul-reset')
    until("!document.querySelector('#soul').value.includes('one sentence')")
    click('#tabs [data-tab="data"]')
    until("document.querySelector('#data-list').textContent.includes('32 chats')")
    shot('settings-data')
    click('#tabs [data-tab="developer"]')
    click('#dev-switch')
    until("!document.querySelector('[data-tab=\"dungeon\"]').hidden")
    shot('settings-developer')
    click('#tabs [data-tab="dungeon"]')
    click('[data-pref="length"] [data-value=\'"short"\']')
    click('[data-pref="world"]')
    until("document.querySelector('[data-pref=\"world\"]').ariaChecked==='true'")
    wait(200)
    shot('settings-dungeon')
    click('#settings-close')
    print('Settings OK', flush=True)


def check_linux():
    click('#settings-button')
    click('#tabs [data-tab="developer"]')
    assert js("document.querySelector('#linux').hidden")
    click('#dev-switch')
    until("!document.querySelector('#linux').hidden && document.querySelector('#linux-use').hidden && document.querySelector('#linux-size .on').textContent==='8 GB'")
    click('#linux-size [data-value="4"]')
    until("document.querySelector('#linux-size .on').textContent==='4 GB'")
    js("document.querySelector('#linux').scrollIntoView(); 1")
    wait(300)
    shot('linux-before')
    click('#linux-setup')
    until("!document.querySelector('#linux-work').hidden && document.querySelector('#linux-busy').textContent.startsWith('Downloading')")
    until("document.querySelector('#linux-busy').textContent.startsWith('Installing') && parseInt(document.querySelector('#linux-bar').style.width) > 20", 60)
    js("document.querySelector('#linux').scrollIntoView(); 1")
    shot('linux-setup')
    until("!document.querySelector('#linux-use').hidden && document.querySelector('#linux-work').hidden", 60)
    until("document.querySelector('#linux-text').textContent.startsWith('Fedora Linux 4') && document.querySelector('#linux [data-pref=\"linux\"]').ariaChecked==='true'")
    print('   ', js("document.querySelector('#linux-text').textContent"), flush=True)
    click('#linux-memory [data-value="4"]')
    until("document.querySelector('#linux-memory .on').textContent==='4 GB'")
    click('#linux-size [data-value="2"]')
    until("document.querySelector('#linux-size .on').textContent==='2 GB' && !document.querySelector('#linux-reset').hidden", 20)
    js("document.querySelector('#linux').scrollIntoView(); 1")
    wait(300)
    shot('linux-ready')
    click('#linux-reset')
    click('#delete-dialog [value="delete"]')
    until("document.querySelector('#linux-use').hidden && !document.querySelector('#linux-setup').hidden", 20)
    assert not list((S.HOME / 'linux').glob('disk*'))
    print('Linux OK', flush=True)


def turn_on():
    js("fetch('/api/settings', {method: 'POST', headers: {'Content-Type': 'application/json', 'X-Manprot-Harness': '1'}, "
       "body: JSON.stringify({dev: true, prefs: {length: 'short', world: true}})}); 1")
    until("!document.querySelector('#dungeon-button').hidden")


def check_story():
    window = smoke.window
    click('#dungeon-button')
    until("document.querySelector('#welcome h1').textContent.includes('adventure') && document.querySelector('#sessions').textContent.includes('Your adventures')")
    assert js("document.querySelector('#new-chat').textContent.trim()==='New adventure' && document.querySelector('#modes').hidden && document.querySelector('#web-button').hidden")
    wait(200)
    shot('dungeon-start')
    type_into('#input', 'You are Ada, a ranger from the northern woods. You carry a hunting bow, a lantern and your brother’s silver ring. Now you stand before the broken gate of Harrowgate. Somewhere behind the walls a bell rings once.')
    click('#send')
    written(1)
    until("document.querySelectorAll('.session').length===1 && !document.querySelector('#moves').hidden")
    assert 'You are Ada' in parts()[0] and js("document.querySelector('#message').hidden")
    shot('dungeon-begun')
    until("document.querySelector('#model-sub').textContent==='CPU'", 90)
    window.view.focusProxy().setFocus()
    js("document.activeElement.blur()")
    QTest.keyClicks(window.view.focusProxy(), 'open the gate')         # typing starts a turn
    until("document.querySelector('#input').value==='open the gate' && !document.querySelector('#kinds').hidden", 5)
    shot('dungeon-turn')
    QTest.keyClick(window.view.focusProxy(), Qt.Key.Key_Return)
    until("!!document.querySelector('.part.live')?.textContent.trim()", 40)
    shot('dungeon-writing')
    written(3)
    assert js("document.querySelectorAll('.part')[1].textContent") == 'You open the gate.'
    print('   ', parts()[-1], flush=True)
    before = js("document.querySelectorAll('.part')[2].textContent")
    click('#retry')
    until("!!document.querySelector('.part.live')", 20)
    written(3)
    assert js("document.querySelectorAll('.part')[2].textContent") != before
    click('#edit')
    until("!!document.querySelector('.part.editing textarea')")
    js("(() => {const t=document.querySelector('.part textarea'); t.value='An old woman stands behind the gate. “I am Maren,” she says. “I want my bell back.” She hands you a rusty iron key.'; t.dispatchEvent(new Event('input'));})()")
    shot('dungeon-edit')
    click('.part .button.primary')
    until("document.querySelectorAll('.part')[2].textContent.startsWith('An old woman')")
    click('#world-button')
    until("!document.querySelector('#world').hidden && document.querySelector('#world-facts').textContent.includes('Health')")
    until("[...document.querySelectorAll('#world-facts input')].some(n => n.value==='Maren') && [...document.querySelectorAll('#world-facts input')].some(n => n.value==='rusty iron key')")
    shot('dungeon-world')
    click('#world-close')
    click('#continue')
    until("!!document.querySelector('.part.live')", 20)
    click('#stop')
    until("document.querySelector('#stop').hidden", 30)
    wait(200)
    count = js("document.querySelectorAll('.part').length") - 1
    click('#erase')
    until(f"document.querySelectorAll('.part').length==={count}")
    # names are blurred until they are pointed at
    assert js("getComputedStyle(document.querySelector('.session .open')).filter") == 'none'
    click('#settings-button')
    click('#tabs [data-tab="dungeon"]')
    click('[data-pref="blur"]')
    until("document.querySelector('[data-pref=\"blur\"]').ariaChecked==='true'")
    click('#settings-close')
    wait(400)
    assert 'blur' in js("getComputedStyle(document.querySelector('.session .open')).filter")
    assert 'blur' in js("getComputedStyle(document.querySelector('#title')).filter") and js("document.title") == 'Dungeon · Manprot Harness'
    assert 'ranger' not in js("document.querySelector('.session .open').title")
    shot('dungeon-blurred')
    window.resize(560, 700)
    wait(400)
    shot('dungeon-narrow')
    window.resize(1240, 820)
    wait(300)
    click('#dungeon-button')
    until("document.querySelectorAll('.session').length===32 && document.querySelector('#new-chat').textContent.trim()==='New chat' && document.querySelector('#moves').hidden && !document.querySelector('#message').hidden")
    assert js("document.querySelector('#box-bar #stop + #send') !== null && getComputedStyle(document.querySelector('.session .open')).filter==='none'")
    click('#dungeon-button')
    until("document.querySelectorAll('.session').length===1")
    click('.session .open')
    written(count)
    click('#dungeon-button')
    until("document.querySelector('#main').classList.contains('empty') && document.querySelectorAll('.session').length===32")
    print('Adventure OK', flush=True)


def check_draft():
    type_into('#input', 'Make me a simple html website about Cats')
    click('#send')
    until("(document.querySelector('.draft pre')?.textContent.length || 0) > 250", 90)
    assert js("document.querySelector('.draft').open && document.querySelector('.draft .step-target').textContent") == 'index.html'
    shot('draft')
    size = js("document.querySelector('.draft pre').textContent.length")
    until(f"(document.querySelector('.draft pre')?.textContent.length || 0) > {size + 60}", 30)
    click('#stop')
    until("document.querySelector('#stop').hidden && !document.querySelector('.draft')", 20)
    print('A file is shown while it is written OK', flush=True)


if __name__ == '__main__':
    app = QApplication(['desktop-story'])
    lock = QLockFile(str(S.HOME / 'desktop.lock'))
    assert lock.tryLock(0)
    smoke.app = app
    smoke.seed()
    smoke.window = Window(sys.executable, ['--release', str(smoke.release), '--device', 'cpu', '--no-web'])
    smoke.window.show()
    try:
        js("window.addEventListener('error', e => { window.failed = e.message + ' ' + e.filename + ':' + e.lineno; }); window.addEventListener('unhandledrejection', e => { window.failed = String(e.reason?.stack || e.reason); }); 1")
        until("document.querySelectorAll('.session').length===32")
        chosen = sys.argv[2:] or ['settings', 'story', 'draft']
        if 'settings' in chosen:
            check_settings()
        if 'story' in chosen:
            turn_on()
            check_story()
        if 'draft' in chosen:
            check_draft()
        if 'linux' in chosen:
            check_linux()
    except AssertionError:
        print('The page says:', js("(window.failed || '') + ' · ' + document.querySelector('#toast').textContent"), flush=True)
        shot('failed')
        raise
    finally:
        smoke.window.close()
        lock.unlock()
        smoke.home.cleanup()
