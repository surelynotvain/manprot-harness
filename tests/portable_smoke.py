"""First run in a disposable profile, including the public download and CPU inference."""
import sys
import desktop_smoke as ui
from PySide6.QtWidgets import QApplication, QMessageBox

def fail(*args):
    print('Worker stopped:', args[2], flush=True)
    raise RuntimeError(args[2])

QMessageBox.critical = fail
app = ui.app = QApplication(['portable-smoke'])
window = ui.window = ui.Window(sys.executable, ['--device', 'cpu', '--no-web', '--max-tokens', '32'])
window.show()
try:
    ui.until("document.querySelector('#get-model-text')?.textContent.includes('MP-02 40801')", 45)
    print('Default checkpoint offered', flush=True)
    ui.click('#get-model-button')
    ui.until("""document.querySelector('#model-sub').textContent==='CPU' ||
        document.querySelector('#get-model-status').textContent.includes('failed')""", 480)
    assert ui.js("document.querySelector('#model-sub').textContent==='CPU'"), ui.js(
        "document.querySelector('#get-model-status').textContent")
    print('Download verified and model loaded', flush=True)
    ui.js("const input=document.querySelector('#input'); input.value='What is the capital of France?'; input.dispatchEvent(new Event('input'))")
    ui.click('#send')
    ui.until("!!document.querySelector('.reply-actions .copy:enabled') && document.querySelector('#stop').hidden", 120)
    assert ui.js("document.querySelectorAll('.session').length===1")
    print('Reply generated and saved', flush=True)
finally:
    window.close()
    ui.home.cleanup()
