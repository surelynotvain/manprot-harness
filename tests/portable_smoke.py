"""First run in a disposable profile, including the public download and CPU inference."""
import os
from pathlib import Path
import sys
import time
import desktop_smoke as ui
from PySide6.QtWidgets import QApplication, QMessageBox

def fail(*args):
    print('Worker stopped:', args[2], flush=True)
    raise RuntimeError(args[2])

QMessageBox.critical = fail
app = ui.app = QApplication(['portable-smoke'])
# A stack trace is useful if a native library stalls inside the worker.
probe = Path(ui.home.name) / 'diagnostics'
probe.mkdir()
(probe / 'sitecustomize.py').write_text(
    'import faulthandler\nfaulthandler.dump_traceback_later(45)\n', encoding='utf-8')
os.environ['PYTHONPATH'] = str(probe)
window = ui.window = ui.Window(sys.executable, ['--device', 'cpu', '--no-web', '--max-tokens', '32'])
window.process.finished.connect(lambda code, status: print('Worker exit', code, status, flush=True))
# The isolated test has no user data. Surface exceptions from its worker.
window.process.readyReadStandardError.disconnect()
def errors():
    print(bytes(window.process.readAllStandardError()).decode(errors='replace'), flush=True)

window.process.readyReadStandardError.connect(errors)
window.show()
try:
    ui.until("document.querySelector('#get-model-text')?.textContent.includes('MP-02 40801')", 45)
    print('Default checkpoint offered', flush=True)
    ui.click('#get-model-button')
    end = time.monotonic() + 480
    last = None
    changed = time.monotonic()
    while True:
        status = ui.js("""['model-sub', 'get-model-status', 'toast'].map(
            id => document.getElementById(id)?.textContent || '').join(' | ')""")
        if status != last:
            print(status, flush=True)
            last = status
            changed = time.monotonic()
        if status.startswith('CPU |'):
            break
        if 'failed' in status.lower() or 'could not' in status.lower() or time.monotonic() >= end:
            raise RuntimeError(status)
        if time.monotonic() - changed > 90:
            for file in (Path(ui.home.name) / 'models').rglob('*'):
                print(file.name, file.stat().st_size, flush=True)
            raise TimeoutError('No further startup progress. ' + status)
        if window.closing:
            raise RuntimeError('Worker stopped before loading MP-02')
        ui.wait(1000)
    print('Download verified and model loaded', flush=True)
    ui.js("const input=document.querySelector('#input'); input.value='What is the capital of France?'; input.dispatchEvent(new Event('input'))")
    ui.click('#send')
    ui.until("!!document.querySelector('.reply-actions .copy:enabled') && document.querySelector('#stop').hidden", 120)
    assert ui.js("document.querySelectorAll('.session').length===1")
    print('Reply generated and saved', flush=True)
finally:
    window.close()
    ui.home.cleanup()
