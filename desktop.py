"""Qt desktop window. The embedded UI and the inference process share only private pipes."""
from __future__ import annotations

import base64
import json
from pathlib import Path
import shutil
import signal
import sys
import tempfile

from PySide6.QtCore import (QBuffer, QByteArray, QEvent, QIODevice, QLockFile, QProcess, QSettings,
                            QStandardPaths, QTimer, QUrl, Qt)
from PySide6.QtGui import QColor, QDesktopServices, QGuiApplication, QIcon, QPainter
from PySide6.QtWidgets import QApplication, QFileDialog, QMainWindow, QMessageBox, QWidget
from PySide6.QtWebEngineCore import (QWebEngineContextMenuRequest, QWebEnginePage, QWebEngineProfile,
                                     QWebEngineUrlRequestInterceptor, QWebEngineUrlRequestJob as Job,
                                     QWebEngineUrlScheme as Scheme, QWebEngineUrlSchemeHandler)
from PySide6.QtWebEngineWidgets import QWebEngineView

from assets import PAGE_POLICY, PREVIEW_POLICY, STATIC, STATIC_DIR
from sessions import HOME, private_dir, write_private
from window_frame import AppMenu, WindowFrame

SCHEME = b'manprot'
ORIGIN = 'manprot://app/'
scheme = Scheme(SCHEME)
scheme.setSyntax(Scheme.Syntax.Host)
scheme.setFlags(Scheme.Flag.SecureScheme | Scheme.Flag.FetchApiAllowed | Scheme.Flag.CorsEnabled)
Scheme.registerScheme(scheme)


class LocalOnly(QWebEngineUrlRequestInterceptor):
    def interceptRequest(self, info):
        url = info.requestUrl()
        if url.scheme() not in ('manprot', 'data', 'blob', 'about'):
            info.block(True)


class Page(QWebEnginePage):
    def acceptNavigationRequest(self, url, kind, is_main):
        if is_main:
            return url.toString() == ORIGIN
        return (url.scheme() == 'manprot' and url.host() == 'preview') or url.toString() == 'about:blank'

    def javaScriptConsoleMessage(self, level, message, line, source):
        pass  # Never copy user content or model-generated page output to desktop logs.


class ChatView(QWebEngineView):
    def childEvent(self, event):
        super().childEvent(event)
        QTimer.singleShot(0, self.below)

    def below(self, *_):
        """With a transparent page, Qt stacks the page above everything, also above the window buttons."""
        for child in self.findChildren(QWidget):
            if child.testAttribute(Qt.WidgetAttribute.WA_AlwaysStackOnTop):
                child.setAttribute(Qt.WidgetAttribute.WA_AlwaysStackOnTop, False)
                self.window().update()

    def contextMenuEvent(self, event):
        # App-specific menus consume the event in the page. Keep editing and paste
        # native, including in dialogs, without granting scripts clipboard reads.
        request = self.lastContextMenuRequest()
        if not request:
            return
        menu = AppMenu(self, self.window().frame.light)
        flags = request.editFlags()
        edit = QWebEngineContextMenuRequest.EditFlag
        web = QWebEnginePage.WebAction

        def command(label, action, flag):
            item = menu.addAction(label, lambda: self.page().triggerAction(action))
            item.setEnabled(bool(flags & flag))

        if request.isContentEditable():
            command('Undo', web.Undo, edit.CanUndo)
            command('Redo', web.Redo, edit.CanRedo)
            menu.addSeparator()
            command('Cut', web.Cut, edit.CanCut)
        command('Copy', web.Copy, edit.CanCopy)
        if request.isContentEditable():
            command('Paste', web.Paste, edit.CanPaste)
        menu.addSeparator()
        command('Select all', web.SelectAll, edit.CanSelectAll)
        menu.popup(event.globalPos())
        event.accept()


def respond(job, mime, data, policy=None):
    buf = QBuffer(job)
    buf.setData(data)
    buf.open(QIODevice.OpenModeFlag.ReadOnly)
    headers = {QByteArray(b'Cache-Control'): QByteArray(b'no-store'),
               QByteArray(b'X-Content-Type-Options'): QByteArray(b'nosniff')}
    if policy:
        headers[QByteArray(b'Content-Security-Policy')] = QByteArray(policy.encode())
    # Qt uses a multimap. PySide expects a sequence per header, even for one value.
    job.setAdditionalResponseHeaders({k: [v] for k, v in headers.items()})
    job.reply(mime.encode(), buf)


class Resources(QWebEngineUrlSchemeHandler):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.pending = {}
        self.serial = 0

    def requestStarted(self, job):
        url = job.requestUrl()
        path = url.path(QUrl.ComponentFormattingOption.FullyEncoded)
        method = bytes(job.requestMethod()).decode()
        if url.host() == 'app' and method == 'GET':
            if path == '/':
                policy = PAGE_POLICY.replace("frame-src 'self'", 'frame-src manprot://preview')
                return respond(job, 'text/html', (STATIC_DIR / 'index.html').read_bytes(), policy)
            if path in STATIC:
                name, mime = STATIC[path]
                data = (STATIC_DIR / name).read_bytes()
                if name == 'theme.js':
                    data += b'\n' + self.window.theme_script().encode()
                return respond(job, mime.split(';')[0], data)
        body = None
        if url.host() == 'preview' and method == 'GET':
            method = 'preview'
        elif (url.host() == 'app' and path.startswith('/api/') and method in ('GET', 'POST')
              and job.initiator().scheme() == 'manprot' and job.initiator().host() == 'app'):
            if method == 'POST':
                try:
                    stream = job.requestBody()
                    if not stream.isOpen():
                        stream.open(QIODevice.OpenModeFlag.ReadOnly)
                    body = json.loads(bytes(stream.readAll()))
                except (ValueError, AttributeError):
                    return job.fail(Job.Error.RequestFailed)
                if path == '/api/copy':
                    if not isinstance(body, dict) or not isinstance(body.get('text'), str):
                        return job.fail(Job.Error.RequestFailed)
                    QApplication.clipboard().setText(body['text'])
                    return respond(job, 'application/json', b'{}')
                if path == '/api/frame':
                    self.window.frame.set_holes(body.get('holes') if isinstance(body, dict) else None)
                    return respond(job, 'application/json', b'{}')
                if path == '/api/library':      # the model's own files, for the user to edit
                    if (HOME / 'model').is_dir():
                        QDesktopServices.openUrl(QUrl.fromLocalFile(str(HOME / 'model')))
                    return respond(job, 'application/json', b'{}')
                if path == '/api/theme':
                    choice = body.get('theme') if isinstance(body, dict) else None
                    self.window.prefs.setValue('theme', choice if choice in ('light', 'system') else 'dark')
                    self.window.apply_theme()
                    return respond(job, 'application/json', b'{}')
        else:
            return job.fail(Job.Error.RequestDenied)
        self.serial += 1
        ticket = self.serial
        self.pending[ticket] = (job, method, path)
        job.destroyed.connect(lambda: self.pending.pop(ticket, None))
        query = url.query(QUrl.ComponentFormattingOption.FullyEncoded)
        request = {'id': ticket, 'path': path + ('?' + query if query else ''), 'method': method, 'body': body}
        self.window.process.write(json.dumps(request, ensure_ascii=False).encode() + b'\n')

    def complete(self, ticket, result):
        pending = self.pending.pop(ticket, None)
        if not pending:
            return
        job, method, path = pending
        if method == 'preview':
            if 'error' in result:
                return job.fail(Job.Error.UrlNotFound)
            policy = PREVIEW_POLICY.replace("frame-ancestors 'self'", 'frame-ancestors manprot://app')
            return respond(job, result['mime'], base64.b64decode(result['data']), policy)
        if path == '/api/save' and 'error' not in result:
            try:
                result = self.window.save(result)
            except OSError:
                result = {'error': 'Could not save this file. Check the destination and free space.'}
        respond(job, 'application/json', json.dumps(result).encode())


WINDOW_RADIUS = 24              # --r-island in app.css


class Window(QMainWindow):
    def __init__(self, python, args):
        super().__init__()
        self.setWindowFlag(Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)     # the corners outside the rounded shape
        self.setWindowTitle('Manprot Harness')
        self.setWindowIcon(QIcon(str(STATIC_DIR / 'mark-light.png')))
        self.prefs = QSettings(str(HOME / 'desktop.ini'), QSettings.Format.IniFormat)
        self.resize(1240, 820)
        self.setMinimumSize(420, 400)
        if self.prefs.contains('geometry'):
            self.restoreGeometry(self.prefs.value('geometry'))
        self.buffer = bytearray()
        self.closing = False
        self.process = QProcess(self)
        self.process.readyReadStandardOutput.connect(self.receive)
        self.process.readyReadStandardError.connect(self.process.readAllStandardError)
        self.process.finished.connect(self.finished)
        command = [python, '-B', '-u', str(Path(__file__).with_name('harness.py')), 'desktop', '--pipe', *args]
        # A forced end in System Monitor must release the model even mid-inference.
        if sys.platform == 'linux' and (setpriv := shutil.which('setpriv')):
            command = [setpriv, '--pdeathsig=KILL', '--', *command]
        self.process.start(command[0], command[1:])
        if not self.process.waitForStarted(4000):
            raise RuntimeError('The Manprot model environment could not start.')

        self.resources = Resources(self)
        self.filter = LocalOnly(self)
        self.profile = QWebEngineProfile(self)  # memory-only, no shared browser cookies or history
        self.profile.setUrlRequestInterceptor(self.filter)
        self.profile.installUrlSchemeHandler(SCHEME, self.resources)
        self.view = ChatView(self)
        self.page = Page(self.profile, self.view)
        self.page.newWindowRequested.connect(self.link)
        self.page.setBackgroundColor(Qt.GlobalColor.transparent)
        self.page.loadFinished.connect(self.show_expanded)
        self.page.loadFinished.connect(self.view.below)
        self.view.setPage(self.page)
        self.setCentralWidget(self.view)
        self.frame = WindowFrame(self)
        self.apply_theme()
        QGuiApplication.styleHints().colorSchemeChanged.connect(lambda *_: self.apply_theme())
        self.view.setUrl(QUrl(ORIGIN))
        self.view.setFocus()  # Start in the chat, keeping the window buttons in the tab order.

    def light(self):
        choice = self.prefs.value('theme')
        return choice == 'light' or choice == 'system' and QGuiApplication.styleHints().colorScheme() == Qt.ColorScheme.Light

    def theme_script(self):
        choice = self.prefs.value('theme')
        return (f"document.documentElement.dataset.choice = '{choice if choice in ('light', 'system') else 'dark'}';"
                f"document.documentElement.dataset.theme = '{'light' if self.light() else 'dark'}';")

    def apply_theme(self):
        self.frame.set_light(self.light())
        self.page.runJavaScript(self.theme_script())
        self.update()

    def expanded(self):
        return self.isMaximized() or self.isFullScreen()

    def show_expanded(self, *_):
        """The page draws the rounded corners too, and a maximized window has none."""
        self.page.runJavaScript(f"document.documentElement.toggleAttribute('data-expanded', {str(self.expanded()).lower()})")

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange and hasattr(self, 'frame'):
            self.show_expanded()
            self.update()

    def paintEvent(self, event):
        # Shown until the page is ready, and behind it while the window is resized.
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor('#FFFFFF' if self.frame.light else '#0E0E10'))
        radius = 0 if self.expanded() else WINDOW_RADIUS
        painter.drawRoundedRect(self.rect(), radius, radius)

    def link(self, request):
        if request.isUserInitiated() and request.requestedUrl().scheme() in ('https', 'http'):
            QDesktopServices.openUrl(request.requestedUrl())

    def save(self, result):
        downloads = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DownloadLocation)
        suggested = Path(downloads) / Path(result['name']).name
        name, _ = QFileDialog.getSaveFileName(self, 'Save file', str(suggested),
                                               'ZIP archive (*.zip)' if 'archive' in result else 'All files (*)')
        if not name:
            return {'saved': False}
        target = Path(name)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            staged = Path(tmp) / 'download'
            if 'archive' in result:
                shutil.copyfile(result['archive'], staged)
            else:
                staged.write_bytes(base64.b64decode(result['data']))
            staged.chmod(0o600)
            staged.replace(target)
        return {'saved': True}

    def receive(self):
        chunk = self.process.readAllStandardOutput().data()
        if self.closing:
            return
        self.buffer.extend(chunk)
        parts = self.buffer.split(b'\n')
        self.buffer = parts.pop()
        events = []
        for line in parts:
            packet = json.loads(line)
            if 'event' in packet:
                events.append(packet['event'])
                if packet['event']['op'] == 'stopped':
                    self.process.closeWriteChannel()  # /exit may be issued by the worker itself
            else:
                self.resources.complete(packet['id'], packet['result'])
        if events:
            # Only the main frame receives chat events. Model-written previews use a separate origin.
            self.page.runJavaScript('window.manprotEvents?.(' + json.dumps(events) + ')')

    def finished(self, code, status):
        if not self.closing:
            if code and code not in (signal.SIGTERM, getattr(signal, 'SIGKILL', None)):
                QMessageBox.critical(self, 'Manprot Harness', 'The model process stopped. Check the environment and sandbox setup.')
            self.close()

    def closeEvent(self, event):
        self.closing = True
        self.hide()
        self.prefs.setValue('geometry', self.saveGeometry())
        if self.process.state() != QProcess.ProcessState.NotRunning:
            self.process.closeWriteChannel()  # EOF asks the worker to save the session and release its model
            if not self.process.waitForFinished(8000):
                self.process.terminate()
                if not self.process.waitForFinished(2000):
                    self.process.kill()
                    self.process.waitForFinished(1000)
        super().closeEvent(event)


def main():
    if sys.platform == 'linux':
        try:
            from setproctitle import setproctitle
            setproctitle('Manprot Harness')
        except ImportError:
            Path('/proc/self/comm').write_text('Manprot Harness')
    app = QApplication([sys.argv[0]])
    app.setApplicationName('Manprot Harness')
    app.setDesktopFileName('manprot-harness')
    lock = QLockFile(str(private_dir(HOME) / 'desktop.lock'))
    if not lock.tryLock(0):
        QMessageBox.information(None, 'Manprot Harness', 'Manprot Harness is already running.')
        return 0
    # Accept a quit request even while Qt is starting the window and its child processes.
    closing = False

    def request_close(*_):
        nonlocal closing
        closing = True

    signal.signal(signal.SIGTERM, request_close)
    window = Window(sys.argv[1], sys.argv[2:])
    # Give Python a chance to process SIGTERM even when the Qt event loop is idle.
    timer = QTimer(window)
    timer.timeout.connect(lambda: window.close() if closing and not window.closing else None)
    timer.start(250)
    window.show()
    launcher = Path(__file__).resolve().with_name('Manprot Harness.exe' if sys.platform == 'win32' else 'launch.sh')
    if launcher.is_file():
        write_private(HOME / 'desktop-launcher.txt', str(launcher))
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
