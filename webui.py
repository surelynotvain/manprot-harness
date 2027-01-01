"""The optional browser interface: a web server on 127.0.0.1 for the same page the desktop app shows.

The page talks to it through a small JSON API and one server-sent event stream. Requests are accepted only for this
computer's own address, and the API needs the access cookie set by the link printed at start (kept in
~/.manprot-harness/webui.json).
"""

from __future__ import annotations

import hmac
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import queue
import re
import secrets
import shutil
import threading
from urllib.parse import parse_qs, unquote, urlsplit
import webbrowser

from app import App, configure, save_prefs, start
from assets import KEPT, PAGE_POLICY, PREVIEW_POLICY, PREVIEW_TYPES, STATIC, STATIC_DIR
from providers import HarnessError


COOKIE = 'manprot_harness'


class Handler(BaseHTTPRequestHandler):
    server_version = 'ManprotHarness'
    sys_version = ''
    app: App = None

    def log_message(self, *args):
        pass

    def _head(self, status, kind, length=None, extra=()):
        self.send_response(status)
        self.send_header('Content-Type', kind)
        if length is not None:
            self.send_header('Content-Length', str(length))
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        if not any(name == 'Cache-Control' for name, _ in extra):
            self.send_header('Cache-Control', 'no-store')
        for name, value in extra:
            self.send_header(name, value)
        self.end_headers()

    def _bytes(self, status, kind, body: bytes, extra=()):
        self._head(status, kind, len(body), extra)
        self.wfile.write(body)

    def _json(self, data, status=200):
        self._bytes(status, 'application/json; charset=utf-8', json.dumps(data, ensure_ascii=False).encode())

    def _text(self, status, text):
        self._bytes(status, 'text/plain; charset=utf-8', text.encode(), [('Content-Security-Policy', "default-src 'none'")])

    def _local(self) -> bool:
        return self.headers.get('Host', '') in self.app.hosts

    def _authorized(self) -> bool:
        cookie = SimpleCookie()
        try:
            cookie.load(self.headers.get('Cookie', ''))
        except Exception:
            return False
        value = cookie.get(COOKIE)
        return value is not None and hmac.compare_digest(value.value, self.app.token)

    def do_GET(self):
        try:
            self._get()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _get(self):
        app = self.app
        if not self._local():
            return self._text(403, 'This address is not served.')
        url = urlsplit(self.path)
        query = parse_qs(url.query)
        if url.path == '/':
            given = query.get('t', [''])[0]
            if given:
                if not hmac.compare_digest(given, app.token):
                    return self._text(403, 'That link is out of date. Use the link the harness printed when it started.')
                return self._head(303, 'text/plain', 0, [
                    ('Location', '/'), ('Set-Cookie', f'{COOKIE}={app.token}; Path=/; HttpOnly; SameSite=Strict; Max-Age=31536000')])
            if not self._authorized():
                return self._text(401, 'Open the link the harness printed when it started '
                                       '(it ends in ?t=… and unlocks this browser).')
            return self._bytes(200, 'text/html; charset=utf-8', (STATIC_DIR / 'index.html').read_bytes(),
                               [('Content-Security-Policy', PAGE_POLICY)])
        if url.path in STATIC:
            name, kind = STATIC[url.path]
            keep = [('Cache-Control', 'max-age=86400')] if url.path in KEPT else []
            return self._bytes(200, kind, (STATIC_DIR / name).read_bytes(), keep)
        if url.path.startswith('/preview/'):
            key, _, relative = url.path[len('/preview/'):].partition('/')
            try:
                path = app.file(unquote(relative), key)
            except HarnessError:
                return self._text(404, 'Not found.')
            kind = PREVIEW_TYPES.get(path.suffix.lower(), 'text/plain; charset=utf-8')
            return self._bytes(200, kind, path.read_bytes(), [('Content-Security-Policy', PREVIEW_POLICY)])
        if not url.path.startswith('/api/'):
            return self._text(404, 'Not found.')
        if not self._authorized():
            return self._text(401, 'Not signed in to this harness.')
        try:
            if url.path == '/api/events':
                return self._events()
            if url.path in ('/api/commands', '/api/sessions', '/api/files', '/api/file', '/api/soul', '/api/data'):
                return self._json(app.get(url))
            if url.path == '/api/dataset':
                path = app.archive(query.get('name', [''])[0])
                with path.open('rb') as stream:
                    self._head(200, 'application/zip', os.fstat(stream.fileno()).st_size,
                               [('Content-Disposition', f'attachment; filename="{path.name}"')])
                    shutil.copyfileobj(stream, self.wfile)
                return
            if url.path == '/api/download':
                path = app.file(query.get('path', [''])[0], query.get('key', [''])[0])
                safe = re.sub(r'[^A-Za-z0-9._-]', '_', path.name) or 'file'
                return self._bytes(200, 'application/octet-stream', path.read_bytes(),
                                   [('Content-Disposition', f'attachment; filename="{safe}"')])
            return self._text(404, 'Not found.')
        except HarnessError as error:
            return self._json({'error': str(error)}, 400)
        except OSError as error:
            return self._json({'error': str(error)}, 400)

    def _events(self):
        app = self.app
        self._head(200, 'text/event-stream; charset=utf-8', extra=[('X-Accel-Buffering', 'no')])
        client = app.hub.subscribe(app.state)
        try:
            while True:
                try:
                    ops = [client.get(timeout=15)]
                except queue.Empty:
                    self.wfile.write(b': waiting\n\n')
                    self.wfile.flush()
                    continue
                while len(ops) < 256:
                    try:
                        ops.append(client.get_nowait())
                    except queue.Empty:
                        break
                out = bytearray()
                for op in ops:
                    if op is None:
                        break
                    out += b'data: ' + json.dumps(op, ensure_ascii=False).encode() + b'\n\n'
                self.wfile.write(out)
                self.wfile.flush()
                if ops[-1] is None or None in ops:
                    return
        except OSError:
            pass
        finally:
            app.hub.unsubscribe(client)

    def do_POST(self):
        app = self.app
        try:
            if not self._local():
                return self._text(403, 'This address is not served.')
            origin = self.headers.get('Origin')
            if (not self._authorized() or self.headers.get('X-Manprot-Harness') != '1'
                    or (origin and origin not in app.origins)):
                return self._text(403, 'Not allowed.')
            length = int(self.headers.get('Content-Length') or 0)
            if length > 2_000_000:
                return self._text(413, 'Too large.')
            try:
                body = json.loads(self.rfile.read(length) or b'{}')
            except ValueError:
                return self._text(400, 'Send JSON.')
            try:
                return self._json(app.post(urlsplit(self.path).path, body))
            except (HarnessError, OSError, ValueError, LookupError) as error:
                return self._json({'error': str(error) or type(error).__name__}, 400)
        except (BrokenPipeError, ConnectionResetError):
            pass


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def serve(args):
    prefs = configure(args)
    if not isinstance(prefs.get('token'), str) or len(prefs['token']) < 24:
        prefs['token'] = secrets.token_urlsafe(24)
        save_prefs(prefs)
    server = None
    for port in range(args.port, args.port + 20):
        try:
            server = Server(('127.0.0.1', port), Handler)
            break
        except OSError:
            continue
    if server is None:
        raise HarnessError(f'Ports {args.port}–{args.port + 19} are all in use. Choose another with --port.')
    app = App(args, server, prefs['token'], prefs)
    Handler.app = app
    start(app)
    port = server.server_address[1]
    url = f'http://127.0.0.1:{port}/?t={prefs["token"]}'
    print(f'Manprot Harness is running at {url}\n'
          f'Only this computer can open it. Press Ctrl+C here, or use “Stop the harness” on the page, to close it.',
          flush=True)
    if args.browser:
        threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        app.close()
        server.server_close()
