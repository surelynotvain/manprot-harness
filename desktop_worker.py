"""Model side of the private, newline-delimited desktop pipe. No network listener."""
import base64
import json
import os
from pathlib import Path
import sys
import threading
from urllib.parse import urlsplit, unquote

from app import App, configure, start
from assets import PREVIEW_TYPES
from providers import HarnessError


def request(app, req):
    url = urlsplit(req['path'])
    body = req.get('body')
    if req['method'] == 'preview':
        key, _, name = url.path.lstrip('/').partition('/')
        path = app.file(unquote(name), key)
        return {'mime': PREVIEW_TYPES.get(path.suffix.lower(), 'text/plain').split(';')[0],
                'data': base64.b64encode(path.read_bytes()).decode('ascii')}
    if req['method'] == 'GET':
        return app.get(url)
    if req['method'] != 'POST' or not isinstance(body, dict):
        raise HarnessError('Unknown request.')
    if url.path == '/api/save':
        # The UI process handles the native dialog. Never send a host path to the renderer.
        if 'archive' in body:
            source = app.archive(body['archive'])
            return {'name': source.name, 'archive': str(source)}
        path = app.file(body.get('file', ''), body.get('key'))
        return {'name': path.name, 'data': base64.b64encode(path.read_bytes()).decode('ascii')}
    return app.post(url.path, body)


def run(args):
    if sys.platform == 'linux':
        Path('/proc/self/comm').write_text('Manprot Model')
    # Keep incidental library output out of the protocol and keep prompts out of logs.
    pipe = os.fdopen(os.dup(sys.stdout.fileno()), 'wb')
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    lock = threading.Lock()

    def send(message):
        line = json.dumps(message, ensure_ascii=False, separators=(',', ':')).encode() + b'\n'
        with lock:
            pipe.write(line)
            pipe.flush()

    if sys.platform == 'win32':
        # Load the native CPU runtime before the main thread blocks on the
        # Windows CRT stdin pipe. Model weights still load on the worker.
        import menro.model
        import safetensors.torch
        import tokenizers

    app = App(args, None, None, configure(args))
    events = None

    def forward(client):
        try:
            while (op := client.get()) is not None:
                send({'event': op})
                if op['op'] == 'stopped':
                    break
        except BrokenPipeError:
            pass

    try:
        start(app)
        for line in sys.stdin.buffer:
            req = json.loads(line)
            try:
                if req['path'] == '/api/subscribe':
                    if events:
                        app.hub.unsubscribe(events)
                        events.put(None)
                    events = app.hub.subscribe(app.state)
                    threading.Thread(target=forward, args=(events,), daemon=True).start()
                    result = {}
                else:
                    result = request(app, req)
            except HarnessError as error:
                result = {'error': str(error)}
            except (OSError, ValueError, LookupError, TypeError):
                result = {'error': 'This operation could not be completed.'}
            send({'id': req['id'], 'result': result})
            if app.stopping:
                break
    except BrokenPipeError:
        pass
    finally:
        if app.question:
            app.question['done'].set()
        app.close()
