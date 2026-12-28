"""Resources shared by the standalone renderer and optional web server."""
from pathlib import Path

STATIC_DIR = Path(__file__).resolve().parent / 'webui'
STATIC = {
    '/app.css': ('app.css', 'text/css; charset=utf-8'),
    '/theme.js': ('theme.js', 'text/javascript; charset=utf-8'),
    '/mark-light.png': ('mark-light.png', 'image/png'),
    '/mark-dark.png': ('mark-dark.png', 'image/png'),
    '/inter.woff2': ('inter.woff2', 'font/woff2'),
    **{f'/js/{path.name}': (f'js/{path.name}', 'text/javascript; charset=utf-8')
       for path in sorted((STATIC_DIR / 'js').glob('*.js'))},
}
KEPT = {'/inter.woff2', '/mark-light.png', '/mark-dark.png'}    # files a browser may keep for a day
PAGE_POLICY = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; font-src 'self'; "
               "connect-src 'self'; frame-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
# A page the model wrote runs in a sandboxed frame: its own scripts, styles and images load, but it cannot reach the
# network or the harness. Its files are served under /preview/<key>/, a path only this page knows.
PREVIEW_POLICY = ("sandbox allow-scripts; default-src 'none'; style-src 'self' 'unsafe-inline'; "
                  "script-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self' data:; "
                  "media-src 'self' data: blob:; frame-ancestors 'self'")
PREVIEW_TYPES = {'.html': 'text/html; charset=utf-8', '.htm': 'text/html; charset=utf-8', '.css': 'text/css; charset=utf-8',
                 '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8',
                 '.json': 'application/json', '.svg': 'image/svg+xml', '.png': 'image/png', '.jpg': 'image/jpeg',
                 '.jpeg': 'image/jpeg', '.gif': 'image/gif', '.webp': 'image/webp'}
