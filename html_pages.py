"""Recognize and check complete HTML pages in the chat workspace."""

from html.parser import HTMLParser
from pathlib import PurePosixPath
import posixpath
import re
from urllib.parse import unquote, urlsplit


PAGE_REQUEST = re.compile(
    r"\b(?:write|create|make|build|generate|design|code)\b[^\n]*"
    r"(?:\b(?:html(?:5)?\s+(?:page|document|file)|web\s*(?:page|site)|landing\s+page|home\s*page)\b|\.html\b)"
    # Polish and French: "zrób mi stronę", "crée-moi un site web"
    r"|\b(?:zr[oó]b|stw[oó]rz|napisz|zbuduj|zakoduj)\b[^\n]*\b(?:stron[eę]|witryn[eę])(?!\w)"
    r"|\b(?:cr[eé]e[rz]?|fais|faites|[eé]cris|g[eé]n[eè]re|code)\b[^\n]*\b(?:site(?:\s+web)?|page\s+web)\b",
    re.IGNORECASE,
)
HTML_PATH = re.compile(r"(?<![\w/.-])(?:[\w.-]+/)*[\w.-]+\.html\b", re.IGNORECASE)
DOCUMENT = re.compile(r"(?:<!doctype\s+html\s*>\s*)?<html\b[^>]*>.*?</html\s*>", re.I | re.S)
STRUCTURE = ("html", "head", "title", "/title", "/head", "body", "/body", "/html")
MAX_BYTES = 1_048_576
INLINE_STYLE = """<style>
  :root { color-scheme: light dark; font-family: system-ui, sans-serif; }
  body { max-width: 48rem; margin: 3rem auto; padding: 0 1.25rem; line-height: 1.6; }
  img, video { max-width: 100%; height: auto; }
</style>"""


def requested_path(prompt):
    if re.match(r"\s*(?:how\b|show me\b|explain\b)", prompt, re.I) or not PAGE_REQUEST.search(prompt):
        return None
    names = list(dict.fromkeys(HTML_PATH.findall(prompt)))
    if len(names) > 1:
        return None
    return names[0] if names else "index.html"


class DocumentParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.structure = []
        self.assets = []

    def handle_starttag(self, tag, attrs):
        if tag in STRUCTURE:
            self.structure.append(tag)
        attrs = dict(attrs)
        if tag == "link" and "stylesheet" in (attrs.get("rel") or "").lower().split():
            self.assets.append((attrs.get("href"), self.getpos(), self.get_starttag_text()))
        elif tag in {"script", "img", "source", "iframe", "audio", "video"}:
            self.assets.append((attrs.get("src"), None, None))

    def handle_endtag(self, tag):
        if f"/{tag}" in STRUCTURE:
            self.structure.append(f"/{tag}")


def check_page(sandbox, name, content, *, repair_css=False):
    if not content:
        return content, "The model did not produce a complete HTML document."
    parser = DocumentParser()
    parser.feed(content)
    parser.close()
    if tuple(parser.structure) != STRUCTURE:
        return content, "The page needs complete html, head, title, and body tags."
    stylesheet_spans = []
    for asset, position, tag in parser.assets:
        if not asset:
            continue
        try:
            url = urlsplit(asset)
            if url.scheme or url.netloc or not url.path:
                continue
            relative = PurePosixPath(unquote(url.path))
            if relative.is_absolute():
                relative = relative.relative_to("/")
            else:
                relative = PurePosixPath(name).parent / relative
            target = sandbox._safe_path(posixpath.normpath(str(relative)))
        except ValueError:
            return content, f"Invalid local asset path {asset!r}."
        if not target.is_file():
            if not (repair_css and tag):
                return content, f"The page references a missing local asset, {asset!r}."
            stylesheet_spans.append((position, len(tag)))
    if stylesheet_spans:
        starts = [0, *(match.end() for match in re.finditer("\n", content))]
        for index, ((line, column), length) in reversed(list(enumerate(stylesheet_spans))):
            offset = starts[line - 1] + column
            replacement = INLINE_STYLE if index == 0 else ""
            content = content[:offset] + replacement + content[offset + length:]
    return content, None


def page_contents(path):
    if path.is_file() and path.stat().st_size <= MAX_BYTES:
        return path.read_text(encoding="utf-8", errors="replace")
    return None


def inline_document(content):
    match = DOCUMENT.search(content)
    return match.group().strip() + "\n" if match else None
