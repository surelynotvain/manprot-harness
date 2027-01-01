"""Read-only public web access for the Manprot Harness."""

from email.utils import parsedate_to_datetime
import html.parser
import http.client
import ipaddress
from itertools import zip_longest
import json
import re
import socket
import time
import unicodedata
from urllib.parse import parse_qs, quote, unquote, urlencode, urljoin, urlsplit
from xml.etree import ElementTree


MAX_BYTES = 2 << 20         # news sites put half a megabyte of code before the first word
HEADERS = {'User-Agent': 'Manprot-Harness/1.0', 'Accept-Encoding': 'identity'}


class Refused(OSError):
    """A web server that answered with something else than the page."""

    def __init__(self, status):
        self.status = status
        super().__init__(f'This site does not let programs read it (HTTP {status}). Open another result.' if status in (401, 402, 403, 406, 429, 451) else
                         f'There is no page at this address (HTTP {status}). Do not guess addresses, open one from a search.' if status in (404, 410) else
                         f'Web server returned HTTP {status}. Open another result.')


class PublicHTTPS(http.client.HTTPSConnection):
    def connect(self):
        addresses = socket.getaddrinfo(self.host, 443, type=socket.SOCK_STREAM)
        public = []
        for family, kind, proto, _, address in addresses:
            ip = ipaddress.ip_address(address[0])
            if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
                ip = ip.ipv4_mapped
            if not ip.is_global or ip.is_multicast or ip.is_reserved:
                raise ValueError('The destination must resolve to public Internet addresses.')
            public.append((family, kind, proto, address))
        public.sort(key=lambda row: row[0] != socket.AF_INET)      # Exa answers without a key over IPv4 only
        # Connect to the checked address, retaining the hostname for TLS validation and SNI.
        for family, kind, proto, address in public[:4]:
            with socket.socket(family, kind, proto) as sock:
                sock.settimeout(self.timeout)
                try:
                    sock.connect(address)
                    self.sock = self._context.wrap_socket(sock.dup(), server_hostname=self.host)
                    return
                except OSError as error:
                    last_error = error
        raise OSError('Could not establish a public TLS connection.') from (last_error if public else None)


def get_public_text(url):
    expires = time.monotonic() + 10
    for _ in range(4):
        parts = urlsplit(url)
        if (len(url) > 2048 or parts.scheme != 'https' or not parts.hostname or parts.username
                or parts.password or parts.port not in (443, None) or re.search(r'[\x00-\x20\\]', url)):
            raise ValueError('Use a public HTTPS URL with no credentials or custom port.')
        connection = PublicHTTPS(parts.hostname, timeout=max(0.1, min(5, expires - time.monotonic())))
        path = quote(parts.path or '/', safe="/%:@!$&'()*+,;=-._~")
        if parts.query:
            path += '?' + quote(parts.query, safe="/%?:@!$&'()*+,;=-._~[]")
        try:
            connection.request('GET', path, headers=HEADERS)
            response = connection.getresponse()
            if response.status in (301, 302, 303, 307, 308) and response.getheader('Location'):
                url = urljoin(url, response.getheader('Location'))
                continue
            if response.status != 200:
                raise Refused(response.status)
            media = response.headers.get_content_type()
            if media not in ('text/html', 'text/plain', 'text/xml', 'application/xml', 'application/rss+xml', 'application/json', 'application/xhtml+xml'):
                raise ValueError(f'This address is no web page but a file ({media}), which cannot be read here. Open another result.')
            body = bytearray()
            while len(body) < MAX_BYTES:
                if time.monotonic() > expires:
                    raise TimeoutError('Web request timed out.')
                data = response.read1(min(16384, MAX_BYTES - len(body)))
                if not data:
                    break
                body.extend(data)
            return bytes(body).decode(response.headers.get_content_charset() or 'utf-8', errors='replace'), media, url
        finally:
            connection.close()
    raise ValueError('The URL redirected too many times.')


# Class and id words that mark page furniture (menus, language pickers, share bars, cookie notices), and wrappers
# that only mention one ("has-sidebar"), which are kept.
_FURNITURE = re.compile(r'(?<![a-z])(?:nav|navbar|navigation|sidebar|footer|breadcrumbs?|cookies?|consent|share|sharing|'
                        r'social|adverts?|ads|promo|newsletter|subscribe|related|comments?|toc|interlanguage|skip|popup|'
                        r'infobox|navbox|hatnote|reference|reflist|editsection|noprint|coordinates|'
                        r'modal|lang(?:uage)?s?[-_](?:portlet|picker|switch\w*|select\w*|list|btn|button|menu)|'
                        r'(?:portlet|picker|switch\w*|select\w*|menu)[-_]lang(?:uage)?s?)(?![a-z])', re.I)
_MODIFIER = re.compile(r'(?:has|with|without|no|is|show|hide|toggle)[-_]$', re.I)
_ROLES = {'navigation', 'contentinfo', 'search', 'menu', 'menubar', 'dialog', 'alertdialog', 'complementary'}


def _furniture(attrs):
    for name, value in attrs:
        value = value or ''
        if name == 'hidden' or (name == 'aria-hidden' and value == 'true') or (name == 'role' and value in _ROLES):
            return True
        if name == 'style' and re.search(r'display\s*:\s*none', value):
            return True
        if name in ('class', 'id'):
            for match in _FURNITURE.finditer(value):
                if not _MODIFIER.search(value[:match.start()]):
                    return True
    return False


class PageText(html.parser.HTMLParser):
    """The text of a page, with a line break wherever the page starts a new block (paragraph, list item, table row).
    Page furniture is left out; `plain` keeps it, for pages where that guess removes nearly everything."""

    CONTAINERS = {'div', 'ul', 'ol', 'section', 'table', 'span', 'a', 'form', 'dl', 'details', 'sup'}   # end tags are required

    BLOCKS = {'p', 'div', 'section', 'article', 'main', 'header', 'footer', 'aside', 'li', 'ul', 'ol', 'dl', 'dt', 'dd',
              'table', 'thead', 'tbody', 'tr', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'br', 'hr', 'blockquote', 'pre',
              'figure', 'figcaption', 'details', 'summary', 'form', 'title'}

    def __init__(self, plain=False):
        super().__init__(convert_charrefs=True)
        self.plain = plain
        self.parts = []
        self.main = []
        self.sections = []
        self.hidden = []
        self.furniture = None               # [tag, open count] while inside a menu, picker or notice
        self.skip = {'script', 'style', 'svg', 'noscript', 'template', 'head', 'nav', 'button', 'select', 'textarea'}
        if not plain:
            self.skip |= {'footer', 'aside'}

    def _add(self, text):
        self.parts.append(text)
        if self.sections:
            self.main.append(text)

    def handle_starttag(self, tag, attrs):
        if self.furniture:
            self.furniture[1] += tag == self.furniture[0]
            return
        if not self.plain and not self.hidden and tag in self.CONTAINERS and _furniture(attrs):
            self.furniture = [tag, 1]
            return
        if tag in self.skip:
            self.hidden.append(tag)
        if tag in ('article', 'main'):
            self.sections.append(tag)
        if not self.hidden:
            if tag in self.BLOCKS:
                self._add('\n')
            elif tag in ('td', 'th'):
                self._add(' | ')

    def handle_endtag(self, tag):
        if self.furniture:
            self.furniture[1] -= tag == self.furniture[0]
            if not self.furniture[1]:
                self.furniture = None
            return
        if self.hidden and tag == self.hidden[-1]:
            self.hidden.pop()
        elif not self.hidden and tag in self.BLOCKS:
            self._add('\n')
        if self.sections and tag == self.sections[-1]:
            self.sections.pop()

    def handle_data(self, data):
        if not self.hidden and not self.furniture:
            self._add(data)


def _lines(parts):
    """Tidy lines: single spaces, no empty or repeated lines, long paragraphs split at sentence ends."""
    lines = []
    for line in ''.join(parts).split('\n'):
        line = ' '.join(line.split()).strip(' |')
        while len(line) > 420:                       # a long paragraph becomes several lines, so an excerpt can take part of it
            cut = max(line.rfind(mark, 120, 400) for mark in ('. ', '! ', '? ', '; '))
            cut = cut + 1 if cut > 0 else line.rfind(' ', 120, 400) if line.rfind(' ', 120, 400) > 0 else 400
            lines.append(line[:cut].rstrip())
            line = line[cut:].lstrip()
        if line and (not lines or lines[-1] != line):
            lines.append(line)
    return lines


def page_lines(text):
    """A page's readable lines: its main or article part when it marks one, otherwise everything visible."""
    for plain in (False, True):
        page = PageText(plain)
        page.feed(text)
        main = _lines(page.main)
        lines = main if sum(map(len, main)) >= 100 else _lines(page.parts)
        if sum(map(len, lines)) >= 200:
            break
    return lines


def readable(text):
    """Markup as one line of plain text (titles and snippets)."""
    return ' '.join(page_lines(text))


_GENERIC = set('''a an the what when where which how why for from this and or on in are is of was with at
    me find search look up web news please latest newest recent today current currently now official site stable
    release version najnowszy najnowsze aktualny obecny obecna obecnie teraz actuel actuelle maintenant
    online search internet about to tall high long date dates status jest co czy jaka jaki jak w z do na dla ile dzis dzisiaj
    aktualna aktualne najnowsza wersja informacje wyszukaj sprawdz le la les des de du un une et sur
    quelle est pour que dernier derniere aujourd hui'''.split())


def _words(text):
    plain = unicodedata.normalize('NFKD', unquote(text).casefold().replace('ł', 'l'))
    plain = ''.join(c for c in plain if not unicodedata.combining(c))
    return set(re.findall(r'[^\W_]+', plain))


def _keywords(query):
    """Keep the original order and spelling for a concise fallback query."""
    return [word for word in re.findall(r'[\w]+(?:[./-][\w]+)*', query)
            if _words(word) - _GENERIC and word.casefold() not in ('forecast', 'prognoza')]


def _rank(query, candidates):
    """Keep useful HTTPS links, with whole query terms in title/URL ranking highest.

    A year in the question ("Fedora release date 2026") must not throw away the project's own site
    and the encyclopaedia when those pages do not repeat the year in the title.
    """
    words = _words(query)
    terms = words - _GENERIC or words
    years = {word for word in terms if re.fullmatch(r'(?:19|20)\d{2}', word)}
    required = terms - years or terms
    subject = required - {'forecast', 'weather', 'pogoda', 'prognoza', 'news', 'meteo', 'temperatura'}
    seen, matches = set(), []
    for row in candidates:
        url = row['url'].strip().split('#', 1)[0]
        try:
            p = urlsplit(url)
            if (not p.hostname or p.scheme != 'https' or p.port not in (443, None)
                    or p.username is not None or len(url) > 600 or re.search(r'[\x00-\x20\\]', url)):
                continue
        except ValueError:
            continue
        key = (p.hostname, p.path.rstrip('/'), p.query)
        title = row['title'].strip()[:180]
        if not title or key in seen:
            continue
        snippet = row['snippet'].strip()[:260]
        main = _words(title + ' ' + p.hostname + ' ' + p.path)
        matched = required & (main | _words(snippet))
        if (not matched or len(matched) < min(2, len(required)) or len(matched) * 2 < len(required)
                or (subject and not subject & main)):
            continue
        seen.add(key)
        score = 2 * len(matched) + len(required & main) + 0.25 * len((words - required) & main)
        if years & (main | _words(snippet)):
            score += 1
        if _words(title) == terms:
            score += 1
        # A long word is the thing asked for ("controller"), not the brand sitting next to it ("steam").
        specific = {word for word in subject if len(word) >= 6}
        if specific and not specific & (main | _words(snippet)):
            continue
        matches.append((score, dict(title=title, url=url, snippet=snippet)))
    matches.sort(key=lambda pair: pair[0], reverse=True)
    return [row for _, row in matches[:24]]


def diverse_urls(rows, limit=5):
    """HTTPS pages from `rows`, one per site, so a blocked host still leaves the others."""
    chosen, hosts = [], set()
    if not isinstance(rows, list):
        return chosen
    for row in rows:
        if not isinstance(row, dict):
            continue
        url = row.get('url')
        if not isinstance(url, str) or not url.startswith('https://'):
            continue
        host = (urlsplit(url).hostname or '').removeprefix('www.')
        if not host or host in hosts:
            continue
        hosts.add(host)
        chosen.append(url)
        if len(chosen) >= limit:
            break
    return chosen


_ASSET = re.compile(
    r'\.(?:css|js|mjs|png|jpe?g|gif|svg|webp|ico|woff2?|ttf|eot|mp4|webm|zip|gz|pdf|xml|json)(?:$|\?)', re.I)
_SKIP_LINK = re.compile(
    r'/(?:login|log-?in|signin|sign-?in|signup|sign-?up|account|privacy|legal|trademark|sponsors?|cookies?|search)(?:/|$)',
    re.I)
_FOLLOW = re.compile(r'release|download|version|latest|news|notes|announce|changelog|what-?s-?new|docs?|wiki', re.I)


def _same_site(left, right):
    left, right = (left or '').removeprefix('www.'), (right or '').removeprefix('www.')
    return bool(left and right) and (left == right or left.endswith('.' + right) or right.endswith('.' + left))


def _attrs(tag):
    found = {}
    for match in re.finditer(r"""([:\w-]+)\s*=\s*(?:"([^"]*)"|'([^']*)')""", tag):
        found[match.group(1).lower()] = html.unescape(match.group(2) if match.group(2) is not None else match.group(3) or '')
    return found


class _Links(html.parser.HTMLParser):
    """Every anchor in document order. Menus stay in: a download link often lives there."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.found = []
        self._href = None
        self._text = []

    def handle_starttag(self, tag, attrs):
        if tag == 'a' and self._href is None:
            href = dict(attrs).get('href')
            if href:
                self._href, self._text = href, []

    def handle_data(self, data):
        if self._href is not None:
            self._text.append(data)

    def handle_endtag(self, tag):
        if tag == 'a' and self._href is not None:
            self.found.append((self._href, ' '.join(''.join(self._text).split())))
            self._href = None


def same_site_anchors(page, page_url, limit=12):
    """HTTPS links in the page source that stay on this site, in order, with their anchor text."""
    parser = _Links()
    try:
        parser.feed(page)
    except (AssertionError, ValueError):
        return []
    base = urlsplit(page_url)
    chosen, seen = [], set()
    for href, text in parser.found:
        if href.startswith(('#', 'mailto:', 'javascript:', 'tel:')):
            continue
        absolute = urljoin(page_url, href).split('#', 1)[0]
        try:
            parts = urlsplit(absolute)
        except ValueError:
            continue
        if parts.scheme != 'https' or not _same_site(parts.hostname, base.hostname):
            continue
        tail = parts.path.rstrip('/').rsplit('/', 1)[-1]
        if _ASSET.search(parts.path) or _SKIP_LINK.search(parts.path) or re.search(r'login|sign-?in|privacy|cookie', tail, re.I):
            continue
        if parts.path.rstrip('/') == (base.path or '/').rstrip('/'):
            continue
        key = ((parts.hostname or '').removeprefix('www.'), parts.path.rstrip('/'), parts.query)
        if key in seen:
            continue
        seen.add(key)
        chosen.append((absolute, text[:80]))
        if len(chosen) >= limit:
            break
    return chosen


def same_site_links(page, page_url, limit=12):
    """HTTPS links in the page source that stay on this site, in the order they appear."""
    return [url for url, _text in same_site_anchors(page, page_url, limit)]


def pick_links(urls, focus, limit=4):
    """Links that can hold the rest of the answer: a release, a download, or the question's own words."""
    terms = _words(focus) - _GENERIC
    ranked = []
    for url in urls:
        path = urlsplit(url).path
        score = len(terms & _words(path)) + (3 if _FOLLOW.search(path) else 0)
        ranked.append((score, url))
    ranked.sort(key=lambda pair: pair[0], reverse=True)
    useful = [url for score, url in ranked if score > 0]
    return (useful or [url for _, url in ranked])[:limit]


def source_lines(page):
    """Title and description from the raw page. The visible text skips the head, which is often where the version is."""
    title = ''
    found = re.search(r'<title[^>]*>(.*?)</title>', page, re.I | re.S)
    if found:
        title = readable(found.group(1))[:180]
    description = ''
    for tag in re.findall(r'<meta\b[^>]*>', page, re.I):
        attrs = _attrs(tag)
        key = (attrs.get('name') or attrs.get('property') or '').lower()
        if key in ('description', 'og:description') and attrs.get('content'):
            description = readable(attrs['content'])[:300]
            break
    lines = []
    if title:
        lines.append('Title: ' + title)
    if description and description != title:
        lines.append(description)
    return '\n'.join(lines)


def _org_card(lines):
    """Keep the publisher's description ahead of Hugging Face's activity feed."""
    if 'Organization Card' not in lines:
        return []
    start = lines.index('Organization Card') + 1
    return [line for line in lines[start:] if line not in ('Community About org cards', 'About org cards')]


def _publisher(owner, models):
    url = 'https://huggingface.co/' + owner
    snippet = 'Hugging Face publisher of ' + ', '.join(r['title'].split('/', 1)[1] for r in models[:3]) + '.'
    try:
        text, _, final = get_public_text(url)
        card = _org_card(page_lines(text)) if final.rstrip('/') == url else []
        if card:
            summary = '. '.join(line.rstrip('.') for line in card[:2])
            snippet = f'{owner} is an organization on Hugging Face. {summary}.'
    except (OSError, ValueError, http.client.HTTPException):
        pass  # The catalog still identifies the publisher and its models.
    return dict(title=owner, url=url, snippet=snippet[:260])


def _hub_search(query, fallback=False):
    subject = re.sub(r'\b(?:hugging\s*face(?:\.co)?|models?|latest|search|for|on|who|kim)\b', ' ', query, flags=re.I)
    terms = _keywords(subject)
    if not terms:
        return []
    # Only send a short name or a publisher + model identifier to the catalog as a fallback.
    family = bool(re.search(r'[-./]\d', terms[-1]))
    if fallback and not (len(terms) == 1 or (len(terms) == 2 and family)):
        return []
    key = '/'.join(terms).casefold()
    term = '/'.join(terms) if fallback else max(terms, key=len)
    if fallback and (len(term) < 3 or not re.fullmatch(r'[\w-]+(?:[./][\w-]+)*', term)):
        return []
    data, _, _ = get_public_text('https://huggingface.co/api/models?' + urlencode({'search': term, 'limit': 32}))
    models = json.loads(data)
    if not isinstance(models, list):
        return []
    rows, owned = [], []
    for item in models:
        name = item.get('id') if isinstance(item, dict) else None
        if isinstance(name, str) and re.fullmatch(r'[\w-][\w.-]*/[\w-][\w.-]*', name):
            owner, model = name.casefold().split('/')
            row = dict(title=name, url='https://huggingface.co/' + name, snippet='Hugging Face model card · ' + name)
            if owner == key:
                owned.append(row)
            # The catalog returns substring hits too. Only accept exact names or a model family.
            if not fallback or any(s == key or (family and s.startswith(key + '-')) for s in (model, name.casefold())):
                rows.append(row)
    if owned:
        profile = _publisher(owned[0]['title'].split('/')[0], owned)
        # A specific checkpoint is a poor source for "what is <publisher>?".
        if fallback and not re.search(r'\bmodels?\b', query, re.I):
            return [profile]
        return [profile, *_rank(term, owned)[:4]]
    return [r for r in _rank(subject, rows) if _words(term) <= _words(r['title'])]


_RESULT_PAGE = 24
_DDG_LINK = re.compile(r'<a\b[^>]*class="[^"]*\bresult__a\b[^"]*"[^>]*>', re.I)
_DDG_HREF = re.compile(r'href="([^"]+)"', re.I)
_DDG_SNIP = re.compile(r'class="[^"]*\bresult__snippet\b[^"]*"[^>]*>(.*?)</(?:a|td|span|div)', re.I | re.S)


def _page_offset(value):
    """The next DuckDuckGo page starts at 24, then 48, and so on, through 240."""
    if value in (None, '', 0, '0'):
        return 0
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError('offset must be a whole number from 0 to 240.')
    try:
        number = int(str(value).strip())
    except ValueError:
        raise ValueError('offset must be a whole number from 0 to 240.') from None
    if number < 0 or number > 240:
        raise ValueError('offset must be a whole number from 0 to 240.')
    return number


def _plain_fragment(fragment):
    text = re.sub(r'<[^>]+>', ' ', fragment)
    return html.unescape(re.sub(r'\s+', ' ', text)).strip()


def _ddg_target(href):
    href = html.unescape(href).strip()
    if href.startswith('//'):
        href = 'https:' + href
    try:
        parts = urlsplit(href)
    except ValueError:
        return ''
    target = unquote(parse_qs(parts.query).get('uddg', [''])[0])
    if target.startswith('https://'):
        return target.split('#', 1)[0]
    host = parts.hostname or ''
    if href.startswith('https://') and host and not host.endswith('duckduckgo.com'):
        return href.split('#', 1)[0]
    return ''


def _parse_ddg(page):
    """Up to 24 results from a DuckDuckGo HTML page, in the page's order. None when the page is a bot check."""
    if not page or 'anomaly.js' in page or 'result__a' not in page:
        return None
    rows, seen = [], set()
    for match in _DDG_LINK.finditer(page):
        href = _DDG_HREF.search(match.group(0))
        end = page.find('</a>', match.end())
        if not href or end < 0:
            continue
        title = _plain_fragment(page[match.end():end])[:180]
        url = _ddg_target(href.group(1))
        snip = _DDG_SNIP.search(page[end:end + 1200])
        snippet = _plain_fragment(snip.group(1))[:240] if snip else ''
        if not url or not title:
            continue
        try:
            parts = urlsplit(url)
        except ValueError:
            continue
        key = ((parts.hostname or '').removeprefix('www.'), parts.path.rstrip('/'))
        if not key[0] or key in seen:
            continue
        seen.add(key)
        rows.append({'title': title, 'url': url, 'snippet': snippet})
        if len(rows) >= _RESULT_PAGE:
            break
    return rows


def _duckduckgo(query, offset):
    params = {'q': query}
    if offset:
        params['s'] = str(offset)
        params['dc'] = str(offset + 1)
    try:
        body, _media, _final = get_public_text('https://html.duckduckgo.com/html/?' + urlencode(params))
    except Refused as error:
        raise TurnedAway(HOUR) if error.status in (202, 403, 429) else error
    if 'anomaly.js' in body:
        raise TurnedAway(HOUR)              # it asks for proof of a human, so it is left alone for a while
    return _parse_ddg(body)


# ---- free search services --------------------------------------------------------------------------------------------
# Both offer their search to programs free and without a key, up to a limit they do not name. They get the search words and
# nothing else of the chat. Every result says where it came from ("via"): Parallel forbids training a model on its results
# and Exa's terms do not clearly allow it, so Manprot Lab leaves such chats out of its training (trainer/gather.py).
HOUR = 3600
RESULTS = 8
_resting = {}                               # source -> when it may be asked again


class TurnedAway(OSError):
    """A source that wants no more requests for some seconds."""

    def __init__(self, seconds):
        self.seconds = seconds
        super().__init__('This search service takes no more requests for now.')


def _ask(source, *arguments):
    """What a source finds. None when it has nothing, cannot be reached or wants to be left alone."""
    name = source.__name__
    if time.monotonic() < _resting.get(name, 0):
        return None
    try:
        return source(*arguments)
    except TurnedAway as error:
        wait = error.seconds
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ElementTree.ParseError, http.client.HTTPException):
        wait = 30
    _resting[name] = time.monotonic() + wait
    return None


def _service(host, tool, arguments):
    """The text with which a search service answers one call of its tool (MCP over HTTPS)."""
    connection = PublicHTTPS(host, timeout=8)
    try:
        connection.request('POST', '/mcp', json.dumps({'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call', 'params': {'name': tool, 'arguments': arguments}}).encode(),
                           {**HEADERS, 'Content-Type': 'application/json', 'Accept': 'application/json, text/event-stream'})
        response = connection.getresponse()
        body = response.read(MAX_BYTES).decode('utf-8', errors='replace')
    finally:
        connection.close()
    if response.status in (401, 402, 403, 429):
        after = response.getheader('Retry-After') or ''
        raise TurnedAway(min(HOUR, max(5, int(after))) if after.isdigit() else 600)
    if response.status != 200:
        raise Refused(response.status)
    if response.headers.get_content_type() == 'text/event-stream':
        body = next(line[5:] for line in [*body.splitlines(), 'data:{}'] if line.startswith('data:'))
    result = json.loads(body)['result']
    if result.get('isError'):
        raise ValueError('The search service failed.')
    return ''.join(part.get('text') or '' for part in result['content'])


def _passage(text, query, room):
    """The part of a found page that answers best, as one line: where most words of the question are, and figures."""
    text = re.sub(r'!?\[([^\]]*)\]\([^)\s]*\)', r'\1', html.unescape(text))
    pieces = []
    for line in text.split('\n'):
        line = ' '.join(re.sub(r'[*_`\\]+|^[\s#>|-]+|\|\s*(?:-+\s*\|\s*)+', ' ', line).split())
        if re.search(r'[^\W_]', line):
            pieces += re.split(r'(?<=[.!?])\s+(?=[A-ZÀ-Ž0-9])', line)
    words, best, passage = _words(query), -1.0, ''
    if not words:
        pieces = [' '.join(pieces)]              # no question: the page from its start
    strong = words - _GENERIC
    for start in range(min(len(pieces), 400)):
        shown, size = [], 0
        for piece in pieces[start:]:
            if size and size + len(piece) > room:
                break
            shown.append(piece)
            size += len(piece) + 1
        found = _words(' '.join(shown)[:room])
        score = len(strong & found) + .25 * len(words & found) + .5 * any(any(c.isdigit() for c in word) for word in found)
        if score > best:
            best, passage = score, ' '.join(shown)
    return passage if len(passage) <= room else passage[:room - 1].rsplit(' ', 1)[0] + '…'


def _found(items, query, room, via):
    """Rows of (title, url, date, text) as search results."""
    rows, seen = [], set()
    for title, url, date, text in items:
        url = re.sub(r'^http://', 'https://', url.strip()).split('#', 1)[0]
        key = re.sub(r'^https://(?:www\.)?|/$', '', url)
        title = ' '.join(html.unescape(title).split())[:140]
        if not title or key in seen or not url.startswith('https://') or len(url) > 600 or re.search(r'[\x00-\x20\\]', url):
            continue
        seen.add(key)
        date = date[:10] if re.match(r'\d{4}-\d\d-\d\d', date or '') else ''
        rows.append({'title': title, 'url': url, 'snippet': (date and date + ': ') + _passage(text, query, room), **({'via': via} if via else {})})
    return rows


def _month():
    return time.strftime('%Y-%m')


def _exa(query, page, room):
    """https://exa.ai/docs/get-started/exa-mcp.md: "No API key is needed to try search and fetch, at a free rate limit." """
    wanted = f'{query} (news article, {_month()})' if _words(query) & _NEWS else query
    text = _service('mcp.exa.ai', 'web_search_exa', {'query': wanted, 'objective': f'Pages that answer: {query}', 'numResults': RESULTS * (page + 1)})
    items = []
    for block in re.split(r'\n---\s*\n(?=\s*Title: )', text):
        head = re.match(r'\s*Title: (.*)\nURL: (\S+)\n(?:Published: (.*)\n)?(?:Author: .*\n)?(?:Highlights|Text)?:?()', block)
        if head:
            items.append((head[1], head[2], head[3], block[head.start(4):]))
    return _found(items[RESULTS * page:], query, room, 'exa.ai')


def _parallel(query, page, room):
    """https://docs.parallel.ai/search/search-mcp.md: "Calls without a key are free"."""
    if page:
        return None                         # it has one page
    found = json.loads(_service('mcp.parallel.ai', 'web_search', {'objective': query, 'search_queries': [query[:200]]}))
    return _found([(r.get('title') or '', r['url'], r.get('publish_date'), '\n'.join(r.get('excerpts') or [])) for r in found['results']][:RESULTS + 2],
                  query, room, 'parallel.ai')


# ---- the news --------------------------------------------------------------------------------------------------------
# "What happened in the world today" is no search: the front pages of news sites come first, and those hold no news to quote.
FEEDS = {'en': ('https://feeds.bbci.co.uk/news/world/rss.xml', 'https://www.france24.com/en/rss'),
         'pl': ('https://tvn24.pl/najnowsze.xml', 'https://www.polsatnews.pl/rss/wszystkie.xml'),
         'fr': ('https://www.francetvinfo.fr/titres.rss', 'https://www.france24.com/fr/rss')}
_NEWS = set('news headline headlines wiadomosci aktualnosci actualite actualites infos nouvelles'.split())
_ANY_NEWS = _NEWS | set('''happened happening happen happens breaking major biggest important top world worldwide global international events event
    lately currently week month day days past last this has have been going summary stories story latest key
    january february march april may june july august september october november december
    wydarzenia wydarzylo dzieje stalo swiat swiata swiecie kraju polska polsce polski ostatnio najwazniejsze tydzien tygodniu dzien dni sie
    monde evenements passe arrive france jour jours semaine recentes derniere dernieres'''.split())


def _headlines(query, lang, room):
    """The newest stories of two news sites, when a query asks for the news and names no subject. Otherwise None."""
    words = {word for word in _words(query) if not re.fullmatch(r'\d{1,2}|' + time.strftime('%Y'), word)}
    if not words - _GENERIC or words - _GENERIC - _ANY_NEWS or not words & (_NEWS | set('happened happening events wydarzylo dzieje stalo wydarzenia passe evenements'.split())):
        return None
    found = [stories for stories in (_ask(_feed, address, room) for address in FEEDS[lang]) if stories]
    return [row for pair in zip_longest(*found) for row in pair if row][:RESULTS + 2] or None


def _feed(address, room):
    text, _media, _final = get_public_text(address)
    if re.search(r'<!DOCTYPE|<!ENTITY', text, re.I):
        raise ValueError('Unexpected news feed format.')
    items = []
    for item in ElementTree.fromstring(text.encode()).findall('./channel/item'):
        try:
            at = parsedate_to_datetime(item.findtext('pubDate') or '').timestamp()
        except (ValueError, TypeError):
            continue
        if time.time() - at < 3 * 86400:
            items.append((item.findtext('title') or '', (item.findtext('link') or '').split('?', 1)[0], time.strftime('%Y-%m-%d', time.localtime(at)),
                          readable(item.findtext('description') or '')))
    return _found(items[:RESULTS], '', room, '')


def _language(query):
    if re.search(r'[ąćęłńóśźż]|\b(?:jest|pogoda|wyszukaj|wiadomości|dzisiaj|dziś|co|się|świat|polsce)\b', query, re.I):
        return 'pl'
    if re.search(r'[àâçèéêëîïôùûüœ]|\b(?:cherche|quand|quelle|monde|actualités?|infos)\b', query, re.I):
        return 'fr'
    return 'en'


def search(query, offset=0, room=240, most=None):
    """Results as a JSON list. room: characters of a page shown with its result. most: characters of the whole list."""
    rows = _search(query, offset, room)
    text = json.dumps(rows, ensure_ascii=False)
    while most and len(text) > most and len(rows) > 1:      # whole results, so that the list stays readable
        rows = rows[:-1]
        text = json.dumps(rows, ensure_ascii=False)
    return text


def _search(query, offset, room):
    if not isinstance(query, str) or not query.strip() or len(query) > 300:
        raise ValueError('Use a search query of 1–300 characters.')
    query = query.strip()
    offset = _page_offset(offset)
    lang = _language(query)
    explicit_hub = re.search(r'\bhugging\s*face\b', query, re.I)
    if explicit_hub and (results := _ask(_hub_search, query)):
        return results
    stripped = ' '.join(_keywords(query)) or query
    # Keep the location in the subject, e.g. Polish "w Krakowie" → "Kraków".
    if re.search(r'\bpogoda\b', query, re.I):
        city = re.sub(r'\bpogoda\b', '', stripped, flags=re.I).strip()
        city = re.sub(r'owie$', 'ów', city, flags=re.I)
        stripped = (city + ' pogoda').strip()
    if not offset and (results := _headlines(query, lang, room)):
        return results
    # Quotes ask for these exact words. A model puts them around words it made up, so a search without them comes next.
    loose = ' '.join(query.replace('"', ' ').replace('“', ' ').replace('”', ' ').split()) or query
    for attempt in dict.fromkeys((query, loose, stripped)):
        if results := _ask(_duckduckgo, attempt, offset):
            return results
    page = max(1, offset // _RESULT_PAGE) if offset else 0
    for source in (_exa, _parallel):
        if results := _ask(source, loose, page, room):
            return results
    if offset:
        return []
    # An encyclopaedia cannot verify a live forecast, outage or market quote.
    if _words(query) & {'weather', 'pogoda', 'meteo', 'outage', 'forecast', 'kurs', 'ticker'}:
        return []
    if not explicit_hub and (results := _ask(_hub_search, query, True)):
        return results
    # A name with Polish or French letters is often part of an English question ("Kraków population"),
    # so the English encyclopaedia is asked when the first one has nothing that matches.
    failed = 0
    for lang in (languages := list(dict.fromkeys((lang, 'en')))):
        try:
            if results := _wikipedia(lang, stripped, query):
                return results
        except (OSError, ValueError, http.client.HTTPException):
            failed += 1
    if failed == len(languages):
        raise OSError('No search service can be reached right now. Try once more, or answer from what you know and say that you could not check it.')
    return []


def _wikipedia(lang, words, query):
    base = f'https://{lang}.wikipedia.org'
    text, _, _ = get_public_text(base + '/w/rest.php/v1/search/page?' + urlencode({'q': words, 'limit': _RESULT_PAGE}))
    data = json.loads(text)
    if not isinstance(data, dict) or not isinstance(data.get('pages'), list):
        raise ValueError('Unexpected search response.')
    return _rank(query, [{'title': item['title'], 'url': base + '/wiki/' + quote(item['key']),
                          'snippet': readable(item.get('excerpt') or '')} for item in data['pages']
                         if isinstance(item, dict) and all(isinstance(item.get(k), str) for k in ('title', 'key'))])


PAGE_CHARS = 14000  # for a connected provider's model
GUEST_PAGE_CHARS = 6000     # for another model that answers as MP-02 in Manprot Lab: two such pages and a search still fit a training example
# MP-02 answers from a short excerpt and loses the facts in a long one. Measured on 40,801 with a share-price page:
# right in 5 of 5 replies at 1,500 characters, 4 of 5 at 2,500, 0 to 1 of 5 at 3,500 and beyond (it made a price up).
LOCAL_PAGE_CHARS = 1600


def _without_lists(lines, terms):
    """Drop runs of six or more short lines with no figures or sentence ends: menus, tag clouds, language lists.
    One nav label that happens to contain a query word ("Install Steam") does not keep the rest of the menu."""
    out, run = [], []

    def close():
        hits = sum(bool(terms & _words(line)) for line in run)
        if len(run) < 6 or hits * 2 >= len(run):
            out.extend(run)
        run.clear()

    for line in lines:
        if len(line) <= 28 and not re.search(r'\d|[.:?!]$', line):
            run.append(line)
        else:
            close()
            out.append(line)
    close()
    return out


def excerpt(lines, focus, limit):
    """The page cut to `limit` characters. Normally that is the top of the page. When words of `focus` (the user's
    question and search query) appear only further down, part of the room goes to the lines that have them."""
    if sum(len(line) + 1 for line in lines) <= limit:
        return '\n'.join(lines)
    terms = _words(focus) - _GENERIC
    lines = _without_lists(lines, terms)
    chosen, used = set(), 0

    def take(index, room=limit):
        nonlocal used
        if 0 <= index < len(lines) and index not in chosen and used + len(lines[index]) + 1 <= room:
            chosen.add(index)
            used += len(lines[index]) + 1
            return True
        return index in chosen

    def read_on(room):
        for index in range(len(lines)):
            if not take(index, room):
                break

    read_on(limit)
    missing = terms - set().union(*(_words(lines[index]) for index in chosen)) if chosen else terms
    found = [(len(missing & _words(line)), index) for index, line in enumerate(lines)] if missing else []
    found = sorted((-hits, index) for hits, index in found if hits and index not in chosen)
    if found:
        chosen, used = set(), 0
        read_on(limit * 3 // 5)                     # a shorter top, then the lines with the words the top lacks
        for _, index in found:
            if used >= limit - 40:
                break
            if index not in chosen and take(index):
                take(index + 1)
                take(index - 1)
        read_on(limit)
    out, previous = [], -1
    for index in sorted(chosen):
        if index != previous + 1:
            out.append('…')
        out.append(lines[index])
        previous = index
    if previous != len(lines) - 1:
        out.append('…')
    return '\n'.join(out)


def read_page(url, focus='', limit=None):
    """The page as the model should see it, plus same-site links taken from its source."""
    text, media, final_url = get_public_text(url)
    html_page = media in ('text/html', 'application/xhtml+xml')
    anchors = same_site_anchors(text, final_url, 200) if html_page else []
    links = [url for url, _text in anchors[:12]]
    head = source_lines(text) if html_page else ''
    if html_page:
        lines = page_lines(text)
        profile = re.fullmatch(r'https://huggingface\.co/([\w-][\w.-]*)/?', final_url)
        if profile and (card := _org_card(lines)):
            lines = [profile[1] + ' on Hugging Face', *card]
    else:
        lines = _lines([text])
    if not lines:
        raise ValueError('The page returned no readable text. Open another result.')
    cap = limit or PAGE_CHARS
    block = _link_block(anchors, focus, 1100 if cap > 4000 else 420)
    if block:
        cap = max(400, cap - len(block) - 2)
    parts = [f'Source: {final_url[:280]}']
    if head:
        parts.append(head)
    parts.append(excerpt(lines, focus, cap))
    if block:
        parts.append(block)
    return '\n\n'.join(parts), links


def _link_block(anchors, focus, room=420):
    """A short list of the page's own links, so the model can open the one that has the fact."""
    if not anchors:
        return ''
    terms = _words(focus) - _GENERIC
    ranked = []
    for url, text in anchors:
        path = urlsplit(url).path
        score = len(terms & (_words(path) | _words(text)))
        if _FOLLOW.search(path) or _FOLLOW.search(text):
            score += 3
        ranked.append((score, url, text))
    ranked.sort(key=lambda row: row[0], reverse=True)
    useful = [row for row in ranked if row[0] > 0] or ranked[:4]
    lines, used = ['Links:'], len('Links:')
    for _score, url, text in useful[:8]:
        label = text.strip() or urlsplit(url).path.rstrip('/').rsplit('/', 1)[-1] or url
        line = f'- {label[:80]} — {url}'
        if used + 1 + len(line) > room:
            break
        lines.append(line)
        used += 1 + len(line)
    return '\n'.join(lines) if len(lines) > 1 else ''


def fetch(url, focus='', limit=None):
    if isinstance(url, str):
        url = re.sub(r'^(?:http://|(?=[\w-]+(?:\.[\w-]+)+(?:/|$)))', 'https://', url.strip().strip('<>'))
    shown, _links = read_page(url, focus, limit)
    return shown
