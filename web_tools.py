"""Read-only public web access for the Manprot Harness."""

import html.parser
import http.client
import ipaddress
import json
import re
import socket
import time
import unicodedata
from urllib.parse import quote, unquote, urlencode, urljoin, urlsplit
from xml.etree import ElementTree


MAX_BYTES = 512 * 1024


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
            connection.request('GET', path, headers={'User-Agent': 'Manprot-Harness/1.0', 'Accept-Encoding': 'identity'})
            response = connection.getresponse()
            if response.status in (301, 302, 303, 307, 308) and response.getheader('Location'):
                url = urljoin(url, response.getheader('Location'))
                continue
            if response.status != 200:
                raise OSError(f'Web server returned HTTP {response.status}.')
            media = response.headers.get_content_type()
            if media not in ('text/html', 'text/plain', 'text/xml', 'application/xml', 'application/rss+xml', 'application/json', 'application/xhtml+xml'):
                raise ValueError('This URL did not return a readable document.')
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
    online search internet about to tall high long jest co czy jaka jaki jak w z do na dla ile dzis dzisiaj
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
    """Keep useful HTTPS links, with whole query terms in title/URL ranking highest."""
    words = _words(query)
    terms = words - _GENERIC or words
    subject = terms - {'forecast', 'weather', 'pogoda', 'prognoza', 'news', 'meteo', 'temperatura'}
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
        matched = terms & (main | _words(snippet))
        if (not matched or len(matched) < min(2, len(terms)) or len(matched) * 2 < len(terms)
                or (subject and not subject & main)):
            continue
        seen.add(key)
        score = 2 * len(matched) + len(terms & main) + 0.25 * len((words - terms) & main)
        if _words(title) == terms:
            score += 1
        matches.append((score, dict(title=title, url=url, snippet=snippet)))
    matches.sort(key=lambda pair: pair[0], reverse=True)
    return [row for _, row in matches[:5]]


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


def _hub_search(query, *, fallback=False):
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


def search(query):
    if not isinstance(query, str) or not query.strip() or len(query) > 300:
        raise ValueError('Use a search query of 1–300 characters.')
    query = query.strip()
    explicit_hub = re.search(r'\bhugging\s*face\b', query, re.I)
    if explicit_hub:
        try:
            results = _hub_search(query)
            if results:
                return json.dumps(results, ensure_ascii=False)
        except (OSError, ValueError, http.client.HTTPException):
            pass
    stripped = ' '.join(_keywords(query)) or query
    # Keep the location in the subject, e.g. Polish "w Krakowie" → "Kraków".
    if re.search(r'\bpogoda\b', query, re.I):
        city = re.sub(r'\bpogoda\b', '', stripped, flags=re.I).strip()
        city = re.sub(r'owie$', 'ów', city, flags=re.I)
        stripped = (city + ' pogoda').strip()
    for attempt in dict.fromkeys((query, stripped)):
        try:
            rss, _, _ = get_public_text('https://www.bing.com/search?' + urlencode({'q': attempt, 'format': 'rss'}))
            if re.search(r'<!DOCTYPE|<!ENTITY', rss, re.I):
                raise ValueError('Unexpected search feed format.')
            feed = ElementTree.fromstring(rss)
            results = [{'title': readable(item.findtext('title') or ''), 'url': item.findtext('link') or '',
                        'snippet': readable(item.findtext('description') or '')}
                       for item in feed.findall('./channel/item')[:20]]
            results = _rank(attempt, results)
            if results:
                return json.dumps(results, ensure_ascii=False)
        except (OSError, ValueError, ElementTree.ParseError, http.client.HTTPException):
            break
    # An encyclopaedia cannot verify a live forecast, outage or market quote.
    if _words(query) & {'weather', 'pogoda', 'meteo', 'outage', 'forecast', 'kurs', 'ticker'}:
        return '[]'
    if not explicit_hub:
        try:
            results = _hub_search(query, fallback=True)
            if results:
                return json.dumps(results, ensure_ascii=False)
        except (OSError, ValueError, http.client.HTTPException):
            pass
    lang = 'en'
    if re.search(r'[ąćęłńóśźż]|\b(?:jest|pogoda|wyszukaj)\b', query, re.I):
        lang = 'pl'
    elif re.search(r'[àâçèéêëîïôùûüœ]|\b(?:cherche|quand|quelle)\b', query, re.I):
        lang = 'fr'
    # A name with Polish or French letters is often part of an English question ("Kraków population"),
    # so the English encyclopaedia is asked when the first one has nothing that matches.
    for lang in dict.fromkeys((lang, 'en')):
        base = f'https://{lang}.wikipedia.org'
        text, _, _ = get_public_text(base + '/w/rest.php/v1/search/page?' + urlencode({'q': stripped, 'limit': 8}))
        data = json.loads(text)
        if not isinstance(data, dict) or not isinstance(data.get('pages'), list):
            raise ValueError('Unexpected search response.')
        results = _rank(query, [{'title': item['title'], 'url': base + '/wiki/' + quote(item['key']),
                                 'snippet': readable(item.get('excerpt') or '')} for item in data['pages']
                                if isinstance(item, dict) and all(isinstance(item.get(k), str) for k in ('title', 'key'))])
        if results:
            return json.dumps(results, ensure_ascii=False)
    return '[]'


PAGE_CHARS = 14000  # for a connected provider's model
# MP-02 answers from a short excerpt and loses the facts in a long one. Measured on 40,801 with a share-price page:
# right in 5 of 5 replies at 1,500 characters, 4 of 5 at 2,500, 0 to 1 of 5 at 3,500 and beyond (it made a price up).
LOCAL_PAGE_CHARS = 1600


def _without_lists(lines, terms):
    """Drop runs of six or more short lines with no figures or sentence ends: menus, tag clouds, language lists.
    A run that mentions the question's words is kept."""
    out, run = [], []

    def close():
        if len(run) < 6 or any(terms & _words(line) for line in run):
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


def fetch(url, focus='', limit=None):
    text, media, final_url = get_public_text(url)
    if media in ('text/html', 'application/xhtml+xml'):
        lines = page_lines(text)
        profile = re.fullmatch(r'https://huggingface\.co/([\w-][\w.-]*)/?', final_url)
        if profile and (card := _org_card(lines)):
            lines = [profile[1] + ' on Hugging Face', *card]
    else:
        lines = _lines([text])
    if not lines:
        raise ValueError('The page returned no readable text.')
    return f'Source: {final_url[:280]}\n\n{excerpt(lines, focus, limit or PAGE_CHARS)}'
