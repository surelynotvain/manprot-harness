"""One turn of a conversation: the model's reply, the tools it calls, and the routes the harness takes for it."""

from __future__ import annotations

from collections import Counter
import json
import re
import uuid

from rl.tools import TOOL_SPEC_TEXT

from agent import STEPS, Plan, agent_turn
import calculator
from drafting import watch
from html_pages import check_page, inline_document, page_contents, requested_path
import library
from providers import HarnessError, IncompleteGeneration
import web_tools


SYSTEM = (
    f'You are MP-02, made by Manprot.\n\n{TOOL_SPEC_TEXT}\n'
    '- calculator(expression: str): Work out arithmetic exactly, one step at a time in the order of operations.\n\n'
    'For arithmetic, use calculator and walk the user through its steps. '
    'For workspace work, use relative file paths, inspect relevant files, write or edit the requested code, then run a check. '
    'Report the filenames and results you actually used. '
    'For current information, call web_search, then choose which results to web_fetch. '
    'Search lists up to 24 titles, URLs and snippets. To see the next 24, call web_search again with the same '
    'query and offset 24, then 48, and so on. Fetch the result whose title matches the question, not every result. '
    'A fetched page ends with Links from that page; open a link when the page itself does not contain the fact. '
    'If the pages you opened do not contain the fact, say so. '
    'Do not state a version, date, name or spec that is not written in them. '
    'Ordinary conversation and stable facts can be answered directly.'
)


# A message about files or commands. It keeps its tools, and if the model gets stuck the turn says so: an answer
# written without tools could claim work that was never done.
WORKSPACE = re.compile(
    r'\b(?:files?|filenames?|folders?|director(?:y|ies)|workspace|sandbox|projects?|repo(?:sitory)?|scripts?|programs?|'
    r'tests?|run|execute|compile|save|delete|remove|rename|install|ls|'
    r'knowledge|skills?|utilities|calculator|tools?|soul|'
    r'plik\w*|folder\w*|katalog\w*|skrypt\w*|program\w*|uruchom|zapisz|usu[nń]|otw[oó]rz|'
    r'fichiers?|dossiers?|programmes?|ex[eé]cute[rz]?|enregistre[rz]?|supprime[rz]?|ouvre)\b'
    r'|\w\.(?:md|txt|py|js|c|h|html?|css|json|csv|sh)\b', re.I)
CODE = re.compile(r'\b(?:html5?|css|svg|sql|regex|javascript|typescript|python|java|rust|bash|function|snippet)\b|c\+\+', re.I)


class EpisodeIncomplete(HarnessError):
    """The model stopped before it finished the workspace task."""


def begin(backend, sandbox, messages):
    """What the web tools need to know about this turn: the question, and how much of a page the model can read."""
    request = next((m['content'] for m in reversed(messages) if m['role'] == 'user'), '')
    sandbox.request, sandbox.query = (request if isinstance(request, str) else ''), ''
    sandbox.page_chars = getattr(backend, 'page_chars', None) or (
        web_tools.LOCAL_PAGE_CHARS if backend.provider == 'local' else web_tools.PAGE_CHARS)


def turn(backend, sandbox, messages, effort, budget, max_turns, emit, *, stop_repeats=False):
    """The model answers, using tools until it needs none. In a chat (stop_repeats) a connected model that gets stuck is
    asked for its answer; local MP-02 and training runs end with EpisodeIncomplete instead."""
    begin(backend, sandbox, messages)
    usage = Counter()
    seen, repeats = set(), 0
    guest = stop_repeats and backend.provider != 'local'
    for _ in range(max_turns):
        reply = backend.complete(messages, effort, budget, emit)
        emit('end', '')
        usage.update(reply.usage)
        assistant = {'role': 'assistant', 'content': reply.content,
                     'effort': effort if reply.reasoning else 'off', 'reasoning': reply.reasoning}
        if reply.reasoning_details:
            assistant['reasoning_details'] = reply.reasoning_details
        if not reply.calls:
            if not reply.content:
                if guest:
                    break                           # it only thought, or stopped after a tool result
                raise EpisodeIncomplete('The model returned no final answer.')
            messages.append(assistant)
            if reply.finish_reason == 'length':
                emit('status', 'Generation stopped at the token cap. Use /tokens unlimited to clear it.')
            elif reply.finish_reason == 'context':
                emit('status', 'Generation reached the model context limit.')
            return reply.content, dict(usage)
        if (getattr(sandbox, 'web_off', False) and backend.provider == 'local'
                and any(call['name'] in ('web_search', 'web_fetch') for call in reply.calls)):
            # Web access is switched off. After a search that returns nothing MP-02 says "I could not find that",
            # even about things it knows, or repeats the call; and it reaches for the web even when no tool
            # instructions are given. So it writes this reply again with tool calls ruled out, and that answer is used.
            emit('status', 'Web search is off, so this is answered from what the model knows.')
            plain = backend.complete(messages, effort, budget, emit, tools=False)
            emit('end', '')
            usage.update(plain.usage)
            if plain.content.strip() and not plain.calls:
                messages.append({'role': 'assistant', 'content': plain.content,
                                 'effort': effort if plain.reasoning else 'off', 'reasoning': plain.reasoning})
                return plain.content, dict(usage)
        calls = [{'id': call.get('id') or f'call_{uuid.uuid4().hex}',
                  'name': call['name'], 'arguments': call['arguments']} for call in reply.calls]
        assistant['tool_calls'] = calls
        messages.append(assistant)
        for call in calls:
            emit('tool', f"{call['name']} {json.dumps(call['arguments'], ensure_ascii=False)}")
            signature = (call['name'], json.dumps(call['arguments'], sort_keys=True))
            if stop_repeats and signature in seen:
                # Interactive chat only: don't rerun an identical call; stop if the model keeps repeating it.
                repeats += 1
                if not guest:
                    effort = 'off'                  # thinking about it again is how MP-02 gets back to the same call
                if repeats >= 2 and not guest:
                    raise EpisodeIncomplete('MP-02 kept repeating the same tool call, so the turn was stopped.')
                ok, result = False, ('This exact call already ran in this turn and its result is above. '
                                     'Answer from that result or try something different.')
            else:
                seen.add(signature)
                ok, result = sandbox.execute(call['name'], call['arguments'])
                if ok:                              # the files may be different now, so these calls are no repeats
                    seen = {key for key in seen if key[0] not in AGAIN.get(call['name'], ())}
            emit('observation', ('OK ' if ok else 'Error ') + result)
            messages.append({'role': 'tool', 'content': result, 'tool_call_id': call['id']})
        if guest and repeats >= 2:
            break
    if guest:
        return answer_now(backend, messages, effort, budget, emit, usage)
    raise EpisodeIncomplete('The model reached the tool-turn limit before giving a final answer.')


# What may be called again in the same words after each tool. A command does not free other commands: a model that goes
# back and forth between two of them would never be stopped.
AGAIN = {'write_file': ('list_dir', 'read_file', 'run_shell'), 'edit_file': ('list_dir', 'read_file', 'run_shell'), 'run_shell': ('list_dir', 'read_file')}


# Sent once when a model still writes nothing. It is not part of the chat or of what is recorded.
# A small model that has made many calls goes on writing calls, even without tools, so it gets the results as plain notes.
ANSWER_NOW = ('Do not use any more tools. Answer my question now, in the language I asked it in, from what you have found so far. '
              'Say plainly what you could not find out.')


def as_notes(messages, most=9000, each=1500):
    """The chat up to the last question, with what the tools have found since then written into it, newest last."""
    asked = max(i for i, m in enumerate(messages) if m['role'] == 'user')
    notes, room = [], most
    for m in reversed(messages[asked + 1:]):
        text = (m.get('content') or '').strip()[:each]
        if m['role'] == 'tool' and text and text not in notes and room > 0:
            notes.append(text)
            room -= len(text)
    found = ['What you have found so far:', *reversed(notes)] if notes else []
    return [*messages[:asked], {**messages[asked], 'content': '\n\n'.join([messages[asked]['content'], *found, ANSWER_NOW])}]


def answer_now(backend, messages, effort, budget, emit, usage):
    """The closing answer of a connected model that repeats itself, used all its steps or stopped without one."""
    emit('status', 'The model was asked for its answer.')
    for how, asked in ((effort, messages), ('off', as_notes(messages))):
        reply = backend.complete(asked, how, budget, emit, tools=False)
        emit('end', '')
        usage.update(reply.usage)
        if reply.content.strip():
            messages.append({'role': 'assistant', 'content': reply.content, 'effort': how if reply.reasoning else 'off',
                             'reasoning': reply.reasoning})
            return reply.content, dict(usage)
    raise EpisodeIncomplete('The model returned no final answer.')


def found_here(messages):
    """What the tools of this turn returned, without the calls that failed: pages that were opened before lists of results."""
    pages, lists, names = [], [], {}
    for m in messages:
        names.update({call['id']: call['name'] for call in m.get('tool_calls') or ()})
        text, name = m['content'] if m['role'] == 'tool' else '', names.get(m.get('tool_call_id'))
        if name == 'web_fetch' and text.startswith('Source: '):
            pages.append(text)
        elif name == 'web_search' and text.startswith('[{'):
            lists.append(text)
    return [*dict.fromkeys(pages), *dict.fromkeys(lists)]


def from_found(messages, found, most=9000):
    """The chat up to the question, with what was found written above it: MP-02 answers from a passage in the question far
    more often than from a tool result."""
    asked = max(i for i, m in enumerate(messages) if m['role'] == 'user')
    text, room = [], most
    for part in found:
        if room > 200:
            text.append(part[:room])
            room -= len(part)
    return [*messages[:asked], {**messages[asked], 'content': '\n\n'.join([*text, messages[asked]['content']])}]


# Words of a follow-up that are about the conversation itself, or too common to search for.
TALK = set("""explain summarize summarise summary short shorter longer simple simpler simply detail details translate rewrite repeat
    mean means meaning example examples sure really right wrong correct true source sources word words sentence table bullet
    say said tell told think know understand give show make write more less else other another also too again just only then than
    both any some all each about into over out they them their theirs its these those that there here this you your mine our his her him she
    not can could would should will did does has have had was were been being are got get much many very who whose
    look looks looking like good better best bad worse worst nice great cool thanks thank okay yes yeah well thing things way
    french english polish""".split())
ASKS = re.compile(r"\?\W*$|^\W*(?:and |so |ok |but )?(?:what|when|where|which|who|whose|how|why|is|are|do|does|did|can|has|have|was|were)\b", re.I)
POINTS = re.compile(r"\b(?:it|its|they|their|them|this|that|these|those|he|she|his|her)\b", re.I)
NAME = re.compile(r'\b(?:[A-Z][\w-]*|\d+(?:\.\d+)+)(?: (?:[A-Z][\w-]*|\d[\w.-]*\w|\d))*')


def _mentions(text, word):
    """Whether a text has this word, in any of its forms: release, released, releases."""
    return any(found.startswith(word[:max(4, len(word) - 3)]) for found in web_tools._words(text))


def asks_more(sandbox, messages):
    """(query, new words, subject) for a follow-up that asks about the same subject for something nothing in this chat
    has an answer to, when the earlier answer came from the web. MP-02 then tells its last answer again (asked for
    benchmarks, it repeated the release dates), so the harness looks it up. None for any other message."""
    *before, last = messages
    request = last['content']
    if (getattr(sandbox, 'web_off', False) or len(request) > 300 or not ASKS.search(request.strip())
            or WORKSPACE.search(request) or CODE.search(request)
            or not any('https://' in m['content'] if m['role'] == 'assistant' and not m.get('tool_calls') else
                       any(call['name'] in ('web_search', 'web_fetch') for call in m.get('tool_calls') or ()) for m in before)):
        return None
    known = ' '.join(m['content'] for m in before if m['role'] != 'system')
    words = [w for w in web_tools._keywords(request) if len(w) > 1 and w.casefold() not in TALK and not POINTS.fullmatch(w)]
    new = [w for w in words if len(w) > 2 and not w[0].isdigit() and not _mentions(known, w.casefold())]
    if not new:
        return None
    if len(new) < len(words):
        return ' '.join(words), new, ''
    if not POINTS.search(request):
        return None                                 # another subject
    for m in reversed(before):
        if m['role'] == 'assistant' and not m.get('tool_calls'):
            for name in NAME.findall(re.sub(r'\]\([^)]*\)|[*_`#]', '', m['content'])):
                if web_tools._words(name) - web_tools._GENERIC - TALK:
                    return ' '.join([name, *words]), new, name
    return None


def look_up(backend, sandbox, messages, budget, emit, query, new, subject):
    """Answer a follow-up from a search made for it. The harness writes the search from the question and opens the first
    page that has what was asked for; MP-02 gets that text with the question, without the answer it would repeat."""
    request = messages[-1]['content']
    earlier = messages[:1] if messages[0]['role'] == 'system' else []
    begin(backend, sandbox, messages)
    ok, seen = use_tool(sandbox, messages, emit, 'web_search', {'query': query})
    try:
        rows = json.JSONDecoder().raw_decode(seen)[0] if ok else []
    except ValueError:
        rows = []
    has = lambda text: any(_mentions(text, word.casefold()) for word in new)
    rows = [row for row in rows if isinstance(row, dict) and has(f"{row.get('title', '')} {row.get('snippet', '')}")]
    page = ''
    for row in rows[:3]:
        ok, text = use_tool(sandbox, messages, emit, 'web_fetch', {'url': row['url']})
        if ok and has(text):
            page = text
            break
    if not rows:
        return None
    short = '\n'.join(f"- {row['title']}: {row['snippet']} ({row['url']})" for row in rows[:4])
    about = f' (about {subject})' if subject else ''
    reply = backend.complete([*earlier, {'role': 'user', 'content': '\n\n'.join(filter(None, [page, short, request + about]))}],
                             'off', budget, emit, tools=False)
    emit('end', '')
    if not reply.content.strip():
        return None
    messages.append({'role': 'assistant', 'content': reply.content, 'effort': 'off', 'reasoning': ''})
    return reply.content, dict(reply.usage)


def needs_tools(sandbox, messages, request):
    """Whether a Chat message to MP-02 could use a tool: it is about files, there are files, or it may need the web."""
    plan = Plan(request, sandbox.root)
    if (plan.create or plan.present or WORKSPACE.search(request) or any(sandbox.root.iterdir())
            or any(m.get('tool_calls') for m in messages)):
        return True
    return not (getattr(sandbox, 'web_off', False) or CODE.search(request))


def chat_turn(backend, sandbox, messages, effort, budget, max_turns, emit):
    """A Chat reply. Offered tools it has no use for, MP-02 calls them anyway: it invents one for a chemistry question, or
    builds a website for a request to write one table. So it only gets them when they could help, and if it still gets
    stuck on something that is not about files, it answers once more without them, from what they found if there is any."""
    request, start, asked = messages[-1]['content'], len(messages), [*messages]
    local = backend.provider == 'local' and isinstance(request, str)
    plain = local and not needs_tools(sandbox, messages, request)
    if not plain:
        more = asks_more(sandbox, messages) if local else None
        try:
            return (more and look_up(backend, sandbox, messages, budget, emit, *more)
                    or turn(backend, sandbox, messages, effort, budget, max_turns, emit, stop_repeats=True))
        except (EpisodeIncomplete, IncompleteGeneration) as error:
            found = found_here(messages[start:]) if local else []
            if not found and not isinstance(error, EpisodeIncomplete):
                raise
            plan = Plan(request, sandbox.root) if local else None
            if not local or plan.create or plan.present or WORKSPACE.search(request):
                raise
        if found:
            emit('status', 'MP-02 got stuck, so it was asked to answer from what it had found.')
            asked = from_found(messages[:start], found)
        else:
            emit('status', 'The tools did not help here, so this is answered without them.')
    reply = backend.complete(asked, effort if plain else 'off', budget, emit, tools=False)
    emit('end', '')
    if reply.calls or not reply.content.strip():
        raise EpisodeIncomplete('The model returned no final answer.')
    messages.append({'role': 'assistant', 'content': reply.content, 'effort': effort if reply.reasoning else 'off',
                     'reasoning': reply.reasoning})
    if reply.finish_reason == 'length':
        emit('status', 'Generation stopped at the token cap. Use /tokens unlimited to clear it.')
    elif reply.finish_reason == 'context':
        emit('status', 'Generation reached the model context limit.')
    return reply.content, dict(reply.usage)


def use_tool(sandbox, messages, emit, name, arguments):
    """A tool call the harness makes for the model, shown and saved like one of its own."""
    call = {'id': f'call_{uuid.uuid4().hex}', 'name': name, 'arguments': arguments}
    emit('tool', f'{name} {json.dumps(arguments, ensure_ascii=False)}')
    ok, result = sandbox.execute(name, arguments)
    emit('observation', ('OK ' if ok else 'Error ') + result)
    messages.append({'role': 'assistant', 'content': '', 'effort': 'off', 'reasoning': '', 'tool_calls': [call]})
    messages.append({'role': 'tool', 'content': result, 'tool_call_id': call['id']})
    return ok, result


def say(messages, emit, text):
    """A reply the harness writes from facts it has."""
    emit('reply', text)
    emit('end', '')
    messages.append({'role': 'assistant', 'content': text, 'effort': 'off', 'reasoning': ''})
    return text


def interactive_turn(backend, sandbox, messages, effort, budget, max_turns, emit, *, check_cancel=lambda: None):
    user = messages[-1]
    original = user['content']
    name = requested_path(original) if backend.provider == 'local' else None
    if name is None:
        expression = calculator.find_expression(original) if backend.provider == 'local' else None
        if expression:
            # MP-02 was not trained on the calculator: for a message that is a calculation, the harness makes the
            # call itself, and the model explains the worked steps.
            ok, result = use_tool(sandbox, messages, emit, 'calculator', {'expression': expression})
            if ok:
                # Asked to retell the steps, MP-02 skips or garbles them (once it wrote 15% of 80 = 6400), so the
                # reply is written from the calculator's own steps. Saved chats keep it as a worked example.
                reply = calculator.explain(expression, calculator.language(original))
                return say(messages, emit, reply), {}
        plan = Plan(original, sandbox.root) if sandbox.verify_writes else None
        if backend.provider == 'local' and sandbox.library and not (plan and (plan.create or plan.present)):
            folder = library.listing(original)
            if folder:
                # Asked what it has, MP-02 makes something up, so this reply comes from the folder itself.
                _, seen = use_tool(sandbox, messages, emit, 'list_dir', {'path': folder})
                return say(messages, emit, library.describe(folder, seen)), {}
            passage = library.find(original)
            if passage:
                path, first, last = passage
                ok, seen = use_tool(sandbox, messages, emit, 'read_file', {'path': path, 'start_line': first, 'end_line': last})
                if ok:
                    # MP-02 answers from a passage in the question far more often than from a tool result.
                    text = re.sub(r'^\d+: ?', '', seen, flags=re.M)
                    asked = [*messages[:-3], {'role': 'user', 'content': f'{text}\n\n{original}'}]
                    reply = backend.complete(asked, 'off', budget, emit, tools=False)
                    emit('end', '')
                    if reply.content.strip():
                        messages.append({'role': 'assistant', 'content': reply.content, 'effort': 'off', 'reasoning': ''})
                        return reply.content, dict(reply.usage)
        if sandbox.verify_writes:
            return agent_turn(backend, sandbox, messages, effort, budget, emit, steps=max(max_turns, STEPS))
        return chat_turn(backend, sandbox, messages, effort, budget, max_turns, emit)
    try:
        path = sandbox._safe_path(name)
    except ValueError as error:
        raise HarnessError(str(error)) from None
    existing = page_contents(path)
    had_file = path.exists()
    repair_css = not any(term in original.casefold() for term in ('.css', 'separate stylesheet', 'external stylesheet'))
    start = len(messages)
    usage = Counter()

    show = watch(emit, name, only_html=True)

    def emit_progress(kind, value):
        # Tool activity and thinking are shown as they are, and the page as a draft until it has been checked.
        check_cancel()
        if kind == 'reply':
            show(kind, value)
        elif kind not in ('status', 'promote'):
            emit(kind, value)

    user['content'] += (
        f'\n\nSave a short, complete HTML document as {name} via write_file, '
        'or return the entire document from <!doctype html> through </html>. '
        'Embed the CSS and JavaScript unless separate files were requested. '
        'For a factual page, use details supplied in the conversation or verified with web tools.'
    )
    try:
        emit('status', f'Generating {name}…')
        try:
            answer, counts = turn(backend, sandbox, messages, effort, budget, max_turns, emit_progress,
                                  stop_repeats=True)
            usage.update(counts)
        except (EpisodeIncomplete, IncompleteGeneration):
            answer = ''

        check_cancel()
        try:
            saved = page_contents(sandbox._safe_path(name))
        except ValueError as error:
            raise HarnessError(str(error)) from None
        if had_file and saved == existing:
            raise EpisodeIncomplete(f'No updated page was saved. {name} already exists.')
        page = saved if saved != existing else inline_document(answer)
        checked, problem = check_page(sandbox, name, page, repair_css=repair_css)
        if problem:
            if len(messages) > start and messages[-1]['role'] == 'assistant':
                messages.pop()
            emit('status', f'{problem} Retrying as a complete HTML document.')
            user['content'] += (
                '\nReturn only a complete HTML document with a title and body. '
                'Use inline styling and avoid links to missing local files.'
            )
            show = watch(emit, name, only_html=True)
            retry = backend.complete(messages, 'off', budget, emit_progress, html=True, tools=False)
            check_cancel()
            usage.update(retry.usage)
            page = inline_document(retry.content)
            checked, problem = check_page(sandbox, name, page, repair_css=repair_css)
            if problem:
                suffix = ' Use /tokens unlimited to clear the generation cap.' if retry.finish_reason == 'length' else ''
                raise EpisodeIncomplete(f'No complete page saved. {problem}{suffix}')
        if checked != saved:
            check_cancel()
            ok, outcome = sandbox.execute('write_file', {'path': name, 'content': checked})
            if not ok:
                raise EpisodeIncomplete(f'Could not save {name}. {outcome}')
        if checked != page:
            emit('status', 'Added inline styles for a missing stylesheet.')
    finally:
        user['content'] = original

    result = f'Saved {name}. HTML structure and local assets checked.'
    if len(messages) > start and messages[-1]['role'] == 'assistant':
        messages[-1]['content'] = result
    else:
        messages.append({'role': 'assistant', 'content': result})
    emit('reply', result)
    emit('end', '')
    return result, dict(usage)
