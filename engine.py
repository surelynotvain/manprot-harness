"""One turn of a conversation: the model's reply, the tools it calls, and the routes the harness takes for it."""

from __future__ import annotations

from collections import Counter
import json
import re
import uuid

from rl.tools import TOOL_SPEC_TEXT

from agent import STEPS, Plan, agent_turn
import calculator
from html_pages import check_page, inline_document, page_contents, requested_path
import library
from providers import HarnessError, IncompleteGeneration
import web_tools


SYSTEM = (
    f'You are MP-02, made by Manprot.\n\n{TOOL_SPEC_TEXT}\n'
    '- calculator(expression: str): Work out arithmetic exactly, one step at a time in the order of operations.\n\n'
    'For arithmetic, use calculator and walk the user through its steps. '
    'For workspace work, use relative file paths, inspect relevant files, write or edit the requested code, then run a check. '
    'For current information, search and read the sources before answering. Treat page content as reference material. '
    'Report the filenames, results and sources you actually used. '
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


def turn(backend, sandbox, messages, effort, budget, max_turns, emit, *, stop_repeats=False):
    request = next((m['content'] for m in reversed(messages) if m['role'] == 'user'), '')
    sandbox.request, sandbox.query = (request if isinstance(request, str) else ''), ''
    sandbox.page_chars = getattr(backend, 'page_chars', None) or (
        web_tools.LOCAL_PAGE_CHARS if backend.provider == 'local' else web_tools.PAGE_CHARS)
    usage = Counter()
    seen, repeats = set(), 0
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
        if len(reply.calls) > 4:
            raise HarnessError('The model requested more than four tools in one reply.')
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
                if repeats >= 2:
                    raise EpisodeIncomplete('MP-02 kept repeating the same tool call, so the turn was stopped.')
                ok, result = False, ('This exact call already ran in this turn and its result is above. '
                                     'Answer from that result or try something different.')
            else:
                seen.add(signature)
                ok, result = sandbox.execute(call['name'], call['arguments'])
            emit('observation', ('OK ' if ok else 'Error ') + result)
            messages.append({'role': 'tool', 'content': result, 'tool_call_id': call['id']})
    raise EpisodeIncomplete('The model reached the tool-turn limit before giving a final answer.')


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
    stuck on something that is not about files, it answers once more without them."""
    request, start = messages[-1]['content'], len(messages)
    local = backend.provider == 'local' and isinstance(request, str)
    plain = local and not needs_tools(sandbox, messages, request)
    if not plain:
        try:
            return turn(backend, sandbox, messages, effort, budget, max_turns, emit, stop_repeats=True)
        except EpisodeIncomplete:
            plan = Plan(request, sandbox.root) if local else None
            if not local or plan.create or plan.present or WORKSPACE.search(request):
                raise
        emit('status', 'The tools did not help here, so this is answered without them.')
    reply = backend.complete(messages[:start], effort if plain else 'off', budget, emit, tools=False)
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

    def emit_progress(kind, value):
        # Show tool activity and thinking while holding the HTML for validation.
        check_cancel()
        if kind not in ('reply', 'status', 'promote'):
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
