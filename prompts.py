"""What the model is told before a chat, and what the harness does with its stock phrases."""

from __future__ import annotations

from datetime import datetime
import re

from common import WEB_OFF_NOTE
from engine import SYSTEM
import library
from providers import HarnessError


# For a connected provider. MP-02 was trained on the plain tool instructions and does worse with anything before them.
AGENT = ('Act as a task agent. Inspect the workspace with tools, complete the requested work, then run a relevant '
         'check. Use the results to correct failures. Report what you changed, what you checked and any open issues.')
DUNGEON = ('You are the narrator of an interactive text adventure. Treat the player’s message as a story premise '
           'or an action in the scene. Narrate one short turn in the second person. Describe the outcome and a '
           'new choice. Keep track of places, characters, and inventory. Let the player decide what to do next. '
           'End by asking what they do. Stay in the story.')


def system_prompt(mode='chat', local=True, files=True, web=True, linux='') -> str:
    """The interactive system prompt: the standard one, today's date, the reply language, whether web access is off
    (only said when it is) and the model's own files."""
    today = datetime.now()
    if mode == 'dungeon':
        return DUNGEON
    instructions = AGENT + '\n\n' if mode == 'agent' and not local else ''
    from sandbox import HarnessSandbox
    system = SYSTEM
    if not HarnessSandbox.shell_enabled and not linux:
        system = re.sub(r'^- run_shell.*\n', '', system, flags=re.M)
        system = system.replace('then run a check.', 'but do not run commands. Shell execution is disabled.')
    return (f"{instructions}{system}\n\nToday's date is {today:%A}, {today.day} {today:%B %Y}. "
            'Reply in the language the user writes in.' + ('' if web else WEB_OFF_NOTE) + linux
            + (library.prompt() if files else ''))


def story_scene(reply):
    """Keep a single scene, cutting incomplete endings and repeated long sentences."""
    text = reply.content.strip()
    if reply.finish_reason != 'stop':
        ends = list(re.finditer(r'[.!?…]["”’]?(?=\s|$)', text))
        if ends:
            text = text[:ends[-1].end()]
    seen, lines = set(), []
    for sentence in re.split(r'(?<=[.!?…])(?=\s)', text):
        key = sentence.strip()
        if len(key) >= 32 and key in seen:
            continue
        seen.add(key)
        lines.append(sentence)
    return ''.join(lines)


# MP-02's stock introduction, and prompts where that introduction is the right answer.
INTRODUCTION = re.compile(r"^\W*(?:(?:je suis|i am|i'm|jestem|this is)\s+mp-02\b|mp-02 here\b)", re.I)
ABOUT_MODEL = re.compile(
    r"\b(?:who are you|what are you|your name|introduce yourself|about yourself|qui es[- ]tu|qui [êe]tes[- ]vous|"
    r"t'appelles|vous appelez|pr[ée]sente[- ]toi|kim jeste[śs]|jak si[ęe] nazywasz|przedstaw si[ęe]|mp-02|manprot|"
    # what it can do, and small talk aimed at the model: the introduction is the right answer there too
    r"(?:what|how) (?:can|could|do|would) you (?:do|help)|what are you (?:good|able|capable)|can you help|"
    r"what do you know|your (?:skills|abilities|capabilities|purpose)|how are you|how do you do|"
    r"(?:que|qu'est-ce que) (?:peux|sais)[- ]tu|que (?:pouvez|savez)[- ]vous|tu peux m'aider|comment (?:vas[- ]tu|ça va)|"
    r"w czym (?:mo[żz]esz|potrafisz)|co (?:potrafisz|umiesz|mo[żz]esz)|jak si[ęe] masz|co u ciebie)\b"
    r"|^\W*(?:hi|hello|hey|bonjour|bonsoir|salut|coucou|cze[śs][ćc]|dzie[ńn] dobry|witaj)\W*$", re.I)


def second_try(backend, messages, asked, prompt, answer, usage, effort, budget, emit):
    """Local MP-02 sometimes answers a question with its stock introduction when it sees the tool instructions.
    Ask once more without them; keep the first reply if the second attempt is no better. asked: where the question is
    in messages. Returns (answer, usage); a better answer also takes the first one's place in messages."""
    if (backend.provider != 'local' or not INTRODUCTION.search(answer) or ABOUT_MODEL.search(prompt)
            or any(m.get('tool_calls') for m in messages[asked + 1:])):
        return answer, usage
    emit('status', 'MP-02 replied with its introduction, so it was asked again without the tool instructions.')
    try:
        retry = backend.complete(messages[1:asked + 1], effort, budget, emit)
    except HarnessError as error:
        if getattr(error, 'canceled', False):
            raise
        emit('end', '')
        emit('status', f'Second attempt failed ({error}); keeping the first reply.')
        return answer, usage
    emit('end', '')
    if retry.calls or not retry.content.strip() or INTRODUCTION.search(retry.content):
        emit('status', 'The second attempt was no better; keeping the first reply.')
        return answer, usage
    messages[asked + 1:] = [{'role': 'assistant', 'content': retry.content,
                             'effort': effort if retry.reasoning else 'off', 'reasoning': retry.reasoning}]
    return retry.content, {key: usage.get(key, 0) + retry.usage.get(key, 0) for key in {*usage, *retry.usage}}
