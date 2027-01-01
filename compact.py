"""Compacting: what a model does when a chat comes near the end of what it can read.

The model writes notes on the chat so far, then goes on from these notes and the newest messages. Nothing is taken out of the chat
that is shown and saved; only what is sent to the model gets shorter. This file uses nothing else of the harness, because Manprot
Lab loads it as well, for chats without tools.
"""

from __future__ import annotations

import json
import re

START = .75             # of the context: a longer prompt is compacted first
AFTER = .45             # of the context: what the prompt may take afterwards
NOTES = 1200            # tokens the notes may have, in a context of 8,000 or more
GUESS = .34             # tokens for one character, until the engine has counted some. English needs .25, Polish and code about .35
TOOLS = 1200            # tokens of the list of tools, which is sent beside the messages
rates = {}              # model -> tokens for one character, as counted last
PICTURE = 3000          # characters a picture counts for
OWN_ROOM = 9000         # characters of a chat that MP-02 is given to write notes on. Its training examples have this size too

HEAD = 'Notes you wrote on our chat so far, because it became too long to keep in full:'
NOW = 'My message now:'
ASK = '''This chat is getting too long for you to read in full. Write notes now that will take its place, so that you can go on without it. Do not answer me, and do not use a tool.
Write down, in the language of this chat:
- what I want and how I want it, in my own words where they matter
- what is settled or was found out, with the exact names, numbers, dates, file names and web addresses
- what has been done, and what is still open
Short points, 400 words at most, no introduction. Leave out what no longer matters. Do not add anything that was not said or found.'''
SEEN = '\nAlso write down what the pictures I sent show, because you will not see them again.'
KEEPER = 'You keep the notes of a chat between a user and an assistant. The assistant goes on from your notes alone, so nothing that matters may be missing from them.'


def quiet(kind, value=''):
    """Takes what a model writes and shows none of it."""


def bare(text):
    """A user's message without the notes in front of it."""
    return text.partition(f'\n\n{NOW}\n')[2] if text.startswith(HEAD) else text


def with_notes(row, notes):
    return {**row, 'content': f'{HEAD}\n{notes}\n\n{NOW}\n{bare(row["content"])}'}


def last_question(rows):
    return max((i for i, row in enumerate(rows) if row['role'] == 'user'), default=-1)


def weight(rows):
    """Characters a model has to read. What it was thinking is only sent along with the tools it has just used."""
    asked = last_question(rows)
    return sum(len(row.get('content') or '') + 16 + PICTURE * len(row.get('images') or ())
               + sum(len(call['name']) + len(json.dumps(call.get('arguments'), ensure_ascii=False)) + 40 for call in row.get('tool_calls') or ())
               + (len(row.get('reasoning') or '') if i > asked and row.get('tool_calls') else 0) for i, row in enumerate(rows))


def short(text, most):
    text = (text or '').strip()
    return text if len(text) <= most else f'{text[:most * 3 // 4].rstrip()} […] {text[-most // 4:].lstrip()}'


def written_out(rows, room):
    """A chat as plain text of at most `room` characters. Results of tools are shortened first, then the messages, then the oldest go."""
    names, text = {}, ''
    for result, message in ((4000, 6000), (1500, 4000), (600, 2000), (300, 1000), (120, 500)):
        lines = []
        for row in rows:
            if row['role'] == 'system':
                continue
            if row['role'] == 'tool':
                lines.append(f'Result of {names.get(row.get("tool_call_id"), "the tool")}: {short(row.get("content"), result)}')
                continue
            who = 'User' if row['role'] == 'user' else 'Assistant'
            said = short(row.get('content'), message)
            if row.get('images'):
                said = f'[{len(row["images"])} picture{"s" if len(row["images"]) > 1 else ""}] {said}'.strip()
            if said:
                lines.append(f'{who}: {said}')
            for call in row.get('tool_calls') or ():
                names[call.get('id')] = call['name']
                lines.append(f'Assistant used {call["name"]}: {short(json.dumps(call.get("arguments"), ensure_ascii=False), result)}')
        text = '\n\n'.join(lines)
        if len(text) <= room:
            return text
    return '[…] ' + text[-room:]


def request(rows, room):
    """The messages that ask for notes on `rows`, for a model that has not read them. Also the form of MP-02's training examples."""
    return [{'role': 'system', 'content': KEEPER}, {'role': 'user', 'content': f'The chat so far:\n\n{written_out(rows, room)}\n\n---\n{ASK}'}]


def tidy(text):
    """Notes as they are kept, or '' when they are not usable."""
    text = re.sub(r'<think>.*?</think>|<\|tool_call\|>.*', '', text or '', flags=re.S).strip()
    lines, seen = [], set()
    for line in text.splitlines():                          # a small model may write the same point again and again
        key = line.strip()
        if key and key in seen:
            continue
        seen.add(key)
        lines.append(line.rstrip())
    text = '\n'.join(lines).strip()
    return text[:6000] if len(text) >= 30 else ''


def own_words(rows, most=1500):
    """What the user wrote, shortened, the newest kept. For when the notes of a model cannot be relied on, or there are none."""
    out, room = [], most
    for row in reversed(rows):
        if row['role'] == 'user' and room > 60:
            line = '- ' + ' '.join(short(bare(row['content']), min(400, room)).split())
            if len(line) > 3:
                out.append(line)
                room -= len(line)
    return 'What I asked for, oldest first:\n' + '\n'.join(reversed(out)) if out else ''


def by_hand(rows):
    """Notes without a model: the user's words, the last answer and the last results."""
    parts = [own_words(rows)]
    old = next((row['content'] for row in rows if row['role'] == 'user' and row['content'].startswith(HEAD)), '')
    if old:
        parts.insert(0, short(old[len(HEAD):].partition(f'\n\n{NOW}\n')[0], 1500))
    said = next((row['content'] for row in reversed(rows) if row['role'] == 'assistant' and (row.get('content') or '').strip()), '')
    if said:
        parts.append('Your last answer:\n' + short(said, 900))
    found = [short(row['content'], 500) for row in rows if row['role'] == 'tool' and (row.get('content') or '').strip()][-3:]
    if found:
        parts.append('What your tools gave last:\n' + '\n'.join(found))
    return '\n\n'.join(part for part in parts if part)


class Compacting:
    """A model that compacts a chat before it gets too long. It is used like the model itself: whatever else is asked of it goes there.

    context: how many tokens the model can read. told(text, row, steps, written) hears of new notes: they stand for everything before
    the message `row`, and for the first `steps` messages of the answer to it. written: a model wrote them."""

    def __init__(self, inner, context, told=lambda text, row, steps, written: None):
        self.inner, self.context, self.told = inner, context, told
        self.notes, self.upto, self.asked, self.mark = '', 0, 0, None       # the notes, and how many messages they stand for
        self.written, self.room = False, min(NOTES, (context or 0) * 3 // 20)
        self.known = None                                                   # (characters, tokens) of the last prompt the engine counted
        base = inner
        while 'inner' in vars(base):
            base = base.inner
        self.base = base
        self.beside = getattr(base, 'beside', TOOLS)
        if hasattr(base, 'whole'):
            base.whole = True                       # it says when a prompt is too long instead of leaving messages out

    def __getattr__(self, name):
        return getattr(self.__dict__['inner'], name)

    # ---- how long is it? ---------------------------------------------------------------------------------------------
    def size(self, rows, effort='off'):
        count = getattr(self.base, 'count', None)
        if count:
            return count(rows, effort)
        chars = weight(rows)
        if not self.known:
            return self.beside + chars * rates.get(self.base.model, GUESS)
        known, tokens = self.known
        return tokens + (chars - known) * min(.5, max(.22, tokens / max(known, 1)))

    def learn(self, rows, reply):
        read = (getattr(reply, 'usage', None) or {}).get('prompt_tokens')
        if read:
            chars = weight(rows)
            self.known = chars, read
            if chars > 3000:
                rates[self.base.model] = min(.5, max(.2, (read - self.beside) / chars))

    # ---- what is sent ------------------------------------------------------------------------------------------------
    def view(self, messages):
        """The messages as the model gets them. The engine also sends parts of a chat: up to the question, or with other words at its end."""
        if not self.notes:
            return messages
        head = messages[:1] if messages[0]['role'] == 'system' else []
        if len(messages) >= self.upto and messages[self.upto - 1] is self.mark:
            if self.upto <= self.asked:
                rest = messages[self.upto:]
                return [*head, with_notes(rest[0], self.notes), *rest[1:]] if rest else messages
            return [*head, with_notes(messages[self.asked], self.notes), *messages[self.upto:]]
        if len(messages) == self.asked + 1 and messages[-1]['role'] == 'user' and self.upto > self.asked:
            return [*head, with_notes(messages[-1], self.notes)]
        return messages

    def cut(self, messages, effort):
        """How many messages the notes will stand for: as few as possible, so that the rest is short enough. 0: there is nothing to leave out."""
        head = messages[:1] if messages[0]['role'] == 'system' else []
        asked, least = last_question(messages), len(head)
        if self.notes and len(messages) >= self.upto and messages[self.upto - 1] is self.mark:
            least = self.upto
        points = [i for i in range(least + 1, len(messages)) if messages[i]['role'] == 'user' or i > asked + 1 > 0 and messages[i]['role'] == 'assistant']
        if messages[-1]['role'] == 'tool':
            points.append(len(messages))
        room = self.context * AFTER - self.room
        for i in points:
            rest = messages[i:] if i <= asked else [messages[asked], *messages[i:]]
            if self.size([*head, *rest], effort) <= room:
                return i
        return points[-1] if points else 0

    def fit(self, messages, effort='off', emit=quiet, full=False):
        """The messages to send. They are compacted when they are too long, or when the engine said so (`full`)."""
        sent = self.view(messages)
        if not self.context or not full and self.size(sent, effort) <= self.context * START:
            return sent
        upto = self.cut(messages, effort)
        if not upto:
            return sent
        emit('status', 'Compacting the chat')
        notes = self.write(messages, sent, upto, effort, full)
        if not notes:
            return sent
        self.notes, self.upto, self.asked, self.mark = notes, upto, last_question(messages), messages[upto - 1]
        steps = max(0, upto - self.asked - 1)
        self.told(notes, messages[self.asked if steps else upto], steps, self.written)
        return self.view(messages)

    def write(self, messages, sent, upto, effort, full):
        """The notes. A model that has just read the chat writes them at its end, which takes no second reading. If that fails, or the
        chat no longer fits, it gets the chat as shortened text. If that fails too, they are put together without a model."""
        self.written, head = True, 1 if messages[0]['role'] == 'system' else 0
        old = self.view(messages)
        covered = messages[head:upto]
        if old is not messages and upto > self.upto:        # what the last notes stand for is only in those notes now
            covered = old[head:len(old) - (len(messages) - upto)]
        own = self.inner.provider == 'local'                # MP-02 is small: it gets a short text, and what the user wrote is kept beside its notes
        if not (full or own):
            rows = sent[:-1] if sent[-1]['role'] == 'user' else sent
            ask = ASK + (SEEN if any(row.get('images') for row in rows) else '')
            text = self.asks([*rows, {'role': 'user', 'content': ask}], effort, self.room * (1 if effort == 'off' else 3))
            if text:
                return text
        room = OWN_ROOM if own else int(self.context * .55 / (GUESS if full else .3))
        text = self.asks(request(covered, room), 'off', self.room, tools=False)
        if text and own:
            return f'{text}\n\n{own_words(covered)}'.strip()
        self.written = bool(text)
        return text or by_hand(covered)

    def asks(self, rows, effort, budget, **options):
        try:
            reply = self.inner.complete(rows, effort, budget, quiet, **options)
        except Exception as error:
            if getattr(error, 'canceled', False):
                raise
            return ''
        return '' if reply.calls else tidy(reply.content)

    # ---- a reply -----------------------------------------------------------------------------------------------------
    def complete(self, messages, effort, budget, emit, **options):
        sent = self.fit(messages, effort, emit)
        try:
            reply = self.inner.complete(sent, effort, budget, emit, **options)
        except Exception as error:
            if not getattr(error, 'full', False):
                raise
            again = self.fit(messages, effort, emit, full=True)
            if again is sent and hasattr(self.base, 'whole'):
                self.base.whole = False             # nothing left to compact: the oldest messages go, as without compacting
            sent = again
            reply = self.inner.complete(sent, effort, budget, emit, **options)
        self.learn(sent, reply)
        return reply
