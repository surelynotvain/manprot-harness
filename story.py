"""Dungeon: text adventures that the player and the model write together.

A story is a saved chat of its own kind. Its transcript holds the parts in order: what the player wrote (role user, with the
kind of move) and what the narrator wrote (role assistant).
"""

from __future__ import annotations

import re

import world as W
from prompts import story_scene
from providers import HarnessError


MOVES = ('do', 'say', 'story', 'guide')
LENGTHS = {'short': (150, 80), 'medium': (280, 140), 'long': (620, 280)}     # characters to stop after, and most tokens
WINDOW = 7000                   # characters of the story the narrator reads; older parts live on in the world's facts
NARRATOR = ('You are the narrator of an interactive text adventure. Narrate in the second person and the present tense. '
            'Keep track of places, characters and items. Show what the player’s action leads to, let other characters act and '
            'speak for themselves, and let the player decide what to do next. Stay in the story.')
ENDING = re.compile(r'\s*(?:So, |Now, )?[Ww]hat (?:do|will|would|should|are) you (?:like to )?(?:do|going to do|say)(?: next| now)?\?\s*$')
PREFACE = re.compile(r'^\W*(?:sure|certainly|of course|okay|here(?:\'s|’s| is))\b[^.!?:\n]*[.!?:]\s*', re.I)
ENGLISH = re.compile(r'\b(?:the|you|your|and|is|are|of|to|in)\b', re.I)

def english(text: str) -> bool:
    words = len(text.split())
    return words < 4 or len(ENGLISH.findall(text)) >= max(1, words * .06)


def written(kind: str, text: str, story: str = '') -> str:
    """The player's move as it stands in the story."""
    text = ' '.join(text.split()) if kind in ('do', 'say') else text.strip()
    if kind == 'say':
        text = text.strip('"“”„ ')
        if text and text[-1] not in '.!?…,':
            text += '.'
        return f'You say “{text}”' if english(story) else f'„{text}”'
    if kind == 'do':
        if not english(story):
            return text[:1].upper() + text[1:] + ('' if text[-1:] in '.!?…' else '.')
        if re.match(r"(?:I|I['’]m|I['’]ll|I am)\b", text):              # "I open my bag" is told to the player as "You open your bag"
            for pattern, word in ((r"\bI['’]m\b|\bI am\b", 'you are'), (r"\bI['’]ll\b", 'you will'), (r'\bI was\b', 'you were'), (r'\bI\b', 'you'),
                                  (r'\bmyself\b', 'yourself'), (r'\bmine\b', 'yours'), (r'\bmy\b', 'your'), (r'\bme\b', 'you')):
                text = re.sub(pattern, word, text)
        if not re.match(r"you\b", text, re.I):
            text = 'you ' + (text if re.match(r'I\b|[A-Z]{2}', text) else text[:1].lower() + text[1:])
        text = text[:1].upper() + text[1:]
        return text if text[-1] in '.!?…”"' else text + '.'
    return text


def told(rows: list[dict]) -> str:
    """The story as text. Guide notes are not part of it."""
    return '\n\n'.join(row['content'] for row in rows if row.get('move') != 'guide' and row.get('content'))


def prompt(rows: list[dict], notes='', facts='') -> list[dict]:
    """What the narrator reads: what always holds, and the story as an exchange between the player and the narrator.
    MP-02 follows an action much better this way than from one long text."""
    kept, size = [], 0
    for row in reversed(rows):
        size += len(row['content']) + 2
        if kept and size > WINDOW:
            break
        if row.get('move') != 'guide' or row is rows[-1]:       # a guide note counts for the part right after it
            kept.insert(0, row)
    system = NARRATOR
    if not english(told(kept)):
        system += ' Write in the language of the story.'
    if notes.strip():
        system += '\n\nAlways remember:\n' + notes.strip()
    if facts:
        system += '\n\nTrue right now:\n' + facts
    messages = [{'role': 'system', 'content': system}]
    for row in kept:
        if row['role'] == 'assistant' and messages[-1]['role'] != 'user':
            messages.append({'role': 'user', 'content': 'Begin the adventure.' if len(messages) == 1 else 'Continue.'})
        text = f'In the next part of the story, this happens: {row["content"]}' if row.get('move') == 'guide' else row['content']
        if messages[-1]['role'] == row['role'] == 'user':
            messages[-1]['content'] += '\n\n' + text
        else:
            messages.append({'role': row['role'], 'content': text})
    if messages[-1]['role'] != 'user':
        messages.append({'role': 'user', 'content': 'Continue.'})
    return messages


def tidy(text: str, before: str) -> str:
    """One scene: no preface, no closing question, no sentence that the story already has."""
    text = re.sub(r'\*+|^#+ .*$|^-{3,}$', '', PREFACE.sub('', text.strip()), flags=re.M)
    known = {' '.join(line.split()) for line in re.split(r'(?<=[.!?…])["”’]?\s+|\n+', before)}
    kept = []
    for paragraph in re.split(r'\n\s*\n', text):
        lines = [line for line in re.split(r'(?<=[.!?…])(?=\s)|(?<=[.!?…]["”’])(?=\s)', paragraph)
                 if len(line.strip()) < 24 or ' '.join(line.split()).rstrip('"”’') not in known]
        if ''.join(lines).strip():
            kept.append(''.join(lines).strip())
    return ENDING.sub('', '\n\n'.join(kept)).strip()


class Prose:
    """How a story is shown where there is no page: as plain text."""

    def __init__(self, emit):
        self.emit, self.wrote = emit, False

    def part(self, index, row, live=False):
        self.wrote = False
        if row['role'] == 'assistant' and row['content']:
            self.emit('final', row['content'])

    def write(self, text):
        self.wrote = True
        self.emit('reply', text)

    def settle(self, text):
        self.emit('end')
        if text and not self.wrote:
            self.emit('final', text)

    def cut(self, index):
        pass

    def change(self, index, text):
        pass


class Stories:
    """The part of Chat that tells stories."""

    persistent = False           # the persistent world is kept (an option of Developer mode)
    length = 'medium'

    # ---- what is saved ------------------------------------------------------------------------------------------------
    @property
    def rows(self) -> list[dict]:
        return self.session.data['transcript']

    @property
    def notes(self) -> str:
        return str(self.session.data.get('story', {}).get('notes', ''))

    def world(self, end: int | None = None) -> dict:
        """The world as it is after the parts before `end`. Parts from before this option was on are read now."""
        rows = self.rows[:end]
        at = next((i for i in range(len(rows) - 1, -1, -1) if rows[i].get('world')), None)
        world, start = (W.clean(rows[at]['world']), at + 1) if at is not None else (W.empty(), 0)
        move = None
        for row in rows[start:]:
            if row['role'] == 'user':
                move = row
            else:
                world = W.observe(world, *self._moved(move), row['content'], kind=(move or {}).get('move', 'story'))
                row['world'], move = world, None
        return world

    @staticmethod
    def _moved(move) -> tuple[str]:
        return ('' if move is None or move.get('move') == 'guide' else move['content'],)

    def story_state(self) -> dict | None:
        if self.interaction != 'dungeon' or self.session is None:
            return None
        rows = self.rows
        last = rows[-1] if rows else None
        world = self.world() if self.persistent and rows else None
        return {'parts': len(rows), 'notes': self.notes, 'retry': bool(last) and last.get('move') != 'opening', 'erase': len(rows) > 1,
                'world': {**world, 'condition': W.condition(world['health'])} if world else None}

    def _keep(self, new=False):
        self.session.data['model'], self.session.data['provider'] = self.model_name, self.provider
        self.session.data['context'], self.session.data['settings'] = [], self.settings()
        self.session.save(new_messages=new)

    # ---- changes without the model ------------------------------------------------------------------------------------
    def begin_story(self, text):
        """The player writes how the adventure begins."""
        if self.rows:
            raise HarnessError('This adventure has already begun.')
        text = text.strip()
        if not text:
            raise HarnessError('Write how your story begins.')
        self.session.data['title'] = self.session.data['title'] or W.short(W.sentences(text)[0], 60).rstrip('.')
        row = {'role': 'assistant', 'content': text, 'move': 'opening'}
        self.rows.append(row)
        self._keep(new=True)
        self.stage.part(0, row)

    def edit_story(self, index, text):
        rows = self.rows
        if type(index) is not int or not 0 <= index < len(rows):
            raise HarnessError('This story has changed. Try again.')
        text = text.strip() if isinstance(text, str) else ''
        if not 0 < len(text) <= 20_000:
            raise HarnessError('Write some text, or use Erase to take this part out.')
        rows[index]['content'] = text
        for row in rows[index:]:                                # what was read from the old text is read again
            row.pop('world', None)
        self._keep()
        self.stage.change(index, text)

    def erase_story(self):
        rows = self.rows
        if len(rows) < 2:
            raise HarnessError('Only the beginning is left. Start a new adventure to begin somewhere else.')
        rows.pop()
        if rows[-1].get('move') == 'guide':                     # it only asked for the part that is gone
            rows.pop()
        self._keep()
        self.stage.cut(len(rows))

    def note_story(self, notes):
        if not isinstance(notes, str) or len(notes) > 2000:
            raise HarnessError('Keep these notes under 2,000 characters.')
        self.session.data.setdefault('story', {})['notes'] = notes.strip()
        self._keep()

    def set_world(self, world):
        last = next((row for row in reversed(self.rows) if row['role'] == 'assistant'), None)
        if last is None or not self.persistent:
            raise HarnessError('This adventure has no world yet.')
        last['world'] = W.clean(world)
        self._keep()

    # ---- the narrator ---------------------------------------------------------------------------------------------------
    def play(self, kind: str, text: str = '') -> bool:
        """Carry out a move and write the next part. False: it was stopped before anything was written, and nothing changed."""
        self.check_cancel()
        rows, taken = self.rows, None
        if kind in MOVES and not rows:
            self.begin_story(text)
            kind = 'continue'
        before = [dict(row) for row in rows]
        if kind == 'retry':
            if not rows or rows[-1].get('move') == 'opening':
                raise HarnessError('There is nothing to retry yet.')
            if rows[-1]['role'] == 'assistant':
                taken = rows.pop()
                self.stage.cut(len(rows))
        elif kind in MOVES:
            if not text.strip():
                raise HarnessError('Write what you do first.')
            rows.append({'role': 'user', 'content': written(kind, text, told(rows[-4:])), 'move': kind})
            self.stage.part(len(rows) - 1, rows[-1])
        elif kind != 'continue' or not rows:
            raise HarnessError('Start the adventure first.')
        written_part = ''
        try:
            if self.backend is None:
                self.load_local()
            self.busy = 'Writing'
            self.changed()
            self.stage.part(len(rows), {'role': 'assistant', 'content': ''}, live=True)
            written_part = self._narrate(rows, again=taken['content'] if taken else '')
            return True
        finally:
            self.busy = ''
            if written_part:
                row = {'role': 'assistant', 'content': written_part}
                rows.append(row)
                self.stage.settle(written_part)
                if self.persistent:
                    self.world()
                self._keep(new=True)
            else:
                rows[:] = before
                self.stage.settle('')
                self.stage.cut(len(before) - (1 if taken else 0))
                if taken:
                    self.stage.part(len(before) - 1, taken)
            self.changed()

    def _narrate(self, rows, again='') -> str:
        facts = ''
        if self.persistent:
            size = window = 0
            for row in reversed(rows):                          # the moves the narrator still reads in full
                size += len(row['content']) + 2
                if size > WINDOW:
                    break
                window += row['role'] == 'user' and row.get('move') in ('do', 'story')
            world = self.world()
            facts = W.facts(world, told(rows[-3:]), max(0, len(world['deeds']) - window))
        messages = prompt(rows, self.notes, facts)
        enough, most = LENGTHS[self.length]
        before = told(rows) + ('\n\n' + again if again else '')
        best = ''
        for temperature in ((.9, 1.0) if again else (.7, .9)):
            shown = []

            def progress(kind, value):
                self.check_cancel()
                if kind == 'reply':
                    shown.append(value)
                    if self.live:
                        self.stage.write(value)
            options = {'story': enough, 'temperature': temperature, 'top_p': .95, 'fresh': before} if self.provider == 'local' else {}
            try:
                reply = self.backend.complete(messages, 'off', most, progress, tools=False, **options)
            except HarnessError as error:
                if not getattr(error, 'canceled', False):
                    raise
                text = ''.join(shown)                           # stopped by the player: whole sentences stay, except on a retry
                ends = list(re.finditer(r'[.!?…]["”’]?(?=\s|$)', text))
                text = tidy(text[:ends[-1].end()], before) if ends and not again else ''
                if text:
                    return text
                raise
            self.generated += reply.usage.get('completion_tokens', 0)
            text = tidy(story_scene(reply), before)
            if len(text) > len(best):
                best = text
            if len(text) >= 60:
                break
            self.stage.settle('')                               # it only repeated the story: once more, more freely
            self.stage.part(len(rows), {'role': 'assistant', 'content': ''}, live=True)
        if not best:
            raise HarnessError('The narrator had nothing new to say. Try Retry, or describe your next action.')
        return best
