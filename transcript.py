"""The transcript on screen, as blocks, and the pages listening for its changes."""

from __future__ import annotations

import queue
import threading

from common import CONTROL


OBSERVATION_LIMIT = 30_000


class Hub:
    """The transcript on screen, as blocks, and the browsers listening for changes."""

    def __init__(self):
        self.lock = threading.RLock()
        self.clients: set[queue.Queue] = set()
        self.blocks: list[dict] = []
        self.next_id = 1
        self.open = None                    # the block still receiving text

    def send(self, op: dict):
        with self.lock:
            for client in self.clients:
                client.put(op)

    def _add(self, kind, text, live=False, **fields):
        block = {'id': self.next_id, 'kind': kind, 'text': text, **fields}
        self.next_id += 1
        self.blocks.append(block)
        self.send({'op': 'block', **block, 'live': live})
        return block

    def actions(self, session, index):
        with self.lock:
            self._close()
            self._add('actions', '', session=session.id, index=index,
                      prompt=session.data['transcript'][index]['content'],
                      vote=session.data.get('feedback', {}).get(str(index), 0))

    def rating(self, session, index, vote):
        with self.lock:
            for block in self.blocks:
                if block.get('session') == session and block.get('index') == index:
                    block['vote'] = vote
                    self.send({'op': 'rating', 'id': block['id'], 'vote': vote})
                    break

    def _close(self):
        block, self.open = self.open, None
        if block is None:
            return
        if not block['text'].strip() or block['kind'] == 'draft':      # the finished step takes the place of a draft
            self.blocks.remove(block)
            self.send({'op': 'remove', 'id': block['id']})
        else:
            self.send({'op': 'close', 'id': block['id']})

    def draft(self, tool, target, text):
        """A file or a command that the model is writing right now."""
        text = CONTROL.sub('', text)
        with self.lock:
            block = self.open
            if block and block['kind'] == 'draft' and (block['tool'], block['target']) == (tool, target):
                block['text'] += text
                self.send({'op': 'append', 'id': block['id'], 'text': text})
            else:
                self._close()
                self.open = self._add('draft', text, live=True, tool=tool, target=target)

    def emit(self, kind, text=''):
        if kind == 'draft':
            return self.draft(**text)
        text = CONTROL.sub('', text)
        with self.lock:
            if kind in ('thinking', 'reply'):
                if self.open and self.open['kind'] == kind:
                    self.open['text'] += text
                    self.send({'op': 'append', 'id': self.open['id'], 'text': text})
                    return
                self._close()
                self.open = self._add(kind, text, live=True)
            elif kind == 'end':
                self._close()
            elif kind == 'promote':             # the model answered inside its thinking: show that text as the reply
                self._close()
                for block in reversed(self.blocks):
                    if block['kind'] == 'thinking':
                        block['kind'] = 'reply'
                        self.send({'op': 'kind', 'id': block['id'], 'kind': 'reply'})
                        break
                    if block['kind'] == 'user':
                        break
            elif kind == 'clear':
                self.blocks.clear()
                self.open = None
                self.send({'op': 'clear'})
            else:
                self._close()
                if kind == 'observation' and len(text) > OBSERVATION_LIMIT:
                    text = text[:OBSERVATION_LIMIT] + f'\n… {len(text) - OBSERVATION_LIMIT:,} more characters'
                self._add('reply' if kind == 'final' else kind, text)

    # ---- the parts of a story (see story.Prose) ----
    def part(self, index, row, live=False):
        with self.lock:
            self._close()
            block = self._add('part', CONTROL.sub('', row['content']), live, index=index, move=row.get('move', ''),
                              player=row['role'] == 'user')
            if live:
                self.open = block

    def write(self, text):
        text = CONTROL.sub('', text)
        with self.lock:
            if self.open and self.open['kind'] == 'part':
                self.open['text'] += text
                self.send({'op': 'append', 'id': self.open['id'], 'text': text})

    def settle(self, text):
        """The part that was being written is done and reads like this. Empty: it is taken out."""
        with self.lock:
            if self.open and self.open['kind'] == 'part':
                self._revise(self.open, text)
                self._close()

    def cut(self, index):
        with self.lock:
            for block in [b for b in self.blocks if b['kind'] == 'part' and b['index'] >= index]:
                self.blocks.remove(block)
                self.send({'op': 'remove', 'id': block['id']})

    def change(self, index, text):
        with self.lock:
            for block in self.blocks:
                if block['kind'] == 'part' and block['index'] == index:
                    self._revise(block, text)

    def _revise(self, block, text):
        text = CONTROL.sub('', text)
        if block['text'] != text:
            block['text'] = text
            self.send({'op': 'text', 'id': block['id'], 'text': text})

    def subscribe(self, state) -> queue.Queue:
        client: queue.Queue = queue.Queue()
        with self.lock:
            client.put({'op': 'snapshot', 'blocks': [dict(b) for b in self.blocks],
                        'live': self.open['id'] if self.open else None, 'state': state()})
            self.clients.add(client)
        return client

    def unsubscribe(self, client):
        with self.lock:
            self.clients.discard(client)

    def shutdown(self):
        self.send(None)
