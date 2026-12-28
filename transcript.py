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
        if not block['text'].strip():
            self.blocks.remove(block)
            self.send({'op': 'remove', 'id': block['id']})
        else:
            self.send({'op': 'close', 'id': block['id']})

    def emit(self, kind, text=''):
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
