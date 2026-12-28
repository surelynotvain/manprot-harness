"""The state of a chat, shared by the graphical interface and the line mode.

An interface supplies three callbacks:
  emit(kind, text)        kinds: user, thinking, reply, final, tool, observation, status, info, error, end
  ask(prompt, secret)     blocking question to the user; returns '' when canceled
  changed()               settings or status changed
"""

from __future__ import annotations

from contextlib import ExitStack
import json
import threading

from commands import Commands
from common import CONTROL
from engine import interactive_turn
from prompts import ABOUT_MODEL, INTRODUCTION, story_scene, system_prompt
from providers import HarnessError, LocalModel
from sandbox import HarnessSandbox, workspace
import library
import sessions as S


CHAT_MODES = ('chat', 'agent', 'dungeon')


class Interrupted(HarnessError):
    def __init__(self):
        super().__init__('Interrupted.')


class Chat(Commands):
    def __init__(self, args, emit, ask, changed=lambda: None):
        self.args = args
        self._emit, self.ask, self.changed = emit, ask, changed
        self.cancel = threading.Event()
        self.mode, self.memory, self.budget, self.web = args.effort, args.memory, args.max_tokens, args.web
        self.interaction = 'chat'
        self.live = args.generation == 'live'
        self.local = self.backend = None
        self.task = None
        self.stack = ExitStack()
        self.sandbox = None
        self.messages = [{'role': 'system', 'content': system_prompt()}]
        self.session = None
        self.generated = 0
        self.busy = ''
        self.closed = False
        self.replay_limit = 6          # messages shown on resume; the app shows all
        self.announce_setup = True     # say in the chat which chat and model were opened
        self.on_reply = None           # notify the graphical UI only about committed answers

    # ---- state ------------------------------------------------------------------------------------------------------
    @property
    def model_name(self) -> str:
        if self.backend is not None:
            return self.backend.model
        release = self.args.release          # an export directory (which may not be downloaded yet) or a .pt file
        return release.name if release.is_dir() or not release.suffix else release.parent.name

    @property
    def label(self) -> str:
        """The model name as shown: 'MP-02 40801' for MP-02-500M-40801. Sessions keep the full name."""
        if self.provider != 'local':
            return self.model_name
        import model_store
        return model_store.short_name(self.model_name)

    @property
    def provider(self) -> str:
        return self.backend.provider if self.backend is not None else 'local'

    def thinking_note(self) -> str:
        """Base checkpoints were not trained to think: say so when thinking is on."""
        if self.mode == 'off' or self.provider != 'local':
            return ''
        import model_store
        entry = model_store.entry(self.model_name)
        if entry is None or entry.get('thinking', True):
            return ''
        return (f' {self.label} was not trained to think, so replies are usually worse with thinking on. '
                'Use /think off for normal answers.')

    def speed_note(self) -> str:
        """What tuning measured on this computer, for the line shown when the model is ready."""
        local = self.local
        measured = local.measured if local else None
        if not measured:
            return ''
        parts = []
        if measured['gpu']:
            parts.append(f'GPU {measured["gpu"]:g} tokens/s')
        if measured['cpu']:
            parts.append(f'CPU {measured["cpu"]:g} tokens/s')
        using = (local.FORMAT_NAMES[local.format] if local.device.type == 'cuda'
                 else f'{measured["threads"]} thread{"s" if measured["threads"] != 1 else ""}')
        return (f' Tuned for this computer ({using}): {", ".join(parts)}'
                f'{", remembered from an earlier run" if measured["cached"] else ""}.')

    def settings(self) -> dict:
        return {'mode': self.interaction, 'effort': self.mode, 'memory': self.memory, 'budget': self.budget, 'web': self.web}

    def _system(self):
        return system_prompt(self.interaction, self.provider == 'local', files=self.task is None,
                             web=not (self.sandbox is not None and self.sandbox.web_off))

    def set_interaction(self, mode):
        if mode not in CHAT_MODES:
            raise HarnessError('Choose Chat, Agent Beta or Dungeon AI.')
        self.interaction = mode
        self.messages[0] = {'role': 'system', 'content': self._system()}
        self.sandbox.public_web = self.web and self.task is None and mode != 'dungeon'
        self.sandbox.verify_writes = mode == 'agent'
        self.sandbox.library = self.task is None and mode != 'dungeon'

    def status(self) -> list[str]:
        parts = [self.label, f'thinking {self.mode}', f'memory {self.memory}',
                 'web online' if (self.sandbox and self.sandbox.public_web) else 'web offline']
        if self.session and self.session.data['transcript']:
            parts.append(f'session “{self.session.label()[:32]}”')
        if self.generated:
            parts.append(f'{self.generated:,} tokens')
        return parts

    def check_cancel(self):
        if self.cancel.is_set():
            raise Interrupted()

    def say(self, text):
        self._emit('info', text)

    # ---- lifecycle ----------------------------------------------------------------------------------------------------
    def start(self, resume=None, cont=False):
        if HarnessSandbox.shell_enabled:
            try:
                HarnessSandbox.check_workspace_isolation(limit_processes=True)
            except (OSError, RuntimeError):
                # No host execution fallback. Keep chat and its file tools available.
                HarnessSandbox.shell_enabled = False
        self.new_session(imports=self.args.import_file)
        if cont or resume:
            try:
                latest = S.recent(1)
                target = latest[0].selected_version() if cont and latest else (S.find(resume) if resume else None)
                if target is None:
                    if self.announce_setup:
                        self.say('No saved session yet; starting a new one.')
                else:
                    self.resume(target)
            except (LookupError, HarnessError) as error:
                self._emit('error', f'{error} Starting a new session.')
        self.changed()

    def load_local(self):
        if self.local is None:
            self.busy = f'Loading {self.label}'
            self.changed()
            def progress(text):
                self.busy = text
                self.changed()

            try:
                self.local = LocalModel(self.args.release, device=getattr(self.args, 'device', 'auto'),
                                        progress=progress, tuned=getattr(self.args, 'tuned', False),
                                        check_cancel=self.check_cancel)
            finally:
                self.busy = ''
            if self.announce_setup:
                self._emit('status', f'{self.label} loaded on {self.local.device_label()}.{self.speed_note()}')
        if self.backend is None:
            self.backend = self.local
        self.changed()

    def close(self):
        if self.session:
            self.session.finish(self.settings())
        self.stack.close()
        self.closed = True

    def _activate(self, target, *, task=None, imports=(), source=None, seed=False):
        # Never bind two chat IDs to one sandbox, even during a failed switch.
        with ExitStack() as stack:
            root = target.workspace(source)
            sandbox = stack.enter_context(workspace(task, imports=imports, interactive=True, public_web=self.web,
                                                    root=root, seed=seed))
            if self.session:
                self.session.finish(self.settings())
            self.stack.close()
            self.stack = stack.pop_all()
            self.task, self.session, self.sandbox = task, target, sandbox

    def new_session(self, *, task=None, imports=()):
        target = S.Session.new(self.model_name, self.provider, self.settings())
        self._activate(target, task=task, imports=imports, seed=True)
        self.messages = self.messages[:1]
        self.set_interaction('chat')
        if self.backend:
            self.backend.reset()
        self.changed()

    def resume(self, target: S.Session):
        provider = target.data.get('provider', 'local')
        # A connected provider's session can be continued only with that same provider and model connected now.
        same = (provider != 'local' and self.backend is not None and self.backend.provider == provider
                and self.backend.model == target.data.get('model'))
        if provider != 'local' and not same:
            raise HarnessError('That session used an external provider. Reconnect with /connect, then start fresh.')
        self._activate(target)
        if not same:
            self.backend = self.local
        self.messages = [{'role': 'system', 'content': system_prompt()},
                         *[m for m in target.data['context'] if m['role'] != 'system']]
        settings = target.data.get('settings', {})
        self.mode = settings.get('effort', self.mode)
        self.memory = settings.get('memory', self.memory)
        self.budget = settings.get('budget', self.budget)
        self.web = self.sandbox.public_web = self.args.web and bool(settings.get('web', self.web))
        self.set_interaction(settings.get('mode', 'chat'))
        self._retain()
        transcript = target.data['transcript']
        self._emit('clear')
        self.replay(transcript if self.replay_limit is None else transcript[-self.replay_limit:])
        if self.announce_setup:
            self._emit('status', f'Resumed “{target.label()}” · {sum(m["role"] == "user" for m in transcript)} prompts · '
                                 f'{sum(1 for p in self.sandbox.root.rglob("*") if not p.is_symlink() and p.is_file())} workspace files')
        self.changed()

    def replay(self, messages):
        user = None
        for index, message in enumerate(messages):
            if message['role'] == 'user':
                user = index
                self._emit('user', message['content'])
            elif message['role'] == 'assistant':
                if message.get('reasoning'):
                    self._emit('thinking', message['reasoning'])
                    self._emit('end')
                if message.get('content'):
                    self._emit('final', message['content'])
                    if self.on_reply and user is not None and not message.get('tool_calls'):
                        self.on_reply(user)
                for call in message.get('tool_calls', ()):
                    self._emit('tool', f"{call['name']} {json.dumps(call['arguments'], ensure_ascii=False)}")
            elif message['role'] == 'tool':
                self._emit('observation', ('Error ' if message['content'].startswith('Error') else 'OK ') + message['content'])

    def regenerate(self, index: int, prompt: str):
        """Branch before the selected prompt. Keep the original transcript, votes and files intact."""
        self.check_cancel()
        original, history = self.session, self.messages
        prefix = original.data['transcript'][:index]
        branch = S.Session.new(self.model_name, self.provider, self.settings())
        branch.data.update(transcript=prefix, prefix=index, family=original.family, parent=original.id,
                           feedback={k: v for k, v in original.data.get('feedback', {}).items() if int(k) < index})
        # Keep the original sandbox alive until the new answer has been saved. A stopped or
        # failed generation must put the original chat back, including tool side effects.
        old_stack, old_sandbox = self.stack, self.sandbox
        original.save()
        with ExitStack() as stack:
            sandbox = stack.enter_context(workspace(self.task, root=branch.workspace(old_sandbox.root),
                                                    interactive=True, public_web=self.web, seed=False))
            self.stack, self.sandbox, self.session = stack.pop_all(), sandbox, branch
        success = False
        try:
            if self.backend:
                self.backend.reset()
            self.messages = [history[0], *prefix]
            self.set_interaction(self.interaction)
            self._retain()
            self._emit('clear')
            self.replay(prefix)
            self._emit('user', prompt)
            success = self.turn(prompt, retry=True)
        finally:
            if success:
                old_stack.close()
                branch.select_version()
            else:
                self.stack.close()
                self.stack, self.sandbox, self.session, self.messages = old_stack, old_sandbox, original, history
                self._emit('clear')
                self.replay(original.data['transcript'])
                branch.delete()
                self._emit('status', 'No new answer saved. The original chat is still open.')
            self.changed()

    # ---- input --------------------------------------------------------------------------------------------------------
    def handle(self, text: str):
        """Run one submitted line: a command or a prompt for the model."""
        self.check_cancel()
        text = text.strip()
        if not text:
            return
        self._emit('user', text)
        if text.startswith('/'):
            try:
                prompt = self.command(text)
            except (HarnessError, OSError, LookupError) as error:
                self._emit('error', str(error) or 'Canceled.')
                return
            if not prompt:
                return
            text = prompt
        self.turn(text)

    def turn(self, prompt: str, *, retry=False):
        self.check_cancel()
        if self.backend is None:
            self.load_local()
        # Written anew for every message, so an edit to Soul.md or a new knowledge file counts at once.
        self.messages[0] = {'role': 'system', 'content': self._system()}
        previous = len(self.messages)
        self.messages.append({'role': 'user', 'content': prompt})
        self.busy = 'Thinking' if self.mode != 'off' else 'Working'
        self.changed()
        try:
            self.check_cancel()
            if self.interaction == 'dungeon':
                # Story text is never dispatched as a tool call, even after changing modes.
                story = [row for row in self.messages if row['role'] != 'tool' and not row.get('tool_calls')]
                def story_progress(kind, value):
                    self.check_cancel()
                    if kind not in ('reply', 'promote'):
                        self._progress(kind, value)

                options = {'story': True} if self.provider == 'local' else {}
                reply = self.backend.complete(story, self.mode, min(self.budget or 224, 224), story_progress,
                                              tools=False, **options)
                if reply.calls or not reply.content.strip():
                    raise HarnessError('No story turn was returned. Try describing your next action.')
                answer, usage = story_scene(reply), reply.usage
                if self.live:
                    self._progress('reply', answer)
                self.messages.append({'role': 'assistant', 'content': answer, 'reasoning': reply.reasoning,
                                      'effort': self.mode if reply.reasoning else 'off'})
            else:
                answer, usage = interactive_turn(self.backend, self.sandbox, self.messages, self.mode, self.budget,
                                                 self.args.max_turns, self._progress, check_cancel=self.check_cancel)
                answer, usage = self._second_try(prompt, previous, answer, usage)
            self.check_cancel()
            if not self.live:
                self._emit('final', CONTROL.sub('', answer))
            self.generated += usage.get('completion_tokens', 0)
            new = self.messages[previous:]
            self._retain()
            self.session.data['model'], self.session.data['provider'] = self.model_name, self.provider
            # Saved chats can be shared, so they keep only the standard part of the prompt.
            self.session.data['system'] = self.messages[0]['content'].partition(library.MARK)[0]
            if self.sandbox.personal:
                self.session.data['personal'] = True
            index = len(self.session.data['transcript'])
            self.session.record(new, self.messages[1:], self.settings())
            if self.on_reply:
                self.on_reply(index)
            return True
        except (HarnessError, KeyboardInterrupt) as error:
            self._emit('end')
            del self.messages[previous:]
            if isinstance(error, Interrupted):
                if not retry:
                    self._emit('status', 'Stopped.')
                return False
            if retry:
                raise
            self._emit('error', str(error) or 'Canceled.')
        finally:
            self.busy = ''
            self.changed()

    def _second_try(self, prompt, previous, answer, usage):
        """Local MP-02 sometimes answers a question with its stock introduction when it sees the tool instructions.
        Ask once more without them; keep the first reply if the second attempt is no better."""
        if (self.provider != 'local' or not INTRODUCTION.search(answer) or ABOUT_MODEL.search(prompt)
                or any(m.get('tool_calls') for m in self.messages[previous + 1:])):
            return answer, usage
        self._emit('status', 'MP-02 replied with its introduction, so it was asked again without the tool instructions.')
        try:
            retry = self.backend.complete(self.messages[1:previous + 1], self.mode, self.budget, self._progress)
        except Interrupted:
            raise
        except HarnessError as error:
            self._emit('end')
            self._emit('status', f'Second attempt failed ({error}); keeping the first reply.')
            return answer, usage
        self._emit('end')
        if retry.calls or not retry.content.strip() or INTRODUCTION.search(retry.content):
            self._emit('status', 'The second attempt was no better; keeping the first reply.')
            return answer, usage
        self.messages[previous + 1:] = [{'role': 'assistant', 'content': retry.content,
                                         'effort': self.mode if retry.reasoning else 'off', 'reasoning': retry.reasoning}]
        totals = {key: usage.get(key, 0) + retry.usage.get(key, 0) for key in {*usage, *retry.usage}}
        return retry.content, totals

    def _progress(self, kind, value):
        self.check_cancel()
        if kind == 'busy':              # a file is being drafted: say so, its text is shown once it is saved
            self.busy = value
            self.changed()
            return
        if kind in ('thinking', 'reply', 'promote') and not self.live:
            return
        if kind == 'thinking':
            self.busy = 'Thinking'
        elif kind == 'reply':
            self.busy = 'Writing'
        elif kind == 'tool':
            self.busy = 'Running ' + value.split(' ', 1)[0]
        self._emit(kind, value)

    def _retain(self):
        if self.memory == 'all':
            return
        users = [i for i, row in enumerate(self.messages) if row['role'] == 'user']
        if users and self.memory == '1':
            self.messages[:] = [*self.messages[:1], *self.messages[users[-1]:]]
        elif self.memory == 'off':
            del self.messages[1:]
