"""The slash commands of a chat, in the line mode and in the page's command menu."""

from __future__ import annotations

import re

from common import CONTROL, MODES
from prompts import system_prompt
from providers import HarnessError, PROVIDERS, Teacher, key_from_environment
from rl.tasks import make_task
from sandbox import export_workspace
import sessions as S
import share


# name, arguments, description (shown in /help and the command menu)
COMMANDS = [
    ('/help', '', 'Show the commands'),
    ('/new', '', 'Start a new session with its own empty workspace'),
    ('/clear', '', 'Clear the chat and start a new session'),
    ('/reset', '', 'Start a new session with a fresh workspace'),
    ('/sessions', '', 'Browse saved sessions'),
    ('/resume', '[N|ID]', 'Resume a saved session (newest first)'),
    ('/rename', 'NAME', 'Name the current session'),
    ('/send-data', '[all|N|ID…]', 'Share sessions with the Manprot team (public pull request)'),
    ('/think', '[off|low|medium]', 'Show or set thinking effort'),
    ('/memory', '[off|1|all]', 'Keep zero, one, or all previous exchanges in context'),
    ('/tokens', '[unlimited|N]', 'Clear or set the generation cap'),
    ('/generation', '[live|final]', 'Stream replies or show only the finished reply'),
    ('/web', '[on|off]', 'Turn web search and page reading on or off'),
    ('/connect', 'PROVIDER MODEL', 'Use an OpenRouter, OpenCode Go or local Unsloth Studio model (new session)'),
    ('/local', '', 'Switch back to the local MP-02 checkpoint (new session)'),
    ('/workspace', '', 'List files in the sandbox'),
    ('/task', 'SEED', 'Run a generated coding task in a fresh workspace'),
    ('/export', 'DIRECTORY', 'Save workspace text files to a new directory'),
    ('/exit', '', 'Close the harness'),
]


class Commands:
    """The part of Chat that carries out commands."""

    def command(self, text: str):
        parts = text.split(maxsplit=2)
        name, args = parts[0], parts[1:]
        if name == '/exit' and not args:
            self.closed = True
        elif name == '/help' and not args:
            width = max(len(f'{n} {a}'.strip()) for n, a, _ in COMMANDS)
            lines = [f'  {f"{n} {a}".strip():<{width}}  {d}' for n, a, d in COMMANDS]
            self.say('Commands\n' + '\n'.join(lines) + f'\n\nSessions are saved in {S.SESSIONS}.')
        elif name == '/think':
            if args and (len(args) != 1 or args[0] not in MODES):
                raise HarnessError('Usage: /think off|low|medium')
            if args and not self.dev:
                raise HarnessError('Thinking is part of Developer mode. Turn it on in Settings, under Developer.')
            if args:
                self.mode = args[0]
            self.say(f'Thinking {self.effort}.' + self.thinking_note())
        elif name == '/generation' and (not args or args[0] in ('live', 'final')):
            if args:
                self.live = args[0] == 'live'
            self.say(f'Generation display: {"live" if self.live else "final"}.')
        elif name == '/tokens':
            if args == ['unlimited']:
                self.budget = None
            elif len(args) == 1 and re.fullmatch(r'[1-9][0-9]{0,8}', args[0]):
                self.budget = int(args[0])
            elif args:
                raise HarnessError('Usage: /tokens unlimited|NUMBER')
            self.say(f'Generation cap: {self.budget if self.budget else "unlimited (model limits apply)"}.')
        elif name == '/memory' and (not args or args[0] in ('off', '1', 'all')):
            if args:
                self.memory = args[0]
                self._retain()
            self.say(f'Memory: {self.memory} previous exchanges.')
        elif name == '/web' and (not args or args[0] in ('on', 'off')):
            if args:
                self.web = args[0] == 'on'
                self.sandbox.public_web = self.web and self.task is None
            self.say('Web search: on.' if self.sandbox.public_web else
                     'Web search: off. The model answers from what it knows.' if self.task is None else
                     'Web search: this task uses its own offline pages.')
        elif name == '/workspace' and not args:
            _, listing = self.sandbox.execute('list_dir', {'path': '.'})
            self.say(CONTROL.sub('', listing))
        elif name == '/connect' and len(args) == 2 and args[0] in PROVIDERS:
            self.switch_provider(self.connect(args[0], args[1]))
            self.say(f'Using {self.backend.model} through {self.backend.provider}. New session.')
        elif name == '/local' and not args:
            self.switch_provider(self.local)
            self.say('Using local MP-02. New session.')
        elif name == '/export' and args:
            dest = text.split(maxsplit=1)[1]
            self.say(f'Saved {export_workspace(self.sandbox, dest)} workspace files to {dest}.')
        elif name in ('/new', '/clear') and not args:
            self.new_session()
            self._emit('clear')
            self.say('New session with an empty workspace.')
        elif (name == '/reset' and not args) or (name == '/task' and len(args) == 1 and args[0].isdigit()):
            self.new_session(task=make_task(int(args[0])) if name == '/task' else None)
            self._emit('clear')
            if self.task:
                self.say(self.task.prompt)
                return self.task.prompt
            self.say('New session and fresh workspace.')
        elif name == '/sessions' and not args:
            rows = S.listing()
            self.say('\n'.join(rows) + '\n\nResume one with /resume N.' if rows else 'No saved sessions yet.')
        elif name == '/resume':
            if not args:
                rows = S.listing()
                if not rows:
                    raise HarnessError('No saved sessions yet.')
                choice = self.ask('\n'.join(rows) + '\nResume which session? (number or id, Enter cancels)', False).strip()
                if not choice:
                    return None
                args = [choice]
            self.session.save()
            self.resume(S.find(args[0]))
        elif name == '/rename' and args:
            self.session.data['title'] = text.split(maxsplit=1)[1].strip()[:120]
            self.session.save()
            self.say(f'Session renamed to “{self.session.label()}”.')
            self.changed()
        elif name == '/send-data':
            self.send_data(text.split()[1:])
        else:
            raise HarnessError('Unknown command or arguments. Type /help.')
        return None

    def switch_provider(self, backend):
        previous = self.backend
        self.backend = backend
        try:
            self.new_session()
        except Exception:
            self.backend = previous
            raise
        self._emit('clear')

    def connect(self, provider, model):
        key = key_from_environment(provider)
        if not key:
            key = self.ask(f'{provider} API key (not saved; Enter cancels)', True).strip()
        if not key:
            raise HarnessError('No API key was entered.')
        return Teacher(provider, model, key, check_cancel=self.check_cancel)

    def send_data(self, keys):
        self.session.save()
        if not keys:
            if not self.session.data['transcript']:
                raise HarnessError('This session is empty. Use /send-data N or /send-data all to share saved sessions.')
            chosen = [self.session]
        elif keys == ['all']:
            chosen = [s for s in S.recent() if not s.data.get('shared')]
        else:
            chosen = [S.find(k) for k in keys]
        summary = share.prepare(chosen, system_prompt(files=False))
        for session, reason in summary['skipped']:
            self.say(f'Skipping “{session.label()}”: {reason}.')
        if not summary['rows']:
            raise HarnessError('Nothing to share.')
        first = summary['rows'][0]['messages']
        sample = next((m['content'] for m in first if m['role'] == 'user'), '')[:200]
        self.say(f'Ready to share {len(summary["rows"])} conversation(s) · {summary["messages"]} messages · '
                 f'{summary["characters"]:,} characters\nFirst prompt: “{sample}”\n\n{share.consent_text(summary)}')
        answer = self.ask(f'Type share to publish to {share.REPO} (anything else cancels)', False)
        if answer.strip().lower() != 'share':
            self.say(f'Not shared. The preview stays at {summary["preview"]}.')
            return
        from huggingface_hub import get_token
        token = get_token() or self.ask('Hugging Face token with write access (used once, not saved; Enter cancels)', True).strip()
        if not token:
            raise HarnessError('No Hugging Face token. Run `hf auth login` or enter a token.')
        self.busy = 'Opening pull request'
        self.changed()
        try:
            url = share.upload(summary, token)
        except Exception as error:   # network or permission problems: keep the preview, explain
            raise HarnessError(f'Upload failed: {error}. The preview stays at {summary["preview"]}.') from None
        finally:
            self.busy = ''
            self.changed()
        self.say(f'Thank you! Opened {url}\nThe Manprot team reviews each pull request before using it.')
