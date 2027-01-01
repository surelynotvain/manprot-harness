"""Constants that several parts of the harness share."""

from pathlib import Path
import re

ENGINE = Path(__file__).resolve().parent
MODES = ('off', 'low', 'medium')                # thinking effort
# Added to the system prompt of a chat whose web access is off; never present when it is on, so that prompt is
# unchanged. Connected providers are then not offered the web tools either.
WEB_OFF_NOTE = ('\n\nWeb access is off in this chat. Answer from what you know, and say when something may be '
                'out of date or would need a web search.')
# Begins the part of the system prompt about the model's own Linux, see testground.py.
LINUX_MARK = '\n\nYou have a small Linux computer of your own:'
WEB_TOOLS = ('web_search', 'web_fetch')
CONTROL = re.compile(r'[\x00-\x08\x0b-\x1f\x7f-\x9f]')
