"""The sidebar's list of saved chats and the versions of each one."""

from __future__ import annotations

import threading

import sessions as S


class SessionCatalog:
    """Keep sidebar and branch metadata in memory, without caching conversations."""

    def __init__(self):
        self.cache = {}
        self.lock = threading.Lock()

    def groups(self):
        with self.lock:
            current = {}
            for path in S.SESSIONS.glob('*.json'):
                try:
                    stat = path.lstat()
                    stamp = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
                    cached, row = self.cache.get(path, (None, None))
                    if stamp != cached:
                        session = S.Session.load(path)
                        data = session.data
                        row = {'id': session.id, 'family': session.family, 'title': session.label(),
                               'updated': data.get('updated', ''), 'created': data.get('created', ''),
                               'model': data.get('model', ''), 'parent': data.get('parent'),
                               'prefix': int(data.get('prefix', 0)),
                               'story': S.is_story(data)}
                    current[path] = (stamp, row)
                except (OSError, ValueError, KeyError, TypeError, AttributeError):
                    continue
            self.cache = current
            groups = {}
            for _, row in current.values():
                groups.setdefault(row['family'], []).append(row)
            for family, rows in groups.items():
                rows.sort(key=lambda r: (r['id'] != family, r['created'], r['id']))
            return groups

    @staticmethod
    def navigation(rows, active):
        """A fork belongs to the prompt where it diverged, not every reply in its transcript."""
        root = rows[0]['id']
        paths = {root: ()}
        choices = {}
        legacy = {}

        def transcript(key):
            if key not in legacy:
                legacy[key] = S.Session.load(S.SESSIONS / (key + '.json')).data['transcript']
            return legacy[key]

        for row in rows[1:]:
            key, cut, parent = row['id'], row['prefix'], row['parent']
            if cut and parent not in paths:
                # Older versions recorded only the copied prefix and family.
                prefix = transcript(key)[:cut]
                parent = next((p for p in reversed(paths) if transcript(p)[:cut] == prefix), None)
                if parent is None:
                    cut = 0  # the original ancestor may already have been deleted
            inherited = tuple(step for step in paths.get(parent, ()) if step[0] < cut)
            original = inherited[-1][1] if inherited else root
            choices.setdefault((inherited, cut), [original]).append(key)
            paths[key] = (*inherited, (cut, key))

        path = paths[active]
        result = {}
        for (inherited, cut), options in choices.items():
            if tuple(step for step in path if step[0] < cut) != inherited:
                continue
            selected = dict(path).get(cut, options[0])
            i = options.index(selected)
            result[str(cut)] = {'number': i + 1, 'total': len(options),
                                'previous': options[i - 1] if i else '',
                                'next': options[i + 1] if i + 1 < len(options) else ''}
        return result

    def rows(self, active=None):
        result = []
        for family, rows in self.groups().items():
            first = rows[0]
            latest = max(rows, key=lambda row: (row['updated'], row['id']))
            item = {'id': first['id'], 'family': family, 'title': first['title'], 'count': len(rows),
                    'updated': latest['updated'], 'model': latest['model'], 'story': first['story']}
            if len(rows) > 1 and any(row['id'] == active for row in rows):
                item['active'] = active
                item['versions'] = self.navigation(rows, active)
            result.append(item)
        return sorted(result, key=lambda row: (row['updated'], row['id']), reverse=True)
