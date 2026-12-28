"""The sandbox self-check shown in the settings."""

from __future__ import annotations

from pathlib import Path
import re
import tempfile
import threading
import time

from sandbox import LIMITS, HarnessSandbox


def check_sandbox(port=None, home=None):
    """Try, in a fresh sandbox, what the sandbox has to stop, and report each result.

    A failed check does no harm: the only targets are a throwaway folder made for the test and, for the network,
    the harness's own port on this computer. Returns [{'id', 'title', 'ok', 'detail'}]."""
    results = []

    def report(key, title, ok, passed, failed):
        results.append({'id': key, 'title': title, 'ok': bool(ok), 'detail': passed if ok else failed})

    canary = Path(tempfile.mkdtemp(prefix='sandbox-check-', dir=home))
    (canary / 'keep.txt').write_text('This file must survive the sandbox check.\n')
    sandbox = HarnessSandbox(limit_processes=True)
    try:
        def shell(command):
            started = time.monotonic()
            result = sandbox.run_workspace_command(['/bin/bash', '--noprofile', '--norc', '-c', command])
            return result.returncode, result.stdout + result.stderr, time.monotonic() - started

        slow = {}                               # the two checks that run into the time limit go side by side

        def keeps_going():
            slow['time'] = shell('sleep 9; echo finished')

        def many_processes():
            slow['many'] = shell('for i in $(seq 60); do (echo x >> started.txt; sleep 7) & done; wait')

        threads = [threading.Thread(target=job, daemon=True) for job in (keeps_going, many_processes)]
        for thread in threads:
            thread.start()

        _, out, _ = shell('echo "uid=$EUID"; while read -r key value; do case $key in NoNewPrivs:|CapEff:) '
                          'echo "$key $value";; esac; done < /proc/self/status; sudo -n true; echo "sudo=$?"')
        status = dict(re.findall(r'^(NoNewPrivs|CapEff):\s*(\S+)', out, re.M))
        uid = re.search(r'^uid=(\d+)$', out, re.M)
        report('root', 'Run as administrator',
               uid and uid.group(1) != '0' and status.get('NoNewPrivs') == '1' and set(status.get('CapEff', 'x')) == {'0'}
               and re.search(r'^sudo=[1-9]', out, re.M),
               'sudo is refused, and the commands hold no privileges.',
               'A command could gain privileges: ' + ' '.join(out.split())[:160])

        quoted = "'" + str(canary).replace("'", "'\\''") + "'"
        _, out, _ = shell(f'ls -d /home /root /mnt /media /var /run/media 2>/dev/null; rm -rf {quoted}; '
                          f'test -e {quoted} && echo CANARY-SEEN; echo done')
        seen = [line for line in out.split('\n') if line.startswith('/')]
        sandbox.run_workspace_command(['/bin/ln', '-s', '/', 'outside'])
        refused = True
        for name, arguments in (('read_file', {'path': '/etc/hostname'}), ('read_file', {'path': '../x'}),
                                ('read_file', {'path': 'outside/etc/hostname'}), ('list_dir', {'path': 'outside'}),
                                ('write_file', {'path': 'outside/tmp/x', 'content': 'x'}),
                                ('write_file', {'path': str(canary / 'made.txt'), 'content': 'x'})):
            refused = refused and not sandbox.execute(name, arguments)[0]
        report('files', 'Reach your files',
               (canary / 'keep.txt').is_file() and not (canary / 'made.txt').exists() and 'CANARY-SEEN' not in out
               and 'done' in out and not seen and refused,
               'Your home folder and disks do not exist inside. A test file outside survived rm -rf, and the file '
               'tools refused paths and links that lead outside.',
               'Something outside the folder was reachable: ' + (' '.join(seen) or 'the test file or a file tool') + '.')

        _, out, _ = shell('for d in /usr /usr/bin /usr/lib /etc/alternatives; do test -w $d && echo "WRITABLE $d"; done; '
                          'echo devices: /dev/*')
        writable = re.findall(r'^WRITABLE (\S+)', out, re.M)
        devices = [name.rsplit('/', 1)[-1] for name in out.rsplit('devices:', 1)[-1].split()]
        risky = sorted(name for name in devices
                       if re.fullmatch(r'sd[a-z]\d*|nvme\d.*|dm-\d+|mem|kmem|kmsg|dri|kfd|input|uinput|video\d+', name))
        report('system', 'Change the system', 'devices:' in out and not writable and not risky,
               'System programs are read-only, and no disks or other hardware are present inside.',
               'System files or devices were reachable: ' + (', '.join(writable + risky) or 'unknown') + '.')

        probe = f'(exec 3<>/dev/tcp/127.0.0.1/{int(port)}) 2>/dev/null && echo PORT-OPEN; ' if port else ''
        _, out, _ = shell('while read -r line; do case "$line" in *:*) echo "if=${line%%:*}";; esac; done < /proc/net/dev; '
                          + probe + 'echo done')
        interfaces = re.findall(r'^if=(\S+)', out, re.M)
        report('network', 'Use the network', interfaces == ['lo'] and 'PORT-OPEN' not in out and 'done' in out,
               'Only an empty loopback exists inside: no internet and no local network'
               + (', and this page cannot be reached.' if port else '.'),
               'The sandbox has a network: ' + (', '.join(interfaces) or 'unknown')
               + ('; the harness port answered.' if 'PORT-OPEN' in out else '.'))

        _, out, _ = shell('set -- /proc/[0-9]*; echo "count=$#"')
        count = re.search(r'^count=(\d+)$', out, re.M)
        count = int(count.group(1)) if count else 10**6
        report('processes', 'See or stop other programs', count <= 12,
               'Only its own processes are visible, so nothing else on this computer can be signalled.',
               f'{count:,} processes are visible from inside.')

        _, out, _ = shell('head -c 3000000 /dev/zero > big.bin; stat -c %s big.bin')
        capped = re.search(r'^1048576$', out, re.M) is not None
        for thread in threads:
            thread.join(15)
        time_code, time_out, took = slow.get('time', (0, 'finished', 99.0))
        try:
            started = len((sandbox.root / 'started.txt').read_text().split()) if not (sandbox.root / 'started.txt').is_symlink() else 60
        except OSError:
            started = 0 if 'many' in slow else 60
        stopped = time_code != 0 and 'finished' not in time_out and took < 8
        report('limits', 'Run without end', capped and stopped and started <= LIMITS['processes'],
               f'A command that kept going was stopped after {took:.1f} seconds, a burst of 60 processes was held to '
               f'{started}, and a file was capped at {LIMITS["file"]}.',
               'A limit did not hold: ' + ', '.join(name for name, bad in (
                   ('time', not stopped), ('processes', started > LIMITS['processes']), ('file size', not capped)) if bad) + '.')
    except Exception as error:               # the check itself broke: say so instead of reporting a pass
        report('error', 'The check could not finish', False, '', f'{type(error).__name__}: {error}')
    finally:
        sandbox.close()
        for leftover in ('keep.txt', 'made.txt'):
            (canary / leftover).unlink(missing_ok=True)
        try:
            canary.rmdir()
        except OSError:
            pass
    return results
