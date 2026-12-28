"""Linux desktop lifecycle check. Run under Xvfb with a disposable home."""
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time


HERE = Path(__file__).resolve().parents[1]


def wait_for(predicate, timeout=12):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if result := predicate():
            return result
        time.sleep(0.05)
    raise AssertionError(f'Timed out waiting for {predicate.__name__}')


def units(scope, prop):
    result = subprocess.run(['systemctl', '--user', 'show', scope, '-p', prop, '--value'],
                            capture_output=True, text=True, timeout=3)
    return result.stdout.split()


def exercise(home, how):
    env = dict(os.environ, MANPROT_HARNESS_HOME=home, HIP_VISIBLE_DEVICES='', CUDA_VISIBLE_DEVICES='',
               QT_QPA_PLATFORM='xcb', QTWEBENGINE_CHROMIUM_FLAGS='--disable-gpu')
    # No weights needed. The startup self-check launches real, separately limited helpers.
    command = [HERE / 'launch.sh', 'desktop', '--device', 'cpu', '--no-web', '--release', Path(home) / 'absent']
    with subprocess.Popen(command, env=env) as gui:
        proc = Path(f'/proc/{gui.pid}')

        def find_group():
            assert gui.poll() is None, 'Launcher exited prematurely'
            path = (proc / 'cgroup').read_text().strip().partition('::')[2]
            if Path(path).name.startswith(r'app-manprot\x2dharness-') and path.endswith('.scope'):
                return Path('/sys/fs/cgroup') / path.lstrip('/')

        try:
            group = wait_for(find_group)

            def children():
                names = {}
                for pid in (group / 'cgroup.procs').read_text().split():
                    try:
                        names[pid] = Path(f'/proc/{pid}/comm').read_text().strip()
                    except FileNotFoundError:
                        continue
                assert gui.poll() is None
                return 'Manprot Model' in names.values() and 'QtWebEngineProc' in names.values()

            wait_for(children)
            assert (proc / 'comm').read_text().strip() == 'Manprot Harness'
            assert units(group.name, 'Description') == ['Manprot', 'Harness']

            def running_checks():
                checks = [name for name in units(group.name, 'BoundBy')
                          if name.endswith('.service') and (group.parent / name).is_dir()]
                checks = [name for name in checks if units(name, 'TasksMax') == ['24']
                          and units(name, 'MemoryMax') == [str(1 << 30)] and units(name, 'MemorySwapMax') == ['0']]
                if len(checks) >= 2:
                    return checks

            checks = wait_for(running_checks)
            gui.send_signal(how)
            code = gui.wait(timeout=14)
            assert code == (0 if how == signal.SIGTERM else -signal.SIGKILL), (how, code)

            def all_stopped():
                return not group.exists() and all(not (group.parent / name).exists() for name in checks)

            wait_for(all_stopped, 3)
            print(how.name, 'released the window, model, renderer and sandbox helpers')
        finally:
            if gui.poll() is None:
                gui.kill()


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as home:
        exercise(home, signal.SIGKILL)
        exercise(home, signal.SIGTERM)  # also verifies restart after a forced end
