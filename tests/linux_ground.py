"""Sets up a real Linux test ground in a scratch folder and tries it: python tests/linux_ground.py [folder to keep].
Needs podman and internet. Downloads about 170 MB and takes a minute or two."""
import http.server
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

keep = Path(sys.argv[1]) if len(sys.argv) > 1 else None
scratch = tempfile.TemporaryDirectory(prefix='manprot-linux-', dir='/var/tmp')
home = keep or Path(scratch.name)
os.environ['MANPROT_HARNESS_HOME'] = str(home)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from providers import HarnessError                  # noqa: E402
from sandbox import workspace                       # noqa: E402
import testground                                   # noqa: E402

told = []
ground = testground.TestGround(lambda: told.append(ground.busy))
def wait(what):
    began = time.monotonic()
    ground.thread.join()
    assert not ground.problem, ground.problem
    print(f'{what}: {time.monotonic() - began:.1f} s, {ground.facts}', flush=True)

if not ground.facts:
    ground.setup(4)
    wait('set up')
    assert 'Downloading Fedora' in told and 'Installing Python, gcc and git' in told, told
assert ground.ready and not (home / 'linux/build').exists()
again = testground.TestGround()
assert again.ready and again.facts == ground.facts

with workspace(interactive=True) as box:
    box.linux = ground
    def shell(command):
        began = time.monotonic()
        ok, out = box.execute('run_shell', {'command': command})
        print(f'{time.monotonic() - began:5.1f} s  {command[:150]}  ->  {out[:200]!r}', flush=True)
        return ok, out
    box.execute('write_file', {'path': 'hi.py', 'content': 'import os\nprint("hello from", os.getcwd(), os.getuid())\n'})
    ok, out = shell('python3 hi.py && grep ^ID= /etc/os-release && echo kept > /root/note')
    assert ok and 'hello from /work 0' in out and 'ID=fedora' in out, out
    ok, out = shell('cat /root/note; printf "int main(){return 7;}" > a.c && gcc a.c -o a && ./a; echo code $?; ls /home /mnt /run/media 2>&1')
    assert 'kept' in out and 'code 7' in out and os.environ.get('USER', 'nobody') + '\n' not in out, out
    assert (box.root / 'a.c').stat().st_uid == os.getuid()
    ok, out = shell('echo bad >&2; exit 3')
    assert not ok and 'exit_code=3' in out and 'stderr:\nbad' in out, out

    # A server on this computer must stay out of reach, with and without internet.
    server = http.server.ThreadingHTTPServer(('0.0.0.0', 0), http.server.SimpleHTTPRequestHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    here = subprocess.run(['hostname', '-I'], capture_output=True, text=True).stdout.split()
    here = ' '.join(ip for ip in here if ':' not in ip)
    router = subprocess.run("ip -4 route show default | sed 's/.*via \\([^ ]*\\).*/\\1/' | head -1", shell=True, capture_output=True, text=True).stdout.strip()
    tries = f'for h in 127.0.0.1 10.0.2.2 169.254.1.1 169.254.1.2 host.containers.internal {here}; do curl -s -o /dev/null --max-time 2 http://$h:{port}/ && echo REACHED $h; done; for p in 53 80 443; do timeout 2 bash -c "exec 3<>/dev/tcp/{router}/$p" 2>/dev/null && echo REACHED the router; done; curl -sI --max-time 6 https://fedoraproject.org | head -1'
    ok, out = shell(tries)
    assert 'REACHED' not in out and 'HTTP/' not in out, out
    ground.internet = True
    ok, out = shell(tries)
    assert 'REACHED' not in out and 'HTTP/' in out, out
    ok, out = shell('dnf install -y tree 2>&1 | tail -1; tree --version')
    assert ok and 'tree v' in out, out
    ground.internet = False
    server.shutdown()

    ok, out = shell('yes | head -c 300000000; echo end')               # much output: nothing fills up
    assert 'truncated' in out and len(out) < 4100, out
    stop = threading.Event()
    box.stopped = stop.is_set
    threading.Timer(1.5, stop.set).start()
    began = time.monotonic()
    ok, out = shell('sleep 50')
    assert not ok and 'note: the command was stopped.' in out and time.monotonic() - began < 8, out
    box.stopped = lambda: False
    testground.SECONDS = 2
    ok, out = shell('echo before; sleep 50')
    assert 'limit of 2 seconds' in out and 'before' in out, out
    testground.SECONDS = 20
    ground.memory = 1
    ok, out = shell('python3 -c "x = bytearray(3 << 30)"')
    assert not ok and 'over 1 GB of memory' in out, out
    ok, out = shell(':(){ :|:& };:; sleep 1; echo alive')               # too many processes: only this command suffers
    ok, out = shell('head -c 400000000 /dev/zero > big; sleep 9; ls -l big')
    assert sum(f.stat().st_size for f in box.root.rglob('*') if f.is_file()) < 256 << 20, out
    ok, out = shell('ls /root; tree --version | head -1')
    assert 'note' in out and 'tree v' in out, out

for size in (8, 2):
    ground.resize(size)
    wait(f'{size} GB')
    assert ground.facts['size'] == size and ground.image.stat().st_size == size << 30
testground.SECONDS = 60                             # filling the disk takes a while
with workspace(interactive=True) as box:
    box.linux = ground
    ok, out = box.execute('run_shell', {'command': 'cat /root/note; df -h / | tail -1; head -c 2500000000 /dev/zero > /root/big; ls -l /root/big; rm /root/big'})
    print(out)
    assert 'kept' in out and '2.0G' in out and 'No space left' in out, out
if keep is None:
    ground.remove()
    wait('deleted')
    assert not ground.ready and not ground.image.exists()
print('Linux test ground OK')
