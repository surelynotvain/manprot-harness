"""A small Fedora Linux of the model's own, for the commands it runs (Settings, Developer).

Everything in it lives in one disk file of the size the user chose, so it can never take more than that. Podman runs
each command in it without administrator rights: the command is root in there and an ordinary user outside. Programs
and files stay for the next command. The open chat's folder is at /work; nothing else of the computer is in there."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
import urllib.request
import uuid

from common import LINUX_MARK
from providers import HarnessError
import sessions as S

SIZES = (2, 4, 8, 16, 32)               # GB of disk
MEMORY = (1, 2, 4, 8)                   # GB for one command
SECONDS, LONG = 20, 300                 # for one command, and for one that installs programs
INSTALLS = re.compile(r'\b(?:dnf|pip3?|npm|cargo|rpm)\b')
KEPT = 24_000                           # characters kept of each output
FOLDER = '/work'
REGISTRY = 'https://registry.fedoraproject.org/v2/fedora/'
LAYER = re.compile(r'application/vnd\.oci\.image\.layer\.v1\.tar\+gzip')
PROGRAMS = ('python3', 'python3-pip', 'gcc', 'make', 'git-core', 'which', 'less', 'findutils', 'procps-ng', 'diffutils',
            'unzip', 'file', 'patch')
NEEDS = {'podman': 'podman', 'pasta': 'passt', 'fuse2fs': 'e2fsprogs', 'mkfs.ext4': 'e2fsprogs', 'resize2fs': 'e2fsprogs',
         'dumpe2fs': 'e2fsprogs', 'e2fsck': 'e2fsprogs', 'fusermount3': 'fuse3', 'flock': 'util-linux', 'nsenter': 'util-linux', 'ip': 'iproute', 'tar': 'tar'}
SYNC = ('fsync', 'fdatasync', 'sync', 'syncfs', 'sync_file_range', 'msync')
SECCOMP = Path('/usr/share/containers/seccomp.json')

# dnf takes the nearest mirror even when it is down, unless it may look for a fast one.
DNF = '''[main]
gpgcheck=True
install_weak_deps=False
max_parallel_downloads=10
fastestmirror=True
timeout=6
minrate=50k
tsflags=nodocs
'''

# Runs inside `podman unshare`: mount the disk, run one command, unmount. One command at a time may use the disk; the
# program that serves it holds the second lock for as long as it lives, so the disk is never opened twice.
TURN = r'''
disk=$1 mnt=$2 locks=$3 routes=$4; shift 4
exec 9>"$locks.turn"; flock -w 30 9 || { echo 'Another chat is using the Linux space.' >&2; exit 125; }
mountpoint -q "$mnt" && fusermount3 -uz "$mnt"
exec 8>"$locks.disk"; flock -w 15 8 || { echo 'The disk of the Linux space is still in use.' >&2; exit 125; }
e2fsck -p "$disk" >/dev/null 2>&1; [ $? -lt 4 ] || e2fsck -fy "$disk" >/dev/null 2>&1
fuse2fs -o rw,allow_other,noatime,cache_size=128M "$disk" "$mnt" >/dev/null 2>&1 9>&- || { echo 'The disk of the Linux space could not be opened.' >&2; exit 125; }
exec 8>&-
if [ "$2" = run ]; then "$@" 9>&-; code=$?
else            # with internet: close the way to the home network before anything of the model runs
  code=125 name=$4
  if "$@" >/dev/null 9>&- && podman init "$name" >/dev/null 9>&- && pid=$(podman inspect -f '{{.State.Pid}}' "$name") &&
     nsenter --net="/proc/$pid/ns/net" bash -c "$routes" routes $(ip -4 -o addr show | sed 's/.* inet \([0-9.]*\).*/\1/')
  then podman start -a "$name" 9>&-; code=$?
  else echo 'The internet could not be limited to public addresses, so the command was not run.' >&2; podman rm -f "$name" >/dev/null 2>&1
  fi
fi
fusermount3 -u "$mnt" || fusermount3 -uz "$mnt"
exec 8>"$locks.disk"; flock -w 30 8
exit $code
'''

# In the network of a container that has not started yet. Only public addresses are left, and the name server that podman
# provides. The addresses of this computer are the arguments. Root in the container has no right to change routes.
ROUTES = r'''
set -e
ip route add 169.254.1.1 $(ip -4 route show default | head -1 | grep -o 'via [^ ]* dev [^ ]*')
for net in $(ip -4 route show scope link | grep -oE '^[0-9][0-9./]+'); do ip route del "$net"; ip route add unreachable "$net"; done
for net in 0.0.0.0/8 10.0.0.0/8 100.64.0.0/10 169.254.0.0/16 172.16.0.0/12 192.168.0.0/16 198.18.0.0/15 224.0.0.0/3 "$@"; do
  ip route replace unreachable "$net"
done
'''

# Also inside `podman unshare`, where the files keep their owners.
BUILD = r'''
set -e
step=$1 root=$2; shift 2
case $step in
  unpack) rm -rf -- "$root"; mkdir -p "$root"; tar -xpf "$1" -C "$root"
          printf %s "$2" > "$root/etc/dnf/dnf.conf"; sed -i 's/^enabled=1/enabled=0/' "$root"/etc/yum.repos.d/*cisco* 2>/dev/null || true ;;
  pack)   mkfs.ext4 -q -F -m 0 -O ^has_journal -d "$root" "$1" ;;
  clear)  rm -rf -- "$root" ;;
esac
'''


def missing() -> list[str]:
    """The Fedora packages this computer would still need."""
    path = os.environ.get('PATH', '') + ':/usr/sbin:/sbin'
    return sorted({package for program, package in NEEDS.items() if not shutil.which(program, path=path)})


class Canceled(Exception):
    pass


class Output:
    """Reads a program's output to its end and keeps the beginning and the end of it."""
    def __init__(self, pipe):
        self.head, self.tail, self.dropped = b'', b'', False
        self.thread = threading.Thread(target=self._read, args=(pipe,), daemon=True)
        self.thread.start()

    def _read(self, pipe):
        with pipe:
            while block := pipe.read1(65536):
                room = KEPT - len(self.head)
                self.head += block[:max(0, room)]
                self.tail += block[max(0, room):]
                if len(self.tail) > KEPT:
                    self.tail, self.dropped = self.tail[-KEPT:], True

    def text(self):
        self.thread.join(timeout=5)
        middle = b'\n...[truncated]\n' if self.dropped else b''
        return (self.head + middle + self.tail).decode('utf-8', 'replace').replace('\r\n', '\n')


class TestGround:
    __test__ = False                    # not a test, whatever its name says

    def __init__(self, changed=lambda: None):
        self.changed = changed
        self.home = S.HOME / 'linux'
        self.image, self.info = self.home / 'disk.img', self.home / 'linux.json'
        self.missing = missing()
        self.memory, self.internet = 2, False
        self.busy, self.done, self.problem = '', None, ''        # of the setup: what it does, 0 to 1, what went wrong
        self.canceled = threading.Event()
        self.thread = self.child = None
        self.facts = {}
        self.look()

    # ---- state -------------------------------------------------------------------------------------------------------
    @property
    def ready(self) -> bool:
        return bool(self.facts) and not self.busy and not self.missing

    def look(self):
        """Read what the disk holds. Only right while nothing runs in it."""
        try:
            facts = json.loads(self.info.read_text())
            head = self._quiet(['dumpe2fs', '-h', self.image])
            rows = dict(re.findall(r'^(Block count|Free blocks|Block size):\s+(\d+)', head, re.M))
            facts['used'] = (int(rows['Block count']) - int(rows['Free blocks'])) * int(rows['Block size'])
        except (OSError, ValueError, KeyError, HarnessError):
            facts = {}
        self.facts = facts

    def state(self) -> dict:
        return {'missing': self.missing, 'ready': self.ready, 'busy': self.busy, 'done': self.done, 'problem': self.problem,
                'size': self.facts.get('size'), 'used': self.facts.get('used'), 'version': self.facts.get('version'),
                'sizes': SIZES, 'memory': MEMORY, 'seconds': SECONDS, 'long': LONG}

    def note(self) -> str:
        """What the model is told about it."""
        version = self.facts.get('version') or ''
        net = (f' It has internet: install programs with "dnf install -y" or "pip install" ({LONG // 60} minutes).' if self.internet
               else ' It has no internet.')
        return (f'{LINUX_MARK} {version}, where run_shell is root. Commands start in {FOLDER}, which holds the files of this chat. '
                f'Other files and installed programs stay there too. A command has {SECONDS} seconds and no keyboard input.{net}')

    # ---- setting it up ------------------------------------------------------------------------------------------------
    def begin(self, text, work, *args):
        """Do something long with the disk in the background."""
        if self.busy:
            raise HarnessError('The Linux space is busy. Wait until it is done, or cancel.')
        if self.missing:
            raise HarnessError(f'This needs {", ".join(self.missing)}. On Fedora: sudo dnf install {" ".join(self.missing)}')
        self.canceled.clear()
        self._say(text)

        def run():
            problem = ''
            try:
                work(*args)
            except Canceled:
                pass
            except (HarnessError, OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
                problem = str(error).strip() or type(error).__name__
            self.look()
            self.busy, self.done, self.problem = '', None, problem
            self.changed()
        self.problem = ''
        self.thread = threading.Thread(target=run, daemon=True, name='linux-space')
        self.thread.start()

    def cancel(self):
        self.canceled.set()
        child = self.child
        if child is not None and child.poll() is None:
            child.terminate()

    def close(self):
        self.cancel()
        if self.thread is not None:
            self.thread.join(timeout=8)

    def setup(self, size):
        self._fits(size)
        if self.facts:
            raise HarnessError('The Linux space is already set up.')
        self.begin('Downloading Fedora', self._setup, size)

    def resize(self, size):
        if not self.facts:
            raise HarnessError('Set up the Linux space first.')
        if size == self.facts['size']:
            return
        self._fits(size, self.facts['size'])
        if size * 2**30 < self.facts['used'] * 1.1:
            raise HarnessError(f'It already holds {self.facts["used"] / 2**30:.1f} GB. Delete files in it first, or reset it.')
        self.begin('Changing the size', self._resize, size)

    def remove(self):
        self.begin('Deleting', self._remove)

    def _fits(self, size, now=0):
        if type(size) is not int or size not in SIZES:
            raise HarnessError(f'Choose {", ".join(map(str, SIZES[:-1]))} or {SIZES[-1]} GB.')
        free = shutil.disk_usage(S.private_dir(S.HOME)).free / 2**30
        if free < size - now + 2:
            raise HarnessError(f'This disk has {free:.0f} GB free, too little for a space of {size} GB.')

    def _setup(self, size):
        S.private_dir(self.home)
        build, packed, fresh = self.home / 'build', self.home / 'fedora.tar.gz', self.home / 'disk.new'
        try:
            self._download(packed)
            self._say('Unpacking Fedora')
            self._work([*self._inside(BUILD), 'unpack', build, packed, DNF])
            self._say('Installing Python, gcc and git')
            self._work(self._podman(f'manprot-setup-{uuid.uuid4().hex[:8]}', build, 600, internet=True)
                       + ['bash', '-c', f'dnf -y install {" ".join(PROGRAMS)} && dnf -q clean all'], self._installing)
            about = self._quiet([*self._inside('cat "$1/usr/lib/os-release"'), build])
            release = re.search(r'^VERSION_ID="?([\w.]+)', about, re.M)
            self._say('Making the disk')
            fresh.unlink(missing_ok=True)
            self._empty(fresh, size)
            self._work([*self._inside(BUILD), 'pack', build, fresh])
            fresh.replace(self.image)
            S.write_private(self.info, json.dumps({'size': size, 'version': 'Fedora Linux' + (f' {release[1]}' if release else ''),
                                                   'when': time.strftime('%Y-%m-%d %H:%M')}))
        finally:
            packed.unlink(missing_ok=True)
            fresh.unlink(missing_ok=True)
            if build.exists():
                subprocess.run([*self._inside(BUILD), 'clear', build], stdin=subprocess.DEVNULL, capture_output=True, timeout=120)

    @contextmanager
    def _alone(self):
        """No command of any open harness uses the disk meanwhile."""
        import fcntl
        with open(self.home / 'lock.turn', 'w') as turn, open(self.home / 'lock.disk', 'w') as disk:
            try:
                fcntl.flock(turn, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(disk, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise HarnessError('A command is still running in the Linux space. Try again when it is done.') from None
            yield

    def _resize(self, size):
        with self._alone():
            self._change(size)

    def _change(self, size):
        grow = size > self.facts['size']
        if grow:
            os.truncate(self.image, size * 2**30)
        check = self._run(['e2fsck', '-fy', self.image])
        if check.returncode >= 4:
            raise HarnessError('The disk of the Linux space is damaged. Reset it to start over.')
        self._work(['resize2fs', self.image, f'{size}G'])
        if not grow:
            os.truncate(self.image, size * 2**30)
        S.write_private(self.info, json.dumps({**{key: self.facts[key] for key in ('version', 'when') if key in self.facts}, 'size': size}))

    def _remove(self):
        with self._alone():
            for path in (self.info, self.image):
                path.unlink(missing_ok=True)

    def _download(self, target):
        """Fedora's own container image, one packed layer, checked against its published checksum."""
        manifest = json.loads(self._get('manifests/latest').read())
        if 'manifests' in manifest:
            machine = {'x86_64': 'amd64', 'aarch64': 'arm64'}.get(os.uname().machine, os.uname().machine)
            digest = next(row['digest'] for row in manifest['manifests'] if row['platform']['architecture'] == machine)
            manifest = json.loads(self._get(f'manifests/{digest}').read())
        layers = manifest['layers']
        if len(layers) != 1 or not LAYER.fullmatch(layers[0]['mediaType']):
            raise HarnessError('Fedora now publishes this image in another form, which the harness cannot read yet.')
        want, size, got, seen = layers[0]['digest'], layers[0]['size'], 0, hashlib.sha256()
        with self._get(f'blobs/{want}') as stream, open(target, 'wb') as file:
            while block := stream.read(1 << 20):
                self._check()
                file.write(block)
                seen.update(block)
                got += len(block)
                self._say('Downloading Fedora', got / size)
        if want != f'sha256:{seen.hexdigest()}':
            raise HarnessError('The download did not match Fedora’s published checksum. Try again.')

    def _get(self, path):
        self._check()
        accept = ', '.join(f'application/vnd.{kind}+json' for kind in (
            'oci.image.index.v1', 'oci.image.manifest.v1', 'docker.distribution.manifest.list.v2', 'docker.distribution.manifest.v2'))
        try:
            return urllib.request.urlopen(urllib.request.Request(
                REGISTRY + path, headers={'User-Agent': 'Manprot-Harness', 'Accept': accept + ', */*'}), timeout=20)
        except OSError as error:
            raise HarnessError(f'Fedora could not be downloaded: {getattr(error, "reason", error)}') from None

    def _installing(self, line):
        if step := re.match(r'\[ *(\d+)/(\d+)\]', line):
            self._say('Installing Python, gcc and git', int(step[1]) / max(1, int(step[2])))

    def _say(self, text, done=None):
        before = self.busy, None if self.done is None else int(self.done * 50)
        self.busy, self.done = text, done
        if before != (text, None if done is None else int(done * 50)):
            self.changed()

    def _check(self):
        if self.canceled.is_set():
            raise Canceled()

    # ---- running programs ----------------------------------------------------------------------------------------------
    @staticmethod
    def _environment():
        return {**os.environ, 'PATH': os.environ.get('PATH', '/usr/bin') + ':/usr/sbin:/sbin', 'LC_ALL': 'C.UTF-8'}

    def _run(self, command, **more):
        return subprocess.run([str(part) for part in command], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              env=self._environment(), timeout=600, **more)

    def _quiet(self, command):
        done = self._run(command)
        if done.returncode:
            raise HarnessError((done.stderr or done.stdout).strip()[-300:] or f'{command[0]} failed.')
        return done.stdout

    def _work(self, command, follow=None):
        """One step of the setup. follow sees each line it prints."""
        self._check()
        self.child = subprocess.Popen([str(part) for part in command], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True, errors='replace', env=self._environment())
        lines = []
        with self.child.stdout as stream:
            for line in stream:
                lines = [*lines[-20:], line]
                if follow:
                    follow(line)
        code = self.child.wait()
        self._check()
        if code:
            raise HarnessError(f'{self.busy} failed: ' + (' '.join(''.join(lines[-4:]).split())[-400:] or f'code {code}'))

    @staticmethod
    def _inside(script):
        return ['podman', 'unshare', 'bash', '-c', script, 'linux']

    @staticmethod
    def _empty(path, size):
        with open(path, 'xb') as file:
            file.truncate(size * 2**30)

    def _podman(self, name, root, seconds, internet, folder=None):
        command = ['podman', 'create' if internet and folder else 'run', '--name', name, '--rm', '--hostname', 'fedora', '--log-driver', 'none',
                   # This one is an ordinary user's container. SELinux does not let such a one use a disk file or your
                   # folder without relabeling them; the user namespace, seccomp and the missing mounts shut it in.
                   '--security-opt', 'label=disable', '--security-opt', 'no-new-privileges',
                   '--memory', f'{self.memory}g', '--memory-swap', f'{self.memory}g', '--pids-limit', '256', '--cpus', '4',
                   '--timeout', str(seconds), '--env', 'LC_ALL=C.UTF-8', '--env', 'HOME=/root',
                   '--network', 'pasta:-4,--map-guest-addr,none' if internet else 'none']
        if profile := self._profile():
            command += ['--security-opt', f'seccomp={profile}']
        if folder:
            command += ['--volume', f'{folder}:{FOLDER}:rw,nosuid,nodev', '--workdir', FOLDER]
        return [*command, '--rootfs', root]

    def _profile(self):
        """Podman's own list of allowed system calls, where asking to save to the disk at once does nothing. The disk is
        saved when a command ends, and installing programs takes half the time."""
        target = self.home / 'seccomp.json'
        try:
            if not target.exists() or target.stat().st_mtime < SECCOMP.stat().st_mtime:
                rules = json.loads(SECCOMP.read_text())
                for rule in rules['syscalls']:
                    rule['names'] = [name for name in rule['names'] if name not in SYNC]
                rules['syscalls'] = [{'names': list(SYNC), 'action': 'SCMP_ACT_ERRNO', 'errnoRet': 0, 'args': [], 'comment': '',
                                      'includes': {}, 'excludes': {}}, *(rule for rule in rules['syscalls'] if rule['names'])]
                S.write_private(target, json.dumps(rules))
            return target
        except (OSError, ValueError, KeyError):
            return None

    def run(self, command, folder, stopped=lambda: False, full=lambda: False):
        """Run a bash command for the model. stopped: the user pressed Stop. full: the chat's folder is too big.
        Returns (exit code, output, errors, why it was ended or '')."""
        if not self.ready:
            raise HarnessError('The Linux space is not ready.')
        seconds = LONG if self.internet and INSTALLS.search(command) else SECONDS
        name = f'manprot-{uuid.uuid4().hex[:12]}'
        mount = S.private_dir(self.home / 'mnt')
        line = [*self._inside(TURN), self.image, mount, self.home / 'lock', ROUTES,
                *self._podman(name, mount, seconds + 10, self.internet, folder), 'bash', '-c', command]
        child = subprocess.Popen([str(part) for part in line], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, env=self._environment())
        out, err = Output(child.stdout), Output(child.stderr)
        began, looked, why = time.monotonic(), 0.0, ''
        while child.poll() is None:
            time.sleep(.05)
            now = time.monotonic() - began
            if not why:
                if stopped():
                    why = 'stopped'
                elif now > seconds:
                    why = f'stopped at the limit of {seconds} seconds'
                elif now - looked > 2:
                    looked = now
                    if full():
                        why = 'stopped because the folder of this chat was full'
                if why:
                    looked = 0.0
            if why and now - looked > 1:        # again each second: the container may only just be starting
                looked = now
                subprocess.run(['podman', 'kill', '--signal', 'KILL', name], stdin=subprocess.DEVNULL, capture_output=True, timeout=20)
        result = child.returncode, out.text(), err.text(), why
        self.look()
        return result
