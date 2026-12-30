"""Explicit mount-free task runtime for containers which deny mount(2).

PRoot supplies path translation, NOT the security boundary. The child still
enters a user namespace, loses all capabilities, and installs kernel Landlock
plus the legacy truncate seccomp filter before any Agent code executes.
The trusted scoring/controller processes never enter this task runtime.
"""
import argparse
import ctypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

PROTOCOL = 'landlock-proot-v1'
ROOT = Path(__file__).resolve().parents[2]


def selected():
    value = os.environ.get('OMNI4D_TASK_RUNTIME', 'bubblewrap')
    if value not in ('bubblewrap', PROTOCOL):
        raise ValueError('Unknown explicit task runtime: ' + value)
    return value


def runtime_root():
    return Path(os.environ.get('OMNI4D_PROOT_ROOT', ROOT/'.local/runtime-tools/proot-root')).resolve(strict=True)


def private_tmp(sandbox):
    """Host-only allocation/registry, outside the task's writable allowlist."""
    sandbox=Path(sandbox).resolve();policy=sandbox/'policy.json';alias=sandbox/'tmp'
    registry=ROOT/'.local/task_tmp_registry';registry.mkdir(parents=True,exist_ok=True)
    record=registry/(hashlib.sha256(str(policy).encode()).hexdigest()+'.json')
    if alias.is_symlink():
        value=json.loads(record.read_text());private=alias.resolve(strict=True)
        if value!=dict(policy=str(policy),private=str(private)):
            raise ValueError('Private task tmp registry changed')
        return private
    private=Path(tempfile.mkdtemp(prefix='omni-task-'))
    alias.rmdir();alias.symlink_to(private,target_is_directory=True)
    record.write_text(json.dumps(dict(policy=str(policy),private=str(private))))
    record.chmod(0o600)
    return private


def drop_capabilities():
    libc = ctypes.CDLL(None, use_errno=True)
    def check(result):
        if result < 0:
            number = ctypes.get_errno()
            raise OSError(number, os.strerror(number))
    # Lock NOROOT and NO_SETUID_FIXUP, then remove the bounding set too. UID 0
    # inside this namespace must not regain capabilities on the next exec.
    check(libc.prctl(28, 15, 0, 0, 0))
    for capability in range(64):
        if libc.prctl(23, capability, 0, 0, 0) >= 0:
            check(libc.prctl(24, capability, 0, 0, 0))
    class Header(ctypes.Structure):
        _fields_ = [('version', ctypes.c_uint32), ('pid', ctypes.c_int)]
    class Data(ctypes.Structure):
        _fields_ = [('effective', ctypes.c_uint32), ('permitted', ctypes.c_uint32), ('inheritable', ctypes.c_uint32)]
    check(libc.capset(ctypes.byref(Header(0x20080522, 0)), (Data*2)()))
    check(libc.prctl(38, 1, 0, 0, 0))
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith(('CapEff:', 'CapPrm:', 'CapInh:', 'CapBnd:')) and int(line.split()[1], 16):
            raise RuntimeError('Task capabilities were not fully dropped')


def launch(policy_path, access_file, command):
    policy_path, access_file = Path(policy_path).resolve(), Path(access_file).resolve()
    policy = json.loads(policy_path.read_text())
    policy.update(task_runtime=PROTOCOL, parent_user_namespace=os.readlink('/proc/self/ns/user'),
                  access_file=str(access_file), runtime_root=str(runtime_root()))
    policy_path.write_text(json.dumps(policy, indent=2))
    argv = ['unshare', '--user', '--map-root-user', '--propagation', 'unchanged',
            '--', sys.executable, '-B', str(Path(__file__).resolve()),
            '--stage', 'namespace', '--policy', str(policy_path), '--', *command]
    os.execvpe(argv[0], argv, os.environ)


def namespace(policy_path, policy, command):
    if os.readlink('/proc/self/ns/user') == policy['parent_user_namespace']:
        raise RuntimeError('Fresh task user namespace is missing')
    drop_capabilities()
    root = Path(policy['runtime_root'])
    proot = root/'usr/bin/proot'
    policy.update(namespace_launcher=str(proot),
        namespace_launcher_sha256=hashlib.sha256(proot.read_bytes()).hexdigest())
    policy_path.write_text(json.dumps(policy, indent=2))
    private = Path(policy['tmp']); private.mkdir(parents=True, exist_ok=True)
    # Keep PRoot's loader/glue and task sockets in this task's own temporary
    # directory. The independent, mandatory kernel seccomp truncation filter
    # also permits negative (invalid) syscall numbers used by the translator.
    os.environ.update(PROOT_TMP_DIR=str(private), PROOT_LOADER=str(root/'loader'))
    if os.environ.get('OMNI4D_PROOT_NO_SECCOMP')=='1':os.environ['PROOT_NO_SECCOMP']='1'
    else:os.environ.pop('PROOT_NO_SECCOMP',None)
    library = str(root/'usr/lib/x86_64-linux-gnu')
    os.environ['LD_LIBRARY_PATH'] = library + os.pathsep + os.environ.get('LD_LIBRARY_PATH', '')
    argv = [str(proot), '-b', str(private)+':/tmp']
    for path in dict.fromkeys(policy['read_only'] + policy['writable']):
        if Path(path).is_relative_to('/tmp') and Path(path) != Path('/tmp'):
            argv += ['-b', path+':'+path+'!']
    for alias in policy.get('public_aliases', []):
        # Native /contract/workspace can traverse an intermediate symlink in
        # host /tmp before reaching the owned working directory. Bind the
        # explicitly granted lexical alias directly; the private /tmp view
        # intentionally hides that intermediate host alias.
        argv += ['-b', alias['target']+':'+alias['alias']+'!']
    argv += [sys.executable, '-B', str(Path(__file__).resolve()), '--stage', 'restricted',
             '--policy', str(policy_path), '--', *command]
    # The tracer and every tracee must inherit the SAME Landlock domain.
    # Restricting only the tracee prevents PRoot from tracing new grandchildren
    # (correct kernel ptrace protection). The translator gets no extra grants.
    spec = importlib.util.spec_from_file_location('_task_landlock', policy['access_file'])
    access = importlib.util.module_from_spec(spec); spec.loader.exec_module(access)
    policy['landlock_abi'] = access.restrict(
        policy['read_only'] + ['/sys', str(root), str(Path(__file__).resolve()), policy['access_file']],
        policy['writable'] + ['/proc'])
    policy_path.write_text(json.dumps(policy, indent=2))
    os.execvpe(argv[0], argv, os.environ)


def restricted(policy_path, policy, command):
    drop_status = {line.split(':')[0]: line.split()[1] for line in Path('/proc/self/status').read_text().splitlines()
                   if line.startswith(('CapEff:', 'CapPrm:', 'CapBnd:', 'NoNewPrivs:'))}
    if any(int(drop_status[k], 16) for k in ('CapEff', 'CapPrm', 'CapBnd')):
        raise RuntimeError('Capabilities reappeared before Landlock')
    # Reap only our own descendants when the real command exits, including
    # daemonized task tmux servers. PRoot otherwise waits for those indefinitely.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) < 0:
        raise RuntimeError('Cannot enable task descendant cleanup')
    os.environ.update(HOME=policy['home'], TMPDIR=policy['tmp'], TMP=policy['tmp'], TEMP=policy['tmp'],
                      TMPPREFIX=str(Path(policy['tmp'])/'zsh'), TMUX_TMPDIR=policy['tmp'])
    os.chdir(policy['writable'][0])
    abi = policy['landlock_abi']
    (policy_path.parent/'receipt.json').write_text(json.dumps(dict(
        protocol=PROTOCOL, landlock_abi=abi, active=True, user_namespace=True,
        mount_namespace=False, capabilities='dropped', capability_status=drop_status,
        private_tmp='ptrace-path-translation', namespace_launcher=policy['namespace_launcher'],
        namespace_launcher_sha256=policy['namespace_launcher_sha256'],
        security_boundary='kernel Landlock and seccomp; PRoot is path translation only')))
    child = subprocess.Popen(command)
    try:
        code = child.wait()
    finally:
        def descendants(pid):
            try:
                children = Path(f'/proc/{pid}/task/{pid}/children').read_text().split()
            except (OSError, PermissionError):
                return []
            return [int(item) for item in children] + [d for item in children for d in descendants(int(item))]
        for pid in reversed(descendants(os.getpid())):
            try: os.kill(pid, signal.SIGKILL)
            except ProcessLookupError: pass
        while True:
            try: os.waitpid(-1, 0)
            except ChildProcessError: break
    raise SystemExit(code if code >= 0 else 128-code)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('namespace', 'restricted'), required=True)
    parser.add_argument('--policy', type=Path, required=True)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    policy = json.loads(args.policy.read_text())
    if policy.get('task_runtime') != PROTOCOL: raise ValueError('Explicit runtime protocol missing')
    (namespace if args.stage == 'namespace' else restricted)(args.policy, policy, command)


if __name__ == '__main__': main()
