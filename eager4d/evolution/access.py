"""Fail-closed Landlock filesystem allowlist for reconstruction descendants.

The scoring host stays unrestricted. No mount, UID, or GPU allocation changes.
Network remains available for model inference; this is filesystem isolation.
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import sys


class Ruleset(ctypes.Structure):
    _fields_ = [('handled', ctypes.c_uint64)]


class PathRule(ctypes.Structure):
    _pack_ = 1
    _fields_ = [('allowed', ctypes.c_uint64), ('parent_fd', ctypes.c_int32)]


def _protect_legacy_truncation(libc):
    """ABI 1/2 do not mediate truncate; close path-based truncation bypasses.

    Normal write-mode opens and ftruncate of owned files remain available.
    openat2 is disabled with ENOSYS so callers can fall back to mediated openat.
    """
    class Filter(ctypes.Structure):
        _fields_ = [('code', ctypes.c_ushort), ('jt', ctypes.c_ubyte),
                    ('jf', ctypes.c_ubyte), ('k', ctypes.c_uint32)]

    class Program(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ushort), ('filter', ctypes.POINTER(Filter))]

    x86 = os.uname().machine == 'x86_64'
    instructions = [(0x20, 0, 0, 4),  # seccomp_data.arch
                    (0x15, 1, 0, 0xc000003e if x86 else 0xc00000b7),
                    (0x06, 0, 0, 0x80000000), (0x20, 0, 0, 0)]
    if x86:
        # Disallow x32/compat syscall numbers rather than bypass the filter.
        # PRoot skips emulated syscalls with an invalid negative number.
        # Return ENOSYS for all negative numbers; real x32 calls remain killed.
        instructions += [(0x45, 0, 1, 0x80000000), (0x06, 0, 0, 0x50000 | 38),
                         (0x45, 0, 1, 0x40000000), (0x06, 0, 0, 0x80000000)]
    for syscall, errno in (((76 if x86 else 45), 13), (437, 38),
                           ((304 if x86 else 265), 13)):
        instructions += [(0x15, 0, 1, syscall), (0x06, 0, 0, 0x50000 | errno)]
    opens = [(257 if x86 else 56, 32)]
    if x86:
        opens.append((2, 24))
    for syscall, flags_offset in opens:
        instructions += [(0x15, 0, 5, syscall), (0x20, 0, 0, flags_offset),
                         (0x54, 0, 0, os.O_TRUNC | os.O_ACCMODE),
                         (0x15, 0, 1, os.O_TRUNC), (0x06, 0, 0, 0x50000 | 13),
                         (0x20, 0, 0, 0)]
    instructions.append((0x06, 0, 0, 0x7fff0000))  # SECCOMP_RET_ALLOW
    filters = (Filter * len(instructions))(*(Filter(*row) for row in instructions))
    program = Program(len(filters), filters)
    if libc.prctl(22, 2, ctypes.byref(program), 0, 0) < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def restrict(read_only, writable):
    if sys.platform != 'linux' or os.uname().machine not in {'x86_64', 'aarch64'}:
        raise RuntimeError('Landlock isolation requires supported Linux architecture')
    libc = ctypes.CDLL(None, use_errno=True)

    def checked(result):
        if result < 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
        return result

    abi = checked(libc.syscall(444, 0, 0, 1))
    # ABI 1 handles execute, read/write, removal and creation. ABI 2 adds
    # cross-directory refer; ABI 3 adds truncate. Never grant these outside RW.
    handled = (1 << (15 if abi >= 3 else 14 if abi >= 2 else 13)) - 1
    read = (1 << 0) | (1 << 2) | (1 << 3)
    attr = Ruleset(handled)
    fd = checked(libc.syscall(444, ctypes.byref(attr), ctypes.sizeof(attr), 0))
    try:
        for paths, rights in ((read_only, read), (writable, handled)):
            for item in paths:
                path = Path(item).resolve(strict=True)
                if path == Path('/'):
                    raise ValueError('Refuse unrestricted root allowance')
                allowed = rights
                if not path.is_dir():
                    allowed &= (1 << 0) | (1 << 1) | (1 << 2) | (1 << 14)
                parent = os.open(path, os.O_PATH | os.O_CLOEXEC)
                try:
                    rule = PathRule(allowed, parent)
                    checked(libc.syscall(445, fd, 1, ctypes.byref(rule), 0))
                finally:
                    os.close(parent)
        checked(libc.prctl(38, 1, 0, 0, 0))  # PR_SET_NO_NEW_PRIVS
        if abi < 3:
            _protect_legacy_truncation(libc)
        checked(libc.syscall(446, fd, 0))
    finally:
        os.close(fd)
    return abi


def wrap(command, *, workspace, task, video, home, public, python, blender):
    """Construct the launcher without granting the run root or source dataset."""
    sandbox = Path(home).parent / 'filesystem'
    sandbox.mkdir(parents=True, exist_ok=True)
    for name in ('tmp', 'home'):
        (sandbox / name).mkdir(exist_ok=True)
    read = [Path(p) for p in ('/usr', '/bin', '/sbin', '/lib', '/lib64', '/etc',
                              '/proc/driver/nvidia', '/proc/meminfo', '/proc/cpuinfo') if Path(p).exists()]
    read += [Path(task), Path(video), Path(public), Path(python).resolve().parent.parent,
             Path(blender).resolve().parent.parent]
    import shutil
    executable = shutil.which('codex')
    if not executable:
        raise RuntimeError('codex executable missing')
    resolved = Path(executable).resolve()
    # npm installation: allow its version prefix, including Node and native Codex.
    read.append(Path(executable).parent.parent.resolve())
    if not any(resolved.is_relative_to(p.resolve()) for p in read):
        read.append(resolved.parent)
    policy = {'read_only': list(dict.fromkeys(str(p.resolve()) for p in read)),
              'writable': [str(Path(workspace).resolve()), str(Path(home).resolve()),
                           str(sandbox.resolve()), '/dev'],
              'home': str(sandbox / 'home'), 'tmp': str(sandbox / 'tmp'),
              'public_aliases': [dict(alias=str(Path(p).absolute()), target=str(Path(p).resolve()))
                                 for p in (workspace, task, video, home, public)
                                 if Path(p).absolute() != Path(p).resolve()]}
    runtime_file = Path(__file__).resolve().parents[2] / 'eager4d/backbone/task_runtime.py'
    import importlib.util
    runtime_spec = importlib.util.spec_from_file_location('_explicit_task_runtime', runtime_file)
    runtime = importlib.util.module_from_spec(runtime_spec); runtime_spec.loader.exec_module(runtime)
    policy['task_runtime'] = runtime.selected()
    if policy['task_runtime'] == 'landlock-proot-v1':
        # sockaddr_un is limited to 108 bytes. Use a unique short physical
        # tmp directory, with a durable link in this task's filesystem record.
        private = runtime.private_tmp(sandbox)
        policy['tmp'] = str(private)
        policy['writable'].append(str(private))
    policy_path = sandbox / 'policy.json'
    policy_path.write_text(json.dumps(policy, indent=2))
    return [python, str(Path(__file__).resolve()), '--policy', str(policy_path), '--', *command]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--policy', type=Path, required=True)
    parser.add_argument('--namespace-child', action='store_true')
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    policy = json.loads(args.policy.read_text())
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not args.namespace_child and policy.get('task_runtime') == 'landlock-proot-v1':
        import importlib.util
        runtime_file = Path(__file__).resolve().parents[2] / 'eager4d/backbone/task_runtime.py'
        runtime_spec = importlib.util.spec_from_file_location('_explicit_task_runtime', runtime_file)
        runtime = importlib.util.module_from_spec(runtime_spec); runtime_spec.loader.exec_module(runtime)
        runtime.launch(args.policy, Path(__file__), command)
    if not args.namespace_child:
        import shutil
        bwrap = shutil.which('bwrap') or str(Path(__file__).resolve().parents[2] / '.local/runtime-tools/bwrap')
        if not Path(bwrap).is_file():
            raise RuntimeError('CUDA-safe isolation requires bubblewrap; no unrestricted fallback')
        import hashlib
        policy['namespace_launcher'] = str(bwrap)
        policy['namespace_launcher_sha256'] = hashlib.sha256(Path(bwrap).read_bytes()).hexdigest()
        args.policy.write_text(json.dumps(policy, indent=2))
        # CUDA sets thread names through /proc/self/task/*/comm. Give it procfs
        # only after entering a user namespace and dropping all capabilities.
        # Landlock then denies foreign-process ptrace/proc memory access. Keep
        # the host root read-only; only this candidate's writable paths remain RW.
        launcher = [bwrap, '--unshare-user', '--cap-drop', 'ALL', '--die-with-parent',
                    '--new-session', '--ro-bind', '/', '/', '--dev-bind', '/dev', '/dev',
                    '--bind', '/proc', '/proc']
        for path in ('/proc/sys', '/proc/irq', '/proc/bus'):
            if Path(path).exists():
                launcher += ['--ro-bind', path, path]
        # Direct /tmp users get a run-private mount. Avoid hiding explicitly
        # allowed fixture/workspace paths already beneath /tmp.
        if not any(Path(path).is_relative_to('/tmp')
                   for path in policy['read_only'] + policy['writable']):
            launcher += ['--bind', str(Path(policy['tmp']).parent), '/tmp']
        for path in policy['writable']:
            if path != '/dev':
                launcher += ['--bind', path, path]
        launcher += ['--', sys.executable, str(Path(__file__).resolve()),
                     '--policy', str(args.policy), '--namespace-child', '--', *command]
        os.execvpe(launcher[0], launcher, os.environ)
    policy['read_only'] += ['/sys']
    policy['writable'] += ['/proc']
    os.environ.update(HOME=policy['home'], TMPDIR=policy['tmp'], TMP=policy['tmp'], TEMP=policy['tmp'],
                      TMPPREFIX=str(Path(policy['tmp']) / 'zsh'))
    os.chdir(policy['writable'][0])
    abi = restrict(policy['read_only'], policy['writable'])
    # This receipt proves activation, not a claim of full container isolation.
    (args.policy.parent / 'receipt.json').write_text(json.dumps({
        'landlock_abi': abi, 'active': True, 'user_namespace': True,
        'mount_namespace': True, 'capabilities': 'dropped', 'procfs': 'host-bind-system-subtrees-readonly',
        'namespace_launcher': policy.get('namespace_launcher'),
        'namespace_launcher_sha256': policy.get('namespace_launcher_sha256')}))
    os.execvpe(command[0], command, os.environ)


if __name__ == '__main__':
    main()
