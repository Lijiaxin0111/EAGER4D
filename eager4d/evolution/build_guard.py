"""Run an agent while enforcing a per-task limit on build.sh executions.

This lightweight process watcher runs inside the same PID namespace as the agent
(inside Docker/Apptainer, or directly in current-container mode). It counts shell
processes whose script argument is named build.sh and stops any invocation beyond
the configured budget. It does not count the scorer or harness verification.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import socket
import socketserver
import signal
import subprocess
import sys
import tempfile
import threading
import time


PREFIX = "[OMNIRSI_BUILD_GUARD] "
SHELL_NAMES = {"bash", "sh", "dash", "zsh", "ash"}
POLL_SECONDS = 0.1


def proc_stat(pid: int) -> tuple[int, int] | None:
    try:
        raw = Path(f"/proc/{pid}/stat").read_text()
        tail = raw[raw.rfind(")") + 2:].split()
        return int(tail[1]), int(tail[19])  # PPID, start time (jiffies)
    except (OSError, ValueError, IndexError):
        return None


def proc_argv(pid: int) -> list[str] | None:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        if not raw:
            return None
        return [part.decode(errors="replace") for part in raw.rstrip(b"\0").split(b"\0")]
    except OSError:
        return None


def process_table() -> dict[int, tuple[int, int, list[str]]]:
    table = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        stat = proc_stat(pid)
        argv = proc_argv(pid)
        if stat is not None and argv:
            table[pid] = (stat[0], stat[1], argv)
    return table


def descendants(table: dict[int, tuple[int, int, list[str]]], roots: set[int]) -> set[int]:
    found = set(roots)
    changed = True
    while changed:
        changed = False
        for pid, (ppid, _, _) in table.items():
            if pid not in found and ppid in found:
                found.add(pid)
                changed = True
    return found


def build_script_invocation(argv: list[str]) -> bool:
    executable = Path(argv[0]).name.lower()
    if executable in SHELL_NAMES:
        # Shell command strings may mention build.sh while only inspecting it.
        if any(arg in {"-c", "-lc", "-cl"} for arg in argv[1:3]):
            return False
        return any(Path(arg).name == "build.sh" for arg in argv[1:])
    return executable == "build.sh"


class BuildBudget:
    """Keep the authoritative counter in the guard process, outside agent files."""

    def __init__(self, max_runs: int, report: Path | None):
        self.max_runs = max_runs
        self.report = report
        self.lock = threading.Lock()
        self.events = [{"event": "started", "max_build_runs": max_runs}]
        self.allowed = 0

    def emit(self, record: dict) -> None:
        with self.lock:
            self.events.append(record)
        print(PREFIX + json.dumps(record, sort_keys=True), file=sys.stderr, flush=True)

    def claim(self, *, source: str, pid: int | None = None) -> bool:
        with self.lock:
            accepted = self.allowed < self.max_runs
            if accepted:
                self.allowed += 1
            record = {"event": "allowed" if accepted else "blocked",
                      "attempt": self.allowed if accepted else self.allowed + 1,
                      "max_build_runs": self.max_runs, "source": source, "pid": pid}
            self.events.append(record)
        print(PREFIX + json.dumps(record, sort_keys=True), file=sys.stderr, flush=True)
        return accepted

    def finish(self, exit_code: int) -> None:
        self.emit({"event": "finished", "allowed_build_runs": self.allowed,
                   "max_build_runs": self.max_runs, "exit_code": exit_code})
        if self.report is not None:
            self.report.parent.mkdir(parents=True, exist_ok=True)
            self.report.write_text("".join(json.dumps(event, sort_keys=True) + "\n"
                                             for event in self.events), encoding="utf-8")


def has_claim_marker(pid: int) -> bool:
    try:
        return b"OMNIRSI_BUILD_GUARD_CLAIMED=1" in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    except OSError:
        return False


def has_bash_guard(pid: int, bash_env: str) -> bool:
    try:
        wanted = b"BASH_ENV=" + os.fsencode(bash_env)
        return wanted in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    except OSError:
        return False


def install_shell_shims(env: dict[str, str], shim_dir: Path, socket_path: Path) -> dict[str, str]:
    wrapper = (
        "#!/bin/sh\n"
        "export OMNIRSI_GUARD_SHELL=\"$(basename -- \"$0\")\"\n"
        "exec \"$OMNIRSI_GUARD_PYTHON\" \"$OMNIRSI_GUARD_SCRIPT\" --shell-wrapper -- \"$@\"\n"
    )
    for name in ("bash", "sh", "zsh", "dash"):
        real = shutil.which(name)
        if real:
            path = shim_dir / name
            path.write_text(wrapper, encoding="utf-8")
            path.chmod(0o755)
            env[f"OMNIRSI_GUARD_REAL_{name.upper()}"] = real
    bash_env = shim_dir / "bash_env.sh"
    bash_env.write_text(
        "if [ \"${OMNIRSI_BUILD_GUARD_CLAIMED:-0}\" != 1 ]; then\n"
        "  \"$OMNIRSI_GUARD_PYTHON\" \"$OMNIRSI_GUARD_SCRIPT\" --claim-pid \"$$\"\n"
        "  guard_status=$?\n"
        "  if [ \"$guard_status\" -eq 125 ]; then\n"
        "    echo 'build.sh run limit reached; this invocation was refused' >&2\n"
        "    exit 125\n"
        "  fi\n"
        "  if [ \"$guard_status\" -ne 0 ]; then\n"
        "    echo 'build guard unavailable; refusing to run build.sh' >&2\n"
        "    exit 125\n"
        "  fi\n"
        "fi\n",
        encoding="utf-8")
    env["BASH_ENV"] = str(bash_env)
    env["OMNIRSI_GUARD_PYTHON"] = sys.executable
    env["OMNIRSI_GUARD_SCRIPT"] = str(Path(__file__).resolve())
    env["OMNIRSI_GUARD_BIN"] = str(shim_dir)
    env["OMNIRSI_BUILD_GUARD_SOCKET"] = str(socket_path)
    env["PATH"] = str(shim_dir) + os.pathsep + env.get("PATH", "")
    return env


def claim_from_shell() -> int:
    try:
        socket_path = os.environ["OMNIRSI_BUILD_GUARD_SOCKET"]
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(10)
            connection.connect(socket_path)
            connection.sendall(b"claim\n")
            return 0 if connection.recv(64).strip() == b"allowed" else 125
    except OSError:
        return 125


def claim_pid(pid: int) -> int:
    argv = proc_argv(pid)
    if argv is None or not build_script_invocation(argv):
        return 0
    status = claim_from_shell()
    if status == 0:
        # The parent Bash continues into the script with this marker exported.
        return 0
    return 125


def run_shell_wrapper(argv: list[str]) -> int:
    try:
        separator = argv.index("--")
        shell_args = argv[separator + 1:]
        shell = os.environ.get("OMNIRSI_GUARD_SHELL", "bash")
        real_shell = os.environ[f"OMNIRSI_GUARD_REAL_{shell.upper()}"]
        socket_path = Path(os.environ["OMNIRSI_BUILD_GUARD_SOCKET"])
    except (ValueError, KeyError):
        print("build guard shell wrapper is missing its runtime settings", file=sys.stderr)
        return 2
    if shell != "bash" and build_script_invocation([shell, *shell_args]):
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
                connection.settimeout(10)
                connection.connect(str(socket_path))
                connection.sendall(b"claim\n")
                accepted = connection.recv(64).strip() == b"allowed"
        except OSError:
            accepted = False
        if not accepted:
            print("build.sh run limit reached; this invocation was refused", file=sys.stderr)
            return 125
        env = os.environ.copy()
        env["OMNIRSI_BUILD_GUARD_CLAIMED"] = "1"
    else:
        env = None
    return subprocess.run([real_shell, *shell_args], env=env).returncode


def terminate_tree(root: int, table: dict[int, tuple[int, int, list[str]]]) -> None:
    members = descendants(table, {root})
    members.discard(os.getpid())
    for pid in sorted(members, reverse=True):
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    time.sleep(0.15)
    for pid in members:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def main(argv: list[str]) -> int:
    if argv and argv[0] == "--claim-pid":
        try:
            return claim_pid(int(argv[1]))
        except (IndexError, ValueError):
            return 2
    if argv and argv[0] == "--claim":
        return claim_from_shell()
    if argv and argv[0] == "--shell-wrapper":
        return run_shell_wrapper(argv[1:])
    try:
        separator = argv.index("--")
        max_runs = int(argv[argv.index("--max-build-runs") + 1])
        report_value = argv[argv.index("--report") + 1] if "--report" in argv[:separator] else None
    except (ValueError, IndexError):
        print("usage: build_guard.py --max-build-runs N [--report PATH] -- COMMAND...",
              file=sys.stderr)
        return 2
    command = argv[separator + 1:]
    if max_runs < 0 or not command:
        print("build guard requires a non-negative limit and a command", file=sys.stderr)
        return 2
    report = Path(report_value) if report_value else None
    shim_dir = Path(tempfile.mkdtemp(prefix="omnirsi-build-bin-"))
    socket_path = shim_dir / "budget.sock"
    budget = BuildBudget(max_runs, report)

    class RequestHandler(socketserver.StreamRequestHandler):
        def handle(self):
            if self.rfile.readline().strip() == b"claim":
                accepted = budget.claim(source="shell-wrapper")
                self.wfile.write(b"allowed\n" if accepted else b"blocked\n")

    server = socketserver.ThreadingUnixStreamServer(str(socket_path), RequestHandler)
    socket_path.chmod(0o600)
    server.daemon_threads = True
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    child_env = install_shell_shims(os.environ.copy(), shim_dir, socket_path)
    child = subprocess.Popen(command, env=child_env)
    seen: set[tuple[int, int]] = set()
    print(PREFIX + json.dumps(budget.events[0], sort_keys=True), file=sys.stderr, flush=True)
    try:
        while child.poll() is None:
            table = process_table()
            active = descendants(table, {os.getpid(), child.pid})
            for pid in sorted(active):
                item = table.get(pid)
                if item is None or pid in {os.getpid(), child.pid}:
                    continue
                _, started, proc_args = item
                identity = (pid, started)
                if (identity in seen or not build_script_invocation(proc_args)
                        or has_claim_marker(pid)
                        or has_bash_guard(pid, child_env["BASH_ENV"])):
                    continue
                seen.add(identity)
                if not budget.claim(source="process-monitor", pid=pid):
                    terminate_tree(pid, table)
            time.sleep(POLL_SECONDS)
    except KeyboardInterrupt:
        try:
            child.send_signal(signal.SIGINT)
        except ProcessLookupError:
            pass
        child.wait()
        server.shutdown()
        server.server_close()
        budget.finish(child.returncode or 130)
        shutil.rmtree(child_env["OMNIRSI_GUARD_BIN"], ignore_errors=True)
        raise
    code = child.wait()
    server.shutdown()
    server.server_close()
    budget.finish(code)
    shutil.rmtree(child_env["OMNIRSI_GUARD_BIN"], ignore_errors=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
