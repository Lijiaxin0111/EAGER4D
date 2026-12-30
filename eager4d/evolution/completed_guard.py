"""Count completed, valid world deliveries rather than build.sh invocations.

The limit ends the agent after its Nth valid published world. Failed builds,
previews and incomplete deliveries do not consume quota. This is an artifact
budget in the existing development harness, not an adversarial OS sandbox.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def video_info(path):
    result = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-count_frames', '-show_entries', 'stream=width,height,nb_read_frames,avg_frame_rate',
        '-of', 'json', str(path)], capture_output=True, text=True, timeout=30)
    if result.returncode:
        return None
    try:
        stream = json.loads(result.stdout)['streams'][0]
        n, d = stream['avg_frame_rate'].split('/')
        return int(stream['width']), int(stream['height']), int(stream['nb_read_frames']), float(n)/float(d)
    except (ValueError, KeyError, IndexError, ZeroDivisionError):
        return None


def fingerprint(world):
    """Include geometry changes so an unfinished export can be retried later."""
    try:
        if not (world / 'render.mp4').is_file():
            return None
        return tuple((str(p.relative_to(world)), p.stat().st_ino, p.stat().st_size, p.stat().st_mtime_ns)
                     for p in sorted(world.rglob('*')) if p.is_file())
    except OSError:
        return None


def valid_world(world, reference_info, python, checker_root=None):
    info = video_info(world / 'render.mp4')
    if not info or info[:3] != reference_info[:3] or abs(info[3]-reference_info[3]) > .001:
        return False
    code = ('import sys; '
            + ('sys.path.insert(0, '+repr(str(checker_root))+'); ' if checker_root else '')
            + 'from checker.check import check_world; '
              'from checker.solution import check_links; '
              'errors=check_links(sys.argv[1])+check_world(sys.argv[1]); '
              'print("\\n".join(errors)); sys.exit(bool(errors))')
    result = subprocess.run([python, '-c', code, str(world)], capture_output=True, text=True, timeout=120)
    return result.returncode == 0


class CompletionCounter:
    def __init__(self, limit, report):
        self.limit, self.report = limit, report
        self.completed = 0
        self.last_video = None
        self.emit('started', max_completed_reconstructions=limit,
                  budget_mode='completed_reconstructions')

    def emit(self, event, **fields):
        record = dict(event=event, timestamp=time.time(), **fields)
        self.report.parent.mkdir(parents=True, exist_ok=True)
        with self.report.open('a') as handle:
            handle.write(json.dumps(record, sort_keys=True)+'\n')
        print('[OMNIRSI_COMPLETION_GUARD] '+json.dumps(record), file=sys.stderr, flush=True)

    def accept(self, video_generation):
        if video_generation == self.last_video:
            return False  # geometry-only repairs do not manufacture another video
        self.last_video = video_generation
        self.completed += 1
        self.emit('completed', completed_reconstructions=self.completed,
                  max_completed_reconstructions=self.limit)
        return self.completed >= self.limit


def process_members(root):
    # Reuse process identity handling, not the legacy script-budget logic.
    from build_guard import process_table, descendants
    table = process_table()
    return {pid: table[pid][1] for pid in descendants(table, {root}) if pid in table}


def signal_members(members, signum):
    from build_guard import proc_stat
    for pid, started in members.items():
        current = proc_stat(pid)
        if current and current[1] == started:
            try:
                os.kill(pid, signum)
            except ProcessLookupError:
                pass


def monitor(command, *, world, reference, report, limit, python=sys.executable, checker_root=None):
    reference_info = video_info(reference)
    if reference_info is None:
        raise RuntimeError('Cannot read reference video for completion budget')
    counter = CompletionCounter(limit, report)
    initial = fingerprint(world)
    if initial:
        counter.last_video = next(row for row in initial if row[0] == 'render.mp4')
    child = subprocess.Popen(command, start_new_session=True)
    previous, checked, stable_since, reached = None, None, time.monotonic(), False
    try:
        while True:
            ended = child.poll() is not None
            current = fingerprint(world)
            if current != previous:
                previous, stable_since = current, time.monotonic()
            if current and current != checked and (ended or time.monotonic()-stable_since >= .5):
                video_generation = next(row for row in current if row[0] == 'render.mp4')
                if video_generation != counter.last_video:
                    # Pause only this agent's descendants while validating. It
                    # cannot overwrite a complete result during its own check.
                    members = process_members(child.pid)
                    signal_members(members, signal.SIGSTOP)
                    try:
                        stable = fingerprint(world)
                        good = valid_world(world, reference_info, python, checker_root)
                        if good and stable == fingerprint(world):
                            reached = counter.accept(next(row for row in stable if row[0] == 'render.mp4'))
                        checked = stable
                    except (OSError, subprocess.TimeoutExpired):
                        checked = current  # failed validation consumes no quota
                    finally:
                        if reached:
                            signal_members(members, signal.SIGKILL)
                        else:
                            signal_members(members, signal.SIGCONT)
                else:
                    checked = current
            if reached:
                child.wait()
                counter.emit('limit_reached', completed_reconstructions=counter.completed,
                             reason='Stopped after the third/configured valid complete delivery; final world retained.')
                return 0
            if ended:
                return child.returncode
            time.sleep(.2)
    finally:
        if child.poll() is None:
            signal_members(process_members(child.pid), signal.SIGKILL)
            child.wait()
        counter.emit('finished', completed_reconstructions=counter.completed,
                     max_completed_reconstructions=limit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-completed', type=int, default=3)
    parser.add_argument('--world', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--checker-root', type=Path)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if args.max_completed < 1 or not command:
        parser.error('Positive completion budget and agent command required')
    return monitor(command, world=args.world, reference=args.reference, report=args.report,
                   limit=args.max_completed, checker_root=args.checker_root)


if __name__ == '__main__':
    raise SystemExit(main())
