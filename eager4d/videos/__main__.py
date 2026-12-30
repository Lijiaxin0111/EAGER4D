"""Local video checks and a thin SSH client for the original experiment CLI."""
import argparse
import json
from pathlib import PurePosixPath
import re
import shlex
import subprocess

from .dataset import inspect


def remote_command(host, repo, arguments):
    if not re.fullmatch(r'[a-zA-Z0-9_][a-zA-Z0-9_.@-]*', host):
        raise ValueError('Supply a host alias from your SSH configuration')
    if not PurePosixPath(repo).is_absolute() or repo.startswith('//'):
        raise ValueError('Supply the absolute checkout path on the worker')
    if not arguments or arguments[0] not in {
            'prepare', 'prepare-test', 'check', 'check-data', 'train', 'evaluate', 'status', 'report', 'verify'}:
        raise ValueError('Supply a native EAGER4D command after the worker options')
    command = shlex.join(['.venv/bin/python', '-m', 'eager4d', *arguments])
    return ['ssh', '-o', 'ForwardAgent=no', host, 'cd ' + shlex.quote(repo) + ' && ' + command]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    check = sub.add_parser('inspect', help='Decode local MP4s in training order without an API')
    check.add_argument('directory')
    worker = sub.add_parser('remote', help='Run the paper CLI on your configured Linux GPU host')
    worker.add_argument('--host', required=True)
    worker.add_argument('--repo', required=True)
    worker.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    try:
        if args.action == 'inspect':
            print(json.dumps(inspect(args.directory), indent=2, ensure_ascii=False))
        else:
            raise SystemExit(subprocess.call(remote_command(args.host, args.repo, args.arguments)))
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
