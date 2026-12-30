"""Release entry point. Only train and evaluate can request paid execution."""
import argparse
import json
import os
import subprocess

from eager4d.backbone.tool.common import ProtocolError, read_json
from .demo import demo
from .ablation import VARIANTS
from .manifest import CONFIG, verify
from .runtime import location, prepare, run


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(prog='python -m eager4d',
                                     description='EAGER4D on Omni4D-Evolve')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('demo', help='Two synthetic class updates, CPU only')
    sub.add_parser('verify', help='Check pins, split, core and scoring inventory')
    sub.add_parser('variants', help='Show the five Table 3 configurations')
    commands = {
        'prepare': 'Prepare ordered Train tasks (default: 22 paper scenes)',
        'prepare-test': 'Prepare frozen Test tasks (default: 40 paper scenes)',
        'check': 'Inspect runtime tools and credential availability offline',
        'check-data': 'Decode and validate each local export',
        'status': 'Show run progress',
        'report': 'Show single-checkpoint diagnostics, excluding cohort FVD',
        'train': 'Run online evolution with model and GPU access',
        'evaluate': 'Run frozen evaluation with model and GPU access',
    }
    for cmd, help_text in commands.items():
        p = sub.add_parser(cmd, help=help_text)
        p.add_argument('name', help='Run name below runs/')
        if cmd.startswith('prepare'):
            p.add_argument('--config', default=CONFIG / 'local.toml')
            data = p.add_mutually_exclusive_group()
            data.add_argument('--videos', help='Own MP4 directory, no reviewed labels')
            data.add_argument('--exports', help='Own reviewed export directories with QA and masks')
        if cmd == 'prepare':
            p.add_argument('--variant', choices=VARIANTS, default='eager4d')
        if cmd == 'prepare-test':
            p.add_argument('--source', required=True, help='Trusted training run containing snapshots/')
            p.add_argument('--version', default='A22', help='Frozen training checkpoint such as A2')
        if cmd in ('train', 'evaluate'):
            p.add_argument('--execute', required=True, action='store_true',
                           help='Launch external API calls and GPU work in an isolated environment')
    args = parser.parse_args()
    try:
        if args.command == 'variants':
            result = VARIANTS
        elif args.command == 'demo':
            result = demo()
        elif args.command == 'verify':
            result = verify()
        elif args.command == 'prepare':
            result = prepare(args.name, args.config, variant=args.variant,
                             videos=args.videos, exports=args.exports)
        elif args.command == 'prepare-test':
            result = prepare(args.name, args.config, split='test', source=args.source,
                             version=args.version, videos=args.videos, exports=args.exports)
        elif args.command == 'check-data':
            from .runtime import check_data
            result = check_data(args.name)
        elif args.command == 'report':
            from eager4d.evolution.stability import report
            from .runtime import validate_run
            out = location(args.name) / 'run'
            validate_run(out, True)
            result = report(out)
        elif args.command == 'status':
            state = read_json(location(args.name) / 'run/progress.json')
            result = {k: state.get(k) for k in ('status', 'version', 'active', 'versions_ready')}
            result['test_results'] = len(state.get('test_results', []))
        else:
            result = run(args.name, args.command)
    except (OSError, ProtocolError, KeyError, ValueError, subprocess.SubprocessError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
