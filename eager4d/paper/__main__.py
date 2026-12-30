"""Inspect the paper split, check authorized exports or report EAGER4D results."""
import argparse
import csv
from pathlib import Path

from eager4d.ablation import VARIANTS
from . import companion
from .inputs import tasks, verified_exports
from .protocol import CHECKPOINTS
from .results import METRICS, from_runs, replay


def report(results, path):
    rows = []
    print(f'{"Method":<14} {"Metric":<18} {"Term.":>8} {"Average":>8} {"P":>8} {"S_stab":>8}')
    for variant, scores in results.items():
        label = VARIANTS[variant]['label']
        for metric in METRICS:
            values = scores[metric]
            rows.append(dict(method=label, metric=metric, **values))
            print(f'{label:<14} {metric:<18} ' + ' '.join(f'{v:+8.4f}' for v in values.values()))
    if path:
        with path.open('x', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--check-benchmark', action='store_true', help='Verify the OMNI4D_ROOT checkout')
    action.add_argument('--data', type=Path, help='Verify original paper exports on the trusted host')
    action.add_argument('--table3', action='store_true', help='Replay the archived checkpoint summaries')
    action.add_argument('--runs', nargs=4, type=Path, help='Four frozen EAGER4D evaluation runs')
    parser.add_argument('--weights', type=Path, help='I3D-400 TorchScript checkpoint')
    parser.add_argument('--device', help='I3D extraction device (default cpu)')
    parser.add_argument('--csv', type=Path, help='Write results to a new file')
    args = parser.parse_args()
    if bool(args.weights) != bool(args.runs) or (args.device and not args.runs):
        parser.error('Use --runs with --weights and optionally --device')
    if args.csv and not (args.runs or args.table3):
        parser.error('Use --csv with --runs or --table3')
    try:
        if args.runs:
            report(from_runs(args.runs, args.weights, args.device or 'cpu'), args.csv)
        elif args.table3:
            print('Table 3 | Archived checkpoint summaries | 40 test scenes')
            report(replay(), args.csv)
        elif args.check_benchmark:
            counts = [len(companion.paper_split(None, s)) for s in ('train', 'test')]
            print(f'Omni4D-Evolve verified ({counts[0]} train, {counts[1]} test)')
        else:
            for split in ('train', 'test'):
                rows = tasks(split)
                print(f"{split} ({len(rows)})", ' '.join(row['video_id'] for row in rows))
                if args.data:
                    count = sum(1 for _ in verified_exports(args.data, split))
                    print(f'Verified {count} exports')
            print('Evaluation checkpoints', *CHECKPOINTS)
    except (ValueError, OSError, KeyError, TypeError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
