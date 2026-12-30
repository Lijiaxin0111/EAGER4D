"""Validate declarative self-evaluation data, then delegate native replay intact."""
from contextlib import contextmanager
from pathlib import Path
import argparse
import json
import os
import runpy
import sys

# This file is also executed directly by the native learning workflow.
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


@contextmanager
def validated_replay():
    from dream_rsi.learning import discover
    original = discover.EVAL_SCRIPT
    discover.EVAL_SCRIPT = Path(__file__).resolve()
    try:
        yield
    finally:
        discover.EVAL_SCRIPT = original


def main():
    from eager4d.evolution.self_evaluation import policy_rubric
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('method', nargs='?')
    parser.add_argument('--result-dir')
    args, _ = parser.parse_known_args()
    method = args.method or os.environ.get('DRSI_REPLAY_METHOD_FILE')
    context = Path.cwd() / 'class_meta_context.json'
    document = json.loads(context.read_text()) if context.exists() else {}
    from eager4d.ccse import class_evaluation
    from eager4d.evolution.evaluator_delivery import enabled
    common_context=Path.cwd()/'self_evaluation_delivery_context.json'
    separate_delivery = class_evaluation.requires_delivery(document) or (
        common_context.exists() and enabled(json.loads(common_context.read_text())))
    try:
        if not method:
            raise ValueError('Missing method file')
        policy_rubric(Path(method))
        if context.exists():
            if class_evaluation.enabled(document):
                graph = document['hierarchy']
                classes = {c['id'] for c in graph['classes']} | {a['class']['id'] for a in graph['archive']}
                class_evaluation.policy_plan(Path(method), classes)
    except (ValueError, TypeError, KeyError, OSError, SyntaxError) as error:
        result = dict(status='error', error='Self-evaluation contract: ' + str(error))
        folder = args.result_dir or os.environ.get('DRSI_REPLAY_RESULT_DIR')
        if folder:
            target = Path(folder)
            target.mkdir(parents=True, exist_ok=True)
            for name in ('heuristic_eval.json', 'beta_sweep.json'):
                (target / name).write_text(json.dumps(result) + '\n')
        print(result['error'], file=sys.stderr, flush=True)
        if not separate_delivery:
            return 2
        # In v2, native replay ranks search behavior. Evaluator metadata is
        # delivered and validated separately before the next Ak may freeze.
        if folder:
            (Path(folder) / 'evaluator_delivery_required.json').write_text(json.dumps(result)+'\n')
    import dream_rsi
    native = Path(dream_rsi.__file__).resolve().parent / 'learning/heuristic_search/eval.py'
    runpy.run_path(str(native), run_name='__main__')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
