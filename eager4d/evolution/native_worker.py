"""One native reconstruction with explicit same-video parent-code inheritance.

Runs in its own process so task customization cannot affect baseline jobs.
"""
import argparse
import contextlib
import csv
import json
import shutil
import time
import tomllib
import os
import fcntl
from pathlib import Path

from . import annotation_metrics
from eager4d.backbone.reconstruction import runner
from . import transport as current_container
from .scoring import score as score_native
from eager4d.backbone.tool.common import read_json, write_json


def execute(spec):
    spec = read_json(spec)
    # Fail on accidental use of the baseline table before creating a candidate.
    if Path(spec['local_table']).resolve() == annotation_metrics.BASELINE_SCORES.resolve():
        raise ValueError('RSI candidates must not write the shared baseline table')
    out = Path(spec['out'])
    if 'reference_case' in spec:
        case = spec['reference_case']
        runner.run(out, config_path=spec['config'], cases=[case], dry_run=True)
        if read_json(out / 'plan.json')['video_sha256'][case] != spec['reference_sha256']:
            raise ValueError('Native reference differs from the frozen video')
    else:
        runner.run(out, config_path=spec['config'], annotation=spec['annotation'], dry_run=True)
    cfg = tomllib.loads((out / 'runtime.toml').read_text())
    if spec.get('self_evaluation_rubric'):
        # The versioned DreamRSI rubric replaces a fixed baseline self-evaluator.
        cfg['agent']['visual_self_evaluation'] = False
    if spec.get('filesystem_isolation'):
        # NativeAgent applies the wrapper below; never wrap a candidate twice.
        cfg['current_container'].pop('filesystem_isolation', None)
    original = current_container.task_with_inputs
    original_command = current_container.codex_command
    if spec.get('filesystem_isolation'):
        if spec['filesystem_isolation'] != 'landlock-allowlist-v1':
            raise ValueError('Unknown reconstruction filesystem isolation mode')
        from .access import wrap

        def isolated_command(*args, **kwargs):
            command = original_command(*args, **kwargs)
            task_path = Path(kwargs['task_path'])
            contract = task_path.parent.parent
            return wrap(command, workspace=kwargs['workspace_path'], task=task_path.parent,
                        video=contract / 'input/reference.mp4', home=os.environ['CODEX_HOME'],
                        public=out / 'runtime/public_python',
                        python=cfg['current_container']['python'], blender=cfg['current_container']['blender'])

        current_container.codex_command = isolated_command

    def task(text, video, workspace, settings, gpu_description):
        inherited = ''
        if spec.get('parent_solution'):
            target = Path(workspace) / 'solution'
            shutil.copytree(spec['parent_solution'], target, dirs_exist_ok=True)
            inherited = ('This is a refinement of an earlier candidate for this SAME video. '
                         'Its code is in solution/. Improve it and rebuild the complete world.\n')
            # Only legacy experiment specs contain this field.
            if spec.get('parent_feedback'):
                inherited += spec['parent_feedback'] + '\n'
        guidance = spec.get('history_guidance', '')
        from .hooks import prompt_extension
        inherited += prompt_extension(spec)
        if spec.get('self_evaluation_rubric'):
            from .self_evaluation import instructions
            inherited += instructions(spec['self_evaluation_rubric'])
        return (original(text, video, workspace, settings, gpu_description) + '\n' + inherited
                + ('\nHistorical reconstruction guidance (training only):\n' + guidance if guidance else ''))

    current_container.task_with_inputs = task
    folder = out / 'logs/run'
    folder.mkdir(parents=True)
    started = time.time()
    judge_key = os.environ.pop('OMNI4D_JUDGE_API_KEY', None)
    try:
        with (folder / 'stdout.log').open('w') as stdout, (folder / 'stderr.log').open('w') as stderr:
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = current_container.infer(out, cfg)
    finally:
        current_container.task_with_inputs = original
        if judge_key is not None:
            os.environ['OMNI4D_JUDGE_API_KEY'] = judge_key
        current_container.codex_command = original_command
    write_json(folder / 'receipt.json', {'returncode': code, 'wall_seconds': time.time() - started,
                                        'method': 'dream-rsi-video-adapter'})
    write_json(out / 'progress.json', {'status': 'RECONSTRUCTED' if code == 0 else 'RECONSTRUCTION_FAILED'})
    if spec.get('video_evaluation_contract'):
        from .video_evaluation import resources
        write_json(out.parent / 'resource_usage.json', resources(out))
    if code:
        raise RuntimeError('Native reconstruction failed; see ' + str(folder))
    complete_delivery(spec,started=started)


def complete_delivery(spec, *, started=None):
    """Finish a real successful reconstruction; score-only recovery never calls infer."""
    out=Path(spec['out'])
    cfg=tomllib.loads((out/'runtime.toml').read_text())
    folder=out/'logs/run'
    if read_json(folder/'receipt.json').get('returncode')!=0:
        raise ValueError('Delivery completion requires a real successful reconstruction receipt')
    plan=read_json(out/'plan.json')
    trial=out/'reconstruction/runs'/plan['cases'][0]/f"{plan['agent']}-{plan['model']}-{plan['effort']}/1"
    native_record=read_json(trial/'run.json')
    if native_record.get('agent_exit')!=0 or native_record.get('delivered') is not True:
        raise ValueError('Delivery completion requires the original successful native exit and delivery')
    if spec.get('self_evaluation_rubric'):
        from .self_evaluation import collect_native
        assessment=collect_native(out, spec['self_evaluation_rubric'])
        if started is None and assessment['status']!='valid':
            raise ValueError('Score-only recovery requires a validated saved assessment; no new request or deadline reset')
        write_json(out.parent / 'self_evaluation.json',assessment)
        from eager4d.ccse.class_evaluation import DELIVERY_PROTOCOL
        from .evaluator_delivery import PROTOCOL as BASELINE_DELIVERY_PROTOCOL
        if spec.get('evaluator_delivery_protocol') in (DELIVERY_PROTOCOL,BASELINE_DELIVERY_PROTOCOL):
            from .assessment_delivery import ensure
            try:
                assessment=ensure(out,spec['self_evaluation_rubric'],spec['rsi_run'],
                    deadline=(started or 0)+cfg['agent']['timeout_sec'],public_guidance=spec.get('method_guidance',''))
                write_json(out.parent/'self_evaluation.json',assessment)
            except ValueError:
                write_json(out/'progress.json',dict(status='SELF_EVALUATION_BLOCKED',reconstruction_returncode=read_json(folder/'receipt.json')['returncode']))
                raise
    agent_answers = None
    if spec.get('agent_qa'):
        from .video_evaluation import agent_qa
        agent_answers = agent_qa(out, video_id=spec['video_id'], timeout=spec.get('agent_qa_timeout', 600))
        write_json(out.parent / 'agent_qa.json', agent_answers)
    # Candidate scores belong to this RSI run, never the shared baseline table.
    annotation_metrics.BASELINE_SCORES = Path(spec['local_table'])
    if os.environ.get('DRSI_SCORE_LOCK'):
        # Different classes can reconstruct concurrently; serialize only the
        # heavyweight external scoring stage on the shared evaluation GPU.
        with Path(os.environ['DRSI_SCORE_LOCK']).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            score_native(out)
    else:
        score_native(out)
    table = out / 'scores/baseline_scores.csv'
    with table.open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1:
        raise ValueError('Expected exactly one candidate score row')
    row = rows[0]
    if 'reference_case' in spec:
        row.update(video_id=spec['video_id'], qa_accuracy=None, dynamic_iou=None,
                   dynamic_recall=None, annotation_status='NOT_APPLICABLE')
    if spec.get('video_evaluation_contract'):
        row.update(read_json(out.parent / 'resource_usage.json'))
    if agent_answers is not None:
        row['agent_qa_accuracy'] = agent_answers.get('agent_qa_accuracy') if agent_answers.get('status') == 'COMPLETE' else None
        row['agent_qa_status'] = agent_answers['status']
    if spec.get('self_evaluation_rubric'):
        row['self_evaluation_status'] = read_json(out.parent / 'self_evaluation.json')['status']
    row['candidate_wall_seconds'] = time.time() - started if started is not None else None
    row['reconstruction_wall_seconds'] = read_json(folder / 'receipt.json')['wall_seconds']
    metric = spec['feedback_metric']
    if row.get(metric, '') == '':
        raise ValueError('Internal feedback metric unavailable: ' + metric)
    import math
    score = float(row[metric])
    if not math.isfinite(score):
        raise ValueError('Non-finite internal feedback')
    write_json(out.parent / 'feedback.json', {'metric': metric, 'score': score})
    write_json(out.parent / 'outer_metrics.json', row)
    plan = read_json(out / 'plan.json')
    candidate = (out / 'reconstruction/runs' / plan['cases'][0] /
                 f"{plan['agent']}-{plan['model']}-{plan['effort']}/1/workspace/solution")
    artifact = out.parent / 'artifact'
    artifact.mkdir(exist_ok=True)
    shutil.copytree(candidate, artifact / 'solution', dirs_exist_ok=True)
    # The bundle's executable entry and all scene/helper code are archived.
    (artifact / 'program.py').write_text(
        'from pathlib import Path\nimport subprocess\n'
        'if __name__ == "__main__":\n'
        '    subprocess.run(["bash", "build.sh"], cwd=Path(__file__).parent / "solution", check=True)\n')
    (out.parent / 'proposal.md').write_text('Native 4DCodeBench candidate; full code in artifact/solution/.\n')
    if spec.get('history_guidance') is not None or spec.get('filesystem_isolation'):
        # The native semantic summarizer otherwise only sees the build wrapper.
        excerpts = []
        remaining = 14000
        for path in sorted((artifact / 'solution').rglob('*.py')):
            text = path.read_text(errors='replace')[:remaining]
            excerpts.append(f'\n## {path.relative_to(artifact)}\n```python\n{text}\n```\n')
            remaining -= len(text)
            if remaining <= 0:
                break
        (out.parent / 'proposal.md').write_text(
            'Native reconstruction; inspect artifact/solution for full implementation.\n' + ''.join(excerpts))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', type=Path, required=True)
    execute(parser.parse_args().spec)
