"""Source scoring lifecycle with an isolated benchmark-extension package view.

The standard run loader verifies the original native snapshot. Scoring changes
are independently frozen in the outer protocol and scorer_overlay.json.
"""
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path

from eager4d.backbone.tool.common import ROOT, ProtocolError, read_json, write_json
from eager4d.backbone.reconstruction.runner import _load, _preflight
from eager4d.backbone.reconstruction.native import native_command, native_environment
from .scorer_overlay import scorer_environment


def _execute(out, stage, action, arguments):
    folder = out / 'logs' / stage
    folder.mkdir(parents=True, exist_ok=False)
    argv = native_command(action, arguments)
    runtime = tomllib.loads((out / 'runtime.toml').read_text())
    if runtime['backend'] == 'current-container':
        argv = [sys.executable, '-m', 'eager4d.evolution.transport', stage, '--run', str(out)]
    started = time.monotonic()
    receipt = {'argv': argv, 'cwd': str(ROOT), 'started_at_epoch': time.time()}
    write_json(folder / 'started.json', receipt)
    with (folder / 'stdout.log').open('w') as stdout, (folder / 'stderr.log').open('w') as stderr:
        result = subprocess.run(argv, cwd=ROOT, env=scorer_environment(out, native_environment()), stdout=stdout, stderr=stderr)
    receipt.update(returncode=result.returncode, wall_seconds=time.monotonic() - started)
    write_json(folder / 'receipt.json', receipt)
    if stage == 'run' and runtime['backend'] != 'current-container':
        from .usage import refresh as refresh_usage
        refresh_usage(out)
    return result.returncode


def score(out, *, dry_run=False):
    out, plan, cfg = _load(out)
    if dry_run:
        return {'status': 'PREPARED', 'run': str(out), 'action': 'score', 'dry_run': True}
    if read_json(out / 'progress.json').get('status') != 'RECONSTRUCTED':
        raise ProtocolError('Complete baseline run before scoring')
    _preflight(cfg, plan['model'], 'score')
    for case in plan['cases']:
        source = Path(plan['input_data_root']) / case
        target = Path(cfg['data_root']) / case
        if source.is_dir() and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(source, target)
    if 'annotation_manifest_sha256' in plan:
        manifest = read_json(out / 'dataset/annotation_manifest.json')
        annotation = Path(cfg['data_root']) / manifest['case'] / 'annotation'
        annotation.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out / 'dataset/annotation/export/dynamic_mask.npz', annotation / 'dynamic_mask.npz')
    code = _execute(out, 'score', 'harness-score',
                    ['--jobs', out / 'jobs.toml', '--runtime', out / 'runtime.toml', '--stage', 'prepare,score'])
    rows = []
    for case in plan['cases']:
        for trial in range(1, plan['trials'] + 1):
            native = Path(cfg['runs_root']) / case / f"{plan['agent']}-{plan['model']}-{plan['effort']}" / str(trial)
            reward = native / 'results/reward.json'
            rows.append({'case_id': case, 'trial': trial, 'agent_version': 'A0',
                         'reward_path': str(reward), 'reward': read_json(reward) if reward.is_file() else None})
    write_json(out / 'scores/reconstruction.json', rows)
    result = {'status': 'SCORED' if code == 0 else 'SCORING_FAILED', 'run': str(out),
              'exit_code': code, 'scores': str(out / 'scores/reconstruction.json')}
    from .annotation_metrics import evaluate as score_annotations
    try:
        supplemental = score_annotations(out)
        result['annotation_metrics_status'] = supplemental['status']
        if supplemental['status'] == 'INCOMPLETE' and code == 0:
            result['status'] = 'SCORING_INCOMPLETE'
    except Exception as exc:
        result['annotation_metrics_status'] = 'FAILED'
        result['annotation_metrics_error'] = str(exc)
        if code == 0:
            result['status'] = 'SCORING_INCOMPLETE'
    write_json(out / 'progress.json', result)
    return result
