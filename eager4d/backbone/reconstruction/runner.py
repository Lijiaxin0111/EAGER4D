"""Three baseline actions: reconstruct, score and view one self-contained run."""
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import tomllib

from eager4d.backbone.tool.common import (ADAPTER, BENCH, RECONSTRUCTION, ROOT, ProtocolError,
                                    case_identifier, digest, read_json, sha, write_json)
from eager4d.backbone.tool.paths import require_fresh
from .native import native_command, native_environment

DEFAULT_CONFIG = BENCH / 'configs/baseline.toml'


def _host(value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _runtime_text(text, paths):
    """Change output/reference roots while preserving every other native setting."""
    original = tomllib.loads(text)
    head, separator, tail = text.partition('\n[')
    for key, value in paths.items():
        line = key + ' = ' + json.dumps(str(value))
        pattern = r'(?m)^' + re.escape(key) + r'\s*=.*$'
        if re.search(pattern, head):
            head = re.sub(pattern, lambda match: line, head, count=1)
        else:
            head += '\n' + line + '\n'
    updated = head + separator + tail
    if tomllib.loads(updated) != original | {k: str(v) for k, v in paths.items()}:
        raise ProtocolError('Unable to preserve native runtime settings')
    return updated


def _source_hashes():
    files = {}
    from .upstream import verify_upstreams
    verify_upstreams()
    for name in ('runner.py', 'native.py', 'current_container.py', 'inputs.py', 'build_guard.py', 'upstream.py'):
        files[name] = sha(ADAPTER / name)
    for folder in ('harness', 'scorer', 'checker', 'config', 'visualizer', 'viewer'):
        for path in sorted((RECONSTRUCTION / folder).rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc':
                files[str(path.relative_to(RECONSTRUCTION))] = sha(path)
    for name in ('judge.py', 'vqa_questions_and_ontology_final.json'):
        path = RECONSTRUCTION / 'vlm_judge' / name
        files['vlm_judge/' + name] = sha(path)
    for name in ('annotation_metrics.py', 'interaction_vqa.py', 'video_similarity.py', 'dynamic_recall.py'):
        path = ADAPTER.parent / 'evaluation' / name
        files['evaluation/' + name] = sha(path)
    return files


def _preflight(runtime, model, stage):
    if not model or model == 'UNCONFIGURED':
        raise ProtocolError('Set baseline.model in omnirsi/configs/baseline.toml first')
    backend = runtime['backend']
    if backend == 'current-container':
        settings = runtime['current_container']
        for key in ('python', 'blender') if stage == 'run' else ('scorer_python',):
            if not Path(settings[key]).is_file():
                raise ProtocolError('Missing current-container tool: ' + settings[key])
        if stage == 'run' and not shutil.which('codex'):
            raise ProtocolError('Codex CLI is unavailable in the current container')
        return
    if backend not in {'docker', 'sif'}:
        raise ProtocolError('The original baseline requires docker or sif')
    executable = runtime.get(backend, {}).get('executable', 'docker' if backend == 'docker' else 'singularity')
    if not shutil.which(executable):
        raise ProtocolError(f'Baseline runtime is unavailable: {executable}; configure an available native backend')
    section = runtime['agent' if stage == 'run' else 'scorer']
    image = section['image'][backend]
    if image == 'UNCONFIGURED' or (backend == 'sif' and not _host(image).is_file()):
        raise ProtocolError('Configure the native container image before execution')


def _execute(out, stage, action, arguments):
    folder = out / 'logs' / stage
    folder.mkdir(parents=True, exist_ok=False)
    argv = native_command(action, arguments)
    runtime = tomllib.loads((out / 'runtime.toml').read_text())
    if runtime['backend'] == 'current-container':
        argv = [sys.executable, '-m', 'eager4d.backbone.reconstruction.current_container', stage, '--run', str(out)]
    started = time.monotonic()
    receipt = {'argv': argv, 'cwd': str(ROOT), 'started_at_epoch': time.time()}
    write_json(folder / 'started.json', receipt)
    with (folder / 'stdout.log').open('w') as stdout, (folder / 'stderr.log').open('w') as stderr:
        result = subprocess.run(argv, cwd=ROOT, env=native_environment(), stdout=stdout, stderr=stderr)
    receipt.update(returncode=result.returncode, wall_seconds=time.monotonic() - started)
    write_json(folder / 'receipt.json', receipt)
    return result.returncode


def run(out, *, cases=None, config_path=None, metadata=None, event_ids=None, annotation=None, dry_run=False):
    out = Path(out).resolve()
    config_path = _host(config_path) if config_path else DEFAULT_CONFIG
    text = config_path.read_text()
    cfg = tomllib.loads(text)
    initial = cfg['baseline']
    selected = None
    if annotation is not None:
        if metadata is not None or cases or event_ids:
            raise ProtocolError('Use --annotation without --case or --metadata')
        annotation = _host(annotation)
        document = read_json(annotation / 'annotation.json')
        cases = ['real/online_' + (document['metadata'].get('event_id') or document['id'])]
    if metadata is not None:
        if cases:
            raise ProtocolError('Choose --metadata or --case, not both')
        from .inputs import select_events
        metadata = _host(metadata)
        selected = select_events(metadata, event_ids)
        cases = [event['case'] for event in selected]
    elif event_ids:
        raise ProtocolError('--event-id requires --metadata')
    cases = list(dict.fromkeys(cases or initial.get('cases', [])))
    if not cases:
        raise ProtocolError('Choose a video with --case real/<case>, or set baseline.cases')
    for case in cases:
        case_identifier(case)
        if selected is None and annotation is None and not (_host(cfg['cases_root']) / case / 'reference.mp4').is_file():
            raise ProtocolError('Missing reference video: ' + case)
    trials = initial.get('trials', 1)
    if type(trials) is not int or trials < 1:
        raise ProtocolError('baseline.trials must be a positive integer')
    max_build_runs = cfg.get('agent', {}).get('max_build_runs', 3)
    if type(max_build_runs) is not int or max_build_runs < 0:
        raise ProtocolError('agent.max_build_runs must be a non-negative integer')
    for name in ('agent', 'model', 'effort'):
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.:/-]*', initial[name]):
            raise ProtocolError('Invalid baseline setting: ' + name)
    if not dry_run:
        _preflight(cfg, initial['model'], 'run')
    require_fresh(out)
    out.mkdir(parents=True)
    if annotation is not None:
        from .inputs import prepare_annotation
        tools = Path(cfg.get('current_container', {}).get('python', sys.executable)).parent
        cases_root, _ = prepare_annotation(annotation, out, ffprobe=tools / 'ffprobe')
        text = _runtime_text(text, {'cases_root': cases_root, 'data_root': out / 'input/data'})
        cfg = tomllib.loads(text)
    if selected is not None:
        from .inputs import prepare_events
        tools = Path(cfg.get('current_container', {}).get('python', sys.executable)).parent
        cases_root = prepare_events(metadata, selected, out,
                                    ffmpeg=tools / 'ffmpeg', ffprobe=tools / 'ffprobe')
        text = _runtime_text(text, {'cases_root': cases_root, 'data_root': out / 'input/data'})
        cfg = tomllib.loads(text)
    runtime = _runtime_text(text, {'runs_root': out / 'reconstruction/runs',
                                   'data_root': out / 'evaluation/reference/data'})
    (out / 'config.toml').write_text(text)
    (out / 'runtime.toml').write_text(runtime)
    jobs = 'trials = ' + str(trials) + '\n'
    for case in cases:
        jobs += '\n[[job]]\n' + '\n'.join(key + ' = ' + json.dumps(value)
                    for key, value in {'case': case, 'agent': initial['agent'],
                                       'model': initial['model'], 'effort': initial['effort']}.items()) + '\n'
    (out / 'jobs.toml').write_text(jobs)
    sources = _source_hashes()
    plan = {'schema_version': 1, 'protocol': '4dcodebench-baseline-v1', 'initial_version': 'A0',
            'memory': 'OFF', 'cases': cases, 'trials': trials,
            'max_build_runs': max_build_runs,
            'agent': initial['agent'], 'model': initial['model'], 'effort': initial['effort'],
            'config_sha256': digest(cfg), 'source_sha256': digest(sources),
            'jobs_sha256': sha(out / 'jobs.toml'),
            'input_data_root': str(_host(cfg['data_root'])),
            'video_sha256': {case: sha(_host(cfg['cases_root']) / case / 'reference.mp4') for case in cases}}
    for key in ('deployment_id', 'dataset', 'experiment_run_id'):
        if initial.get(key):
            plan[key] = initial[key]
    api_base = cfg.get('current_container', {}).get('base_url')
    if api_base:
        plan['api_base'] = api_base
    if annotation is not None:
        plan['annotation_manifest_sha256'] = sha(out / 'dataset/annotation_manifest.json')
    if selected is not None:
        plan['events_sha256'] = sha(out / 'dataset/events.json')
        plan['metadata_sha256'] = sha(out / 'dataset/metadata.csv')
    write_json(out / 'plan.json', plan)
    write_json(out / 'audit/native_source.json', sources)
    result = {'status': 'PREPARED', 'run': str(out), 'cases': cases,
              'model': plan['model'], 'memory': 'OFF', 'dry_run': dry_run}
    if not dry_run:
        code = _execute(out, 'run', 'infer', ['--jobs', out / 'jobs.toml', '--runtime', out / 'runtime.toml'])
        result.update(status='RECONSTRUCTED' if code == 0 else 'RECONSTRUCTION_FAILED', exit_code=code)
    write_json(out / 'progress.json', result)
    return result


def _load(out):
    out = Path(out).resolve()
    plan = read_json(out / 'plan.json')
    if plan.get('protocol') != '4dcodebench-baseline-v1':
        raise ProtocolError('This directory is not a native baseline run')
    if digest(_source_hashes()) != plan['source_sha256']:
        raise ProtocolError('Baseline source changed since this run was created; use the recorded version')
    original = tomllib.loads((out / 'config.toml').read_text())
    if digest(original) != plan['config_sha256']:
        raise ProtocolError('Baseline configuration snapshot changed')
    if sha(out / 'jobs.toml') != plan['jobs_sha256']:
        raise ProtocolError('Baseline job list changed')
    expected = _runtime_text((out / 'config.toml').read_text(),
                            {'runs_root': out / 'reconstruction/runs', 'data_root': out / 'evaluation/reference/data'})
    if (out / 'runtime.toml').read_text() != expected:
        raise ProtocolError('Baseline runtime snapshot changed')
    cfg = tomllib.loads(expected)
    for name, filename in (('events_sha256', 'events.json'), ('metadata_sha256', 'metadata.csv')):
        if name in plan and sha(out / 'dataset' / filename) != plan[name]:
            raise ProtocolError('Baseline event metadata snapshot changed')
    if 'annotation_manifest_sha256' in plan:
        record = read_json(out / 'dataset/annotation_manifest.json')
        if sha(out / 'dataset/annotation_manifest.json') != plan['annotation_manifest_sha256']:
            raise ProtocolError('Annotation manifest changed')
        for key, name in [('annotation_sha256', 'annotation.json'), ('qa_sha256', 'export/qa.json'), ('dynamic_mask_sha256', 'export/dynamic_mask.npz')]:
            if sha(out / 'dataset/annotation' / name) != record[key]:
                raise ProtocolError('Frozen annotation changed: ' + name)
    for case, checksum in plan['video_sha256'].items():
        if sha(_host(cfg['cases_root']) / case / 'reference.mp4') != checksum:
            raise ProtocolError('Baseline reference video changed: ' + case)
    return out, plan, cfg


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
    from eager4d.backbone.evaluation.annotation_metrics import evaluate as score_annotations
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


def view(out, *, port=8130):
    out, plan, cfg = _load(out)
    from .native import run as run_native
    return run_native('viewer', ['--cases', _host(cfg['cases_root']), '--data', cfg['data_root'],
                                 '--runs', cfg['runs_root'], '--port', port])
