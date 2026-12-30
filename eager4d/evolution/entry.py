"""Cross-video search and evaluation using the unmodified Dream-RSI policy engine.

This is a development protocol, not an OS-isolated hidden-test certification.
"""
import contextlib
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib
import tempfile

from eager4d.paper.protocol import validate_split, workspace_key
from eager4d.backbone.tool.common import ROOT, ProtocolError, read_json, sha, tree_hashes, write_json
from .transport import fresh_codex_home
from .metrics import refresh as refresh_metrics

HERE = Path(__file__).resolve().parent
FEEDBACK_METRICS = {'semantic_dinov3', 'semantic_tips', 'ssim_rgb_mean'}


def prepare(out, source, config, split, *, width=2, refine=1, budget=3,
            feedback_metric='semantic_dinov3', discover_rounds=1, training_only=False, test_only=False):
    out, source, config = Path(out).resolve(), Path(source).resolve(), Path(config).resolve()
    if out.exists():
        raise ProtocolError('Choose a fresh run directory')
    if feedback_metric not in FEEDBACK_METRICS:
        raise ProtocolError('Internal feedback must not use human QA or masks')
    if min(width, budget, discover_rounds) < 1 or refine < 0 or budget > width * (refine + 1):
        raise ProtocolError('Invalid candidate budget/grid')
    if not (source / 'dream_rsi/orchestrate.py').is_file():
        raise ProtocolError('Missing full Dream-RSI source')
    cfg = tomllib.loads(config.read_text())
    if cfg['backend'] != 'current-container' or cfg['baseline']['trials'] != 1:
        raise ProtocolError('Pilot requires one native current-container trial per candidate')
    rows = []
    for item in read_json(split):
        annotation = Path(item['annotation']).resolve()
        if item.get('reference_only'):
            from eager4d.backbone.tool.common import identifier
            identifier(item['id'])
            rows.append(dict(item, video=str(annotation), video_sha256=sha(annotation)))
            continue
        doc = read_json(annotation / 'annotation.json')
        if doc != read_json(annotation / 'export/provenance.json'):
            raise ProtocolError('Annotation differs from reviewed export')
        rows.append(dict(item, id=doc['id'], video_id=doc['metadata']['video_id'],
                         annotation=str(annotation), video=str(annotation / 'reference.mp4'),
                         video_sha256=sha(annotation / 'reference.mp4')))
    validate_split(rows, training_only=training_only, test_only=test_only)
    out.mkdir(parents=True)
    (out / 'config.toml').write_text(config.read_text())
    fresh_codex_home(Path(cfg['current_container']['codex_home']), out / 'runtime/provider')
    for row in rows:
        source_dir = Path(row['annotation'])
        if row.get('reference_only'):
            target = out / 'input/real' / row['id']
            target.mkdir(parents=True)
            video = target / 'reference.mp4'
            shutil.copyfile(source_dir, video)
        else:
            target = out / 'input' / row['id']
            (target / 'export').mkdir(parents=True)
            for name in ('annotation.json', 'reference.mp4', 'export/dynamic_mask.npz', 'export/qa.json'):
                shutil.copy2(source_dir / name, target / name)
            shutil.copytree(source_dir / 'masks', target / 'masks')
            video = target / 'reference.mp4'
            doc = read_json(target / 'annotation.json')
            doc['video'] = str(video)
            write_json(target / 'annotation.json', doc)
            write_json(target / 'export/provenance.json', doc)
        if sha(video) != row['video_sha256']:
            raise ProtocolError('Video changed during preparation')
        row['annotation'] = str(target)
        row['video'] = str(video)
        row['input_hashes'] = tree_hashes(target)
    commit = subprocess.run(['git', '-C', str(source), 'rev-parse', 'HEAD'],
                            capture_output=True, text=True, check=True).stdout.strip()
    plan = {'protocol': 'dream-rsi-video-development-v1', 'formal_hidden_test': False, 'training_only': training_only, 'test_only': test_only,
            'os_isolation_verified': False, 'source': str(source), 'source_commit': commit,
            'source_hashes': tree_hashes(source / 'dream_rsi'), 'adapter_hashes': tree_hashes(HERE),
            'config_sha256': sha(out / 'config.toml'), 'tasks': rows,
            'model': cfg['baseline']['model'],
            'versions': [f'A{k}' for k in range(1 + sum(r['split'] == 'train' for r in rows))],
            'video_evaluation_contract': 'baseline-aligned-v2',
            'visual_self_evaluation': True, 'agent_qa': True,
            'metrics_sha256': sha(HERE / 'metrics.py'),
            'feedback_metric': feedback_metric, 'reconstruction_receives_metric_feedback': False,
            'reconstruction_filesystem_isolation': 'landlock-allowlist-v1',
            'top_level_metric_feedback': 'all-training-metrics-v1',
            'width': width, 'refine': refine,
            'candidate_budget': budget, 'max_workers': 1, 'discover_rounds': discover_rounds,
            'max_build_runs_per_candidate': cfg['agent']['max_build_runs'],
            'max_build_runs_per_video': budget * cfg['agent']['max_build_runs'],
            'budget_mode': cfg['agent'].get('budget_mode', 'completed_reconstructions'),
            'max_completed_reconstructions_per_candidate': cfg['agent'].get('max_completed_reconstructions', 3)
                if cfg['agent'].get('budget_mode', 'completed_reconstructions') == 'completed_reconstructions' else None,
            'max_completed_reconstructions_per_video': budget * cfg['agent'].get('max_completed_reconstructions', 3)
                if cfg['agent'].get('budget_mode', 'completed_reconstructions') == 'completed_reconstructions' else None,
            'timeout_sec_per_candidate': cfg['agent']['timeout_sec'],
            'test_outer_scores_used_for_learning': False,
            'test_candidate_selection': 'maximum declared internal feedback; never outer QA/mask scores'}
    write_json(out / 'protocol.json', plan)
    write_json(out / 'progress.json', {'status': 'PREPARED', 'versions_ready': [], 'test_results': []})
    from .feedback_table import refresh
    refresh(out)
    return plan


def verify(out):
    from .support import verify_contract
    verify_contract(out)
    p = read_json(out / 'protocol.json')
    if p['protocol'] not in {'dream-rsi-video-development-v1', 'dream-rsi-checkpoints-history-control-v1'}:
        raise ProtocolError('Unknown protocol')
    if sha(out / 'config.toml') != p['config_sha256'] or tree_hashes(HERE) != p['adapter_hashes']:
        raise ProtocolError('Registered adapter/config changed')
    if tree_hashes(Path(p['source']) / 'dream_rsi') != p['source_hashes']:
        raise ProtocolError('Registered upstream source changed')
    if p.get('metrics_sha256') and sha(HERE / 'metrics.py') != p['metrics_sha256']:
        raise ProtocolError('Registered RSI metrics implementation changed')
    for row in p['tasks']:
        if row.get('reference_only'):
            folder = out / 'input/real' / row['id']
            if (Path(row['annotation']) != folder or Path(row['video']) != folder / 'reference.mp4'
                    or row['input_hashes'] != {'reference.mp4': row['video_sha256']}):
                raise ProtocolError('Invalid reference-only input')
        if tree_hashes(Path(row['annotation'])) != row['input_hashes']:
            raise ProtocolError('Frozen input changed: ' + row['id'])
    validate_split(p['tasks'], training_only=p.get('training_only', False), test_only=p.get('test_only', False))
    return p


@contextlib.contextmanager
def snapshot_stage(destination):
    """Publish only complete snapshots; failed validation cannot create an Ak."""
    destination = Path(destination)
    if destination.exists():
        raise ProtocolError('Never overwrite a frozen version')
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.' + destination.name + '-', dir=destination.parent))
    try:
        yield stage
        if destination.exists():
            raise ProtocolError('Never overwrite a frozen version')
        stage.rename(destination)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def verify_snapshot(snapshot):
    meta = read_json(snapshot / 'snapshot.json')
    actual = tree_hashes(snapshot)
    actual.pop('snapshot.json', None)
    if actual != meta['files']:
        raise ProtocolError('Frozen strategy changed')


class NativeAgent:
    """Keep upstream branching/refinement; bridge each node to native harness."""
    name = '4dcodebench'

    def __init__(self, out, task, plan):
        self.out, self.task, self.plan = out, task, plan

    def run(self, *, workspace, node_dir, log_dir, prompt, **kwargs):
        from dream_rsi.agents.base import AgentResult
        from dream_rsi.exploration.store import NodeStore
        meta = read_json(node_dir / 'meta.json')
        spec = {'out': str(node_dir / 'native'), 'annotation': self.task['annotation'],
                'config': str(self.out / 'config.toml'), 'feedback_metric': self.plan['feedback_metric'],
                'local_table': str(self.out / 'scores/native_candidates.csv')}
        if self.task.get('reference_only'):
            spec.update(reference_case='real/' + self.task['id'],
                        reference_sha256=self.task['video_sha256'])
        if self.plan.get('visual_self_evaluation'):
            spec['self_evaluation_rubric'] = (workspace / 'self_evaluation_rubric.md').read_text()
            from eager4d.ccse.class_evaluation import requires_delivery
            from .evaluator_delivery import enabled
            if requires_delivery(self.plan) or enabled(self.plan):
                spec.update(evaluator_delivery_protocol=self.plan.get('visual_self_evaluation_delivery_protocol') or
                    self.plan['class_self_evaluation_protocol'],rsi_run=str(self.out))
        if self.plan.get('video_evaluation_contract'):
            spec.update(video_evaluation_contract=self.plan['video_evaluation_contract'],
                        agent_qa=self.plan.get('agent_qa', False), video_id=self.task['video_id'])
        spec['filesystem_isolation'] = self.plan.get('reconstruction_filesystem_isolation')
        guidance = workspace / 'directions/reconstruction.md'
        if self.plan.get('direction_mode') == 'global' and guidance.is_file():
            spec['history_guidance'] = guidance.read_text()
        if meta.get('parent_id'):
            parent = NodeStore(workspace).get_node_dir(meta['parent_id'])
            if (parent / 'artifact/solution').is_dir():
                spec['parent_solution'] = str(parent / 'artifact/solution')
                # Archived protocols retain their original feedback visibility.
                if self.plan.get('reconstruction_receives_metric_feedback', True):
                    spec['parent_feedback'] = json.dumps(read_json(parent / 'feedback.json'))
        from .hooks import candidate_guidance
        candidate_guidance(self.out, self.task, self.plan, workspace, node_dir, spec)
        write_json(node_dir / 'worker_spec.json', spec)
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / 'upstream_prompt.txt').write_text(prompt)
        command = [sys.executable, '-m', 'eager4d.evolution.native_worker',
                   '--spec', str(node_dir / 'worker_spec.json')]
        if os.environ.get('DRSI_GPU_LOCK'):
            command = ['flock', os.environ['DRSI_GPU_LOCK'], *command]
        with (log_dir / 'native_worker.log').open('w') as log:
            result = subprocess.run(command, cwd=ROOT,
                                    stdout=log, stderr=subprocess.STDOUT)
        refresh_metrics(self.out)
        if self.plan.get('top_level_metric_feedback'):
            from .feedback_table import refresh
            refresh(self.out)
        return AgentResult(status='ok' if result.returncode == 0 else 'failed',
                           message=f'native worker exit {result.returncode}')


def explore(out, workspace, task, snapshot, p, *, history_enabled=True):
    from dream_rsi.env.runner import run_live
    from dream_rsi.exploration.config import ExploreConfig
    from dream_rsi.policy.load import load_policy
    from dream_rsi.orchestrate import write_live_cycle_manifest
    verify_snapshot(snapshot)
    workspace.mkdir(parents=True, exist_ok=True)
    if p.get('visual_self_evaluation'):
        from .self_evaluation import policy_rubric
        frozen_rubric = snapshot / 'self_evaluation_rubric.md'
        (workspace / 'self_evaluation_rubric.md').write_text(
            frozen_rubric.read_text() if frozen_rubric.exists() else policy_rubric(snapshot / 'policy.py'))
    direction_mode = 'off'
    if history_enabled and p.get('direction_mode') == 'global' and (snapshot / 'directions').is_dir():
        shutil.copytree(snapshot / 'directions', workspace / 'directions', dirs_exist_ok=True)
        direction_mode = 'global'
    problem = workspace / 'video_task.txt'
    problem.write_text('Reconstruct the reference video using native 4DCodeBench.\n')
    policy = load_policy(snapshot / 'policy.py', config={'max_width': p['width'], 'max_refine': p['refine']})
    policy_dir = workspace / 'policy'
    policy_dir.mkdir(exist_ok=True)
    shutil.copy2(snapshot / 'policy.py', policy_dir / 'method.py')
    run = run_live(workspace, NativeAgent(out, task, p), policy=policy,
                   config=ExploreConfig(problem=problem, evaluator=HERE / 'evaluator.py',
                                        eval_python=sys.executable),
                   budget=p['candidate_budget'], max_width=p['width'], max_refine=p['refine'],
                   max_workers=1, direction_mode=direction_mode)
    write_live_cycle_manifest(workspace, cycle=0, policy_source=str(snapshot / 'policy.py'),
                              policy=policy, run=run, max_workers=1, max_width=p['width'],
                              max_refine=p['refine'], max_steps=p['candidate_budget'])
    # Selection is predeclared and uses no human annotations or outer scores.
    candidates = []
    for feedback in sorted(workspace.glob('explore_b*/attempt_*/feedback.json')):
        candidates.append((read_json(feedback)['score'], str(feedback.parent)))
    if not candidates:
        raise ProtocolError('No scored candidate; cannot fabricate a video score')
    selected = max(candidates, key=lambda x: (x[0], x[1]))
    write_json(workspace / 'selected.json', {'node': selected[1], 'internal_score': selected[0],
                                           'metric': p['feedback_metric'], 'candidate_count': len(candidates)})
    return Path(selected[1])


def write_results(out, results):
    folder = out / 'scores'
    folder.mkdir(exist_ok=True)
    fields = list(dict.fromkeys(k for row in results for k in row))
    temp = folder / 'rsi_scores.csv.tmp'
    with temp.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    temp.replace(folder / 'rsi_scores.csv')
    # Paired differences per held-out video, with missing readings left empty.
    deltas = []
    by_video = {}
    for row in results:
        by_video.setdefault(row['video_id'], {})[row['agent_version']] = row
    for video, versions in by_video.items():
        if 'A0' not in versions:
            continue
        for version in sorted((v for v in versions if v != 'A0'), key=lambda v: int(v[1:])):
            if version not in versions:
                continue
            delta = {'video_id': video, 'agent_version': version}
            for key, value in versions[version].items():
                if key in {'trial', 'candidate_count'}:
                    continue
                try:
                    delta[key + '_delta_vs_A0'] = float(value) - float(versions['A0'][key])
                except (ValueError, TypeError, KeyError):
                    pass
            deltas.append(delta)
    write_json(folder / 'paired_deltas.json', deltas)
