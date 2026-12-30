"""Ordered training and independent frozen-checkpoint evaluation.

Uses the upstream proposer and semantic summarizer. This is not a claim of a
certified hidden test or an ablation of experience encoded in learned policies.
"""
import csv
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time

from . import entry
from .feedback_table import attach_to_learning, refresh as feedback_refresh
from .metrics import session_usage, table
from eager4d.backbone.tool.common import ProtocolError, read_json, sha, write_json


def reconstruction_guidance(catalog):
    """Only mechanism recommendations cross the reconstruction boundary.

    Raw scores, measured outcomes and metric tables stay on the host. Free-text
    fields mentioning evaluation are omitted rather than copied verbatim.
    """
    forbidden = re.compile(r'scor[ei]|reward|DINO|IoU|recall|accuracy|metric|\bQA\b|评分|分数|得分|准确率', re.I)
    lines = ['Use these training-derived mechanisms when appropriate for this video.']
    for item in catalog.get('directions', []):
        text = ' '.join(str(item.get(k, '')) for k in ('title', 'description'))
        if text.strip() and not forbidden.search(text):
            lines.append('- ' + text[:1000])
    for item in catalog.get('candidates', []):
        text = ' '.join(str(item.get(k, '')) for k in ('title', 'instruction', 'avoid_repeating'))
        if text.strip() and not forbidden.search(text):
            lines.append('- ' + text[:1000])
    return '\n'.join(lines)[:12000] + '\n'


def summarize(out, workspace, version, cycle, provider):
    """Summarize all training attempts; never collect held-out attempts."""
    from dream_rsi.agents import load_agent
    from dream_rsi.learning.directions.summarize import run_direction_summary
    semantic = out / 'semantic_memory'
    history = semantic / 'history'
    history.mkdir(parents=True, exist_ok=True)
    archived = history / f'train{cycle:03d}'
    if not archived.exists():
        archived.symlink_to(workspace, target_is_directory=True)
    stage = out / 'direction_summaries' / version
    home = stage / 'codex_home'
    if not home.exists():
        entry.fresh_codex_home(provider, home)
    prior = os.environ['CODEX_HOME']
    started = time.time()
    os.environ['CODEX_HOME'] = str(home)
    try:
        result = run_direction_summary(semantic, load_agent('codex'), cycle=cycle,
                                       task='Cross-video reconstruction training mechanisms')
        write_json(stage / 'result.json', result.to_dict())
        if not result.ok:
            raise ProtocolError('Semantic summarizer failed: ' + str(result.error))
        catalog = read_json(semantic / 'directions/current.json')
        coverage = catalog.get('generated_from', {})
        if coverage.get('missing_attempt_count', 0):
            raise ProtocolError('Semantic summarizer has incomplete attempt coverage')
        (semantic / 'directions/reconstruction.md').write_text(reconstruction_guidance(catalog))
    finally:
        os.environ['CODEX_HOME'] = prior
        write_json(stage / 'receipt.json', dict(wall_seconds=time.time()-started,
                                               codex_home=str(home), cycle=cycle))
    return semantic / 'directions'


def freeze(out, version, policy, pool, directions=None, parent=None):
    # Include historical memory in the same immutable version hash as policy.
    destination = out / 'snapshots' / version
    from .self_evaluation import policy_rubric
    from eager4d.ccse import class_evaluation
    plan=read_json(out/'protocol.json') if (out/'protocol.json').exists() else {}
    if version!='A0' and class_evaluation.requires_delivery(plan):
        receipt=read_json(out/'abstraction'/version/'evaluator_delivery.json')
        stage=out/'abstraction'/version
        if receipt['status']!='DELIVERED' or receipt['inputs']['policy_sha256']!=sha(policy):
            raise ProtocolError('A complete evaluator must be delivered for the selected policy')
        rubric=(stage/'delivered_self_evaluation_rubric.json').read_text()
        if sha(stage/'delivered_self_evaluation_rubric.json')!=receipt['rubric_sha256']:
            raise ProtocolError('Delivered self-evaluator changed before freeze')
    else:
        from .evaluator_delivery import enabled,deliver
        if version!='A0' and enabled(plan):
            delivery=deliver(out,version,policy)
            rubric=(delivery/'rubric.json').read_text()
        else:
            rubric = policy_rubric(policy)
    from .hooks import freeze_method
    with entry.snapshot_stage(destination) as stage:
        shutil.copy2(policy, stage / 'policy.py')
        (stage / 'self_evaluation_rubric.md').write_text(rubric)
        if version!='A0' and not class_evaluation.requires_delivery(plan) and enabled(plan):
            shutil.copy2(delivery/'receipt.json',stage/'self_evaluator_delivery.json')
        if pool.exists():
            shutil.copytree(pool, stage / 'trace_pool')
        if directions:
            (stage / 'directions').mkdir()
            for name in ('current.json', 'current.md', 'reconstruction.md'):
                shutil.copy2(directions / name, stage / 'directions' / name)
        freeze_method(out, version, stage)
        write_json(stage / 'snapshot.json', dict(version=version, parent=parent, variant=plan.get('variant'),
            files=entry.tree_hashes(stage), policy_changed=parent is None or
            sha(policy) != sha(out / 'snapshots' / parent / 'policy.py')))
    return destination


def refresh(out):
    """Refresh run-local cost and metric tables."""
    entry.refresh_metrics(out)
    if read_json(out / 'protocol.json').get('visual_self_evaluation'):
        from .self_evaluation_metrics import refresh as refresh_self
        refresh_self(out)
    feedback_refresh(out)
    folder = out / 'scores'
    if read_json(out / 'protocol.json').get('test_only'):
        from .stability import report
        report(out)
    sessions = []
    for home in (out / 'direction_summaries').glob('*/codex_home'):
        sessions.extend((p, 'direction_summary', home.parent.name)
                        for p in home.glob('sessions/**/rollout-*.jsonl'))
    cache_path = folder / 'rsi_additional_token_cache.json'
    cache = read_json(cache_path) if cache_path.exists() else {}
    usage, diagnostics = session_usage(sessions, cache)
    write_json(cache_path, cache)
    table(folder / 'rsi_additional_token_sessions.csv', usage,
          ['phase', 'agent_version', 'session_id', 'total_tokens'])
    write_json(folder / 'rsi_additional_token_diagnostics.json', diagnostics)
    combined = []
    base = folder / 'rsi_token_sessions.csv'
    if base.exists():
        with base.open(encoding='utf-8-sig') as handle:
            combined = list(csv.DictReader(handle))
    combined += usage
    costs = []
    for phase, version in sorted({(r['phase'], r['agent_version']) for r in combined}):
        rows = [r for r in combined if (r['phase'], r['agent_version']) == (phase, version)]
        costs.append(dict(phase=phase, agent_version=version, sessions=len(rows),
            **{k: sum(int(r[k]) for r in rows) for k in ('input_tokens', 'cached_input_tokens',
                    'output_tokens', 'reasoning_output_tokens', 'total_tokens')}))
    table(folder / 'rsi_experiment_costs.csv', costs,
          ['phase', 'agent_version', 'sessions', 'input_tokens', 'output_tokens', 'total_tokens'])


def execute(out):
    import fcntl
    p = entry.verify(out)
    sys.path.insert(0, p['source'])
    with (out / 'runtime/run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = read_json(out / 'progress.json')
        os.environ.update(CODEX_HOME=str(out / 'runtime/provider'), CODEX_MODEL=p['model'],
                          CODEX_PLAIN_EXEC='1', CODEX_EXEC_TIMEOUT_SEC='1800',
                          CODEX_EXTRA_ARGS='--dangerously-bypass-approvals-and-sandbox --disable memories --disable external_agent_memory_import')
        os.environ['PYTHONPATH'] = p['source'] + os.pathsep + str(entry.ROOT)
        if p.get('test_only'):
            state['versions_ready'] = p['evaluation_versions']
            for version in p['evaluation_versions']:
                entry.verify_snapshot(out / 'snapshots' / version)
        else:
            train(out, p, state)
        for version in p['evaluation_versions']:
            for task in (r for r in p['tasks'] if r['split'] == 'test'):
                results = state.setdefault('test_results', [])
                identity = (version, task['video_id'])
                existing = next((r for r in results if (r['agent_version'], r['video_id']) == identity), None)
                snapshot = out / 'snapshots' / version
                if existing is None:
                    state.update(status='EVALUATING', version=version, active=task['video_id'], history_arm='ON')
                    write_json(out / 'progress.json', state)
                    workspace = out / 'test' / version / entry.workspace_key(task)
                    selected = (Path(read_json(workspace / 'selected.json')['node'])
                                if (workspace / 'selected.json').exists() else
                                entry.explore(out, workspace, task, snapshot, p))
                    existing = read_json(selected / 'outer_metrics.json')
                    existing.update(method=p.get('variant', 'eager4d'), agent_version=version, split='test',
                        memory='POLICY_AND_HISTORY', run_id=out.name, source_group=task['source_group'],
                        selected_node=str(selected), snapshot_sha256=sha(snapshot / 'snapshot.json'),
                        evaluation_group=task['evaluation_group'], history_arm='ON')
                    results.append(existing)
                    write_json(out / 'progress.json', state)
                    entry.write_results(out, results)
                    refresh(out)
                entry.verify_snapshot(snapshot)
        state.update(status='COMPLETE', active=None)
        write_json(out / 'progress.json', state)
        refresh(out)


def train(out, p, state):
    from dream_rsi.learning.allocate import allocate_learning_workspace, refresh_learning_baseline_preset
    from dream_rsi.learning.discover import DiscoverConfig
    from .hooks import discover as run_discover_sync
    from dream_rsi.learning.trace_pool import append_trace, write_pool_manifest
    from dream_rsi.orchestrate import _discover_ok
    pool = out / 'replay'
    if not (out / 'snapshots/A0').exists():
        initial = out / 'runtime/initial_policy.py'
        initial.write_text('from dream_rsi.policy.baseline import ParallelRefineMethod as OptimalPolicy\n')
        freeze(out, 'A0', initial, pool)
    state['versions_ready'] = ['A0']
    for index, task in enumerate(r for r in p['tasks'] if r['split'] == 'train'):
        current, following = f'A{index}', f'A{index+1}'
        if (out / 'snapshots' / following).exists():
            entry.verify_snapshot(out / 'snapshots' / following)
            state['versions_ready'].append(following)
            continue
        state.update(status='TRAINING', active=task['video_id'], version=current)
        state.pop('error', None)
        state.pop('error_type', None)
        write_json(out / 'progress.json', state)
        workspace = out / 'train' / current / entry.workspace_key(task)
        if not (workspace / 'selected.json').exists():
            entry.explore(out, workspace, task, out / 'snapshots' / current, p)
        from eager4d.ccse.class_evaluation import requires_delivery
        from .evaluator_delivery import enabled as delivery_enabled
        if requires_delivery(p) or delivery_enabled(p):
            from .assessment_delivery import require_train_deliveries
            require_train_deliveries(workspace)
        append_trace(pool, current + '-' + task['id'], workspace / 'raw_scores.json')
        write_pool_manifest(pool)
        state.update(status='SUMMARIZING', version=following)
        write_json(out / 'progress.json', state)
        directions = summarize(out, workspace, following, index, out / 'runtime/provider')
        learning = out / 'learning' / following
        if not learning.exists():
            allocate_learning_workspace(workspace, dest=learning)
        refresh_learning_baseline_preset(learning, overrides={'max_width': p['width'], 'max_refine': p['refine']})
        shutil.copytree(pool, learning / 'trace_pool', dirs_exist_ok=True)
        summary_file = learning / 'directions/direction_summary.json'
        summary_file.parent.mkdir(exist_ok=True)
        shutil.copy2(directions / 'current.json', summary_file)
        attach_to_learning(out, learning)
        manifest = read_json(learning / 'manifest.json')
        prompt = learning / manifest['prompt']
        text = prompt.read_text()
        if '## Cumulative semantic mechanisms' not in text:
            prompt.write_text(text + '\n## Cumulative semantic mechanisms\n'
                'Read directions/direction_summary.json for training-derived mechanisms and failures. '
                'You may read all training feedback. Do not inspect held-out inputs or labels.\n')
        if p.get('visual_self_evaluation'):
            from .video_evaluation import attach_learning
            attach_learning(out, learning, out / 'snapshots' / current / 'policy.py')
        # The current task's class evidence guides this same policy update.
        from eager4d import class_meta
        if class_meta.enabled(p):
            state.update(status='ABSTRACTING_CLASSES', version=following)
            write_json(out / 'progress.json', state)
            class_meta.prepare_improver(out, following, current, learning)
        state.update(status='LEARNING', version=following)
        write_json(out / 'progress.json', state)
        home = learning / 'codex_home'
        if not home.exists():
            entry.fresh_codex_home(out / 'runtime/provider', home)
        started, prior = time.time(), os.environ['CODEX_HOME']
        os.environ['CODEX_HOME'] = str(home)
        try:
            summary = run_discover_sync(DiscoverConfig(learning_root=learning, agent='codex',
                rounds=p['discover_rounds'], retry_rounds=1, max_retry_batches=1,
                evaluate_incumbent=True, max_workers=1, stream=False, eval_timeout_sec=300))
        finally:
            os.environ['CODEX_HOME'] = prior
            with (learning / 'stage_receipts.jsonl').open('a') as handle:
                handle.write(json.dumps(dict(started_unix=started, ended_unix=time.time(),
                    wall_seconds=time.time()-started, codex_home=str(home))) + '\n')
            refresh(out)
        if not _discover_ok(summary):
            raise ProtocolError('No qualified policy: ' + following)
        from .hooks import update_method
        update_method(out, following, learning, summary, current)
        freeze(out, following, Path(summary['method_file']), pool, directions, parent=current)
        state['versions_ready'].append(following)
        write_json(out / 'progress.json', state)
        refresh(out)
