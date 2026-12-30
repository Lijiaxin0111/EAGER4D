"""Run-local RSI observations, refreshed after candidates and learning stages.

Never infer correct reuse, hidden-test certification, or missing usage from scores.
Token counters are provider-reported session totals, not billing receipts.
"""
import csv
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

METRICS = ('semantic_dinov3', 'flow_distribution', 'track2d_dtw',
           'dynamic_iou', 'dynamic_recall', 'qa_accuracy', 'depth_error')
TOKEN_FIELDS = ('input_tokens', 'cached_input_tokens', 'output_tokens', 'reasoning_output_tokens')


def read(path):
    return json.loads(Path(path).read_text())


def number(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (ValueError, TypeError):
        return None


def table(path, rows, fields=()):
    fields = list(dict.fromkeys([*fields, *(k for row in rows for k in row)]))
    tmp = path.with_suffix('.csv.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def selection_metrics(candidates, selected):
    output = []
    for metric in METRICS:
        valid = [c for c in candidates if number(c.get(metric)) is not None]
        utility = lambda c: (-1 if metric == 'depth_error' else 1) * float(c[metric])
        pairs = correct = ties = 0
        for a, b in itertools.combinations(valid, 2):
            if number(a.get('semantic_dinov3')) is None or number(b.get('semantic_dinov3')) is None:
                continue
            delta = utility(a) - utility(b)
            if abs(delta) <= 1e-12:
                ties += 1
                continue
            pairs += 1
            internal = float(a['semantic_dinov3']) - float(b['semantic_dinov3'])
            correct += int(abs(internal) > 1e-12 and (internal > 0) == (delta > 0))
        value = number(selected.get(metric))
        regret = max(map(utility, valid)) - utility(selected) if valid and value is not None else None
        output.append(dict(metric=metric, selected_score=value, scored_candidates=len(valid),
                           selection_regret=regret, rank_correct=correct, rank_pairs=pairs,
                           rank_external_ties=ties, rank_accuracy=correct / pairs if pairs else None,
                           status='OBSERVED_CANDIDATES_ONLY' if regret is not None else 'MISSING_SCORE'))
    return output


def session_usage(paths, cache=None):
    """Deduplicate copied/resumed sessions; repeated cumulative events count once."""
    sessions, diagnostics = {}, []
    for path, phase, version in paths:
        stat = path.stat()
        fingerprint = [stat.st_size, stat.st_mtime_ns, phase, version]
        cached = cache.get(str(path), {}) if cache is not None else {}
        if cached.get('fingerprint') == fingerprint:
            sid, best = cached['session_id'], cached['usage']
            if best:
                old = sessions.get(sid)
                row = dict(session_id=sid, phase=phase, agent_version=version, source=str(path),
                           **{k: best[k] for k in TOKEN_FIELDS})
                row.update(uncached_input_tokens=best['input_tokens']-best['cached_input_tokens'],
                           total_tokens=best['input_tokens']+best['output_tokens'])
                if old and (old['phase'], old['agent_version']) != (phase, version):
                    diagnostics.append({'source': str(path), 'status': 'SESSION_CROSSES_STAGES', 'session_id': sid})
                elif old is None or row['total_tokens'] > old['total_tokens']:
                    sessions[sid] = row
            diagnostics += cached.get('diagnostics', [])
            continue
        error_start = len(diagnostics)
        sid, best, previous = None, None, None
        try:
            with path.open() as handle:
                for line in handle:
                    try:
                        item = json.loads(line)
                    except ValueError:
                        continue  # a process may still be appending its last line
                    payload = item.get('payload')
                    if not isinstance(payload, dict):
                        continue
                    if item.get('type') == 'session_meta':
                        sid = payload.get('id') or payload.get('session_id')
                    if item.get('type') != 'event_msg' or payload.get('type') != 'token_count':
                        continue
                    usage = (payload.get('info') or {}).get('total_token_usage')
                    if not usage or not all(isinstance(usage.get(k), int) and usage[k] >= 0 for k in TOKEN_FIELDS):
                        continue
                    if usage['cached_input_tokens'] > usage['input_tokens']:
                        diagnostics.append({'source': str(path), 'status': 'INVALID_CACHE_COUNTER'})
                        continue
                    if previous and any(usage[k] < previous[k] for k in TOKEN_FIELDS):
                        diagnostics.append({'source': str(path), 'status': 'NONMONOTONIC_COUNTERS'})
                        best = None
                        break
                    previous = usage
                    best = usage
        except OSError as exc:
            diagnostics.append({'source': str(path), 'status': type(exc).__name__})
            continue
        if cache is not None:
            cache[str(path)] = dict(fingerprint=fingerprint, session_id=sid, usage=best,
                                   diagnostics=diagnostics[error_start:])
        if sid and best:
            row = dict(session_id=sid, phase=phase, agent_version=version, source=str(path),
                       **{k: best[k] for k in TOKEN_FIELDS})
            row['uncached_input_tokens'] = best['input_tokens'] - best['cached_input_tokens']
            row['total_tokens'] = best['input_tokens'] + best['output_tokens']
            old = sessions.get(sid)
            if old and (old['phase'], old['agent_version']) != (phase, version):
                diagnostics.append({'source': str(path), 'status': 'SESSION_CROSSES_STAGES', 'session_id': sid})
                continue
            if old is None or row['total_tokens'] > old['total_tokens']:
                sessions[sid] = row
    return list(sessions.values()), diagnostics


def refresh(root):
    root = Path(root).resolve()
    out = root / 'scores'
    out.mkdir(exist_ok=True)
    attempts, paths, stages, judge_calls = [], [], [], []
    judge_ids = set()
    for phase in ('train', 'test'):
        for spec in sorted((root / phase).glob('*/**/worker_spec.json')):
            node = spec.parent
            version = node.relative_to(root).parts[1]
            metadata = read(node / 'meta.json')
            runs = list((node / 'native/reconstruction/runs').glob('**/run.json'))
            usage_paths = []
            for run in runs:
                usage_paths += list((run.parent / 'session').glob('**/rollout-*.jsonl'))
            paths += [(p, phase, version) for p in usage_paths]
            for response_path in (node / 'native/scores/annotations').glob('**/qa/*/attempt_*.json'):
                response = read(response_path).get('response', {})
                identity = response.get('id') or str(response_path)
                if identity in judge_ids:
                    continue
                judge_ids.add(identity)
                usage = response.get('usage') or {}
                judge_calls.append(dict(phase=phase, agent_version=version, response_id=identity,
                    model=response.get('model'), input_tokens=usage.get('prompt_tokens'),
                    output_tokens=usage.get('completion_tokens'),
                    total_tokens=usage.get('total_tokens'), source=str(response_path),
                    status='RECORDED_VIDEO_QA_USAGE' if usage else 'USAGE_UNAVAILABLE'))
            data = read(runs[0]) if len(runs) == 1 else {}
            receipt = node / 'native/logs/run/receipt.json'
            metrics = read(node / 'outer_metrics.json') if (node / 'outer_metrics.json').exists() else {}
            attempts.append(dict(phase=phase, agent_version=version,
                node=str(node), video_id=metrics.get('video_id'), node_id=metadata['id'],
                parent_id=metadata.get('parent_id'), search=str(node.parent.parent),
                delivered=data.get('delivered'), scored=(node / 'feedback.json').exists(),
                agent_exit=data.get('agent_exit'), token_transcripts=len(usage_paths),
                steps=data.get('steps'), tool_calls=data.get('tool_calls'),
                allowed_build_runs=(data.get('build_guard') or {}).get('allowed_build_runs'),
                completed_reconstructions=(data.get('build_guard') or {}).get('completed_reconstructions'),
                budget_mode=(data.get('build_guard') or {}).get('budget_mode'),
                agent_seconds=data.get('agent_seconds'),
                reconstruction_seconds=read(receipt).get('wall_seconds') if receipt.exists() else None,
                candidate_seconds=metrics.get('candidate_wall_seconds')))
    # Learning has a dedicated CODEX_HOME per version; excludes reconstruction and QA sessions.
    for home in sorted((root / 'learning').glob('*/codex_home')):
        version = home.parent.name
        paths += [(p, 'learning', version) for p in home.glob('sessions/**/rollout-*.jsonl')]
    cache_path = out / 'rsi_token_cache.json'
    cache = read(cache_path) if cache_path.exists() else {}
    sessions, diagnostics = session_usage(paths, cache)
    from eager4d.backbone.tool.common import write_json
    write_json(cache_path, cache)
    table(out / 'rsi_token_sessions.csv', sessions, ['phase', 'agent_version', 'session_id', *TOKEN_FIELDS, 'total_tokens'])
    table(out / 'rsi_attempts.csv', attempts, ['phase', 'agent_version', 'node', 'delivered', 'scored'])
    grouped = defaultdict(list)
    for row in sessions:
        grouped[row['phase'], row['agent_version']].append(row)
    for (phase, version), rows in sorted(grouped.items()):
        stages.append(dict(phase=phase, agent_version=version, sessions=len(rows),
            **{k: sum(r[k] for r in rows) for k in (*TOKEN_FIELDS, 'uncached_input_tokens', 'total_tokens')},
            status='RECORDED_SESSION_TOTALS_EXCLUDES_SCORING'))
    table(out / 'rsi_learning_costs.csv', [row for row in stages if row['phase'] == 'learning'],
          ['phase', 'agent_version', 'sessions', *TOKEN_FIELDS, 'total_tokens'])
    table(out / 'rsi_costs.csv', stages, ['phase', 'agent_version', 'sessions', *TOKEN_FIELDS, 'total_tokens'])
    table(out / 'rsi_video_qa_costs.csv', judge_calls, ['phase', 'agent_version', 'response_id', 'total_tokens', 'status'])
    operational = []
    groups = defaultdict(list)
    for row in attempts:
        groups[row['phase'], row['agent_version']].append(row)
    for (phase, version), rows in sorted(groups.items()):
        known = [r for r in rows if isinstance(r['delivered'], bool)]
        item = dict(phase=phase, agent_version=version, attempts=len(rows),
                    delivery_known=len(known), delivered=sum(r['delivered'] for r in known),
                    delivery_success_rate=sum(r['delivered'] for r in known) / len(known) if known else None,
                    scored=sum(r['scored'] for r in rows),
                    attempts_without_token_transcript=sum(not r['token_transcripts'] for r in rows))
        for key in ('agent_seconds', 'reconstruction_seconds', 'candidate_seconds', 'allowed_build_runs', 'completed_reconstructions', 'steps', 'tool_calls'):
            values = [number(r[key]) for r in rows if number(r[key]) is not None]
            item[key + '_known_sum'] = sum(values) if values else None
            item[key + '_missing'] = len(rows) - len(values)
        operational.append(item)
    table(out / 'rsi_operations.csv', operational, ['phase', 'agent_version', 'attempts', 'delivery_success_rate'])
    selection, refinements, snapshots, native, promoted, learning_times = [], [], [], [], [], []
    for selected_path in sorted((root / 'test').glob('*/*/selected.json')):
        search = selected_path.parent
        version = search.relative_to(root).parts[1]
        candidates = []
        for path in sorted(search.glob('explore_*/attempt_*/outer_metrics.json')):
            row = read(path)
            row['_node'] = str(path.parent)
            row['_meta'] = read(path.parent / 'meta.json')
            candidates.append(row)
        chosen = read(selected_path)['node']
        selected = next((r for r in candidates if r['_node'] == chosen), None)
        if selected:
            identity = dict(agent_version=version, video_id=selected['video_id'], search=str(search))
            selection += [identity | row for row in selection_metrics(candidates, selected)]
        by_id = {r['_meta']['id']: r for r in candidates}
        for child in candidates:
            parent = by_id.get(child['_meta'].get('parent_id'))
            if parent is None:
                continue
            for metric in METRICS:
                a, b = number(parent.get(metric)), number(child.get(metric))
                refinements.append(dict(agent_version=version, video_id=child['video_id'], metric=metric,
                    parent=parent['_node'], child=child['_node'], parent_score=a, child_score=b,
                    gain=b-a if a is not None and b is not None else None))
    for path in sorted((root / 'snapshots').glob('*/snapshot.json')):
        data = read(path)
        actual_policy = path.parent / 'policy.py'
        from eager4d.backbone.tool.common import sha
        expected = data.get('files', {}).get('policy.py')
        snapshots.append(dict(agent_version=path.parent.name, policy_sha256=expected,
            policy_hash_verified=actual_policy.exists() and sha(actual_policy) == expected,
            policy_changed=data.get('policy_changed'), archived_files=len(data.get('files', {})),
            correct_application=None, status='ASSET_EVIDENCE_NOT_CORRECT_REUSE'))
    for path in sorted((root / 'learning').glob('*/discover_summary.json')):
        data = read(path)
        best = data.get('best_round') or {}
        promoted.append(dict(agent_version=path.parent.name, pareto_reward=best.get('reward'),
            pareto_auc=best.get('pareto_auc'), parallel_penalty=best.get('parallel_penalty'),
            n_training_traces=best.get('n_traces_scored'), n_replay_episodes=best.get('n_execution_episodes'),
            policy_sha256=best.get('method_sha256')))
        for round_info in data.get('rounds', []):
            archive = round_info.get('history_archive')
            score_path = Path(archive) / 'proposal_results/beta_sweep.json' if archive else None
            if score_path and score_path.exists():
                score = read(score_path)
                pareto = score.get('pareto', {})
                native.append(dict(agent_version=path.parent.name, kind=round_info.get('kind'),
                    reward=pareto.get('reward'), pareto_auc=pareto.get('auc'),
                    parallel_penalty=pareto.get('parallel_penalty'), source=str(score_path)))
    for path in sorted((root / 'learning').glob('*/stage_receipts.jsonl')):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            learning_times.append(dict(agent_version=path.parent.name, **row))
    table(out / 'rsi_selection.csv', selection, ['agent_version', 'video_id', 'metric', 'selection_regret', 'rank_accuracy'])
    table(out / 'rsi_refinement.csv', refinements, ['agent_version', 'video_id', 'metric', 'gain'])
    table(out / 'rsi_mechanism_evidence.csv', snapshots, ['agent_version', 'policy_hash_verified', 'correct_application'])
    table(out / 'rsi_learning_rounds.csv', native, ['agent_version', 'kind', 'reward', 'pareto_auc'])
    table(out / 'dream_native_metrics.csv', promoted, ['agent_version', 'pareto_reward', 'pareto_auc', 'parallel_penalty'])
    table(out / 'rsi_learning_times.csv', learning_times, ['agent_version', 'wall_seconds'])
    # Same-video paired changes, then macro-average across videos. Missing is not zero.
    quality, by_video = [], defaultdict(dict)
    score_path = out / 'rsi_scores.csv'
    if score_path.exists():
        with score_path.open(encoding='utf-8-sig') as handle:
            for row in csv.DictReader(handle):
                by_video[row['video_id']][row['agent_version']] = row
    changes = defaultdict(list)
    levels = defaultdict(list)
    for video, versions in by_video.items():
        for version, row in versions.items():
            for metric in METRICS:
                value, initial = number(row.get(metric)), number(versions.get('A0', {}).get(metric))
                if value is not None:
                    levels[version, metric].append(value)
                if value is not None and initial is not None:
                    delta = value - initial
                    quality.append(dict(video_id=video, agent_version=version, metric=metric,
                        value=value, baseline_value=initial, delta_vs_A0=delta,
                        direction='lower' if metric == 'depth_error' else 'higher'))
                    changes[version, metric].append(delta)
    quality_summary = []
    from .bootstrap import interval
    for (version, metric), values in sorted(levels.items()):
        paired = changes[version, metric]
        ci = interval(paired)
        quality_summary.append(dict(agent_version=version, metric=metric, scored_videos=len(values),
            mean=sum(values)/len(values), paired_videos=len(paired),
            mean_delta_vs_A0=ci['mean'], delta_ci_low=ci['ci_low'], delta_ci_high=ci['ci_high'],
            scope='DESCRIPTIVE_PAIRED_TEST_VIDEOS_NOT_ON_OFF_CAUSAL_EFFECT'))
    table(out / 'rsi_quality_deltas.csv', quality, ['video_id', 'agent_version', 'metric', 'delta_vs_A0'])
    table(out / 'rsi_summary.csv', quality_summary, ['agent_version', 'metric', 'mean', 'paired_videos', 'mean_delta_vs_A0'])
    unavailable = [
        ('aulc', 'No complete per-build scored submission history; candidates are not build rounds.'),
        ('on_off_gain', 'No matched experience ON/OFF control; Ak/A0 differences are separate.'),
        ('mechanism_correctness', 'Requires independently reviewed experience opportunities and applications.'),
        ('retention_far_transfer', 'Requires predefined retention and task-distance evaluation opportunities.'),
        ('evaluator_evolution', 'See optional self-evaluation calibration reports when enabled; no guaranteed accuracy improvement.'),
        ('actual_billed_cost_usd', 'Provider billing receipts unavailable.'),
        ('all_scorer_costs', 'Video-QA response usage is separate; complete scoring compute/billing is unavailable.'),
    ]
    table(out / 'rsi_unavailable.csv', [dict(metric=m, value=None, status='NOT_EVALUATED', reason=why) for m, why in unavailable])
    progress = read(root / 'progress.json') if (root / 'progress.json').exists() else {}
    summary = dict(status='RUN_COMPLETE_WITH_EXPLICIT_METRIC_GAPS' if progress.get('status') == 'COMPLETE' else 'PARTIAL_UNTIL_RUN_COMPLETE', attempts=len(attempts), sessions=len(sessions),
        token_diagnostics=diagnostics, scope='Reconstruction and isolated policy-learning session totals; excludes scoring/AgentQA.',
        caveats=['Cached input is included in input; reasoning is included in output.',
                 'Resumed session totals include earlier history; identical session IDs count once.',
                 'Unknown usage remains missing; operations sum is work, not end-to-end elapsed time.',
                 'Selection statistics cover observed scored candidates only.'])
    from eager4d.backbone.tool.common import write_json
    write_json(out / 'rsi_metrics_status.json', summary)
    protocol = read(root / 'protocol.json') if (root / 'protocol.json').exists() else {}
    if protocol.get('video_evaluation_contract'):
        from eager4d.evolution.video_evaluation import refresh_reports
        refresh_reports(root)
    if protocol.get('visual_self_evaluation'):
        from .self_evaluation_metrics import refresh as refresh_self
        refresh_self(root)
    return summary
