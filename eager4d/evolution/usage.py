"""Run-local reconstruction resource accounting, including completion intervals.

Token boundaries use the latest cumulative Codex usage event available by the
completion timestamp. They are reporting-aligned estimates, not GPU render costs.
No benchmark scores, credentials or transcript text are copied into these reports.
"""
import csv
from datetime import datetime
import json
import math
from pathlib import Path

from eager4d.backbone.tool.common import read_json, write_json

TOKENS = ('input_tokens', 'cached_input_tokens', 'output_tokens', 'reasoning_output_tokens')


def timestamp(value):
    if isinstance(value, (int, float)):
        return float(value)
    return datetime.fromisoformat(value.replace('Z', '+00:00')).timestamp()


def lines(path):
    with path.open() as handle:
        for line in handle:
            try:
                yield json.loads(line)
            except ValueError:
                continue  # live or truncated final record


def token_series(directory):
    sessions, diagnostics = {}, []
    for path in sorted((directory / 'session').rglob('rollout-*.jsonl')):
        sid, events = None, []
        for item in lines(path):
            payload = item.get('payload') or {}
            if not isinstance(payload, dict):
                continue
            if item.get('type') == 'session_meta':
                sid = payload.get('id') or payload.get('session_id')
            if item.get('type') != 'event_msg' or payload.get('type') != 'token_count':
                continue
            usage = (payload.get('info') or {}).get('total_token_usage') or {}
            if not all(type(usage.get(k)) is int and usage[k] >= 0 for k in TOKENS):
                continue
            try:
                t = timestamp(item['timestamp'])
            except (ValueError, TypeError, KeyError):
                continue
            if not math.isfinite(t) or usage['cached_input_tokens'] > usage['input_tokens']:
                continue
            events.append((t, {k: usage[k] for k in TOKENS}))
        if not sid or not events:
            continue
        events.sort(key=lambda pair: pair[0])
        if any(any(b[k] < a[k] for k in TOKENS) for (_, a), (_, b) in zip(events, events[1:])):
            diagnostics.append({'session_id': sid, 'status': 'nonmonotonic_usage'})
            continue
        # A copied/resumed session has the same identity; never sum its copies.
        existing = sessions.get(sid, [])
        if not existing or sum(events[-1][1].values()) > sum(existing[-1][1].values()):
            sessions[sid] = events
    return sessions, diagnostics


def cumulative(sessions, end=None):
    if not sessions:
        return {**dict.fromkeys(TOKENS), 'total_tokens': None}
    total = dict.fromkeys(TOKENS, 0)
    for events in sessions.values():
        usable = [usage for t, usage in events if end is None or t <= end]
        if usable:
            for key in TOKENS:
                total[key] += usable[-1][key]
    total['total_tokens'] = total['input_tokens'] + total['output_tokens']
    return total


def write_table(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def collect(directory):
    directory = Path(directory)
    record = read_json(directory / 'run.json')
    sessions, diagnostics = token_series(directory)
    report = directory / 'session/.codex/sessions/omnirsi_build_guard.jsonl'
    events = list(lines(report)) if report.exists() else []
    starts = [e['timestamp'] for e in events if e.get('event') == 'started']
    completions = [e for e in events if e.get('event') == 'completed']
    finishes = [e['timestamp'] for e in events if e.get('event') == 'finished']
    mode = next((e.get('budget_mode') for e in events if e.get('event') == 'started'), None)
    completion_known = mode == 'completed_reconstructions'
    start = starts[0] if starts else None
    previous_time, previous_tokens = start, dict.fromkeys((*TOKENS, 'total_tokens'), 0)
    iterations = []
    for index, event in enumerate(completions, 1):
        end = event['timestamp']
        usage = cumulative(sessions, end)
        delta = {k: usage[k] - previous_tokens[k] if usage[k] is not None else None for k in usage}
        iterations.append(dict(iteration=index, status='completed', started_epoch=previous_time,
                               completed_epoch=end, wall_seconds=end-previous_time if previous_time is not None else None,
                               **delta))
        previous_time, previous_tokens = end, usage
    total = cumulative(sessions)
    # Legacy run.json separates uncached and cached input. Codex total_usage includes both.
    if not sessions and isinstance(record.get('usage'), dict):
        legacy = record['usage']
        if all(type(legacy.get(k)) is int for k in TOKENS):
            total = {k: legacy[k] for k in TOKENS}
            total['input_tokens'] += total['cached_input_tokens']
            total['total_tokens'] = total['input_tokens'] + total['output_tokens']
    tail = {k: total[k]-previous_tokens[k] if total[k] is not None and previous_tokens[k] is not None else None for k in total}
    summary = dict(schema='reconstruction-usage-v1', model=record.get('model'), case=record.get('case'),
                   trial=record.get('trial'), agent_exit=record.get('agent_exit'),
                   delivered=record.get('delivered'), agent_seconds=record.get('agent_seconds'),
                   completed_reconstructions=len(completions) if completion_known else None,
                   usage_status='reported' if total['total_tokens'] is not None else 'missing',
                   token_source='codex_cumulative_events' if sessions else 'legacy_run_usage' if total['total_tokens'] is not None else None,
                   **total, iterations=iterations,
                   post_last_completion=dict(wall_seconds=finishes[-1]-previous_time if finishes and previous_time is not None else None, **tail),
                   diagnostics=diagnostics,
                   semantics='input includes cached; reasoning is part of output; total=input+output. '
                             'Iteration tokens use latest reported cumulative usage at completion boundaries. '
                             'Intervals include planning, retries, code, rendering and checks; not pure render time. '
                             'Previews and failed builds do not count. Tail includes final checks/agent completion.')
    write_json(directory / 'resource_usage.json', summary)
    write_table(directory / 'reconstruction_iterations.csv', iterations,
                ['iteration','status','started_epoch','completed_epoch','wall_seconds',*TOKENS,'total_tokens'])
    return summary


def refresh(out):
    out = Path(out)
    rows = []
    for path in sorted((out / 'reconstruction/runs').rglob('run.json')):
        summary = collect(path.parent)
        rows.append(dict(run_path=str(path.parent.relative_to(out)), **summary))
    write_table(out / 'scores/reconstruction_usage.csv', rows,
                ['run_path','model','case','trial','agent_exit','delivered','agent_seconds',
                 'completed_reconstructions','usage_status','token_source',*TOKENS,'total_tokens'])
    return rows



def refresh_batch(out, tasks):
    """Aggregate already-written child reports, without reprocessing old transcripts."""
    out = Path(out)
    resource_rows, evaluation_rows = [], []
    for task in tasks:
        child = out / task['run']
        table = child / 'scores/reconstruction_usage.csv'
        if table.exists():
            with table.open(encoding='utf-8-sig', newline='') as handle:
                resource_rows.extend(dict(row, video_id=task['video_id'], child_run=task['run']) for row in csv.DictReader(handle))
        assessment = child / 'scores/self_evaluation.json'
        if assessment.exists():
            value = read_json(assessment)
            scores = value.get('record', {}).get('scores', {})
            for dimension in value.get('dimensions', []):
                evaluation_rows.append(dict(video_id=task['video_id'], child_run=task['run'],
                    status=value['status'], rubric_sha256=value['rubric_sha256'], direction=dimension['id'],
                    score=scores.get(dimension['id']), confidence=value.get('record', {}).get('confidence')))
    write_table(out / 'scores/reconstruction_usage.csv', resource_rows,
                ['video_id','child_run','run_path','model','case','trial','agent_exit','delivered','agent_seconds',
                 'completed_reconstructions','usage_status','token_source',*TOKENS,'total_tokens'])
    write_table(out / 'scores/self_evaluation.csv', evaluation_rows,
                ['video_id','child_run','status','rubric_sha256','direction','score','confidence'])
