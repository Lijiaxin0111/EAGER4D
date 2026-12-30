"""Task-balanced, descriptive class statistics. Never treats attempts as tasks.

These statistics describe Train observations and model hypotheses, not causal
effects or fixed-policy generalization. Missing observations remain None.
"""
from collections import defaultdict
import math
from pathlib import Path

from eager4d.backbone.tool.common import ProtocolError, read_json
from eager4d.heg.hierarchy import validate_hierarchy, support_closure

METRICS = ('flow_distribution', 'track2d_dtw', 'qa_accuracy')


def moments(values):
    """Reciprocal-step EMA: initialize at one case, then give each case one vote."""
    values = [v for v in values if type(v) in (int, float) and math.isfinite(v)]
    n = len(values)
    mean = math.fsum(values) / n if n else None
    return dict(n_tasks=n, mean=mean,
        variance=math.fsum((v - mean)**2 for v in values) / (n-1) if n >= 2 else None,
        variance_kind='sample',
        minimum=min(values) if n else None, maximum=max(values) if n else None,
        last_update_weight=1 / n if n else None)


def task_ledger(evidence, out):
    by_task, nodes = defaultdict(list), {}
    for row in evidence:
        if row['split'] != 'train':
            raise ProtocolError('Class learning accepts Train evidence only')
        by_task[row['task_id']].append(row)
        node = Path(out) / row['evidence_id']
        meta = read_json(node / 'meta.json')
        # Parent IDs are local to a search workspace, not globally unique.
        nodes[(str(node.parents[1]), meta['id'])] = (row, meta)
    pairs = []
    for (workspace, _), (child, meta) in nodes.items():
        parent = nodes.get((workspace, meta.get('parent_id')))
        if parent is None:
            continue
        parent = parent[0]
        if parent['task_id'] != child['task_id'] or parent['snapshot'] != child['snapshot']:
            raise ProtocolError('A refinement comparison must share its task and checkpoint')
        a, b = parent['train_metrics'], child['train_metrics']
        pairs.append(dict(task_id=child['task_id'], parent=parent['evidence_id'],
            child=child['evidence_id'], changes={k:b[k]-a[k] if
                type(a.get(k)) in (int, float) and type(b.get(k)) in (int, float)
                and math.isfinite(a[k]) and math.isfinite(b[k]) else None for k in METRICS}))
    result = {}
    for task, rows in sorted(by_task.items()):
        result[task] = dict(task_id=task, attempts=len(rows),
            failed_or_unscored=sum(r['status'] != 'scored' or r['delivered'] is False
                or r.get('native_status') in ('FAILED', 'ERROR', 'TIMEOUT')
                or (r.get('agent_exit') is not None and r['agent_exit'] != 0) for r in rows),
            snapshots=sorted({r['snapshot'] for r in rows}),
            evidence_ids=[r['evidence_id'] for r in rows],
            candidate_statistics={k:dict(n_valid_candidates=s['n_tasks'],
                mean=s['mean'], variance=s['variance'], minimum=s['minimum'], maximum=s['maximum'])
                for k in METRICS for s in [moments([r['train_metrics'].get(k) for r in rows])]},
            # The first average is within one task; attempts do not increase n_tasks.
            metrics={k:moments([r['train_metrics'].get(k) for r in rows])['mean'] for k in METRICS})
    return result, pairs


def effective_owners(document, class_id, task_id, class_tasks):
    """Follow explicit merge/split lineage, without guessing a new membership."""
    active = {n['id'] for n in document['classes']}
    archives = {r['class']['id']:r for r in document['archive']}
    def walk(key, seen):
        if key in seen:
            raise ProtocolError('Cyclic archived class lineage')
        if key in active:
            return {key} if task_id in class_tasks[key] else set()
        entry = archives.get(key)
        if entry is None:
            raise ProtocolError('Experience references an unknown class identity')
        return set().union(*(walk(v, seen | {key}) for v in entry['replacement_ids']))
    return walk(class_id, set())


def aggregate(document, recipe, evidence, out, experience):
    nodes = validate_hierarchy(document, recipe, evidence)
    sources = {r['evidence_id']:r for r in evidence}
    ledger, pairs = task_ledger(evidence, out)
    class_tasks = {key:sorted({sources[e]['task_id'] for e in ids})
                   for key, ids in support_closure(nodes).items()}
    records = defaultdict(list)
    for record in experience['case_records']:
        for owner in effective_owners(document, record['class_id'], record['task_id'], class_tasks):
            records[owner].append(record)
    classes = {}
    for key in sorted(nodes):
        tasks = class_tasks[key]
        rows = [ledger[t] for t in tasks]
        directions, features = defaultdict(list), defaultdict(set)
        for record in records[key]:
            for feature in record['failure_features']:
                features[feature].add(record['task_id'])
            for d in record['directions']:
                directions[d['id']].append((record, d))
        learned = []
        for direction_id, observations in sorted(directions.items()):
            definitions = {(d['action'], d['applicability'], d['contraindication']) for _, d in observations}
            if len(definitions) != 1:
                raise ProtocolError('A direction identity cannot silently change meaning after a merge')
            per_task = {}
            for record, d in observations:
                # Several inherited/merged records of a task still contribute one task.
                entry = per_task.setdefault(record['task_id'], dict(stances=set(), evidence_ids=set()))
                entry['stances'].add(d['stance'])
                entry['evidence_ids'].update(d['evidence_ids'])
            votes, task_changes = [], []
            counts = dict(support=0, oppose=0, uncertain=0)
            for task in sorted(per_task):
                entry = per_task[task]
                observed = entry['stances'] - {'uncertain'}
                stance = next(iter(observed)) if len(observed) == 1 else 'uncertain'
                counts[stance] += 1
                votes.append({'support':1., 'oppose':-1., 'uncertain':None}[stance])
                relevant = [p for p in pairs if p['task_id'] == task and
                            {p['parent'], p['child']} <= entry['evidence_ids']]
                task_changes.append({k:moments([p['changes'][k] for p in relevant])['mean'] for k in METRICS})
            action, applicability, contraindication = next(iter(definitions))
            n = len(per_task)
            learned.append(dict(id=direction_id, action=action, applicability=applicability,
                contraindication=contraindication, n_tasks=n, stance_counts=counts,
                hypothesis_support=moments(votes),
                mode='reconsider' if counts['oppose'] else
                     ('consolidate' if counts['support'] >= recipe['min_supported_tasks'] else 'explore'),
                paired_observations={k:moments([r[k] for r in task_changes]) for k in METRICS},
                interpretation='Model stances are hypotheses. Paired observations are not causal attribution to this operation.'))
        n = len(tasks)
        classes[key] = dict(task_ids=tasks, n_tasks=n,
            status='supported' if n >= recipe['min_supported_tasks'] else 'provisional',
            update_mode='bootstrap_exploration' if n < recipe['min_supported_tasks'] else 'evidence_consolidation',
            latest_distinct_case_weight=1/n if n else None,
            failure_features=[dict(description=f, n_tasks=len(ts)) for f, ts in sorted(features.items())],
            # Direction statistics never multiply a task by its number of candidates.
            directions=learned, observed_metrics={k:moments([r['metrics'][k] for r in rows]) for k in METRICS},
            attempted_tasks=n, failed_or_unscored_attempts=sum(r['failed_or_unscored'] for r in rows))
    return dict(schema='class-meta-statistics-v4', classes=classes, task_ledger=ledger,
        averaging='Within task first; reciprocal-step EMA over distinct tasks. Missing is null.',
        interpretation='Mixed tasks and policy versions: descriptive Train evidence, not fixed-policy stability or causal effects.',
        primary_metrics=list(METRICS), fixed_policy_stability_established=False)
