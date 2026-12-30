"""Cumulative Train observations, including unsuccessful candidates; no Test reads."""
from pathlib import Path

from .feedback_table import METRICS, number
from eager4d.backbone.tool.common import read_json, write_json


def collect(out):
    out = Path(out)
    plan = read_json(out / 'protocol.json')
    tasks = {t['id']:t for t in plan['tasks'] if t['split']=='train'}
    result = []
    for path in sorted((out/'train').glob('A*/*/explore_b*/attempt_*/worker_spec.json')):
        node = path.parent
        version, task_id = path.relative_to(out/'train').parts[:2]
        task = tasks[task_id]
        metrics = read_json(node/'outer_metrics.json') if (node/'outer_metrics.json').exists() else {}
        resource = read_json(node/'resource_usage.json') if (node/'resource_usage.json').exists() else {}
        progress = read_json(node/'native/progress.json') if (node/'native/progress.json').exists() else {}
        meta = read_json(node/'meta.json')
        exposure = read_json(node/'method_exposure.json') if (node/'method_exposure.json').exists() else {}
        assessment = None
        result.append(dict(evidence_id=node.relative_to(out).as_posix(),task_id=task_id,video_id=task['video_id'],
            split='train', snapshot=version,has_parent=bool(meta.get('parent_id')),
            status='scored' if metrics else 'unscored', score=number(metrics.get('semantic_dinov3')),
            train_metrics={k:number(metrics.get(k)) for k in METRICS},
            assessment=assessment, wall_seconds=number(resource.get('agent_seconds')),
            tool_calls=None, build_calls=None,completed_reconstructions=resource.get('completed_reconstructions'),
            delivered=resource.get('delivered'),agent_exit=resource.get('agent_exit'),
            native_status=progress.get('status'),exposure=exposure))
    write_json(out/'knowledge/train_evidence.json',result)
    return result
