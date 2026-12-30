"""Run the paper validators and aggregator on two synthetic proposals."""
from pathlib import Path
from tempfile import TemporaryDirectory

from eager4d import class_meta
from eager4d.heg.class_statistics import aggregate
from eager4d.heg.hierarchy import empty_hierarchy
from eager4d.evolution.evidence import collect
from eager4d.backbone.tool.common import ROOT, read_json, write_json


def demo():
    proposals = read_json(ROOT / 'examples/class_updates.json')
    tasks = [dict(id=name, split='train', video_id=name) for name in ('splash', 'rupture')]
    recipe = class_meta.initial_meta_recipe()
    graph, experience = empty_hierarchy(), class_meta.initial_experience()
    steps = []
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        write_json(out / 'protocol.json', dict(tasks=tasks, profile='abstractor'))
        for i, (task, proposal) in enumerate(zip(tasks, proposals, strict=True)):
            node = out / 'train' / f'A{i}' / task['id'] / 'explore_b0/attempt_00'
            write_json(node / 'worker_spec.json', {})
            write_json(node / 'meta.json', dict(id='candidate', parent_id=None))
            evidence = collect(out)
            recipe, graph, experience, _, _ = class_meta.validate_proposal(
                proposal, graph, recipe, experience, evidence, task, f'A{i+1}')
            stats = aggregate(graph, recipe, evidence, out, experience)
            key, = stats['classes']
            row = stats['classes'][key]
            steps.append(dict(operation=proposal['operations'][0]['op'], class_id=key,
                              status=row['status'], distinct_tasks=row['n_tasks'],
                              direction=row['directions'][0]['action'],
                              direction_mode=row['directions'][0]['mode']))
    return dict(protocol='MOCK_ONLY', steps=steps, physical_scores=None)
