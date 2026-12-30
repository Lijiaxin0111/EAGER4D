"""Atomic, run-local metric history for the top-level policy learner."""
import csv
import math
from pathlib import Path

from eager4d.backbone.tool.common import read_json

METRICS = ('semantic_dinov3 semantic_tips geophys_dinov3 flow_distribution track2d_dtw '
           'depth_error uni3d_moge_scene interpenetration mesh_watertight mesh_manifold '
           'mesh_clean_faces mesh_no_self_intersection scene_3d trajectory_dtw emd_step '
           'occupancy_dtw uni3d_point_scene psnr_rgb_db_mean psnr_rgb_db_global_mse '
           'ssim_rgb_mean qa_accuracy dynamic_iou dynamic_recall agent_qa_accuracy').split()


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError):
        return None


def refresh(out):
    out = Path(out)
    protocol = read_json(out / 'protocol.json')
    tasks = {r.get('execution_key', r['id']): r for r in protocol['tasks']}
    rows = []
    for split in ('train', 'test'):
        for path in sorted((out / split).glob('*/*/explore_b*/attempt_*/outer_metrics.json')):
            node = path.parent
            relative = path.relative_to(out / split).parts
            version, key = relative[:2]
            task = tasks.get(key)
            if task is None:
                continue
            meta = read_json(node / 'meta.json')
            values = read_json(path)
            row = dict(run_id=out.name, split=split, agent_version=version,
                       video_id=task['video_id'], node_id=meta['id'],
                       node_path=str(node.relative_to(out)), parent_id=meta.get('parent_id', ''),
                       branch=meta.get('branch', ''), attempt=meta.get('attempt', meta.get('seq', '')))
            for metric in METRICS:
                row[metric] = values.get(metric, '')
            rows.append(row)
    by_node = {(str(Path(row['node_path']).parents[1]), row['node_id']): row for row in rows}
    for row in rows:
        if not row['parent_id']:
            continue
        # Parent IDs are scoped to one video and strategy version.
        workspace = str(Path(row['node_path']).parents[1])
        parent = by_node.get((workspace, row['parent_id']))
        if parent is None:
            continue
        for metric in METRICS:
            current, previous = number(row[metric]), number(parent[metric])
            if current is not None and previous is not None:
                row[metric + '_delta_vs_parent'] = current - previous
    folder = out / 'scores'
    folder.mkdir(exist_ok=True)
    fields = ['run_id', 'split', 'agent_version', 'video_id', 'node_id', 'node_path', 'parent_id',
              'branch', 'attempt', *METRICS, *(m + '_delta_vs_parent' for m in METRICS)]
    for name, selected in (('rsi_feedback.csv', rows),
                           ('rsi_train_feedback.csv', [r for r in rows if r['split'] == 'train'])):
        temporary = folder / (name + '.tmp')
        with temporary.open('w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(selected)
        temporary.replace(folder / name)
    return folder / 'rsi_train_feedback.csv'


def attach_to_learning(out, learning):
    table = refresh(out)
    import shutil
    shutil.copy2(table, learning / 'rsi_train_feedback.csv')
    manifest = read_json(learning / 'manifest.json')
    prompt = learning / manifest['prompt']
    marker = '## Benchmark training feedback'
    text = prompt.read_text().split(marker)[0].rstrip()
    prompt.write_text(text + '\n\n' + marker + '\n'
                      'Read rsi_train_feedback.csv before proposing a policy. It contains all available '
                      'training-video metrics and signed child-minus-parent changes. Missing or '
                      'not_applicable values are not zero. depth_error is lower-is-better; similarity, '
                      'QA, mask IoU and recall are higher-is-better. Do not infer cross-video learning '
                      'gain from different videos. This table is descriptive feedback; the replay '
                      'acceptance objective remains unchanged. Held-out test rows are excluded.\n')
