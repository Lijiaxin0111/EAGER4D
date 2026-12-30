"""Automatic frozen-reference QA, Dynamic IoU/Recall after reconstruction.

Can also supplement a historical run without changing its native source snapshot.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib

from eager4d.backbone.tool.common import BENCH, ROOT, RECONSTRUCTION, sha, write_json


BASELINE_SCORES = BENCH / 'pilots/baseline_scores.csv'
BASELINE_COLUMNS = ('deployment_id', 'api_base', 'dataset', 'run_path', 'subrun_id',
                    'dynamic_recall', 'psnr_rgb_db_mean',
                    'psnr_rgb_db_global_mse', 'ssim_rgb_mean')


def update_baseline_table(table, updates=()):
    """Atomically upsert rows under one lock, including when table is a symlink."""
    import fcntl
    table = Path(table).resolve()
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows, fields = [], []
        if table.exists():
            with table.open(encoding='utf-8-sig', newline='') as handle:
                reader = csv.DictReader(handle)
                fields, rows = list(reader.fieldnames or []), list(reader)
        for update in updates:
            row = next((row for row in rows
                        if (row.get('run_id'), row.get('case_id'), str(row.get('trial'))) ==
                           (update['run_id'], update['case_id'], str(update['trial']))
                        and (not row.get('run_path') or row['run_path'] == update['run_path'])
                        and (not row.get('deployment_id') or
                             row['deployment_id'] == update['deployment_id'])), None)
            if row is None:
                row = {}
                rows.append(row)
            row.update(update)
        for row in rows:
            for key in row:
                if key not in fields:
                    fields.append(key)
        for key in BASELINE_COLUMNS:
            if key not in fields:
                fields.append(key)
        temp = table.with_suffix('.csv.tmp')
        with temp.open('w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(table)


def frozen_annotation(run):
    run = Path(run)
    manifest = json.loads((run / 'dataset/annotation_manifest.json').read_text())
    snapshot = run / 'dataset/annotation'
    for key, relative in [('annotation_sha256', 'annotation.json'),
                          ('qa_sha256', 'export/qa.json'),
                          ('dynamic_mask_sha256', 'export/dynamic_mask.npz')]:
        if sha(snapshot / relative) != manifest[key]:
            raise ValueError('Frozen annotation changed: ' + relative)
    plan = json.loads((run / 'plan.json').read_text())
    if sha(run / 'dataset/annotation_manifest.json') != plan['annotation_manifest_sha256']:
        raise ValueError('Frozen annotation manifest changed')
    return manifest, snapshot


def native_iou(run, world, destination):
    # Use exactly the original annotated_dynamic_iou, including full-scene
    # occlusion, dynamic IDs, closing, and boundary exclusion. No object matching.
    sys.path.insert(0, str(RECONSTRUCTION))
    from scorer.world import World
    from scorer.metrics.dynamic import Annotation, annotated_dynamic_iou
    manifest, snapshot = frozen_annotation(run)
    reading = annotated_dynamic_iou(Annotation(snapshot / 'export'), World(world))
    from .dynamic_recall import from_reading
    recall = from_reading(reading)
    reading.pop('arrays', None)
    result = {'status': 'COMPLETE', 'protocol': 'native-iou-external-recall-v1',
              'score': reading['dynamic_iou'], 'readings': reading,
              'recall': recall, 'recall_status': 'COMPLETE' if recall is not None else 'uncomputable',
              'reference_mask_sha256': manifest['dynamic_mask_sha256'],
              'reference_entities': [e for e in manifest['entities'] if e.get('dynamic')],
              'scope': 'reference annotated dynamic union versus all predicted dynamic geometry; partial annotation can omit predicted objects'}
    write_json(destination, result)
    return result


def refresh_baseline(run):
    """Upsert measured A0 rows, leaving unavailable values empty, never zero."""
    run = Path(run).resolve()
    plan = json.loads((run / 'plan.json').read_text())
    if plan.get('initial_version') != 'A0' or plan.get('memory') != 'OFF':
        return
    original = run / 'scores/reconstruction.json'
    if not original.exists():
        return
    rows = []
    records = json.loads(original.read_text())
    extra = run / 'scores/annotation_metrics.json'
    supplements = json.loads(extra.read_text()).get('results', []) if extra.exists() else []
    metadata = run / 'dataset/metadata.csv'
    videos = {}
    if metadata.exists():
        with metadata.open(encoding='utf-8-sig', newline='') as f:
            videos = {'real/online_' + r['event_id']: r.get('video_id', '') for r in csv.DictReader(f)}
    annotation = run / 'dataset/annotation/annotation.json'
    if annotation.exists():
        doc = json.loads(annotation.read_text())
        videos.update({c: doc['metadata'].get('video_id', '') for c in plan['cases']})
    for record in records:
        reward = record.get('reward')
        if not isinstance(reward, dict):
            continue
        key = (record['case_id'], str(record['trial']))
        row = dict(model=plan['model'], video_id=videos.get(key[0], ''), case_id=key[0],
                   run_id=plan.get('experiment_run_id', run.name), trial=record['trial'],
                   agent_version='A0', memory='OFF', effort=plan['effort'],
                   score_source=str(original), run_path=str(run), subrun_id=run.name,
                   deployment_id=plan.get('deployment_id', ''), api_base=plan.get('api_base', ''),
                   dataset=plan.get('dataset', ''))
        row.update({k: v for k, v in reward.items() if k not in ('dynamic_iou', 'dynamic_recall')})
        row.update(qa_accuracy='', dynamic_iou='', dynamic_recall='')
        for result in supplements:
            if (result['case_id'], str(result['trial'])) != key:
                continue
            if result['iou']['status'] == 'COMPLETE':
                row['dynamic_iou'] = result['iou']['score']
                recall = result['iou'].get('recall')
                row['dynamic_recall'] = '' if recall is None else recall
            video = result.get('video', {})
            if video.get('status') == 'COMPLETE':
                row.update(video['readings'])
            summary = result['qa'].get('summary', {})
            if summary.get('status') == 'COMPLETE' and summary.get('questions', 0):
                row['qa_accuracy'] = summary['accuracy_lower_bound']
        if not supplements and isinstance(reward.get('dynamic_iou'), (int, float)):
            row['dynamic_iou'] = reward['dynamic_iou']
            recall = reward.get('dynamic_recall')
            row['dynamic_recall'] = '' if recall is None else recall
        rows.append(row)
    # A run remains self-contained; the shared table is only a cross-run index.
    update_baseline_table(run / 'scores/baseline_scores.csv', rows)
    update_baseline_table(BASELINE_SCORES, rows)


def evaluate(run):
    run = Path(run).resolve()
    plan = json.loads((run / 'plan.json').read_text())
    if 'annotation_manifest_sha256' not in plan:
        refresh_baseline(run)
        return {'status': 'NOT_APPLICABLE', 'reason': 'No frozen reference annotation'}
    manifest, _ = frozen_annotation(run)
    cfg = tomllib.loads((run / 'runtime.toml').read_text())
    settings = cfg.get('current_container', {})
    judge = cfg.get('evaluation', {}).get('vqa', {})
    results = []
    for case in plan['cases']:
        if case != manifest['case']:
            raise ValueError('Annotation belongs to a different case')
        for trial in range(1, plan['trials'] + 1):
            world = Path(cfg['runs_root']) / case / f"{plan['agent']}-{plan['model']}-{plan['effort']}" / str(trial) / 'workspace/world'
            folder = run / 'scores/annotations' / case / str(trial)
            folder.mkdir(parents=True, exist_ok=True)
            row = {'case_id': case, 'trial': trial, 'render': str(world / 'render.mp4')}
            for stage in ('iou', 'qa', 'video'):
                try:
                    if not (world / 'render.mp4').is_file():
                        raise ValueError('Reconstruction has no final render.mp4')
                    if stage == 'iou':
                        env = os.environ.copy()
                        env['CUDA_VISIBLE_DEVICES'] = str(settings.get('evaluation_gpu', settings.get('gpu', 0)))
                        tool_root = Path(settings.get('python', sys.executable)).parent.parent
                        env['PATH'] = str(tool_root / 'bin') + os.pathsep + env.get('PATH', '')
                        env['LD_LIBRARY_PATH'] = str(tool_root / 'lib') + os.pathsep + env.get('LD_LIBRARY_PATH', '')
                        env['TORCH_EXTENSIONS_DIR'] = str(run / 'runtime/scorer_cache/extensions')
                        log = folder / 'iou.log'
                        with log.open('w') as output:
                            subprocess.run([settings.get('scorer_python', sys.executable), '-m',
                                'eager4d.backbone.evaluation.annotation_metrics', '--run', str(run),
                                '--iou-world', str(world), '--output', str(folder / 'iou.json')],
                                cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT,
                                check=True, timeout=cfg.get('scorer', {}).get('timeout_sec', 3600))
                        row[stage] = json.loads((folder / 'iou.json').read_text())
                    elif stage == 'qa':
                        from .interaction_vqa import evaluate as qa_evaluate
                        # Use a distinct output root for every case/trial.
                        row[stage] = qa_evaluate(run, world / 'render.mp4',
                            api_base=judge['api_base'],
                            model=judge['model'],
                            key_env=judge['key_env'], output_root=folder / 'qa',
                            template_disable_thinking=judge.get('template_disable_thinking', False))
                    else:
                        # Use the unchanged official video gate before the supplementary pass.
                        env = os.environ.copy()
                        env['PYTHONPATH'] = os.pathsep.join([str(RECONSTRUCTION), str(ROOT)])
                        reference = str(Path(cfg['cases_root']) / case / 'reference.mp4')
                        destination = folder / 'video.json'
                        with (folder / 'video.log').open('w') as output:
                            subprocess.run([settings.get('scorer_python', sys.executable), '-m',
                                'eager4d.backbone.evaluation.video_similarity', '--reference', reference,
                                '--rendered', str(world / 'render.mp4'), '--out', str(destination)],
                                cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT,
                                check=True, timeout=cfg.get('scorer', {}).get('timeout_sec', 3600))
                        row[stage] = json.loads(destination.read_text())
                except Exception as exc:
                    row[stage] = {'status': 'FAILED', 'error_type': type(exc).__name__, 'error': str(exc),
                                  'log': str(folder / 'iou.log') if stage == 'iou' else str(folder / 'qa')}
                write_json(folder / (stage + '_result.json'), row[stage])
            results.append(row)
    complete = all(r['iou'].get('status') == 'COMPLETE' and
                   r['qa'].get('summary', {}).get('status') == 'COMPLETE' and
                   r['video'].get('status') == 'COMPLETE' for r in results)
    result = {'status': 'COMPLETE' if complete else 'INCOMPLETE',
              'evaluator_sha256': sha(Path(__file__)), 'results': results}
    write_json(run / 'scores/annotation_metrics.json', result)
    refresh_baseline(run)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--iou-world', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.iou_world:
        native_iou(args.run, args.iou_world, args.output)
    else:
        result = evaluate(args.run)
        print(json.dumps(result, ensure_ascii=False))
        return int(result['status'] == 'INCOMPLETE')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
