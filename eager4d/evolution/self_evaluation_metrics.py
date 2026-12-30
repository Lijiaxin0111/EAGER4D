"""Independent calibration report; held-out pairs never enter the learner input."""
import csv
import math
from collections import defaultdict
from pathlib import Path
from eager4d.backbone.tool.common import read_json
from .metrics import table

TARGETS = {'semantic_similarity': ('semantic_dinov3',), 'trajectory_2d': ('track2d_dtw',),
           'dynamic_overlap': ('dynamic_iou', 'dynamic_recall')}
FIELDS = ['split', 'version', 'video_id', 'node', 'rubric_sha256', 'status', 'dimension', 'target', 'prediction', 'measured']


def correlation(xs, ys):
    if len(xs) < 3:
        return None
    x, y = sum(xs)/len(xs), sum(ys)/len(ys)
    a, b = sum((v-x)**2 for v in xs), sum((v-y)**2 for v in ys)
    return sum((v-x)*(w-y) for v, w in zip(xs, ys))/math.sqrt(a*b) if a and b else None


def ranks(values):
    return [1 + sum(w < v for w in values) + (sum(w == v for w in values)-1)/2 for v in values]


def refresh(out):
    out = Path(out)
    rows, groups = [], defaultdict(list)
    for split in ('train', 'test'):
        for path in sorted((out / split).glob('*/*/explore_b*/attempt_*/self_evaluation.json')):
            assessment = read_json(path)
            parts = path.relative_to(out / split).parts
            outer = path.parent / 'outer_metrics.json'
            measured = read_json(outer) if outer.exists() else {}
            dimensions = [item['id'] for item in assessment.get('dimensions', [])]
            specifications = {item['id']:item for item in assessment.get('dimensions', [])}
            if not dimensions:
                dimensions = list(assessment.get('record', {}).get('scores', TARGETS))
            for dimension in dimensions:
                declared = specifications.get(dimension, {}).get('target_metric')
                targets = (declared,) if declared in ('flow_distribution', 'track2d_dtw', 'qa_accuracy') else \
                    TARGETS.get(dimension, ('semantic_dinov3', 'track2d_dtw', 'dynamic_iou', 'dynamic_recall'))
                for target in targets:
                    row = dict(split=split, version=parts[0], video_id=parts[1], node=str(path.parent.relative_to(out)),
                               rubric_sha256=assessment['rubric_sha256'], status=assessment['status'], dimension=dimension,
                               target=target, prediction='', measured=measured.get(target, ''))
                    if assessment['status'] == 'valid':
                        row['prediction'] = assessment['record']['scores'][dimension]
                    rows.append(row)
                    try:
                        x, y = float(row['prediction']), float(row['measured'])
                        if math.isfinite(x) and math.isfinite(y):
                            groups[(split, parts[0], row['rubric_sha256'], dimension, target)].append((x,y))
                    except (ValueError, TypeError):
                        pass
    folder = out / 'scores'
    folder.mkdir(parents=True, exist_ok=True)
    table(folder / 'self_evaluation_pairs.csv', rows, FIELDS)
    table(folder / 'self_evaluation_train_pairs.csv', [r for r in rows if r['split']=='train'], FIELDS)
    summaries = []
    for key, pairs in sorted(groups.items()):
        xs, ys = zip(*pairs)
        pearson = correlation(xs, ys)
        spearman = correlation(ranks(xs), ranks(ys))
        summaries.append(dict(zip(('split','version','rubric_sha256','dimension','target'), key),
                              n_candidates=len(pairs), pearson='' if pearson is None else pearson,
                              spearman='' if spearman is None else spearman,
                              status='defined' if pearson is not None and spearman is not None else 'insufficient_or_constant'))
    table(folder / 'self_evaluation_correlations.csv', summaries,
          ['split','version','rubric_sha256','dimension','target','n_candidates','pearson','spearman','status'])
