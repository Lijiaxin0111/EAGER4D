"""Translate frozen EAGER4D runs to Omni4D-Evolve and replay archived Table 3."""
from math import isclose
from pathlib import Path
from statistics import fmean
import warnings

from eager4d.ablation import VARIANTS
from eager4d.backbone.tool.common import finite, read_json, sha
from . import companion
from .protocol import CHECKPOINTS, TEST_SIZE, TRAIN_CANDIDATES

METRICS = ('fvd', 'dynamic_iou', 'geophys_dinov3')
ARCHIVE = Path(__file__).parent / 'metadata/table3.json'
F0 = 2155.459732578327
WEIGHTS_SHA256 = 'bec6519f66ea534e953026b4ae2c65553c17bf105611c746d904657e5860a5e2'


def utility(distance):
    if not finite(distance) or distance < 0:
        raise ValueError('Invalid cohort FVD')
    return F0 / (F0 + distance)


def replay():
    """Only archived summaries have per-step gains and losses in place of rows."""
    archive = read_json(ARCHIVE)
    if set(archive) != set(VARIANTS):
        raise ValueError('Missing Table 3 variant')
    for record in archive.values():
        if set(record) != set(METRICS) or set(record['fvd']) != set(CHECKPOINTS):
            raise ValueError('Incomplete Table 3 archive')
        previous = utility(record['fvd']['A0'])
        for k in CHECKPOINTS:
            current = utility(record['fvd'][k])
            change = current - previous
            record['fvd'][k] = dict(mean=current, gain=max(0., change), loss=min(0., change))
            previous = current
        for metric in METRICS:
            record[metric] = _archived_changes(record[metric])
    return archive


def _archived_changes(stats):
    """Compute terminal and average advantage, plasticity and signed stability."""
    if set(stats) != set(CHECKPOINTS):
        raise ValueError('Incomplete checkpoint sequence')
    seed = previous = stats['A0']['mean']
    if not 0 <= seed <= 1 or stats['A0']['gain'] != 0 or stats['A0']['loss'] != 0:
        raise ValueError('Invalid seed statistics')
    later = [stats[name] for name in CHECKPOINTS[1:]]
    for item in later:
        score, gain, loss = (item[k] for k in ('mean', 'gain', 'loss'))
        if not (0 <= score <= 1 and 0 <= gain <= 1 and -1 <= loss <= 0
                and isclose(score - previous, gain + loss, abs_tol=1e-10)):
            raise ValueError('Inconsistent mean change, gain or loss')
        previous = score
    return dict(terminal=previous - seed,
                average=fmean(r['mean'] - seed for r in later),
                plasticity=fmean(r['gain'] for r in later),
                stability=fmean(r['loss'] for r in later))


def _cohort_distances(root, ids, references, renders, weights, device):
    """The benchmark owns frame sampling, I3D extraction, caching and distances."""
    tasks = [dict(task_id=v, reference=str(Path(references[v]).resolve()),
                  predictions={k: str(Path(renders[k][v]).resolve()) for k in CHECKPOINTS})
             for v in ids]
    report = companion.invoke(root, fvd=dict(tasks=tasks, versions=CHECKPOINTS, device=str(device),
                                            checkpoint=str(Path(weights).resolve()),
                                            expected_sha256=WEIGHTS_SHA256))
    results = report['results']
    if (report['status'] != 'complete' or report['detector_sha256'] != WEIGHTS_SHA256
            or report['task_ids'] != ids or tuple(r['version'] for r in results) != CHECKPOINTS
            or any(r['n_videos'] != TEST_SIZE for r in results)):
        raise ValueError('Omni4D-Evolve returned an incomplete or mismatched FVD cohort')
    # Normalize the raw distance once, using the original full-precision paper F0.
    return {r['version']: r['fvd'] for r in results}


def summarize(root, matrices, distances):
    """Use benchmark statistics for every new measurement."""
    matrices = dict(matrices, fvd=[[utility(distances[k]) for k in CHECKPOINTS]])
    result = companion.invoke(root, matrices=matrices)
    return {m: dict(terminal=result[m]['terminal_advantage'], average=result[m]['average_advantage'],
                    plasticity=result[m]['plasticity'], stability=result[m]['stability']) for m in METRICS}


def from_runs(folders, weights, device, *, omni4d_root=None):
    """Match results to the frozen task manifest and load selected renders only."""
    from eager4d.runtime import validate_run
    from eager4d.manifest import verify
    verify()
    indexed, variant, source = {}, None, None
    root = companion.resolve(omni4d_root)
    cohort = {t['video_id']: t for t in companion.paper_split(root, 'test')}
    if len(folders) != len(CHECKPOINTS):
        raise ValueError('Expected all four checkpoint runs')
    for folder in folders:
        plan = validate_run(folder, True)
        if 'data_protocol' in plan:
            raise ValueError('Personal video runs cannot enter the paper cohort')
        training = read_json(folder / 'source_contract.json')['training_protocol_sha256']
        if source is None and plan['train_candidates'] != TRAIN_CANDIDATES:
            warnings.warn(f"Custom training budget (train_candidates={plan['train_candidates']}). "
                          "Report this setting alongside the scores.", stacklevel=2)
        if source is not None and training != source:
            raise ValueError('Checkpoints must come from the same training protocol')
        source = training
        version, = plan['evaluation_versions']
        state = read_json(folder / 'progress.json')
        if state['status'] != 'COMPLETE' or version in indexed or version not in CHECKPOINTS:
            raise ValueError('Expected four distinct completed evaluation runs')
        if variant is not None and variant != plan['variant']:
            raise ValueError('All checkpoints must use the same method')
        variant = plan['variant']
        rows = state['test_results']
        by_id = {r['video_id']: r for r in rows}
        if len(rows) != len(cohort) or by_id.keys() != cohort.keys():
            raise ValueError('Incomplete or duplicate test results')
        indexed[version] = {}
        for video_id, task in cohort.items():
            row = by_id[video_id]
            for metric in METRICS[1:]:
                if not finite(row.get(metric)) or not 0 <= row[metric] <= 1:
                    raise ValueError(f'Missing or invalid {metric} at {version} for {video_id}')
            if (row['agent_version'] != version or row['snapshot_sha256'] !=
                    sha(folder / 'snapshots' / version / 'snapshot.json')):
                raise ValueError('Wrong checkpoint in saved result')
            reference = folder / 'input' / task['id'] / 'reference.mp4'
            node = Path(row['selected_node']).resolve()
            if not node.is_relative_to((folder / 'test' / version / task['id']).resolve()):
                raise ValueError('Selected result is outside its evaluation workspace')
            renders = list((node / 'native/reconstruction/runs').glob('*/*/*/*/workspace/world/render.mp4'))
            if len(renders) != 1 or sha(reference) != task['video_sha256']:
                raise ValueError(f'Unexpected reference or rendered video for {video_id}')
            indexed[version][video_id] = (row, reference, renders[0])
    matrices = {m: [[indexed[k][v][0][m] for k in CHECKPOINTS] for v in cohort] for m in METRICS[1:]}
    references = {v: item[1] for v, item in indexed['A0'].items()}
    renders = {k: {v: item[2] for v, item in data.items()} for k, data in indexed.items()}
    distances = _cohort_distances(root, list(cohort), references, renders, weights, device)
    return {variant: summarize(root, matrices, distances)}
