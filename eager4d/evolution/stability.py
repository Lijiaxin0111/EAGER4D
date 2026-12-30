"""Descriptive fixed-checkpoint stability; mixed training versions are not a cohort."""
import math
from pathlib import Path
import statistics

from .contract import DIAGNOSTIC_METRICS
from eager4d.backbone.tool.common import read_json, write_json


def finite(value):
    if isinstance(value,bool):return None
    try:
        value=float(value)
    except (ValueError,TypeError):return None
    return value if math.isfinite(value) else None


def describe(values, expected):
    values=[v for x in values if (v:=finite(x)) is not None]
    low=sorted(values)[:max(1,math.ceil(len(values)*.2))]
    return dict(expected=expected,observed=len(values),missing=expected-len(values),
        mean=statistics.mean(values) if values else None,
        sample_variance=statistics.variance(values) if len(values)>1 else None,
        standard_deviation=statistics.stdev(values) if len(values)>1 else None,
        worst=min(values) if values else None,lower_tail_mean=statistics.mean(low) if low else None,
        coverage_complete=len(values)==expected)


def report(out, baseline=None):
    out=Path(out)
    plan,state=read_json(out/'protocol.json'),read_json(out/'progress.json')
    expected={t['video_id'] for t in plan['tasks'] if t['split']=='test'}
    rows=state.get('test_results',[])
    if len({(r['agent_version'],r['video_id']) for r in rows})!=len(rows):
        raise ValueError('Duplicate checkpoint/video result')
    result=dict(schema='fixed-checkpoint-stability-v1',metrics={},
        interpretation='Descriptive only; held-out tasks, one stochastic trial. Not a causal or hidden-test claim.',
        train_curve_interpretation='Different tasks and policies; not fixed-policy variance.',
        failure_rate=None, failure_rate_note='Missing evaluations are not automatically failed reconstructions.')
    before=None
    if baseline:
        other_plan=read_json(Path(baseline)/'protocol.json')
        if other_plan['non_method_signature']!=plan['non_method_signature']:
            raise ValueError('Baseline differs beyond declared method')
        before=read_json(Path(baseline)/'progress.json').get('test_results',[])
    for version in plan['evaluation_versions']:
        selected={r['video_id']:r for r in rows if r['agent_version']==version}
        if not set(selected)<=expected:raise ValueError('Unexpected Test video')
        for metric in DIAGNOSTIC_METRICS:
            key=version+'/'+metric
            item=describe([r.get(metric) for r in selected.values()],len(expected))
            if before is not None:
                reference={r['video_id']:r for r in before if r['agent_version']==version}
                paired=sorted(video for video in expected if finite(selected.get(video,{}).get(metric)) is not None
                    and finite(reference.get(video,{}).get(metric)) is not None)
                a=describe([reference[v][metric] for v in paired],len(expected))
                b=describe([selected[v][metric] for v in paired],len(expected))
                delta=describe([finite(selected[v][metric])-finite(reference[v][metric]) for v in paired],len(expected))
                item.update(paired_baseline=a,paired_method=b,paired_delta=delta,
                    lower_variance_without_lower_mean_or_tail=(
                        b['sample_variance']<a['sample_variance'] and b['mean']>=a['mean']
                        and b['lower_tail_mean']>=a['lower_tail_mean'])
                        if a['coverage_complete'] and b['coverage_complete'] and len(paired)>1 else None)
            result['metrics'][key]=item
    write_json(out/'scores/stability.json',result)
    return result
