"""Train-only class-conditioned evaluator learning; official scoring is fixed."""
import ast
import copy
from collections import Counter, defaultdict
import json
import math
import re
from pathlib import Path

from eager4d.backbone.tool.common import ProtocolError, read_json, digest
from eager4d.heg.class_statistics import moments
from eager4d.heg.schema import general_text, identifier

PROTOCOL = 'class-conditioned-evaluator-v1'
DELIVERY_PROTOCOL = 'class-conditioned-evaluator-v2'
TARGETS = ('flow_distribution', 'track2d_dtw', 'qa_accuracy')
LEGACY_TARGETS = {'trajectory_2d': 'track2d_dtw'}
PLAN_FIELDS = {'class_id', 'dimension_id', 'target_metric', 'applicability', 'observable_focus', 'uncertainty'}


def enabled(plan):
    return plan.get('class_self_evaluation_protocol') in (PROTOCOL, DELIVERY_PROTOCOL)


def requires_delivery(plan):
    return plan.get('class_self_evaluation_protocol') == DELIVERY_PROTOCOL


def criterion_text(value):
    """Canonicalize only named physical occlusion phrases; private data stays forbidden."""
    if not isinstance(value, str):
        raise ProtocolError('Visual criterion must be text')
    physical = r'\bhidden (?=(?:fittings?|transitions?|attachments?|connectors?|attachment events?|connector shape|surfaces?|objects?|geometry|regions?|components?|particles?|fragments?)\b)'
    normalized = re.sub(physical, 'occluded ', value, flags=re.I)
    # Check the original as well for private-data associations. The bounded
    # geometric rewrite must never hide "hidden geometry labels" or commands.
    if re.search(r'\bhidden(?:\s+[a-z_]+){0,2}\s+(?:labels?|answers?|rewards?|questions?|gt|ground.?truth|checkpoints?|scores?|masks?)\b', value, re.I):
        raise ProtocolError('Visual criteria cannot refer to hidden evaluation data')
    general_text(normalized)
    return normalized


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def build_feedback(out, statistics, *, current_task=None):
    """Pool paired residuals within case, then equally across distinct cases.

    Different rubric hashes never share calibration estimates. A subjective
    direction without a declared target is not a numerical metric prediction.
    """
    out = Path(out)
    plan = read_json(out/'protocol.json')
    allowed = {t['id'] for t in plan['tasks'] if t['split']=='train'}
    ledger = statistics['task_ledger']
    if set(ledger)-allowed or current_task is not None and current_task not in allowed:
        raise ProtocolError('Evaluator learning accepts declared Train tasks only')
    cases = {}
    for task, row in ledger.items():
        observations, groups, statuses, unmapped = [], defaultdict(list), Counter(), set()
        for relative in row['evidence_ids']:
            path = Path(relative)
            if path.is_absolute() or path.parts[0]!='train' or not (out/path).resolve().is_relative_to(out.resolve()):
                raise ProtocolError('Evaluator evidence must remain within this Train run')
            node = out/path
            p = node/'self_evaluation.json'
            assessment = read_json(p) if p.exists() else {'status':'missing'}
            status = assessment.get('status', 'missing');statuses[status]+=1
            measured = read_json(node/'outer_metrics.json') if (node/'outer_metrics.json').exists() else {}
            if status!='valid':
                continue
            for dimension in assessment.get('dimensions', []):
                key=dimension['id'];target=dimension.get('target_metric') or LEGACY_TARGETS.get(key)
                if target not in TARGETS:
                    unmapped.add(key);continue
                prediction=assessment.get('record',{}).get('scores',{}).get(key)
                actual=measured.get(target)
                if not finite(prediction) or not 0<=prediction<=1:
                    continue
                # CSV-derived metrics can be strings; unknown stays absent.
                try:actual=float(actual)
                except (ValueError,TypeError):actual=None
                if actual is None or not math.isfinite(actual) or not 0<=actual<=1:
                    actual=None
                item=dict(evidence_id=relative,rubric_sha256=assessment['rubric_sha256'],
                    dimension_id=key,target_metric=target,prediction=prediction,measured=actual,
                    residual=prediction-actual if actual is not None else None)
                observations.append(item)
                if actual is not None:
                    groups[(assessment['rubric_sha256'],key,target)].append(item)
        pooled=[]
        for (rubric,dimension,target), pairs in sorted(groups.items()):
            pooled.append(dict(rubric_sha256=rubric,dimension_id=dimension,target_metric=target,
                n_valid_candidates=len(pairs),mean_prediction=moments([p['prediction'] for p in pairs])['mean'],
                mean_measured=moments([p['measured'] for p in pairs])['mean'],
                mean_residual=moments([p['residual'] for p in pairs])['mean'],
                mean_absolute_error=moments([abs(p['residual']) for p in pairs])['mean']))
        cases[task]=dict(assessment_status_counts=dict(statuses),unmapped_dimensions=sorted(unmapped),
            candidate_observations=observations,paired_summaries=pooled,
            primary_candidate_statistics=row.get('candidate_statistics',{}))
    classes={}
    for key, state in statistics['classes'].items():
        groups=defaultdict(list)
        for task in state['task_ids']:
            for summary in cases[task]['paired_summaries']:
                groups[(summary['rubric_sha256'],summary['dimension_id'],summary['target_metric'])].append((task,summary))
        summaries=[]
        for (rubric,dimension,target), rows in sorted(groups.items()):
            summaries.append(dict(rubric_sha256=rubric,dimension_id=dimension,target_metric=target,
                task_ids=[t for t,_ in rows],n_tasks=len(rows),
                task_balanced_residual=moments([r['mean_residual'] for _,r in rows]),
                task_balanced_absolute_error=moments([r['mean_absolute_error'] for _,r in rows]),
                interpretation='Declared target alignment on observed Train candidates, not causal improvement.'))
        classes[key]=dict(task_ids=state['task_ids'],n_tasks=state['n_tasks'],
            observed_primary_metrics=state.get('observed_metrics',{}),calibration_groups=summaries,
            targets_without_valid_pairs=[t for t in TARGETS if not any(s['target_metric']==t for s in summaries)])
    return dict(protocol=PROTOCOL,train_only=True,classes=classes,cases=cases,current_task=current_task,
        primary_targets=list(TARGETS),averaging='All candidates within a task first; equal weight per distinct task.',
        rubric_versions_pooled=False,selection_objective_changed=False,
        interpretation='Use signed self-prediction errors to propose observable class-specific judging criteria. '
          'Missing evidence is not zero. Mixed policy/rubric observations do not establish stability or efficacy.')


def policy_plan(policy, class_ids):
    """Only bounded literal, public judging criteria can cross into reconstruction."""
    from eager4d.evolution.self_evaluation import policy_rubric, specification
    dimensions={d['id']:d for d in specification(policy_rubric(policy))['dimensions']}
    value=[]
    for statement in ast.parse(Path(policy).read_text()).body:
        if isinstance(statement,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CLASS_SELF_EVALUATION_PLAN' for t in statement.targets):
            try:value=ast.literal_eval(statement.value)
            except (ValueError,TypeError,SyntaxError) as error:
                raise ProtocolError('Class evaluator plan must be literal data') from error
    return validate_plan(value, dimensions, class_ids)


def validate_plan(value, dimensions, class_ids):
    source_digest=digest(value)
    value=copy.deepcopy(value)
    if not isinstance(value,list) or len(value)>64:
        raise ProtocolError('Bound class evaluator plan to sixty-four checks')
    seen=set()
    for row in value:
        if not isinstance(row,dict) or set(row)!=PLAN_FIELDS:
            raise ProtocolError('Malformed class evaluator plan')
        identifier(row['class_id'])
        if row['class_id'] not in class_ids:
            raise ProtocolError('Evaluator plan references an unknown class')
        d=dimensions.get(row['dimension_id'])
        if d is None or row['target_metric'] not in TARGETS or (
            d.get('target_metric') or LEGACY_TARGETS.get(d['id']))!=row['target_metric']:
            expected=(d.get('target_metric') or LEGACY_TARGETS.get(d['id'])) if d else None
            raise ProtocolError('Evaluator check must match a declared dimension and target: '
                f"class={row['class_id']!r}, dimension={row['dimension_id']!r}, "
                f"target={row['target_metric']!r}, declared_target={expected!r}")
        pair=(row['class_id'],row['dimension_id'])
        if pair in seen:raise ProtocolError('Duplicate class evaluator check: '+repr(pair)+
            '; combine complementary criteria into one bounded check')
        seen.add(pair)
        for field in ('applicability','observable_focus','uncertainty'):
            row[field]=criterion_text(row[field])
    return dict(protocol=PROTOCOL,checks=value,checks_sha256=digest(value),
        source_checks_sha256=source_digest,geometric_occlusion_normalized=source_digest!=digest(value),
        status='SELECTED_CLASS_EVALUATOR_PLAN' if value else 'NATIVE_SELECTED_WITHOUT_CLASS_EVALUATOR_PLAN')


def inherited_checks(document, selected):
    """No actual scores, residuals, rubric hashes or evidence IDs enter this text."""
    text='';injected=[]
    for row in document['checks']:
        if row['class_id'] not in selected:continue
        for field in ('applicability','observable_focus','uncertainty'):general_text(row[field])
        text+=('\nClass-specific visual self-evaluation check\nApplies when: '+row['applicability']+
            '\nInspect: '+row['observable_focus']+'\nUncertainty: '+row['uncertainty']+'\n')
        injected.append({k:row[k] for k in ('class_id','dimension_id')})
    return text,injected
