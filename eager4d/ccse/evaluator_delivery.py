"""Deliver validated evaluator data independently of native search-policy ranking."""
import json
import re
from pathlib import Path

from eager4d.backbone.tool.common import ProtocolError, digest, read_json, sha, write_json
from eager4d.ccse import class_evaluation as ce

MAX_ATTEMPTS = 3
PROMPT = '''Complete the class-conditioned visual evaluator using frozen Train evidence.
Return exactly rubric, dimensions, checks, explanation as JSON. No tools or code.
rubric is a general string of twenty to twelve thousand characters. dimensions is
one to sixteen distinct {id, description, target_metric} objects; target_metric is
flow_distribution, track2d_dtw, qa_accuracy or null. Keep directions grounded in
public reference/render observations; never expose actual measurements or answers.
The rubric and dimension descriptions are plain public visual guidance, with no
digits, paths, code or measured outcomes. Bound descriptions to two thousand
characters. The previous_evaluator in
context is the actual frozen evaluator; preserve and improve its useful criteria
even when the selected search policy has older or absent evaluator literals.
checks is a nonempty list of at most sixty-four entries, with EXACT fields:
class_id, dimension_id, target_metric, applicability, observable_focus, uncertainty.
Use existing ACTIVE class IDs. Each dimension/target pair must match its declaration.
Each (class_id, dimension_id) pair must appear ONCE. Combine complementary visible
inspection points into that one check instead of repeating a class/dimension pair.
Every referenced dimension must declare one of the three non-null primary targets,
and each check must repeat that exact target. Unmapped dimensions may remain in
the rubric but cannot be referenced by these calibration-aware class checks.
The last three fields are plain visual criteria, at most seven hundred characters,
without digits, paths, code, metric names, measured outcomes or private data.
Use occluded for unseen geometry, never hidden. Do not infer a visual failure from
a scalar alone. Provisional first-case criteria need visible conditions and uncertainty.
Review all applicable current classes and reusable parents. Preserve useful prior
checks for unrelated classes. Learn from case-balanced errors when available;
otherwise state that criteria are provisional and based on public mechanisms.
No evidence is invented to fill a missing metric. Do not lower true quality or
inflate subjective predictions to reduce apparent variance. Explain uncertainty.
The search policy is already selected by native replay; you cannot change it,
its budgets, scoring implementation or its acceptance objective.
'''


def public_evaluator_text(value, limit):
    """Rubric prose may discuss judging/scores; it cannot embed data or code.

    Unlike a short class criterion, an entire rubric contains multiple judging
    instructions. Reusing the criterion's length/word gate here rejects valid
    evaluator prose (including the ordinary verb 'score').
    """
    if not isinstance(value,str) or not 1<=len(value)<=limit:
        raise ProtocolError('Bounded public evaluator text required')
    forbidden=r'\d|[/\\`{}]|https?:|\b(exec|eval|import|subprocess|bash|sudo|curl|wget|credential|password|checkpoint)\b|ground.?truth|api.?key|\bhidden\s+(?:answers?|labels?|rewards?|questions?|scores?|masks?)\b'
    if re.search(forbidden,value,re.I):
        raise ProtocolError('Evaluator prose cannot contain measured values, paths, code or private data')
    return value


def validate_document(value, classes, current):
    from eager4d.evolution.self_evaluation import specification
    if not isinstance(value,dict) or set(value)!={'rubric','dimensions','checks','explanation'}:
        raise ProtocolError('Require complete evaluator delivery JSON')
    if not isinstance(value['rubric'],str) or not 20<=len(value['rubric'])<=12000:
        raise ProtocolError('Evaluator rubric must contain twenty to twelve thousand characters')
    if not isinstance(value['explanation'],str) or not 1<=len(value['explanation'])<=4000:
        raise ProtocolError('Explain the delivered evaluator and its uncertainty')
    value=dict(value)
    value['rubric']=public_evaluator_text(value['rubric'],12000)
    dimensions=value['dimensions']
    if not isinstance(dimensions,list):raise ProtocolError('Evaluator dimensions must be a list')
    normalized=[]
    for item in dimensions:
        if not isinstance(item,dict) or set(item)!={'id','description','target_metric'}:
            raise ProtocolError('Require exactly id, description and target_metric per direction')
        normalized.append(dict(item,description=public_evaluator_text(item['description'],2000)))
    value['dimensions']=normalized
    rubric=json.dumps(dict(rubric=value['rubric'],dimensions=value['dimensions']),ensure_ascii=False)
    config=specification(rubric)
    guidance=ce.validate_plan(value['checks'],{d['id']:d for d in config['dimensions']},classes)
    require_coverage(guidance, classes, current)
    return rubric,guidance


def require_coverage(guidance, classes, current):
    checks=guidance['checks']
    if not checks or any(c['class_id'] not in classes for c in checks):
        raise ProtocolError('Nonempty active class evaluator checks must be delivered')
    missing=set(current)-{c['class_id'] for c in checks}
    if missing:
        raise ProtocolError('Missing evaluator criteria for applicable classes: '+', '.join(sorted(missing)))


def ensure(out, version, learning, policy):
    """Repair evaluator DATA only; selected policy bytes never change."""
    from eager4d.evolution.self_evaluation import policy_rubric
    from eager4d.api import request
    from eager4d.reconstruction.routing import decode
    out,learning,policy=Path(out),Path(learning),Path(policy)
    context=read_json(learning/'class_meta_context.json')
    graph=context['hierarchy'];classes={c['id'] for c in graph['classes']}
    current=context['current_class_ids']
    inputs=dict(policy_sha256=sha(policy),context_sha256=sha(learning/'class_meta_context.json'),
        feedback_sha256=sha(learning/'class_evaluation_feedback.json'))
    stage=learning/'class_evaluator_delivery';receipt_path=stage/'receipt.json'
    if receipt_path.exists():
        receipt=read_json(receipt_path)
        if receipt['inputs']!=inputs:
            raise ProtocolError('Evaluator delivery inputs changed')
        if receipt['status']!='DELIVERED':
            raise ProtocolError('Evaluator delivery blocked; resubmit in an independent recovery')
        if sha(stage/'rubric.json')!=receipt['rubric_sha256'] or sha(stage/'guidance.json')!=receipt['guidance_sha256']:
            raise ProtocolError('Delivered evaluator changed')
        return (stage/'rubric.json').read_text(),read_json(stage/'guidance.json'),receipt
    attempts=[];failure=None;rubric=None;guidance=None;purpose='repair_incomplete_evaluator'
    # Reuse a genuinely complete evaluator from the replay-selected policy.
    try:
        rubric=policy_rubric(policy);guidance=ce.policy_plan(policy,classes)
        require_coverage(guidance,classes,current)
        previous=context.get('previous_evaluator') or {}
        same_policy=previous.get('policy_sha256')==inputs['policy_sha256']
        same_evaluator=(previous.get('rubric')==rubric and
            (previous.get('guidance') or {}).get('checks_sha256')==guidance['checks_sha256'])
        if same_policy or same_evaluator:
            # Native replay is not an evaluator-learning objective. Keeping a
            # good incumbent must not silently bypass this case's class review.
            purpose='review_retained_evaluator'
            failure='Native selection retained the previous evaluator; review it against the new class evidence.'
            rubric=None
    except (ValueError,TypeError,KeyError,OSError,SyntaxError) as error:
        failure=str(error);rubric=None
    original_sha=inputs['policy_sha256']
    if rubric is None:
        frozen=dict(context=context,feedback=read_json(learning/'class_evaluation_feedback.json'),
            existing_selected_policy=str(policy.name),validation_error=failure)
        try:frozen['previous_rubric']=policy_rubric(policy)
        except (ValueError,TypeError,KeyError,SyntaxError):frozen['previous_rubric']=None
        prompt=PROMPT+'\nFROZEN TRAIN INPUT:\n'+json.dumps(frozen,ensure_ascii=False)
        for index in range(MAX_ATTEMPTS):
            attempt=stage/'attempts'/f'attempt_{index:02d}'
            response=None
            try:
                response=request(out,prompt,attempt)
                value=decode(response)
                write_json(attempt/'proposal.json',value)
                rubric,guidance=validate_document(value,classes,current)
                attempts.append(dict(attempt=index,status='VALIDATED'))
                write_json(attempt/'validation.json',attempts[-1]);break
            except (ValueError,TypeError,KeyError,OSError,SyntaxError) as error:
                rubric=None;failure=str(error)[:1000]
                attempts.append(dict(attempt=index,status='REJECTED',reason=failure))
                write_json(attempt/'validation.json',attempts[-1])
                prompt=PROMPT+'\nFROZEN TRAIN INPUT:\n'+json.dumps(frozen,ensure_ascii=False)+\
                    '\nREPAIR:\n'+json.dumps(dict(error=failure,previous_response=response),ensure_ascii=False)
    if sha(policy)!=original_sha:
        raise ProtocolError('Evaluator delivery must never modify selected search policy')
    receipt=dict(protocol=ce.DELIVERY_PROTOCOL,inputs=inputs,attempts=attempts,
        status='DELIVERED' if rubric is not None else 'BLOCKED',
        origin='selected_policy' if not attempts else 'tools_free_evaluator_data_repair',
        request_purpose=purpose if attempts else 'fresh_selected_policy_evaluator',
        selected_search_policy_unchanged=True,original_replay_selection=True)
    if rubric is None:
        receipt['reason']=failure;write_json(receipt_path,receipt)
        raise ProtocolError('Evaluator delivery blocked before freeze: '+str(failure))
    stage.mkdir(parents=True,exist_ok=True)
    (stage/'rubric.json').write_text(rubric)
    write_json(stage/'guidance.json',guidance)
    receipt.update(rubric_sha256=sha(stage/'rubric.json'),guidance_sha256=sha(stage/'guidance.json'))
    write_json(receipt_path,receipt)
    return rubric,guidance,receipt
