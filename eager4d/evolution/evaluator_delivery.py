"""Baseline evaluator delivery, with no mechanism classes or abstractor updates."""
import json
from pathlib import Path

from eager4d.backbone.tool.common import ProtocolError,read_json,write_json,sha
from .self_evaluation import policy_rubric,specification

PROTOCOL='visual-self-evaluator-delivery-v2'


def enabled(plan):
    return plan.get('visual_self_evaluation_delivery_protocol')==PROTOCOL


def attach(out,learning):
    out,learning=Path(out),Path(learning)
    if not enabled(read_json(out/'protocol.json')):return
    write_json(learning/'self_evaluation_delivery_context.json',dict(
        visual_self_evaluation_delivery_protocol=PROTOCOL,train_only=True,
        previous_rubric=(learning/'self_evaluation_rubric.md').read_text(),
        train_pairs=(learning/'self_evaluation_train_pairs.csv').read_text(),
        mechanism_classes_enabled=False))


def validate(value):
    from eager4d.ccse.evaluator_delivery import public_evaluator_text
    if not isinstance(value,dict) or set(value)!={'rubric','dimensions','explanation'}:
        raise ProtocolError('Return exactly rubric, dimensions and explanation; no classes')
    rubric=public_evaluator_text(value['rubric'],12000)
    if len(rubric)<20:raise ProtocolError('Require an actual visual judging rubric')
    if not isinstance(value['explanation'],str) or not 1<=len(value['explanation'])<=4000:
        raise ProtocolError('Explain the evaluator review')
    dimensions=value['dimensions']
    if not isinstance(dimensions,list):raise ProtocolError('Require declared dimensions')
    for row in dimensions:
        if not isinstance(row,dict) or set(row)-{'id','description','target_metric'}:
            raise ProtocolError('Only declared evaluator dimension fields are allowed')
        public_evaluator_text(row['description'],2000)
    encoded=json.dumps(dict(rubric=rubric,dimensions=dimensions),ensure_ascii=False)
    specification(encoded)
    return encoded


def deliver(out,version,policy):
    from eager4d.api import request
    from eager4d.reconstruction.routing import decode
    out,policy=Path(out),Path(policy);learning=out/'learning'/version
    context_file=learning/'self_evaluation_delivery_context.json';context=read_json(context_file)
    if not context.get('train_only') or context.get('mechanism_classes_enabled') is not False:
        raise ProtocolError('Baseline evaluator review requires Train evidence and no classes')
    stage=learning/'baseline_evaluator_delivery';bindings=dict(policy_sha256=sha(policy),context_sha256=sha(context_file))
    if (stage/'receipt.json').exists():
        receipt=read_json(stage/'receipt.json')
        if receipt['bindings']!=bindings or receipt['status']!='DELIVERED' or sha(stage/'rubric.json')!=receipt['rubric_sha256']:
            raise ProtocolError('Evaluator delivery changed or is blocked; preserve it for independent recovery')
        return stage
    rubric=None;failure=None;attempts=[]
    try:
        candidate=policy_rubric(policy)
        if candidate!=context['previous_rubric']:rubric=candidate
    except (ValueError,KeyError,TypeError,SyntaxError) as error:failure=str(error)
    prompt='''Review the baseline visual self-evaluator using these frozen Train prediction/measurement pairs.
Return exactly rubric, dimensions, explanation as JSON, with no tools, code or mechanism classes.
Keep one to sixteen distinct dimensions with id, description, and optional target_metric.
Allowed targets are flow_distribution, track2d_dtw, qa_accuracy or null; these are estimates,
not permission to read official evaluator data. The rubric has twenty to twelve thousand
characters; descriptions have one to two thousand. Use plain public visual criteria,
without digits, paths, code, measured values or private data. Consider observed judging
errors and uncertainty; missing evidence is not zero. Preserve useful existing standards.
You may justify retaining criteria when evidence is insufficient. Do not invent a visual
cause from a scalar alone or inflate predictions to claim better calibration.
Native replay already selected the search policy. Do not change its bytes, budgets or objective.
'''+ '\nFROZEN TRAIN INPUT:\n'+json.dumps(context,ensure_ascii=False)
    for index in range(3) if rubric is None else ():
        attempt=stage/'attempts'/f'attempt_{index:02d}';response=None
        try:
            response=request(out,prompt,attempt);value=decode(response)
            write_json(attempt/'proposal.json',value);rubric=validate(value)
            attempts.append(dict(attempt=index,status='VALIDATED'))
            write_json(attempt/'validation.json',attempts[-1]);break
        except (ValueError,KeyError,TypeError,OSError,SyntaxError) as error:
            failure=str(error)[:1000];attempts.append(dict(attempt=index,status='REJECTED',reason=failure))
            write_json(attempt/'validation.json',attempts[-1])
            prompt+='\nREPAIR:\n'+json.dumps(dict(error=failure,previous_response=response),ensure_ascii=False)
    if sha(policy)!=bindings['policy_sha256']:raise ProtocolError('Baseline search policy changed during evaluator delivery')
    receipt=dict(protocol=PROTOCOL,bindings=bindings,status='DELIVERED' if rubric else 'BLOCKED',
        attempts=attempts,mechanism_classes_enabled=False,original_replay_selection=True)
    if rubric:
        stage.mkdir(parents=True,exist_ok=True);(stage/'rubric.json').write_text(rubric)
        receipt['rubric_sha256']=sha(stage/'rubric.json')
    else:receipt['reason']=failure
    write_json(stage/'receipt.json',receipt)
    from eager4d.reporting import costs
    costs(out)
    if not rubric:raise ProtocolError('Baseline self-evaluator delivery blocked before freeze: '+str(failure))
    return stage
