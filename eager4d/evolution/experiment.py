"""Fresh current-baseline experiments; never migrate a frozen historical run."""
from pathlib import Path
import tomllib

from . import PROFILES
from . import entry, formal
from .contract import SOURCE, SETTINGS, assert_settings, assert_tasks, local
from eager4d.backbone.tool.common import ProtocolError, digest, read_json, sha, write_json


def prepare(out, config, *, contract_path, profile='abstractor', method_protocol=None,
            repair_self_evaluation=True):
    out, config = local(out), local(config)
    if profile not in PROFILES:
        raise ProtocolError('Choose an explicitly supported method')
    if out.exists():
        raise ProtocolError('Use a fresh experiment directory')
    contract = read_json(contract_path)
    from .scorer_overlay import align_contract
    contract = align_contract(contract)
    cfg = tomllib.loads(config.read_text())
    deployment = assert_settings(cfg, contract)
    split = [{k:t[k] for k in ('annotation','split','source_group','evaluation_group')}
             for t in contract['tasks']]
    for item, task in zip(split, contract['tasks'], strict=True):
        if task.get('reference_only'):
            item.update(reference_only=True, id=task['id'], video_id=task['video_id'])
    draft = out.parent / (out.name + '.split.json')
    draft.parent.mkdir(parents=True,exist_ok=True)
    write_json(draft,split)
    try:
        settings = contract['settings']
        plan = entry.prepare(out, SOURCE, config, draft, budget=settings['candidate_budget'],
                             width=settings['width'], refine=settings['refine'],
                             training_only=settings['training_only'], test_only=settings['test_only'])
    finally:
        draft.unlink(missing_ok=True)
    assert_tasks(plan['tasks'],contract['tasks'])
    plan.update(protocol='dream-rsi-checkpoints-history-control-v1')
    plan['train_candidates'] = contract['train_candidates']
    if 'data_protocol' in contract:
        plan['data_protocol'] = contract['data_protocol']
    if settings['test_only']:
        plan['versions'] = settings['evaluation_versions']
    for key in SETTINGS:
        if key in plan and plan[key]!=contract['settings'][key]:
            raise ProtocolError('Prepared setting differs from source: '+key)
    plan.update(contract['settings'])
    write_json(out/'source_contract.json',contract)
    plan.update(profile=profile,source_contract_sha256=sha(out/'source_contract.json'),
        deployment=deployment,primary_metrics=contract['primary_metrics'],
        method_difference='none' if profile=='dream' else profile,
        formal_promotion=False,probe_validated=False,
        provider_hashes={p.name:sha(p) for p in (out/'runtime/provider').iterdir()
                         if p.name in ('config.toml','models.json')},
        non_method_signature=digest(dict(config=cfg,source_contract=contract)),
        common_source_version=Path(contract['source_run']).name)
    if repair_self_evaluation:
        from .evaluator_delivery import PROTOCOL as DELIVERY_PROTOCOL
        if not plan.get('visual_self_evaluation'):
            raise ProtocolError('Delivery repair requires the source visual self-evaluator')
        plan['visual_self_evaluation_delivery_protocol']=DELIVERY_PROTOCOL
        plan['common_delivery_repair']='Use the paper visual self-evaluator delivery protocol.'
    if profile=='abstractor':
        from eager4d.aee.layer import implementation_hashes
        from eager4d.class_meta import PROTOCOL as META_PROTOCOL
        method_protocol = method_protocol or META_PROTOCOL
        if method_protocol not in ('dream-rsi-hierarchical-abstraction-v2', META_PROTOCOL):
            raise ProtocolError('Unknown abstraction method protocol')
        plan['method_implementation_hashes']=implementation_hashes()
        plan['method_protocol']=method_protocol
        if method_protocol == META_PROTOCOL:
            from eager4d.ccse.class_evaluation import DELIVERY_PROTOCOL as EVALUATION_PROTOCOL
            plan['class_self_evaluation_protocol'] = EVALUATION_PROTOCOL
            plan['method_difference']='reuse-first parent and canonical-operation class meta-learning before native improver'
            plan['class_update_order']='summarize,class_meta_update,native_policy_improver,freeze'
    from eager4d.ablation import configure
    configure(plan, contract['variant'])
    write_json(out/'protocol.json',plan)
    formal.refresh(out)
    return dict(run=str(out),profile=profile,status='PREPARED',train_count=sum(t['split']=='train' for t in plan['tasks']),
                test_count=sum(t['split']=='test' for t in plan['tasks']),
                evaluation_versions=plan['evaluation_versions'],paid_model_calls=0,
                gpu_reconstructions_started=0,non_method_signature=plan['non_method_signature'])


def execute(out):
    out=local(out)
    entry.verify(out)
    import os, sys
    sys.path.insert(0,str(SOURCE))
    from dream_rsi.agents.base import shutdown_agents
    try:
        contract=read_json(out/'source_contract.json')
        # Preserve actual source replay/summary environment, including absent overrides.
        for key,value in contract['runtime_environment'].items():
            if value is None:os.environ.pop(key,None)
            else:os.environ[key]=value
        formal.execute(out)
    except BaseException as error:
        state=read_json(out/'progress.json')
        state.update(status='INTERRUPTED' if isinstance(error,KeyboardInterrupt) else 'FAILED',
                     error_type=type(error).__name__,error=str(error))
        write_json(out/'progress.json',state)
        raise
    finally:
        shutdown_agents()
