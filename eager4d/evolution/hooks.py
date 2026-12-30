"""Explicit method boundary. The dream profile is a no-op through every hook."""
from pathlib import Path

from eager4d.backbone.tool.common import read_json


def candidate_guidance(out, task, plan, workspace, node, spec):
    profile = plan['profile']
    if profile == 'dream':
        return
    if profile == 'abstractor':
        from eager4d import class_meta
        if class_meta.enabled(plan):
            snapshot=Path(out)/'snapshots'/workspace.parent.name
            spec['method_guidance']=class_meta.expose(out,snapshot,node,task)
            return
        from eager4d.aee.layer import MetaAbstractionLayer
        snapshot=Path(out)/'snapshots'/workspace.parent.name
        spec['method_guidance']=MetaAbstractionLayer().expose(snapshot,node,out=out,task=task)
        return
    raise ValueError('Unsupported method')


def prompt_extension(spec):
    return spec.get('method_guidance', '')


def discover(cfg):
    from dream_rsi.learning.discover import run_discover_sync
    learning = Path(cfg.learning_root)
    out, version = learning.parents[1], learning.name
    plan = read_json(out/'protocol.json')
    if plan['profile'] in ('dream','abstractor'):
        from eager4d import class_meta
        if class_meta.enabled(plan):
            class_meta.verify_improver(learning)
        if plan.get('visual_self_evaluation'):
            # Validate editable evaluator data before native replay/selection.
            # Policy ranking and all replay kernels remain the original engine's.
            from .policy_evaluator import validated_replay
            with validated_replay():
                return run_discover_sync(cfg)
        return run_discover_sync(cfg)
    raise ValueError('Unsupported method')


def update_method(out, version, learning, summary, parent):
    if read_json(out/'protocol.json')['profile']=='abstractor':
        from eager4d import class_meta
        if class_meta.enabled(read_json(out/'protocol.json')):
            return class_meta.finalize_improver(out,version,learning,policy=summary.get('method_file'))
        from eager4d.aee.layer import MetaAbstractionLayer
        return MetaAbstractionLayer().update(out,version,parent)
    return None


def freeze_method(out, version, destination):
    plan=read_json(out/'protocol.json')
    if plan['profile']=='dream':
        return
    if plan['profile']=='abstractor':
        from eager4d import class_meta
        if class_meta.enabled(plan):
            class_meta.freeze(out,version,destination)
            return
        from eager4d.aee.layer import freeze
        freeze(out,version,destination)
        return
    raise ValueError('Unsupported method')
