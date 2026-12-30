"""Owner paths and immutable source contracts for the common baseline."""
from pathlib import Path

from eager4d.backbone.tool.common import ProtocolError, read_json, sha, write_json


def native_budget_record(destination, record, agent):
    """Source infer's added budget metadata, outside the pinned official infer."""
    import json
    destination=Path(destination)
    report=destination/'session/.codex/sessions/omnirsi_build_guard.jsonl'
    record['max_build_runs']=int(agent.get('max_build_runs',3))
    if report.is_file():
        events=[]
        for line in report.read_text().splitlines():
            try:events.append(json.loads(line))
            except json.JSONDecodeError:continue
        mode=agent.get('budget_mode','completed_reconstructions')
        limit=int(agent.get('max_completed_reconstructions',agent.get('max_build_runs',3)))
        record['build_guard']=dict(budget_mode=mode,
            completed_reconstructions=sum(e.get('event')=='completed' for e in events)
                if mode=='completed_reconstructions' else None,
            max_completed_reconstructions=limit if mode=='completed_reconstructions' else None,
            completion_limit_reached=any(e.get('event')=='limit_reached' for e in events),
            max_build_runs=record['max_build_runs'],
            allowed_build_runs=sum(e.get('event')=='allowed' for e in events) if mode=='build_calls' else None,
            blocked_attempts=sum(e.get('event')=='blocked' for e in events) if mode=='build_calls' else None,
            report=str(report.relative_to(destination)))
    write_json(destination/'run.json',record)


def completion_notice(agent):
    count = agent.get('max_completed_reconstructions', agent.get('max_build_runs', 3))
    if agent.get('budget_mode', 'completed_reconstructions') != 'completed_reconstructions':
        raise ProtocolError('Current baseline requires completed reconstruction budgeting')
    return (f'\n\nYou may produce at most {count} SUCCESSFUL COMPLETE reconstructions of this video. '
        'Failed builds, code debugging and partial-frame previews do not consume this budget. '
        'A completed reconstruction is a newly published world/render.mp4 matching the reference '
        'resolution, frame count and frame rate, together with a camera/mesh/dynamics world that passes '
        'the format checker. Publish each complete reconstruction to world/ before another full reconstruction; '
        'do not hide full reconstruction iterations under temporary paths. Direct Blender/Python calls are '
        'subject to the same completion budget as build.sh. The harness ends the agent after the last '
        'allowed complete result and retains it. Inspect early results before the final completion.\n')


def verify_contract(out):
    out = Path(out)
    plan = read_json(out / 'protocol.json')
    path = out / 'source_contract.json'
    if sha(path) != plan['source_contract_sha256']:
        raise ProtocolError('Frozen common source contract changed')
    contract = read_json(path)
    from eager4d.ablation import validate
    if plan.get('variant') != contract['variant']:
        raise ProtocolError('Experiment variant changed')
    validate(plan)
    from .scorer_overlay import verify_contract as verify_scoring
    verify_scoring(contract)
    from .contract import SETTINGS, assert_settings, assert_tasks
    from .entry import tree_hashes
    import tomllib
    assert_tasks(plan['tasks'], contract['tasks'])
    cfg = tomllib.loads((out / 'config.toml').read_text())
    assert_settings(cfg, contract)
    if any(plan.get(k) != contract['settings'][k] for k in SETTINGS):
        raise ProtocolError('Non-method settings changed from the source baseline')
    if plan.get('profile') not in __import__('eager4d.evolution', fromlist=['PROFILES']).PROFILES:
        raise ProtocolError('Unknown explicit method extension')
    if plan['profile']=='abstractor':
        from eager4d.class_meta import PROTOCOL as META_PROTOCOL
        if plan.get('method_protocol') not in ('dream-rsi-hierarchical-abstraction-v2', META_PROTOCOL):
            raise ProtocolError('Expected a frozen abstraction protocol')
        from eager4d.aee.layer import implementation_hashes
        if plan['method_implementation_hashes']!=implementation_hashes():
            raise ProtocolError('Frozen abstraction implementation changed')
    actual = {p.name:sha(p) for p in (out/'runtime/provider').iterdir()
              if p.name in ('config.toml','models.json')}
    if actual != plan['provider_hashes']:
        raise ProtocolError('Frozen owner provider changed')
    from eager4d.backbone.reconstruction.upstream import verify_upstreams
    verify_upstreams(Path(plan['source']))
    if tree_hashes(Path(plan['source']) / 'dream_rsi') != contract['engine_hashes']:
        raise ProtocolError('Fixed Dream engine differs from common source contract')
