"""Audit the actual current source run, without reading credentials or outcomes."""
import tomllib
from pathlib import Path

from eager4d.backbone.bridge.baseline import scoring_input_hash
from eager4d.backbone.tool.common import ROOT, ProtocolError, digest


SOURCE = ROOT / 'third_party/dream-rsi'
IDENTITY = ('id', 'video_id', 'split', 'source_group', 'evaluation_group')
SETTINGS = ('model', 'width', 'refine', 'candidate_budget', 'max_workers', 'discover_rounds',
    'budget_mode', 'max_completed_reconstructions_per_candidate',
    'max_completed_reconstructions_per_video', 'timeout_sec_per_candidate', 'direction_mode',
    'evaluation_versions', 'history_control', 'roles', 'control_scope', 'selection_seed',
    'feedback_metric', 'reconstruction_receives_metric_feedback',
    'reconstruction_filesystem_isolation', 'top_level_metric_feedback', 'experiment_design', 'history_control_enabled',
    'visual_self_evaluation', 'agent_qa', 'video_evaluation_contract')
DIAGNOSTIC_METRICS = ('dynamic_iou', 'geophys_dinov3', 'flow_distribution', 'track2d_dtw', 'qa_accuracy')
RUNTIME_ENV_KEYS = ('DRSI_REPLAY_MAX_WORKERS', 'DRSI_REPLAY_BETA_GRID',
    'DRSI_REPLAY_PARALLELISM_PENALTY', 'DRSI_REPLAY_BETA_SWEEP',
    'DRSI_DIRECTION_EXTRACT_BATCH', 'DRSI_DIRECTION_EXTRACT_WORKERS',
    'DRSI_DIRECTION_AGGREGATE_RETRIES')


def local(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT) or path == ROOT:
        raise ProtocolError('All writable comparison paths must be inside the owner workspace')
    return path


def route_fingerprint(cfg):
    provider = cfg.get('model_providers', {}).get(cfg.get('model_provider'), {})
    return digest({k:provider.get(k) for k in ('base_url', 'wire_api')})


def model_behavior(cfg):
    keys = ('model', 'model_reasoning_effort', 'model_context_window',
            'model_auto_compact_token_limit', 'model_verbosity', 'features',
            'developer_instructions', 'model_instructions_file', 'model_reasoning_summary',
            'personality', 'web_search', 'model_catalog_json')
    return {k:cfg.get(k) for k in keys}


def assert_tasks(rows, expected):
    actual = [{k:t[k] for k in IDENTITY} | dict(video_sha256=t['video_sha256'],
        scoring_input_sha256=None if t.get('reference_only') else
        scoring_input_hash(t['annotation'])) for t in rows]
    wanted = [{k:t[k] for k in (*IDENTITY,'video_sha256','scoring_input_sha256')} for t in expected]
    if actual != wanted:
        raise ProtocolError('Train order, Test grouping, video bytes or scoring inputs differ from source')


def assert_settings(cfg, contract):
    wanted = contract['baseline_behavior']
    for section in ('agent','scorer'):
        expected = contract.get(section+'_settings',{})
        if any(cfg[section].get(k)!=v for k,v in expected.items()):
            raise ProtocolError(section+' non-method configuration differs from source')
    if {k:cfg['baseline'].get(k) for k in wanted} != wanted:
        raise ProtocolError('Model, effort, agent or trial count differs from source')
    if cfg['backend'] != 'current-container' or cfg['current_container']['contract_isolation'] != 'per-run':
        raise ProtocolError('Require the same run-local native transport')
    for section in ('agent','scorer'):
        if cfg[section].get('environment',{}) != contract.get(section+'_environment',{}):
            raise ProtocolError(section+' execution environment settings differ from source')
    if (cfg['agent'].get('budget_mode') != 'completed_reconstructions' or
        cfg['agent'].get('max_completed_reconstructions') != contract['settings']['max_completed_reconstructions_per_candidate'] or
        cfg['agent']['timeout_sec'] != contract['settings']['timeout_sec_per_candidate'] or
        cfg['scorer']['timeout_sec'] != contract['scorer_timeout_sec']):
        raise ProtocolError('Completion budget or timeout differs from source')
    judge = {k:v for k,v in cfg['evaluation']['vqa'].items()
             if k != 'key_env'}
    if cfg['evaluation']['vqa'].get('key_env') != 'OMNI4D_JUDGE_API_KEY':
        raise ProtocolError('Unexpected judge credential source')
    if judge != contract['judge_behavior']:
        raise ProtocolError('Judge model or behavior differs from source')
    home = Path(cfg['current_container']['codex_home']).resolve()
    if not home.is_relative_to(ROOT):
        raise ProtocolError('Provider credentials must belong to the owner workspace')
    provider = tomllib.loads((home / 'config.toml').read_text())
    route = provider['model_providers'][provider['model_provider']]
    if (route.get('env_key') != 'OMNI4D_AGENT_API_KEY' or
            set(route) != {'name', 'base_url', 'env_key', 'wire_api'}):
        raise ProtocolError('Unexpected agent credential source')
    if route_fingerprint(provider) != contract['provider_route_fingerprint']:
        raise ProtocolError('Provider route changed after preparation')
    if model_behavior(provider) != contract['provider_behavior']:
        raise ProtocolError('Provider context, reasoning effort or native feature overrides differ from source')
    return dict(provider_route_matches_historical=None,
        historical_runtime_identity_established=False,
        local_arms_share_same_provider=True,
        scorer_implementation_aligned=contract.get('scorer_implementation_aligned', False))
