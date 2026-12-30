"""Local-only deployment of the paper protocol. No historical runs required."""
import json
import os
from pathlib import Path
import re
import shutil
import tomllib
from urllib.parse import urlsplit

from eager4d.backbone.bridge.baseline import scoring_input_hash
from eager4d import ablation, class_meta
from eager4d.evolution import entry, experiment, preflight
from eager4d.evolution.contract import model_behavior, route_fingerprint
from eager4d.backbone.tool.common import ROOT, ProtocolError, read_json, sha, write_json
from .paper.inputs import tasks, verified_exports
from .paper.protocol import TRAIN_CANDIDATES, VERSIONS, search_budget
from .manifest import CONFIG, method_hashes, verify
from .videos import dataset

RUNS = ROOT / 'runs'


def location(name):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', name):
        raise ProtocolError('Supply a run name, without directory components')
    path = RUNS / name
    if path.resolve() != path:
        raise ProtocolError('Run paths must stay in this repository')
    return path


def endpoint(value):
    url = urlsplit(value)
    if (url.scheme != 'https' or not url.hostname or url.username is not None
            or url.password is not None or url.query or url.fragment):
        raise ProtocolError('Use an HTTPS service base URL without credentials or query strings')
    return value.rstrip('/')


def write_toml(path, config):
    """Serialize the small fixed set of scalar settings and nested tables."""
    lines = []

    def emit(section, prefix):
        if prefix:
            lines.append('\n[' + prefix + ']')
        for key, val in section.items():
            if not isinstance(val, dict):
                lines.append(key + ' = ' + json.dumps(val))
        for key, val in section.items():
            if isinstance(val, dict):
                emit(val, prefix + '.' + key if prefix else key)

    emit(config, '')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n')
    if tomllib.loads(path.read_text()) != config:
        raise ProtocolError('Runtime configuration failed to round-trip')


def configure(base, local, contract):
    allowed = {'data', 'checkpoints', 'python', 'blender', 'scorer_python', 'gpu',
               'evaluation_gpu', 'agent_url', 'judge_url', 'agent_model', 'judge_model',
               'judge_template_disable_thinking', 'train_candidates'}
    if set(local) - allowed:
        raise ProtocolError('Unsupported local settings. Keep keys in the environment only.')
    if not isinstance(local.get('judge_template_disable_thinking', False), bool):
        raise ProtocolError('Use a boolean for judge_template_disable_thinking')
    agent, judge = endpoint(local['agent_url']), endpoint(local['judge_url'])
    for field in ('agent_model', 'judge_model'):
        if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.:-]*', local[field]):
            raise ProtocolError('Use a plain model or deployment identifier in ' + field)
    settings = contract['settings']
    model = contract['baseline_behavior']
    model['model'] = contract['settings']['model'] = local['agent_model']
    provider = dict(model_provider='research', model=model['model'],
                    model_reasoning_effort=model['effort'],
                    features=dict(memories=False, external_agent_memory_import=False,
                                  skip_host_skill_discovery=True),
                    model_providers=dict(research=dict(name='research', base_url=agent,
                        env_key='OMNI4D_AGENT_API_KEY', wire_api='responses')))
    home = base / 'provider'
    write_toml(home / 'config.toml', provider)
    paths = {k: str((ROOT / local[k]).absolute()) for k in
             ('python', 'blender', 'scorer_python', 'checkpoints')}
    scorer = dict(timeout_sec=contract['scorer_timeout_sec'], checkpoints=paths.pop('checkpoints'),
                  environment=contract['scorer_environment'])
    worker = dict(timeout_sec=settings['timeout_sec_per_candidate'], max_build_runs=3,
                  budget_mode=settings['budget_mode'],
                  max_completed_reconstructions=settings['max_completed_reconstructions_per_candidate'],
                  environment=contract['agent_environment'],
                  codex={})
    vqa = dict(model=local['judge_model'], api_base=judge,
               template_disable_thinking=local.get('judge_template_disable_thinking', False))
    contract.update(provider_behavior=model_behavior(provider),
                    provider_route_fingerprint=route_fingerprint(provider), judge_behavior=vqa,
                    agent_settings=worker, scorer_settings=scorer)
    roots = {k: str(base / k) for k in ('cases_root', 'data_root', 'auth_root', 'runs_root')}
    if contract.get('data_protocol') == dataset.RAW:
        roots['cases_root'] = str(base / 'run/input')
    tools = dict(**paths, base_url=agent, codex_home=str(home), gpu=local['gpu'],
                 evaluation_gpu=local['evaluation_gpu'], contract_isolation='per-run',
                 score_lock=str(RUNS / 'scoring.lock'))
    cfg = dict(backend='current-container', **roots, baseline=model, agent=worker, scorer=scorer,
               current_container=tools, evaluation=dict(vqa=dict(**vqa, key_env='OMNI4D_JUDGE_API_KEY')))
    write_toml(base / 'config.toml', cfg)


def snapshot(source, version, variant="eager4d", *, personal=False):
    if not re.fullmatch(r'A(0|[1-9][0-9]*)', version) or (not personal and version not in VERSIONS):
        raise ProtocolError('Expected an available training version')
    plan = read_json(source / 'protocol.json')
    if ('data_protocol' in plan) != personal:
        raise ProtocolError('Do not mix personal and paper checkpoints')
    if personal:
        validate_run(source, False)
        if version not in plan['versions'] or version not in read_json(source / 'progress.json')['versions_ready']:
            raise ProtocolError('Training version is not ready')
    ablation.validate(plan)
    original, released = method_hashes()
    graph = ablation.VARIANTS[variant]['heg']
    if 'variant' in plan:
        accepted = [released] if graph else [None]
        if graph and not personal:
            # These releases used the same paper method with older CLI files.
            accepted.extend(released | cli for cli in read_json(CONFIG / 'provenance.json')['prior_release_cli'])
        if plan.get('variant') != variant or plan.get('method_implementation_hashes') not in accepted:
            raise ProtocolError('Snapshot method does not match the selected variant')
    elif (variant != 'eager4d' or plan.get('profile') != 'abstractor'
          or plan.get('method_protocol') != class_meta.PROTOCOL
          or plan.get('method_implementation_hashes') != original):
        raise ProtocolError('Unrecognized archived method')
    if not personal and (not plan.get('training_only') or plan.get('test_only')
            or [(t['id'], t['video_sha256'], t['split']) for t in plan['tasks']] !=
               [(t['id'], t['video_sha256'], 'train') for t in tasks('train')]):
        raise ProtocolError('Expected a paper training run with the ordered Train split')
    folder = source / 'snapshots' / version
    entry.verify_snapshot(folder)
    info = read_json(folder / 'snapshot.json')
    if 'variant' in plan and info.get('variant') != variant:
        raise ProtocolError('Checkpoint belongs to a different variant')
    if info.get('version') != version or not (folder / 'policy.py').is_file():
        raise ProtocolError('Snapshot version or policy is missing')
    return folder


def prepare(name, config, *, split='train', source=None, version='A22', variant='eager4d',
            videos=None, exports=None):
    verify()
    base = location(name)
    out = base / 'run'
    test = split != 'train'
    if test != bool(source) or split not in ('train', 'test'):
        raise ProtocolError('Held-out runs require a frozen source')
    local = tomllib.loads(Path(config).read_text())
    contract = read_json(CONFIG / 'paper.json')
    if test:
        source_plan = read_json(Path(source) / 'protocol.json')
        variant = source_plan.get('variant', 'eager4d')
    if variant not in ablation.VARIANTS:
        raise ProtocolError('Unknown paper variant')
    contract.update(source_run='omni4d-evolve', variant=variant, split=split, tasks=[])
    settings = contract['settings']
    settings.update(test_only=test, training_only=not test)
    if test:
        # The local training configuration may have changed since this snapshot.
        contract['train_candidates'] = source_plan['candidate_budget']
    else:
        contract['train_candidates'] = local.get('train_candidates', TRAIN_CANDIDATES)
    settings.update(search_budget(contract['train_candidates'], test=test))
    if videos is not None and exports is not None:
        raise ProtocolError('Choose MP4s or reviewed exports')
    personal = videos is not None or exports is not None
    if personal:
        kind = dataset.RAW if videos is not None else dataset.REVIEWED
        contract['data_protocol'] = kind
        contract['tasks'] = dataset.index(videos if videos is not None else exports, split, kind)
    if test:
        frozen = snapshot(Path(source).resolve(), version, variant, personal=personal)
        if personal:
            train = source_plan['tasks']
            contract['train_identities'] = [{k: r[k] for k in
                ('id', 'video_id', 'video_sha256', 'source_group', 'split')} for r in train]
            dataset.validate(contract['tasks'], split, kind, contract['train_identities'])
        contract['snapshot_sha256'] = sha(frozen / 'snapshot.json')
        contract['training_protocol_sha256'] = sha(Path(source) / 'protocol.json')
        settings.update(evaluation_versions=[version])
    if base.exists():
        raise ProtocolError('Use a fresh run name')
    if not personal:
        for task, directory in verified_exports(ROOT / local['data'], split):
            contract['tasks'].append(dict(**task, annotation=str(directory),
                                          scoring_input_sha256=scoring_input_hash(directory)))
    base.mkdir(parents=True)
    configure(base, local, contract)
    write_json(base / 'contract.json', contract)
    result = experiment.prepare(out, base / 'config.toml', contract_path=base / 'contract.json',
                                profile='abstractor' if ablation.VARIANTS[variant]['heg'] else 'dream',
                                repair_self_evaluation=True)
    result.update(variant=variant, train_candidates=contract['train_candidates'])
    for key in ('candidate_budget', 'width', 'refine', 'max_completed_reconstructions_per_video'):
        result[key] = settings[key]
    if personal:
        result.update(data_protocol=kind, feedback_metric=settings['feedback_metric'],
                      reviewed_labels=kind == dataset.REVIEWED,
                      order=[t['id'] for t in contract['tasks']])
    if test:
        shutil.copytree(frozen, out / 'snapshots' / version)
    validate_run(out, test)
    return result


def validate_run(out, test):
    plan = entry.verify(out)
    contract = read_json(out / 'source_contract.json')
    if (plan.get('test_only') != test or plan['training_only'] == test
            or (contract['split'] == 'train') == test or plan['variant'] != contract['variant']):
        raise ProtocolError('Wrong run type or method')
    if plan.get('data_protocol') != contract.get('data_protocol'):
        raise ProtocolError('Data protocol changed')
    if 'data_protocol' in contract:
        prior = contract['train_identities'] if test else []
        if test and not prior:
            raise ProtocolError('Missing training split for overlap checks')
        dataset.validate(plan['tasks'], contract['split'], contract['data_protocol'], prior)
    elif [t['id'] for t in plan['tasks']] != [t['id'] for t in tasks(contract['split'])]:
        raise ProtocolError('Wrong task order')
    expected = read_json(CONFIG / 'paper.json')['settings']
    if plan['train_candidates'] != contract['train_candidates']:
        raise ProtocolError('Training budget differs from frozen contract')
    expected.update(search_budget(contract['train_candidates'], test=test))
    if test:
        expected.update(evaluation_versions=plan['evaluation_versions'], training_only=False)
    if any(plan[k] != v for k, v in expected.items()):
        raise ProtocolError('Run differs from the configured search budget or paper settings')
    if test:
        version, = plan['evaluation_versions']
        path = out / 'snapshots' / version
        entry.verify_snapshot(path)
        if sha(path / 'snapshot.json') != contract['snapshot_sha256']:
            raise ProtocolError('Evaluation snapshot differs from the frozen source')
    return plan


def run(name, action):
    verify()
    out = location(name) / 'run'
    test = action == 'evaluate' if action != 'check' else read_json(out / 'protocol.json')['test_only']
    plan = validate_run(out, test)
    needs_judge = plan.get('data_protocol') != dataset.RAW
    report = preflight.check(out)
    report['judge_required'] = needs_judge
    cfg = tomllib.loads((out / 'config.toml').read_text())
    tools = cfg['current_container']
    for tool in ('ffmpeg', 'ffprobe'):
        if not os.access(Path(tools['python']).parent / tool, os.X_OK):
            raise ProtocolError('Missing runtime executable: ' + tool)
    report['checkpoint_directory_present'] = Path(cfg['scorer']['checkpoints']).is_dir()
    if action == 'check':
        return report
    if not report['checkpoint_directory_present']:
        raise ProtocolError('Missing scorer checkpoint directory')
    if not report['credential_environment_set']:
        raise ProtocolError('Set OMNI4D_AGENT_API_KEY in the environment')
    if needs_judge and not report['judge_credential_environment_set']:
        raise ProtocolError('Set OMNI4D_JUDGE_API_KEY for reviewed inputs')
    if cfg['baseline']['model'] == 'YOUR_AGENT_MODEL' or (
            needs_judge and cfg['evaluation']['vqa']['model'] == 'YOUR_JUDGE_MODEL'):
        raise ProtocolError('Replace required local model identifiers before preparing a real run')
    urls = [tools['base_url']]
    if needs_judge:
        urls.append(cfg['evaluation']['vqa']['api_base'])
    if any(urlsplit(url).hostname.endswith('.invalid') for url in urls):
        raise ProtocolError('Configure the provider endpoints before preparing a real run')
    if 'data_protocol' in plan:
        check_data(name)
    experiment.execute(out)
    validate_run(out, test)
    return {'status': read_json(out / 'progress.json')['status'], 'run': str(out)}


def check_data(name):
    """Exercise the native annotation loader on each prepared case, then discard scratch."""
    from tempfile import TemporaryDirectory
    from eager4d.backbone.reconstruction.inputs import prepare_annotation, video_info

    verify()
    out = location(name) / 'run'
    plan = validate_run(out, read_json(out / 'protocol.json')['test_only'])
    cfg = tomllib.loads((out / 'config.toml').read_text())
    ffprobe = Path(cfg['current_container']['python']).parent / 'ffprobe'
    if plan.get('data_protocol') == dataset.RAW:
        for task in plan['tasks']:
            info = video_info(task['video'], ffprobe)
            if info['frames'] < 2:
                raise ProtocolError('Motion feedback requires at least two frames')
        return dict(status='INPUTS_CHECKED', total=len(plan['tasks']), reviewed_labels=False,
                    unavailable=['qa_accuracy', 'agent_qa_accuracy', 'dynamic_iou', 'dynamic_recall'])
    reviewed = 0
    for task in plan['tasks']:
        with TemporaryDirectory(dir=out / 'runtime') as scratch:
            prepare_annotation(task['annotation'], scratch, ffprobe=ffprobe)
            reviewed += read_json(Path(scratch) / 'dataset/annotation_manifest.json')['full_frame_review']
    return dict(status='INPUTS_CHECKED', total=len(plan['tasks']), full_frame_review=reviewed,
                partial_or_missing_frame_review=len(plan['tasks']) - reviewed)
