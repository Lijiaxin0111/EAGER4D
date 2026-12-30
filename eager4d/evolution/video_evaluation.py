"""Host-side, post-reconstruction measurements; never inject labels into the reconstructor."""
from pathlib import Path

from eager4d.backbone.tool.common import read_json, sha, write_json


def agent_qa(out, *, video_id, timeout=600):
    """Ask an isolated saved-session copy, before external feedback is exposed."""
    from .agent_qa import query
    out = Path(out)
    plan = read_json(out / 'plan.json')
    native = (out / 'reconstruction/runs' / plan['cases'][0] /
              f"{plan['agent']}-{plan['model']}-{plan['effort']}/1")
    qa = out / 'dataset/annotation/export/qa.json'
    if not qa.exists() or not read_json(qa).get('questions'):
        return {'status': 'NOT_APPLICABLE', 'reason': 'No reviewed questions', 'agent_qa_accuracy': None}
    transcripts = []
    for path in (native / 'session/.codex/sessions').glob('**/rollout-*.jsonl'):
        with path.open() as handle:
            import json
            for line in handle:
                try:
                    item = json.loads(line)
                except ValueError:
                    continue
                if item.get('type') == 'session_meta':
                    payload = item['payload']
                    transcripts.append((path, payload.get('id') or payload.get('session_id')))
                    break
    if len(transcripts) != 1 or not transcripts[0][1]:
        return {'status': 'FAILED', 'reason': 'Expected one unambiguous reconstruction session', 'agent_qa_accuracy': None}
    session, sid = transcripts[0]
    task = dict(child=str(out), native=str(native), run=str(out), video_id=video_id,
                agent_version='candidate', session=str(session), session_id=sid,
                session_sha256=sha(session), qa_sha256=sha(qa), session_kind='dream_rsi',
                credential_session='')
    try:
        result = query(task, timeout)
    except Exception as error:
        result = {'status': 'FAILED', 'error_type': type(error).__name__, 'error': str(error), 'agent_qa_accuracy': None}
    write_json(out / 'scores/agent_qa.json', result)
    return result


def resources(out):
    """Read the same video resource schema as baseline, including unsuccessful attempts."""
    from .usage import refresh
    rows = refresh(Path(out))
    if len(rows) != 1:
        return {}
    keys = ('agent_seconds', 'completed_reconstructions', 'input_tokens', 'cached_input_tokens',
            'output_tokens', 'reasoning_output_tokens', 'total_tokens', 'agent_exit', 'delivered')
    return {key: rows[0].get(key) for key in keys}


def refresh_reports(root):
    """One row per measured candidate, keeping self-scores separate from objective scores."""
    from .metrics import table
    root = Path(root)
    resources_rows, assessments, answers = [], [], []
    for phase in ('train', 'test', 'controls'):
        for spec_path in sorted((root / phase).glob('*/*/explore_b*/attempt_*/worker_spec.json')):
            node = spec_path.parent
            spec = read_json(spec_path)
            identity = dict(phase=phase, agent_version=spec_path.relative_to(root / phase).parts[0],
                            video_id=spec.get('video_id', ''), node=str(node.relative_to(root)))
            for name, rows in (('resource_usage.json', resources_rows), ('agent_qa.json', answers)):
                path = node / name
                if path.exists():
                    value = read_json(path)
                    if name == 'agent_qa.json':
                        value = {k: value.get(k) for k in ('status', 'agent_qa_accuracy', 'questions', 'correct', 'unknown', 'wall_seconds')}
                    rows.append(identity | value)
            path = node / 'self_evaluation.json'
            if path.exists():
                value = read_json(path)
                for dimension in value.get('dimensions', []):
                    confidence=value.get('record', {}).get('confidence')
                    if isinstance(confidence,dict):confidence=confidence.get(dimension['id'])
                    assessments.append(identity | dict(status=value['status'], direction=dimension['id'],
                        score=value.get('record', {}).get('scores', {}).get(dimension['id']),
                        confidence=confidence, rubric_sha256=value['rubric_sha256']))
    fields = ['phase','agent_version','video_id','node']
    table(root / 'scores/reconstruction_usage.csv', resources_rows, fields + ['agent_seconds','completed_reconstructions','total_tokens'])
    table(root / 'scores/self_evaluation.csv', assessments, fields + ['status','direction','score','confidence','rubric_sha256'])
    table(root / 'scores/agent_qa_scores.csv', answers, fields + ['status','agent_qa_accuracy','questions','correct','unknown','wall_seconds'])


def attach_learning(root, learning, policy):
    """Only train calibration pairs reach the RSI proposer; never held-out answers."""
    import shutil
    from .self_evaluation import policy_rubric
    root, learning = Path(root), Path(learning)
    frozen = Path(policy).parent / 'self_evaluation_rubric.md'
    (learning / 'self_evaluation_rubric.md').write_text(frozen.read_text() if frozen.exists() else policy_rubric(policy))
    shutil.copy2(root / 'scores/self_evaluation_train_pairs.csv', learning / 'self_evaluation_train_pairs.csv')
    from .evaluator_delivery import attach
    attach(root,learning)
    prompt = learning / read_json(learning / 'manifest.json')['prompt']
    text = prompt.read_text()
    marker = '## Evolving visual self-evaluator'
    if marker not in text:
        prompt.write_text(text + '\n' + marker + '\n'
            'Within editable method.py you may add/update literal SELF_EVALUATION_RUBRIC and '
            'SELF_EVALUATION_DIMENSIONS, a list of {"id":"direction_name","description":"what to judge"}. '
            'Add, remove or replace directions as needed, retaining between 1 and 16 directions total; '
            'merge or replace old directions rather than appending beyond 16. Each ID must be unique '
            'and match [a-z][a-z0-9_]{0,63}; each description has 1..2000 characters. '
            'SELF_EVALUATION_RUBRIC must be a literal string of 20..12000 characters. '
            'Each direction receives a visual score in [0,1]. '
            'Read self_evaluation_rubric.md and self_evaluation_train_pairs.csv; only train pairs are provided. '
            'Do not encode task answers, measured scores or scorer calls in the rubric. '
            'The accepted policy freezes this evaluator with Ak. Access and JSON rules remain fixed; '
            'policy acceptance still uses the existing replay objective, not evaluator accuracy.\n')
