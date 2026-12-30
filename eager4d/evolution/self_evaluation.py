"""Visual self-assessment contract; no benchmark evaluation is exposed to the agent."""
import hashlib
import json
import math
from pathlib import Path

DEFAULT = Path(__file__).with_name('interaction_self_evaluation.md')
DIMENSIONS = ('semantic_similarity', 'trajectory_2d', 'dynamic_overlap', 'interaction')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def specification(rubric):
    """Support legacy text rubrics and versioned, editable scoring directions."""
    try:
        config = json.loads(rubric)
    except json.JSONDecodeError:
        config = {'rubric': rubric, 'dimensions': [
            {'id': key, 'description': key.replace('_', ' ')} for key in DIMENSIONS]}
    dimensions = config['dimensions']
    if not isinstance(dimensions, list) or not 1 <= len(dimensions) <= 16:
        raise ValueError('Provide 1..16 scoring directions')
    import re
    seen = set()
    for item in dimensions:
        key = item['id']
        if not isinstance(key, str) or not re.fullmatch(r'[a-z][a-z0-9_]{0,63}', key) or key in seen:
            raise ValueError('Invalid or duplicate scoring direction')
        if not isinstance(item['description'], str) or not 1 <= len(item['description']) <= 2000:
            raise ValueError('Each direction needs a description')
        if item.get('target_metric') not in (None, 'flow_distribution', 'track2d_dtw', 'qa_accuracy'):
            raise ValueError('A declared self-evaluation target must be Flow, Track or Video QA')
        seen.add(key)
    if not isinstance(config['rubric'], str) or len(config['rubric']) > 12000:
        raise ValueError('Invalid rubric')
    return config


def instructions(rubric):
    config = specification(rubric)
    example = json.dumps({'video_sha256': '64 lowercase hex characters',
        'scores': {item['id']: 0.0 for item in config['dimensions']}, 'confidence': 0.0,
        'evidence': [{'time_seconds': 0.0, 'observation': 'reference versus render motion evidence'}],
        'limitations': 'uncertain or unobserved details'})
    return '''
## Internal visual self-evaluation (required for this experiment)
You are also the internal evaluator. Judge only the reference and your rendered frames/video.
Never call score.py, benchmark scorers, their models/tools, or read external metric results,
ground-truth masks or QA answers. Public checker is only a format check, not a quality evaluator.
Your scores are subjective predictions, NOT actual DINO, tracking, IoU or recall measurements.
The rubric below may evolve; these access rules and the JSON contract cannot be changed.
Before publishing each completed render to world/render.mp4, inspect that exact video, compute
its SHA256 and write workspace-relative self_evaluation/latest.json. If rendering directly to
world, record the assessment before the final publication (e.g. inspect the completed frame sequence
and encoded video before the final atomic rename). Do not create extra complete reconstructions:
every completed render must be published and counts toward the existing three-render budget.
Do not change video bytes after evaluating them. Third publication can terminate the session.
JSON format (score every configured direction, no omitted or extra keys):
''' + example + '''
Write finite numbers in [0,1], concrete time-stamped evidence, and honest uncertainty.
Use a separate numbered JSON copy for each revision; latest.json must describe the final video.
### Editable rubric
''' + json.dumps(config, ensure_ascii=False, indent=2)


def validate_confidence(value, dimensions):
    """Keep a global confidence or exact per-direction confidences unchanged."""
    values = value.values() if isinstance(value, dict) else (value,)
    if isinstance(value, dict) and set(value) != set(dimensions):
        raise ValueError('confidence keys differ from configured directions')
    if any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in values):
        raise ValueError('invalid confidence')
    return value


def collect(workspace, rubric, *, assessment_workspace=None):
    """Called before external scoring. Reject stale, missing and invalid records explicitly."""
    workspace = Path(workspace)
    config = specification(rubric)
    result = {'status': 'missing', 'rubric_sha256': hashlib.sha256(rubric.encode()).hexdigest(),
              'dimensions': config['dimensions']}
    path = Path(assessment_workspace if assessment_workspace is not None else workspace) / 'self_evaluation/latest.json'
    if not path.is_file():
        return result
    try:
        if path.stat().st_size > 65536:
            raise ValueError('record too large')
        record = json.loads(path.read_text())
        expected = {item['id'] for item in config['dimensions']}
        if set(record['scores']) != expected:
            raise ValueError('score keys differ from configured directions')
        for key in expected:
            value = record['scores'][key]
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError('invalid score: ' + key)
        validate_confidence(record['confidence'], expected)
        evidence = record['evidence']
        if not isinstance(evidence, list) or not evidence:
            raise ValueError('missing evidence')
        for item in evidence:
            t = item['time_seconds']
            if type(t) not in (int, float) or not math.isfinite(t) or t < 0 or not item['observation'].strip():
                raise ValueError('invalid evidence')
        if record['video_sha256'] != digest(workspace / 'world/render.mp4'):
            raise ValueError('video hash mismatch')
        result.update(status='valid', record=record)
    except (ValueError, KeyError, TypeError, OSError, AttributeError) as error:
        result.update(status='invalid', reason=str(error))
    return result


def collect_native(out, rubric):
    """Read the agent's unchanged relative path; bind it to the delivered video.

    Native delivery exports only world/ and solution/. The agent's self-report
    remains in runtime/contract/working/, which is not the exported workspace.
    A missing or stale report remains explicitly missing or invalid.
    """
    out = Path(out)
    plan = json.loads((out / 'plan.json').read_text())
    run = (out / 'reconstruction/runs' / plan['cases'][0] /
           f"{plan['agent']}-{plan['model']}-{plan['effort']}/1")
    working = run / 'runtime/contract/working'
    return collect(run / 'workspace', rubric, assessment_workspace=working)


def policy_rubric(policy):
    """Rubric evolves in the selected policy file, so proposer acceptance stays atomic."""
    import ast
    tree = ast.parse(Path(policy).read_text())
    rubric, dimensions = DEFAULT.read_text(), None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'SELF_EVALUATION_RUBRIC' for t in node.targets):
            value = ast.literal_eval(node.value)
            if not isinstance(value, str) or not 20 <= len(value) <= 12000:
                raise ValueError('SELF_EVALUATION_RUBRIC must be a literal string of 20..12000 characters')
            rubric = value
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'SELF_EVALUATION_DIMENSIONS' for t in node.targets):
            dimensions = ast.literal_eval(node.value)
    if dimensions is None:
        return rubric
    encoded = json.dumps({'rubric': rubric, 'dimensions': dimensions}, ensure_ascii=False)
    specification(encoded)
    return encoded
