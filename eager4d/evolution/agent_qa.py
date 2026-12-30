"""Retrospective reference-video QA using isolated copies of reconstruction sessions.

This measures the agent's retained understanding, separately from Video QA.
Human answers remain evaluator-side; no extra images or file tools are supplied.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import tomllib

from eager4d.backbone.tool.common import sha, write_json



def public_questions(qa):
    return [{'id': q['id'], 'question': q['text'],
             'start_seconds': qa['pts'][q['start']],
             'end_seconds': qa['pts'][q['end']]} for q in qa['questions']]


def parse_answers(text, questions):
    text = text.strip()
    if text.startswith('```'):
        text = text.split('\n', 1)[1].rsplit('```', 1)[0]
    rows = json.loads(text)['answers']
    expected = {q['id'] for q in questions}
    if len(rows) != len(expected) or {r['id'] for r in rows} != expected:
        raise ValueError('Agent must answer each question exactly once')
    if any(r['answer'] not in ('Yes', 'No', 'Missing', 'Unknown') for r in rows):
        raise ValueError('Invalid agent answer')
    return {r['id']: r for r in rows}


def query(task, timeout):
    child, native = Path(task['child']), Path(task['native'])
    output = native / 'agent_qa'
    output.mkdir(exist_ok=True)
    if (output / 'result.json').exists():
        previous = json.loads((output / 'result.json').read_text())
        if previous.get('status') == 'COMPLETE' and previous.get('session_sha256') == task['session_sha256'] and previous.get('qa_sha256') == task['qa_sha256']:
            return previous
    qa = json.loads((child / 'dataset/annotation/export/qa.json').read_text())
    questions = public_questions(qa)
    prompt = ('Reconstruction is complete. This is a retrospective comprehension test about '
              'the ORIGINAL REFERENCE VIDEO you observed, not whether your generated scene '
              'successfully reproduced it. Use only your existing conversation context. '
              'Do not call tools, read files, access annotations, reopen images, modify code, '
              'or rerender. If you cannot determine an answer, return Unknown. '
              'No ground-truth answers or correctness feedback will be provided. '
              'Return JSON only: {"answers":[{"id":"question id",'
              '"answer":"Yes|No|Missing|Unknown","evidence":"brief visible fact, not reasoning steps"}]}. '
              'Answer every question exactly once. Times are relative to the reference clip.\n' +
              json.dumps(questions, ensure_ascii=False))
    (output / 'prompt.txt').write_text(prompt)
    write_json(output / 'request_manifest.json', {**task, 'protocol': 'agent-reference-qa-retrospective-v1',
        'target': 'reference_video_understanding', 'history_mode': 'isolated_saved_session_copy',
        'reference_answers_sent': False, 'additional_images_sent': False, 'questions': questions})
    attempt = output / time.strftime('attempt-%Y%m%dT%H%M%SZ', time.gmtime())
    attempt.mkdir()
    home, source_home = attempt / 'codex_home', native / 'session/.codex'
    home.mkdir()
    for name in ('config.toml', 'models.json'):
        if (source_home / name).exists():
            shutil.copy2(source_home / name, home / name)
            (home / name).chmod(0o600)
    original = Path(task['session'])
    target = home / original.relative_to(source_home)
    target.parent.mkdir(parents=True)
    shutil.copy2(original, target)
    env = os.environ.copy()
    env.pop('OMNI4D_JUDGE_API_KEY', None)
    for key in ('CODEX_THREAD_ID', 'CODEX_PARENT_THREAD_ID', 'CODEX_API_KEY', 'OPENAI_API_KEY',
                'OPENAI_BASE_URL', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY',
                'http_proxy', 'https_proxy', 'all_proxy'):
        env.pop(key, None)
    env.update(CODEX_HOME=str(home), NO_PROXY='*', no_proxy='*')
    cfg = tomllib.loads((home / 'config.toml').read_text())
    provider = cfg['model_providers'][cfg['model_provider']]
    key_env = provider.get('env_key')
    if key_env and not env.get(key_env):
        raise ValueError('Missing agent credential environment variable')
    answer_file = attempt / 'answer.json'
    command = ['codex', 'exec', '--sandbox', 'read-only', '-c', 'approval_policy="never"',
               '-c', 'web_search="disabled"', '-c', 'model_reasoning_effort="low"',
               '--skip-git-repo-check', '--json', '-o', str(answer_file)]
    for feature in ('shell_tool', 'unified_exec', 'view_image', 'image_generation', 'plugins',
                    'remote_plugin', 'memories', 'external_agent_memory_import'):
        command += ['--disable', feature]
    command += ['resume', '--all', task['session_id'], '-']
    result = {**task, 'model': cfg.get('model'), 'api_base': provider.get('base_url'),
              'protocol': 'agent-reference-qa-retrospective-v1', 'output': str(output)}
    started = time.monotonic()
    try:
        with (attempt / 'events.jsonl').open('w') as stdout, (attempt / 'stderr.log').open('w') as stderr:
            process = subprocess.run(command, input=prompt, text=True, env=env,
                                     cwd=attempt, stdout=stdout, stderr=stderr, timeout=timeout)
        if process.returncode:
            raise RuntimeError(f'Agent resume failed with exit code {process.returncode}')
        # Reject answers from a follow-up that actually used tools.
        for line in (attempt / 'events.jsonl').read_text().splitlines():
            item = json.loads(line).get('item', {})
            if item.get('type') in ('command_execution', 'file_change', 'mcp_tool_call', 'web_search'):
                raise ValueError('Follow-up used a tool; cannot score as context-only Agent QA')
        answers = parse_answers(answer_file.read_text(), questions)
        scored = [{'id': q['id'], 'ground_truth': q['answer'],
                   'prediction': answers[q['id']]['answer'],
                   'evidence': answers[q['id']].get('evidence', '')} for q in qa['questions']]
        result.update(status='COMPLETE', questions=len(scored),
                      correct=sum(r['ground_truth'] == r['prediction'] for r in scored),
                      unknown=sum(r['prediction'] == 'Unknown' for r in scored), rows=scored)
        result['agent_qa_accuracy'] = result['correct'] / result['questions']
    except Exception as exc:
        result.update(status='FAILED', error_type=type(exc).__name__, error=str(exc))
    result['wall_seconds'] = time.monotonic() - started
    if sha(original) != task['session_sha256']:
        result.update(status='FAILED', error='Source reconstruction session changed during evaluation')
    write_json(output / 'result.json', result)
    print(task['credential_session'], task['video_id'], result['status'], result.get('agent_qa_accuracy'), flush=True)
    return result
