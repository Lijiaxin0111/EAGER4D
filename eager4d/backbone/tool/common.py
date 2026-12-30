from __future__ import annotations
import csv
import hashlib
import json
import math
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BENCH = ROOT / 'eager4d/backbone'
PILOTS = BENCH / 'pilots'
ADAPTER = BENCH / 'reconstruction'
# The official source remains a pinned Git submodule; never vendor or edit it.
RECONSTRUCTION = ROOT / 'third_party/4DCodeBench'
ASSET_DIRS = ('prompts', 'skills', 'tools', 'algorithms', 'memory')


class ProtocolError(ValueError):
    pass


def read_json(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def tree_hashes(root):
    return {str(p.relative_to(root)): sha(p) for p in sorted(Path(root).rglob('*'))
            if p.is_file() and not any(x in {'.git', '__pycache__'} for x in p.parts)
            and p.suffix != '.pyc'}


class IsolationBlocked(ProtocolError):
    pass

def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)

def jsonl(path):
    p = Path(path)
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []

def append_jsonl(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        f.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')

def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,119}', value) or value in {'.', '..'}:
        raise ProtocolError('Invalid identifier')
    return value

def case_identifier(value):
    parts = value.split('/')
    if len(parts) != 2 or parts[0] not in {'real', 'synthetic'}:
        raise ProtocolError('Expected kind/case')
    identifier(parts[1])
    return value

def contained(base, path):
    base = Path(base).resolve(); path = Path(path)
    resolved = path.resolve()
    if not resolved.is_relative_to(base):
        raise ProtocolError('Path escapes its allowed root')
    return resolved

def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

def write_csv(path, rows, fields=None):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or sorted({k for r in rows for k in r})
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, sort_keys=True) if isinstance(v, (dict, list, tuple)) else v for k, v in row.items()})

def config(path=None):
    # JSON is a YAML 1.2 subset; avoid adding a dependency to the trusted offline tools.
    c = read_json(path or BENCH / 'configs/rsi.json')
    b = c['budget']
    if b['axis'] not in {'blender_calls', 'tokens'} or not finite(b['limit']) or b['limit'] <= 0:
        raise ProtocolError('Budget requires positive Blender/token limit')
    for k in ('tokens', 'wall_seconds', 'blender_calls'):
        if not finite(b[k]) or b[k] <= 0:
            raise ProtocolError('Every budget must be positive')
    if b['limit']>b[b['axis']]: raise ProtocolError('Curve horizon exceeds the enforced axis cap')
    if c['bootstrap_samples']<100 or c['validation_query_limit']<1: raise ProtocolError('Invalid bootstrap/query limits')
    if c['max_refinements'] < 0 or c['trials'] < 1 or not 0 <= c['threshold'] <= 1:
        raise ProtocolError('Invalid rounds, trials or threshold')
    return c
