"""Frozen benchmark extensions outside the unchanged official Git submodule.

Only the registered differences are materialized. Every other scorer file is a
read-only reference to the pinned checkout. The complete resulting package is
hashed against the reviewed source inventory before any scorer subprocess.
"""
import copy
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tempfile

from eager4d.backbone.tool.common import ROOT, RECONSTRUCTION, ProtocolError, read_json, sha, write_json

REGISTRY = Path(__file__).with_name('SCORING_SOURCES.json')


def inventory(root):
    return {str(p.relative_to(root)): sha(p) for p in sorted(Path(root).rglob('*'))
            if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'}


def rendered_files():
    registry = read_json(REGISTRY)
    if sha(Path(__file__).with_name('scoring.py')) != registry['local_runner_sha256']:
        raise ProtocolError('Registered scoring lifecycle changed')
    base = RECONSTRUCTION / 'scorer'
    extensions = {r['path']: r for r in registry['extensions']}
    expected = registry['source_inventory']
    if set(inventory(base)) - set(expected):
        raise ProtocolError('Source scorer removed an unreviewed official file')
    rendered = {}
    import hashlib
    for name, wanted in expected.items():
        path = PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts:
            raise ProtocolError('Scorer registry path escapes the package')
        original = base / name
        row = extensions.get(name)
        if row:
            if row['base_sha256'] is None:
                if original.exists():
                    raise ProtocolError('New scorer extension collides with official source')
                text = row['content']
            else:
                if sha(original) != row['base_sha256']:
                    raise ProtocolError('Scorer extension base changed: ' + name)
                text = original.read_text()
                for change in row['replacements']:
                    if not change['old'] or text.count(change['old']) != 1:
                        raise ProtocolError('Ambiguous scorer extension anchor: ' + name)
                    text = text.replace(change['old'], change['new'], 1)
            data = text.encode()
            if name.endswith('.py'):
                compile(text, name, 'exec')
            rendered[name] = data
        else:
            data = original.read_bytes()
        if hashlib.sha256(data).hexdigest() != wanted:
            raise ProtocolError('Scorer package differs from reviewed source: ' + name)
    return registry, rendered


def materialize(out):
    import fcntl
    out = Path(out).resolve()
    if not out.is_relative_to(ROOT):
        raise ProtocolError('Scorer view must remain in the owner workspace')
    registry, rendered = rendered_files()
    runtime = out / 'runtime'
    runtime.mkdir(parents=True, exist_ok=True)
    view = runtime / 'source_scorer'
    receipt = runtime / 'scorer_overlay.json'
    with (runtime / 'source_scorer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if view.exists():
            if (not receipt.is_file() or read_json(receipt)['registry_sha256'] != sha(REGISTRY)
                    or inventory(view / 'scorer') != registry['source_inventory']):
                raise ProtocolError('Frozen scorer view changed; refuse repair or fallback')
            return view
        temporary = Path(tempfile.mkdtemp(prefix='.source_scorer-', dir=runtime))
        try:
            for name in registry['source_inventory']:
                target = temporary / 'scorer' / name
                target.parent.mkdir(parents=True, exist_ok=True)
                if name in rendered:
                    target.write_bytes(rendered[name])
                else:
                    target.symlink_to(RECONSTRUCTION / 'scorer' / name)
            if inventory(temporary / 'scorer') != registry['source_inventory']:
                raise ProtocolError('Materialized scorer inventory does not match source')
            temporary.rename(view)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
        write_json(receipt, dict(protocol=registry['schema'], registry_sha256=sha(REGISTRY),
            scorer_hashes=registry['source_inventory'], source_scorer_package_identical=True,
            official_git_submodule_modified=False))
    return view


def scorer_environment(out, environment):
    env = dict(environment)
    view = materialize(out)
    roots = [str(view), str(RECONSTRUCTION), str(ROOT)]
    roots.extend(p for p in env.get('PYTHONPATH', '').split(os.pathsep) if p and p not in roots)
    env['PYTHONPATH'] = os.pathsep.join(roots)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    return env


def activate(out):
    view = materialize(out)
    loaded = sys.modules.get('scorer')
    if loaded and Path(loaded.__file__).absolute().parent != view / 'scorer':
        raise ProtocolError('A different scorer package was already imported')
    sys.path.insert(0, str(view))
    return view


def align_contract(contract):
    """Create a new audited contract; never update any existing run's contract."""
    registry, _ = rendered_files()
    result = copy.deepcopy(contract)
    # Verify against the pinned release inventory without accessing a private run.
    result.update(scoring_protocol=registry['schema'], scorer_registry_sha256=sha(REGISTRY),
        scorer_source_hashes=registry['source_inventory'], scorer_implementation_aligned=True,
        scoring_difference='Complete source scorer package reproduced by registered external '
            'extensions; source annotation/scoring lifecycle uses reviewed path adapters. '
            'Official Git submodule and Checker remain unchanged; backend/runtime identity is separate.')
    return result


def verify_contract(contract):
    registry, _ = rendered_files()
    if (contract.get('scoring_protocol') != registry['schema']
            or contract.get('scorer_registry_sha256') != sha(REGISTRY)
            or contract.get('scorer_source_hashes') != registry['source_inventory']):
        raise ProtocolError('Require a fresh source-aligned scoring contract')
