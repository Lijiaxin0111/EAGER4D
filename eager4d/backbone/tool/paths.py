"""Resolve one experiment's files; generated state always belongs to its run."""
from pathlib import Path

from .common import PILOTS, ProtocolError, identifier


def run_path(value):
    """Resolve a run name below pilots, or accept an explicitly supplied path."""
    path = Path(value).expanduser()
    if not path.is_absolute() and len(path.parts) == 1:
        path = PILOTS / identifier(str(path))
    return path.resolve()


def baseline_path(value):
    """Bare baseline names live under pilots/baseline; explicit paths stay explicit."""
    path = Path(value).expanduser()
    if not path.is_absolute() and len(path.parts) == 1:
        name = identifier(str(path))
        path = PILOTS / 'baseline' / name
        legacy = PILOTS / name
        if not path.exists() and legacy.exists():
            path = legacy
    return path.resolve()


def submission_index(run):
    root = Path(run)
    index = root / 'rsi_index.jsonl'
    return index if index.exists() else root / 'runs_index.jsonl'


def scores_path(run):
    """Historical results remain readable; new runs use scores/."""
    root = Path(run)
    if not (root / 'scores').exists() and (root / 'results/summary.json').is_file():
        return root / 'results'
    return root / 'scores'


def require_fresh(path):
    path = Path(path)
    if path.exists():
        raise ProtocolError(f'Output already exists: {path}; choose a new run')
    return path
