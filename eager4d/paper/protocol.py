"""Ordered evolution and frozen evaluation on disjoint source groups."""
from pathlib import Path

from eager4d.backbone.tool.common import ProtocolError

TRAIN_SIZE = 22
TEST_SIZE = 40
VERSIONS = tuple(f'A{i}' for i in range(TRAIN_SIZE + 1))
CHECKPOINTS = ('A0', 'A7', 'A15', 'A22')
TRAIN_CANDIDATES = 3
TEST_CANDIDATES = 1
RECONSTRUCTIONS_PER_CANDIDATE = 3


def search_budget(train_candidates, *, test):
    """Derive the search grid and reconstruction limits for one video."""
    if type(train_candidates) is not int or train_candidates < 1:
        raise ProtocolError('train_candidates must be a positive integer')
    count = TEST_CANDIDATES if test else train_candidates
    refine = 1
    levels = refine + 1
    return dict(candidate_budget=count, width=max(2, (count + levels - 1) // levels), refine=refine,
                max_completed_reconstructions_per_candidate=RECONSTRUCTIONS_PER_CANDIDATE,
                max_completed_reconstructions_per_video=count * RECONSTRUCTIONS_PER_CANDIDATE)


def workspace_key(task):
    """A recovery may choose fresh paths without changing the event identity."""
    key = task.get('execution_key', task['id'])
    if not isinstance(key, str) or not key or key in {'.', '..'} or Path(key).name != key:
        raise ProtocolError('Execution key must be one directory name')
    return key


def validate_split(rows, *, training_only=False, test_only=False):
    """Require ordered training tasks and source-disjoint held-out videos."""
    if test_only:
        if training_only or not rows or any(r['split'] != 'test' for r in rows):
            raise ProtocolError('Frozen evaluation requires only held-out tasks')
    elif not any(r['split'] == 'train' for r in rows) or (not training_only and not any(r['split'] == 'test' for r in rows)):
        raise ProtocolError('RSI needs at least one ordered training task and one held-out test task')
    if training_only and any(r['split'] != 'train' for r in rows):
        raise ProtocolError('Training-only runs must not contain test tasks')
    groups, hashes, ids = {}, {}, set()
    for row in rows:
        workspace_key(row)
        if 'execution_key' in row:
            workspace_key({'id': row['id']})
        if row['split'] not in {'train', 'test'} or not row.get('source_group'):
            raise ProtocolError('Each video needs train/test and a verified original source_group')
        if row['id'] in ids:
            raise ProtocolError('Duplicate event ID')
        ids.add(row['id'])
        for key, seen in [('source_group', groups), ('video_sha256', hashes)]:
            value = row[key]
            if value in seen and seen[value] != row['split']:
                raise ProtocolError('Source video crosses train/test: ' + value)
            seen[value] = row['split']
