"""Load the paper cohort in the recorded order."""
from pathlib import Path

from eager4d.backbone.tool.common import ProtocolError, digest, read_json, sha, tree_hashes
from . import companion
from .protocol import TEST_SIZE, TRAIN_SIZE, validate_split

SPLITS = Path(__file__).resolve().parent / 'metadata/splits.json'
SPLITS_SHA256 = '1b69af8e285aa4b48116a6d820519c9e0589de6409acddee8478218a939bae9a'


def validate_splits(splits):
    train, test = splits['train'], splits['test']
    if (len(train), len(test)) != (TRAIN_SIZE, TEST_SIZE):
        raise ProtocolError('Expected 22 evolution and 40 held-out videos')
    validate_split(train + test)
    validate_split(train, training_only=True)
    validate_split(test, test_only=True)
    if len({t['video_id'] for t in train + test}) != len(train + test):
        raise ProtocolError('Repeated video identity')


def tasks(split):
    if split not in ('train', 'test'):
        raise ProtocolError('Expected train or test')
    if sha(SPLITS) != SPLITS_SHA256:
        raise ProtocolError('The registered benchmark manifest or task order changed')
    splits = read_json(SPLITS)
    validate_splits(splits)
    return splits[split]


def validate_export(directory, task):
    directory = Path(directory)
    doc = read_json(directory / 'annotation.json')
    if doc != read_json(directory / 'export/provenance.json'):
        raise ProtocolError('Mismatched export provenance for ' + task['id'])
    if doc['id'] != task['id'] or doc['metadata']['video_id'] != task['video_id']:
        raise ProtocolError('Mismatched case or video ID')
    # Drop deployment paths and delivery notes, retain all scoring fields.
    fields = {k: doc[k] for k in ('id', 'revision', 'frames', 'height', 'width',
                                   'fps', 'pts', 'reviewed_frames', 'entities')}
    fields.update(video_id=doc['metadata']['video_id'], event_id=doc['metadata'].get('event_id'))
    if digest(fields) != task['annotation_digest']:
        raise ProtocolError('Changed annotation for ' + task['id'])
    if not (directory / 'masks').is_dir() or digest(tree_hashes(directory / 'masks')) != task['mask_tree_digest']:
        raise ProtocolError('Changed object masks for ' + task['id'])
    if sha(directory / 'reference.mp4') != task['video_sha256']:
        raise ProtocolError('Changed reference for ' + task['id'])
    for name, expected in task['assets'].items():
        if sha(directory / name) != expected:
            raise ProtocolError('Changed asset for ' + task['id'] + '/' + name)
    return task['full_frame_review']


def validate_partial_review(directory):
    """Support only published-manifest matches, without synthesizing reviewed frames."""
    directory = Path(directory)
    row_id = read_json(directory / 'annotation.json')['id']
    matches = [t for split in ('train', 'test') for t in tasks(split) if t['id'] == row_id]
    if len(matches) != 1 or matches[0]['full_frame_review']:
        raise ProtocolError('Unrecognized partial frame review')
    validate_export(directory, matches[0])


def verified_exports(root, split: str, *, omni4d_root=None):
    """Use the benchmark loader for the requested split and check paper provenance."""
    data = Path(root).resolve()
    checkout = companion.resolve(omni4d_root)
    rows = companion.paper_split(checkout, split)
    cases = [dict(id=t['id'], video_id=t['video_id'], split=split, source_group=t['source_group'],
                  video=t['id'] + '/reference.mp4', annotation=t['id']) for t in rows]
    loaded = companion.invoke(checkout, data=str(data), paper_cases=cases)
    for task, case in zip(rows, loaded, strict=True):
        directory = (data / task['id']).resolve()
        if (any(case[k] != task[k] for k in ('id', 'video_id', 'split', 'source_group', 'video_sha256'))
                or Path(case['annotation']) != (directory / 'export').resolve()):
            raise ValueError('Benchmark inputs differ from the paper export for ' + task['id'])
        validate_export(directory, task)
        yield task, directory
