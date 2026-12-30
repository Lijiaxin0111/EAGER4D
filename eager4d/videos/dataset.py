"""Index local MP4s or reviewed exports without inventing annotation files."""
from pathlib import Path
import math
import re

from eager4d.paper.protocol import validate_split
from eager4d.backbone.bridge.baseline import scoring_input_hash
from eager4d.backbone.tool.common import ProtocolError, identifier, read_json, sha

RAW = 'personal-reference-v1'
REVIEWED = 'personal-reviewed-v1'


def references(directory):
    directory = Path(directory).resolve()
    paths = sorted((p for p in directory.iterdir() if p.suffix.lower() == '.mp4'),
                   key=lambda p: (p.name.casefold(), p.name))
    if not paths:
        raise ProtocolError('No MP4 files in the supplied directory')
    result, seen = [], set()
    for path in paths:
        if path.is_symlink() or not path.is_file() or not path.stat().st_size:
            raise ProtocolError('Expected a nonempty local MP4 file')
        fingerprint = sha(path)
        if fingerprint in seen:
            raise ProtocolError('Duplicate video bytes within split')
        seen.add(fingerprint)
        result.append((path, fingerprint))
    return result


def inspect(directory):
    """Portable decode check only. Worker preparation uses the original FFprobe."""
    import cv2
    rows = []
    for path, fingerprint in references(directory):
        cap = cv2.VideoCapture(str(path))
        try:
            count = 0
            while True:
                ok, _ = cap.read()
                if not ok:
                    break
                count += 1
            if not count or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != count:
                raise ProtocolError('Cannot decode every frame of ' + path.name)
            rows.append(dict(file=path.name, frames=count, sha256=fingerprint))
        finally:
            cap.release()
    return dict(status='DECODED', videos=rows, paid_model_calls=0)


def _exports(directory):
    events = set()
    for case in sorted(directory.iterdir(), key=lambda p: (p.name.casefold(), p.name)):
        if not case.is_dir() or case.name.startswith('.'):
            continue
        doc = read_json(case / 'annotation.json')
        if doc != read_json(case / 'export/provenance.json'):
            raise ProtocolError('Reviewed export provenance mismatch')
        key = identifier(doc['id'])
        event = identifier(doc['metadata']['event_id'])
        video = identifier(doc['metadata']['video_id'])
        if event in events or not all(re.fullmatch(r'[A-Za-z0-9_-]+', value)
                                      for value in (key, event, video)):
            raise ProtocolError('Use unique portable case, event and video IDs')
        events.add(event)
        frames = doc['frames']
        if type(frames) is not int or frames < 1 or sorted(doc['reviewed_frames']) != list(range(frames)):
            raise ProtocolError('Personal exports require full frame review')
        if not (case / 'masks').is_dir() or not (case / 'export/dynamic_mask.npz').is_file():
            raise ProtocolError('Reviewed input requires exported masks')
        qa = read_json(case / 'export/qa.json')
        pts = qa['pts']
        if (pts != doc['pts'] or len(pts) != frames
                or any(type(t) not in (int, float) or not math.isfinite(t) for t in pts)
                or any(a >= b for a, b in zip(pts, pts[1:]))):
            raise ProtocolError('Expected matching, increasing frame timestamps')
        questions = qa['questions']
        for q in questions:
            if (type(q['start']) is not int or type(q['end']) is not int
                    or not 0 <= q['start'] <= q['end'] < frames
                    or not isinstance(q['text'], str) or not q['text'].strip()
                    or q.get('reviewed') is not True or q['answer'] not in ('Yes', 'No')):
                raise ProtocolError('Expected a reviewed Yes/No question with a valid frame window')
        ids = {identifier(q['id']) for q in questions}
        if len(ids) != len(questions) or not questions:
            raise ProtocolError('Reviewed input requires unique question IDs')
        yield dict(id=key, video_id=video,
                   annotation=str(case), video_sha256=sha(case / 'reference.mp4'),
                   scoring_input_sha256=scoring_input_hash(case))


def index(directory, split, kind):
    directory = Path(directory).resolve()
    if kind == RAW:
        rows = []
        for path, fingerprint in references(directory):
            key = 'clip_' + fingerprint[:20]
            rows.append(dict(id=key, video_id=key, annotation=str(path), video_sha256=fingerprint,
                             scoring_input_sha256=None, reference_only=True))
    elif kind == REVIEWED:
        rows = list(_exports(directory))
    else:
        raise ProtocolError('Unknown personal video format')
    if not rows:
        raise ProtocolError('No video cases found')
    # Users can declare shared sources for different cuts of the same recording.
    mapping = directory / 'sources.json'
    groups = read_json(mapping) if mapping.exists() else {}
    names = [Path(t['annotation']).name for t in rows]
    if mapping.exists() and (not isinstance(groups, dict) or set(groups) != set(names)):
        raise ProtocolError('sources.json must map every input name to its original source')
    for row, name in zip(rows, names):
        row.update(split=split, source_group=identifier(groups.get(name, row['video_id'])),
                   evaluation_group='personal')
    validate(rows, split, kind)
    return rows


def validate(rows, split, kind, prior=()):
    if kind not in (RAW, REVIEWED) or not rows or any(
            r['split'] != split or r.get('reference_only', False) != (kind == RAW) for r in rows):
        raise ProtocolError('Wrong personal input type or split')
    for field in ('id', 'video_id', 'video_sha256'):
        values = [r[field] for r in [*prior, *rows]]
        if len(set(values)) != len(values):
            raise ProtocolError('Repeated case or Train/Test overlap in ' + field)
    validate_split([*prior, *rows], training_only=split == 'train',
                   test_only=split == 'test' and not prior)
