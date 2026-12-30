"""Turn reviewed online-data events into native, run-local video cases."""
import csv
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re
import subprocess

from eager4d.backbone.tool.common import ProtocolError, sha, write_json


def select_events(metadata, event_ids=None):
    metadata = Path(metadata).resolve()
    with metadata.open(newline='', encoding='utf-8-sig') as handle:
        rows = list(csv.DictReader(handle))
    requested = list(dict.fromkeys(event_ids or []))
    if requested:
        by_id = {row.get('event_id'): row for row in rows}
        if len(by_id) != len(rows):
            raise ProtocolError('Metadata event IDs must be unique')
        if any(key not in by_id for key in requested):
            raise ProtocolError('Requested event is absent from metadata')
        rows = [by_id[key] for key in requested]
    else:
        rows = [row for row in rows if row.get('annotation_status') == 'verified'][:1]
    if not rows:
        raise ProtocolError('No reviewed online event was selected')
    selected = []
    for row in rows:
        identifier = row.get('event_id', '')
        if not re.fullmatch(r'[A-Za-z0-9_-]+', identifier):
            raise ProtocolError('Invalid event ID in metadata')
        if row.get('annotation_status') != 'verified':
            raise ProtocolError('Only verified events can enter this baseline')
        relative = row.get('clip_path') or row.get('local_path')
        if not relative:
            raise ProtocolError('Event has no local clip path')
        source = (metadata.parent / relative).resolve()
        if not source.is_relative_to(metadata.parent) or not source.is_file():
            raise ProtocolError('Event clip is missing or outside the dataset')
        try:
            start, end, offset = (Decimal(row[key]) for key in
                                 ('event_start_sec', 'event_end_sec', 'clip_time_offset_sec'))
        except (KeyError, InvalidOperation, TypeError) as exc:
            raise ProtocolError('Event timestamps must be numeric') from exc
        if not all(value.is_finite() for value in (start, end, offset)) or not (0 <= offset <= start < end):
            raise ProtocolError('Invalid event interval or clip offset')
        selected.append({'case': 'real/online_' + identifier, 'row': row, 'source': source,
                         'start': start - offset, 'end': end - offset})
    return selected


def video_info(path, ffprobe):
    result = subprocess.run([str(ffprobe), '-v', 'error', '-select_streams', 'v:0',
                             '-count_frames', '-show_entries',
                             'stream=width,height,avg_frame_rate,nb_read_frames,duration:format=duration',
                             '-of', 'json', str(path)], capture_output=True, text=True, check=True)
    payload = json.loads(result.stdout)
    stream = payload['streams'][0]
    rate = stream['avg_frame_rate'].split('/')
    fps = float(rate[0]) / float(rate[1])
    duration = float(stream.get('duration') or payload['format']['duration'])
    frames = int(stream['nb_read_frames'])
    if fps <= 0 or duration <= 0 or frames < 1:
        raise ProtocolError('Event video has no usable frames')
    return {'frames': frames, 'fps': fps, 'duration_sec': duration,
            'width': int(stream['width']), 'height': int(stream['height'])}


def prepare_events(metadata, selected, out, *, ffmpeg, ffprobe):
    out = Path(out)
    cases = out / 'input/cases'
    records = []
    for event in selected:
        source = event['source']
        info = video_info(source, ffprobe)
        start, end = event['start'], event['end']
        if float(end) > info['duration_sec'] + 1 / info['fps'] or float(start) >= info['duration_sec']:
            raise ProtocolError('Event interval exceeds the delivered clip')
        target = cases / event['case'] / 'reference.mp4'
        target.parent.mkdir(parents=True, exist_ok=False)
        argv = [str(ffmpeg), '-nostdin', '-hide_banner', '-loglevel', 'error', '-n',
                '-i', str(source), '-map', '0:v:0', '-vf',
                f'trim=start={start}:end={end},setpts=PTS-STARTPTS',
                '-an', '-map_metadata', '-1', '-c:v', 'libx264', '-crf', '18',
                '-preset', 'fast', '-threads', '2', '-pix_fmt', 'yuv420p',
                '-fps_mode', 'passthrough', str(target)]
        subprocess.run(argv, capture_output=True, text=True, check=True)
        records.append({'case': event['case'], 'metadata': event['row'],
                        'source_clip': str(source), 'source_clip_sha256': sha(source),
                        'event_start_in_clip_sec': str(start), 'event_end_in_clip_sec': str(end),
                        'input_sha256': sha(target), 'input_video': str(target),
                        'video': video_info(target, ffprobe), 'ffmpeg_argv': argv})
    snapshot = out / 'dataset/metadata.csv'
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    snapshot.write_bytes(Path(metadata).read_bytes())
    write_json(out / 'dataset/events.json', {'selection': 'event_start_sec:event_end_sec',
               'source_metadata': str(Path(metadata).resolve()), 'metadata_sha256': sha(snapshot),
               'events': records})
    return cases


def prepare_annotation(directory, out, *, ffprobe):
    """Freeze exactly the reviewed video, labels and per-object masks; never re-trim."""
    import shutil
    import numpy as np
    directory, out = Path(directory).resolve(), Path(out)
    document = json.loads((directory / 'annotation.json').read_text())
    exported = json.loads((directory / 'export/provenance.json').read_text())
    if document != exported:
        raise ProtocolError('Annotations changed since export; export the reviewed version again')
    video = Path(document['video'])
    info = video_info(video, ffprobe)
    expected = (document['frames'], document['height'], document['width'])
    if (info['frames'], info['height'], info['width']) != expected:
        raise ProtocolError('Annotation and source video dimensions differ')
    if sorted(document['reviewed_frames']) != list(range(info['frames'])):
        from eager4d.paper.inputs import validate_partial_review
        validate_partial_review(directory)
    identifier = document['metadata'].get('event_id') or document['id']
    if not re.fullmatch(r'[A-Za-z0-9_-]+', identifier):
        raise ProtocolError('Invalid annotation event ID')
    case = 'real/online_' + identifier
    target = out / 'input/cases' / case / 'reference.mp4'
    target.parent.mkdir(parents=True)
    shutil.copy2(video, target)
    snapshot = out / 'dataset/annotation'
    snapshot.mkdir(parents=True)
    for name in ('annotation.json',):
        shutil.copy2(directory / name, snapshot / name)
    shutil.copytree(directory / 'export', snapshot / 'export')
    shutil.copytree(directory / 'masks', snapshot / 'masks')
    qa = json.loads((snapshot / 'export/qa.json').read_text())
    if len(qa['pts']) != info['frames'] or qa['pts'] != document['pts']:
        raise ProtocolError('QA frame timestamps differ from annotation')
    for question in qa['questions']:
        if question['answer'] not in ('Yes', 'No') or not question.get('reviewed'):
            raise ProtocolError('QA export contains an unreviewed question')
    # Reference labels stay outside input/cases, the only input passed to the agent.
    mask_path = snapshot / 'export/dynamic_mask.npz'
    with np.load(mask_path, allow_pickle=False) as archive:
        mask = archive['mask']
        if mask.shape != expected or mask.dtype != np.uint8 or not np.all((mask == 0) | (mask == 1)):
            raise ProtocolError('Invalid exported dynamic mask')
    record = {'selection': 'hash-verified-export', 'full_frame_review': sorted(document['reviewed_frames']) == list(range(info['frames'])), 'case': case,
              'source_directory': str(directory), 'video': info, 'video_sha256': sha(target),
              'revision': document['revision'], 'annotation_sha256': sha(snapshot / 'annotation.json'),
              'qa_sha256': sha(snapshot / 'export/qa.json'), 'dynamic_mask_sha256': sha(mask_path),
              'entities': document['entities'], 'questions': len(qa['questions']),
              'mask_scope': 'native dynamic union; missing reference objects can penalize additional predicted objects'}
    write_json(out / 'dataset/annotation_manifest.json', record)
    return out / 'input/cases', case
