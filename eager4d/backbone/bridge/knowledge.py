from pathlib import Path
import json
import subprocess
from eager4d.backbone.tool.common import ProtocolError, finite



def video_duration(video, ffprobe='ffprobe'):
    result = subprocess.run([str(ffprobe), '-v', 'error', '-show_entries', 'format=duration',
                             '-of', 'json', str(video)], capture_output=True, text=True,
                            timeout=30, check=True)
    duration = float(json.loads(result.stdout)['format']['duration'])
    if not finite(duration) or duration <= 0:
        raise ProtocolError('Public reference duration unavailable')
    return duration


def public_images(out, tasks, settings):
    """Small public-reference contact sheets for the *Improver* visual factor."""
    binary = Path(settings['python']).parent
    images = []
    for task in tasks:
        dest = out / 'knowledge/visuals' / (task['id'] + '.jpg')
        if not dest.exists():
            duration = video_duration(task['video'], binary / 'ffprobe')
            dest.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([str(binary / 'ffmpeg'), '-v', 'error', '-i', task['video'],
                '-vf', f'fps={6 / duration},scale=320:-1,tile=3x2', '-frames:v', '1',
                '-y', str(dest)], capture_output=True, timeout=60, check=True)
        images.append((task['id'], dest))
    return images
