"""Exercise the GPU and task isolation without invoking a model or reading datasets."""
import os
from pathlib import Path
import subprocess
import tempfile
import tomllib

from eager4d.backbone.tool.common import ROOT, RECONSTRUCTION
from eager4d.evolution.access import wrap
from eager4d.manifest import verify


def main():
    if os.getuid() == 0:
        raise SystemExit('Run this check as the non-root worker user.')
    verify()
    tools = tomllib.loads((ROOT / 'configs/example.toml').read_text())
    python = tools['python']
    # Keep the same pinned smoke test as the simulation image, including Cycles.
    subprocess.run([python, str(RECONSTRUCTION / 'harness/base/verify_gpu.py')], check=True)
    cuda = ('import torch; print(torch.cuda.get_device_name(0)); '
            'print(torch.ones(1, device="cuda").item())')
    subprocess.run([tools['scorer_python'], '-c', cuda], check=True)
    with tempfile.TemporaryDirectory(dir=ROOT / 'runs') as folder:
        root = Path(folder)
        paths = {key: root / key for key in ('workspace', 'task', 'home', 'public')}
        for directory in paths.values():
            directory.mkdir()
        video = root / 'reference.mp4'
        video.touch()  # Placeholder for a filesystem permission check only.
        command = wrap([python, '-c', cuda], **paths, video=video, python=python, blender=tools['blender'])
        try:
            subprocess.run(command, check=True, timeout=120)
        except subprocess.CalledProcessError as exc:
            raise SystemExit('Sandbox check failed. Check Bubblewrap, user namespaces, Landlock '
                             'and the host container policy before running training.') from exc
    print('GPU and sandbox checks passed. No model calls or benchmark measurements.')


if __name__ == '__main__':
    main()
