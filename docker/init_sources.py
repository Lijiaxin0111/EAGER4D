"""Restore the two public Gitlinks in an empty image, without copying host Git state."""
from pathlib import Path
import subprocess

from eager4d.backbone.reconstruction.upstream import PINS, verify_upstreams


def git(*args):
    subprocess.run(['git', *args], check=True)


def main():
    if Path('.git').exists() or Path('third_party').exists():
        raise SystemExit('Only run during a clean image build')
    git('init', '--quiet')
    git('add', '.gitmodules')
    for path, revision in PINS.items():
        git('update-index', '--add', '--cacheinfo', f'160000,{revision},{path}')
    git('submodule', 'update', '--init', '--depth', '1', '--jobs', '2')
    verify_upstreams()


if __name__ == '__main__':
    main()
