"""Verify both pinned sources before paying for a reconstruction or policy search."""
from pathlib import Path
import subprocess

from eager4d.backbone.tool.common import ROOT, ProtocolError

PINS = {'third_party/4DCodeBench': '6c466be34107d7f388f30f97bf059b68ba1a21b0',
        'third_party/dream-rsi': '8ec35bd2538220517ce1bfca4282db21b8c518db'}


def verify_upstreams(source=None):
    for name, revision in PINS.items():
        path = ROOT / name
        if not (path / '.git').exists():
            raise ProtocolError('Initialize pinned sources with git submodule update --init --recursive')
        head = subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()
        if head != revision:
            raise ProtocolError('Unexpected upstream revision: ' + name)
        dirty = subprocess.check_output(['git', '-C', str(path), 'status', '--porcelain',
                                         '--untracked-files=no'], text=True)
        if dirty:
            raise ProtocolError('Tracked upstream source changed: ' + name)
    if source is not None and Path(source).resolve() != (ROOT / 'third_party/dream-rsi').resolve():
        raise ProtocolError('This method requires its pinned third_party/dream-rsi checkout')
