from pathlib import Path
import sys
from eager4d.backbone.tool.common import ROOT, ProtocolError

SOURCE = ROOT / "third_party/dream-rsi"


def activate_engine():
    loaded = sys.modules.get('dream_rsi')
    if loaded is not None and not Path(loaded.__file__).resolve().is_relative_to(SOURCE.resolve()):
        raise ProtocolError('Another Dream-RSI installation is already loaded')
    sys.path[:] = [str(SOURCE), *[item for item in sys.path if item != str(SOURCE)]]
