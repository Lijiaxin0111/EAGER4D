"""Frame-aligned RGB PSNR and SSIM against the source reference video.

The video gate guarantees equal dimensions, frame count, and frame rate. FFmpeg
converts both streams to planar RGB (`gbrp`) and computes metrics without spatial
alignment, resizing, or temporal remapping. PSNR is reported as both the mean of
per-frame values and the value from the global mean frame MSE; SSIM is the mean
of FFmpeg's per-frame RGB `All` values. Exact matches are capped at 100 dB so
the JSON reward remains finite.
"""

from __future__ import annotations

import math
import re
import subprocess
import tempfile
from pathlib import Path


_NUMBER = r"(?:[0-9.eE+\-]+|inf|-inf|nan)"
_PSNR = re.compile(rf"mse_avg:({_NUMBER}).*?psnr_avg:({_NUMBER})", re.IGNORECASE)
_SSIM = re.compile(rf"All:({_NUMBER})", re.IGNORECASE)
_PSNR_CAP_DB = 100.0


def _run(reference: Path, rendered: Path, filter_name: str, stats: Path) -> None:
    options = f'stats_file={stats}:shortest=1'
    if filter_name == 'psnr':
        options += ':stats_version=2'
    graph = (f"[0:v]format=gbrp[ref];[1:v]format=gbrp[render];"
             f"[ref][render]{filter_name}={options}")
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-threads", "1",
         "-i", str(reference), "-i", str(rendered), "-filter_complex", graph,
         "-an", "-fps_mode", "passthrough", "-f", "null", "-"],
        capture_output=True, text=True, timeout=3600,
    )
    if result.returncode:
        raise RuntimeError(f"FFmpeg {filter_name} failed: {result.stderr[-2000:]}")


def video_similarity(reference: str | Path, rendered: str | Path) -> dict:
    """Compute frame-aligned RGB PSNR and SSIM for two gated videos."""
    reference, rendered = Path(reference), Path(rendered)
    with tempfile.TemporaryDirectory(prefix="omnirsi-video-metrics-") as folder:
        root = Path(folder)
        psnr_path, ssim_path = root / "psnr.log", root / "ssim.log"
        _run(reference, rendered, "psnr", psnr_path)
        _run(reference, rendered, "ssim", ssim_path)
        psnr_rows = [(float(mse), float(psnr)) for mse, psnr in
                     _PSNR.findall(psnr_path.read_text(errors="replace"))]
        ssim_rows = [float(value) for value in
                     _SSIM.findall(ssim_path.read_text(errors="replace"))]

    if not psnr_rows or len(psnr_rows) != len(ssim_rows):
        raise ValueError(f"FFmpeg returned mismatched metric frames: PSNR={len(psnr_rows)}, "
                         f"SSIM={len(ssim_rows)}")
    if any(not math.isfinite(mse) or not math.isfinite(ssim) for (mse, _), ssim
           in zip(psnr_rows, ssim_rows, strict=True)):
        raise ValueError("FFmpeg returned non-finite MSE or SSIM")
    mean_mse = sum(mse for mse, _ in psnr_rows) / len(psnr_rows)
    global_psnr = _PSNR_CAP_DB if mean_mse <= 0 else min(
        _PSNR_CAP_DB, 10.0 * math.log10((255.0 ** 2) / mean_mse))
    return {
        "psnr_rgb_db_mean": float(sum(min(_PSNR_CAP_DB, psnr) for _, psnr in psnr_rows)
                                   / len(psnr_rows)),
        "psnr_rgb_db_global_mse": float(global_psnr),
        "ssim_rgb_mean": float(sum(ssim_rows) / len(ssim_rows)),
        "video_similarity_frames": len(psnr_rows),
    }


__all__ = ["video_similarity"]


if __name__ == '__main__':
    import argparse
    from scorer.gate import video_gate
    from eager4d.backbone.tool.common import write_json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', required=True, type=Path)
    parser.add_argument('--rendered', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    _, gate = video_gate(args.rendered, args.reference)
    if not gate['ok']:
        raise ValueError('Official video gate rejected supplemental comparison: ' + repr(gate))
    write_json(args.out, {'status': 'COMPLETE', 'protocol': 'external-rgb-psnr-ssim-v1',
                         'readings': video_similarity(args.reference, args.rendered)})
