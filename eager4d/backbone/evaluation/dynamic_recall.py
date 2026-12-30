"""Supplementary recall from original IoU raster masks; official scores stay intact."""
import numpy as np


def from_reading(reading):
    arrays = reading['arrays']['dynamic']
    shape = tuple(int(v) for v in arrays['shape'])
    width = shape[2]
    masks = {name: np.unpackbits(arrays[name], axis=-1)[..., :width].astype(bool)
             for name in ('gt', 'pred', 'band')}
    truth = masks['gt'] & ~masks['band']
    pred = masks['pred'] & ~masks['band']
    positives = np.count_nonzero(truth, axis=(1, 2))
    hits = np.count_nonzero(truth & pred, axis=(1, 2))
    valid = positives > 0
    return float(np.mean(hits[valid] / positives[valid])) if np.any(valid) else None
