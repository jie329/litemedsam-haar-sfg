"""Per-image binary metrics on the 256x256 evaluation grid."""
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def _surface(mask):
    # One pixel wide inner boundary, 4-neighbours, exterior is background.
    return mask & ~binary_erosion(mask, border_value=0)


def binary_metrics(pred, gt, tolerance=2.0):
    """Return Dice, IoU, symmetric HD95 (px) and boundary-pixel NSD."""
    p, g = np.asarray(pred, dtype=bool), np.asarray(gt, dtype=bool)
    if p.shape != g.shape or p.ndim != 2 or p.size == 0 or tolerance < 0:
        raise ValueError("Expected two equally sized nonempty 2D grids and tolerance >= 0")
    pc, gc = int(p.sum()), int(g.sum())
    if pc + gc == 0:
        return dict(dice=1.0, iou=1.0, hd95=0.0, nsd=1.0)
    if not pc or not gc:
        # No finite true surface distance exists. Use a declared, finite worst-case penalty.
        return dict(dice=0.0, iou=0.0, hd95=float(np.hypot(*p.shape)), nsd=0.0)
    overlap = int((p & g).sum())
    ps, gs = _surface(p), _surface(g)
    pg = distance_transform_edt(~gs)[ps]
    gp = distance_transform_edt(~ps)[gs]
    hd95 = max(np.percentile(pg, 95), np.percentile(gp, 95))
    nsd = (np.count_nonzero(pg <= tolerance) + np.count_nonzero(gp <= tolerance)) / (pg.size + gp.size)
    return dict(dice=2 * overlap / (pc + gc), iou=overlap / (pc + gc - overlap),
                hd95=float(hd95), nsd=float(nsd))


def mean_metrics(rows):
    if not rows:
        raise ValueError("Empty evaluation set")
    return {key: float(np.mean([r[key] for r in rows])) for key in ("dice", "iou", "hd95", "nsd")}
