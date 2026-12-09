"""Numerical helpers for sea/land evaluation.

This module depends on NumPy and SciPy and can be unit-tested without
constructing an MMSegmentation runner.
"""

from typing import Dict, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt


def confusion_matrix(prediction: np.ndarray,
                     target: np.ndarray,
                     num_classes: int = 2,
                     ignore_index: int = 255) -> Tuple[np.ndarray, int]:
    """Return a target-row/prediction-column confusion matrix."""
    prediction = np.asarray(prediction, dtype=np.int64)
    target = np.asarray(target, dtype=np.int64)
    if prediction.shape != target.shape:
        raise ValueError(
            f'Prediction/target shape mismatch: {prediction.shape} vs '
            f'{target.shape}.')

    valid = target != ignore_index
    valid_prediction = prediction[valid]
    valid_target = target[valid]
    if valid_prediction.size and (
            valid_prediction.min() < 0
            or valid_prediction.max() >= num_classes):
        raise ValueError('Prediction contains a class outside [0, C).')
    if valid_target.size and (valid_target.min() < 0
                              or valid_target.max() >= num_classes):
        raise ValueError('Target contains a class outside [0, C) or ignore.')

    encoded = valid_target * num_classes + valid_prediction
    matrix = np.bincount(
        encoded, minlength=num_classes**2).reshape(num_classes, num_classes)
    return matrix.astype(np.int64, copy=False), int(valid.sum())


def _safe_macro(values: np.ndarray) -> float:
    defined = values[np.isfinite(values)]
    return float(defined.mean()) if defined.size else float('nan')


def metrics_from_confusion(matrix: np.ndarray) -> Dict[str, float]:
    """Compute Accuracy, mIoU, macro F1 and mPA as percentages.

    A class absent from both GT and prediction is undefined for IoU/F1 and is
    omitted from that sample/group's macro average.  A class absent from GT is
    likewise omitted from mPA.  This matches the usual NaN-safe segmentation
    convention while avoiding division by zero.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    true_positive = np.diag(matrix)
    gt_count = matrix.sum(axis=1)
    pred_count = matrix.sum(axis=0)
    total = matrix.sum()

    union = gt_count + pred_count - true_positive
    iou = np.divide(
        true_positive,
        union,
        out=np.full_like(true_positive, np.nan),
        where=union > 0)
    recall = np.divide(
        true_positive,
        gt_count,
        out=np.full_like(true_positive, np.nan),
        where=gt_count > 0)
    f1_denominator = gt_count + pred_count
    f1 = np.divide(
        2 * true_positive,
        f1_denominator,
        out=np.full_like(true_positive, np.nan),
        where=f1_denominator > 0)

    return {
        'Accuracy': float(true_positive.sum() / total * 100)
        if total > 0 else float('nan'),
        'mIoU': _safe_macro(iou) * 100,
        'mF1': _safe_macro(f1) * 100,
        # mPA is macro recall (mean per-class pixel accuracy), not Accuracy.
        'mPA': _safe_macro(recall) * 100,
    }


def coastline_boundary(mask: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Extract pixels touching a valid 4-neighbour sea-land transition.

    Both pixels on each interface are marked.  Image borders never create a
    transition, and an edge is considered only when both adjacent GT pixels
    are valid.  Passing the GT-derived ``valid`` mask for both prediction and
    target prevents sea/land-to-ignore edges from becoming coastline.
    """
    mask = np.asarray(mask)
    valid = np.asarray(valid, dtype=bool)
    if mask.shape != valid.shape:
        raise ValueError('mask and valid must have identical shapes.')

    boundary = np.zeros(mask.shape, dtype=bool)
    horizontal = (valid[:, :-1] & valid[:, 1:]
                  & (mask[:, :-1] != mask[:, 1:]))
    boundary[:, :-1] |= horizontal
    boundary[:, 1:] |= horizontal
    vertical = (valid[:-1, :] & valid[1:, :]
                & (mask[:-1, :] != mask[1:, :]))
    boundary[:-1, :] |= vertical
    boundary[1:, :] |= vertical
    return boundary


def dilate_square(mask: np.ndarray, radius: int) -> np.ndarray:
    """Dilate a Boolean mask with a square (Chebyshev) radius."""
    if radius < 0:
        raise ValueError('boundary_tolerance must be non-negative.')
    mask = np.asarray(mask, dtype=bool)
    if radius == 0:
        return mask.copy()

    kernel = 2 * radius + 1
    padded = np.pad(mask.astype(np.uint8), radius, mode='constant')
    integral = np.pad(
        padded.cumsum(axis=0, dtype=np.int64).cumsum(axis=1, dtype=np.int64),
        ((1, 0), (1, 0)),
        mode='constant')
    window_sum = (integral[kernel:, kernel:] -
                  integral[:-kernel, kernel:] -
                  integral[kernel:, :-kernel] +
                  integral[:-kernel, :-kernel])
    return window_sum > 0


def boundary_intersection_union(
        prediction: np.ndarray,
        target: np.ndarray,
        boundary_tolerance: int,
        ignore_index: int = 255) -> Tuple[int, int]:
    """Return coastline boundary-band intersection and union pixel counts."""
    prediction = np.asarray(prediction)
    target = np.asarray(target)
    if prediction.shape != target.shape:
        raise ValueError('prediction and target must have identical shapes.')

    valid = target != ignore_index
    gt_boundary = coastline_boundary(target, valid)
    pred_boundary = coastline_boundary(prediction, valid)
    gt_band = dilate_square(gt_boundary, boundary_tolerance) & valid
    pred_band = dilate_square(pred_boundary, boundary_tolerance) & valid
    intersection = int(np.logical_and(gt_band, pred_band).sum())
    union = int(np.logical_or(gt_band, pred_band).sum())
    return intersection, union


def boundary_f1_counts(prediction: np.ndarray,
                       target: np.ndarray,
                       boundary_tolerance: int,
                       ignore_index: int = 255) -> Tuple[int, int, int, int]:
    """Return matched/total predicted and GT coastline-boundary counts.

    A predicted boundary pixel is correct when it lies within the configured
    Chebyshev radius of a GT boundary, and vice versa for boundary recall.
    This legacy Chebyshev helper is retained for compatibility; paper evaluation
    uses Euclidean distances and tile_boundary_metrics instead.
    """
    prediction = np.asarray(prediction)
    target = np.asarray(target)
    if prediction.shape != target.shape:
        raise ValueError('prediction and target must have identical shapes.')

    valid = target != ignore_index
    gt_boundary = coastline_boundary(target, valid)
    pred_boundary = coastline_boundary(prediction, valid)
    matched_pred = int(
        (pred_boundary & dilate_square(gt_boundary,
                                       boundary_tolerance)).sum())
    matched_gt = int(
        (gt_boundary & dilate_square(pred_boundary,
                                     boundary_tolerance)).sum())
    return (matched_pred, int(pred_boundary.sum()), matched_gt,
            int(gt_boundary.sum()))


def boundary_distance_samples(
        prediction: np.ndarray,
        target: np.ndarray,
        ignore_index: int = 255) -> Tuple[np.ndarray, np.ndarray]:
    """Return directed Euclidean distances between coastline boundaries.

    The first array contains prediction-to-GT distances and the second
    contains GT-to-prediction distances, both in pixels.  Keeping directed
    samples separate lets per-tile HD95 use the maximum of the two directed
    95th percentiles.

    If only one mask has a coastline, every point on that coastline receives
    an infinite distance.  If neither has a coastline, both arrays are empty;
    :func:`hd95_from_distances` treats that perfect empty-boundary match as 0.
    """
    prediction = np.asarray(prediction)
    target = np.asarray(target)
    if prediction.shape != target.shape:
        raise ValueError('prediction and target must have identical shapes.')

    valid = target != ignore_index
    gt_boundary = coastline_boundary(target, valid)
    pred_boundary = coastline_boundary(prediction, valid)
    num_gt = int(gt_boundary.sum())
    num_pred = int(pred_boundary.sum())

    if num_pred == 0 and num_gt == 0:
        empty = np.empty(0, dtype=np.float32)
        return empty, empty.copy()
    if num_gt == 0:
        return (np.full(num_pred, np.inf, dtype=np.float32),
                np.empty(0, dtype=np.float32))
    if num_pred == 0:
        return (np.empty(0, dtype=np.float32),
                np.full(num_gt, np.inf, dtype=np.float32))

    pred_to_gt = distance_transform_edt(~gt_boundary)[pred_boundary]
    gt_to_pred = distance_transform_edt(~pred_boundary)[gt_boundary]
    return (pred_to_gt.astype(np.float32, copy=False),
            gt_to_pred.astype(np.float32, copy=False))


def _percentile_with_infinity(values: np.ndarray,
                              percentile: float) -> float:
    """Compute a linear percentile without producing NaN for ``inf`` tails."""
    values = np.sort(np.asarray(values, dtype=np.float64))
    if values.size == 0:
        raise ValueError('Cannot compute a percentile of an empty array.')
    position = (values.size - 1) * percentile / 100.0
    lower = int(np.floor(position))
    upper = int(np.ceil(position))
    if lower == upper or values[lower] == values[upper]:
        return float(values[lower])
    if np.isposinf(values[upper]):
        return float('inf')
    weight = position - lower
    return float(values[lower] + (values[upper] - values[lower]) * weight)


def hd95_from_distances(pred_to_gt: np.ndarray,
                        gt_to_pred: np.ndarray) -> float:
    """Return symmetric HD95 from a single tile's directed boundary distances."""
    pred_to_gt = np.asarray(pred_to_gt)
    gt_to_pred = np.asarray(gt_to_pred)
    if pred_to_gt.size == 0 and gt_to_pred.size == 0:
        return 0.0

    directed_hd95 = []
    if pred_to_gt.size:
        directed_hd95.append(_percentile_with_infinity(pred_to_gt, 95.0))
    if gt_to_pred.size:
        directed_hd95.append(_percentile_with_infinity(gt_to_pred, 95.0))
    return max(directed_hd95)


def boundary_hd95(prediction: np.ndarray,
                  target: np.ndarray,
                  ignore_index: int = 255) -> float:
    """Return symmetric 95th-percentile coastline distance in pixels."""
    distances = boundary_distance_samples(prediction, target, ignore_index)
    return hd95_from_distances(*distances)



def tile_boundary_metrics(pred_to_gt: np.ndarray,
                          gt_to_pred: np.ndarray,
                          boundary_tolerance: int = 3,
                          pixel_size_m: float = 10.) -> Dict[str, float]:
    """Compute independent shoreline scores for one tile.

    Both empty: no observable shoreline; all three scores are undefined.
    One empty: b-F1 is zero; distance scores are undefined (no counterpart).
    Undefined values are NaN and each summary reports valid tile counts.
    ASSD weights individual points equally within the tile.
    """
    if (not np.isfinite(boundary_tolerance) or boundary_tolerance < 0
            or not np.isfinite(pixel_size_m) or pixel_size_m <= 0):
        raise ValueError('Invalid boundary tolerance or pixel size.')
    p, g = np.asarray(pred_to_gt), np.asarray(gt_to_pred)
    nan = float('nan')
    if not p.size and not g.size:
        return dict(bF1=nan, ASSD_m=nan, HD95_m=nan)
    if not p.size or not g.size:
        return dict(bF1=0., ASSD_m=nan, HD95_m=nan)
    precision = float(np.mean(p <= boundary_tolerance))
    recall = float(np.mean(g <= boundary_tolerance))
    f1 = (200 * precision * recall / (precision + recall)
          if precision + recall else 0.)
    assd = ((p.sum(dtype=np.float64) + g.sum(dtype=np.float64))
            / (p.size + g.size))
    return dict(bF1=f1, ASSD_m=float(assd * pixel_size_m),
                HD95_m=hd95_from_distances(p, g) * pixel_size_m)


def summarize_tile_boundaries(rows) -> Dict[str, float]:
    """Equal weight per eligible tile; never pool boundary points."""
    def finite(key):
        return [float(row[key]) for row in rows if np.isfinite(row[key])]

    def mean(values):
        return float(np.mean(values)) if values else float('nan')

    f1, assd, hd95 = (finite(key) for key in ('bF1', 'ASSD_m', 'HD95_m'))
    failures = sum(bool(row['boundary_failure']) for row in rows)
    return dict(bF1=mean(f1), ASSD_m_mean=mean(assd),
                HD95_m_mean=mean(hd95),
                HD95_m_median=float(np.median(hd95)) if hd95 else float('nan'),
                bF1_count=len(f1), ASSD_count=len(assd), HD95_count=len(hd95),
                boundary_tiles=len(f1), boundary_failures=failures,
                boundary_failure_rate=failures / len(f1) if f1 else float('nan'),
                no_boundary_tiles=len(rows) - len(f1))
