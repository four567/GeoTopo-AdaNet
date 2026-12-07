import numpy as np

from mmseg.evaluation.metrics.coastline_utils import (
    boundary_distance_samples, boundary_f1_counts, boundary_hd95,
    boundary_intersection_union, coastline_boundary, confusion_matrix,
    hd95_from_distances, metrics_from_confusion)


def test_confusion_metrics_are_macro_and_percent():
    matrix = np.array([[8, 2], [1, 9]])
    metrics = metrics_from_confusion(matrix)
    assert np.isclose(metrics['Accuracy'], 85.0)
    assert np.isclose(metrics['mIoU'], ((8 / 11) + (9 / 12)) / 2 * 100)
    assert np.isclose(metrics['mF1'], ((16 / 19) + (18 / 21)) / 2 * 100)
    assert np.isclose(metrics['mPA'], 85.0)


def test_ignore_pixels_are_excluded_from_confusion():
    prediction = np.array([[0, 1], [1, 0]])
    target = np.array([[0, 1], [255, 255]])
    matrix, valid_pixels = confusion_matrix(prediction, target)
    assert valid_pixels == 2
    assert matrix.tolist() == [[1, 0], [0, 1]]


def test_image_border_and_ignore_edges_are_not_coastline():
    target = np.array([[255, 0, 0], [255, 0, 0], [255, 0, 0]])
    valid = target != 255
    assert not coastline_boundary(target, valid).any()


def test_boundary_iou_special_cases():
    target = np.zeros((7, 7), dtype=np.uint8)
    prediction = target.copy()
    assert boundary_intersection_union(prediction, target, 1) == (0, 0)

    prediction[:, 3:] = 1
    intersection, union = boundary_intersection_union(prediction, target, 1)
    assert intersection == 0
    assert union > 0

    target[:, 3:] = 1
    intersection, union = boundary_intersection_union(prediction, target, 1)
    assert intersection == union
    assert union > 0


def test_boundary_f1_counts_perfect_and_tolerance_matched():
    target = np.zeros((8, 8), dtype=np.uint8)
    target[:, 4:] = 1
    assert boundary_f1_counts(target, target, 0) == (16, 16, 16, 16)

    prediction = np.zeros_like(target)
    prediction[:, 5:] = 1
    assert boundary_f1_counts(prediction, target, 1) == (16, 16, 16, 16)


def test_boundary_hd95_perfect_and_shifted():
    target = np.zeros((12, 12), dtype=np.uint8)
    target[:, 4:] = 1
    assert boundary_hd95(target, target) == 0.0

    prediction = np.zeros_like(target)
    prediction[:, 6:] = 1
    assert boundary_hd95(prediction, target) == 2.0


def test_boundary_hd95_empty_boundary_cases():
    target = np.zeros((8, 8), dtype=np.uint8)
    assert boundary_hd95(target, target) == 0.0

    prediction = target.copy()
    prediction[:, 4:] = 1
    assert np.isinf(boundary_hd95(prediction, target))


def test_grouped_hd95_pools_directed_boundary_samples():
    target = np.zeros((10, 10), dtype=np.uint8)
    target[:, 3:] = 1
    prediction = np.zeros_like(target)
    prediction[:, 4:] = 1
    first = boundary_distance_samples(prediction, target)

    prediction[:, 5:] = 1
    second = boundary_distance_samples(prediction, target)
    pooled = tuple(np.concatenate(parts) for parts in zip(first, second))
    assert hd95_from_distances(*pooled) == 2.0
