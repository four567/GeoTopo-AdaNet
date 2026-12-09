import numpy as np

from mmseg.evaluation.metrics.coastline_utils import (
    boundary_distance_samples, boundary_f1_counts, boundary_hd95,
    boundary_intersection_union, coastline_boundary, confusion_matrix,
    hd95_from_distances, metrics_from_confusion, summarize_tile_boundaries,
    tile_boundary_metrics)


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


def test_tile_mean_not_pooled_boundary_points():
    # The longer coastline must not dominate the dataset result.
    first = tile_boundary_metrics(np.zeros(100), np.zeros(100))
    second = tile_boundary_metrics(np.full(2, 4.), np.full(2, 4.))
    rows = [dict(**first, boundary_failure=False),
            dict(**second, boundary_failure=False)]
    result = summarize_tile_boundaries(rows)
    assert result['bF1'] == 50.
    assert result['ASSD_m_mean'] == 20.
    assert result['HD95_m_mean'] == 20.
    assert result['HD95_count'] == 2


def test_euclidean_three_pixel_tolerance_and_assd():
    scores = tile_boundary_metrics(np.array([3., 4.]),
                                   np.array([0., 1., 2.]))
    assert np.isclose(scores['bF1'], 200 / 3)
    assert np.isclose(scores['ASSD_m'], 20.)
    assert np.isclose(scores['HD95_m'], 39.5)
    assert tile_boundary_metrics(np.array([3.]), np.array([3.]))['bF1'] == 100.


def test_undefined_boundaries_are_counted():
    empty = np.array([])
    neither = tile_boundary_metrics(empty, empty)
    missing = tile_boundary_metrics(np.array([np.inf]), empty)
    perfect = tile_boundary_metrics(np.array([0.]), np.array([0.]))
    rows = [dict(**neither, boundary_failure=False),
            dict(**missing, boundary_failure=True),
            dict(**perfect, boundary_failure=False)]
    result = summarize_tile_boundaries(rows)
    assert result['bF1'] == 50.
    assert result['ASSD_m_mean'] == result['HD95_m_mean'] == 0.
    assert result['bF1_count'] == 2
    assert result['ASSD_count'] == result['HD95_count'] == 1
    assert result['boundary_failures'] == result['no_boundary_tiles'] == 1
    assert result['boundary_failure_rate'] == .5


def test_pixel_metrics_use_accumulated_confusion():
    a = np.array([[100, 0], [0, 100]])
    b = np.array([[0, 1], [1, 0]])
    result = metrics_from_confusion(a + b)
    assert np.isclose(result['mIoU'], 100 / 102 * 100)
    assert np.isclose(result['mPA'], 100 / 101 * 100)
    assert not np.isclose(result['mIoU'], 50.)


def test_both_evaluators_use_same_aggregation():
    from mmseg.evaluation.metrics.coastline_metric import CoastlineMetric
    from mmseg.evaluation.metrics.geotopo_metric import GeoTopoMetric

    rows = [
        dict(**tile_boundary_metrics(np.zeros(100), np.zeros(100)),
             confusion=np.array([[100, 0], [0, 100]]),
             valid_pixels=200, boundary_failure=False),
        dict(**tile_boundary_metrics(np.full(2, 4.), np.full(2, 4.)),
             confusion=np.array([[0, 1], [1, 0]]),
             valid_pixels=2, boundary_failure=False),
    ]
    geo = GeoTopoMetric._summarize(rows)
    coast = CoastlineMetric._computed_row(rows)
    assert geo['bF1'] == coast['b-F1'] == 50.
    assert geo['ASSD_m_mean'] == coast['ASSD'] == 20.
    assert geo['HD95_m_mean'] == coast['HD95'] == 20.
    assert np.isclose(geo['mIoU'], 100 / 102 * 100)
    assert geo['mIoU'] == coast['mIoU']
    assert geo['mPA'] == coast['mPA']
