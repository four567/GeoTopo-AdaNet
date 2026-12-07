# Copyright (c) OpenMMLab. All rights reserved.
import numpy as np
import pytest

from mmseg.datasets.transforms.color_annotations import map_rgb_palette


def test_cloud_slsd_palette_maps_rgb_to_binary_ids():
    rgb = np.array([[[163, 204, 255], [223, 223, 223]]], dtype=np.uint8)
    mapped = map_rgb_palette(rgb, [[163, 204, 255], [223, 223, 223]])
    np.testing.assert_array_equal(mapped, np.array([[0, 1]], dtype=np.uint8))


def test_unknown_color_fails_instead_of_becoming_a_class():
    rgb = np.array([[[0, 0, 0]]], dtype=np.uint8)
    with pytest.raises(ValueError, match='unknown RGB label colors'):
        map_rgb_palette(rgb, [[163, 204, 255], [223, 223, 223]])
