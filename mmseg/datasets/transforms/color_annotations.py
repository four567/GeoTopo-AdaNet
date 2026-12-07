# Copyright (c) OpenMMLab. All rights reserved.
"""Configurable RGB-palette annotation loader for external datasets."""

from io import BytesIO

import mmengine.fileio as fileio
import numpy as np
from mmcv.transforms import BaseTransform
from PIL import Image

from mmseg.registry import TRANSFORMS


def map_rgb_palette(image: np.ndarray, palette) -> np.ndarray:
    """Map exact RGB colors to class indices; reject unknown label colors."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f'expected an RGB label image, got {image.shape}')
    label = np.full(image.shape[:2], 255, dtype=np.uint8)
    seen = np.zeros(image.shape[:2], dtype=np.bool_)
    for class_id, color in enumerate(palette):
        if len(color) != 3 or any(not 0 <= int(v) <= 255 for v in color):
            raise ValueError(f'invalid RGB palette entry: {color!r}')
        mask = np.all(image == np.asarray(color, dtype=np.uint8), axis=2)
        label[mask] = class_id
        seen |= mask
    if not seen.all():
        unknown = np.unique(image[~seen].reshape(-1, 3), axis=0)
        raise ValueError(
            f'unknown RGB label colors: {unknown[:8].tolist()}')
    return label


@TRANSFORMS.register_module()
class LoadColorAnnotations(BaseTransform):
    """Read a color-coded PNG label using a configured class-order palette.

    For Cloud_SLSD, RGB ``(163, 204, 255)`` is sea=0 and
    ``(223, 223, 223)`` is land=1.  No target_train pipeline contains this
    transform, and the generic manifest never exposes a target_train label.
    """

    def __init__(self, palette, backend_args=None):
        if len(palette) > 255:
            raise ValueError('at most 255 classes are supported')
        self.palette = tuple(tuple(int(v) for v in color)
                             for color in palette)
        if len(self.palette) != len(set(self.palette)):
            raise ValueError('RGB palette entries must be distinct')
        self.backend_args = backend_args

    def transform(self, results):
        path = results.get('seg_map_path')
        if not path:
            raise ValueError('LoadColorAnnotations requires seg_map_path')
        image_bytes = fileio.get(path, backend_args=self.backend_args)
        with Image.open(BytesIO(image_bytes)) as label_image:
            rgb = np.asarray(label_image.convert('RGB'))
        results['gt_seg_map'] = map_rgb_palette(rgb, self.palette)
        results['seg_fields'].append('gt_seg_map')
        return results
