# Copyright (c) OpenMMLab. All rights reserved.
"""Minimal weak/strong view transforms for target-domain UDA."""

import copy
import random

import cv2
import numpy as np
from mmcv.transforms import to_tensor
from mmcv.transforms.base import BaseTransform

from mmseg.registry import TRANSFORMS
from mmseg.structures import SegDataSample


@TRANSFORMS.register_module()
class StoreTargetWeakView(BaseTransform):
    """Snapshot the image after all geometric transforms.

    Subsequent transforms may change only ``img`` photometrically. The saved
    array therefore has exactly the same crop/flip geometry as the eventual
    strong view.
    """

    def transform(self, results: dict) -> dict:
        if 'img' not in results:
            raise KeyError('StoreTargetWeakView requires results["img"].')
        results['target_weak_img'] = results['img'].copy()
        return results


@TRANSFORMS.register_module()
class RandomGaussianBlur(BaseTransform):
    """Apply a light Gaussian blur to the strong target view only."""

    def __init__(self,
                 prob: float = 0.2,
                 kernel_size: int = 3,
                 sigma_range=(0.1, 1.0)) -> None:
        if not 0 <= prob <= 1:
            raise ValueError('prob must be in [0, 1].')
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError('kernel_size must be a positive odd integer.')
        if len(sigma_range) != 2 or sigma_range[0] <= 0:
            raise ValueError('sigma_range must contain two positive values.')
        self.prob = prob
        self.kernel_size = kernel_size
        self.sigma_range = tuple(float(value) for value in sigma_range)

    def transform(self, results: dict) -> dict:
        if random.random() < self.prob:
            sigma = random.uniform(*self.sigma_range)
            results['img'] = cv2.GaussianBlur(
                results['img'],
                (self.kernel_size, self.kernel_size),
                sigmaX=sigma,
                sigmaY=sigma)
        return results


def _image_to_tensor(image: np.ndarray):
    if image.ndim < 3:
        image = np.expand_dims(image, -1)
    if not image.flags.c_contiguous:
        return to_tensor(np.ascontiguousarray(image.transpose(2, 0, 1)))
    return to_tensor(image.transpose(2, 0, 1)).contiguous()


@TRANSFORMS.register_module()
class PackTargetWeakStrongInputs(BaseTransform):
    """Pack aligned target views without ever constructing a GT field."""

    def __init__(self,
                 meta_keys=('img_path', 'ori_shape', 'img_shape', 'pad_shape',
                            'scale_factor', 'flip', 'flip_direction',
                            'tile_id', 'scene', 'region', 'cloud', 'domain',
                            'subset', 'patch_row', 'patch_column')) -> None:
        self.meta_keys = meta_keys

    def transform(self, results: dict) -> dict:
        if 'gt_seg_map' in results or 'seg_map_path' in results:
            raise ValueError(
                'Target UDA pipeline must not receive an artificial GT.')
        if 'target_weak_img' not in results:
            raise KeyError(
                'StoreTargetWeakView must run before strong photometric '
                'augmentation and packing.')

        weak = results['target_weak_img']
        strong = results['img']
        if weak.shape != strong.shape:
            raise ValueError('Weak and strong target geometry is misaligned.')

        data_sample = SegDataSample()
        data_sample.set_metainfo({
            key: copy.deepcopy(results[key])
            for key in self.meta_keys if key in results
        })
        return dict(
            weak_inputs=_image_to_tensor(weak),
            strong_inputs=_image_to_tensor(strong),
            data_samples=data_sample)

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(meta_keys={self.meta_keys})'
