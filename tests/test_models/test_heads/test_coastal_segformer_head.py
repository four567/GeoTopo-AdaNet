# Copyright (c) OpenMMLab. All rights reserved.
"""Smoke tests for the post-M1 topology-module ablation."""

import torch
from mmengine.structures import PixelData

from mmseg.models.decode_heads.coastal_segformer_head import (
    CoastalSegformerHead, _source_topology_targets)
from mmseg.structures import SegDataSample


def _features():
    return [
        torch.randn(1, 8, 16, 16),
        torch.randn(1, 16, 8, 8),
        torch.randn(1, 32, 4, 4),
        torch.randn(1, 64, 2, 2),
    ]


def _head(cacr, tsa):
    return CoastalSegformerHead(
        in_channels=[8, 16, 32, 64],
        in_index=[0, 1, 2, 3],
        channels=32,
        num_classes=2,
        dropout_ratio=0,
        enable_cacr=cacr,
        enable_tsa=tsa)


def test_source_targets_exclude_image_frame_and_ignored_pixels():
    labels = torch.zeros(1, 1, 64, 64, dtype=torch.long)
    labels[:, :, :, 32:] = 1
    labels[:, :, :8, :] = 255
    targets = _source_topology_targets(labels, (8, 8))
    boundary = targets['boundary'][0, 0]
    assert boundary[0].sum() == 0
    assert boundary[-1].sum() == 0
    assert boundary[:, 0].sum() == 0
    assert boundary[:, -1].sum() == 0
    assert boundary.sum() > 0


def test_module_variants_forward_and_source_loss():
    features = _features()
    source = SegDataSample()
    label = torch.zeros(1, 64, 64, dtype=torch.long)
    label[:, :, 32:] = 1
    source.gt_sem_seg = PixelData(data=label)
    for cacr, tsa in ((False, False), (True, False), (False, True),
                      (True, True)):
        head = _head(cacr, tsa)
        result = head(features)  # Inference requires no GT or teacher.
        assert result.shape == (1, 2, 16, 16)
        losses = head.loss(features, [source], {})
        assert torch.isfinite(losses['loss_ce'])
        assert torch.isfinite(losses['loss_topology'])
        (losses['loss_ce'] + losses['loss_topology']).backward()


def test_zero_gates_make_module_outputs_match_shared_control():
    features = _features()
    outputs = []
    for cacr, tsa in ((False, False), (True, False), (False, True),
                      (True, True)):
        torch.manual_seed(42)
        head = _head(cacr, tsa).eval()
        outputs.append(head(features))
    for output in outputs[1:]:
        torch.testing.assert_close(output, outputs[0], rtol=0, atol=0)
