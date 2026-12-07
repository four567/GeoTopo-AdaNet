# Copyright (c) OpenMMLab. All rights reserved.
"""SegFormer head with optional CACR-CA and TSA coastal modules.

The original MiT backbone, SegFormer projection/fusion and segmentation loss
remain in place.  Topology GT is constructed only inside ``loss`` and never
enters ``forward``/``predict`` or the target-training branch.
"""

import numpy as np
from scipy import ndimage
import torch
import torch.nn.functional as F

from mmseg.registry import MODELS
from ..utils import resize
from .coastal_modules import CACRCA, CoastalTopology, TopologySequenceAlignment
from .segformer_head import SegformerHead


def _source_topology_targets(labels, size, distance_limit=8.0):
    """Derive low-resolution coastal targets from source GT only.

    Image-frame and ignore-label edges are excluded from the shoreline.  The
    connected-component ids are used solely to form permutation-invariant
    nearby-pair targets, never to assign a particular learned slot id.
    """
    low = F.interpolate(
        labels.float(), size=size, mode='nearest').squeeze(1).long()
    arrays = low.detach().cpu().numpy()
    boundaries, distances, orientations, components = [], [], [], []
    for label in arrays:
        valid = (label == 0) | (label == 1)
        boundary = np.zeros(label.shape, dtype=np.bool_)
        change = (label[:, 1:] != label[:, :-1]) & valid[:, 1:] & valid[:, :-1]
        boundary[:, 1:] |= change
        boundary[:, :-1] |= change
        change = (label[1:, :] != label[:-1, :]) & valid[1:, :] & valid[:-1, :]
        boundary[1:, :] |= change
        boundary[:-1, :] |= change
        # The patch perimeter is not an observed sea-land contact.
        boundary[0, :] = boundary[-1, :] = False
        boundary[:, 0] = boundary[:, -1] = False

        if boundary.any():
            unsigned = ndimage.distance_transform_edt(~boundary)
        else:
            unsigned = np.full(label.shape, distance_limit, dtype=np.float32)
        signed = np.clip(unsigned / distance_limit, 0, 1).astype(np.float32)
        signed[label == 0] *= -1
        signed[~valid] = 0
        gy, gx = np.gradient(signed)
        tangent_x, tangent_y = -gy, gx
        norm = tangent_x * tangent_x + tangent_y * tangent_y + 1e-6
        orientation = np.stack((2 * tangent_x * tangent_y / norm,
                                (tangent_x * tangent_x - tangent_y * tangent_y)
                                / norm), axis=0).astype(np.float32)
        component, _ = ndimage.label(
            boundary, structure=np.ones((3, 3), dtype=np.int8))
        boundaries.append(boundary.astype(np.float32))
        distances.append(signed)
        orientations.append(orientation)
        components.append(component)
    device = labels.device
    return dict(
        low=low,
        valid=(low == 0) | (low == 1),
        boundary=torch.as_tensor(np.stack(boundaries), device=device)[:, None],
        distance=torch.as_tensor(np.stack(distances), device=device)[:, None],
        orientation=torch.as_tensor(np.stack(orientations), device=device),
        components=components)


@MODELS.register_module()
class CoastalSegformerHead(SegformerHead):
    """M2--M5 shared head: topology control, CACR-CA, TSA, or both.

    All four variants carry the same topology predictor and source auxiliary
    objective.  Thus M3/M4/M5 module comparisons have an actual 2x2 control
    (M2) rather than mistaking the predictor's gain for module synergy.
    """

    def __init__(self,
                 enable_cacr=False,
                 enable_tsa=False,
                 max_components=8,
                 topology_loss_weight=0.1,
                 **kwargs):
        super().__init__(**kwargs)
        if len(self.in_channels) != 4:
            raise ValueError('CoastalSegformerHead requires four MiT stages.')
        if self.num_classes != 2:
            raise ValueError('Coastal topology targets require sea=0, land=1.')
        self.enable_cacr = enable_cacr
        self.enable_tsa = enable_tsa
        self.topology_loss_weight = topology_loss_weight
        self.topology = CoastalTopology(
            in_channels=self.in_channels[1],
            max_components=max_components)
        # Instantiate in the same order for all four configurations so the
        # enabled module weights start identically under the shared seed.
        # Disabled modules have no forward call and receive no gradients.
        self.tsa = TopologySequenceAlignment(
            in_channels=(self.in_channels[1], self.in_channels[2]))
        self.cacr = CACRCA(channels=self.channels)

    def _forward_with_state(self, inputs):
        features = self._transform_inputs(inputs)
        state = self.topology(features[1])
        if self.enable_tsa:
            features = self.tsa(features, state)

        # Retain the original SegformerHead projections and fusion order.
        outs = [
            resize(
                input=conv(feature),
                size=features[0].shape[2:],
                mode=self.interpolate_mode,
                align_corners=self.align_corners)
            for conv, feature in zip(self.convs, features)
        ]
        fused = self.fusion_conv(torch.cat(outs, dim=1))
        if self.enable_cacr:
            fused = self.cacr(fused, state)
        return self.cls_seg(fused), state

    def forward(self, inputs):
        logits, _ = self._forward_with_state(inputs)
        return logits

    def _pair_loss(self, assignment, components, boundaries):
        """Local, permutation-invariant same-component supervision."""
        terms = []
        for batch_index, component in enumerate(components):
            positions = np.argwhere(boundaries[batch_index])
            if len(positions) < 2:
                continue
            if len(positions) > 256:
                positions = positions[np.linspace(
                    0, len(positions) - 1, 256).astype(np.int64)]
            labels = component[positions[:, 0], positions[:, 1]]
            delta = positions[:, None] - positions[None]
            square = (delta * delta).sum(axis=-1)
            eligible = np.triu((square > 0) & (square <= 12**2), 1)
            first, second = np.nonzero(eligible)
            if not len(first):
                continue
            # Bound the pair work per sample while retaining both classes.
            same = labels[first] == labels[second]
            selected = []
            for value in (True, False):
                candidate = np.flatnonzero(same == value)
                if len(candidate) > 512:
                    candidate = candidate[np.linspace(
                        0, len(candidate) - 1, 512).astype(np.int64)]
                selected.append(candidate)
            selected = np.concatenate(selected)
            if not len(selected):
                continue
            one = positions[first[selected]]
            two = positions[second[selected]]
            one_y = torch.as_tensor(one[:, 0], device=assignment.device)
            one_x = torch.as_tensor(one[:, 1], device=assignment.device)
            two_y = torch.as_tensor(two[:, 0], device=assignment.device)
            two_x = torch.as_tensor(two[:, 1], device=assignment.device)
            probabilities = (assignment[batch_index, :, one_y, one_x]
                             * assignment[batch_index, :, two_y,
                                          two_x]).sum(dim=0)
            target = torch.as_tensor(
                same[selected], device=assignment.device,
                dtype=probabilities.dtype)
            terms.append(F.binary_cross_entropy(
                probabilities.clamp(1e-6, 1 - 1e-6), target))
        if terms:
            return torch.stack(terms).mean()
        return assignment.sum() * 0.0

    def loss(self, inputs, batch_data_samples, train_cfg):
        logits, state = self._forward_with_state(inputs)
        losses = self.loss_by_feat(logits, batch_data_samples)
        labels = self._stack_batch_gt(batch_data_samples)
        targets = _source_topology_targets(
            labels, state['boundary'].shape[-2:])
        valid = targets['valid'][:, None]
        valid_float = valid.float()
        positive = (targets['boundary'] * valid_float).sum()
        negative = valid_float.sum() - positive
        positive_weight = (negative / (positive + 1)).clamp(1, 20)
        boundary_loss = F.binary_cross_entropy_with_logits(
            state['boundary_logit'], targets['boundary'],
            pos_weight=positive_weight, reduction='none')
        boundary_loss = (boundary_loss * valid_float).sum() / (
            valid_float.sum() + 1)
        distance_loss = (F.smooth_l1_loss(
            state['distance'], targets['distance'], reduction='none')
                         * valid_float).sum() / (valid_float.sum() + 1)
        orientation_dot = (state['orientation'] *
                           targets['orientation']).sum(dim=1, keepdim=True)
        orientation_mask = targets['boundary'] * valid_float
        orientation_loss = ((1 - orientation_dot) * orientation_mask).sum() / (
            orientation_mask.sum() + 1)
        coarse_loss = F.cross_entropy(
            state['coarse_logits'], targets['low'], ignore_index=255)
        pair_loss = self._pair_loss(
            state['assignment'], targets['components'],
            targets['boundary'][:, 0].bool().cpu().numpy())
        losses['loss_topology'] = self.topology_loss_weight * (
            boundary_loss + 0.2 * distance_loss +
            0.1 * orientation_loss + 0.2 * coarse_loss +
            0.1 * pair_loss)
        losses['topology_boundary'] = boundary_loss.detach()
        losses['topology_pair'] = pair_loss.detach()
        return losses
