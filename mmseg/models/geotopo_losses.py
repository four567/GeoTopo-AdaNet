"""Source geometry targets and masked losses for GeoTopo-AdaNet."""

import numpy as np
import torch
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F

from .geotopo_layers import EPS

IGNORE = 255


def shoreline(labels, valid):
    boundary = np.zeros(labels.shape, dtype=bool)
    change = (labels[:, 1:] != labels[:, :-1]) & valid[:, 1:] & valid[:, :-1]
    boundary[:, 1:] |= change
    boundary[:, :-1] |= change
    change = (labels[1:] != labels[:-1]) & valid[1:] & valid[:-1]
    boundary[1:] |= change
    boundary[:-1] |= change
    return boundary


def _source_targets(label, slots):
    valid = label != IGNORE
    boundary = shoreline(label, valid)
    if not boundary.any():
        zeros = np.zeros(label.shape, dtype=np.float32)
        return valid, zeros, zeros, np.stack((zeros, zeros)), boundary, boundary, zeros.astype(int)

    distance, nearest = ndimage.distance_transform_edt(
        ~boundary, return_indices=True)
    signed = distance * (2 * label.astype(np.float32) - 1)
    signed[~valid] = 0
    gy, gx = np.gradient(signed)
    tx, ty = -gy, gx
    sq = tx**2 + ty**2
    theta = np.stack(((tx**2 - ty**2) / np.maximum(sq, EPS),
                      2 * tx * ty / np.maximum(sq, EPS))).astype(np.float32)

    components, count = ndimage.label(boundary, np.ones((3, 3), dtype=bool))
    sizes = np.bincount(components.ravel())
    centres = ndimage.center_of_mass(boundary, components, range(1, count + 1))
    order = sorted(range(1, count + 1),
                   key=lambda value: (-sizes[value], *centres[value - 1], value))
    ids = np.full(count + 1, IGNORE, dtype=np.int64)
    for index, component in enumerate(order[:slots], 1):
        ids[component] = index
    nearest_component = components[tuple(nearest)]
    assignments = np.where(distance <= 32, ids[nearest_component], 0)
    # Suppress ambiguous tangents around component bisectors and corners.
    neighbourhood = np.ones((3, 3), dtype=bool)
    nearest_agrees = (ndimage.maximum_filter(nearest_component, size=3) ==
                      ndimage.minimum_filter(nearest_component, size=3))
    coherent = sum(theta[c] * ndimage.uniform_filter(theta[c], size=3)
                   for c in range(2)) >= .5
    direction_valid = (valid & (distance <= 8) & (sq > EPS) & nearest_agrees &
                       coherent & ndimage.binary_erosion(valid, neighbourhood))
    return (valid, (distance <= 4).astype(np.float32),
            np.clip(signed / 32, -1, 1).astype(np.float32), theta,
            valid, direction_valid, assignments)


def _mean_masked(value, weight):
    return (value * weight).sum() / weight.sum().clamp_min(EPS)


def _ce(logits, labels):
    values = F.cross_entropy(logits.float(), labels, ignore_index=IGNORE,
                             reduction='none')
    return _mean_masked(values, (labels != IGNORE).float())


def _dice(prob, target, weight, dim):
    both = (prob * target * weight).sum(dim=dim)
    total = ((prob + target) * weight).sum(dim=dim)
    return 1 - (2 * both + EPS) / (total + EPS)


def source_semantic_loss(logits, pre_logits, labels):
    size = labels.shape[-2:]
    logits = F.interpolate(logits, size=size, mode='bilinear', align_corners=False)
    pre_logits = F.interpolate(pre_logits, size=size, mode='bilinear',
                               align_corners=False)
    valid = (labels != IGNORE)[:, None]
    truth = F.one_hot(labels.masked_fill(~valid[:, 0], 0), 2).permute(0, 3, 1, 2)
    dice = _dice(logits.float().softmax(1), truth, valid, (0, 2, 3)).mean()
    return _ce(logits, labels) + dice + .4 * _ce(pre_logits, labels)


def _component_loss(logits, assignments, valid):
    losses = []
    void = logits.shape[1] - 1
    for sample, ids, mask in zip(logits.float(), assignments, valid):
        mask = mask & (ids != IGNORE)
        if not mask.any():
            losses.append(sample.sum() * 0.)
            continue
        sample = sample[:, mask]
        ids = ids[mask]
        probs = sample.softmax(dim=0)
        target = torch.full_like(ids, void)
        truth_ids = ids.unique()
        truth_ids = truth_ids[truth_ids > 0]
        dice = probs.sum() * 0.
        if truth_ids.numel():
            truth = (ids[None] == truth_ids[:, None]).float()
            pred = probs[:-1].clamp(EPS, 1 - EPS)
            with torch.no_grad(), torch.autocast(device_type=logits.device.type, enabled=False):
                # Pairwise BCE via matrix products avoids a slots×masks×pixels tensor.
                cost_bce = -(pred.log() @ truth.T +
                             (-pred).log1p() @ (1 - truth).T) / ids.numel()
                cost_dice = 1 - (2 * (pred @ truth.T) + EPS) / (
                    pred.sum(1, keepdim=True) + truth.sum(1)[None] + EPS)
                rows, cols = linear_sum_assignment((cost_bce + cost_dice).cpu().numpy())
                rows = torch.as_tensor(rows, device=ids.device)
                cols = torch.as_tensor(cols, device=ids.device)
                for slot, component in zip(rows, cols):
                    target[truth[component].bool()] = slot
            dice = _dice(probs[rows], truth[cols], 1., dim=1).mean()
        class_weights = sample.new_ones(void + 1)
        class_weights[-1] = .2
        ce = F.cross_entropy(sample.T, target, weight=class_weights)
        losses.append(.5 * (ce + dice))
    return torch.stack(losses).mean()


def source_geometry_loss(state, labels):
    size = state['boundary'].shape[-2:]
    targets = list(zip(*(_source_targets(x, state['components'].size(1) - 1)
                         for x in labels.detach().cpu().numpy())))
    valid, b, d, theta, d_valid, direction_valid, ids = [
        torch.as_tensor(np.stack(values), device=labels.device) for values in targets]

    def pool(values):
        return F.adaptive_avg_pool2d(values.float(), size)

    valid = pool(valid[:, None]) >= 1
    b = pool(b[:, None])
    d = pool(d[:, None])
    d_valid = (pool(d_valid[:, None]) >= 1) & valid
    direction_valid = direction_valid[:, None]
    theta = pool(theta * direction_valid)
    direction_valid = (pool(direction_valid) > 0) & valid
    direction_valid = direction_valid & (theta.norm(dim=1, keepdim=True) > EPS)
    theta = F.normalize(theta, dim=1, eps=EPS)
    ids = F.interpolate(ids[:, None].float(), size=size, mode='nearest')[:, 0].long()

    logit = state['boundary_logits'].float()
    pos = b * valid
    neg = (1 - b) * valid
    n_sets = (pos.sum() > 0).float() + (neg.sum() > 0).float()
    bce = (_mean_masked(F.softplus(-logit), pos) +
           _mean_masked(F.softplus(logit), neg)) / n_sets.clamp_min(1)
    b_loss = .5 * (bce + _dice(logit.sigmoid(), b, valid, (0, 1, 2, 3)))
    d_loss = _mean_masked(F.smooth_l1_loss(state['distance'].float(), d,
                                         beta=.1, reduction='none'), d_valid)
    o_loss = _mean_masked(1 - (theta * state['orientation'].float()).sum(
        1, keepdim=True), direction_valid)
    c_loss = _component_loss(state['component_logits'], ids, valid[:, 0])
    return b_loss + d_loss + .2 * o_loss + .5 * c_loss


@torch.no_grad()
def inland_mask(classes, observed, radius=8):
    masks = []
    for label, valid in zip(classes.cpu().numpy(), observed.cpu().numpy()):
        shore = shoreline(label, valid)
        masks.append(ndimage.distance_transform_edt(~shore) > radius
                     if shore.any() else np.ones_like(valid))
    return torch.as_tensor(np.stack(masks), device=classes.device) & observed
