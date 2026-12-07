"""Geometry prediction and attention for GeoTopo-AdaNet, paper §3.3–3.4."""

import math

import torch
from torch import nn
from torch.nn import functional as F

EPS = 1e-6
DISTANCE_SCALE = 0.25 * math.sqrt(2)


class ShorelineGeometry(nn.Module):
    def __init__(self, in_channels, channels=128, slots=8):
        super().__init__()
        self.project = nn.Sequential(nn.Conv2d(in_channels, channels, 3,
                                               padding=1), nn.ReLU())
        self.geometry = nn.Conv2d(channels, 4, 1)
        self.pre_semantic = nn.Conv2d(in_channels, 2, 1)
        self.components = nn.Conv2d(channels + 4, slots + 1, 1)

    def forward(self, f1):
        feature = self.project(f1)
        b_logit, distance, orientation = self.geometry(feature).split(
            (1, 1, 2), dim=1)
        boundary = b_logit.sigmoid()
        distance = distance.tanh()
        orientation = F.normalize(orientation.float(), dim=1, eps=EPS)
        component_logits = self.components(torch.cat(
            (feature, boundary, distance, orientation.to(feature.dtype)), dim=1))
        pre_logits = self.pre_semantic(f1)
        with torch.no_grad():
            prob = pre_logits.float().softmax(dim=1)
            consistency = 1 - (prob[:, 1:2] -
                               (distance.float() / .10).sigmoid()).abs()
            reliability = prob.amax(dim=1, keepdim=True) * (.5 + .5 * consistency)
        return dict(boundary=boundary, boundary_logits=b_logit,
                    distance=distance, orientation=orientation,
                    component_logits=component_logits,
                    components=component_logits.float().softmax(dim=1),
                    pre_logits=pre_logits, reliability=reliability)


def _resize(value, size):
    if value.shape[-2:] == size:
        return value
    return F.interpolate(value, size=size, mode='bilinear', align_corners=False)


def _coordinates(size, reference):
    h, w = size
    y = torch.linspace(0, 1, h, device=reference.device, dtype=torch.float32)
    x = torch.linspace(0, 1, w, device=reference.device, dtype=torch.float32)
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    return torch.stack((xx.flatten(), yy.flatten()), dim=-1)


def _slots(state, size, valid):
    components = _resize(state['components'], size).flatten(2)
    reliability = _resize(state['reliability'], size).flatten(2)
    if valid is None:
        valid = torch.ones_like(reliability, dtype=torch.bool)
    else:
        valid = F.adaptive_avg_pool2d(valid[:, None].float(), size)
        valid = valid.flatten(2) >= 1
    orientation = _resize(state['orientation'].float(), size).flatten(2)
    pixel_direction_valid = orientation.norm(dim=1) > EPS
    orientation = F.normalize(orientation, dim=1, eps=EPS)
    assignment = components[:, :-1]
    weights = assignment * reliability * valid
    mass = weights.sum(dim=-1)
    coordinates = _coordinates(size, weights)
    with torch.autocast(device_type=weights.device.type, enabled=False):
        centre = (weights @ coordinates) / mass[..., None].clamp_min(EPS)
        direction = (weights @ orientation.transpose(1, 2)) / mass[..., None].clamp_min(EPS)
    direction_valid = direction.norm(dim=-1) >= .1
    direction = F.normalize(direction, dim=-1, eps=EPS)
    return (components, reliability, valid, orientation, pixel_direction_valid,
            weights, mass, coordinates, centre, direction, direction_valid)


def _masked_softmax(scores, valid):
    """Return a zero row when every key is masked, including under AMP."""
    scores = scores.float().masked_fill(~valid, -torch.inf)
    scores = scores.masked_fill(~valid.any(dim=-1, keepdim=True), 0)
    return scores.softmax(dim=-1).masked_fill(~valid, 0)


class GeoTopoTSA(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.query = nn.Linear(channels, channels // 8)
        self.key = nn.Linear(channels, channels // 8)
        self.value = nn.Linear(channels, channels)
        self.gate = nn.Parameter(torch.zeros(channels))

    def forward(self, feature, state, valid=None):
        size = feature.shape[-2:]
        (components, reliability, valid, orientation, pixel_direction_valid,
         weights, mass, coords, centre, direction, direction_valid) = _slots(
             state, size, valid)
        seq = feature.flatten(2).transpose(1, 2)
        # Normalize before aggregation to keep half-precision products bounded.
        pooling = weights / mass[..., None].clamp_min(EPS)
        tokens = pooling.to(seq.dtype) @ seq
        cosine = direction @ orientation
        cosine = cosine * direction_valid[..., None] * pixel_direction_valid[:, None]
        distance = torch.linalg.vector_norm(
            centre[:, :, None] - coords[None, None], dim=-1) / DISTANCE_SCALE
        bias = ((components[:, :-1] + EPS).log() - distance + .5 * cosine +
                .5 * (reliability + EPS).log())
        q, k, v = self.query(tokens.to(seq.dtype)), self.key(seq), self.value(seq)
        scores = (q @ k.transpose(1, 2)) / math.sqrt(q.size(-1)) + bias
        active = mass >= 4
        context = _masked_softmax(scores, valid & active[..., None]).to(v.dtype) @ v
        write = (components[:, :-1] * valid).transpose(1, 2).to(v.dtype) @ context
        result = seq + self.gate.to(seq.dtype) * write.to(seq.dtype)
        return result.transpose(1, 2).reshape_as(feature)


class GeoTopoCACR(nn.Module):
    def __init__(self, channels=256):
        super().__init__()
        self.query = nn.Linear(channels, channels)
        self.key = nn.Linear(channels, channels)
        self.value = nn.Linear(channels, channels)
        self.project = nn.Sequential(nn.Linear(channels, channels),
                                     nn.LayerNorm(channels), nn.GELU())
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, feature, state, valid=None):
        size = feature.shape[-2:]
        (components, reliability, valid, _, _, weights, mass, _, centre,
         direction, direction_valid) = _slots(state, size, valid)
        active = mass >= 4
        sea_land = _resize(state['distance'].float(), size).flatten(2)
        boundary = _resize(state['boundary'].float(), size).flatten(2)
        coast = torch.maximum(boundary, (-sea_land.abs() / .25).exp())
        land = (sea_land / .10).sigmoid()
        zones = torch.cat(((1 - coast) * (1 - land), coast,
                           (1 - coast) * land), dim=1)
        tri_weights = (weights[:, :, None] * zones[:, None]).flatten(1, 2)
        tri_mass = tri_weights.sum(dim=-1)
        token_valid = (tri_mass >= 1) & active.repeat_interleave(3, dim=1)
        seq = feature.flatten(2).transpose(1, 2)
        pooling = tri_weights / tri_mass[..., None].clamp_min(EPS)
        tokens = pooling.to(seq.dtype) @ seq

        cosine = (direction @ direction.transpose(1, 2)).float().clamp(-1, 1)
        both_dir = direction_valid[:, :, None] & direction_valid[:, None, :]
        direction_factor = torch.where(both_dir, (1 + cosine) / 2, 1.)
        distances = torch.cdist(centre.float(), centre.float())
        relation = (-distances / DISTANCE_SCALE).exp() * direction_factor
        diagonal = torch.eye(relation.size(1), device=relation.device, dtype=torch.bool)
        relation = relation.masked_fill(diagonal, 1)
        relation = relation * (active[:, :, None] & active[:, None, :])
        prior = (components[:, :-1].transpose(1, 2) @ relation).float()
        prior = (prior.repeat_interleave(3, dim=-1) + EPS).log()

        q, k, v = self.query(seq), self.key(tokens.to(seq.dtype)), self.value(tokens.to(seq.dtype))
        scores = (q @ k.transpose(1, 2)) / math.sqrt(q.size(-1)) + prior
        context = _masked_softmax(scores, token_valid[:, None]).to(v.dtype) @ v
        gate = ((1 - components[:, -1:]) * reliability).detach() * valid
        gate = gate.transpose(1, 2) * token_valid.any(dim=1)[:, None, None]
        update = self.project(context) * gate.to(seq.dtype)
        return (seq + self.gate.to(seq.dtype) * update).transpose(1, 2).reshape_as(feature)
