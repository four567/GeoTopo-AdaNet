# Copyright (c) OpenMMLab. All rights reserved.
"""Coastal topology, local component relations and topology-sequence reading.

These modules consume *predicted* topology in every forward pass.  Ground-truth
and EMA predictions are never required as model inputs at inference time.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _resize(value, size):
    if value.shape[-2:] == size:
        return value
    return F.interpolate(value, size=size, mode='bilinear', align_corners=False)


def _coordinates(size, device, dtype):
    height, width = size
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, height, device=device, dtype=dtype),
        torch.linspace(-1, 1, width, device=device, dtype=dtype),
        indexing='ij')
    return torch.stack((xx, yy), dim=0)


class CoastalTopology(nn.Module):
    """Predict topology and spatially compact, adaptive component slots."""

    def __init__(self, in_channels=128, channels=128, max_components=8):
        super().__init__()
        self.max_components = max_components
        self.predictor = nn.Sequential(
            nn.Conv2d(in_channels, channels, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(channels, max_components + 7, 1))

    def forward(self, feature):
        logits = self.predictor(feature)
        boundary_logit = logits[:, 0:1]
        boundary = boundary_logit.sigmoid()
        distance = logits[:, 1:2].tanh()
        orientation = F.normalize(logits[:, 2:4], dim=1, eps=1e-6)
        coarse_probability = logits[:, 4:6].softmax(dim=1)
        confidence = coarse_probability.amax(dim=1, keepdim=True)
        entropy = -(coarse_probability *
                    coarse_probability.clamp_min(1e-6).log()).sum(
                        dim=1, keepdim=True) / math.log(2)
        # This is a bounded, inference-available gate.  The M1 0.95 teacher
        # threshold remains the separate pseudo-label *loss* mask.
        reliability = 0.25 + 0.75 * confidence * (1 - entropy)

        slot_logits = logits[:, 6:6 + self.max_components]
        void_logit = logits[:, 6 + self.max_components:]
        batch, _, height, width = slot_logits.shape
        coords = _coordinates((height, width), feature.device,
                              feature.dtype).unsqueeze(0)
        initial = slot_logits.softmax(dim=1)
        mass = initial * boundary * reliability
        centre = torch.einsum('bkhw,bdhw->bkd', mass, coords) / (
            mass.flatten(2).sum(dim=-1, keepdim=True) + 1e-6)
        squared_distance = ((coords[:, None] - centre[:, :, :, None,
                                                      None])**2).sum(dim=2)
        spatial_logits = slot_logits - 4.0 * squared_distance
        support = spatial_logits.softmax(dim=1)
        coast_logits = spatial_logits + (boundary * reliability + 1e-6).log()
        void_logit = void_logit + (1 - boundary * reliability + 1e-6).log()
        assignment = torch.cat((coast_logits, void_logit), dim=1).softmax(
            dim=1)[:, :self.max_components]
        component_mass = assignment.flatten(2).sum(dim=-1)
        # No fixed number of active slots and no equal-area pressure.
        activity = component_mass / (component_mass + 4.0)
        centre = torch.einsum('bkhw,bdhw->bkd', assignment, coords) / (
            component_mass[..., None] + 1e-6)
        orient = torch.einsum('bkhw,bdhw->bkd', assignment, orientation) / (
            component_mass[..., None] + 1e-6)
        orient = F.normalize(orient, dim=-1, eps=1e-6)
        return dict(
            boundary_logit=boundary_logit,
            boundary=boundary,
            distance=distance,
            orientation=orientation,
            coarse_logits=logits[:, 4:6],
            reliability=reliability,
            support=support,
            assignment=assignment,
            activity=activity,
            centre=centre,
            component_orientation=orient)


def component_tokens(feature, state):
    """Pool ordered sea/coast/land tokens and return per-pixel write weights.

    A coastal slot can gather nearby sea and land context even though its
    strict coast assignment is suppressed away from the boundary.
    """
    size = feature.shape[-2:]
    boundary = _resize(state['boundary'], size)
    distance = _resize(state['distance'], size)
    reliability = _resize(state['reliability'], size)
    support = _resize(state['support'], size)
    assignment = _resize(state['assignment'], size)
    near_coast = torch.exp(-3.0 * distance.abs())
    sea = (1 - boundary) * torch.sigmoid(-distance / 0.15)
    land = (1 - boundary) * torch.sigmoid(distance / 0.15)
    zone = torch.stack((sea, boundary, land), dim=2)
    regional_support = torch.stack((support, assignment, support), dim=2)
    weights = (regional_support * zone * reliability[:, None] *
               near_coast[:, None] * state['activity'][:, :, None, None,
                                                       None])
    numerator = torch.einsum('bkzhw,bchw->bkzc', weights, feature)
    denominator = weights.flatten(3).sum(dim=-1)[..., None]
    tokens = numerator / (denominator + 1e-6)
    return tokens, weights, near_coast * reliability


class CACRCA(nn.Module):
    """Local component relation propagation after SegFormer feature fusion."""

    def __init__(self, channels=256, token_dim=128, num_heads=4,
                 gate_limit=0.1):
        super().__init__()
        self.project = nn.Conv2d(channels, token_dim, 1)
        self.intra = nn.MultiheadAttention(
            token_dim, num_heads, batch_first=True)
        self.neighbour_query = nn.Linear(token_dim, token_dim)
        self.neighbour_key = nn.Linear(token_dim, token_dim)
        self.neighbour_value = nn.Linear(token_dim, token_dim)
        self.out = nn.Conv2d(token_dim, channels, 1)
        self.gate_limit = gate_limit
        self.gate_raw = nn.Parameter(torch.zeros(()))
        self.token_dim = token_dim

    def forward(self, feature, state):
        projected = self.project(feature)
        tokens, weights, coastal_gate = component_tokens(projected, state)
        batch, count, _, dim = tokens.shape
        # The ordered relation is sea <-> coast <-> land, not sea <-> land.
        relation_mask = tokens.new_zeros((3, 3))
        relation_mask[0, 2] = relation_mask[2, 0] = -1e4
        grouped = tokens.reshape(batch * count, 3, dim)
        message, _ = self.intra(
            grouped, grouped, grouped, attn_mask=relation_mask,
            need_weights=False)
        related = (grouped + message).reshape(batch, count, 3, dim)

        coast = related[:, :, 1]
        centres = state['centre']
        orient = state['component_orientation']
        separation = torch.cdist(centres, centres)
        direction = torch.bmm(orient, orient.transpose(1, 2))
        eye = torch.eye(count, device=feature.device, dtype=torch.bool)
        adjacent = ((separation < 0.45) & (direction > 0) & ~eye[None] &
                    (state['activity'][:, :, None] > 0.1) &
                    (state['activity'][:, None, :] > 0.1))
        scores = torch.bmm(self.neighbour_query(coast),
                           self.neighbour_key(coast).transpose(1, 2))
        scores = scores / math.sqrt(self.token_dim)
        attention = scores.masked_fill(~adjacent, -1e4).softmax(dim=-1)
        attention = attention * adjacent.to(attention.dtype)
        attention = attention / (attention.sum(dim=-1, keepdim=True) + 1e-6)
        neighbour = torch.bmm(attention, self.neighbour_value(coast))
        related = torch.stack((related[:, :, 0], coast + neighbour,
                               related[:, :, 2]), dim=2)

        spatial = torch.einsum('bkzhw,bkzc->bchw', weights, related)
        spatial = spatial / (weights.sum(dim=(1, 2), keepdim=False)[:, None] +
                             1e-6)
        update = self.out(spatial) * coastal_gate
        return feature + self.gate_limit * self.gate_raw.tanh() * update


class TopologySequenceAlignment(nn.Module):
    """Topology tokens read local MiT sequences and write back at F2/F3."""

    def __init__(self, in_channels=(128, 320), token_dim=128,
                 gate_limit=0.1, neighbourhood_radius=0.5):
        super().__init__()
        self.to_token = nn.ModuleList(
            [nn.Conv2d(c, token_dim, 1) for c in in_channels])
        self.from_token = nn.ModuleList(
            [nn.Conv2d(token_dim, c, 1) for c in in_channels])
        self.query = nn.ModuleList([nn.Linear(token_dim, token_dim)
                                    for _ in in_channels])
        self.key = nn.ModuleList([nn.Linear(token_dim, token_dim)
                                  for _ in in_channels])
        self.value = nn.ModuleList([nn.Linear(token_dim, token_dim)
                                    for _ in in_channels])
        self.read_out = nn.ModuleList([nn.Linear(token_dim, token_dim)
                                       for _ in in_channels])
        self.gate_raw = nn.Parameter(torch.zeros(len(in_channels)))
        self.gate_limit = gate_limit
        self.neighbourhood_radius = neighbourhood_radius
        self.token_dim = token_dim

    def forward(self, features, state):
        outputs = list(features)
        for index, level in enumerate((1, 2)):
            feature = outputs[level]
            projected = self.to_token[index](feature)
            tokens, weights, coastal_gate = component_tokens(projected, state)
            batch, _, height, width = projected.shape
            token_flat = tokens.flatten(1, 2)
            sequence = projected.flatten(2).transpose(1, 2)
            support = weights.flatten(1, 2).flatten(2)

            # Restrict read attention by component support and spatial range.
            coords = _coordinates((height, width), feature.device,
                                  feature.dtype).flatten(1).transpose(0, 1)
            centres = state['centre'].repeat_interleave(3, dim=1)
            separation = ((centres[:, :, None] - coords[None, None])**2).sum(
                dim=-1)
            local = separation <= self.neighbourhood_radius**2
            read_bias = support.clamp_min(1e-6).log()
            scores = torch.bmm(self.query[index](token_flat),
                               self.key[index](sequence).transpose(1, 2))
            scores = scores / math.sqrt(self.token_dim)
            scores = scores + read_bias - 4.0 * separation
            scores = scores.masked_fill(~local, -1e4)
            attended = torch.bmm(scores.softmax(dim=-1),
                                 self.value[index](sequence))
            enriched = token_flat + self.read_out[index](attended)

            written = torch.bmm(support.transpose(1, 2), enriched)
            written = written / (support.sum(dim=1)[..., None] + 1e-6)
            written = written.transpose(1, 2).reshape(
                batch, self.token_dim, height, width)
            update = self.from_token[index](written) * coastal_gate
            outputs[level] = (feature + self.gate_limit *
                              self.gate_raw[index].tanh() * update)
        return outputs
