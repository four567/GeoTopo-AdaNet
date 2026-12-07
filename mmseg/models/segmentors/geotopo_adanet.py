"""GeoTopo-AdaNet student and EMA training wrapper for MMSegmentation."""

import torch
from torch import nn
from torch.nn import functional as F

from mmseg.registry import MODELS
from ..backbones.mit import MixVisionTransformer
from ..decode_heads.segformer_head import SegformerHead
from ..geotopo_layers import EPS, GeoTopoCACR, GeoTopoTSA, ShorelineGeometry
from ..geotopo_losses import inland_mask, source_geometry_loss, source_semantic_loss
from .ema_teacher_student import EMATeacherStudent
from .encoder_decoder import EncoderDecoder


@MODELS.register_module()
class GeoTopoMiT(MixVisionTransformer):
    """Use F1 geometry to update F2/F3 before the next encoder stage."""

    def __init__(self, enable_tsa=True, **kwargs):
        super().__init__(**kwargs)
        self.geometry = ShorelineGeometry(self.embed_dims * self.num_heads[0])
        tsa = nn.ModuleList(GeoTopoTSA(self.embed_dims * self.num_heads[i])
                            for i in (1, 2))
        # Keep decoder initialization independent of the ablation switch.
        self.tsa = tsa if enable_tsa else None

    def forward(self, x, valid=None):
        features, raw = [], []
        for index, layer in enumerate(self.layers):
            x = self.forward_stage(x, layer)
            if index == 0:
                state = self.geometry(x)
            if index in (1, 2):
                raw.append(x)
                if self.tsa is not None:
                    x = self.tsa[index - 1](x, state, valid)
            features.append(x)
        return features, state, raw, valid


@MODELS.register_module()
class GeoTopoSegformerHead(SegformerHead):
    def __init__(self, enable_cacr=True, **kwargs):
        super().__init__(**kwargs)
        cacr = GeoTopoCACR(self.channels)
        self.cacr = cacr if enable_cacr else None

    def forward(self, inputs):
        features, state, _, valid = inputs
        features = self._transform_inputs(features)
        projected = [F.interpolate(conv(feature), size=features[0].shape[-2:],
                                   mode=self.interpolate_mode,
                                   align_corners=self.align_corners)
                     for conv, feature in zip(self.convs, features)]
        fused = self.fusion_conv(torch.cat(projected, dim=1))
        if self.cacr is not None:
            fused = self.cacr(fused, state, valid)
        return self.cls_seg(fused)


def _observed(inputs, samples):
    """Raster observation validity and padding only, independent of GT."""
    masks = torch.ones_like(inputs[:, 0], dtype=torch.bool)
    if samples is None:
        return masks
    for mask, sample in zip(masks, samples):
        shape = sample.metainfo.get('img_shape', mask.shape)[:2]
        if 'observed_mask' in sample:
            mask[:shape[0], :shape[1]] = sample.observed_mask.data[0].bool()
        padding = sample.metainfo.get('img_padding_size',
                                      sample.metainfo.get('padding_size', (0,) * 4))
        left, right, top, bottom = padding
        if left:
            mask[:, :left] = False
        if right:
            mask[:, -right:] = False
        if top:
            mask[:top] = False
        if bottom:
            mask[-bottom:] = False
    return masks


@MODELS.register_module()
class GeoTopoStudent(EncoderDecoder):
    def forward_with_geometry(self, inputs, valid=None):
        encoded = self.backbone(inputs, valid)
        logits = self.decode_head(encoded)
        return logits, encoded[1], encoded[2]

    def extract_feat(self, inputs):
        features, _, _, _ = self.backbone(inputs)
        return features

    def loss(self, inputs, data_samples):
        logits, state, _ = self.forward_with_geometry(
            inputs, _observed(inputs, data_samples))
        labels = torch.stack([sample.gt_sem_seg.data[0] for sample in data_samples])
        return dict(loss_semantic=source_semantic_loss(logits, state['pre_logits'], labels),
                    loss_structure=source_geometry_loss(state, labels))

    def encode_decode(self, inputs, batch_img_metas):
        logits, _, _ = self.forward_with_geometry(inputs)
        return F.interpolate(logits, size=inputs.shape[-2:], mode='bilinear',
                             align_corners=self.align_corners)

    def _forward(self, inputs, data_samples=None):
        logits, _, _ = self.forward_with_geometry(inputs, _observed(inputs, data_samples))
        return logits

    def predict(self, inputs, data_samples=None):
        if self.test_cfg.get('mode', 'whole') != 'whole':
            return super().predict(inputs, data_samples)
        logits = _full_resolution(self._forward(inputs, data_samples), inputs.shape[-2:])
        return self.postprocess_result(logits, data_samples)


def _ramp(step, start, end, peak):
    return peak * min(max((step - start) / (end - start), 0.), 1.)


def _full_resolution(value, size):
    return F.interpolate(value.float(), size=size, mode='bilinear', align_corners=False)


def _alignment_loss(target_features, source_features, weights):
    losses = []
    for target, source in zip(target_features, source_features):
        valid = F.adaptive_avg_pool2d(weights[:, None], target.shape[-2:])[:, 0]
        cosine_distance = 1 - (F.normalize(target.float(), dim=1) *
                               F.normalize(source.detach().float(), dim=1)).sum(1)
        losses.append((cosine_distance * valid).sum() / valid.sum().clamp_min(EPS))
    return torch.stack(losses).mean()


@MODELS.register_module()
class GeoTopoTeacherStudent(EMATeacherStudent):
    """Add structured pseudo-label weights and registered feature alignment."""

    def __init__(self, student, data_preprocessor, confidence_threshold=.968,
                 ema_decay=.999, align_weight=.05, geometry_weight=.1):
        super().__init__(student, data_preprocessor,
                         confidence_threshold=confidence_threshold,
                         ema_decay=ema_decay)
        self.align_weight = align_weight
        self.geometry_weight = geometry_weight

    def _uda_losses(self, batch):
        source, target = batch['source'], batch['target']
        step = int(self._ema_step.item())
        geometry_weight = _ramp(step, 0, 1500, self.geometry_weight)
        unsupervised_weight = _ramp(step, 4000, 8000, 1.)
        align_weight = _ramp(step, 8000, 12000, self.align_weight)
        losses = self.student.loss(source['inputs'], source['data_samples'])
        losses['loss_structure'] = geometry_weight * losses['loss_structure']
        zero = losses['loss_semantic'].detach().new_zeros(())
        losses.update(loss_uda=zero, loss_align=zero, pseudo_coverage=zero,
                      lambda_g=zero.new_tensor(geometry_weight),
                      lambda_u=zero.new_tensor(unsupervised_weight),
                      lambda_a=zero.new_tensor(align_weight))
        if not (unsupervised_weight or align_weight):
            return losses

        strong, weak = target['strong_inputs'], target['weak_inputs']
        size = strong.shape[-2:]
        target_valid = _observed(strong, target['data_samples'])
        student_logits, _, target_features = self.student.forward_with_geometry(
            strong, target_valid)
        student_logits = _full_resolution(student_logits, size)
        with torch.no_grad():
            logits, state, _ = self.teacher.forward_with_geometry(weak, target_valid)
            probability = _full_resolution(logits, size).softmax(dim=1)
            confidence, pseudo = probability.max(dim=1)
            distance_probability = (_full_resolution(state['distance'], size)[:, 0] / .10).sigmoid()
            agreement = 1 - (probability[:, 1] - distance_probability).abs()
            if step >= 8000:
                agreement *= student_logits.argmax(dim=1) == pseudo
            reliability = confidence * agreement
            selected = (confidence >= self.confidence_threshold) & (reliability > .5) & target_valid
            weights = reliability * selected
            pseudo = pseudo.masked_fill(~selected, self.ignore_index)
        pixel_ce = F.cross_entropy(student_logits, pseudo, reduction='none',
                                   ignore_index=self.ignore_index)
        # Normalize within images, including a zero for images with no selection.
        losses['loss_uda'] = unsupervised_weight * (
            (pixel_ce * weights).sum((1, 2)) / weights.sum((1, 2)).clamp_min(EPS)).mean()
        losses['pseudo_coverage'] = selected.float().mean()

        if align_weight:
            source_ids = [sample.metainfo.get('pair_id') for sample in source['data_samples']]
            target_ids = [sample.metainfo.get('pair_id') for sample in target['data_samples']]
            if source_ids != target_ids or any(not pair_id for pair_id in source_ids):
                raise ValueError('Active GeoTopo alignment requires registered source/target pair IDs.')
            with torch.no_grad():
                source_input = source['inputs']
                if source_input.shape != weak.shape:
                    raise ValueError('Registered source and target tensors must share a grid.')
                source_valid = _observed(source_input, source['data_samples'])
                logits, _, source_features = self.teacher.forward_with_geometry(source_input, source_valid)
                source_conf, source_class = _full_resolution(logits, size).softmax(1).max(1)
                target_class = probability.argmax(dim=1)
                align_valid = ((source_class == target_class) &
                               (source_conf >= self.confidence_threshold) &
                               (confidence >= self.confidence_threshold) &
                               inland_mask(source_class, source_valid) &
                               inland_mask(target_class, target_valid))
                align_weights = source_conf * confidence * align_valid
            losses['loss_align'] = align_weight * _alignment_loss(
                target_features, source_features, align_weights)
        return losses
