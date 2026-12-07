# Copyright (c) OpenMMLab. All rights reserved.
"""Minimal EMA teacher-student wrapper for segmentation UDA."""

import copy
from typing import List

import torch
import torch.nn.functional as F
from torch import Tensor

from mmseg.registry import MODELS
from mmseg.utils import OptSampleList, SampleList
from .base import BaseSegmentor


@MODELS.register_module()
class EMATeacherStudent(BaseSegmentor):
    """Train the existing segmentor with Source CE and Target pseudo-label CE.

    This class wraps, rather than reimplements, the configured MMSeg
    segmentor. Validation and test predictions always come from ``student``.
    The teacher is a gradient-free exponential moving average of that exact
    network.
    """

    def __init__(self,
                 student: dict,
                 data_preprocessor: dict,
                 confidence_threshold: float = 0.95,
                 ignore_index: int = 255,
                 lambda_u: float = 1.0,
                 warmup_steps: int = 4000,
                 ema_decay: float = 0.999,
                 init_cfg=None,
                 warmup_start: int = 0,
                 exclude_unobserved: bool = False) -> None:
        super().__init__(
            data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        if not 0 <= confidence_threshold <= 1:
            raise ValueError('confidence_threshold must be in [0, 1].')
        if not 0 <= ema_decay < 1:
            raise ValueError('ema_decay must be in [0, 1).')
        if warmup_steps < 0 or warmup_start < 0:
            raise ValueError('warmup_steps and warmup_start must be non-negative.')

        # The first model construction is the student, preserving the exact
        # random initialization sequence used by the source-only baseline.
        self.student = MODELS.build(student)
        self.teacher = copy.deepcopy(self.student)
        self.confidence_threshold = confidence_threshold
        self.ignore_index = ignore_index
        self.lambda_u = lambda_u
        self.warmup_steps = warmup_steps
        self.warmup_start = warmup_start
        self.exclude_unobserved = exclude_unobserved
        self.ema_decay = ema_decay
        self.register_buffer('_ema_step', torch.zeros((), dtype=torch.long))
        self._freeze_teacher()

        self.align_corners = self.student.align_corners
        self.num_classes = self.student.num_classes
        self.out_channels = self.student.out_channels

    def _freeze_teacher(self) -> None:
        self.teacher.requires_grad_(False)
        self.teacher.eval()

    def init_weights(self) -> None:
        """Initialize only the student, then make an identical teacher."""
        self.student.init_weights()
        self.teacher.load_state_dict(self.student.state_dict(), strict=True)
        self._freeze_teacher()

    def train(self, mode: bool = True):
        super().train(mode)
        self.teacher.eval()
        return self

    @torch.no_grad()
    def _update_teacher(self) -> None:
        student_parameters = dict(self.student.named_parameters())
        for name, teacher_parameter in self.teacher.named_parameters():
            student_parameter = student_parameters[name]
            teacher_parameter.mul_(self.ema_decay).add_(
                student_parameter.detach(), alpha=1 - self.ema_decay)

        student_buffers = dict(self.student.named_buffers())
        for name, teacher_buffer in self.teacher.named_buffers():
            student_buffer = student_buffers[name].detach()
            if teacher_buffer.is_floating_point():
                teacher_buffer.mul_(self.ema_decay).add_(
                    student_buffer, alpha=1 - self.ema_decay)
            else:
                teacher_buffer.copy_(student_buffer)
        self._ema_step.add_(1)

    def _unsupervised_weight(self) -> float:
        completed = int(self._ema_step.item())
        if self.warmup_start:
            if completed <= self.warmup_start:
                return 0.
            elapsed = completed - self.warmup_start
        else:
            elapsed = completed + 1
        if self.warmup_steps == 0:
            return float(self.lambda_u)
        progress = min(elapsed / self.warmup_steps, 1.0)
        return float(self.lambda_u) * progress

    def _uda_losses(self, batch: dict) -> dict:
        source = batch['source']
        target = batch['target']
        source_losses = self.student.loss(source['inputs'],
                                          source['data_samples'])
        losses = {
            f'source.{name}': value
            for name, value in source_losses.items()
        }
        weight = self._unsupervised_weight()
        if not weight:
            zero = source['inputs'].new_zeros(())
            losses.update({'target.loss_pseudo': zero,
                           'target.pseudo_coverage': zero,
                           'target.lambda_u': zero})
            return losses

        weak_inputs = target['weak_inputs']
        strong_inputs = target['strong_inputs']
        with torch.no_grad():
            self.teacher.eval()
            teacher_logits = self.teacher._forward(weak_inputs, None)
            teacher_logits = F.interpolate(
                teacher_logits,
                size=weak_inputs.shape[-2:],
                mode='bilinear',
                align_corners=self.teacher.align_corners)
            confidence, pseudo_label = torch.softmax(
                teacher_logits, dim=1).max(dim=1)
            pseudo_label[confidence < self.confidence_threshold] = (
                self.ignore_index)
            # Padded pixels are not target observations and must never become
            # pseudo supervision, regardless of teacher confidence.
            for index, sample in enumerate(target['data_samples']):
                left, right, top, bottom = sample.metainfo.get(
                    'padding_size', (0, 0, 0, 0))
                if self.exclude_unobserved and 'observed_mask' in sample:
                    observed = sample.observed_mask.data[0].bool()
                    observed = F.pad(observed, (left, right, top, bottom))
                    pseudo_label[index].masked_fill_(~observed, self.ignore_index)
                if top:
                    pseudo_label[index, :top, :] = self.ignore_index
                if bottom:
                    pseudo_label[index, -bottom:, :] = self.ignore_index
                if left:
                    pseudo_label[index, :, :left] = self.ignore_index
                if right:
                    pseudo_label[index, :, -right:] = self.ignore_index

        student_logits = self.student._forward(strong_inputs, None)
        student_logits = F.interpolate(
            student_logits,
            size=strong_inputs.shape[-2:],
            mode='bilinear',
            align_corners=self.student.align_corners)
        valid = pseudo_label != self.ignore_index
        pixel_loss = F.cross_entropy(
            student_logits,
            pseudo_label,
            reduction='none',
            ignore_index=self.ignore_index)
        if valid.any():
            target_loss = pixel_loss[valid].mean()
        else:
            # Keep a differentiable zero if no pixel passes the threshold.
            target_loss = student_logits.sum() * 0.0

        losses['target.loss_pseudo'] = target_loss * weight
        losses['target.pseudo_coverage'] = valid.float().mean().detach()
        losses['target.lambda_u'] = student_logits.new_tensor(weight)
        return losses

    def train_step(self, data: dict, optim_wrapper) -> dict:
        """Update the student once, then update the teacher exactly once."""
        batch = self.data_preprocessor(data, True)
        with optim_wrapper.optim_context(self):
            losses = self._uda_losses(batch)
        parsed_loss, log_vars = self.parse_losses(losses)
        optim_wrapper.update_params(parsed_loss)
        self._update_teacher()
        return log_vars

    def extract_feat(self, inputs: Tensor) -> List[Tensor]:
        return self.student.extract_feat(inputs)

    def encode_decode(self, inputs: Tensor,
                      batch_img_metas: List[dict]) -> Tensor:
        return self.student.encode_decode(inputs, batch_img_metas)

    def loss(self, inputs: Tensor, data_samples: SampleList) -> dict:
        return self.student.loss(inputs, data_samples)

    def predict(self,
                inputs: Tensor,
                data_samples: OptSampleList = None) -> SampleList:
        return self.student.predict(inputs, data_samples)

    def _forward(self,
                 inputs: Tensor,
                 data_samples: OptSampleList = None) -> Tensor:
        return self.student._forward(inputs, data_samples)
