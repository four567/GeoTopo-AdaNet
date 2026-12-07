# Copyright (c) OpenMMLab. All rights reserved.
"""Paper metrics and grouped CSV output for Sentinel-2 sea/land testing."""

import csv
import os
import os.path as osp
from collections import OrderedDict
from typing import Dict, Sequence

import numpy as np
from mmengine.evaluator import BaseMetric

from mmseg.registry import METRICS

from .coastline_utils import (boundary_distance_samples, boundary_f1_counts,
                              confusion_matrix, hd95_from_distances,
                              metrics_from_confusion)


@METRICS.register_module()
class CoastlineMetric(BaseMetric):
    """Compute global sea/land metrics and write grouped/per-tile CSV files.

    All summary metrics are computed from counts accumulated over each
    complete group, rather than by averaging per-tile scores.
    """

    default_prefix = None
    SUMMARY_FIELDS = (
        'group_type', 'group', 'Accuracy', 'mIoU', 'mF1', 'Boundary_F1',
        'b-F1', 'mPA', 'HD95', 'valid_pixels')
    TILE_FIELDS = (
        'tile_id', 'scene', 'region', 'cloud', 'Accuracy', 'mIoU', 'mF1',
        'Boundary_F1', 'b-F1', 'mPA', 'HD95', 'valid_pixels')

    def __init__(self,
                 boundary_tolerance: int = 3,
                 ignore_index: int = 255,
                 output_dir: str = 'work_dirs/sentinel2_test',
                 collect_device: str = 'cpu',
                 prefix: str = None) -> None:
        super().__init__(collect_device=collect_device, prefix=prefix)
        if boundary_tolerance < 0:
            raise ValueError('boundary_tolerance must be non-negative.')
        self.boundary_tolerance = boundary_tolerance
        self.ignore_index = ignore_index
        self.output_dir = output_dir

    @staticmethod
    def _meta(data_sample, key: str, default: str = '') -> str:
        value = data_sample.get(key, default)
        return str(value) if value is not None else default

    def process(self, data_batch: dict,
                data_samples: Sequence[dict]) -> None:
        for data_sample in data_samples:
            prediction = data_sample['pred_sem_seg']['data'].squeeze()
            target = data_sample['gt_sem_seg']['data'].squeeze()
            prediction = prediction.detach().cpu().numpy()
            target = target.detach().cpu().numpy()

            matrix, valid_pixels = confusion_matrix(
                prediction, target, num_classes=2,
                ignore_index=self.ignore_index)
            matched_pred, total_pred, matched_gt, total_gt = (
                boundary_f1_counts(
                    prediction,
                    target,
                    boundary_tolerance=self.boundary_tolerance,
                    ignore_index=self.ignore_index))
            pred_to_gt_distances, gt_to_pred_distances = (
                boundary_distance_samples(
                    prediction, target, ignore_index=self.ignore_index))

            self.results.append(
                dict(
                    confusion=matrix,
                    valid_pixels=valid_pixels,
                    matched_pred=matched_pred,
                    total_pred=total_pred,
                    matched_gt=matched_gt,
                    total_gt=total_gt,
                    pred_to_gt_distances=pred_to_gt_distances,
                    gt_to_pred_distances=gt_to_pred_distances,
                    tile_id=self._meta(data_sample, 'tile_id',
                                       osp.splitext(
                                           osp.basename(
                                               self._meta(
                                                   data_sample,
                                                   'img_path')))[0]),
                    scene=self._meta(data_sample, 'scene'),
                    region=self._meta(data_sample, 'region'),
                    cloud=self._meta(data_sample, 'cloud'),
                ))

    @staticmethod
    def _computed_row(items: Sequence[dict]) -> Dict[str, float]:
        if not items:
            return dict(
                Accuracy=float('nan'),
                mIoU=float('nan'),
                mF1=float('nan'),
                Boundary_F1=float('nan'),
                **{'b-F1': float('nan')},
                mPA=float('nan'),
                HD95=float('nan'),
                valid_pixels=0)
        matrix = np.sum([item['confusion'] for item in items], axis=0)
        metrics = metrics_from_confusion(matrix)
        matched_pred = sum(item['matched_pred'] for item in items)
        total_pred = sum(item['total_pred'] for item in items)
        matched_gt = sum(item['matched_gt'] for item in items)
        total_gt = sum(item['total_gt'] for item in items)
        if total_pred == 0 and total_gt == 0:
            boundary_f1 = 100.0
        elif total_pred == 0 or total_gt == 0:
            boundary_f1 = 0.0
        else:
            precision = matched_pred / total_pred
            recall = matched_gt / total_gt
            boundary_f1 = (2 * precision * recall / (precision + recall) *
                           100 if precision + recall > 0 else 0.0)
        metrics['Boundary_F1'] = boundary_f1
        # Keep the historical column while exposing the requested paper name.
        metrics['b-F1'] = boundary_f1
        pred_to_gt_distances = np.concatenate(
            [item['pred_to_gt_distances'] for item in items])
        gt_to_pred_distances = np.concatenate(
            [item['gt_to_pred_distances'] for item in items])
        metrics['HD95'] = hd95_from_distances(pred_to_gt_distances,
                                              gt_to_pred_distances)
        metrics['valid_pixels'] = sum(item['valid_pixels'] for item in items)
        return metrics

    @staticmethod
    def _write_csv(path: str, fields: Sequence[str], rows: Sequence[dict]):
        with open(path, 'w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def compute_metrics(self, results: list) -> Dict[str, float]:
        if not results:
            raise ValueError('CoastlineMetric received no test samples.')

        per_tile_rows = []
        for item in sorted(
                results,
                key=lambda row: (row['region'], row['cloud'], row['scene'],
                                 row['tile_id'])):
            metrics = self._computed_row([item])
            per_tile_rows.append({
                'tile_id': item['tile_id'],
                'scene': item['scene'],
                'region': item['region'],
                'cloud': item['cloud'],
                **metrics,
            })

        summary_rows = [{
            'group_type': 'Overall',
            'group': 'Overall',
            **self._computed_row(results),
        }]
        group_specs = (
            ('Region', 'region', ('R01', 'R02', 'R03')),
            ('Cloud', 'cloud', ('thin', 'medium', 'heavy')),
        )
        for group_type, key, canonical_order in group_specs:
            present = {item[key] for item in results if item[key]}
            values = list(canonical_order)
            values.extend(sorted(present.difference(values)))
            for value in values:
                group_items = [item for item in results if item[key] == value]
                summary_rows.append({
                    'group_type': group_type,
                    'group': value,
                    **self._computed_row(group_items),
                })

        os.makedirs(self.output_dir, exist_ok=True)
        self._write_csv(
            osp.join(self.output_dir, 'evaluation_summary.csv'),
            self.SUMMARY_FIELDS, summary_rows)
        self._write_csv(
            osp.join(self.output_dir, 'evaluation_per_tile.csv'),
            self.TILE_FIELDS, per_tile_rows)

        overall = summary_rows[0]
        return OrderedDict((key, overall[key]) for key in (
            'Accuracy', 'mIoU', 'mF1', 'Boundary_F1', 'b-F1', 'mPA', 'HD95',
            'valid_pixels'))
