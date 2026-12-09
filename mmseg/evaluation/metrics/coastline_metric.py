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

from .coastline_utils import (boundary_distance_samples, confusion_matrix,
                              metrics_from_confusion, summarize_tile_boundaries,
                              tile_boundary_metrics)


@METRICS.register_module()
class CoastlineMetric(BaseMetric):
    """Compute global sea/land metrics and write grouped/per-tile CSV files.

    Pixel metrics use accumulated confusion matrices. Shoreline metrics
    are arithmetic means of independent per-tile scores.
    """

    default_prefix = None
    SUMMARY_FIELDS = (
        'group_type', 'group', 'Accuracy', 'mIoU', 'mF1', 'Boundary_F1',
        'b-F1', 'mPA', 'ASSD', 'HD95', 'valid_pixels', 'bF1_count',
        'ASSD_count', 'HD95_count', 'boundary_tiles', 'boundary_failures',
        'boundary_failure_rate', 'no_boundary_tiles', 'tiles')
    TILE_FIELDS = (
        'tile_id', 'scene', 'region', 'cloud', 'Accuracy', 'mIoU', 'mF1',
        'Boundary_F1', 'b-F1', 'mPA', 'ASSD', 'HD95', 'valid_pixels',
        'bF1_count', 'ASSD_count', 'HD95_count', 'boundary_tiles',
        'boundary_failures', 'boundary_failure_rate', 'no_boundary_tiles', 'tiles')

    def __init__(self,
                 boundary_tolerance: int = 3,
                 ignore_index: int = 255,
                 output_dir: str = 'work_dirs/sentinel2_test',
                 collect_device: str = 'cpu',
                 prefix: str = None,
                 pixel_size_m: float = 10.) -> None:
        super().__init__(collect_device=collect_device, prefix=prefix)
        if boundary_tolerance < 0:
            raise ValueError('boundary_tolerance must be non-negative.')
        self.boundary_tolerance = boundary_tolerance
        self.ignore_index = ignore_index
        self.output_dir = output_dir
        if not np.isfinite(pixel_size_m) or pixel_size_m <= 0:
            raise ValueError('pixel_size_m must be positive and finite.')
        self.pixel_size_m = pixel_size_m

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
            pred_dist, gt_dist = boundary_distance_samples(
                prediction, target, ignore_index=self.ignore_index)
            boundary = tile_boundary_metrics(
                pred_dist, gt_dist, self.boundary_tolerance, self.pixel_size_m)
            self.results.append(
                dict(
                    confusion=matrix,
                    valid_pixels=valid_pixels,
                    boundary_failure=bool(pred_dist.size) != bool(gt_dist.size),
                    **boundary,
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
        matrix = np.zeros((2, 2), dtype=np.int64)
        for item in items:
            matrix += item['confusion']
        metrics = metrics_from_confusion(matrix)
        boundary = summarize_tile_boundaries(items)
        metrics['Boundary_F1'] = metrics['b-F1'] = boundary['bF1']
        # Historical distance column names retained; both now report metres.
        metrics['ASSD'] = boundary['ASSD_m_mean']
        metrics['HD95'] = boundary['HD95_m_mean']
        for key in ('bF1_count', 'ASSD_count', 'HD95_count', 'boundary_tiles',
                    'boundary_failures', 'boundary_failure_rate', 'no_boundary_tiles'):
            metrics[key] = boundary[key]
        metrics['valid_pixels'] = sum(item['valid_pixels'] for item in items)
        metrics['tiles'] = len(items)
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
            'Accuracy', 'mIoU', 'mF1', 'Boundary_F1', 'b-F1', 'mPA', 'ASSD', 'HD95',
            'valid_pixels', 'bF1_count', 'ASSD_count', 'HD95_count',
            'boundary_tiles', 'boundary_failures', 'boundary_failure_rate',
            'no_boundary_tiles', 'tiles'))
