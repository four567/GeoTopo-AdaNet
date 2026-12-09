"""GeoTopo paper §5.2: Global pixel metrics and tile-mean shoreline metrics."""

import csv
from pathlib import Path

import numpy as np
from mmengine.evaluator import BaseMetric

from mmseg.registry import METRICS
from .coastline_utils import (boundary_distance_samples, confusion_matrix,
                              metrics_from_confusion, summarize_tile_boundaries,
                              tile_boundary_metrics)


@METRICS.register_module()
class GeoTopoMetric(BaseMetric):
    default_prefix = None

    def __init__(self, output_dir=None, cloud_groups=True,
                 boundary_tolerance=3):
        super().__init__(collect_device='cpu')
        self.output_dir = output_dir
        self.cloud_groups = cloud_groups
        self.boundary_tolerance = boundary_tolerance

    def process(self, data_batch, data_samples):
        for sample in data_samples:
            pred = sample['pred_sem_seg']['data'][0].detach().cpu().numpy()
            gt = sample['gt_sem_seg']['data'][0].detach().cpu().numpy()
            matrix, valid = confusion_matrix(pred, gt)
            pred_dist, gt_dist = boundary_distance_samples(pred, gt)
            pred_n, gt_n = pred_dist.size, gt_dist.size
            pixel_size = sample.get('pixel_size_m', None)
            if pixel_size != 10.:
                raise ValueError('GeoTopoMetric requires verified 10 m pixels.')
            boundary = tile_boundary_metrics(pred_dist, gt_dist,
                                             self.boundary_tolerance, pixel_size)
            self.results.append(dict(
                tile_id=sample.get('tile_id', ''), region=sample.get('region', ''),
                cloud_fraction=sample.get('cloud_fraction', None),
                confusion=matrix, valid_pixels=valid,
                pred_boundary=int(pred_n), gt_boundary=int(gt_n),
                matched_pred=int((pred_dist <= self.boundary_tolerance).sum()),
                matched_gt=int((gt_dist <= self.boundary_tolerance).sum()),
                boundary_failure=bool(pred_n) != bool(gt_n),
                **boundary))

    @staticmethod
    def _summarize(rows):
        region_metrics = metrics_from_confusion(sum(row['confusion'] for row in rows))
        return dict(**region_metrics, **summarize_tile_boundaries(rows),
                    valid_pixels=sum(row['valid_pixels'] for row in rows),
                    tiles=len(rows))

    @staticmethod
    def _group(value):
        if value is None or value > .45:
            return None
        if value < .10:
            return 'low'
        return 'mid' if value < .25 else 'high'

    def compute_metrics(self, results):
        if not results:
            raise ValueError('No GeoTopo evaluation samples.')
        overall = self._summarize(results)
        if self.output_dir is not None:
            output = Path(self.output_dir)
            output.mkdir(parents=True, exist_ok=True)
            groups = {('Overall', '', ''): results}
            for row in results:
                region = row['region']
                groups.setdefault(('Region', region, ''), []).append(row)
                cloud = self._group(row['cloud_fraction'])
                if self.cloud_groups and cloud is not None:
                    groups.setdefault(('Cloud', '', cloud), []).append(row)
                    groups.setdefault(('RegionCloud', region, cloud), []).append(row)
            fieldnames = ('group_type', 'region', 'cloud_group', *overall)
            with (output / 'evaluation_summary.csv').open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                for (kind, region, cloud), rows in groups.items():
                    writer.writerow(dict(group_type=kind, region=region, cloud_group=cloud,
                                         **self._summarize(rows)))
            per_tile = ('tile_id', 'region', 'cloud_fraction', 'valid_pixels',
                        'pred_boundary', 'gt_boundary', 'matched_pred', 'matched_gt',
                        'boundary_failure', 'bF1', 'ASSD_m', 'HD95_m')
            with (output / 'evaluation_per_tile.csv').open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=per_tile, extrasaction='ignore')
                writer.writeheader()
                writer.writerows(results)
        return overall
