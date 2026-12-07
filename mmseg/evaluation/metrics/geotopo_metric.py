"""GeoTopo paper §5.2: Euclidean b-F1 and per-tile metre HD95."""

import csv
from pathlib import Path

import numpy as np
from mmengine.evaluator import BaseMetric

from mmseg.registry import METRICS
from .coastline_utils import (boundary_distance_samples, confusion_matrix,
                              hd95_from_distances, metrics_from_confusion)


@METRICS.register_module()
class GeoTopoMetric(BaseMetric):
    default_prefix = None

    def __init__(self, output_dir=None, cloud_groups=True):
        super().__init__(collect_device='cpu')
        self.output_dir = output_dir
        self.cloud_groups = cloud_groups

    def process(self, data_batch, data_samples):
        for sample in data_samples:
            pred = sample['pred_sem_seg']['data'][0].detach().cpu().numpy()
            gt = sample['gt_sem_seg']['data'][0].detach().cpu().numpy()
            matrix, valid = confusion_matrix(pred, gt)
            pred_dist, gt_dist = boundary_distance_samples(pred, gt)
            pred_n, gt_n = pred_dist.size, gt_dist.size
            both = bool(pred_n and gt_n)
            pixel_size = sample.get('pixel_size_m', None)
            if pixel_size != 10.:
                raise ValueError('GeoTopoMetric requires verified 10 m pixels.')
            self.results.append(dict(
                tile_id=sample.get('tile_id', ''), region=sample.get('region', ''),
                cloud_fraction=sample.get('cloud_fraction', None),
                confusion=matrix, valid_pixels=valid,
                pred_boundary=int(pred_n), gt_boundary=int(gt_n),
                matched_pred=int((pred_dist <= 20. / pixel_size).sum()),
                matched_gt=int((gt_dist <= 20. / pixel_size).sum()),
                boundary_failure=bool(pred_n) != bool(gt_n),
                HD95_m=hd95_from_distances(pred_dist, gt_dist) * pixel_size if both else None))

    @staticmethod
    def _summarize(rows):
        region_metrics = metrics_from_confusion(sum(row['confusion'] for row in rows))
        pred_n = sum(row['pred_boundary'] for row in rows)
        gt_n = sum(row['gt_boundary'] for row in rows)
        p = sum(row['matched_pred'] for row in rows) / pred_n if pred_n else 0.
        r = sum(row['matched_gt'] for row in rows) / gt_n if gt_n else 0.
        any_boundary = sum(bool(row['pred_boundary'] or row['gt_boundary']) for row in rows)
        failures = sum(row['boundary_failure'] for row in rows)
        hd = [row['HD95_m'] for row in rows if row['HD95_m'] is not None]
        return dict(**region_metrics,
                    bF1=200 * p * r / (p + r) if p + r else (0. if any_boundary else float('nan')),
                    HD95_m_median=float(np.median(hd)) if hd else float('nan'),
                    HD95_m_mean=float(np.mean(hd)) if hd else float('nan'),
                    HD95_count=len(hd), boundary_tiles=any_boundary,
                    boundary_failures=failures,
                    boundary_failure_rate=failures / any_boundary if any_boundary else float('nan'),
                    valid_pixels=sum(row['valid_pixels'] for row in rows), tiles=len(rows))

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
                        'boundary_failure', 'HD95_m')
            with (output / 'evaluation_per_tile.csv').open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=per_tile, extrasaction='ignore')
                writer.writeheader()
                writer.writerows(results)
        return overall
