#!/usr/bin/env python3
"""Check actual GeoTopo raster metadata and separation before training."""

import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path


def _separation(a, b):
    dx = max(a.left - b.right, b.left - a.right, 0.)
    dy = max(a.bottom - b.top, b.bottom - a.top, 0.)
    return math.hypot(dx, dy)


def _check_buffer(footprints, min_gap):
    # Cell buckets restrict comparisons to nearby rectangles in each region.
    cell_size = max(5120., min_gap)
    buckets = defaultdict(list)
    for row, box in footprints:
        region = row['region']
        split = row['split']
        x0, x1 = math.floor(box.left / cell_size), math.floor(box.right / cell_size)
        y0, y1 = math.floor(box.bottom / cell_size), math.floor(box.top / cell_size)
        candidates = set()
        for x in range(x0 - 1, x1 + 2):
            for y in range(y0 - 1, y1 + 2):
                candidates.update(buckets[region, x, y])
        for peer_id, peer_split, peer_box in candidates:
            if peer_split != split:
                distance = _separation(box, peer_box)
                if distance + 1e-6 < min_gap:
                    raise ValueError(
                        f'{region}: {row["pair_id"]} ({split}) and {peer_id} '
                        f'({peer_split}) are {distance:.2f} m apart, need {min_gap:g} m.')
        entry = (row['pair_id'], split, box)
        for x in range(x0, x1 + 1):
            for y in range(y0, y1 + 1):
                buckets[region, x, y].append(entry)


def validate(data_root, manifest):
    path = Path(data_root).resolve() / manifest
    if not path.is_file():
        raise FileNotFoundError(f'GeoTopo pair manifest not found: {path}')

    import rasterio
    from rasterio.errors import RasterioError

    from mmseg.datasets.geotopo_manifest import (GeoTopoManifestDataset,
                                                check_label_grid, l2a_grid)

    root, rows = GeoTopoManifestDataset.read_manifest(data_root, manifest)
    footprints = []
    region_crs = {}
    counts = Counter()
    for row in rows:
        pair_id, split, region = row['pair_id'], row['split'], row['region']
        try:
            with rasterio.open(root / row['source_image']) as src:
                grid, bounds = l2a_grid(src), src.bounds
            with rasterio.open(root / row['target_image']) as target:
                if l2a_grid(target) != grid:
                    raise ValueError('Source and Target raster grids differ.')
            height, width = grid[-2:]
            if ((split == 'train' and min(height, width) < 512) or
                    (split != 'train' and (height, width) != (512, 512))):
                raise ValueError(f'Invalid image shape for {split}: {(height, width)}.')
            if region_crs.setdefault(region, grid[0]) != grid[0]:
                raise ValueError('Use one projected CRS per region for the buffer check.')
            required = 'target_label' if split == 'test' else 'source_label'
            if not row[required]:
                raise ValueError(f'Missing {required}.')
            for key in ('source_label', 'target_label'):
                if row[key]:
                    with rasterio.open(root / row[key]) as label:
                        check_label_grid(label, grid)
        except (ValueError, RasterioError) as error:
            raise ValueError(f'{pair_id}: {error}') from error
        footprints.append((row, bounds))
        counts[region, split] += 1
    missing = {'train', 'val', 'test'} - {row['split'] for row in rows}
    if missing:
        raise ValueError(f'Missing required splits: {sorted(missing)}.')
    _check_buffer(footprints, 1280.)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', default='.')
    parser.add_argument('--manifest', default='pair_manifest.csv')
    args = parser.parse_args()
    try:
        counts = validate(args.data_root, args.manifest)
    except (OSError, ValueError) as error:
        parser.exit(1, f'{error}\n')
    for (region, split), count in sorted(counts.items()):
        print(f'{region} {split}: {count} pairs')
    print(f'{sum(counts.values())} pairs passed metadata and within-region footprint checks.')


if __name__ == '__main__':
    main()
