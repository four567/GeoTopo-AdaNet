#!/usr/bin/env python3
"""Convert Cloud_SLSD's fixed split files to the generic segmentation schema.

No split is created or changed.  Target rows are expanded from the crop-level
``split_manifest.csv`` using the three actual cloud variants in ``metadata.csv``.
All emitted image/label paths are relative to the *project root* and contain
the directory name ``Cloud_SLSD``; source files are never copied or changed.
"""

import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path


FIELDS = ('domain', 'region', 'subset', 'scene', 'patch', 'row', 'column',
          'cloud', 'image', 'label')
SPLITS = {
    'source_train': 'source', 'source_val': 'source',
    'source_test': 'source', 'target_train': 'target',
    'target_val': 'target', 'target_test': 'target'
}
CLOUD_LEVELS = {'thin', 'medium', 'heavy'}
CROP_SUFFIX = re.compile(r'_r(?P<row>\d+)_c(?P<column>\d+)$')


def _read_csv(path, required):
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        missing = set(required).difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f'{path}: missing columns {sorted(missing)}')
        return list(reader)


def _crop_position(crop):
    match = CROP_SUFFIX.search(crop)
    if match is None:
        raise ValueError(f'cannot read row/column from crop {crop!r}')
    return int(match['row']), int(match['column'])


def _file_paths(root, dirname, domain, region, subset, filename, labeled):
    if not filename or Path(filename).name != filename:
        raise ValueError(f'invalid sample filename {filename!r}')
    relative_dir = Path(dirname) / domain / region / subset
    image_rel = relative_dir / 'images' / filename
    label_rel = relative_dir / 'labels' / filename if labeled else None
    # Verify against the original dataset, not against a possibly absent
    # project-root copy of Cloud_SLSD.
    image_path = root / domain / region / subset / 'images' / filename
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    if label_rel is not None:
        label_path = root / domain / region / subset / 'labels' / filename
        if not label_path.is_file():
            raise FileNotFoundError(label_path)
    return image_rel.as_posix(), label_rel.as_posix() if label_rel else ''


def build_rows(root, dirname):
    split_rows = _read_csv(
        root / 'split_manifest.csv',
        ('original_name', 'scene_id', 'crop', 'domain', 'region', 'subset',
         'new_name', 'label_available'))
    metadata_rows = _read_csv(
        root / 'metadata.csv',
        ('original_name', 'synthetic_name', 'scene_id', 'crop_row',
         'crop_col', 'cloud_level', 'region', 'subset', 'label_available'))

    rows = []
    target_crops = {}
    scene_splits = defaultdict(set)
    source_scenes, target_scenes = set(), set()
    for raw in split_rows:
        domain, region, subset = (raw['domain'], raw['region'], raw['subset'])
        scene = raw['scene_id']
        if subset not in SPLITS or SPLITS[subset] != domain:
            raise ValueError(f'invalid domain/subset in {raw}')
        if region not in {'R01', 'R02', 'R03'}:
            raise ValueError(f'invalid region in {raw}')
        row, column = _crop_position(raw['crop'])
        scene_splits[(domain, scene)].add(subset)
        (source_scenes if domain == 'source' else target_scenes).add(scene)
        key = (scene, raw['crop'], region, subset)
        if domain == 'target':
            if key in target_crops:
                raise ValueError(f'duplicate target crop: {key}')
            target_crops[key] = raw
            if raw['new_name']:
                raise ValueError(f'target crop unexpectedly has a filename: {key}')
            continue
        if raw['label_available'].lower() != 'true':
            raise ValueError(f'source label missing for {key}')
        image, label = _file_paths(
            root, dirname, domain, region, subset, raw['new_name'], True)
        rows.append(dict(
            domain=domain, region=region, subset=subset, scene=scene,
            patch=raw['new_name'], row=row, column=column, cloud='',
            image=image, label=label))

    if source_scenes & target_scenes:
        raise ValueError('source and target scene IDs overlap')
    crossing = {key: sorted(value) for key, value in scene_splits.items()
                if len(value) != 1}
    if crossing:
        raise ValueError(f'scenes cross fixed splits: {crossing}')

    variants = defaultdict(set)
    seen_target_images = set()
    for raw in metadata_rows:
        region, subset, scene = (raw['region'], raw['subset'], raw['scene_id'])
        if subset not in ('target_train', 'target_val', 'target_test'):
            raise ValueError(f'metadata has non-target subset: {subset}')
        cloud = raw['cloud_level']
        if cloud not in CLOUD_LEVELS:
            raise ValueError(f'unknown cloud level: {cloud}')
        row, column = int(raw['crop_row']), int(raw['crop_col'])
        crop = f'{Path(raw["original_name"]).stem}_r{row:05d}_c{column:05d}'
        key = (scene, crop, region, subset)
        if key not in target_crops:
            raise ValueError(f'metadata target crop not in fixed split: {key}')
        if (row, column) != _crop_position(target_crops[key]['crop']):
            raise ValueError(f'crop coordinate mismatch: {key}')
        labeled = subset != 'target_train'
        if (raw['label_available'].lower() == 'true') != labeled:
            raise ValueError(f'target label availability mismatch: {key}')
        filename = raw['synthetic_name']
        if filename in seen_target_images:
            raise ValueError(f'duplicate target image: {filename}')
        seen_target_images.add(filename)
        image, label = _file_paths(
            root, dirname, 'target', region, subset, filename, labeled)
        variants[key].add(cloud)
        rows.append(dict(
            domain='target', region=region, subset=subset, scene=scene,
            patch=filename, row=row, column=column, cloud=cloud,
            image=image, label=label))

    if set(variants) != set(target_crops):
        raise ValueError('metadata does not cover every target crop')
    bad_variants = {key: sorted(value) for key, value in variants.items()
                    if value != CLOUD_LEVELS}
    if bad_variants:
        raise ValueError(f'target crop missing a cloud level: {bad_variants}')
    for region in ('R01', 'R02', 'R03'):
        label_dir = root / 'target' / region / 'target_train' / 'labels'
        if label_dir.exists():
            raise ValueError(f'target_train must not expose labels: {label_dir}')

    rows.sort(key=lambda item: (
        item['domain'], item['region'], item['subset'], item['scene'],
        item['row'], item['column'], item['cloud'], item['patch']))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', default='Cloud_SLSD',
                        help='path to the existing Cloud_SLSD directory')
    parser.add_argument('--output',
                        default='configs/sentinel2/cloud_slsd_manifest.csv')
    parser.add_argument('--overwrite', action='store_true',
                        help='explicitly replace an existing generated manifest')
    args = parser.parse_args()
    root = Path(args.data_root)
    if root.name != 'Cloud_SLSD':
        raise ValueError('the dataset directory must be named Cloud_SLSD')
    rows = build_rows(root, root.name)
    output = Path(args.output)
    if output.exists() and not args.overwrite:
        raise FileExistsError(f'{output} exists; use --overwrite deliberately')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {len(rows)} rows to {output}')
    for subset, count in sorted(Counter(row['subset'] for row in rows).items()):
        print(f'  {subset}: {count}')
    print('Verified original files, fixed scene splits, three cloud variants, '
          'and no target_train label paths')


if __name__ == '__main__':
    main()
