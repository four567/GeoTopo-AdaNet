#!/usr/bin/env python3
"""Validate the portable Sentinel-2 manifest before running MMSegmentation."""

import argparse
import csv
from collections import Counter
from pathlib import Path


REQUIRED_COLUMNS = {
    'domain', 'region', 'subset', 'scene', 'patch', 'row', 'column', 'label'
}
EXPECTED_SPLITS = {
    'source_train': 'source',
    'source_val': 'source',
    'source_test': 'source',
    'target_train': 'target',
    'target_val': 'target',
    'target_test': 'target',
}
LABELED_SPLITS = set(EXPECTED_SPLITS).difference({'target_train'})
EXPECTED_REGIONS = {'R01', 'R02', 'R03'}


def relative_path(value: str, field: str, row_number: int) -> Path:
    path = Path(value)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError(
            f'row {row_number}: {field} must be a safe relative path: '
            f'{value!r}')
    return path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', default='sentinel2data')
    parser.add_argument('--manifest', default='patch_manifest.csv')
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_root = Path(args.data_root)
    manifest_path = relative_path(args.manifest, 'manifest', 0)
    manifest_path = data_root / manifest_path
    if not manifest_path.is_file():
        raise FileNotFoundError(f'manifest not found: {manifest_path}')

    counts = Counter()
    missing = []
    target_train_with_label = []
    invalid_rows = []
    seen_samples = set()
    scene_splits = {}
    with manifest_path.open(newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        missing_columns = REQUIRED_COLUMNS.difference(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(f'missing columns: {sorted(missing_columns)}')

        for row_number, row in enumerate(reader, start=2):
            subset = row['subset']
            domain = row['domain']
            region = row['region']
            counts[subset] += 1
            if subset not in EXPECTED_SPLITS:
                invalid_rows.append((row_number, f'unknown subset {subset!r}'))
            elif domain != EXPECTED_SPLITS[subset]:
                invalid_rows.append((
                    row_number,
                    f'{subset!r} must belong to {EXPECTED_SPLITS[subset]!r}'))
            if region not in EXPECTED_REGIONS:
                invalid_rows.append((row_number, f'unknown region {region!r}'))

            sample_key = (domain, region, subset, row['patch'])
            if sample_key in seen_samples:
                invalid_rows.append((row_number, 'duplicate manifest sample'))
            seen_samples.add(sample_key)

            scene_key = (domain, region, row['scene'])
            previous_split = scene_splits.setdefault(scene_key, subset)
            if previous_split != subset:
                invalid_rows.append((
                    row_number,
                    f'scene crosses fixed splits: {previous_split!r} and '
                    f'{subset!r}'))
            try:
                int(row['row'])
                int(row['column'])
            except ValueError:
                invalid_rows.append((row_number, 'row/column must be integer'))
            image_value = row.get('image', '').strip()
            if not image_value:
                image_value = str(
                    Path(row['domain']) / row['region'] / row['subset'] /
                    'images' / row['patch'])
            image_path = data_root / relative_path(image_value, 'image',
                                                   row_number)
            if not image_path.is_file():
                missing.append((row_number, 'image', str(image_path)))

            label_value = row['label'].strip()
            if subset == 'target_train' and label_value:
                target_train_with_label.append(row_number)
            if label_value:
                label_path = data_root / relative_path(label_value, 'label',
                                                       row_number)
                if not label_path.is_file():
                    missing.append((row_number, 'label', str(label_path)))
            elif subset in LABELED_SPLITS:
                missing.append((row_number, 'label', '<empty>'))

    if target_train_with_label:
        raise ValueError(
            'target_train must remain unlabeled; non-empty labels at rows '
            f'{target_train_with_label[:10]}')
    absent_splits = set(EXPECTED_SPLITS).difference(counts)
    if absent_splits:
        raise ValueError(f'manifest is missing splits: {sorted(absent_splits)}')
    if invalid_rows:
        preview = '\n'.join(
            f'  row {row}: {reason}' for row, reason in invalid_rows[:20])
        raise ValueError(
            f'{len(invalid_rows)} invalid manifest rows:\n{preview}')
    if missing:
        preview = '\n'.join(
            f'  row {row}: missing {kind}: {path}'
            for row, kind, path in missing[:20])
        raise FileNotFoundError(
            f'{len(missing)} referenced files are missing:\n{preview}')

    print(f'OK: {sum(counts.values())} manifest rows')
    for subset, count in sorted(counts.items()):
        print(f'  {subset}: {count}')
    print('OK: all paths are relative and all referenced files exist')
    print('OK: target_train has no label paths')
    print('OK: scenes never cross the fixed train/val/test split boundaries')
    print('NOTE: manifest has no geospatial extent columns; Source/Target '
          'non-overlap must be guaranteed when the manifest is produced')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
