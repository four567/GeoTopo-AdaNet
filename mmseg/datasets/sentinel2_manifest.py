# Copyright (c) OpenMMLab. All rights reserved.
"""Sentinel-2 sea/land dataset backed by ``patch_manifest.csv``."""

import csv
import os.path as osp
from typing import List

from torch.utils.data import Dataset

from mmseg.registry import DATASETS

from .basesegdataset import BaseSegDataset


@DATASETS.register_module()
class Sentinel2ManifestDataset(BaseSegDataset):
    """Read one split from the project's portable Sentinel-2 manifest.

    Paths stored in the manifest must be relative to ``data_root``.  The
    current manifest has an explicit ``label`` column and derives image paths
    as ``<domain>/<region>/<subset>/images/<patch>``. External manifests may
    provide explicit ``image`` and ``cloud`` columns instead.

    Args:
        subset: Manifest subset to load, for example ``source_train``.
        require_label: Require every selected row to contain a label path.
            Keep this ``False`` for an unlabeled target-training split.
        verify_paths: Fail during initialization if a referenced file is
            missing.  This catches an incorrectly placed dataset early.
    """

    METAINFO = dict(
        classes=('sea', 'land'),
        palette=[[0, 90, 180], [70, 160, 70]],
    )

    def __init__(self,
                 subset: str,
                 require_label: bool = True,
                 verify_paths: bool = True,
                 img_suffix: str = '.tif',
                 seg_map_suffix: str = '.tif',
                 **kwargs) -> None:
        self.subset = subset
        self.require_label = require_label
        self.verify_paths = verify_paths
        if subset == 'target_train' and require_label:
            raise ValueError(
                'target_train is an unlabeled split and must be constructed '
                'with require_label=False.')
        super().__init__(
            img_suffix=img_suffix,
            seg_map_suffix=seg_map_suffix,
            reduce_zero_label=False,
            **kwargs)

    @staticmethod
    def _validate_relative(path: str, field: str, row_number: int) -> str:
        normalized = osp.normpath(path)
        if osp.isabs(path) or normalized == '..' or normalized.startswith(
                '..' + osp.sep):
            raise ValueError(
                f'Manifest row {row_number}: {field} must be relative to '
                f'data_root, got {path!r}.')
        return normalized

    @staticmethod
    def _cloud_from_scene(scene: str) -> str:
        lowered = scene.lower()
        for cloud in ('thin', 'medium', 'heavy'):
            if f'_{cloud}_' in lowered:
                return cloud
        return ''

    def load_data_list(self) -> List[dict]:
        required_columns = {
            'domain', 'region', 'subset', 'scene', 'patch', 'row', 'column',
            'label'
        }
        data_list = []

        if not osp.isfile(self.ann_file):
            raise FileNotFoundError(
                f'Manifest not found: {self.ann_file}. Place sentinel2data/ '
                'in the project root or override data_root with a relative '
                'path.')

        with open(self.ann_file, newline='', encoding='utf-8-sig') as handle:
            reader = csv.DictReader(handle)
            missing_columns = required_columns.difference(
                reader.fieldnames or [])
            if missing_columns:
                raise ValueError(
                    f'Manifest {self.ann_file} is missing columns: '
                    f'{sorted(missing_columns)}')

            for row_number, row in enumerate(reader, start=2):
                if row['subset'] != self.subset:
                    continue

                image_rel = row.get('image', '').strip()
                if not image_rel:
                    image_rel = osp.join(row['domain'], row['region'],
                                         row['subset'], 'images', row['patch'])
                image_rel = self._validate_relative(image_rel, 'image',
                                                    row_number)
                image_path = osp.join(self.data_root, image_rel)

                label_rel = row['label'].strip()
                if self.subset == 'target_train' and label_rel:
                    raise ValueError(
                        f'Manifest row {row_number}: target_train must not '
                        'contain or expose an artificial-GT label path.')
                if self.require_label and not label_rel:
                    raise ValueError(
                        f'Manifest row {row_number}: subset {self.subset!r} '
                        'requires a label, but label is empty.')

                data_info = dict(
                    img_path=image_path,
                    label_map=self.label_map,
                    reduce_zero_label=self.reduce_zero_label,
                    seg_fields=[],
                    tile_id=osp.splitext(row['patch'])[0],
                    scene=row['scene'],
                    region=row['region'],
                    cloud=(row.get('cloud', '').strip()
                           or self._cloud_from_scene(row['scene'])),
                    domain=row['domain'],
                    subset=row['subset'],
                    patch_row=int(row['row']),
                    patch_column=int(row['column']),
                )

                if label_rel:
                    label_rel = self._validate_relative(label_rel, 'label',
                                                        row_number)
                    data_info['seg_map_path'] = osp.join(
                        self.data_root, label_rel)

                if self.verify_paths:
                    if not osp.isfile(image_path):
                        raise FileNotFoundError(
                            f'Manifest row {row_number}: image not found: '
                            f'{image_path}')
                    label_path = data_info.get('seg_map_path')
                    if label_path and not osp.isfile(label_path):
                        raise FileNotFoundError(
                            f'Manifest row {row_number}: label not found: '
                            f'{label_path}')

                data_list.append(data_info)

        if not data_list:
            raise ValueError(
                f'No rows for subset {self.subset!r} in {self.ann_file}.')
        return data_list


@DATASETS.register_module()
class Sentinel2UDAPairedDataset(Dataset):
    """Pair one labeled Source sample with one unlabeled Target sample.

    This wrapper does not create or reshuffle train/val/test splits.  Both
    child datasets read the exact subset names already recorded in the same
    manifest.  Its length is the larger child length; modulo indexing cycles
    the smaller child while an ``InfiniteSampler`` controls iteration order.

    Args:
        source_dataset: Config for a ``source_train`` manifest dataset.
        target_dataset: Config for an unlabeled ``target_train`` manifest
            dataset.  It must use ``require_label=False``.
    """

    def __init__(self, source_dataset: dict, target_dataset: dict) -> None:
        self.source_dataset = DATASETS.build(source_dataset)
        self.target_dataset = DATASETS.build(target_dataset)

        if getattr(self.source_dataset, 'subset', None) != 'source_train':
            raise ValueError('UDA source_dataset must select source_train.')
        if getattr(self.target_dataset, 'subset', None) != 'target_train':
            raise ValueError('UDA target_dataset must select target_train.')
        if getattr(self.target_dataset, 'require_label', True):
            raise ValueError(
                'UDA target_dataset must set require_label=False.')

        self._metainfo = self.source_dataset.metainfo

    @property
    def metainfo(self) -> dict:
        return self._metainfo

    def __len__(self) -> int:
        return max(len(self.source_dataset), len(self.target_dataset))

    def __getitem__(self, index: int) -> dict:
        return dict(
            source=self.source_dataset[index % len(self.source_dataset)],
            target=self.target_dataset[index % len(self.target_dataset)])
