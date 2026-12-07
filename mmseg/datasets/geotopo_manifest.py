"""Registered Sentinel-2 input for GeoTopo-AdaNet."""

import csv
from datetime import date
from pathlib import Path

import cv2
import numpy as np
import rasterio
import torch
from mmengine.structures import PixelData
from torch.utils.data import Dataset

from mmseg.registry import DATASETS
from mmseg.structures import SegDataSample


def l2a_grid(src):
    """Check raw RGB raster metadata and return the exact projected grid."""
    transform = src.transform
    pixel_grid = (transform.a, transform.b, transform.d, transform.e)
    if (src.crs is None or not src.crs.is_projected or
            not np.isclose(src.crs.linear_units_factor[1], 1.) or
            not np.allclose(pixel_grid, (10., 0., 0., -10.))):
        raise ValueError(f'{src.name}: expected north-up projected 10 m pixels.')
    types = [np.dtype(dtype) for dtype in src.dtypes[:3]]
    if len(types) != 3 or len(set(types)) != 1 or any(
            dtype.kind not in 'iu' or dtype.itemsize < 2 for dtype in types):
        raise ValueError(f'{src.name}: expected raw integer L2A RGB in 16 bits or more.')
    return src.crs, transform, src.height, src.width


def read_l2a_rgb(path):
    """Read a raw band-ordered RGB raster on the paper's input grid."""
    with rasterio.open(path) as src:
        grid = l2a_grid(src)
        rgb = src.read((1, 2, 3), masked=True)
    return (np.clip(rgb.filled(0).astype(np.float32) / 10000., 0., 1.),
            ~np.ma.getmaskarray(rgb).any(axis=0), grid)


def check_label_grid(src, grid):
    if (src.crs, src.transform, src.height, src.width) != grid or src.count != 1:
        raise ValueError(f'{src.name}: label and its RGB must share an exact raster grid.')
    if src.nodata in (0, 1):
        raise ValueError(f'{src.name}: label nodata cannot use sea=0 or land=1.')


@DATASETS.register_module()
class GeoTopoManifestDataset(Dataset):
    """Read auditable pairs and role-specific evaluation splits from one CSV.

    Input GeoTIFFs store unscaled L2A reflectance in bands R, G, B. Registered
    rasters and single-band labels must share an exact projected 10 m grid.
    """

    HEADER = {'pair_id', 'block_id', 'region', 'split', 'source_image',
              'source_label', 'source_date', 'target_image', 'target_date',
              'target_label', 'cloud_fraction'}
    SUBSETS = {'paired_train', 'source_train', 'source_val', 'source_test',
               'target_val', 'target_test'}

    def __init__(self, data_root, ann_file, subset, crop_size=(512, 512),
                 holdout_region=None, regions=None, test_mode=False):
        if subset not in self.SUBSETS:
            raise ValueError(f'Unsupported GeoTopo subset: {subset}')
        self.root, rows = self.read_manifest(data_root, ann_file)
        self.subset = subset
        self.crop_size = tuple(crop_size)
        self.test_mode = test_mode
        self.metainfo = dict(classes=('sea', 'land'),
                             palette=[[0, 90, 180], [70, 160, 70]])
        self.rows = []
        wanted = subset.rsplit('_', 1)[1]
        for row in rows:
            is_holdout = row['region'] == holdout_region
            if row['split'] != wanted or (regions is not None and row['region'] not in regions):
                continue
            if holdout_region and is_holdout != (wanted == 'test'):
                continue
            self.rows.append(row)
        if not self.rows:
            raise ValueError(f'No samples for {subset} in {self.root / ann_file}.')
        for row in self.rows:
            if subset == 'paired_train':
                needed = ('source_image', 'source_label', 'target_image')
            else:
                role = subset.split('_', 1)[0]
                needed = (f'{role}_image', f'{role}_label')
            for key in needed:
                if not row[key] or not self._path(row[key]).is_file():
                    raise FileNotFoundError(f'{row["pair_id"]}: missing {key} {row[key]!r}')

    @classmethod
    def read_manifest(cls, data_root, ann_file):
        root = Path(data_root).resolve()
        manifest = root / ann_file
        blocks, images, pairs = {}, {}, set()
        rows = []
        with manifest.open(newline='', encoding='utf-8-sig') as handle:
            reader = csv.DictReader(handle)
            missing = cls.HEADER - set(reader.fieldnames or ())
            if missing:
                raise ValueError(f'{manifest}: missing columns {sorted(missing)}')
            for number, row in enumerate(reader, 2):
                if None in row or any(row[key] is None for key in cls.HEADER):
                    raise ValueError(f'{manifest}:{number}: wrong number of fields.')
                row = {key: (row[key] or '').strip() for key in cls.HEADER}
                try:
                    cls._check_row(row, blocks, images, pairs)
                except ValueError as error:
                    raise ValueError(f'{manifest}:{number}: {error}') from error
                rows.append(row)
        if not rows:
            raise ValueError(f'{manifest}: no pair rows.')
        return root, rows

    @staticmethod
    def _relative(value):
        path = Path(value)
        if path.is_absolute() or '..' in path.parts:
            raise ValueError(f'Manifest paths must be relative: {value!r}')
        return path

    def _path(self, value):
        return self.root / self._relative(value)

    @classmethod
    def _check_row(cls, row, blocks, images, pairs):
        pair_id, block, split = row['pair_id'], row['block_id'], row['split']
        if not pair_id or pair_id in pairs or not block or not row['region']:
            raise ValueError(f'Invalid or duplicate pair/block ID: {pair_id!r}, {block!r}')
        pairs.add(pair_id)
        if split not in ('train', 'val', 'test'):
            raise ValueError(f'{pair_id}: invalid split {split!r}')
        block_key = (row['region'], block)
        if blocks.setdefault(block_key, split) != split:
            raise ValueError(f'{block_key}: block occurs in multiple splits.')
        for key in ('source_image', 'target_image', 'source_label', 'target_label'):
            if row[key]:
                path = cls._relative(row[key])
                if images.setdefault(path, (split, row['region'])) != (split, row['region']):
                    raise ValueError(f'{path}: path occurs in multiple splits or regions.')
        if not row['source_image'] or not row['target_image']:
            raise ValueError(f'{pair_id}: both registered image paths are required.')
        if cls._relative(row['source_image']) == cls._relative(row['target_image']):
            raise ValueError(f'{pair_id}: source and target must be different observations.')
        if split == 'train' and row['target_label']:
            raise ValueError(f'{pair_id}: target training label must be empty.')
        interval = date.fromisoformat(row['target_date']) - date.fromisoformat(row['source_date'])
        if abs(interval.days) > 15:
            raise ValueError(f'{pair_id}: acquisition date gap exceeds 15 days.')
        if row['cloud_fraction'] and not 0 <= float(row['cloud_fraction']) <= 1:
            raise ValueError(f'{pair_id}: cloud_fraction must be in [0, 1].')

    def __len__(self):
        return len(self.rows)

    def _image(self, path):
        return read_l2a_rgb(self._path(path))

    def _label(self, path, grid, observed):
        with rasterio.open(self._path(path)) as src:
            check_label_grid(src, grid)
            label = src.read(1, masked=True)
        valid = observed & ~np.ma.getmaskarray(label)
        if not np.isin(label.data[valid], (0, 1, 255)).all():
            raise ValueError(f'{path}: labels must be sea=0, land=1 or ignore=255.')
        return np.where(valid, label.data, 255).astype(np.int64, copy=False)

    @staticmethod
    def _strong(rgb):
        image = rgb.transpose(1, 2, 0).copy()
        if np.random.random() < .8:
            order = np.random.permutation(4)
            for op in order:
                if op == 0:
                    image *= np.random.uniform(.8, 1.2)
                elif op == 1:
                    mean = image.mean()
                    image = mean + np.random.uniform(.8, 1.2) * (image - mean)
                elif op == 2:
                    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)[..., None]
                    image = gray + np.random.uniform(.8, 1.2) * (image - gray)
                else:
                    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
                    hsv[..., 0] = (hsv[..., 0] + np.random.uniform(-18., 18.)) % 360
                    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
                np.clip(image, 0., 1., out=image)
        if np.random.random() < .5:
            image = cv2.GaussianBlur(image, (0, 0), np.random.uniform(.1, 2.))
        return image.transpose(2, 0, 1)

    def _pack(self, image, observed, label, row, role):
        shape = image.shape[-2:]
        sample = SegDataSample(metainfo=dict(
            img_shape=shape, ori_shape=shape, pad_shape=shape,
            pair_id=row['pair_id'], tile_id=row['pair_id'], region=row['region'],
            cloud_fraction=float(row['cloud_fraction']) if row['cloud_fraction'] else None,
            img_path=str(self._path(row[f'{role}_image'])), pixel_size_m=10.,
            flip=False, reduce_zero_label=False))
        sample.observed_mask = PixelData(data=torch.from_numpy(np.ascontiguousarray(observed[None])))
        if label is not None:
            sample.gt_sem_seg = PixelData(data=torch.from_numpy(np.ascontiguousarray(label[None])))
        return dict(inputs=torch.from_numpy(np.ascontiguousarray(image)), data_samples=sample)

    def __getitem__(self, index):
        row = self.rows[index]
        if self.subset not in ('paired_train', 'source_train'):
            role = self.subset.split('_', 1)[0]
            image, observed, grid = self._image(row[f'{role}_image'])
            label = self._label(row[f'{role}_label'], grid, observed)
            if image.shape[-2:] != self.crop_size:
                raise ValueError(f'{row["pair_id"]}: evaluation patch must match crop_size.')
            return self._pack(image, observed, label, row, role)

        source, observed, grid = self._image(row['source_image'])
        label = self._label(row['source_label'], grid, observed)
        h, w = self.crop_size
        if source.shape[-2] < h or source.shape[-1] < w:
            raise ValueError(f'{row["pair_id"]}: input smaller than training crop.')
        y = np.random.randint(source.shape[-2] - h + 1)
        x = np.random.randint(source.shape[-1] - w + 1)
        vertical, horizontal = np.random.random(2) < .5

        def geometry(array):
            result = array[..., y:y + h, x:x + w]
            if vertical:
                result = result[..., ::-1, :]
            if horizontal:
                result = result[..., ::-1]
            return result

        source = self._pack(geometry(source), geometry(observed), geometry(label), row, 'source')
        if self.subset == 'source_train':
            return source
        target, target_observed, target_grid = self._image(row['target_image'])
        if target_grid != grid:
            raise ValueError(f'{row["pair_id"]}: Source and Target raster grids differ.')
        weak = geometry(target)
        packed = self._pack(weak, geometry(target_observed), None, row, 'target')
        target = dict(weak_inputs=packed['inputs'],
                      strong_inputs=torch.from_numpy(np.ascontiguousarray(self._strong(weak))),
                      data_samples=packed['data_samples'])
        return dict(source=source, target=target)
