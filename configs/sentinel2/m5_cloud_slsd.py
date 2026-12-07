"""Independent M5 run on the Cloud_SLSD synthetic-cloud external dataset.

Place ``Cloud_SLSD/`` at the project root.  This config does not change the
original M5/Sentinel-2 manifest or any of its checkpoints and output paths.
"""

_base_ = ['./m5_cacr_ca_tsa.py']

custom_imports = dict(
    imports=[
        'mmseg.datasets.sentinel2_manifest',
        'mmseg.datasets.transforms.uda',
        'mmseg.datasets.transforms.color_annotations',
        'mmseg.evaluation.metrics.coastline_metric',
        'mmseg.models.segmentors.ema_teacher_student',
        'mmseg.models.decode_heads.coastal_segformer_head',
    ],
    allow_failed_imports=False)

# The generated canonical manifest is kept with the experiment code.  Its
# image/label entries start with Cloud_SLSD/ and are project-root-relative.
data_root = '.'
manifest = 'configs/sentinel2/cloud_slsd_manifest.csv'
color_palette = [[163, 204, 255], [223, 223, 223]]  # sea=0, land=1
dataset_metainfo = dict(classes=('sea', 'land'), palette=color_palette)
packed_meta_keys = (
    'img_path', 'seg_map_path', 'ori_shape', 'img_shape', 'pad_shape',
    'scale_factor', 'flip', 'flip_direction', 'reduce_zero_label', 'tile_id',
    'scene', 'region', 'cloud', 'domain', 'subset', 'patch_row',
    'patch_column')

source_train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadColorAnnotations', palette=color_palette),
    dict(type='RandomFlip', prob=0.5, direction='horizontal'),
    dict(type='RandomFlip', prob=0.5, direction='vertical'),
    dict(type='PhotoMetricDistortion'),
    dict(type='PackSegInputs', meta_keys=packed_meta_keys),
]
target_train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='RandomFlip', prob=0.5, direction='horizontal'),
    dict(type='RandomFlip', prob=0.5, direction='vertical'),
    dict(type='StoreTargetWeakView'),
    dict(type='PhotoMetricDistortion'),
    dict(
        type='RandomGaussianBlur',
        prob=0.2,
        kernel_size=3,
        sigma_range=(0.1, 1.0)),
    dict(type='PackTargetWeakStrongInputs', meta_keys=packed_meta_keys),
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadColorAnnotations', palette=color_palette),
    dict(type='PackSegInputs', meta_keys=packed_meta_keys),
]

train_dataloader = dict(
    batch_size=4,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(
        _delete_=True,
        type='Sentinel2UDAPairedDataset',
        source_dataset=dict(
            type='Sentinel2ManifestDataset',
            data_root=data_root,
            ann_file=manifest,
            subset='source_train',
            require_label=True,
            img_suffix='.png',
            seg_map_suffix='.png',
            metainfo=dataset_metainfo,
            pipeline=source_train_pipeline),
        target_dataset=dict(
            type='Sentinel2ManifestDataset',
            data_root=data_root,
            ann_file=manifest,
            subset='target_train',
            require_label=False,
            img_suffix='.png',
            seg_map_suffix='.png',
            metainfo=dataset_metainfo,
            pipeline=target_train_pipeline)))

val_dataloader = dict(
    batch_size=4,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        _delete_=True,
        type='Sentinel2ManifestDataset',
        data_root=data_root,
        ann_file=manifest,
        subset='source_val',
        require_label=True,
        img_suffix='.png',
        seg_map_suffix='.png',
        metainfo=dataset_metainfo,
        test_mode=True,
        pipeline=test_pipeline))

test_dataloader = dict(
    batch_size=4,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        _delete_=True,
        type='Sentinel2ManifestDataset',
        data_root=data_root,
        ann_file=manifest,
        subset='target_test',
        require_label=True,
        img_suffix='.png',
        seg_map_suffix='.png',
        metainfo=dataset_metainfo,
        test_mode=True,
        pipeline=test_pipeline))

work_dir = 'work_dirs/m5_cloud_slsd'
test_evaluator = dict(output_dir=work_dir + '/target_test')
