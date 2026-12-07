"""M1: minimal EMA teacher-student pseudo-label UDA baseline."""

_base_ = ['./_base_/segformer_mit-b2_sentinel2_40k.py']

custom_imports = dict(
    imports=[
        'mmseg.datasets.sentinel2_manifest',
        'mmseg.datasets.transforms.uda',
        'mmseg.evaluation.metrics.coastline_metric',
        'mmseg.models.segmentors.ema_teacher_student',
    ],
    allow_failed_imports=False)

data_root = 'sentinel2data'
manifest = 'patch_manifest.csv'
dataset_type = 'Sentinel2ManifestDataset'
dataset_metainfo = dict(
    classes=('sea', 'land'), palette=[[0, 90, 180], [70, 160, 70]])
crop_size = (512, 512)
packed_meta_keys = (
    'img_path', 'seg_map_path', 'ori_shape', 'img_shape', 'pad_shape',
    'scale_factor', 'flip', 'flip_direction', 'reduce_zero_label', 'tile_id',
    'scene', 'region', 'cloud', 'domain', 'subset', 'patch_row',
    'patch_column')

# This is byte-for-byte the M0 Source augmentation pipeline.
source_train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', reduce_zero_label=False),
    dict(type='RandomFlip', prob=0.5, direction='horizontal'),
    dict(type='RandomFlip', prob=0.5, direction='vertical'),
    dict(type='PhotoMetricDistortion'),
    dict(type='PackSegInputs', meta_keys=packed_meta_keys),
]

# Geometry happens once. StoreTargetWeakView then snapshots that geometry;
# only the strong image receives the following photometric transforms.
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

train_dataloader = dict(
    batch_size=4,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(
        _delete_=True,
        type='Sentinel2UDAPairedDataset',
        source_dataset=dict(
            type=dataset_type,
            data_root=data_root,
            ann_file=manifest,
            subset='source_train',
            require_label=True,
            metainfo=dataset_metainfo,
            pipeline=source_train_pipeline),
        target_dataset=dict(
            type=dataset_type,
            data_root=data_root,
            ann_file=manifest,
            subset='target_train',
            require_label=False,
            metainfo=dataset_metainfo,
            pipeline=target_train_pipeline)))

data_preprocessor = dict(
    type='UDASegDataPreProcessor',
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,
    size=crop_size,
    pad_val=0,
    seg_pad_val=255)

mit_b2_checkpoint = (
    'https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/'
    'segformer/mit_b2_20220624-66e8bf70.pth')
norm_cfg = dict(type='SyncBN', requires_grad=True)
student_model = dict(
    type='EncoderDecoder',
    pretrained=None,
    backbone=dict(
        type='MixVisionTransformer',
        in_channels=3,
        embed_dims=64,
        num_stages=4,
        num_layers=[3, 4, 6, 3],
        num_heads=[1, 2, 5, 8],
        patch_sizes=[7, 3, 3, 3],
        sr_ratios=[8, 4, 2, 1],
        out_indices=(0, 1, 2, 3),
        mlp_ratio=4,
        qkv_bias=True,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.1,
        init_cfg=dict(type='Pretrained', checkpoint=mit_b2_checkpoint)),
    decode_head=dict(
        type='SegformerHead',
        in_channels=[64, 128, 320, 512],
        in_index=[0, 1, 2, 3],
        channels=256,
        dropout_ratio=0.1,
        num_classes=2,
        ignore_index=255,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss',
            use_sigmoid=False,
            loss_weight=1.0,
            avg_non_ignore=True)),
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))

model = dict(
    _delete_=True,
    type='EMATeacherStudent',
    student=student_model,
    data_preprocessor=data_preprocessor,
    confidence_threshold=0.95,
    ignore_index=255,
    lambda_u=1.0,
    warmup_steps=4000,
    ema_decay=0.999)

# All remaining inherited settings match M0: AdamW (6e-5), parameter groups,
# cosine schedule, source batch size 4, seed 42, 40,000 source updates, and
# source_val mIoU checkpoint selection. target_val is intentionally unused.
work_dir = 'work_dirs/m1_ema_teacher_student'
test_evaluator = dict(output_dir=work_dir + '/target_test')
