"""Shared, portable settings for the two Sentinel-2 experiments."""

default_scope = 'mmseg'
custom_imports = dict(
    imports=[
        'mmseg.datasets.sentinel2_manifest',
        'mmseg.evaluation.metrics.coastline_metric',
    ],
    allow_failed_imports=False)

# All paths are relative to the project root. Place the provided directory at
# ./sentinel2data before training or testing.
data_root = 'sentinel2data'
manifest = 'patch_manifest.csv'
dataset_type = 'Sentinel2ManifestDataset'
crop_size = (512, 512)
class_names = ('sea', 'land')
palette = [[0, 90, 180], [70, 160, 70]]
dataset_metainfo = dict(classes=class_names, palette=palette)

packed_meta_keys = (
    'img_path', 'seg_map_path', 'ori_shape', 'img_shape', 'pad_shape',
    'scale_factor', 'flip', 'flip_direction', 'reduce_zero_label', 'tile_id',
    'scene', 'region', 'cloud', 'domain', 'subset', 'patch_row',
    'patch_column')

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', reduce_zero_label=False),
    dict(type='RandomFlip', prob=0.5, direction='horizontal'),
    dict(type='RandomFlip', prob=0.5, direction='vertical'),
    dict(type='PhotoMetricDistortion'),
    dict(type='PackSegInputs', meta_keys=packed_meta_keys),
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', reduce_zero_label=False),
    dict(type='PackSegInputs', meta_keys=packed_meta_keys),
]

train_dataloader = dict(
    batch_size=4,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=manifest,
        subset='source_train',
        require_label=True,
        metainfo=dataset_metainfo,
        pipeline=train_pipeline))
val_dataloader = dict(
    batch_size=4,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=manifest,
        subset='source_val',
        require_label=True,
        metainfo=dataset_metainfo,
        test_mode=True,
        pipeline=test_pipeline))
test_dataloader = dict(
    batch_size=4,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=manifest,
        subset='target_test',
        require_label=True,
        metainfo=dataset_metainfo,
        test_mode=True,
        pipeline=test_pipeline))

# source_val mIoU is the only checkpoint-selection signal.
val_evaluator = dict(
    type='IoUMetric', iou_metrics=['mIoU'], ignore_index=255)
# Each experiment overrides output_dir while reusing the same metric protocol.
test_evaluator = dict(
    type='CoastlineMetric', boundary_tolerance=3, ignore_index=255)

data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,
    size=crop_size,
    pad_val=0,
    seg_pad_val=255)

mit_b2_checkpoint = (
    'https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/'
    'segformer/mit_b2_20220624-66e8bf70.pth')
model = dict(
    type='EncoderDecoder',
    data_preprocessor=data_preprocessor,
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
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))

# Base LR is the MiT-B2 backbone LR. Only decode_head receives the 10x rate.
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW',
        lr=6e-5,
        betas=(0.9, 0.999),
        weight_decay=0.01),
    paramwise_cfg=dict(
        custom_keys={
            'pos_block': dict(decay_mult=0.0),
            'norm': dict(decay_mult=0.0),
            # Matches ``decode_head`` while retaining the standard MMSeg
            # precedence behavior for normalization parameters.
            'head': dict(lr_mult=10.0),
        }))
param_scheduler = [
    dict(
        type='CosineAnnealingLR',
        T_max=40000,
        eta_min=1e-6,
        begin=0,
        end=40000,
        by_epoch=False),
]

train_cfg = dict(type='IterBasedTrainLoop', max_iters=40000, val_interval=1000)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50, log_metric_by_epoch=False),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(
        type='CheckpointHook',
        by_epoch=False,
        interval=1000,
        save_best='mIoU',
        rule='greater',
        max_keep_ckpts=1),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='SegVisualizationHook'))

env_cfg = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'))
vis_backends = [dict(type='LocalVisBackend')]
visualizer = dict(
    type='SegLocalVisualizer', vis_backends=vis_backends, name='visualizer')
log_processor = dict(by_epoch=False)
log_level = 'INFO'
load_from = None
resume = False
randomness = dict(seed=42, deterministic=True)
