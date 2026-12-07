"""Experiment B: MiT-B2 + UPerHead (without an auxiliary head)."""

_base_ = ['./_base_/mit-b2_sentinel2_40k.py']

norm_cfg = dict(type='SyncBN', requires_grad=True)
model = dict(
    decode_head=dict(
        type='UPerHead',
        in_channels=[64, 128, 320, 512],
        in_index=[0, 1, 2, 3],
        pool_scales=(1, 2, 3, 6),
        channels=512,
        dropout_ratio=0.1,
        num_classes=2,
        ignore_index=255,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss',
            use_sigmoid=False,
            loss_weight=1.0,
            avg_non_ignore=True)))

work_dir = 'work_dirs/experiment_b_mit-b2_uperhead'
test_evaluator = dict(output_dir=work_dir + '/target_test')
