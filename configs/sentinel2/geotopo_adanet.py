"""Paper GeoTopo-AdaNet on the registered Sentinel-2 protocol."""

_base_ = ['./_base_/geotopo_paired_data.py']

custom_imports = dict(imports=[
    'mmseg.datasets.geotopo_manifest',
    'mmseg.models.segmentors.geotopo_adanet',
    'mmseg.evaluation.metrics.geotopo_metric',
], allow_failed_imports=False)

work_dir = 'work_dirs/geotopo_adanet'
test_evaluator = dict(output_dir=work_dir + '/target_test')

model = dict(
    _delete_=True,
    type='GeoTopoTeacherStudent',
    student=dict(
        type='GeoTopoStudent',
        backbone=dict(
            type='GeoTopoMiT', enable_tsa=True, in_channels=3, embed_dims=64,
            num_stages=4, num_layers=[3, 4, 6, 3], num_heads=[1, 2, 5, 8],
            patch_sizes=[7, 3, 3, 3], sr_ratios=[8, 4, 2, 1],
            out_indices=(0, 1, 2, 3), mlp_ratio=4, qkv_bias=True,
            drop_path_rate=.1, init_cfg=dict(type='Pretrained', checkpoint=(
                'https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/'
                'segformer/mit_b2_20220624-66e8bf70.pth'))),
        decode_head=dict(type='GeoTopoSegformerHead', enable_cacr=True,
                         in_channels=[64, 128, 320, 512], in_index=[0, 1, 2, 3],
                         channels=256, dropout_ratio=.1, num_classes=2,
                         ignore_index=255, norm_cfg=dict(type='SyncBN', requires_grad=True),
                         align_corners=False),
        train_cfg=dict(), test_cfg=dict(mode='whole')),
    data_preprocessor=dict(type='UDASegDataPreProcessor',
                           mean=[.485, .456, .406], std=[.229, .224, .225],
                           size=(512, 512), pad_val=0, seg_pad_val=255),
    confidence_threshold=.968, ema_decay=.999, align_weight=.05,
    geometry_weight=.1)
