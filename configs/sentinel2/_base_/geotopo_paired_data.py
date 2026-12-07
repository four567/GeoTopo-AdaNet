"""Common dataset, normalization and evaluation for the GeoTopo experiments."""

_base_ = ['./segformer_mit-b2_sentinel2_40k.py']

custom_imports = dict(imports=[
    'mmseg.datasets.geotopo_manifest',
    'mmseg.evaluation.metrics.geotopo_metric',
], allow_failed_imports=False)

data_root = '.'
manifest = 'pair_manifest.csv'
crop_size = (512, 512)

train_dataloader = dict(dataset=dict(
    _delete_=True, type='GeoTopoManifestDataset', data_root=data_root,
    ann_file=manifest, crop_size=crop_size, subset='paired_train'))
val_dataloader = dict(dataset=dict(
    _delete_=True, type='GeoTopoManifestDataset', data_root=data_root,
    ann_file=manifest, crop_size=crop_size, subset='source_val', test_mode=True))
test_dataloader = dict(dataset=dict(
    _delete_=True, type='GeoTopoManifestDataset', data_root=data_root,
    ann_file=manifest, crop_size=crop_size, subset='target_test', test_mode=True))

test_evaluator = dict(_delete_=True, type='GeoTopoMetric')
rgb_preprocessor = dict(type='SegDataPreProcessor',
                        mean=[.485, .456, .406], std=[.229, .224, .225],
                        size=crop_size, pad_val=0, seg_pad_val=255)
model = dict(data_preprocessor=dict(_delete_=True, **rgb_preprocessor))
