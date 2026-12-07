"""Confidence-only EMA UDA baseline on the GeoTopo dataset."""

_base_ = ['./_base_/geotopo_paired_data.py']

custom_imports = dict(imports=[
    'mmseg.datasets.geotopo_manifest',
    'mmseg.evaluation.metrics.geotopo_metric',
    'mmseg.models.segmentors.ema_teacher_student',
], allow_failed_imports=False)

model = dict(
    _delete_=True, type='EMATeacherStudent', student={{_base_.model}},
    data_preprocessor=dict(type='UDASegDataPreProcessor',
                           mean=[.485, .456, .406], std=[.229, .224, .225],
                           size=(512, 512), pad_val=0, seg_pad_val=255),
    confidence_threshold=.968, ema_decay=.999, lambda_u=1.,
    warmup_start=4000, warmup_steps=4000, exclude_unobserved=True)

work_dir = 'work_dirs/geotopo_ema'
test_evaluator = dict(output_dir=work_dir + '/target_test')
