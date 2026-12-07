"""Shared M1 protocol and topology control for M2--M5.

The fixed source/target manifests, EMA pseudo-label UDA, optimizer, scheduler,
source batch exposure, seed and source_val selection come from M1 unchanged.
"""

_base_ = ['../m1_ema_teacher_student.py']

custom_imports = dict(
    imports=[
        'mmseg.datasets.sentinel2_manifest',
        'mmseg.datasets.transforms.uda',
        'mmseg.evaluation.metrics.coastline_metric',
        'mmseg.models.segmentors.ema_teacher_student',
        'mmseg.models.decode_heads.coastal_segformer_head',
    ],
    allow_failed_imports=False)

model = dict(
    student=dict(
        decode_head=dict(
            type='CoastalSegformerHead',
            enable_cacr=False,
            enable_tsa=False,
            max_components=8,
            topology_loss_weight=0.1)))
