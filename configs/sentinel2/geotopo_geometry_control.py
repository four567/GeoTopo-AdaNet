"""Structured GeoTopo training with both attention modules disabled."""

_base_ = ['./geotopo_adanet.py']

model = dict(student=dict(backbone=dict(enable_tsa=False),
                          decode_head=dict(enable_cacr=False)))
work_dir = 'work_dirs/geotopo_geometry_control'
test_evaluator = dict(output_dir=work_dir + '/target_test')
