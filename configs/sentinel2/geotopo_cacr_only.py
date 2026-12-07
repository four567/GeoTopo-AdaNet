"""Enable only CACR-CA under the common GeoTopo training objective."""

_base_ = ['./geotopo_adanet.py']

model = dict(student=dict(backbone=dict(enable_tsa=False)))
work_dir = 'work_dirs/geotopo_cacr_only'
test_evaluator = dict(output_dir=work_dir + '/target_test')
