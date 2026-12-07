"""Enable only TSA under the common GeoTopo training objective."""

_base_ = ['./geotopo_adanet.py']

model = dict(student=dict(decode_head=dict(enable_cacr=False)))
work_dir = 'work_dirs/geotopo_tsa_only'
test_evaluator = dict(output_dir=work_dir + '/target_test')
