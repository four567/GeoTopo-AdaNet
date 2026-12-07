"""M3: M1 + shared topology state + CACR-CA v2 only."""

_base_ = ['./_base_/coastal_m1.py']

model = dict(student=dict(decode_head=dict(enable_cacr=True)))
work_dir = 'work_dirs/m3_cacr_ca'
test_evaluator = dict(output_dir=work_dir + '/target_test')
