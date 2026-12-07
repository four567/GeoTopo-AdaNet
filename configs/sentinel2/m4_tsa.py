"""M4: M1 + shared topology state + TSA at MiT F2/F3 only."""

_base_ = ['./_base_/coastal_m1.py']

model = dict(student=dict(decode_head=dict(enable_tsa=True)))
work_dir = 'work_dirs/m4_tsa'
test_evaluator = dict(output_dir=work_dir + '/target_test')
