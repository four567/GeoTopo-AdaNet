"""M5: the two independent modules enabled together, same shared control."""

_base_ = ['./_base_/coastal_m1.py']

model = dict(student=dict(decode_head=dict(enable_cacr=True, enable_tsa=True)))
work_dir = 'work_dirs/m5_cacr_ca_tsa'
test_evaluator = dict(output_dir=work_dir + '/target_test')
