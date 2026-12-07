"""M2: M1 plus shared predicted topology state, with both modules disabled."""

_base_ = ['./_base_/coastal_m1.py']

work_dir = 'work_dirs/m2_topology_control'
test_evaluator = dict(output_dir=work_dir + '/target_test')
