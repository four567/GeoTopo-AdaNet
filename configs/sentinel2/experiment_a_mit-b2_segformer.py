"""Backward-compatible alias of the M0 SegFormer experiment."""

_base_ = ['./_base_/segformer_mit-b2_sentinel2_40k.py']

work_dir = 'work_dirs/experiment_a_mit-b2_segformer'
test_evaluator = dict(output_dir=work_dir + '/target_test')
