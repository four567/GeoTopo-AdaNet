"""M0: source-only supervised SegFormer baseline."""

_base_ = ['./_base_/segformer_mit-b2_sentinel2_40k.py']

work_dir = 'work_dirs/m0_source_only'
test_evaluator = dict(output_dir=work_dir + '/target_test')
