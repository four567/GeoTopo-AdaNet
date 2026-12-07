"""SegFormer with source labels on the same split as GeoTopo-AdaNet."""

_base_ = ['./_base_/geotopo_paired_data.py']

train_dataloader = dict(dataset=dict(subset='source_train'))
work_dir = 'work_dirs/geotopo_source_only'
test_evaluator = dict(output_dir=work_dir + '/target_test')
