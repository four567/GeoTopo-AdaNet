"""Train and select on R02/R03, then test on R01 only."""

_base_ = ['./geotopo_adanet.py']

train_dataloader = dict(dataset=dict(holdout_region='R01', regions=('R02', 'R03')))
val_dataloader = dict(dataset=dict(holdout_region='R01', regions=('R02', 'R03')))
test_dataloader = dict(dataset=dict(holdout_region='R01', regions=('R01',)))
work_dir = 'work_dirs/geotopo_holdout_r01'
test_evaluator = dict(output_dir=work_dir + '/target_test')
