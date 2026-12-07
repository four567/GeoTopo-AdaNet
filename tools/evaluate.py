#!/usr/bin/env python3
"""Unified Sentinel-2 evaluation entry point with grouped CSV outputs."""

import argparse
import os
from pathlib import Path

from mmengine.config import Config, DictAction
from mmengine.runner import Runner


def _safe_relative(value: str, name: str) -> str:
    path = Path(value)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError(f'{name} must be a project-relative path: {value!r}')
    return str(path)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Evaluate a Sentinel-2 checkpoint and write CSV reports')
    parser.add_argument('config', help='experiment config path')
    parser.add_argument('checkpoint', help='checkpoint selected on source_val')
    parser.add_argument(
        '--subset',
        default='target_test',
        choices=('source_val', 'source_test', 'target_val', 'target_test'),
        help='manifest split to evaluate; target_test is the main result')
    parser.add_argument(
        '--data-root', default=None,
        help='override the project-relative data_root in the config')
    parser.add_argument(
        '--manifest', default=None,
        help='override the project-relative manifest in the config')
    parser.add_argument(
        '--output-dir', default='work_dirs/evaluation/target_test')
    parser.add_argument(
        '--cfg-options', nargs='+', action=DictAction,
        help='additional MMEngine configuration overrides')
    parser.add_argument(
        '--launcher',
        choices=('none', 'pytorch', 'slurm', 'mpi'),
        default='none')
    parser.add_argument('--local_rank', '--local-rank', type=int, default=0)
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)
    return args


def main() -> None:
    args = parse_args()
    output_dir = _safe_relative(args.output_dir, 'output_dir')

    cfg = Config.fromfile(args.config)
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)
    dataset = cfg.test_dataloader.dataset
    data_root = args.data_root if args.data_root is not None else dataset.data_root
    manifest = args.manifest if args.manifest is not None else dataset.ann_file
    cfg.launcher = args.launcher
    cfg.load_from = args.checkpoint
    cfg.work_dir = output_dir

    dataset.subset = args.subset
    dataset.test_mode = True
    if dataset.type == 'GeoTopoManifestDataset':
        if args.subset in ('source_val', 'target_val'):
            # Holdout configs use a different region filter for validation.
            validation = cfg.val_dataloader.dataset
            for key in ('regions', 'holdout_region'):
                dataset.pop(key, None)
                if key in validation:
                    dataset[key] = validation[key]
        dataset.data_root = data_root
        dataset.ann_file = manifest
        cfg.test_evaluator.output_dir = output_dir
    else:
        dataset.type = 'Sentinel2ManifestDataset'
        dataset.data_root = _safe_relative(data_root, 'data_root')
        dataset.ann_file = _safe_relative(manifest, 'manifest')
        dataset.require_label = True
        cfg.test_evaluator = dict(type='CoastlineMetric', boundary_tolerance=3,
                                  ignore_index=255, output_dir=output_dir)

    runner = Runner.from_cfg(cfg)
    runner.test()


if __name__ == '__main__':
    main()
