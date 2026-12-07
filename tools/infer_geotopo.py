#!/usr/bin/env python3
"""Predict sea/land from a single L2A RGB patch using only the student."""

import argparse
from pathlib import Path

import rasterio
import torch
from mmengine import Config
from mmengine.registry import init_default_scope
from mmengine.runner import CheckpointLoader

from mmseg.datasets.geotopo_manifest import read_l2a_rgb
from mmseg.registry import MODELS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('image', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'Output already exists: {args.output}')

    cfg = Config.fromfile(args.config)
    init_default_scope(cfg.get('default_scope', 'mmseg'))
    student = MODELS.build(cfg.model.student).to(args.device).eval()
    checkpoint = CheckpointLoader.load_checkpoint(str(args.checkpoint), map_location='cpu')
    weights = {name.removeprefix('student.'): value
               for key, value in checkpoint['state_dict'].items()
               if (name := key.removeprefix('module.')).startswith('student.')}
    if not weights:
        raise ValueError('Expected a GeoTopo-AdaNet teacher–student checkpoint.')
    student.load_state_dict(weights, strict=True)

    rgb, observed, (crs, transform, h, w) = read_l2a_rgb(args.image)
    if (h, w) != tuple(cfg.crop_size):
        raise ValueError(f'Expected one {tuple(cfg.crop_size)} RGB patch, got {(h, w)}.')
    with torch.inference_mode():
        image = torch.from_numpy(rgb).to(args.device)
        params = cfg.model.data_preprocessor
        mean = image.new_tensor(params.mean)[:, None, None]
        std = image.new_tensor(params.std)[:, None, None]
        valid = torch.from_numpy(observed).to(args.device)
        logits, _, _ = student.forward_with_geometry(((image - mean) / std)[None], valid[None])
        logits = torch.nn.functional.interpolate(logits, size=(h, w), mode='bilinear',
                                                 align_corners=student.align_corners)
        mask = logits[0].argmax(dim=0).masked_fill(~valid, 255).byte().cpu().numpy()
    with rasterio.open(args.output, 'w', driver='GTiff', height=h, width=w,
                       count=1, dtype='uint8', crs=crs, transform=transform,
                       nodata=255, compress='lzw') as dst:
        dst.write(mask, 1)


if __name__ == '__main__':
    main()
