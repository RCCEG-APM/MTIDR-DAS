"""Denoise the test records of one experiment with a trained IDR or MTIDR model.

The test records are stored in one .mat file (``data.test_file``), one 2D record
(time x trace) per key. The records listed in ``data.test_keys`` are denoised
and saved under the same keys in ``<output>/<tag>/denoised.mat``. If
``data.clean_key`` is set (synthetic data), the SNR before and after denoising
is printed.

Usage:
    # model trained by train.py (<output_dir>/<METHOD>.pth)
    python predict.py --config ../configs/forge1_mtidr.yaml

    # released pre-trained model (path given by `pretrained` in the config)
    python predict.py --config ../configs/forge1_mtidr.yaml --pretrained

    # any checkpoint file
    python predict.py --config ../configs/forge1_mtidr.yaml --checkpoint path/to/model.pth

    # intermediate checkpoints saved during training (for MTIDR the teacher is used)
    python predict.py --config ../configs/forge1_mtidr.yaml --epochs 20 40 60
"""
import argparse
import os

import numpy as np
import scipy.io as sio
import torch

from config import load_config
from model import UNet


def snr(clean, data):
    """SNR in dB: 10 log10(||s||^2 / ||s - d||^2)."""
    return 10.0 * np.log10(np.sum(clean ** 2) / np.sum((clean - data) ** 2))


def resolve_checkpoints(cfg, args):
    """Return a list of (tag, checkpoint path)."""
    if args.checkpoint:
        return [(os.path.splitext(os.path.basename(args.checkpoint))[0], args.checkpoint)]
    if args.pretrained:
        return [(f'pretrained_{cfg.method}', cfg.pretrained)]
    if args.epochs:
        ckpt_dir = os.path.join(cfg.output_dir, 'checkpoints')
        name = 'IDR_epoch{}' if cfg.method == 'IDR' else 'MTIDR_teacher_epoch{}'
        return [(f'epoch{e}', os.path.join(ckpt_dir, name.format(e) + '.pth')) for e in args.epochs]
    return [(cfg.method, os.path.join(cfg.output_dir, f'{cfg.method}.pth'))]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', required=True, help='experiment YAML file')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--checkpoint', help='path to a model state_dict (.pth)')
    group.add_argument('--pretrained', action='store_true',
                       help='use the released pre-trained model given in the config')
    group.add_argument('--epochs', type=int, nargs='+',
                       help='use the checkpoints saved at these epochs during training')
    parser.add_argument('--output', help='output folder (default: <output_dir>/predictions)')
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device(cfg.device if (cfg.device != 'cuda' or torch.cuda.is_available()) else 'cpu')
    out_root = args.output or os.path.join(cfg.output_dir, 'predictions')

    test_data = sio.loadmat(cfg.data.test_file)
    keys = list(cfg.data.test_keys)
    missing = [k for k in keys if k not in test_data]
    if missing:
        raise KeyError(f'Keys {missing} not found in {cfg.data.test_file}')
    clean_key = cfg.data.get('clean_key')
    clean = test_data[clean_key] if clean_key else None

    net = UNet(in_channels=1, out_channels=1).to(device).eval()

    for tag, ckpt in resolve_checkpoints(cfg, args):
        if not os.path.isfile(ckpt):
            raise FileNotFoundError(f'Checkpoint not found: {ckpt}')
        net.load_state_dict(torch.load(ckpt, map_location=device))
        out_dir = os.path.join(out_root, tag)
        os.makedirs(out_dir, exist_ok=True)
        print(f'Model: {ckpt}')

        results = {}
        for key in keys:
            shot = test_data[key]
            x = torch.from_numpy(np.ascontiguousarray(shot)).float()[None, None].to(device)
            with torch.no_grad():
                pred = net(x).squeeze().cpu().numpy()
            results[key] = pred
            msg = f'  {key} {shot.shape}'
            if clean is not None:
                msg += f': SNR {snr(clean, shot):.2f} dB -> {snr(clean, pred):.2f} dB'
            print(msg)

        out_path = os.path.join(out_dir, 'denoised.mat')
        sio.savemat(out_path, results)
        print(f'  saved to {out_path}')


if __name__ == '__main__':
    main()
