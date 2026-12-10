"""Train IDR or MTIDR for one experiment.

Usage:
    python train.py --config ../configs/forge1_mtidr.yaml
"""
import argparse
import csv
import os
import random
import shutil
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from config import load_config
from dataset import DASPatchDataset
from trainer import build_trainer


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', required=True, help='experiment YAML file')
    args = parser.parse_args()

    cfg = load_config(args.config)
    tc = cfg.training
    set_seed(cfg.seed)
    device = torch.device(cfg.device)

    os.makedirs(cfg.output_dir, exist_ok=True)
    shutil.copy(args.config, os.path.join(cfg.output_dir, 'config.yaml'))

    dataset = DASPatchDataset(cfg.data.train_dir,
                              noise_source=cfg.data.noise_source,
                              noise_file=cfg.data.get('noise_file'),
                              augment=cfg.data.augment,
                              two_noise=(cfg.method == 'MTIDR'))
    loader = DataLoader(dataset, batch_size=tc.batch_size, shuffle=True,
                        num_workers=tc.num_workers, pin_memory=(device.type == 'cuda'),
                        drop_last=False, persistent_workers=tc.num_workers > 0)

    trainer = build_trainer(cfg, device)

    print(f'''Experiment:    {cfg.experiment}
Method:        {cfg.method}
Training data: {cfg.data.train_dir} ({len(dataset)} patches)
Noise source:  {cfg.data.noise_source}
Epochs:        {tc.total_epoch} (warm-up {tc.warmup_epoch})
Batch size:    {tc.batch_size}
LR:            {tc.lr} (x{tc.gamma} at epochs {tc.milestones})
Noise level:   {tc.noise_level}
Output:        {cfg.output_dir}
''')

    writer = SummaryWriter(log_dir=os.path.join(cfg.output_dir, 'tensorboard'))
    log_path = os.path.join(cfg.output_dir, 'epoch_losses.csv')
    log_file = open(log_path, 'w', newline='')
    log_writer = None

    t0 = time.time()
    while trainer.epoch < tc.total_epoch:
        sums, n_batches = {}, 0
        for batch in loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            losses = trainer.train_step(batch)
            for k, v in losses.items():
                writer.add_scalar(f'iter/{k}', v, trainer.iteration)
                sums[k] = sums.get(k, 0.0) + v
            n_batches += 1

        means = {k: v / n_batches for k, v in sums.items()}
        for k, v in means.items():
            writer.add_scalar(f'epoch/{k}', v, trainer.epoch)
        row = {'epoch': trainer.epoch + 1, **means}
        if log_writer is None:
            log_writer = csv.DictWriter(log_file, fieldnames=list(row))
            log_writer.writeheader()
        log_writer.writerow(row)
        log_file.flush()

        trainer.end_epoch()

    log_file.close()
    writer.close()
    print(f'Training finished in {(time.time() - t0) / 60:.1f} min. Per-epoch losses: {log_path}')


if __name__ == '__main__':
    main()
