"""Training dataset for Noisier2Noise-based IDR / MTIDR.

Each training file is a MATLAB .mat file holding one 2D patch of the observed
data under the key ``noisy_block`` (time x trace). The noise sample n_e added
to build the noisier input comes from one of two sources (``data.noise_source``):

* ``patch``: every training file also stores its own noise patch under the key
  ``noise_block`` (used for the synthetic examples).
* ``file``: noise patches are cropped at random positions from the noise
  record in ``data.noise_file`` (.mat file with the key ``noise``; used for
  the FORGE example). ``noise_file`` may also be a list of files, in which
  case each crop is taken from one of them chosen at random.

When ``two_noise=True`` (MTIDR), a second, independent noise patch ``noise_b``
is returned for the teacher branch of the consistency loss (equation 9).
"""
import os
import random

import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import Dataset

AUGMENTATIONS = ('h_flip', 'v_flip', 'rot90', 'rot180', 'rot270')


def _augment(tensor, aug_type):
    """Apply one augmentation to a (1, nt, nr) tensor."""
    if aug_type == 'h_flip':      # flip along traces
        return torch.flip(tensor, dims=[2])
    if aug_type == 'v_flip':      # flip along time
        return torch.flip(tensor, dims=[1])
    if aug_type == 'rot90':
        return torch.flip(torch.transpose(tensor, 1, 2), dims=[2])
    if aug_type == 'rot180':
        return torch.flip(tensor, dims=[1, 2])
    if aug_type == 'rot270':
        return torch.flip(torch.transpose(tensor, 1, 2), dims=[1])
    raise ValueError(aug_type)


def random_augment(*tensors, original_ratio=0.5):
    """Apply the same random augmentation to all tensors.

    The data are left unchanged with probability ``original_ratio``; otherwise
    one of the five augmentations is chosen with equal probability.
    """
    prob = random.random()
    if prob < original_ratio:
        return tensors
    idx = int((prob - original_ratio) / (1.0 - original_ratio) * len(AUGMENTATIONS))
    aug_type = AUGMENTATIONS[min(idx, len(AUGMENTATIONS) - 1)]
    return tuple(_augment(t, aug_type) for t in tensors)


def _to_tensor(array):
    return torch.from_numpy(np.ascontiguousarray(array)).unsqueeze(0).float()


class DASPatchDataset(Dataset):
    def __init__(self, train_dir, noise_source='patch', noise_file=None,
                 augment=True, two_noise=False):
        self.train_dir = train_dir
        self.noise_source = noise_source
        self.augment = augment
        self.two_noise = two_noise

        self.files = sorted(f for f in os.listdir(train_dir)
                            if f.endswith('.mat') and not f.startswith('.'))
        if not self.files:
            raise FileNotFoundError(f'No .mat training files found in {train_dir}')

        if noise_source == 'file':
            if noise_file is None:
                raise ValueError("data.noise_file is required when data.noise_source is 'file'")
            files = noise_file if isinstance(noise_file, (list, tuple)) else [noise_file]
            self.noise_records = [sio.loadmat(f)['noise'] for f in files]
            for f, n in zip(files, self.noise_records):
                print(f'Loaded noise record {n.shape} from {f}')

    def __len__(self):
        return len(self.files)

    def _load(self, index):
        return sio.loadmat(os.path.join(self.train_dir, self.files[index]))

    def _crop_noise(self, nt, nr):
        """Random (nt, nr) crop from one of the noise records."""
        record = random.choice(self.noise_records)
        noise_nt, noise_nr = record.shape
        if noise_nt < nt or noise_nr < nr:
            raise ValueError(f'Noise record {record.shape} is smaller than the patch {(nt, nr)}')
        t_end = random.randint(nt, noise_nt)
        r_end = random.randint(nr, noise_nr)
        return record[t_end - nt:t_end, r_end - nr:r_end]

    def _noise_patch(self, index, data, nt, nr):
        if self.noise_source == 'patch':
            return data['noise_block'] if data is not None else self._load(index)['noise_block']
        return self._crop_noise(nt, nr)

    def __getitem__(self, index):
        data = self._load(index)
        raw = data['noisy_block']
        nt, nr = raw.shape
        tensors = [_to_tensor(raw), _to_tensor(self._noise_patch(index, data, nt, nr))]

        if self.two_noise:
            if self.noise_source == 'patch':
                # independent noise realization: the noise patch of another sample
                other = random.randrange(len(self.files) - 1) if len(self.files) > 1 else 0
                other = other + 1 if other >= index and len(self.files) > 1 else other
                noise_b = self._noise_patch(other, None, nt, nr)
            else:
                noise_b = self._crop_noise(nt, nr)
            tensors.append(_to_tensor(noise_b))

        if self.augment:
            tensors = random_augment(*tensors)

        sample = {'raw': tensors[0], 'noise': tensors[1]}
        if self.two_noise:
            sample['noise_b'] = tensors[2]
        return sample
