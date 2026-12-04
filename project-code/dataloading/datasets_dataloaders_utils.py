from typing import Tuple

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset


def build_dataloader(config, torch_ds):
    torch_ds.to(config['device'])
    loader = DataLoader(torch_ds,
                        batch_size=config['batch_size'],
                        shuffle=True,
                        drop_last=config.get('drop_last', False),
                        pin_memory=False,
                        num_workers=config.get('n_dl_workers', 0))
    return loader


class DTDataset(Dataset[Tuple[Tensor, ...]]):
    def __init__(self, tensors) -> None:
        dt_sizes = [v.shape[0] for v in tensors.values()]
        for i,s in enumerate(dt_sizes):
                assert s == np.mean(dt_sizes), "FATAL - Dataset tensors are not the same size"

        self.x = tensors['x']
        self.y = tensors['y']

    def set_feature_names(self, new_names):
        self.feature_names = new_names

    def get_feature_names(self):
        return self.feature_names

    def __getitem__(self, index):
        batch = {
            'x': self.x[index],
            'y': self.y[index],
        }
        return batch

    def __len__(self):
        return self.x.size(0)

    def to(self, device):
        self.x = self.x.to(device)
        self.y = self.y.to(device)
        return self
