import numpy as np
import torch

from dataloading.datasets_dataloaders_utils import DTDataset, build_dataloader


def construct_torch_dloaders(config, exp_data):
    datasets = {}
    dataloaders = {}

    for d_tag in ['train', 'val', 'test']:
        current_data = exp_data[d_tag]

        if isinstance(current_data['x'], list):
            current_data['x'] = np.stack(current_data['x'])
        if isinstance(current_data['y'], list):
            current_data['y'] = np.stack(current_data['y'])

        formatted_dataset_object = {
            "x": torch.from_numpy(current_data['x'].astype(np.float32)),
            "y": torch.from_numpy(current_data['y'].astype(np.float32)),
        }

        dataset = DTDataset(formatted_dataset_object)
        dataset.set_feature_names(exp_data['col_names'])
        datasets[d_tag] = dataset

        dataloader = build_dataloader(config, dataset)
        dataloaders[d_tag] = dataloader

    return dataloaders, datasets
