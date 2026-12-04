import numpy as np
import torch

from models.BaseTorchModel import BaseTorchModel
from utils.enums import Tasks
from utils.model_utils import windowize


class BenchmarkGRU(BaseTorchModel):
    def __init__(self, config):
        super().__init__(config)
        bidir_multiplier = 2 if config['bidirectional'] else 1
        self.is_sequence = Tasks.IS_SEQUENCE(config['task'])
        self.use_sliding_window = config.get('use_sliding_window', False)
        self.kernel_size = config.get('kernel_size', None)

        self.model = torch.nn.GRU(
            input_size=config['input_shape'][-1],
            hidden_size=config['h_dim'],
            num_layers=config['n_layers'],
            batch_first=True,
            dropout=config['dropout'],
            bidirectional=config['bidirectional'],
        )

        if self.use_sliding_window:
            self.fc = torch.nn.Linear(config['h_dim'] * bidir_multiplier, config['output_shape'][-1])
        elif self.is_sequence:
            self.fc = torch.nn.Linear(config['h_dim'] * bidir_multiplier, config['output_shape'][-1])
        else:
            output_shape_comb = int(np.prod(config['output_shape']))
            self.fc = torch.nn.Linear(config['h_dim'] * bidir_multiplier, output_shape_comb)

    def forward(self, batch):
        x = batch['x']

        if self.use_sliding_window and x.ndim == 3:
            stride = self.config.get('wstride', 1)
            if 'y' in batch:
                x, batch['y'] = windowize(x, self.config, self.kernel_size, stride=stride, y=batch['y'])
            else:
                x = windowize(x, self.config, self.kernel_size, stride=stride)

        if self.use_sliding_window:
            B, T_w, W, C = x.shape
            x_flat = x.reshape(B * T_w, W, C)
            output, hn = self.model(x_flat)
            if self.model.bidirectional:
                h = torch.cat([hn[-2], hn[-1]], dim=-1)
            else:
                h = hn[-1]
            z = self.fc(h)
            z = z.reshape(B, T_w, -1)
            return z

        output, hn = self.model(x)

        if self.is_sequence:
            z = self.fc(output)
        else:
            if self.model.bidirectional:
                h = torch.cat([hn[-2], hn[-1]], dim=-1)
            else:
                h = hn[-1]
            z = self.fc(h)

        z = z.view([z.shape[0]] + list(self.config['output_shape']))
        return z
