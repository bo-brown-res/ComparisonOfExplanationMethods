import numpy as np
import torch

from models.BaseTorchModel import BaseTorchModel
from utils.enums import Tasks
from utils.model_utils import windowize


class BenchmarkLSTM(BaseTorchModel):
    def __init__(self, config):
        super().__init__(config)
        bidir_multiplier = 2 if config['bidirectional'] else 1
        self.is_sequence = Tasks.IS_SEQUENCE(config['task'])
        self.lstm_output_mode = config.get('lstm_output_mode', 'last_hidden')
        self.kernel_size = config.get('kernel_size', None)
        self.use_sliding_window = config.get('use_sliding_window', False) and self.kernel_size is not None

        self.model = torch.nn.LSTM(
            input_size=config['input_shape'][-1],
            hidden_size=config['h_dim'],
            num_layers=config['n_layers'],
            batch_first=True,
            dropout=config['dropout'],
            bidirectional=config['bidirectional'],
        )

        if self.use_sliding_window:
            if self.lstm_output_mode == 'flatten_all':
                # Flatten all hidden states within each window: [B*W, kernel_size*h_dim*bidir] -> [B*W, n_classes]
                self.fc = torch.nn.Linear(config['h_dim'] * self.kernel_size * bidir_multiplier, config['output_shape'][-1])
            else:
                # Last hidden state per window: [B*W, h_dim*bidir] -> [B*W, n_classes]
                self.fc = torch.nn.Linear(config['h_dim'] * bidir_multiplier, config['output_shape'][-1])
        elif self.is_sequence:
            # Per-timestep FC: [B, T, h_dim*bidir] -> [B, T, n_classes]
            self.fc = torch.nn.Linear(config['h_dim'] * bidir_multiplier, config['output_shape'][-1])
        elif self.lstm_output_mode == 'flatten_all':
            # Flatten all timesteps: [B, T*h_dim*bidir] -> [B, n_classes]
            output_shape_comb = np.prod(config['output_shape'])
            self.fc = torch.nn.Linear(config['h_dim'] * config['input_shape'][0] * bidir_multiplier, output_shape_comb)
        else:
            # Final-hidden FC: [B, h_dim*bidir] -> [B, prod(output_shape)]
            output_shape_comb = int(np.prod(config['output_shape']))
            self.fc = torch.nn.Linear(config['h_dim'] * bidir_multiplier, output_shape_comb)

    def forward(self, batch):
        x = batch['x']

        # Sliding window: windowize raw 3D input into [B, num_windows, kernel_size, C]
        if self.use_sliding_window and x.ndim == 3:
            stride = self.config.get('wstride', 1)
            if 'y' in batch:
                x, batch['y'] = windowize(x, self.config, self.kernel_size, stride=stride, y=batch['y'])
            else:
                x = windowize(x, self.config, self.kernel_size, stride=stride)

        if self.use_sliding_window:
            B, T_w, W, C = x.shape
            # Process each window independently: [B*T_w, W, C]
            x_flat = x.reshape(B * T_w, W, C)
            output, (hn, cn) = self.model(x_flat)

            if self.lstm_output_mode == 'flatten_all':
                # Flatten all timestep hidden states within window
                z = self.fc(output.flatten(1))  # [B*T_w, W*h_dim*bidir] -> [B*T_w, n_classes]
            else:
                # Use final hidden state of each window
                if self.model.bidirectional:
                    h = torch.cat([hn[-2], hn[-1]], dim=-1)
                else:
                    h = hn[-1]
                z = self.fc(h)  # [B*T_w, n_classes]

            z = z.reshape(B, T_w, -1)  # [B, num_windows, n_classes]
            return z

        # Non-sliding-window paths
        output, (hn, cn) = self.model(x)

        if self.is_sequence:
            z = self.fc(output)
        elif self.lstm_output_mode == 'flatten_all':
            z = self.fc(output.flatten(1))
        else:
            if self.model.bidirectional:
                h = torch.cat([hn[-2], hn[-1]], dim=-1)
            else:
                h = hn[-1]
            z = self.fc(h)

        z = z.view([z.shape[0]] + list(self.config['output_shape']))
        return z
