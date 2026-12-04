import numpy as np
import torch

from _external_libs.ConvTran.Models.AbsolutePositionalEncoding import tAPE
from models.BaseTorchModel import BaseTorchModel


class BenchmarkTransformer(BaseTorchModel):
    def __init__(self, config):
        super().__init__(config)

        self.model = torch.nn.Transformer(
            d_model=config['h_dim'],
            nhead=config['n_heads'],
            num_encoder_layers=config['n_layers'],
            num_decoder_layers=config['n_layers'],
            dim_feedforward=config['h_dim'],
            dropout=config['dropout'],
            activation=torch.nn.functional.relu,
            layer_norm_eps=1e-5,
            batch_first=True,
            bias=config['bias'],
        )
        out_shape = np.prod(config['output_shape'])
        in_seq_len = config['input_shape'][0]

        self.initial_projection = torch.nn.Linear(config['input_shape'][-1], config['h_dim'])
        self.pos_encoding = tAPE(d_model=config['h_dim'], dropout=0.1, max_len=in_seq_len, scale_factor=1.0)

        self.fc_layer_combined = config.get('fc_layer_combined', False)
        if self.fc_layer_combined:
            self.fc = torch.nn.Linear(config['h_dim'] * config['input_shape'][0], out_shape)
        else:
            self.fc = torch.nn.Linear(config['h_dim'], config['output_shape'][-1])

    def forward(self, batch):
        z = self.initial_projection(batch['x'])
        z = self.pos_encoding(z)
        output = self.model(z, z)
        if self.fc_layer_combined:
            output = output.flatten(1)
        outs = self.fc(output)

        return outs.reshape([-1] + list(self.config['output_shape']))
