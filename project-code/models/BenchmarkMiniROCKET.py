import numpy as np
import torch

from models.BaseTorchModel import BaseTorchModel
from utils.model_utils import windowize


class BenchmarkMiniROCKET(BaseTorchModel):
    def __init__(self, config):
        super().__init__(config)

        hdim = config['h_dim']
        dropout = config['dropout']
        n_filters = config['n_filters']
        use_batchnorm = config['use_batchnorm']
        self.use_sliding_window = config.get('use_sliding_window', False)
        self.kernel_size = config.get('kernel_size', None)
        self.single_time_idx = None  # Set during explanations to compute only one window

        if self.use_sliding_window:
            self.inp_t = self.kernel_size
            self.out_shape = config['output_shape'][-1]
        else:
            self.out_shape = config['output_shape']

        from tsai.models.MINIROCKET_Pytorch import MiniRocket
        self.model = MiniRocket(
            c_in=self.inp_c,
            seq_len=self.inp_t,
            c_out=hdim,
            num_features=n_filters,
            max_dilations_per_kernel=32,
            bn=use_batchnorm,
            fc_dropout=dropout
        ).to(config['device'])
        self.fc = torch.nn.Linear(hdim, np.prod(self.out_shape))

    def precompute_features(self, dataloaders):
        """Calibrate backbone biases and optionally pre-compute features.

        When minirocket_batch_features=True (default): only calibrate biases,
        backbone runs per-batch during forward(). Lower memory, slightly slower.

        When minirocket_batch_features=False: calibrate + precompute all features
        upfront, replacing dataset tensors. Higher memory, faster training.
        """
        self._calibrate_backbone(dataloaders)

        if not self.config.get('minirocket_batch_features', False):
            backbone = self.model.backbone
            chunk_size = self.config.get('minirocket_chunk_size', 2048)
            stride = self.config.get('wstride', 1)

            for split in ['train', 'val', 'test']:
                if split not in dataloaders:
                    continue
                dataset = dataloaders[split].dataset
                if self.use_sliding_window:
                    self._precompute_sliding(dataset, backbone, chunk_size, stride)
                else:
                    self._precompute_standard(dataset, backbone, chunk_size)

            n_feat = dataloaders['train'].dataset.x.shape[-1]
            print(f"INFO - MiniRocket features pre-computed: {n_feat} features per instance")

    def _calibrate_backbone(self, dataloaders):
        """Calibrate MiniRocket backbone biases from training data."""
        backbone = self.model.backbone
        device = self.config['device']
        stride = self.config.get('wstride', 1)

        train_x = dataloaders['train'].dataset.x  # [N, T, C]
        if self.use_sliding_window:
            sample = train_x[:min(64, train_x.shape[0])]
            windowed = windowize(sample, self.config, self.kernel_size, stride=stride)
            B, T_w, W, C = windowed.shape
            cal_x = windowed.reshape(B * T_w, W, C).transpose(1, 2).contiguous().to(device)
            backbone.fit(cal_x)
        else:
            backbone.fit(train_x.transpose(1, 2).to(device))  # expects [N, C, T]
        print("INFO - MiniRocket biases calibrated")

    def _precompute_standard(self, dataset, backbone, chunk_size):
        """Pre-compute for non-sliding-window: [N, T, C] -> [N, num_features]."""
        device = self.config['device']
        x = dataset.x.transpose(1, 2)  # [N, C, T]
        features = []
        with torch.no_grad():
            for i in range(0, x.shape[0], chunk_size):
                features.append(backbone(x[i:i + chunk_size].to(device)))
        dataset.x = torch.cat(features, dim=0)  # [N, num_features] — on device (GPU)

    def _precompute_sliding(self, dataset, backbone, chunk_size, stride):
        """Pre-compute for sliding window: [N, T, C] -> [N, num_windows, num_features].

        Also downsamples y when stride > 1 to match window count.
        """
        device = self.config['device']
        all_features = []
        x = dataset.x  # [N, T, C]

        # Process in instance chunks to manage memory
        inst_chunk = max(1, chunk_size // 64)  # fewer instances per chunk
        with torch.no_grad():
            for i in range(0, x.shape[0], inst_chunk):
                chunk_x = x[i:i + inst_chunk]
                windowed = windowize(chunk_x, self.config, self.kernel_size, stride=stride)
                B, T_w, W, C = windowed.shape
                flat = windowed.reshape(B * T_w, W, C).transpose(1, 2).contiguous()

                # Run backbone in sub-chunks
                feats = []
                for j in range(0, flat.shape[0], chunk_size):
                    feats.append(backbone(flat[j:j + chunk_size].to(device)))
                feats = torch.cat(feats, dim=0)  # [B*T_w, num_features]
                all_features.append(feats.reshape(B, T_w, -1))

        dataset.x = torch.cat(all_features, dim=0)  # [N, num_windows, num_features] — on GPU

        # Downsample y to match window count
        if stride > 1:
            dataset.y = dataset.y[:, ::stride]

    def forward(self, batch):
        x = batch['x']
        num_features = self.model.backbone.num_features

        # Pre-computed features: non-sliding window [B, num_features]
        if x.ndim == 2:
            output = self.model.head(x)
            z = self.fc(output)
            z = z.reshape([z.shape[0]] + list(self.out_shape))
            return z

        # Pre-computed features: sliding window [B, num_windows, num_features]
        if self.use_sliding_window and x.shape[-1] == num_features:
            B, T, F = x.shape
            output = self.model.head(x.reshape(B * T, F))
            output = output.reshape(B, T, -1)
            z = self.fc(output)
            return z

        # Raw input: run backbone per-batch (used for batch_features mode and explanations)
        backbone = self.model.backbone
        head = self.model.head
        stride = self.config.get('wstride', 1)

        if self.use_sliding_window and x.ndim == 3:
            if 'y' in batch:
                x, batch['y'] = windowize(x, self.config, self.kernel_size, stride=stride, y=batch['y'])
            else:
                x = windowize(x, self.config, self.kernel_size, stride=stride)

        if self.use_sliding_window:
            # Single-window optimization: only compute the needed window during explanations
            if self.single_time_idx is not None:
                idx = self.single_time_idx
                if idx < 0:
                    idx = x.shape[1] + idx
                x = x[:, idx:idx + 1, :, :]  # [B, 1, W, C]

            B, T, W, C = x.shape
            x_flat = x.reshape(B * T, W, C).transpose(1, 2).contiguous()
            max_chunk = self.config.get('minirocket_chunk_size', 2048)
            with torch.no_grad():
                if x_flat.shape[0] > max_chunk:
                    bb_chunks = [backbone(x_flat[i:i + max_chunk]) for i in range(0, x_flat.shape[0], max_chunk)]
                    bb_out = torch.cat(bb_chunks, dim=0)
                else:
                    bb_out = backbone(x_flat)
            output = head(bb_out)
            output = output.reshape(B, T, -1)
            z = self.fc(output)
        else:
            with torch.no_grad():
                bb_out = backbone(x.transpose(1, 2))
            output = head(bb_out)
            z = self.fc(output)
            z = z.reshape([z.shape[0]] + list(self.out_shape))
        return z
