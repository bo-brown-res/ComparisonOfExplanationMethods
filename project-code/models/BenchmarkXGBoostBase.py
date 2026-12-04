import time
import warnings

import numpy as np
import torch

warnings.filterwarnings('ignore', message='.*Falling back to prediction using DMatrix due to mismatched devices.*')

from models.BaseSKLearnModel import BaseSKLearnModel
from utils.model_utils import windowize


class BenchmarkXGBoostBase(BaseSKLearnModel):
    def __init__(self, config):
        super().__init__(config)
        self.use_sliding_window = config.get('use_sliding_window', False)
        self.kernel_size = config.get('kernel_size', None)
        self.early_stopping_rounds = config.get('early_stopping_rounds', None)

        self.n_estimators = config['n_estimators']
        self.max_depth = config['max_depth']
        self.lr = config['lr']
        self.subsample = config.get('subsample', 1.0)
        self.min_child_weight = config.get('min_child_weight', 1)
        self.n_jobs = config['num_threads']
        self.tree_method = config['tree_method']

        self.single_time_idx = None

        if self.tree_method == 'gpu_hist':
            self.tree_method = 'hist'
            self.xgb_device = 'cuda'
        else:
            self.xgb_device = 'cpu'

    def _prepare_input(self, x, to_device=False):
        if isinstance(x, dict):
            x = x['x']
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
        if self.use_sliding_window and x.ndim != 2:
            if getattr(self, 'single_time_idx', None) is not None:
                idx = self.single_time_idx
                if idx < 0:
                    idx = x.shape[1] + idx
                centered = self.config.get('sliding_window_centered', False)
                left_pad = (self.kernel_size - 1) // 2 if centered else self.kernel_size - 1
                right_pad = self.kernel_size - 1 - left_pad if centered else 0
                x_padded = np.pad(x, [(0, 0), (left_pad, right_pad), (0, 0)])
                x = x_padded[:, idx:idx + self.kernel_size, :]
                x = x.reshape(x.shape[0], -1)
            else:
                if x.shape[-2] != self.kernel_size:
                    x = windowize(x, self.config, self.kernel_size)
                x = x.reshape(x.shape[0] * x.shape[1], -1)
        elif x.ndim == 3:
            x = x.reshape(x.shape[0], -1)
        if isinstance(x, np.ndarray) and x.dtype == np.object_:
            x = x.astype(np.float32)
        if to_device and self.xgb_device == 'cuda' and self.config['device'] != 'cpu':
            x = torch.as_tensor(x, device=self.config['device'])
        return x

    def fit(self, x, y, eval_set=None):
        start_time = time.time()
        fit_params = {'verbose': False}

        if self.early_stopping_rounds is not None and eval_set is not None:
            eval_x = self._prepare_input(eval_set[0])
            eval_y = eval_set[1].flatten()
            if len(eval_set) == 2 and not isinstance(eval_set[0], tuple):
                fit_params['eval_set'] = [(eval_x, eval_y)]

        x_in = self._prepare_input(x)
        y_flat = y.flatten()

        class_weights = self.config.get('class_weights', None)
        if class_weights is not None:
            if isinstance(class_weights, torch.Tensor):
                class_weights = class_weights.numpy()
            fit_params['sample_weight'] = class_weights[y_flat.astype(int)]

        self.model.fit(x_in, y_flat, **fit_params)

        elapsed = time.time() - start_time
        name = self.__class__.__name__
        if self.early_stopping_rounds and eval_set:
            print(f"Fitting {name} took {elapsed:.1f}s (stopped at iteration {self.model.best_iteration})")
        else:
            print(f"Fitting {name} took {elapsed:.1f}s")

    def score(self, X, y):
        import sklearn.metrics
        return sklearn.metrics.r2_score(y.squeeze(), self.predict(X).squeeze())
