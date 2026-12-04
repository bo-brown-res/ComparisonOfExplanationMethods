import numpy as np
import pandas as pd
import torch

from utils.enums import Tasks


def np_softmax(x, axis=-1):
    e_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e_x / e_x.sum(axis=axis, keepdims=True)

class SingleValueOutputWrapper(torch.nn.Module):
    def __init__(self, model, config):
        super().__init__()
        self.model = model
        self.config = config
        self.device = config['device']
        self.outtype = config['task']
        self.output_type = 'np'
        self.input_type = 'np'
        self.max_batch_size = config.get('svow_batch_size', 7000)
        self.activate_thresholding = False

        self.active_threshold = None
        self.dim2_to_explain = None
        self.dim1_to_explain = None
        self.needs_softmax = False
        self.force_binary_output = True

        # Pre-computed task booleans (avoid repeated enum lookups in hot path)
        self._is_sequence = Tasks.IS_SEQUENCE(config['task'])
        self._is_multiclass = Tasks.IS_MULTICLASS(config['task'])
        self._is_multilabel = Tasks.IS_MULTILABEL(config['task'])
        self._is_regression = Tasks.IS_REGRESSION(config['task'])
        self._required_ndim = len(config['input_shape']) + 1
        self._required_shape = [-1] + list(config['input_shape'])
        self._is_sklearn = config.get('model_type') == 'sklearn'
        self._single_time_active = False
        self._use_autocast = (
            config.get('explain_autocast', False)
            and 'cuda' in str(config.get('device', ''))
        )

    def set_dim1_to_explain(self, v):
        self.dim1_to_explain = v

    def set_dim2_to_explain(self, v):
        self.dim2_to_explain = v

    def set_regression_threshold(self, t):
        self.active_threshold = t

    def forward(self, x):
        if isinstance(x, dict):
            working_x = x
        elif isinstance(x, list):
            working_x = {'x': np.stack(x)}
        else:
            working_x = {'x': x}

        # Normalize input to numpy (keep on CPU to avoid GPU bloat from large SHAP batches)
        if isinstance(working_x['x'], pd.DataFrame):
            working_x['x'] = working_x['x'].to_numpy(dtype=np.float32)
        elif isinstance(working_x['x'], torch.Tensor):
            arr = working_x['x'].cpu().numpy()
            working_x['x'] = arr if arr.dtype == np.float32 else arr.astype(np.float32)
        elif isinstance(working_x['x'], np.ndarray):
            if working_x['x'].dtype != np.float32:
                working_x['x'] = working_x['x'].astype(np.float32)

        if working_x['x'].ndim != self._required_ndim:
            working_x['x'] = working_x['x'].reshape(self._required_shape)

        # Single-window optimization: tell sliding-window model to compute only the needed window
        _single_time_opt = (
            self._is_sequence
            and self.dim1_to_explain is not None
            and self.dim1_to_explain != -1
            and hasattr(self.model, 'single_time_idx')
            and self.config.get('num_parallel_configs', 1) <= 1
        )
        if _single_time_opt:
            self.model.single_time_idx = self.dim1_to_explain
            self._single_time_active = True

        n = working_x['x'].shape[0]
        if self._is_sklearn:
            # Pure numpy path — no torch context overhead
            if n > self.max_batch_size:
                outs = []
                for idx_start in range(0, n, self.max_batch_size):
                    chunk_np = working_x['x'][idx_start:idx_start + self.max_batch_size]
                    outs.append(self.model({'x': chunk_np}))
                raw_outs = np.concatenate(outs, axis=0)
            else:
                raw_outs = self.model(working_x)
        else:
            with torch.no_grad(), torch.autocast('cuda', enabled=self._use_autocast):
                if n > self.max_batch_size:
                    outs = []
                    for idx_start in range(0, n, self.max_batch_size):
                        chunk_np = working_x['x'][idx_start:idx_start + self.max_batch_size]
                        if self.input_type == 'torch':
                            microbatch = {'x': torch.from_numpy(chunk_np).to(self.device, torch.float32)}
                        else:
                            microbatch = {'x': chunk_np}
                        out = self.model(microbatch)
                        if isinstance(out, torch.Tensor):
                            out = out.cpu()
                        outs.append(out)
                    if isinstance(outs[0], np.ndarray):
                        raw_outs = np.concatenate(outs, axis=0)
                    else:
                        raw_outs = torch.concat(outs, dim=0)
                else:
                    if self.input_type == 'torch':
                        working_x['x'] = torch.from_numpy(working_x['x']).to(self.device, torch.float32)
                    raw_outs = self.model(working_x)

        if _single_time_opt:
            self.model.single_time_idx = None

        z = self._transform_output(raw_outs)
        return z

    def _transform_output(self, raw_outs):
        """Shared output transform logic using pre-computed booleans."""
        if isinstance(raw_outs, torch.Tensor):
            raw_outs = raw_outs.cpu().detach().numpy()

        if self._is_sequence:
            if self._single_time_active:
                shaped_outs = raw_outs[:, 0, :]
                self._single_time_active = False
            else:
                shaped_outs = raw_outs[:, self.dim1_to_explain, :]
        else:
            shaped_outs = raw_outs.squeeze(1)

        if self.needs_softmax:
            shaped_outs = np_softmax(shaped_outs, axis=-1)

        if self._is_multiclass:
            if self.force_binary_output:
                if self.dim2_to_explain == -1:
                    target_vals = shaped_outs[:, self.dim2_to_explain:]
                else:
                    target_vals = shaped_outs[:, self.dim2_to_explain:self.dim2_to_explain + 1]
                allother_vals = shaped_outs.sum(axis=-1)[:, None] - target_vals
                shaped_outs = np.concatenate([allother_vals, target_vals], axis=-1)

        if self._is_multilabel:
            shaped_outs = shaped_outs[:, self.dim1_to_explain, :]

        if self._is_regression and self.activate_thresholding:
            below_val = (self.active_threshold - shaped_outs).reshape(shaped_outs.shape[0])
            above_val = (shaped_outs - self.active_threshold).reshape(shaped_outs.shape[0])

            z = np_softmax(np.stack([below_val, above_val], axis=-1), axis=-1)
        else:
            z = shaped_outs

        if self.output_type == 'np' and isinstance(z, torch.Tensor):
            z = z.cpu().detach().numpy()
        elif self.output_type == 'torch' and isinstance(z, np.ndarray):
            z = torch.from_numpy(z)

        return z

    def get_callable(self, method_name=None):
        return self

    def predict(self, batch):
        outs = self.forward(batch)
        return outs.argmax(-1)

    def predict_proba(self, batch):
        return self.forward(batch)

def get_categorical_continuous_feats(data, config, makemap=False):
    threshold_catg_cont = config['n_uniques_to_be_continuous']

    known_catg_pattern = ['glasgow']
    known_cont_pattern = ['capillary_refill_rate']

    non_numeric_columns = data.select_dtypes(exclude=['number']).columns
    numeric_columns = data.select_dtypes(include=['number']).columns

    continuous_fs = []
    categorical_fs = list(non_numeric_columns)

    for col_name in numeric_columns:
        n_unique = data[col_name].nunique()
        is_cont_pattern = any(z in col_name for z in known_cont_pattern)
        is_catg_pattern = any(z in col_name for z in known_catg_pattern)
        if (n_unique > threshold_catg_cont or is_cont_pattern) and not is_catg_pattern:
            continuous_fs.append(col_name)
        else:
            categorical_fs.append(col_name)

    if makemap:
        from sklearn.preprocessing import LabelEncoder
        category_map = {}
        for col in categorical_fs:
            if not isinstance(col, int):
                col = int(data.columns.get_loc(col))
            le = LabelEncoder()
            try:
                _ = le.fit_transform(data.iloc[:, col])
            except (AttributeError, IndexError):
                raise
            category_map[col] = [str(x) for x in list(le.classes_)]
        categorical_fs = category_map
        continuous_fs = None

    return categorical_fs, continuous_fs
