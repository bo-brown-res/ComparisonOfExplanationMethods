import numpy as np

from models.BenchmarkXGBoostBase import BenchmarkXGBoostBase


class BenchmarkXGBoostRegressor(BenchmarkXGBoostBase):
    def __init__(self, config):
        super().__init__(config)
        from xgboost import XGBRegressor
        self.model = XGBRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.lr,
            tree_method=self.tree_method,
            device=self.xgb_device,
            n_jobs=self.n_jobs,
            subsample=self.subsample,
            min_child_weight=self.min_child_weight,
            random_state=config.get('trial_rand_seed', None),
            early_stopping_rounds=self.early_stopping_rounds
        )

    def predict(self, X):
        return self.forward(X)

    def forward(self, x):
        x_in = self._prepare_input(x, to_device=True)
        preds = self.model.predict(x_in)
        if not isinstance(preds, np.ndarray):
            preds = np.asarray(preds)
        if getattr(self, 'single_time_idx', None) is not None:
            return preds.reshape([-1, 1] + list(self.config['output_shape'][1:]))
        return preds.reshape([-1] + list(self.config['output_shape']))
