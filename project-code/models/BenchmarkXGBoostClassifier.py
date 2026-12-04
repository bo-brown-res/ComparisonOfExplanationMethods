import numpy as np

from models.BenchmarkXGBoostBase import BenchmarkXGBoostBase


class BenchmarkXGBoostClassifier(BenchmarkXGBoostBase):
    def __init__(self, config):
        super().__init__(config)
        from xgboost import XGBClassifier
        self.model = XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.lr,
            tree_method=self.tree_method,
            device=self.xgb_device,
            n_jobs=self.n_jobs,
            subsample=self.subsample,
            min_child_weight=self.min_child_weight,
            objective=config.get('xgb_objective', None),
            random_state=config.get('trial_rand_seed', None),
            early_stopping_rounds=self.early_stopping_rounds
        )

    def forward(self, x):
        x_in = self._prepare_input(x, to_device=True)
        preds = self.model.predict_proba(x_in)
        if not isinstance(preds, np.ndarray):
            preds = np.asarray(preds)
        if preds.shape[-1] != self.model.n_classes_ and self.model.n_classes_ == 2:
            preds = np.stack([1 - preds, preds], axis=-1)
        if getattr(self, 'single_time_idx', None) is not None:
            return preds.reshape([-1, 1] + list(self.config['output_shape'][1:]))
        return preds.reshape([-1] + list(self.config['output_shape']))
