import time

import numpy as np
import sklearn
from threadpoolctl import threadpool_limits
from sklearn.linear_model import LogisticRegression

from models.BaseSKLearnModel import BaseSKLearnModel
from utils.model_utils import windowize


class SKLearnLogisticRegressionClassifier(BaseSKLearnModel):
    _SOLVER_MAP = {'l1': 'saga', 'l2': 'lbfgs', None: 'lbfgs', 'elasticnet': 'saga'}

    def __init__(self, config):
        super().__init__(config)

        self.use_sliding_window = config.get('use_sliding_window', False)
        self.kernel_size = config.get('kernel_size', None)

        penalty = config.get('penalty_fn', 'l2')
        solver = self._SOLVER_MAP.get(penalty, 'saga')
        cw = 'balanced' if config.get('balance_class_weights', False) else None

        # With sliding window each window is a single classification — no multi-output needed.
        # n_jobs=1: avoid joblib pickling huge arrays to /tmp; threadpoolctl handles BLAS threading.
        needs_multioutput = (
            not self.use_sliding_window
            and (np.sum([1 for x in config['output_shape'] if x > 1]) == len(config['output_shape'])
                 or len(config['output_shape']) >= 3)
        )

        if needs_multioutput:
            print(f"INFO - Using SKLearn MultiOutput Classifier")
            from sklearn.multioutput import MultiOutputClassifier
            self.isMultiLabel = True
            self.model = MultiOutputClassifier(
                estimator=LogisticRegression(
                    penalty=penalty,
                    max_iter=config.get('max_iter', 100),
                    C=config.get('c_val', 1.0),
                    class_weight=cw,
                    verbose=False,
                    n_jobs=1,
                    solver=solver,
                )
            )
        else:
            self.isMultiLabel = False
            self.model = LogisticRegression(
                penalty=penalty,
                max_iter=config.get('max_iter', 100),
                C=config.get('c_val', 1.0),
                class_weight=cw,
                verbose=False,
                n_jobs=1,
                solver=solver,
            )

    def fit(self, x, y):
        start_time = time.time()
        with threadpool_limits(limits=self.config['num_threads']):
            if self.use_sliding_window:
                stride = self.config.get('wstride', 1)
                x, y = windowize(x, self.config, self.kernel_size, stride=stride, y=y)
                n_samples = x.shape[0] * x.shape[1]
                x = x.reshape(n_samples, -1)
                y = y.reshape(n_samples)
            elif x.ndim > 2:
                x = x.reshape(x.shape[0], -1)
            self.model.fit(x, y)
        print(f"Fitting SKLearnLogisticRegression took {time.time() - start_time:.1f}s")

    def forward(self, x):
        if isinstance(x, dict):
            x = x['x']
        if isinstance(x, np.ndarray) is False:
            x = np.asarray(x)
        if self.use_sliding_window and x.ndim != 2:
            if x.shape[-2] != self.kernel_size:
                x = windowize(x, self.config, self.kernel_size)
            x = x.reshape(x.shape[0] * x.shape[1], -1)
        elif x.ndim > 2:
            x = x.reshape(x.shape[0], -1)
        preds = self.model.predict_proba(x)
        if self.isMultiLabel:
            preds = np.stack(preds, axis=1)
        preds = preds.reshape([-1] + list(self.config['output_shape']))
        return preds

    def score(self, X, y):
        return sklearn.metrics.r2_score(y.squeeze(), self.predict(X).squeeze())
