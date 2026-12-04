import time

import numpy as np
import sklearn
from threadpoolctl import threadpool_limits
from sklearn.linear_model import ElasticNet

from models.BaseSKLearnModel import BaseSKLearnModel
from utils.model_utils import windowize


class SKLearnElasticNetRegression(BaseSKLearnModel):
    def __init__(self, config):
        super().__init__(config)
        self.use_sliding_window = config.get('use_sliding_window', False)
        self.kernel_size = config.get('kernel_size', None)

        self.model = ElasticNet(
            alpha=config['alpha'],
            l1_ratio=config['l1_ratio'],
        )

    def fit(self, x, y):
        start_time = time.time()
        with threadpool_limits(limits=self.config['num_threads']):
            if self.use_sliding_window:
                stride = self.config.get('wstride', 1)
                if y.ndim == 3:
                    x, y = windowize(x, self.config, self.kernel_size, stride=stride, y=y)
                    y = y.reshape(-1, y.shape[-1])
                else:
                    x = windowize(x, self.config, self.kernel_size, stride=stride)
                x = x.reshape(-1, x.shape[-2] * x.shape[-1])
            self.model.fit(x, y)
        print(f"Fitting SKLearnElasticNetRegression took {time.time() - start_time:.1f}s")

    def predict(self, X):
        return self.forward(X)

    def forward(self, x):
        if isinstance(x, dict):
            x = x['x'].flatten(1)
        if self.use_sliding_window:
            x = windowize(x, self.config, self.kernel_size)
            x = x.reshape(-1, x.shape[-2] * x.shape[-1])
        preds = self.model.predict(x)
        preds = preds.reshape([-1] + list(self.config['output_shape']))
        return preds

    def score(self, X, y):
        return sklearn.metrics.r2_score(y.squeeze(), self.predict(X).squeeze())
