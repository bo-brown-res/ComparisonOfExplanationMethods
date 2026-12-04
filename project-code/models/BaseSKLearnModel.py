from abc import abstractmethod

import torch
from threadpoolctl import threadpool_limits

from models import AutoModel


class BaseSKLearnModel(AutoModel):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.config['model_type'] = 'sklearn'
        self.model = None
        self.device = 'cpu'

    @abstractmethod
    def forward(self, X):
        pass

    def __call__(self, X, *args, **kwargs):
        if isinstance(X, dict) and 'x' in X and isinstance(X['x'], torch.Tensor):
            X['x'] = X['x'].detach()
        with threadpool_limits(limits=self.config.get('num_threads', 1)):
            return self.forward(X)

    def format_input_data(self, x, y):
        new_x = x.reshape([x.shape[0], -1])
        new_y = y.squeeze()
        return new_x, new_y

    def score(self, X, y):
        return self.model.score(X, y)

    def predict(self, X):
        z = self.forward(X)
        return z.argmax(axis=-1)

    def predict_proba(self, X):
        return self.forward(X)
