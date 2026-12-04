import torch

from defaults.DefaultDatasetConfigs import MIMIC3LengthOfStay
from defaults.DefaultConfig import make_config
from run_experiments import run_experiment_set


# Configuration selected by the grid search and analyzed in the paper (used with --train_selected True).
SELECTED_CONFIG = {
    'BenchmarkXGBoostRegressor': {'tree_method': 'hist', 'max_depth': 7, 'subsample': 0.8, 'lr': 0.1,
                                  'n_estimators': 100, 'use_sliding_window': False,
                                  'early_stopping_rounds': 10, 'min_child_weight': 10},
}


def main_experiment(**kwargs):
    dataset_configs = {
        'MIMIC3LengthOfStay': MIMIC3LengthOfStay
    }
    dataset_configs['MIMIC3LengthOfStay']['data_load_path'] = kwargs['data_load_path']
    dataset_configs['MIMIC3LengthOfStay']['data_save_path'] = kwargs['data_save_path']
    dataset_configs['MIMIC3LengthOfStay']['train_loss_fn'] = torch.nn.MSELoss()
    if len(kwargs['model_classes']) > 0:
        dataset_configs['MIMIC3LengthOfStay']['models'] = kwargs['model_classes']
    else:
        dataset_configs['MIMIC3LengthOfStay']['models'] = {
            'BenchmarkTransformer',
            'BenchmarkMiniROCKET',
            'BenchmarkLSTM',
            "SKLearnElasticNetRegression",
            "BenchmarkXGBoostRegressor",
        }

    config = make_config(
        remix_data=True,
        fc_layer_combined=True,
        use_autocast=False,
        cudnn_benchmark=False,
        n_epochs=100,
        max_iter=100,
    )

    tuning_config = {
        'BenchmarkLSTM': {
            'bidirectional': [True],
            'h_dim': [32, 64, 128],
            'n_layers': [1, 2],
            # 'lr': [0.001, 0.0001],
            'dropout': [0.1]
            },
        'BenchmarkMiniROCKET': {
            'n_filters': [1000, 5000, 10000],
            'h_dim': [32, 64, 128],
            'dropout': [0.1],
            # 'lr': [0.001, 0.0001],
            'use_batchnorm': [True],
            'use_sliding_window': [False]
            },
        'BenchmarkTransformer': {
            'n_heads': [1, 2, 4],
            'bias': [True],
            'h_dim': [32, 64, 128],
            'dropout': [0.1],
            # 'lr': [0.001, 0.0001],
            'n_layers': [1, 2, 3]
            },
        'SKLearnElasticNetRegression': {
            'alpha': [0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
            'l1_ratio': [0.1, 0.25, 0.5, 0.75, 0.9],
            'use_sliding_window': [False],
            },
        'BenchmarkXGBoostRegressor': {
            'tree_method': ["hist"],
            'max_depth': [7], #["3", "5", "7", None],
            'subsample': [0.8],
            'lr': [0.1], #[0.1, 0.2],
            'n_estimators':[100],# [100, 150, 200],
            'use_sliding_window': [False],
            'early_stopping_rounds': [10],
            'min_child_weight': [10], #[2, 5, 10],
            }
    }

    if kwargs.get('train_selected', False):
        selected = {m: dict(p) for m, p in SELECTED_CONFIG.items()}
        dataset_configs['MIMIC3LengthOfStay']['models'] = set(selected)
        tuning_config = {m: {k: [v] for k, v in p.items()} for m, p in selected.items()}

    run_experiment_set(dataset_configs, config, tuning_config, n_reruns=kwargs['n_repetitions'], **kwargs)
