import torch

from defaults.DefaultDatasetConfigs import DREAMTSequenceRegression
from defaults.DefaultConfig import make_config
from run_experiments import run_experiment_set


# Configuration selected by the grid search and analyzed in the paper (used with --train_selected True).
SELECTED_CONFIG = {
    'BenchmarkXGBoostRegressor': {'tree_method': 'gpu_hist', 'max_depth': 10, 'subsample': 0.8, 'lr': 0.1,
                                  'n_estimators': 200, 'use_sliding_window': True, 'kernel_size': 30,
                                  'sliding_window_centered': False, 'early_stopping_rounds': 10,
                                  'min_child_weight': 10},
}


def main_experiment(**kwargs):
    dataset_configs = {
        'DREAMTSequenceRegression': DREAMTSequenceRegression
    }
    dataset_configs['DREAMTSequenceRegression']['data_load_path'] = kwargs['data_load_path']
    dataset_configs['DREAMTSequenceRegression']['data_save_path'] = kwargs['data_save_path']
    dataset_configs['DREAMTSequenceRegression']['train_loss_fn'] = torch.nn.MSELoss()
    if len(kwargs['model_classes']) > 0:
        dataset_configs['DREAMTSequenceRegression']['models'] = kwargs['model_classes']
    else:
        dataset_configs['DREAMTSequenceRegression']['models'] = {
            'BenchmarkLSTM',
            'SKLearnElasticNetRegression',
            'BenchmarkXGBoostRegressor',
            'BenchmarkTransformer',
            'BenchmarkMiniROCKET',
        }

    config = make_config(
        torch_compile=False,
        learning_rate=0.001
    )

    tuning_config = {
        # 'BenchmarkLSTM': {'bidirectional': [ True],
        #                   'h_dim': [32, 64, 128],
        #                   'n_layers': [1, 2, 3],
        #                   'use_sliding_window': [False],
        #                   'dropout': [0.1]},
        'BenchmarkLSTM': {'bidirectional': [ True],
                    'h_dim': [32, 64, 128],
                    'n_layers': [1,2,5],
                    'use_sliding_window': [False],
                    'fc_layer_combined': [True, False],
                    'kernel_size': [30],
                    'dropout': [0.1]},
        'BenchmarkGRU': {'bidirectional': [False],
                    'h_dim': [32, 64, 128],
                    'n_layers': [1,3,5],
                    'use_sliding_window': [False],
                    'fc_layer_combined': [False],
                    'kernel_size': [30],
                    'dropout': [0.1]},
        'BenchmarkMiniROCKET': {'n_filters': [1000, 500, 100], #[10000, 5000, 1000],
                                'h_dim': [32, 64],
                                'dropout': [0.1],
                                'use_batchnorm': [True],
                                'use_sliding_window': [True],
                                'sliding_window_centered': [False],
                                'kernel_size': [30],
                                'wstride': [1]},
        'BenchmarkTransformer': {'n_heads': [1, 2],
                                 'fc_layer_combined': [True, False],
                                 'bias': [True],
                                 'lr': [0.001],
                                 'h_dim': [32, 64],
                                 'dropout': [0.1],
                                 'use_sliding_window': [False],
                                 'n_layers': [1, 3]},
        'SKLearnElasticNetRegression': {'alpha': [0.1], #[0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
                                    'l1_ratio': [0.1], #[0.1, 0.3, 0.5, 0.7, 0.9],
                                    'use_sliding_window': [True],
                                    'kernel_size': [30],
                                    'sliding_window_centered': [False, True],
                                    }, #[30, 60, 90]},
        'BenchmarkXGBoostRegressor': {'tree_method': ["gpu_hist"],
                                       'max_depth': [5, 10, None], #[2, 5, 10, None],
                                       'subsample': [0.8],
                                       'lr': [0.1],
                                       'n_estimators': [200, 150, 100],# [100, 200, 150],
                                       'use_sliding_window': [True],
                                       'kernel_size': [30],
                                       'sliding_window_centered': [False],
                                       'early_stopping_rounds': [10],
                                       'device': [kwargs['device']],
                                       'min_child_weight': [2, 5, 10]
                                       }
    }

    if kwargs.get('train_selected', False):
        selected = {m: dict(p) for m, p in SELECTED_CONFIG.items()}
        selected['BenchmarkXGBoostRegressor']['device'] = kwargs['device']
        dataset_configs['DREAMTSequenceRegression']['models'] = set(selected)
        tuning_config = {m: {k: [v] for k, v in p.items()} for m, p in selected.items()}

    run_experiment_set(dataset_configs, config, tuning_config, n_reruns=kwargs['n_repetitions'], **kwargs)
