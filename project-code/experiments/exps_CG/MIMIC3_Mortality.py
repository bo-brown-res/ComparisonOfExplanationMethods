import torch

from defaults.DefaultDatasetConfigs import MIMIC3InHospitalMortality
from defaults.DefaultConfig import make_config
from run_experiments import run_experiment_set


def my_loss(x, y):
    try:
        return torch.nn.CrossEntropyLoss()(x.squeeze(), y.to(int).squeeze())
    except:
        return torch.nn.CrossEntropyLoss()(x, y.to(int))

# Configuration selected by the grid search and analyzed in the paper (used with --train_selected True).
SELECTED_CONFIG = {
    'BenchmarkXGBoostClassifier': {'tree_method': 'hist', 'max_depth': None, 'subsample': 0.8,
                                   'lr': 0.1, 'n_estimators': 100},
}


def main_experiment(**kwargs):
    dataset_configs = {
        'MIMIC3InHospitalMortality': MIMIC3InHospitalMortality
    }
    dataset_configs['MIMIC3InHospitalMortality']['data_load_path'] = kwargs['data_load_path']
    dataset_configs['MIMIC3InHospitalMortality']['data_save_path'] = kwargs['data_save_path']
    dataset_configs['MIMIC3InHospitalMortality']['train_loss_fn'] = my_loss
    if len(kwargs['model_classes']) > 0:
        dataset_configs['MIMIC3InHospitalMortality']['models'] = kwargs['model_classes']
    else:
        dataset_configs['MIMIC3InHospitalMortality']['models'] = {
            "BenchmarkXGBoostClassifier",
        }

    config = make_config(n_epochs=100, max_iter=100)

    tuning_config = {
        'BenchmarkLSTM': {'bidirectional': [False, True],
                          'h_dim': [32, 64, 128],
                          'n_layers': [1, 2, 3],
                          'lr': [0.001, 0.0001],
                          'dropout': [0.1]},
        'BenchmarkMiniROCKET': {'n_filters': [1000, 5000, 10000],
                                'h_dim': [32, 64, 128],
                                'dropout': [0.1],
                                'lr': [0.001, 0.0001],
                                'use_batchnorm': [True]},
        'BenchmarkTransformer': {'n_heads': [1, 2, 4],
                                 'bias': [False, True],
                                 'h_dim': [32, 64, 128],
                                 'dropout': [0.1],
                                 'lr': [0.001, 0.0001],
                                 'n_layers': [1, 2, 3]},
        'SKLearnLogisticRegressionClassifier': {'c_val': [0.001, 0.01, 0.1, 1],
                                               'penalty_fn': ['l1', 'l2', None]},
        'BenchmarkXGBoostClassifier': {'tree_method': ["hist"],
                                       'max_depth': ["3", "7", None],
                                       'subsample': [0.8, 1],
                                       'lr': [0.1, 0.01, 0.2],
                                       'n_estimators': [50, 100, 200]}
    }

    if kwargs.get('train_selected', False):
        selected = {m: dict(p) for m, p in SELECTED_CONFIG.items()}
        dataset_configs['MIMIC3InHospitalMortality']['models'] = set(selected)
        tuning_config = {m: {k: [v] for k, v in p.items()} for m, p in selected.items()}

    run_experiment_set(dataset_configs, config, tuning_config, n_reruns=kwargs['n_repetitions'], **kwargs)
