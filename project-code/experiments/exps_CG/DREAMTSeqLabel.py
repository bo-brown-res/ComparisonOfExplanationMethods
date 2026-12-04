import torch

from defaults.DefaultDatasetConfigs import DREAMTMulticlassSeqLabeling
from defaults.DefaultConfig import make_config
from run_experiments import run_experiment_set


def my_loss(y_hat, y):
    try:
        return torch.nn.CrossEntropyLoss()(y_hat.squeeze().transpose(1, 2), y.squeeze().to(torch.long))
    except:
        return torch.nn.CrossEntropyLoss()(y_hat.transpose(1, 2).squeeze(-1), y.argmax(-1).to(torch.long))


# Configuration selected by the grid search and analyzed in the paper (used with --train_selected True).
SELECTED_CONFIG = {
    'BenchmarkGRU': {'bidirectional': False, 'h_dim': 128, 'n_layers': 2, 'dropout': 0.1,
                     'use_sliding_window': False, 'weight_decay': 0.01},
}


def main_experiment(**kwargs):
    dataset_configs = {
        'DREAMTMulticlassSeqLabeling': DREAMTMulticlassSeqLabeling
    }
    dataset_configs['DREAMTMulticlassSeqLabeling']['data_load_path'] = kwargs['data_load_path']
    dataset_configs['DREAMTMulticlassSeqLabeling']['data_save_path'] = kwargs['data_save_path']
    dataset_configs['DREAMTMulticlassSeqLabeling']['train_loss_fn'] = my_loss
    if len(kwargs['model_classes']) > 0:
        dataset_configs['DREAMTMulticlassSeqLabeling']['models'] = kwargs['model_classes']
    else:
        dataset_configs['DREAMTMulticlassSeqLabeling']['models'] = {
            'BenchmarkMiniROCKET',
            'BenchmarkLSTM',
            'BenchmarkTransformer',
            'SKLearnLogisticRegressionClassifier',
            'BenchmarkXGBoostClassifier',
        }

    config = make_config(
        torch_compile=False,
        balance_class_weights=True,
        label_smoothing=0.0,
        lr=0.001,
        batch_size=128,
        n_epochs=100,
        calc_metrics_every_k=2,
        display_metrics_every_k=2,
        earlystop_valchecks_patience=5,
    )

    tuning_config = {
        'BenchmarkGRU': {
            'bidirectional': [False],
            'h_dim': [64,128],
            'n_layers': [2],
            'dropout': [0.1],
            'use_sliding_window': [False],
            # 'fc_layer_combined': [True, False],
            # 'kernel_size': [30],
            # 'wstride': [10],
            'weight_decay': [0.01],
        },
        'BenchmarkLSTM': {
            'bidirectional': [True],
            'h_dim': [32, 64, 128],
            'n_layers': [1, 3, 5],
            'dropout': [0.1],
            'use_sliding_window': [False],
            # 'fc_layer_combined': [True, False],
            'kernel_size': [30],
            'wstride': [10]
        },
        'BenchmarkMiniROCKET': {
            'n_filters': [100, 200, 500],
            'h_dim': [32, 64],
            'dropout': [0.1],
            'use_batchnorm': [True],
            'fc_layer_combined': [False, True], #[True, False],
            'use_sliding_window': [True], #[False, True],
            'kernel_size': [30],
            'wstride': [5]
        },
        'BenchmarkTransformer': {
            'n_heads': [1, 2, 4],
            'bias': [True],
            'h_dim': [64, 128],
            'dropout': [0.1, 0.2],
            'n_layers': [1, 3],
            'fc_layer_combined': [False],
            'weight_decay': [0.01],
        },
        'SKLearnLogisticRegressionClassifier': {
            'c_val': [1.0, 0.5, 2.0, 0.1, 5.0, 10.0],
            'penalty_fn': ['l2'],
            'use_sliding_window': [True],
            'kernel_size': [30],
            'sliding_window_centered': [False],
            'wstride': [1]
        },
        'BenchmarkXGBoostClassifier': {
            'tree_method': ["gpu_hist"],
            'max_depth': [2, 5, 10, None],
            'subsample': [0.8], #[1.0, 0.8],
            'lr': [0.1],
            'n_estimators': [100, 200],
            'use_sliding_window': [True],
            'kernel_size': [30],
            'early_stopping_rounds': [10],
            'device': [kwargs['device']],
            'min_child_weight': [2, 5, 10],
            'sliding_window_centered': [False],
            'wstride': [10]
        }
    }

    if kwargs.get('train_selected', False):
        selected = {m: dict(p) for m, p in SELECTED_CONFIG.items()}
        dataset_configs['DREAMTMulticlassSeqLabeling']['models'] = set(selected)
        tuning_config = {m: {k: [v] for k, v in p.items()} for m, p in selected.items()}

    run_experiment_set(dataset_configs, config, tuning_config, n_reruns=kwargs['n_repetitions'], **kwargs)
