from functools import partial

import torch

from defaults.DefaultDatasetConfigs import PhysionetECGChallenge
from defaults.DefaultConfig import make_config
from run_experiments import run_experiment_set


def multilabel_bce_loss(x, y, class_weight=None):
    # x: [B, ..., 2] raw logits for binary classification of each label
    # y: [B, ...] integer labels (0 or 1) per label
    pos_logits = x[..., 1] - x[..., 0]
    targets = y.float()
    pos_weight = None
    if class_weight == 'balanced':
        t_flat = targets.reshape(-1, targets.shape[-1])
        n_pos = t_flat.sum(dim=0)
        n_neg = t_flat.shape[0] - n_pos
        pos_weight = (n_neg / (n_pos + 1e-8)).to(x.device)
    return torch.nn.functional.binary_cross_entropy_with_logits(
        pos_logits, targets, pos_weight=pos_weight)

# Configuration selected by the grid search and analyzed in the paper (used with --train_selected True).
SELECTED_CONFIG = {
    'BenchmarkMiniROCKET': {'n_filters': 10000, 'h_dim': 64, 'dropout': 0.1, 'use_batchnorm': True,
                            'use_sliding_window': False},
}


def main_experiment(**kwargs):
    dataset_configs = {
        'PhysionetECGChallenge': PhysionetECGChallenge
    }
    dataset_configs['PhysionetECGChallenge']['data_load_path'] = kwargs['data_load_path']
    dataset_configs['PhysionetECGChallenge']['data_save_path'] = kwargs['data_save_path']
    # dataset_configs['PhysionetECGChallenge']['preproc_config']['preproc_info']['overlap_chunking'] = False
    dataset_configs['PhysionetECGChallenge']['train_loss_fn'] = partial(
        multilabel_bce_loss, class_weight='balanced')
    dataset_configs['PhysionetECGChallenge']['n_categories'] = 'calculate'
    if len(kwargs['model_classes']) > 0:
        dataset_configs['PhysionetECGChallenge']['models'] = kwargs['model_classes']
    else:
        dataset_configs['PhysionetECGChallenge']['models'] = {
            'BenchmarkLSTM',
            'BenchmarkTransformer',
            'BenchmarkMiniROCKET',
            "SKLearnLogisticRegressionClassifier",
            "BenchmarkXGBoostClassifier",
        }

    config = make_config(
        torch_compile=True,
    )
        # cudnn_benchmark=False,
    #     n_epochs=100,
    #     max_iter=100,
    #     batch_size=1024,
    #     lr=1e-4,
    # )

    tuning_config = {
        'BenchmarkLSTM': {'bidirectional': [True],
                          'lstm_output_mode': ['last_hidden'], #['last_hidden', 'flatten_all'],
                          'h_dim': [32, 64],
                          'n_layers': [1, 2],
                          'dropout': [0.1]},
        'BenchmarkMiniROCKET': {'n_filters': [10000], #10000
                                'h_dim': [64], # 64
                                'dropout': [0.1],
                                'use_batchnorm': [True],
                                'use_sliding_window': [False]},
        'BenchmarkTransformer': {'n_heads': [1, 2, 4, 8],
                                 'bias': [False, True],
                                 'h_dim': [32, 64, 128],
                                 'dropout': [0.1],
                                 'n_layers': [1, 2, 4]},
        'SKLearnLogisticRegressionClassifier': {'c_val': [0.1, 0.5, 1, 10],
                                                'penalty_fn': ['l1', 'l2', None],
                                                'use_sliding_window': [False]},
        'BenchmarkXGBoostClassifier': {'tree_method': ["gpu_hist"],
                                       'max_depth': ["10", "5", None],
                                       'min_samples_split': [2, 5, 10],
                                       'subsample': [0.8],
                                       'lr': [0.1],
                                       'n_estimators': [100, 150, 200],}
    }

    if kwargs.get('train_selected', False):
        selected = {m: dict(p) for m, p in SELECTED_CONFIG.items()}
        dataset_configs['PhysionetECGChallenge']['models'] = set(selected)
        tuning_config = {m: {k: [v] for k, v in p.items()} for m, p in selected.items()}

    run_experiment_set(dataset_configs, config, tuning_config, n_reruns=kwargs['n_repetitions'], **kwargs)
