import pathlib
import random

import numpy as np
import torch

from models import load_specific_model

# Keys that should always come from the current experiment config, not the
# saved model's config.  Everything else (model architecture, training
# hyperparameters, dataset properties) is adopted from the checkpoint.
_PRESERVE_KEYS = {
    # Runtime / environment
    'device', 'output_dir', 'output_folder', 'logging_folder', 'config_folder',
    'trial_folder', 'experiment_name', 'model_load_path', 'model_save_path',
    'num_threads', 'num_parallel_configs', 'random_seed', 'tqdm_keep_bar',
    'best_model_loc',
    # Explanation settings
    'explain_enabled', 'explanation_methods', 'explain_indices',
    'explained_data_type', 'background_data_type',
    'n_to_explain', 'n_background', 'n_background_limited',
    'n_uniques_to_be_continuous', 'shap_samples', 'n_sampling_per',
    'n_iters_per', 'sample_strategy', 'explanation_batch_size',
    'max_n_fail_retry', 'plot_explanations',
    'shap_batchsize', 'shap_numiters',
    'tsevo_epochs', 'tsevo_transformer',
    'comte_ndistractors', 'comte_maxattempts', 'comte_iters',
    'lore_numinstances', 'lore_ngen', 'dice_max_iters',
    'anchors_threshold', 'anchors_delta', 'anchors_tau',
    'anchors_batchsize', 'anchors_beamsize', 'anchors_t_modifier',
    'anchors_nbatchesbeforefail',
    'svow_batch_size', 'n_repeats',
    # Experiment control
    'apply_windowize', 'wstride', 'remix_data', 'subset_data',
}


def get_model(model_name, config):
    if 'model_load_path' in config and config['model_load_path'] is not None:
        model_path = pathlib.Path(config['model_load_path'])
        if model_path.is_file():
            model = torch.load(model_path, weights_only=False, map_location=config['device'])

            model.config['output_folder'] = pathlib.Path(config['output_dir'])
            model.config['device'] = config['device']
            model.config['num_threads'] = config['num_threads']

            # Adopt model's architecture/training config, but preserve
            # experiment-level keys (explanation settings, runtime, device).
            preserved = {k: config[k] for k in _PRESERVE_KEYS if k in config}

            for k, v in model.config.items():
                config[k] = v

            config.update(preserved)

            if not hasattr(model, 'device'):
                model.device = 'cpu'
            else:
                model.device = config['device']

            model.config['device'] = model.device
            print(f"INFO - Model located at {model_path} has been loaded with device {model.device}!")
        else:
            raise Exception(f"FATAL - trying to load model at {model_path} but it does not exist")
    else:
        model_class_str = model_name
        print(f"INFO - Creating a {model_class_str} model!")
        model_class = load_specific_model(model_class_str)
        model = model_class(config)

    return model


def build_load_model(model_name, config):
    model = get_model(model_name, config)

    if not config['model_type'] == 'sklearn':
        model = model.to(config['device'], config['d_precision'])
        if not hasattr(model, 'optimizer') or model.optimizer is None:
            model.configure_optimizers()

    return model, model.__class__


def set_random_seed(base_rand_seed, trial_num):
    new_seed = base_rand_seed + trial_num
    print(f"INFO - Setting random seed to {new_seed}")

    random.seed(new_seed)
    np.random.seed(new_seed)
    torch.manual_seed(new_seed)
    if torch.cuda.is_initialized():
        torch.cuda.manual_seed_all(new_seed)
    torch.backends.cudnn.deterministic = True

    return new_seed
