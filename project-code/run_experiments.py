import copy
import csv
import gc
import itertools
import json
import os.path
import pathlib
import shutil
import traceback

import numpy as np
import torch

from dataloading.data_builtin_preprocessing import DS_TYPES
from dataloading.data_loading import construct_experiment_data
from dataloading.data_utils import construct_torch_dloaders
from metrics.metrics import flatten_metrics_dict, process_multiple_metrics, resolve_metric_name
from trainingprocess.train import load_model_object, save_model_object, train_model, sk_fit_model
from utils.model_processing import build_load_model, set_random_seed


def _parse_explain_locs(locs_str):
    """Parse --explain_locs string into list of (loc, timepoint_or_None) tuples.

    Accepts: '399,400,401' (no timepoints) or '399:117,400:21' (loc:tp pairs).
    """
    pairs = []
    for part in locs_str.split(','):
        part = part.strip()
        if ':' in part:
            loc_s, tp_s = part.split(':', 1)
            pairs.append((int(loc_s), int(tp_s)))
        else:
            pairs.append((int(part), None))
    return pairs


def _run_single_trial(job_cfg, trial_data):
    """Run a single training trial. All job info (seed, config_id, trial_num) is in job_cfg."""
    model_class = job_cfg['_model_class']
    trial_rand_seed = job_cfg['trial_rand_seed']
    print(f"INFO - Starting config {job_cfg['_config_id'] + 1}/{job_cfg['_n_configs']}, "
          f"trial {job_cfg['_trial_num']} ({model_class}, seed={trial_rand_seed})")

    set_random_seed(trial_rand_seed, trial_num=0)

    torch.set_num_threads(job_cfg.get('num_threads', 1))

    os.makedirs(job_cfg['trial_folder'], exist_ok=True)

    model, _ = build_load_model(model_class, job_cfg)

    # Set CUDA seed after model init (build_load_model initializes CUDA when moving model to GPU)
    if torch.cuda.is_initialized():
        torch.cuda.manual_seed_all(trial_rand_seed)

    if job_cfg['model_type'] == 'torch':
        dataloaders, _ = construct_torch_dloaders(job_cfg, trial_data)
        training_results = train_model(job_cfg, model, dataloaders)
        torch.cuda.empty_cache()
    elif job_cfg['model_type'] == 'sklearn':
        training_results = sk_fit_model(job_cfg, model, trial_data)
    else:
        raise NotImplementedError()

    gc.collect()
    torch.cuda.empty_cache()

    return {
        'config_id': job_cfg['_config_id'],
        'trial_num': job_cfg['_trial_num'],
        'random_seed': trial_rand_seed,
        'training_results': training_results,
        'validation_result': model.validation_result,
        'best_epoch': getattr(model, 'best_epoch', None),
    }


def generate_tuning_configs(config, tuning_dict):
    raw_tuning_mixes = itertools.product(*list(tuning_dict.values()))
    tuning_configs = []
    for x in raw_tuning_mixes:
        tcfg = copy.deepcopy(config)
        tcfg.update({list(tuning_dict.keys())[i]: x[i] for i in range(len(x))})
        tuning_configs.append(tcfg)
    return tuning_configs


def remix_data(config, data_dict):
    raw_participants = data_dict.get('_raw_participants')

    strategies = config.get('preproc_config', {}).get('strategies', [])
    uses_participant_split = 'split_participants_trainvaltest' in strategies

    if raw_participants is not None:
        # Participant-level re-splitting: rebuild from raw participant data,
        # re-apply all strategies from the split step onwards (split, chunk, scale)
        merged = {
            'combined': {'x': list(raw_participants['x']), 'y': list(raw_participants['y'])},
            'col_names': data_dict['col_names'],
        }

        from dataloading.data_builtin_preprocessing import BUILTIN_PREPROC_FNS
        preproc_config = config['preproc_config']

        split_idx = strategies.index('split_participants_trainvaltest')
        for strategy_name in strategies[split_idx:]:
            fn = BUILTIN_PREPROC_FNS[strategy_name]
            merged = fn(merged, preproc_config, config)

        merged['col_names'] = data_dict['col_names']
        return merged
    elif uses_participant_split:
        raise ValueError(
            "FATAL - remix_data=True with participant-level splitting, but _raw_participants is missing. "
            "The loaded .npz was saved without raw participant data. Rebuild from raw data "
            "(use --raw_data_dir and --data_save_path) to generate a .npz with participant info."
        )
    else:
        # Legacy chunk-level re-splitting (only valid for non-participant-split datasets)
        combined_x = np.concatenate([data_dict['train']['x'], data_dict['val']['x'], data_dict['test']['x']], axis=0)
        combined_y = np.concatenate([data_dict['train']['y'], data_dict['val']['y'], data_dict['test']['y']], axis=0)
        merged = {
            'combined': {'x': combined_x, 'y': combined_y},
            'col_names': data_dict['col_names'],
        }
        from dataloading.data_builtin_preprocessing import split_combined_trainvaltest
        split = split_combined_trainvaltest(merged, config['preproc_config'], config)
        split['col_names'] = data_dict['col_names']
        return split


def cv_split_data(config, data_dict, n_folds, fold_idx, random_seed=42):
    from sklearn.model_selection import KFold, StratifiedKFold
    from utils.enums import Tasks

    combined_x = np.concatenate([data_dict['train']['x'], data_dict['val']['x']], axis=0)
    combined_y = np.concatenate([data_dict['train']['y'], data_dict['val']['y']], axis=0)

    n_samples = len(combined_x)
    indices = np.arange(n_samples)

    task = config.get('task', None)
    if Tasks.REQUIRES_LABEL(task):
        y_for_strat = combined_y
        if len(y_for_strat.shape) > 1:
            y_for_strat = y_for_strat.argmax(axis=-1) if y_for_strat.shape[-1] > 1 else y_for_strat.squeeze()
        kf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_seed)
        splits = list(kf.split(indices, y_for_strat))
    else:
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=random_seed)
        splits = list(kf.split(indices))

    train_idx, val_idx = splits[fold_idx]

    return {
        'train': {'x': combined_x[train_idx], 'y': combined_y[train_idx]},
        'val': {'x': combined_x[val_idx], 'y': combined_y[val_idx]},
        'test': {'x': data_dict['test']['x'], 'y': data_dict['test']['y']},
        'col_names': data_dict['col_names'],
    }


def _print_final_summary(all_experiment_results, best_results_set, best_metrics_set, best_hparams_set,
                         all_tuning_summaries, config):
    """Print comprehensive per-model summary at end of all experiments."""
    best_model_metric = config.get('best_model_metric', 'loss')
    metric_mode = config.get('best_model_metric_mode', 'min')

    print(f"\n{'#'*80}")
    print(f"{'#'*80}")
    print(f"  FINAL SUMMARY  —  All Models")
    print(f"{'#'*80}")
    print(f"{'#'*80}")

    # ---- Section 1: Per-model tuning tables ----
    for exp_name in all_experiment_results:
        ts = all_tuning_summaries.get(exp_name)
        if not ts or not ts.get('rows') or len(ts['rows']) <= 1:
            continue

        print(f"\n{'='*80}")
        print(f"  {exp_name}")
        print(f"{'='*80}")

        tuning_keys = ts['tuning_keys']
        header_parts = ['Config'] + tuning_keys + [f'Avg {ts["best_model_metric"]}', 'Trials', 'BestEpochs']
        header_line = '  '.join(f'{h:>15}' for h in header_parts)
        print(f"  Tuning Results (metric: {ts['best_model_metric']}, {ts['metric_mode']}):")
        print(f"  {header_line}")
        print(f"  {'-' * len(header_line)}")
        for row in ts['rows']:
            epochs = row.get('best_epochs', [])
            epochs_str = ','.join(str(e) for e in epochs) if epochs else 'n/a'
            row_parts = [str(row['config_id'])]
            row_parts += [row['hparams'].get(k, '') for k in tuning_keys]
            row_parts += [f"{row['avg_metric']:.4f}", str(row['n_trials']), epochs_str]
            marker = ' <-- best' if row['config_id'] == ts['best_config_id'] else ''
            row_line = '  '.join(f'{p:>15}' for p in row_parts) + marker
            print(f"  {row_line}")

    # ---- Section 2: Best test results per model (full CSV with all metadata) ----
    valid_best = {k: v for k, v in best_results_set.items() if v}
    if valid_best:
        only_best_results = {}
        for bexp_name, bc in valid_best.items():
            best_model_name = bc['Model']
            best_config_id = best_model_name.split("_config")
            if len(best_config_id) > 1:
                best_config_id = best_config_id[-1]
            else:
                best_config_id = "0"
            config_key = f"config_{best_config_id}"
            best_config_trials_results = all_experiment_results[bexp_name][config_key]
            only_best_results[bexp_name] = {config_key: best_config_trials_results}

        print(f"\n{'='*80}")
        print(f"  Best Test Results per Model")
        print(f"{'='*80}")
        only_best_dict = flatten_metrics_dict(only_best_results, summarize_trials=True, sub_training_results=True)
        process_multiple_metrics(only_best_dict[0], headers_list=only_best_dict[1], print_csv=True, do_print=True)

    # ---- Section 3: Winning configs per model ----
    has_hparams = {k: v for k, v in best_hparams_set.items() if v}
    if has_hparams:
        print(f"\n{'='*80}")
        print(f"  Winning Configurations")
        print(f"{'='*80}")
        for exp_name in all_experiment_results:
            if exp_name in has_hparams:
                params_str = ', '.join(f"{k}={v}" for k, v in has_hparams[exp_name].items())
                print(f"  {exp_name}: {params_str}")

    # ---- Section 4: Cross-model ranking ----
    if len(best_metrics_set) > 1:
        sorted_models = sorted(best_metrics_set.items(),
                               key=lambda x: x[1],
                               reverse=(metric_mode == 'max'))
        overall_best_name = sorted_models[0][0]
        print(f"\n{'='*80}")
        print(f"  Cross-Model Ranking  (selection metric: {best_model_metric}, {metric_mode})")
        print(f"{'='*80}")
        for exp_name, avg_metric in sorted_models:
            marker = ' <-- BEST' if exp_name == overall_best_name else ''
            print(f"  {exp_name:<50} {avg_metric:>10.4f}{marker}")
        print(f"{'='*80}")

    print(f"\n{'#'*80}\n")


def _save_experiment_csvs(output_folder, all_experiment_results, best_results_set, best_hparams_set=None, do_print=False):
    if not all_experiment_results:
        return
    final_dict = flatten_metrics_dict(all_experiment_results, summarize_trials=True, sub_training_results=True)
    all_results_df = process_multiple_metrics(final_dict[0], headers_list=final_dict[1], print_csv=False, do_print=False)
    all_results_df.to_csv(output_folder / 'AllExperimentResults.csv')

    valid_best = {k: v for k, v in best_results_set.items() if v}
    if valid_best:
        only_best_results = {}
        for bexp_name, bc in valid_best.items():
            best_model_name = bc['Model']
            best_config_id = best_model_name.split("_config")
            if len(best_config_id) > 1:
                best_config_id = best_config_id[-1]
            else:
                best_config_id = "0"
            config_key = f"config_{best_config_id}"
            best_config_trials_results = all_experiment_results[bexp_name][config_key]
            only_best_results[bexp_name] = {config_key: best_config_trials_results}
        only_best_dict = flatten_metrics_dict(only_best_results, summarize_trials=True, sub_training_results=True)
        only_best_df = process_multiple_metrics(only_best_dict[0], headers_list=only_best_dict[1], print_csv=do_print, do_print=do_print)
        only_best_df.to_csv(output_folder / 'BestExperimentResults.csv', index=False)

        if do_print and best_hparams_set:
            has_hparams = {k: v for k, v in best_hparams_set.items() if v}
            if has_hparams:
                print(f"\nWinning Configurations:")
                for exp_name, hparams in has_hparams.items():
                    params_str = ', '.join(f"{k}={v}" for k, v in hparams.items())
                    print(f"  {exp_name}: {params_str}")


def run_experiment_set(dataset_configs, config, tuning_config=None, n_reruns=1, **kwargs):
    num_threads = kwargs['num_threads']
    torch.set_num_threads(num_threads)
    torch.set_num_interop_threads(num_threads)

    config['output_dir'] = kwargs['output_dir']
    requested_device = kwargs['device']
    if 'cuda' in str(requested_device) and not torch.cuda.is_available():
        print(f"WARNING - CUDA requested but not available. Falling back to CPU.")
        requested_device = 'cpu'
    config['device'] = requested_device
    config['num_parallel_configs'] = kwargs['num_parallel_configs']
    config['num_threads'] = kwargs['num_threads']
    config['use_cross_validation'] = kwargs.get('use_cross_validation', False)
    config['explanation_batch_size'] = kwargs['explanation_batch_size']
    config['random_seed'] = kwargs['random_seed']
    config['svow_batch_size'] = kwargs.get('svow_batch_size', 7000)
    config['best_model_metric'] = kwargs.get('best_model_metric', 'loss')
    config['best_model_metric_mode'] = kwargs.get('best_model_metric_mode', 'min')
    config['model_save_path'] = kwargs.get('model_save_path', None)
    config['explain_autocast'] = kwargs.get('explain_autocast', False)
    config['explain_compile'] = kwargs.get('explain_compile', False)

    if kwargs.get('explain_methods', None) is not None and len(kwargs['explain_methods']) > 0:
        config['explanation_methods'] = kwargs['explain_methods']
        config['explain_enabled'] = True
    else:
        config['explain_enabled'] = False

    for k, v in dataset_configs.items():
        dataset_configs[k]['raw_data_dir'] = kwargs['raw_data_dir']

    config['output_folder'] = pathlib.Path(kwargs['output_dir'])
    os.makedirs(config['output_folder'], exist_ok=True)

    base_rand_seed = kwargs['random_seed']
    set_random_seed(base_rand_seed, trial_num=0)

    built_data, dataset_configs = construct_experiment_data(dataset_configs, lowmemode=True, **kwargs)
    if kwargs.get('build_data_only', False):
        print("INFO - --build_data_only set: dataset built, exiting before training.")
        return

    # Compute inverse-frequency class weights for balanced training
    if config.get('balance_class_weights', False):
        from utils.enums import Tasks
        for ds_name in built_data:
            ds_cfg = dataset_configs[ds_name]
            if Tasks.REQUIRES_LABEL(ds_cfg.get('task')):
                train_y = built_data[ds_name]['train']['y'].flatten().astype(int)
                n_classes = ds_cfg['output_shape'][-1]
                counts = np.bincount(train_y, minlength=n_classes).astype(float)
                counts = np.clip(counts, 1, None)
                inv_freq = 1.0 / counts
                weights = (inv_freq / inv_freq.sum()) * n_classes
                dataset_configs[ds_name]['class_weights'] = torch.from_numpy(weights.astype(np.float32))
                print(f"INFO - [{ds_name}] Class weights: {[f'{w:.3f}' for w in weights]}")

    all_experiment_results = {}
    all_experiment_exps = {}
    best_models_set = {}
    best_configs_set = {}
    best_results_set = {}
    best_metrics_set = {}  # model_name -> best avg validation metric
    best_hparams_set = {}  # model_name -> {tuning_key: value}
    all_tuning_summaries = {}  # model_name -> tuning summary dict

    explain_indices = None
    if kwargs.get('explain_indices', None):
        explain_indices = [int(x) for x in kwargs['explain_indices']]

    explain_locs = None
    if kwargs.get('explain_locs', None):
        explain_locs = _parse_explain_locs(kwargs['explain_locs'])

    if kwargs['model_load_path'] is not None:
        for ds_name, ds_data in built_data.items():
            assert len(dataset_configs[ds_name]['models']) == 1, (
                f"FATAL! A path {kwargs['model_load_path']} to a specific pretrained model has been specified, "
                f"but the experiment is configured to run multiple models {dataset_configs[ds_name]['models']}. "
                f"Please set the '--model_classes' script argument to select only a single class")
            config['model_load_path'] = kwargs['model_load_path']

    for ds_name, ds_data in built_data.items():
        for model_name in dataset_configs[ds_name]['models']:
            try:
                n_models = len(dataset_configs[ds_name]['models'])
                if kwargs['experiment_name']:
                    if len(built_data.keys()) > 1 or n_models > 1:
                        exp_name = f"{kwargs['experiment_name']}_{model_name}"
                    else:
                        exp_name = kwargs['experiment_name']
                else:
                    exp_name = f"{ds_name}_{model_name}"

                print(f"INFO - Experiment name is: {exp_name}")

                run_config = copy.deepcopy(config)
                ds_config = dataset_configs[ds_name]
                run_config.update(ds_config)
                run_config['ds_display_name'] = ds_name
                run_config['experiment_name'] = exp_name
                run_config['logging_folder'] = run_config['output_folder'] / exp_name

                print(f"INFO - Running model {model_name} on dataset {ds_name}")

                if tuning_config is not None and model_name in tuning_config:
                    model_tuning_config = tuning_config[model_name]
                else:
                    print(f"INFO - Model {model_name} not in tuning config")
                    model_tuning_config = {}

                (results,
                 trial_explanations,
                 best_model,
                 best_config,
                 best_results,
                 best_avg_metric,
                 best_hparams,
                 tuning_summary) = run_single_experiment(
                    exp_name,
                    ds_data,
                    model_name,
                    n_repeats=n_reruns,
                    config=run_config,
                    tuning_dict=model_tuning_config,
                    base_rand_seed=base_rand_seed,
                    explain_indices=explain_indices,
                    explain_locs=explain_locs,
                    kwargs=kwargs
                )

                all_experiment_results[exp_name] = results
                all_experiment_exps[exp_name] = trial_explanations
                best_models_set[exp_name] = best_model
                best_configs_set[exp_name] = best_config
                best_results_set[exp_name] = best_results
                best_metrics_set[exp_name] = best_avg_metric
                best_hparams_set[exp_name] = best_hparams
                all_tuning_summaries[exp_name] = tuning_summary

                # Save results incrementally after each model completes
                _save_experiment_csvs(config['output_folder'], all_experiment_results, best_results_set, best_hparams_set, do_print=False)
            except Exception as ex:
                print(f"FATAL - {model_name} failed on dataset {ds_name}.")
                print(f"FATAL - Exception is: \n{traceback.format_exc()}.")

    # Final save (CSVs only, no console print — the final summary below replaces it)
    _save_experiment_csvs(config['output_folder'], all_experiment_results, best_results_set, best_hparams_set, do_print=False)

    # Save cross-model comparison CSV
    if len(best_metrics_set) > 1:
        best_model_metric = config.get('best_model_metric', 'loss')
        metric_mode = config.get('best_model_metric_mode', 'min')
        sorted_models = sorted(best_metrics_set.items(),
                               key=lambda x: x[1],
                               reverse=(metric_mode == 'max'))
        cross_model_csv_path = config['output_folder'] / 'CrossModelSummary.csv'
        with open(cross_model_csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Model', f'Avg {best_model_metric}', 'Best'])
            for exp_name, avg_metric in sorted_models:
                writer.writerow([exp_name, f'{avg_metric:.4f}', '*' if exp_name == sorted_models[0][0] else ''])

    # Print comprehensive final summary (all models, tuning tables, test metrics, ranking)
    _print_final_summary(all_experiment_results, best_results_set, best_metrics_set, best_hparams_set,
                         all_tuning_summaries, config)


def run_single_experiment(experiment_name, data_dict, model_name, config, n_repeats=1,
                          tuning_dict=None, base_rand_seed=12345, explain_indices=None,
                          explain_locs=None, kwargs=None):
    config['model_name'] = model_name
    config['tqdm_keep_bar'] = config.get('tqdm_keep_bar', False)
    config['num_threads'] = config.get('num_threads', 1)
    config['calc_metrics_every_k'] = config.get('calc_metrics_every_k', 1)
    config['display_metrics_every_k'] = config.get('display_metrics_every_k', 1)
    config['use_autocast'] = config.get('use_autocast', False)
    config['cudnn_benchmark'] = config.get('cudnn_benchmark', False)

    if 'best_model_metric' in config:
        config['best_model_metric'] = resolve_metric_name(config['best_model_metric'])
        if config['best_model_metric'] != 'loss' and config['best_model_metric'] not in config.get('metrics', []):
            available = ['loss'] + list(config.get('metrics', []))
            raise ValueError(
                f"best_model_metric '{config['best_model_metric']}' is not in the configured metrics. "
                f"Available options: {available}"
            )

    import torch
    config['d_precision'] = config.get('d_precision', torch.float32)

    assert config['display_metrics_every_k'] % config['calc_metrics_every_k'] == 0, \
        f"FAILURE - 'display_metrics_every_k' of {config['display_metrics_every_k']} should be evenly divisible by 'calc_metrics_every_k' of {config['calc_metrics_every_k']}"

    if config.get('explain_enabled', False):
        tuning_config_set = [config]
    elif tuning_dict is not None and len(tuning_dict) > 0:
        print(f"INFO - Doing hyperparameter tuning over {len(tuning_dict)} parameters.")
        tuning_config_set = generate_tuning_configs(config, tuning_dict)
    else:
        tuning_config_set = [config]

    final_training_results = {}
    metric_mode = config.get('best_model_metric_mode', 'min')
    best_avg_res = np.inf if metric_mode == 'min' else -np.inf
    best_results = None
    best_avg_exp_config = None
    best_hparams = None
    tuning_summary = None

    trials_range = range(1, n_repeats + 1)

    use_cv = config.get('use_cross_validation', False)
    original_data = data_dict

    if use_cv and n_repeats < 2:
        print(f"INFO - n_repetitions={n_repeats} is too small for cross-validation, using standard train/val/test split")
        use_cv = False

    # Skip data remixing in explain-only mode (trial_data is only used for training)
    explain_only = config.get('explain_enabled', False) and config.get('model_load_path', None)
    if explain_only:
        trial_data = {t: data_dict for t in trials_range}
    elif use_cv:
        n_folds = n_repeats
        print(f"INFO - Using {n_folds}-fold cross-validation for hyperparameter selection")
        trial_data = {
            fold_idx: cv_split_data(config, data_dict, n_folds, fold_idx, random_seed=base_rand_seed)
            for fold_idx in range(n_folds)
        }
        trials_range = range(n_folds)
    elif config.get('remix_data', False):
        trial_data = {t: remix_data(config, data_dict) for t in trials_range}
    else:
        trial_data = {t: data_dict for t in trials_range}

    best_model_save_path = None

    if config.get('model_load_path', None):
        model, model_class = build_load_model(model_name, config)
        best_model_save_path = config.get('model_load_path')

        model.config['save_zip'] = config.get('save_zip', True)
        model.config['device'] = config.get('device', 'cpu')
        best_avg_cfg = model.config
    else:
        model_class = None
        best_avg_cfg = None

        if len(tuning_config_set) == 1:
            # Single config — train directly, no multi-seed tuning needed
            print(f"INFO - Single config for {model_name}, training directly (no hyperparameter tuning)")

            final_cfg = copy.deepcopy(tuning_config_set[0])
            final_cfg['config_folder'] = final_cfg['logging_folder'] / 'final_model'
            os.makedirs(final_cfg['config_folder'], exist_ok=True)
            final_cfg['trial_folder'] = final_cfg['config_folder'] / 'trial_final'
            os.makedirs(final_cfg['trial_folder'], exist_ok=True)

            set_random_seed(base_rand_seed + 1, trial_num=0)
            final_model, _ = build_load_model(model_name, final_cfg)
            if torch.cuda.is_initialized():
                torch.cuda.manual_seed_all(base_rand_seed + 1)

            if final_cfg['model_type'] == 'torch':
                dataloaders, _ = construct_torch_dloaders(final_cfg, data_dict)
                best_results = train_model(final_cfg, final_model, dataloaders)
            else:
                best_results = sk_fit_model(final_cfg, final_model, data_dict)

            best_model_save_path = save_model_object(final_model, final_cfg)
            best_avg_exp_config = final_cfg
            best_avg_res = final_model.validation_result
            final_training_results['config_0'] = {
                1: {'random_seed': base_rand_seed + 1, 'training_results': best_results}
            }
            print(f"INFO - Model trained and saved to {best_model_save_path}")

        else:
            # Multi-config tuning: run all (config, trial) combinations
            # Build all jobs: each (config_id, trial_num) becomes one job with all info in job_cfg
            all_jobs = []
            for config_id, tuning_cfg in enumerate(tuning_config_set):
                print(f"INFO - Preparing tuning configuration {config_id + 1}/{len(tuning_config_set)}")

                config_trial_data = trial_data

                tuning_cfg['config_folder'] = tuning_cfg['logging_folder'] / f'config_{config_id}'
                os.makedirs(tuning_cfg['config_folder'], exist_ok=True)
                with open(tuning_cfg['config_folder'] / 'config.cfg', 'w') as cfg_write:
                    cfg_write.write(str(tuning_cfg))

                for trial_num in trials_range:
                    job_cfg = copy.deepcopy(tuning_cfg)
                    job_cfg['_config_id'] = config_id
                    job_cfg['_trial_num'] = trial_num
                    job_cfg['_model_class'] = model_name
                    job_cfg['_n_configs'] = len(tuning_config_set)
                    job_cfg['trial_rand_seed'] = base_rand_seed + trial_num
                    job_cfg['model_name'] = model_name + f'_config{config_id}'
                    job_cfg['trial_folder'] = job_cfg['config_folder'] / f'trial_{trial_num}'
                    all_jobs.append((job_cfg, config_trial_data[trial_num]))

            # Run all jobs through a single loop
            n_parallel = config.get('num_parallel_configs', 1)
            n_jobs = len(all_jobs)
            use_cuda = 'cuda' in str(config.get('device', ''))
            job_results = []

            if n_parallel > 1 and n_jobs > 1:
                if use_cuda:
                    from concurrent.futures import ThreadPoolExecutor
                    print(f"INFO - Running {n_jobs} jobs with {n_parallel} threads (CUDA mode)")
                    executor = ThreadPoolExecutor(max_workers=n_parallel)
                else:
                    import multiprocessing as mp
                    from concurrent.futures import ProcessPoolExecutor
                    ctx = mp.get_context('fork')
                    print(f"INFO - Running {n_jobs} jobs with {n_parallel} workers (fork mode)")
                    executor = ProcessPoolExecutor(max_workers=n_parallel, mp_context=ctx)

                futures = {
                    i: executor.submit(_run_single_trial, job_cfg, job_data)
                    for i, (job_cfg, job_data) in enumerate(all_jobs)
                }
                for i in range(n_jobs):
                    try:
                        result = futures[i].result()
                        job_results.append(result)
                        print(f"INFO - Completed job {i + 1}/{n_jobs} (config {result['config_id']}, trial {result['trial_num']})")
                    except Exception as ex:
                        cfg_id = all_jobs[i][0]['_config_id']
                        trial = all_jobs[i][0]['_trial_num']
                        print(f"ERROR - Config {cfg_id} Trial {trial} failed: {traceback.format_exc()}")

                executor.shutdown(wait=True)
                del executor
            else:
                for i, (job_cfg, job_data) in enumerate(all_jobs):
                    print(f"INFO - Job {i + 1}/{n_jobs} (config {job_cfg['_config_id']}, trial {job_cfg['_trial_num']})")
                    result = _run_single_trial(job_cfg, job_data)
                    job_results.append(result)

            # Aggregate results per config
            per_config = {}
            for result in job_results:
                cid = result['config_id']
                if cid not in per_config:
                    per_config[cid] = {'trial_results': {}, 'validation_results': [], 'best_epochs': []}
                per_config[cid]['trial_results'][result['trial_num']] = {
                    'random_seed': result['random_seed'],
                    'training_results': result['training_results'],
                }
                per_config[cid]['validation_results'].append(result['validation_result'])
                per_config[cid]['best_epochs'].append(result.get('best_epoch'))

            best_config_id = 0
            for config_id in sorted(per_config.keys()):
                cr = per_config[config_id]
                final_training_results[f'config_{config_id}'] = cr['trial_results']

                avg_metric = np.mean(cr['validation_results'])
                is_better = (avg_metric < best_avg_res) if metric_mode == 'min' else (avg_metric > best_avg_res)
                if is_better:
                    best_avg_res = avg_metric
                    best_avg_exp_config = copy.deepcopy(tuning_config_set[config_id])
                    if 'optimizer' in best_avg_exp_config:
                        del best_avg_exp_config['optimizer']
                    best_avg_cfg = tuning_config_set[config_id]
                    best_config_id = config_id
                    last_trial = max(cr['trial_results'].keys())
                    best_results = cr['trial_results'][last_trial]['training_results']

            # Build best hyperparameters summary
            tuning_keys = list(tuning_dict.keys()) if tuning_dict else []
            if tuning_keys and best_avg_exp_config is not None:
                best_hparams = {k: best_avg_exp_config.get(k) for k in tuning_keys}

            # Save tuning progress
            if tuning_keys:
                progress = {
                    'experiment_name': experiment_name,
                    'model_name': model_name,
                    'configs_total': len(tuning_config_set),
                    'configs_completed': len(per_config),
                    'best_config_id': best_config_id if best_avg_exp_config is not None else None,
                    'best_avg_metric': float(best_avg_res) if best_avg_exp_config is not None else None,
                    'best_hyperparameters': {k: str(best_avg_exp_config.get(k)) for k in tuning_keys} if best_avg_exp_config is not None else None,
                    'metric_name': config.get('best_model_metric', 'loss'),
                    'metric_mode': metric_mode,
                }
                progress_path = config['logging_folder'] / 'tuning_progress.json'
                with open(progress_path, 'w') as f:
                    json.dump(progress, f, indent=2)

            best_model_metric = config.get('best_model_metric', 'loss')
            tuning_keys = list(tuning_dict.keys()) if tuning_dict else []

            # Print and save per-config summary table
            if len(per_config) >= 1 and tuning_keys:
                csv_headers = ['Config'] + tuning_keys + [f'Avg {best_model_metric}', 'Trials', 'Best']
                csv_rows = []

                print(f"\n{'='*80}")
                print(f"  Tuning Summary for {model_name}  (metric: {best_model_metric}, {metric_mode})")
                print(f"{'='*80}")
                header_parts = ['Config'] + tuning_keys + [f'Avg {best_model_metric}', 'Trials', 'BestEpochs']
                header_line = '  '.join(f'{h:>15}' for h in header_parts)
                print(header_line)
                print('-' * len(header_line))
                for config_id in sorted(per_config.keys()):
                    cr = per_config[config_id]
                    avg_m = np.mean(cr['validation_results'])
                    tcfg = tuning_config_set[config_id]
                    epochs_str = ','.join(str(e) for e in cr['best_epochs'] if e is not None)
                    row_parts = [str(config_id)]
                    row_parts += [str(tcfg.get(k, '')) for k in tuning_keys]
                    row_parts += [f'{avg_m:.4f}', str(len(cr['validation_results'])), epochs_str or 'n/a']
                    marker = ' <-- best' if config_id == best_config_id else ''
                    row_line = '  '.join(f'{p:>15}' for p in row_parts) + marker
                    print(row_line)
                    csv_rows.append(row_parts + ['*' if config_id == best_config_id else ''])
                print(f"{'='*80}\n")

                tuning_csv_path = config['logging_folder'] / f'tuning_summary.csv'
                with open(tuning_csv_path, 'w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(csv_headers)
                    writer.writerows(csv_rows)

            # Build tuning summary for end-of-run reprint
            tuning_summary = {
                'model_name': model_name,
                'tuning_keys': tuning_keys,
                'best_model_metric': best_model_metric,
                'metric_mode': metric_mode,
                'best_config_id': best_config_id,
                'rows': [],
            }
            for cid in sorted(per_config.keys()):
                cr = per_config[cid]
                avg_m = np.mean(cr['validation_results'])
                tcfg = tuning_config_set[cid]
                tuning_summary['rows'].append({
                    'config_id': cid,
                    'hparams': {k: str(tcfg.get(k, '')) for k in tuning_keys},
                    'avg_metric': avg_m,
                    'n_trials': len(cr['validation_results']),
                    'best_epochs': [e for e in cr['best_epochs'] if e is not None],
                })

            print(f"INFO - [{model_name}] Best avg {best_model_metric} ({metric_mode}): {best_avg_res:.4f}")
            if best_avg_exp_config is not None and tuning_keys:
                hparam_str = ', '.join(f"{k}={best_avg_exp_config.get(k)}" for k in tuning_keys)
                print(f"INFO - [{model_name}] Best hyperparameters: {hparam_str}")

            if best_avg_cfg is not None:
                print(f"INFO - Training final model with best configuration...")

                final_cfg = copy.deepcopy(best_avg_cfg)
                final_cfg['model_name'] = model_name + f'_config{best_config_id}'
                final_cfg['config_folder'] = final_cfg['logging_folder'] / 'final_model'
                os.makedirs(final_cfg['config_folder'], exist_ok=True)
                final_cfg['trial_folder'] = final_cfg['config_folder'] / 'trial_final'
                os.makedirs(final_cfg['trial_folder'], exist_ok=True)

                final_model, _ = build_load_model(model_name, final_cfg)

                if final_cfg['model_type'] == 'torch':
                    dataloaders, _ = construct_torch_dloaders(final_cfg, original_data)
                    final_results = train_model(final_cfg, final_model, dataloaders)
                else:
                    final_results = sk_fit_model(final_cfg, final_model, original_data)

                best_model_save_path = save_model_object(final_model, final_cfg)
                best_results = final_results

                # Replace tuning trial results with final model results for accurate reporting
                # (tuning trials may use remixed data; the final model uses the original split)
                final_training_results[f'config_{best_config_id}'] = {
                    1: {'random_seed': base_rand_seed, 'training_results': best_results}
                }
                print(f"INFO - Final model trained and saved to {best_model_save_path}")

    if config.get('model_save_path') and best_model_save_path and os.path.isfile(best_model_save_path):
        user_save_path = pathlib.Path(config['model_save_path'])
        if user_save_path.is_dir():
            user_save_path = user_save_path / pathlib.Path(best_model_save_path).name
        os.makedirs(user_save_path.parent, exist_ok=True)
        shutil.copyfile(best_model_save_path, user_save_path)
        print(f"INFO - Saved best model to {user_save_path}")

    trial_explanations = None

    if config.get('explain_enabled', False):
        # Free training artifacts (model weights + dataloaders with precomputed GPU features)
        # before explanations. Explanations load a fresh model from disk.
        import gc
        try: del dataloaders
        except NameError: pass
        try: del final_model
        except NameError: pass
        try: del model
        except NameError: pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            print(f"INFO - Freed GPU memory before explanations. CUDA allocated: "
                  f"{torch.cuda.memory_allocated() / 1024**3:.2f} GB")
        gen_experiment_explanations(
            config=config,
            data_dict=data_dict,
            experiment_name=experiment_name,
            explain_indices=explain_indices,
            explain_locs=explain_locs,
            n_repeats=n_repeats,
            base_rand_seed=base_rand_seed,
            model_path_or_obj=best_model_save_path,
        )

    return final_training_results, trial_explanations, best_model_save_path, best_avg_exp_config, best_results, best_avg_res, best_hparams, tuning_summary


def gen_experiment_explanations(config, data_dict, experiment_name, explain_indices, n_repeats, base_rand_seed,
                                model_path_or_obj, explain_locs=None):
    from explain.explain_models import generate_explanations

    config['n_repeats'] = n_repeats
    config['random_seed'] = config.get('random_seed', base_rand_seed)
    config['device'] = config.get('device', 'cpu')
    config['feature_names'] = data_dict['col_names']
    config['loss_fn'] = config.get('train_loss_fn')

    if not config.get('experiment_name'):
        config['experiment_name'] = experiment_name
    if not config.get('output_folder'):
        config['output_folder'] = pathlib.Path(config.get('output_dir', './outputs'))

    loaded_model = load_model_object(model_path_or_obj, config)

    all_exps_data = generate_explanations(
        model=loaded_model,
        config=config,
        train_data=data_dict['train'],
        val_data=data_dict['val'],
        test_data=data_dict['test'],
        explain_indices=explain_indices,
        explain_locs=explain_locs,
    )
