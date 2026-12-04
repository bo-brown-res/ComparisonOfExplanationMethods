import copy
import os
import pathlib

import numpy as np

from dataloading.data_preprocessing import apply_preprocessing
from utils.constants import CALCULATE_N_CATEGORIES
from utils.enums import Tasks


def _ensure_max_float32(arr):
    if isinstance(arr, np.ndarray) and arr.dtype == np.float64:
        return arr.astype(np.float32)
    return arr


def save_data(data_dict, save_file_path):
    arrays = {
        'train_x': _ensure_max_float32(data_dict['train']['x']),
        'train_y': _ensure_max_float32(data_dict['train']['y']),
        'val_x': _ensure_max_float32(data_dict['val']['x']),
        'val_y': _ensure_max_float32(data_dict['val']['y']),
        'test_x': _ensure_max_float32(data_dict['test']['x']),
        'test_y': _ensure_max_float32(data_dict['test']['y']),
        'col_names': np.array(data_dict['col_names']),
    }

    # Save raw participant data for participant-level remix_data support
    raw = data_dict.get('_raw_participants')
    if raw is not None:
        n = len(raw['x'])
        arrays['n_raw_participants'] = np.array([n])
        for i in range(n):
            arrays[f'raw_p{i}_x'] = _ensure_max_float32(raw['x'][i])
            arrays[f'raw_p{i}_y'] = _ensure_max_float32(raw['y'][i])
        print(f"INFO - Saving {n} raw participants for remix_data support")

    np.savez_compressed(save_file_path, **arrays)
    print(f"INFO - Saved dataset to {save_file_path}")


def load_data(data_path):
    assert os.path.isfile(data_path), f"Path '{data_path}' is not a file."
    ext = str(data_path).rsplit('.', 1)[-1]

    if ext == 'npz':
        loaded = np.load(data_path, allow_pickle=False)
        result = {
            'train': {'x': _ensure_max_float32(loaded['train_x']), 'y': _ensure_max_float32(loaded['train_y'])},
            'val': {'x': _ensure_max_float32(loaded['val_x']), 'y': _ensure_max_float32(loaded['val_y'])},
            'test': {'x': _ensure_max_float32(loaded['test_x']), 'y': _ensure_max_float32(loaded['test_y'])},
            'col_names': list(loaded['col_names']),
        }

        # Restore raw participant data if saved
        if 'n_raw_participants' in loaded:
            n = int(loaded['n_raw_participants'][0])
            raw_x = [_ensure_max_float32(loaded[f'raw_p{i}_x']) for i in range(n)]
            raw_y = [_ensure_max_float32(loaded[f'raw_p{i}_y']) for i in range(n)]
            result['_raw_participants'] = {'x': raw_x, 'y': raw_y}
            print(f"INFO - Loaded {n} raw participants for remix_data support")

        return result
    else:
        import pickle
        with open(data_path, "rb") as f:
            return pickle.load(f)


def load_from_raw(ds_config):
    ds_load_fn = ds_config['raw_load_fn']
    col_mapping = ds_config.get('col_mapping', {})
    train_val_test_data, col_names = ds_load_fn(ds_config['raw_data_dir'], col_mapping)
    if 'col_names' not in train_val_test_data.keys():
        train_val_test_data['col_names'] = col_names
    return train_val_test_data


def print_dataset_summary(data_dict, ds_name):
    col_names = data_dict.get('col_names', [])
    print(f"\n{'=' * 60}")
    print(f"  Dataset: {ds_name}")
    print(f"{'=' * 60}")

    for split in ['train', 'val', 'test']:
        if split not in data_dict:
            continue
        x = data_dict[split]['x']
        y = data_dict[split]['y']
        if isinstance(x, list):
            n_inst = len(x)
            n_time = x[0].shape[0] if len(x) > 0 else 0
            n_feat = x[0].shape[-1] if len(x) > 0 else 0
        else:
            n_inst = x.shape[0]
            n_time = x.shape[1] if x.ndim >= 2 else 0
            n_feat = x.shape[2] if x.ndim >= 3 else (x.shape[1] if x.ndim == 2 else 0)
        y_flat = np.concatenate([yi.flatten() for yi in y]) if isinstance(y, list) else y.flatten()
        y_shape_str = str(y[0].shape if isinstance(y, list) else y.shape[1:])
        has_nan = np.isnan(y_flat).any()
        n_unique = len(np.unique(y_flat[~np.isnan(y_flat)])) if has_nan else len(np.unique(y_flat))
        if has_nan and n_unique == 0:
            y_stats = "all NaN (no labels)"
        elif not has_nan and n_unique <= 20:
            counts = np.bincount(y_flat.astype(int), minlength=0)
            dist_str = ', '.join(f'{i}:{c}' for i, c in enumerate(counts) if c > 0)
            y_stats = f"classes={n_unique} [{dist_str}]"
        else:
            valid = y_flat[~np.isnan(y_flat)] if has_nan else y_flat
            y_stats = f"mean={np.mean(valid):.3f}, std={np.std(valid):.3f}, min={np.min(valid):.3f}, max={np.max(valid):.3f}"
        print(f"  {split:>5s}: {n_inst:>6d} instances | {n_time:>4d} timepoints | {n_feat:>3d} features | y_shape={y_shape_str}")
        print(f"         y: {y_stats}")

    # Feature stats from training data
    x_train = data_dict['train']['x']
    if isinstance(x_train, list):
        x_all = np.concatenate([xi.reshape(-1, xi.shape[-1]) for xi in x_train], axis=0)
    elif x_train.ndim == 3:
        x_all = x_train.reshape(-1, x_train.shape[-1])
    elif x_train.ndim == 2:
        x_all = x_train
    else:
        print(f"  (Cannot summarize features for {x_train.ndim}D data)")
        print()
        return

    n_feat = x_all.shape[-1]
    if len(col_names) != n_feat:
        col_names = [f"feat_{i}" for i in range(n_feat)]

    max_name_len = max(len(c) for c in col_names) if col_names else 8

    print(f"\n  {'Feature':<{max_name_len}}  {'Type':<14}  {'Details'}")
    print(f"  {'-' * max_name_len}  {'-' * 14}  {'-' * 40}")

    for f_idx in range(n_feat):
        col = x_all[:, f_idx]
        col_clean = col[~np.isnan(col)]
        if len(col_clean) == 0:
            print(f"  {col_names[f_idx]:<{max_name_len}}  {'empty':<14}  all NaN")
            continue

        n_unique = len(np.unique(col_clean))
        f_min = np.min(col_clean)
        f_max = np.max(col_clean)
        f_mean = np.mean(col_clean)
        f_std = np.std(col_clean)

        if n_unique == 2:
            f_type = "binary"
            vals = sorted(np.unique(col_clean).tolist())
            details = f"values={{{vals[0]:.2f}, {vals[1]:.2f}}}  mean={f_mean:.2f}\u00b1{f_std:.2f}"
        elif n_unique <= 20:
            f_type = "categorical"
            details = f"{n_unique} categories  min={f_min:.2f}  max={f_max:.2f}  mean={f_mean:.2f}\u00b1{f_std:.2f}"
        else:
            f_type = "continuous"
            details = f"min={f_min:.2f}  max={f_max:.2f}  mean={f_mean:.2f}\u00b1{f_std:.2f}"

        print(f"  {col_names[f_idx]:<{max_name_len}}  {f_type:<14}  {details}")

    print()


def construct_experiment_data(all_dataset_configs, lowmemode=False, **kwargs):
    data_dict = {}

    for ds_name, ds_config in all_dataset_configs.items():
        if isinstance(all_dataset_configs[ds_name].get('data_load_path', None), str):
            all_dataset_configs[ds_name]['data_load_path'] = pathlib.Path(ds_config['data_load_path'])
        if isinstance(all_dataset_configs[ds_name].get('raw_data_dir', None), str):
            all_dataset_configs[ds_name]['raw_data_dir'] = pathlib.Path(ds_config['raw_data_dir'])
        if isinstance(all_dataset_configs[ds_name].get('data_save_path', None), str):
            all_dataset_configs[ds_name]['data_save_path'] = pathlib.Path(ds_config['data_save_path'])

    static_all_dataset_configs = copy.deepcopy(all_dataset_configs)

    for ds_name, ds_config in static_all_dataset_configs.items():
        data_load_path = ds_config.get('data_load_path', None)
        if data_load_path is not None:
            print(f"INFO - Loading data from pre-built AC files.")
            loaded_data = load_data(data_load_path)
            if ds_name in loaded_data:
                data_dict[ds_name] = loaded_data[ds_name]
            else:
                data_dict[ds_name] = loaded_data
        else:
            print(f"INFO - Loading data from raw files.")
            loaded_data_dict = load_from_raw(ds_config)

            data_dict[ds_name] = loaded_data_dict

    for ds_name, ds_config in all_dataset_configs.items():
        if ds_config.get('data_load_path', None) is None:
            preproc_config = ds_config.get('preproc_config', {})
            data_dict[ds_name] = apply_preprocessing(data_dict[ds_name], preproc_config, ds_config, inplace=lowmemode)

            if 'data_save_path' in ds_config and ds_config.get('data_save_path') is not None:
                save_data(data_dict[ds_name], ds_config['data_save_path'])

        data_dict[ds_name]['metrics'] = all_dataset_configs[ds_name]['metrics']
        data_dict[ds_name]['train_loss_fn'] = all_dataset_configs[ds_name]['train_loss_fn']
        data_dict[ds_name]['models'] = all_dataset_configs[ds_name]['models']

        all_dataset_configs[ds_name] = copy.deepcopy(all_dataset_configs[ds_name])
        if 'label_names' in data_dict[ds_name]:
            all_dataset_configs[ds_name]['label_names'] = data_dict[ds_name]['label_names']

        all_dataset_configs[ds_name]['ds_display_name'] = ds_name
        all_dataset_configs[ds_name]['input_shape'] = data_dict[ds_name]['train']['x'][0].shape

        if Tasks.REQUIRES_LABEL(ds_config['task']) and 'n_categories' in ds_config:
            if ds_config['n_categories'] == CALCULATE_N_CATEGORIES:
                n_unique_labels = len(np.unique(data_dict[ds_name]['train']['y']))
                ds_config['n_categories'] = n_unique_labels
                all_dataset_configs[ds_name]['output_shape'] = tuple(list(data_dict[ds_name]['train']['y'][0].shape) + [n_unique_labels])
            else:
                if ds_config['n_categories'] == 1:
                    all_dataset_configs[ds_name]['output_shape'] = data_dict[ds_name]['train']['y'][0]
                else:
                    all_dataset_configs[ds_name]['output_shape'] = tuple(list(data_dict[ds_name]['train']['y'][0].shape) + [ds_config['n_categories']])
        else:
            all_dataset_configs[ds_name]['output_shape'] = data_dict[ds_name]['train']['y'][0].shape

        for split in ['train', 'val', 'test']:
            if split in data_dict[ds_name]:
                data_dict[ds_name][split]['x'] = _ensure_max_float32(data_dict[ds_name][split]['x'])
                data_dict[ds_name][split]['y'] = _ensure_max_float32(data_dict[ds_name][split]['y'])

        print_dataset_summary(data_dict[ds_name], ds_name)

    return data_dict, all_dataset_configs
