import copy
import itertools

import numpy as np
import pandas as pd

from utils.constants import MIMIC3COLMAPS, MIMIC3_VALID_RANGES, FLOAT_TOLERANCE

DS_TYPES = ['train', 'val', 'test', 'combined']

def scale_zscorechannelwise(data_dict, preproc_dict, ds_config):

    train_x, train_y = data_dict['train']['x'], data_dict['train']['y']
    val_x, val_y = data_dict['val']['x'], data_dict['val']['y']
    test_x, test_y = data_dict['test']['x'], data_dict['test']['y']

    for channel in range(train_x[0].shape[-1]):
        if train_x[0].ndim == 2:
            c_train_x, c_val_x, c_test_x = [x[:, channel] for x in train_x], [x[:, channel] for x in val_x], [x[:, channel] for x in test_x]
        elif train_x[0].ndim == 1:
            c_train_x, c_val_x, c_test_x = [x[channel] for x in train_x], [x[channel] for x in val_x], [x[channel] for x in test_x]
        else:
            raise NotImplementedError()

        c_train_mean = np.mean(np.concatenate(c_train_x))
        c_train_std = np.std(np.concatenate(c_train_x))
        c_train_x = [((z-c_train_mean)/c_train_std) for z in c_train_x]
        c_val_x = [((z-c_train_mean)/c_train_std) for z in c_val_x]
        c_test_x = [((z-c_train_mean)/c_train_std) for z in c_test_x]

        for i, x in enumerate(c_train_x):
            data_dict['train']['x'][i][:, channel] = x
        for i, x in enumerate(c_val_x):
            data_dict['val']['x'][i][:, channel] = x
        for i, x in enumerate(c_test_x):
            data_dict['test']['x'][i][:, channel] = x

    if preproc_dict['preproc_info'].get('scale_y', False):
        for channel in range(train_y[0].shape[-1]):
            if train_y[0].ndim == 2:
                c_train_y, c_val_y, c_test_y = train_y[:, :, channel], val_y[:,:,channel], test_y[:,:,channel]
            elif train_y[0].ndim == 1:
                c_train_y, c_val_y, c_test_y = train_y[:, channel], val_y[:, channel], test_y[:, channel]
            else:
                raise NotImplementedError()
            yc_train_mean = np.mean(c_train_y)
            yc_train_std = np.std(c_train_y)
            yc_train_y = [((z - yc_train_mean) / yc_train_std) for z in c_train_y]
            yc_val_y = [((z - yc_train_mean) / yc_train_std) for z in c_val_y]
            yc_test_y = [((z - yc_train_mean) / yc_train_std) for z in c_test_y]

            for i, y in enumerate(yc_train_y):
                data_dict['train']['y'][i][:, channel] = y
            for i, y in enumerate(yc_val_y):
                data_dict['val']['y'][i][:, channel] = y
            for i, y in enumerate(yc_test_y):
                data_dict['test']['y'][i][:, channel] = y

    return data_dict


def scale_zscore_per_participant(data_dict, preproc_dict, ds_config):
    """Per-participant z-score normalization on specified channels.
    Operates on data_dict['combined'] (before train/val/test splitting).
    Config: preproc_info['pernight_zscore_channels'] = list of channel indices."""
    channels = preproc_dict['preproc_info'].get('pernight_zscore_channels')
    if not channels:
        return data_dict

    records_x = data_dict['combined']['x']
    for i, participant_x in enumerate(records_x):
        for ch in channels:
            col = participant_x[:, ch]
            mu = col.mean()
            std = col.std()
            if std > 0:
                records_x[i][:, ch] = (col - mu) / std

    return data_dict


def stack_as_numpy(data_dict, preproc_dict, ds_config):
    for records_type in [x for x in data_dict.keys() if x in DS_TYPES]:
        for dt in ['x', 'y']:
            data_dict[records_type][dt] = np.stack(data_dict[records_type][dt]).astype(np.float32)
    return data_dict


def impute_carryforward(data_dict, preproc_dict, ds_config):
    if not isinstance(preproc_dict['preproc_info']['initial_carryforward_vals'], np.ndarray) and preproc_dict['preproc_info']['initial_carryforward_vals'] == 'calculate':
        preproc_dict['preproc_info']['initial_carryforward_vals'] = np.nanmedian([z[0] for z in data_dict[[x for x in data_dict.keys() if x in ['train', 'combined']][0]]['x']], axis=0)


    # Doing carry forward imputation
    for records_type in [x for x in data_dict.keys() if x in DS_TYPES]:
        records_data = data_dict[records_type]
        for i, instance in enumerate(records_data['x']):
            init_imputed = preproc_dict['preproc_info']['initial_carryforward_vals']
            x_t = instance[0, :].astype(np.float32)
            missing_mask = np.isnan(x_t)

            replace_vals = init_imputed * missing_mask
            keep_vals = np.nan_to_num(x_t, nan=0.0, posinf=0.0, neginf=0.0)
            new_xt_t = keep_vals + replace_vals
            instance[0, :] = new_xt_t

            instance = np.nan_to_num(instance, copy=True, nan=np.nan, posinf=np.nan, neginf=np.nan)
            pd_inst = pd.DataFrame(instance)
            pd_inst = pd_inst.ffill(axis=0)

            records_data['x'][i] = pd_inst.to_numpy()

    return data_dict


def _map_gcs_value(val, col_map):
    val_lower = str(val).lower()
    for key in col_map:
        if key in val_lower:
            return col_map[key]
    return val


def mimic3_cat_to_int(data_dict, preproc_dict, ds_config):
    for records_type in [x for x in data_dict.keys() if x in DS_TYPES]:
        records_data = data_dict[records_type]
        drop_set = []
        for instance_loc, instance in enumerate(records_data['x']):
            for categorical_col in [x for x in data_dict['col_names'] if 'coma scale' in x.lower()]:
                col_loc = list(data_dict['col_names']).index(categorical_col)
                map_key = categorical_col.lower().replace('glascow', 'glasgow')
                map_key = next((k for k in MIMIC3COLMAPS if k.lower() == map_key), None)
                if map_key is None:
                    continue
                col_map = MIMIC3COLMAPS[map_key]
                instance[:, col_loc] = np.apply_along_axis(
                    lambda x, cm=col_map: [_map_gcs_value(x[i], cm) for i in range(len(x))],
                    0, instance[:, col_loc]
                )
            try:
                records_data['x'][instance_loc] = instance.astype(np.float32)
            except ValueError as ex:
                drop_set.append([instance_loc, ex])

        for drop_info in drop_set[::-1]:
            drop_loc, drop_reason = drop_info
            print(f"Dropping record {drop_loc} for reason {drop_reason}")
            records_data['x'].pop(drop_loc)
            records_data['y'].pop(drop_loc)

    return data_dict


def filter_impossible_values(data_dict, preproc_dict, ds_config):
    valid_ranges = preproc_dict['preproc_info'].get('valid_ranges', MIMIC3_VALID_RANGES)
    col_names = data_dict['col_names']
    col_ranges = []
    for col_name in col_names:
        bounds = valid_ranges.get(col_name.lower())
        col_ranges.append(bounds)

    matched = sum(1 for b in col_ranges if b is not None)
    print(f"INFO - filter_impossible_values: matched {matched}/{len(col_names)} columns to valid ranges")

    total_replaced = 0
    for records_type in [x for x in data_dict.keys() if x in DS_TYPES]:
        records_data = data_dict[records_type]
        for instance in records_data['x']:
            for col_idx, bounds in enumerate(col_ranges):
                if bounds is None:
                    continue
                lo, hi = bounds
                col_data = instance[:, col_idx].astype(np.float64)
                mask = ~np.isnan(col_data) & ((col_data < lo) | (col_data > hi))
                n_bad = mask.sum()
                if n_bad > 0:
                    instance[mask, col_idx] = np.nan
                    total_replaced += n_bad

    if total_replaced > 0:
        print(f"INFO - filter_impossible_values: replaced {total_replaced} out-of-range values with NaN")
    return data_dict


def aggregate_time(data_dict, preproc_dict, ds_config):
    #assumes time is in hours format (can incldue decimals for minutes/seconds)
    time_size = preproc_dict['preproc_info']['aggregate_every']
    time_size_n_decimals = 0 if round(time_size) == time_size else str(time_size)[::-1].find('.')
    time_index = preproc_dict['preproc_info']['time_index']

    def custom_round(x, base=5, n_dec=0):
        if n_dec == 0:
            return int(base * np.floor(float(x) / base))
        else:
            return base * np.floor(float(x * (n_dec)) / (base * (n_dec)))


    for records_type in [x for x in data_dict.keys() if x in DS_TYPES]:
        records_data = data_dict[records_type]
        for instance_loc, instance in enumerate(records_data['x']):
            last_time_val = int(np.ceil(instance[-1, time_index]))

            pd_inst = pd.DataFrame(instance)
            pd_inst.iloc[:, time_index] = pd_inst.iloc[:, time_index].apply(lambda x: custom_round(x, base=time_size, n_dec=10**time_size_n_decimals))
            pd_inst = pd_inst.groupby(pd_inst.columns[time_index]).last().fillna(value=np.nan, inplace=False)
            hours_used = list(pd_inst.index) #should be uniques/a set without repeats

            rec = pd_inst.to_numpy()
            #Add missing time pints as duplicate of previous time point
            if len(hours_used) != last_time_val:
                sorted_list = list(set(range(last_time_val)).difference(set(hours_used)))
                sorted_list.sort()
                for i in sorted_list:
                    rec = np.insert(rec, i, np.zeros_like(pd_inst.iloc[0, :]) * np.nan, axis=0)
            final_record = np.concatenate([(np.arange(len(rec)).reshape(-1, 1)*time_size), rec], axis=-1)

            records_data['x'][instance_loc] = final_record

    # Update col_names: groupby consumed the time column, synthetic time prepended at index 0
    if 'col_names' in data_dict:
        ti = time_index if time_index >= 0 else len(data_dict['col_names']) + time_index
        removed_name = data_dict['col_names'].pop(ti)
        data_dict['col_names'].insert(0, '_agg_time')
        print(f"INFO - aggregate_time: removed '{removed_name}' (index {ti}), prepended '_agg_time' at index 0")

    return data_dict

def truncate_sequences(data_dict, preproc_dict, ds_config):
    truncate_len = preproc_dict['preproc_info']['truncate_len']
    truncate_start_pos = preproc_dict['preproc_info']['truncate_start_pos']
    truncate_ignore_y = preproc_dict['preproc_info'].get('truncate_ignore_y', False)

    if truncate_len == 'min':
        truncate_len = np.min([z.shape[0] for z in sum([data_dict[x]['x'] for x in data_dict.keys() if x in DS_TYPES], [])])
        print(f"INFO - 'truncate_sequences': minimum length for any sequence is {truncate_len}")
        truncate_start_pos = -truncate_len

    for records_type in [x for x in data_dict.keys() if x in DS_TYPES]:
        records_data = data_dict[records_type]
        x_with_common_len = []
        y_with_common_len = []
        for instance_loc, instance in enumerate(records_data['x']):
            matching_y = records_data['y'][instance_loc]
            if truncate_start_pos+truncate_len == 0:
                x_with_common_len.append(instance[truncate_start_pos:])
                if not truncate_ignore_y and len(matching_y) > 1:
                    y_with_common_len.append(matching_y[truncate_start_pos:])
                else:
                    y_with_common_len.append(matching_y)
            else:
                x_with_common_len.append(instance[truncate_start_pos:truncate_start_pos+truncate_len])
                if not truncate_ignore_y and len(matching_y) > 1:
                    y_with_common_len.append(matching_y[truncate_start_pos:truncate_start_pos+truncate_len])
                else:
                    y_with_common_len.append(matching_y)

        if isinstance(records_data['x'], list):
            records_data['x'] = x_with_common_len
        else:
            records_data['x'] = np.stack(x_with_common_len)

        if isinstance(records_data['y'], list):
            records_data['y'] = y_with_common_len
        else:
            records_data['y'] = np.stack(y_with_common_len)
    return data_dict

def filter_by_len(data_dict, preproc_dict, ds_config):
    filter_len_x = preproc_dict['preproc_info']['filter_len_x']
    filter_len_y = preproc_dict['preproc_info']['filter_len_y'] if 'filter_len_y' in preproc_dict['preproc_info'] else None

    for records_type in [x for x in data_dict.keys() if x in DS_TYPES]:
        records_data = data_dict[records_type]
        x_with_common_len = []
        y_with_common_len = []
        for instance_loc, instance in enumerate(records_data['x']):
            if len(instance) >= filter_len_x:
                if filter_len_y is not None:
                    if len(records_data['y'][instance_loc:instance_loc+1]) >= filter_len_y:
                        x_with_common_len.append(instance)
                        y_with_common_len.append(records_data['y'][instance_loc:instance_loc+1])
                else:
                    x_with_common_len.append(instance)
                    y_with_common_len.append(records_data['y'][instance_loc:instance_loc+1])

        print(f"Preprocessing 'Filter By Len' - Filtered {len(records_data['x'])-len(x_with_common_len)} instances from {records_type} - Original: {len(records_data['x'])}, Remaining: {len(x_with_common_len)}")

        if isinstance(records_data['x'], list):
            records_data['x'] = x_with_common_len
        else:
            records_data['x'] = np.stack(x_with_common_len)
        if isinstance(records_data['y'], list):
            records_data['y'] = y_with_common_len
        else:
            records_data['y'] = np.stack(y_with_common_len)

    return data_dict

def filter_by_len_range(data_dict, preproc_dict, ds_config):
    filter_x_start, filter_x_end = preproc_dict['preproc_info']['filter_len_x_range']
    filter_y_start, filter_y_end = preproc_dict['preproc_info']['filter_len_y_range'] if 'filter_len_y_range' in preproc_dict['preproc_info'] else None, None

    for records_type in [x for x in data_dict.keys() if x in DS_TYPES]:
        records_data = data_dict[records_type]
        x_with_common_len = []
        y_with_common_len = []
        for instance_loc, instance in enumerate(records_data['x']):
            if len(instance) >= filter_x_start and len(instance) <= filter_x_end:
                if filter_y_start is not None:
                    if len(records_data['y'][instance_loc:instance_loc+1]) >= filter_y_start and len(records_data['y'][instance_loc:instance_loc+1]) <= filter_y_end:
                        x_with_common_len.append(instance)
                        y_with_common_len.append(records_data['y'][instance_loc:instance_loc+1])
                else:
                    x_with_common_len.append(instance)
                    y_with_common_len.append(records_data['y'][instance_loc:instance_loc+1])

        print(f"Preprocessing 'Filter By Len' - Filtered {len(records_data['x'])-len(x_with_common_len)} instances from {records_type} - Original: {len(records_data['x'])}, Remaining: {len(x_with_common_len)}")

        if isinstance(records_data['x'], list):
            records_data['x'] = x_with_common_len
        else:
            records_data['x'] = np.stack(x_with_common_len)
        if isinstance(records_data['y'], list):
            records_data['y'] = y_with_common_len
        else:
            records_data['y'] = np.stack(y_with_common_len)

    return data_dict

def split_participants_trainvaltest(data_dict, preproc_dict, ds_config):
    """Split data by participant: all data from one participant goes to the same split.
    Operates on 'combined' data where each list element is one participant's recording.
    Stores raw participant data in data_dict['_raw_participants'] for remix_data support.
    """
    split_percents = preproc_dict['preproc_info']['split_percents']
    assert sum(split_percents) >= 1 - FLOAT_TOLERANCE and sum(split_percents) <= 1 + FLOAT_TOLERANCE, \
        f"FAILURE - Participant split percentages sum to {sum(split_percents)} instead of 1.0"

    records_data = data_dict['combined']
    x = records_data['x']
    y = records_data['y']
    n_participants = len(x)

    # Store raw participant data for remixing (re-splitting per seed)
    data_dict['_raw_participants'] = {'x': list(x), 'y': list(y)}

    pids = np.arange(n_participants)
    np.random.shuffle(pids)

    train_end = round(split_percents[0] * n_participants)
    val_end = train_end + round(split_percents[1] * n_participants)

    train_pids = pids[:train_end]
    val_pids = pids[train_end:val_end]
    test_pids = pids[val_end:]

    for split_name, split_pids in [('train', train_pids), ('val', val_pids), ('test', test_pids)]:
        data_dict[split_name] = {
            'x': [x[i] for i in split_pids],
            'y': [y[i] for i in split_pids],
        }

    del data_dict['combined']
    print(f"INFO - Participant-level split: {len(train_pids)} train, {len(val_pids)} val, "
          f"{len(test_pids)} test participants (total: {n_participants})")
    return data_dict


def split_combined_trainvaltest(data_dict, preproc_dict, ds_config):
    split_percents = preproc_dict['preproc_info']['split_percents']
    keep_chronological_order = preproc_dict['preproc_info']['split_keep_chron_order'] if 'split_keep_chron_order' in preproc_dict['preproc_info'] else False
    assert sum(split_percents) >= 1 - FLOAT_TOLERANCE and sum(split_percents) <= 1 + FLOAT_TOLERANCE, \
        f"FAILURE - Manual data split percentages sum to {sum(split_percents)} instead of 1.0"

    train_covers_all_classes = preproc_dict['preproc_info'].get('train_covers_all_classes', False)

    for records_type in [x for x in data_dict.keys() if x in ['combined']]:
        records_data = data_dict[records_type]
        x = records_data['x']
        y = records_data['y']

        inst_locs = np.arange(len(x))
        if not keep_chronological_order:
            np.random.shuffle(inst_locs)

        train_end = round(split_percents[0] * len(x))
        val_end = train_end + round(split_percents[1] * len(x))
        train_locs = inst_locs[:train_end]
        val_locs = inst_locs[train_end:val_end]
        test_locs = inst_locs[val_end:]

        if train_covers_all_classes:
            if isinstance(x, list):
                train_y = [y[i] for i in train_locs]
            else:
                train_y = y[train_locs]
            any_missing = (np.sum(train_y, axis=0) == 0).any()
            while any_missing:
                np.random.shuffle(inst_locs)
                train_end = round(split_percents[0] * len(x))
                val_end = train_end + round(split_percents[1] * len(x))
                train_locs = inst_locs[:train_end]
                val_locs = inst_locs[train_end:val_end]
                test_locs = inst_locs[val_end:]

                if isinstance(x, list):
                    train_y = [y[i] for i in train_locs]
                else:
                    train_y = y[train_locs]
                any_missing = (np.sum(train_y, axis=0) == 0).any()


        print(f"INFO - Split train data into train: {len(train_locs)} val: {len(val_locs)} and test: {len(test_locs)}")

        if isinstance(x, list):
            data_dict['train'] = {'x': [x[i] for i in train_locs], 'y': [y[i] for i in train_locs]}
            data_dict['val'] = {'x': [x[i] for i in val_locs], 'y': [y[i] for i in val_locs]}
            data_dict['test'] = {'x': [x[i] for i in test_locs], 'y': [y[i] for i in test_locs]}
        else:
            data_dict['train'] = {'x': x[train_locs], 'y': y[train_locs]}
            data_dict['val'] = {'x': x[val_locs], 'y': y[val_locs]}
            data_dict['test'] = {'x': x[test_locs], 'y': y[test_locs]}
    del data_dict['combined']
    return data_dict

def split_train_trainval(data_dict, preproc_dict, ds_config):
    split_percents = preproc_dict['preproc_info']['split_percents']
    keep_chronological_order = preproc_dict['preproc_info']['split_keep_chron_order'] if 'split_keep_chron_order' in preproc_dict['preproc_info'] else False
    
    assert sum(split_percents) >= 1 - FLOAT_TOLERANCE and sum(split_percents) <= 1 + FLOAT_TOLERANCE, \
        f"FAILURE - Manual data split percentages sum to {sum(split_percents)} instead of 1.0"

    for records_type in [x for x in data_dict.keys() if x in ['train']]:
        records_data = data_dict[records_type]
        x = records_data['x']
        y = records_data['y']

        inst_locs = np.arange(len(x))
        if not keep_chronological_order:
            np.random.shuffle(inst_locs)

        train_end = round(split_percents[0] * len(x))
        train_locs = inst_locs[:train_end]
        val_locs = inst_locs[train_end:]

        print(f"INFO - Split train data into train: {len(train_locs)} and val: {len(val_locs)}")

        if isinstance(x, list):
            data_dict['train'] =  {'x': [x[i] for i in train_locs], 'y': [y[i] for i in train_locs]}
            data_dict['val'] =  {'x': [x[i] for i in val_locs], 'y': [y[i] for i in val_locs]}
        else:
            data_dict['train'] = {'x': x[train_locs], 'y': y[train_locs]}
            data_dict['val'] = {'x': x[val_locs], 'y': y[val_locs]}
    return data_dict


def drop_select_features(data_dict, preproc_dict, ds_config):
    ordered_drop_locs = []
    for f_name in preproc_dict['preproc_info']['drop_features']:
        f_loc = data_dict['col_names'].index(f_name)
        ordered_drop_locs.append(f_loc)

    ordered_drop_locs.sort(reverse=True)
    for loc in ordered_drop_locs:
        data_dict['col_names'].pop(loc)

    for records_type in [x for x in data_dict.keys() if x in DS_TYPES]:
        records_data = data_dict[records_type]['x']
        for record_loc, record in enumerate(records_data):
            for delete_loc in ordered_drop_locs:
                records_data[record_loc] = np.delete(record, delete_loc, axis=1)

    return data_dict


def y_transform(data_dict, preproc_dict, ds_config):
    y_transform_fn = preproc_dict['preproc_info']['y_transform_fn']

    for records_type in [x for x in data_dict.keys() if x in DS_TYPES]:
        y_data = data_dict[records_type]['y']
        transformed_y = np.apply_along_axis(func1d=y_transform_fn, axis=0, arr=y_data)
        new_x = data_dict[records_type]['x']

        drop_locs = np.argwhere(np.isnan(transformed_y))[:,0]
        for loc in drop_locs:
            new_x = np.delete(new_x, (loc), axis=0)
            transformed_y = np.delete(transformed_y, (loc), axis=0)

        data_dict[records_type]['x'] = new_x
        data_dict[records_type]['y'] = transformed_y

    return data_dict


def remap_labels(data_dict, preproc_dict, ds_config):
    label_remap = preproc_dict['preproc_info']['label_remap']
    remap_arr = np.array([label_remap[i] for i in range(max(label_remap.keys()) + 1)])
    for records_type in [x for x in data_dict.keys() if x in DS_TYPES]:
        ys = data_dict[records_type]['y']
        if isinstance(ys, list):
            data_dict[records_type]['y'] = [remap_arr[y.astype(int)] for y in ys]
        else:
            data_dict[records_type]['y'] = remap_arr[ys.astype(int)]
    return data_dict


def chunk_sequences(data_dict, preproc_dict, ds_config):
    chunk_size = preproc_dict['preproc_info']['chunk_size']
    also_chunk_y = preproc_dict['preproc_info']['also_chunk_y']
    overlap_chunking = preproc_dict['preproc_info'].get('overlap_chunking', False)
    chunking_stride = preproc_dict['preproc_info'].get('chunking_stride', False)

    for records_type in [x for x in data_dict.keys() if x in DS_TYPES]:
        records_data_x = data_dict[records_type]['x']
        new_x = []
        new_y = []
        for record_loc, record_x in enumerate(records_data_x):
            if overlap_chunking:
                x_chunks = []
                y_chunks = []
                n_chunks = max(1, len(record_x)-chunk_size)
                for i in range(0, n_chunks, chunking_stride):
                    x_chunks.append(record_x[i:i+chunk_size])
                    if also_chunk_y:
                        record_y = data_dict[records_type]['y'][record_loc]
                        y_chunks.append(record_y[i:i+chunk_size])
                    else:
                        y_chunks.append(data_dict[records_type]['y'][record_loc])
                new_x += x_chunks
                new_y += y_chunks
            else:
                n_splits = len(record_x) // chunk_size
                if n_splits == 0:
                    continue
                even_sub_size = n_splits * chunk_size

                data_chunks_x = np.array_split(record_x[:even_sub_size], n_splits, axis=0)
                if len(data_chunks_x[-1]) != len(data_chunks_x[0]):
                    data_chunks_x = data_chunks_x[:-1]
                new_x += data_chunks_x

                if also_chunk_y:
                    record_y = data_dict[records_type]['y'][record_loc][:even_sub_size]
                    data_chunks_y = np.array_split(record_y, n_splits, axis=0)
                    if len(data_chunks_y[-1]) != len(data_chunks_y[0]):
                        data_chunks_y = data_chunks_y[:-1]
                    new_y += data_chunks_y
                else:
                    new_y += [data_dict[records_type]['y'][record_loc] for x in data_chunks_x]

        irregular_locs = np.argwhere(np.array([x.size for x in new_x]) != np.median([x.size for x in new_x]))
        for l in irregular_locs[::-1]:
            new_x.pop(int(l.item()))
            new_y.pop(int(l.item()))

        assert len(new_x) > 0, f"FATAL - Could not find any records of median length!"

        data_dict[records_type]['x'] = np.stack(new_x)
        data_dict[records_type]['y'] = np.stack(new_y)

    return data_dict



def exclude_features(data_dict, preproc_dict, ds_config):
    idx_to_remove = sorted(
        [data_dict['col_names'].index(c) for c in preproc_dict['preproc_info']['exclude_features'] if c in data_dict['col_names']] ,
        reverse=True
    )

    # Update col_names (iterate in reverse to preserve indices)
    removed_names = [data_dict['col_names'][i] for i in idx_to_remove]
    for idx in idx_to_remove:
        data_dict['col_names'].pop(idx)
    print(f"INFO - exclude_features: removed {removed_names}, {len(data_dict['col_names'])} features remain")

    for records_type in [x for x in data_dict.keys() if x in DS_TYPES]:
        data_dict[records_type]['x'] = [np.delete(xitem, idx_to_remove, axis=1) for xitem in data_dict[records_type]['x']]

    return data_dict


BUILTIN_PREPROC_FNS = {
    'exclude_features': exclude_features,
    'scale_zscorechannelwise': scale_zscorechannelwise,
    'impute_carryforward': impute_carryforward,
    'mimic3_cat_to_int': mimic3_cat_to_int,
    'filter_impossible_values': filter_impossible_values,
    'aggregate_time': aggregate_time,
    'truncate_sequences': truncate_sequences,
    'filter_by_len': filter_by_len,
    'filter_by_len_range': filter_by_len_range,
    'split_train_trainval': split_train_trainval,
    'split_combined_trainvaltest': split_combined_trainvaltest,
    'split_participants_trainvaltest': split_participants_trainvaltest,
    'stack_as_numpy': stack_as_numpy,
    'drop_select_features': drop_select_features,
    'chunk_sequences': chunk_sequences,
    'y_transform': y_transform,
    'remap_labels': remap_labels,
    'scale_zscore_per_participant': scale_zscore_per_participant,
}