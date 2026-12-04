import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed


def _split_contiguous_segments(x_arr, y_arr, valid_mask):
    """Split x/y arrays into contiguous segments where valid_mask is True.
    Returns list of (x_segment, y_segment), one per contiguous valid block.
    """
    segments_x, segments_y = [], []
    in_valid = False
    start = 0
    for i in range(len(valid_mask)):
        if valid_mask[i] and not in_valid:
            start = i
            in_valid = True
        elif not valid_mask[i] and in_valid:
            segments_x.append(x_arr[start:i])
            segments_y.append(y_arr[start:i])
            in_valid = False
    if in_valid:
        segments_x.append(x_arr[start:])
        segments_y.append(y_arr[start:])
    return segments_x, segments_y


def _load_one_participant(data_path, sid_name, label_field, label_agg,
                          feat_list, label_in_wearable, agg_rate):
    """Load and process a single participant's data. Thread-safe."""
    signal_data = pd.read_csv(data_path / 'data_64Hz' / f"{sid_name}_whole_df.csv", usecols=feat_list)

    signal_data = signal_data[signal_data['Sleep_Stage'] != 'P']
    signal_data = signal_data.drop(['Sleep_Stage'], axis=1)

    signal_data.loc[:, 'TIMESTAMP'] = (signal_data['TIMESTAMP'] * agg_rate) // 1
    signal_data = signal_data.groupby('TIMESTAMP').mean()
    signal_data = signal_data.ffill(axis=0)

    if label_in_wearable:
        label_data = signal_data[[label_field]]
        signal_data = signal_data.drop(columns=[label_field])
    else:
        label_data = pd.read_csv(data_path / 'data_100Hz' / f"{sid_name}_PSG_df.csv",
                                 usecols=['TIMESTAMP', label_field])
        label_data.loc[:, 'TIMESTAMP'] = (label_data['TIMESTAMP'] * agg_rate) // 1

        # Aggregate label based on configured method
        if label_agg == 'absmean':
            label_data = label_data.groupby('TIMESTAMP').agg(
                **{label_field: (label_field, lambda x: np.abs(x).mean())}
            )
        elif label_agg == 'std':
            label_data = label_data.groupby('TIMESTAMP').agg(
                **{label_field: (label_field, 'std')}
            )
        elif label_agg == 'range':
            label_data = label_data.groupby('TIMESTAMP').agg(
                **{label_field: (label_field, lambda x: x.max() - x.min())}
            )
        else:  # 'mean' (default)
            label_data = label_data.groupby('TIMESTAMP').mean()

        label_data = label_data.ffill(axis=0)

        shared_indices = signal_data.index.intersection(label_data.index)
        label_data = label_data.loc[shared_indices]
        signal_data = signal_data.loc[shared_indices]

    min_len = min(len(label_data), len(signal_data))
    label_data = label_data.iloc[:min_len]
    signal_data = signal_data.iloc[:min_len]

    y_vals = label_data.values.flatten()

    # Artifact filtering: remove flat-line / sensor-off periods.
    # For oscillatory signals (PTAF, FLOW): absmean near 0 = no signal.
    # For SAO2: values outside [0.70, 1.0] are sensor artifacts.
    if label_field == 'SAO2':
        valid_mask = (y_vals >= 0.70) & (y_vals <= 1.0)
    else:
        # For amplitude-derived targets: filter out near-zero values (flat-line)
        # and extreme outliers beyond 5 std from mean.
        nonzero = y_vals > 0
        if nonzero.sum() > 0:
            median_val = np.median(y_vals[nonzero])
            # Flat-line: below 1% of median (sensor off)
            min_threshold = median_val * 0.01
            # Outlier: beyond 5x median (signal spike)
            max_threshold = median_val * 20
            valid_mask = (y_vals >= min_threshold) & (y_vals <= max_threshold)
        else:
            valid_mask = np.ones(len(y_vals), dtype=bool)

    seg_x, seg_y = _split_contiguous_segments(
        signal_data.to_numpy(), label_data.to_numpy(), valid_mask
    )
    col_names = list(signal_data.columns)
    return seg_x, seg_y, col_names, len(y_vals), int(valid_mask.sum())


def load_DREAMTRegression(data_path, initial_col_mapping):
    participant_info = pd.read_csv(data_path / 'participant_info.csv')

    label_field = initial_col_mapping.get('label_field', 'SAO2')
    label_agg = initial_col_mapping.get('label_agg', 'mean')

    import time
    start_time = time.time()
    feat_list = ['TIMESTAMP', 'BVP', 'ACC_X', 'ACC_Y', 'ACC_Z', 'TEMP', 'EDA', 'HR', 'Sleep_Stage']
    label_in_wearable = label_field in feat_list
    agg_rate = 1  # Hz

    total_valid_secs = 0
    total_secs = 0
    final_records_x = []
    final_records_y = []
    data_columns = None

    n_workers = 8
    sids = [participant_info.iloc[i]['SID'] for i in range(len(participant_info))]

    print(f"INFO - Loading {len(sids)} participants: target={label_field}, agg={label_agg}")

    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = {
            executor.submit(
                _load_one_participant, data_path, sid, label_field, label_agg,
                feat_list, label_in_wearable, agg_rate
            ): idx for idx, sid in enumerate(sids)
        }
        done_count = 0
        for future in as_completed(futures):
            done_count += 1
            if done_count % 10 == 0:
                print(f"Loaded {done_count}/{len(sids)} participants "
                      f"({time.time() - start_time:.1f}s elapsed)")
            seg_x, seg_y, col_names, n_total, n_valid = future.result()
            final_records_x.extend(seg_x)
            final_records_y.extend(seg_y)
            total_secs += n_total
            total_valid_secs += n_valid
            data_columns = col_names

    print(f"INFO - Artifact filter: kept {total_valid_secs}/{total_secs} "
          f"({100*total_valid_secs/total_secs:.1f}%) valid timesteps across "
          f"{len(final_records_x)} contiguous segments")
    print(f"Total load time: {time.time() - start_time:.1f}s")

    return {'combined': {'x': final_records_x, 'y': final_records_y}}, data_columns
