import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor


def _process_participant(args):
    """Process a single participant's data. Designed for parallel execution."""
    data_path, row_content, e4_cols, psg_cols, label_field, LABEL_MAP = args
    sid_name = row_content['SID']

    # --- Read E4 signals + labels from 64Hz file (smaller, faster) ---
    e4_data = pd.read_csv(
        data_path / 'data_64Hz' / f"{sid_name}_whole_df.csv",
        usecols=e4_cols + [label_field]
    )

    # --- Start reading PSG in background while we process E4 ---
    # (ThreadPool within ThreadPool is fine for I/O-bound work)
    psg_future = ThreadPoolExecutor(1).submit(
        pd.read_csv,
        data_path / 'data_100Hz' / f"{sid_name}_PSG_df.csv",
        usecols=psg_cols
    )

    # --- Label processing ---
    label_data = e4_data[['TIMESTAMP', label_field]].copy()
    label_where_missing = label_data[label_data[label_field] == 'Missing'].index.tolist()
    if len(label_where_missing) > 0:
        label_data.loc[label_where_missing, label_field] = np.nan
    label_data[label_field] = label_data[label_field].map(LABEL_MAP)

    where_not_prepping = label_data[label_field] != 0
    e4_data = e4_data[where_not_prepping]
    label_data = label_data[where_not_prepping]
    label_data[label_field] = label_data[label_field] - label_data[label_field].min()

    # --- E4 features (aggregate 64Hz -> 1Hz) ---
    e4_ts = e4_data['TIMESTAMP'].values.astype(int)
    acc_mag = np.sqrt(
        e4_data['ACC_X'].values ** 2 + e4_data['ACC_Y'].values ** 2 + e4_data['ACC_Z'].values ** 2
    )

    e4_df = pd.DataFrame({
        'second': e4_ts, 'HR': e4_data['HR'].values,
        'EDA': e4_data['EDA'].values, 'TEMP': e4_data['TEMP'].values,
        'ACC_mag': acc_mag,
    })

    acc_std = e4_df.groupby('second')['ACC_mag'].std().fillna(0).rename('ACC_1s_std')
    signal_1hz = e4_df.groupby('second')[['HR', 'EDA', 'TEMP']].mean()
    signal_1hz = signal_1hz.join(acc_std)
    signal_1hz = signal_1hz.ffill()

    # --- Labels to 1Hz ---
    label_secs = label_data['TIMESTAMP'].values.astype(int)
    label_df = pd.DataFrame({'second': label_secs, label_field: label_data[label_field].values})
    label_1hz = label_df.groupby('second')[label_field].median().round()

    nan_mask = label_1hz.isna()
    if nan_mask.any():
        print(f"  Dropping {nan_mask.sum()} NaN-labeled timepoints for {sid_name}")
        label_1hz = label_1hz[~nan_mask]

    # --- Get PSG data (wait for read to finish) ---
    psg_data = psg_future.result()
    psg_data['second'] = psg_data['TIMESTAMP'].values.astype(int)

    # Filter to same seconds as E4 (removes prep stage)
    valid_seconds = signal_1hz.index
    psg_data = psg_data[psg_data['second'].isin(valid_seconds)]

    # PSG features per second (keep CHIN_mean; drop C4M1_mean/E1_mean — they help LogReg more than nonlinear models)
    psg_grouped = psg_data.groupby('second')
    chin_mean = psg_grouped['CHIN'].mean().rename('CHIN_mean')
    psg_std = psg_grouped[['C4-M1', 'CHIN', 'E1']].std().fillna(0)
    psg_std.columns = ['C4M1_std', 'CHIN_std', 'E1_std']

    signal_1hz = signal_1hz.join(chin_mean).join(psg_std)
    signal_1hz = signal_1hz.ffill().bfill()

    # --- Align signal and labels ---
    common_idx = signal_1hz.index.intersection(label_1hz.index)
    signal_1hz = signal_1hz.loc[common_idx]
    label_1hz = label_1hz.loc[common_idx]

    return signal_1hz.to_numpy().astype(np.float32), label_1hz.to_numpy(), list(signal_1hz.columns)


def load_DREAMTSeqLabeling(data_path, initial_col_mapping):
    participant_info = pd.read_csv(data_path / 'participant_info.csv')

    label_field = 'Sleep_Stage'
    LABEL_MAP = {
        'P': 0, 'W': 1, 'N1': 2, 'N2': 3, 'N3': 4, 'R': 5, np.nan: np.nan,
    }

    e4_cols = ['TIMESTAMP', 'HR', 'ACC_X', 'ACC_Y', 'ACC_Z', 'EDA', 'TEMP']
    psg_cols = ['TIMESTAMP', 'C4-M1', 'CHIN', 'E1']

    # Build args for each participant
    args_list = [
        (data_path, participant_info.iloc[i], e4_cols, psg_cols, label_field, LABEL_MAP)
        for i in range(len(participant_info))
    ]

    import time
    start_time = time.time()
    final_records_x = []
    final_records_y = []
    data_columns = None

    # Process participants in parallel (4 threads — I/O bound, not CPU bound)
    n_workers = 4
    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = {executor.submit(_process_participant, args): i for i, args in enumerate(args_list)}
        # Collect results in order
        results = [None] * len(args_list)
        done_count = 0
        for future in futures:
            idx = futures[future]
            results[idx] = future.result()
            done_count += 1
            if done_count % 10 == 0:
                elapsed = time.time() - start_time
                print(f"Processed {done_count}/{len(args_list)} participants ({elapsed:.1f}s)")

    for x, y, cols in results:
        final_records_x.append(x)
        final_records_y.append(y)
        data_columns = cols

    elapsed = time.time() - start_time
    print(f"All {len(args_list)} participants loaded in {elapsed:.1f}s")

    return {'combined': {'x': final_records_x, 'y': final_records_y}}, data_columns
