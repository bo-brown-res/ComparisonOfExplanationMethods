import os

import numpy as np
import scipy
import wfdb


def load_2020PhysioNetECG(data_path, initial_col_mapping):
    x_data = []
    y_data = []

    scored_challenge_labels = [270492004,164889003,164890007,426627000,713427006,713426002,445118002,39732003,164909002,
                               251146004,698252002,10370003,284470004,427172004,164947007,111975006,164917005,47665007,
                               59118001,427393009,426177001,426783006,427084000,63593006,164934002,59931005,17338001]

    unique_labels = set()

    for folder_name in os.listdir(data_path):
        print(f"Loading folder {folder_name}...")
        for subfolder_name in os.listdir(data_path / folder_name):
            print(f"Loading subfolder {subfolder_name}...")
            for case_file in os.listdir(data_path / folder_name / subfolder_name):
                if case_file[-4:] == '.hea':
                    file_name_base = str(data_path / folder_name / subfolder_name / case_file)[:-4]
                    header_data = wfdb.rdheader(file_name_base)
                    case_data = scipy.io.loadmat(file_name_base + ".mat")['val']

                    additional_info = {x.split(": ")[0].lower():x.split(": ")[1].lower() for x in header_data.comments}
                    age = np.nan if 'nan' in additional_info['age'] else int(additional_info['age'])
                    sex = 0 if 'female' in additional_info['sex'] else 1
                    age_arr = np.ones(case_data.shape[1]) * age
                    sex_arr = np.ones(case_data.shape[1]) * sex

                    hz_freq = header_data.fs
                    time_arr = np.arange(case_data.shape[1]) * (1/hz_freq)

                    label = [int(y) for y in additional_info['dx'].split(",")]
                    label = [scored_challenge_labels.index(x) for x in label if x in scored_challenge_labels]

                    unique_labels.update(set(label))

                    case_data = np.concatenate([case_data, np.expand_dims(age_arr, axis=0), np.expand_dims(sex_arr, axis=0), np.expand_dims(time_arr, axis=0)], axis=0)

                    if len(label) > 0:
                        x_data.append(case_data.transpose(1,0).astype(np.float32))
                        y_data.append(label)
    label_names = scored_challenge_labels
    feat_list = [f"ecg_lead_{x}" for x in range(12)]
    feat_list += ['age', 'sex', 'seconds']

    binarized_ys = []
    for y_set in y_data:
        binary_labels = np.zeros(len(label_names)).astype(np.float32)
        for y in y_set:
            binary_labels[y] = 1.0
        binarized_ys.append(binary_labels)
    binarized_ys = np.stack(binarized_ys)
    return {'combined': {'x': x_data, 'y': binarized_ys}, 'label_names': label_names}, feat_list
