import os

import pandas as pd


def load_mimic3_ihm(data_path, initial_col_mapping):
    assert 'train' in os.listdir(data_path) and 'test' in os.listdir(data_path), f"Path '{data_path}' does not contain train and test folders"
    np_data_traintest = {}

    for datagroup in ['train', 'test']:
        x_list = []
        y_list = []

        list_file = pd.read_csv(data_path / datagroup / 'listfile.csv')
        for i in range(len(list_file)):
            if (i+1) % 1000 == 0:
                print(f"Loading file {i+1} / {len(list_file)}")

            stay_info = list_file.loc[i]
            stay_file_name = stay_info['stay']
            stay_label = stay_info['y_true']
            stay_data = pd.read_csv(data_path / datagroup / stay_file_name)

            for colname, colmapfunc in initial_col_mapping.items():
                if colname in stay_data.columns:
                    stay_data[colname] = colmapfunc(stay_data[colname])
                else:
                    print(f"WARNING - column {colname} not in list of dataset columns for dataset!")

            x_list.append(stay_data.to_numpy())
            y_list.append(stay_label)

        np_data = {'x': x_list, 'y': y_list}
        np_data_traintest[datagroup] = np_data
    return np_data_traintest, list(stay_data.columns)
