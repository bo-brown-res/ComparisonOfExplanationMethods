import os

import pandas as pd


def load_mimic3_lengthofstay(data_path, initial_col_mapping):
    assert 'train' in os.listdir(data_path) and 'test' in os.listdir(data_path), f"Path '{data_path}' does not contain train and test folders"
    np_data_traintest = {}

    for datagroup in ['train', 'test']:
        x_list = []
        y_list = []

        dropcount = 0
        list_file = pd.read_csv(data_path / datagroup / 'listfile.csv')
        for i, stayfileid in enumerate(list_file['stay'].unique()):
            if (i+1) % 1000 == 0:
                print(f"Loading file {i+1} / {len(list_file['stay'].unique())}")

            stay_label = list_file[list_file['stay'] == stayfileid]
            stay_label = stay_label['period_length'] + stay_label['y_true']
            stay_label = stay_label.iloc[0]

            stay_data = pd.read_csv(data_path / datagroup / stayfileid)

            for colname, colmapfunc in initial_col_mapping.items():
                if colname in stay_data.columns:
                    stay_data[colname] = colmapfunc(stay_data[colname])
                else:
                    print(f"WARNING - column {colname} not in list of dataset columns for dataset!")

            if stay_label > 0:
                x_list.append(stay_data.to_numpy())
                y_list.append(stay_label)
            else:
                dropcount += 1

        np_data = {'x': x_list, 'y': y_list}
        np_data_traintest[datagroup] = np_data
    return np_data_traintest, list(stay_data.columns)
