import numpy as np

from dataloading.load_mimic3_ihm import load_mimic3_ihm
from dataloading.load_mimic3_lengthofstay import load_mimic3_lengthofstay
from dataloading.load_2020PhysioNetECG import load_2020PhysioNetECG
from dataloading.load_DREAMTSeqLabeling import load_DREAMTSeqLabeling
from dataloading.load_DREAMTRegression import load_DREAMTRegression
from utils.constants import MIMIC3_DEFAULTINITIALVALUES, CALCULATE_N_CATEGORIES
from utils.enums import Tasks


MIMIC3InHospitalMortality = {
    'n_categories': CALCULATE_N_CATEGORIES,
    'task': Tasks.BINARY,
    'metrics': ['Accuracy', 'BinaryAUROC', 'BinaryAUCPR'],
    'raw_load_fn': load_mimic3_ihm,
    'preproc_config': {
        'preproc_info': {'split_percents': [0.85, 0.15, 0.0], 'aggregate_every': 1.0, 'time_index':0, 'truncate_len': 48, 'truncate_start_pos': 0, 'filter_len_x': 48,
        'drop_features': ['_agg_time'], 'initial_carryforward_vals': MIMIC3_DEFAULTINITIALVALUES},
        'strategies': ['mimic3_cat_to_int', 'aggregate_time', 'drop_select_features', 'filter_by_len',
                       'filter_impossible_values', 'impute_carryforward', 'truncate_sequences',
                       'split_train_trainval', 'stack_as_numpy', 'scale_zscorechannelwise',],
    }
}

MIMIC3LengthOfStay = {
    'task': Tasks.REGRESSION,
    'metrics': ['R2Score', 'RMSE', 'MAE', 'MSE'],
    'raw_load_fn': load_mimic3_lengthofstay,
    'preproc_config': {
        'preproc_info': {'split_percents': [0.7, 0.1, 0.2],
                         'aggregate_every': 1.0, 'y_transform_fn': lambda y: y/24,
                         'time_index': 0,
                         'truncate_len': 24, 'truncate_start_pos': 0,
                         'filter_len_x_range': [24+6, 100*24], #'filter_len_y': 24,
                         'drop_features': ['_agg_time'],
                         'initial_carryforward_vals': MIMIC3_DEFAULTINITIALVALUES,
                         },
        'strategies': ['mimic3_cat_to_int', 'aggregate_time', 'drop_select_features', 'filter_by_len_range',
                       'filter_impossible_values', 'impute_carryforward', 'truncate_sequences',
                       'split_train_trainval', 'stack_as_numpy', 'scale_zscorechannelwise', 'y_transform'],
    }
}

PhysionetECGChallenge = {
    'metrics': ['Accuracy', 'SequenceMultilabelAUROC', 'DiagnosticAccuracy', 'PhysioNetCardioChallengeScore'],
    'n_categories': CALCULATE_N_CATEGORIES,
    'task': Tasks.MULTILABEL_BINARY,
    'raw_load_fn': load_2020PhysioNetECG,
    'label_names': [270492004,164889003,164890007,426627000,713427006,713426002,445118002,39732003,164909002,
                    251146004,698252002,10370003,284470004,427172004,164947007,111975006,164917005,47665007,
                    59118001,427393009,426177001,426783006,427084000,63593006,164934002,59931005,17338001],
    'preproc_config': {
        'preproc_info': {
            'split_percents': [0.7, 0.1, 0.2],
            'initial_carryforward_vals': np.zeros(14),
            'aggregate_every': 0.1,
            'time_index': -1,
            'drop_features': ['_agg_time'],
            'chunk_size': int(10 / 0.1),
            'also_chunk_y': False,
            'train_covers_all_classes': False,
            'overlap_chunking': True,
            'chunking_stride': 30,
            'filter_len_x': 100},
        'strategies': ['aggregate_time', 'drop_select_features', 'filter_by_len', 'chunk_sequences',
                       'split_combined_trainvaltest', 'impute_carryforward', 'scale_zscorechannelwise']
    }
}

DREAMTMulticlassSeqLabeling = {
    'metrics': ['Accuracy', 'WeightedAccuracy', 'SequenceMulticlassAUROC', 'F1Score', 'CohenKappa'],
    'n_categories': CALCULATE_N_CATEGORIES,
    'task': Tasks.SEQUENCE_MULTICLASS,
    'raw_load_fn': load_DREAMTSeqLabeling,
    'remix_data': True,
    'preproc_config': {
        'preproc_info': {
            'split_percents': [0.65, 0.15, 0.2],
            'chunk_size': 300,
            'also_chunk_y': True,
            'overlap_chunking': True,
            'chunking_stride': 150,
            'scale_y': False,
            'exclude_features': ['TIMESTAMP'],
            'label_remap': {
                0: 0,
                1: 1,
                2: 1,
                3: 1,
                4: 2},  # Wake=0, NREM(N1+N2+N3)=1, REM=2
            'pernight_zscore_channels': list(range(8)),  # All 8: HR,EDA,TEMP,ACC_1s_std,CHIN_mean,C4M1_std,CHIN_std,E1_std
        },
        'strategies': [
            'exclude_features',
            'remap_labels',
            'scale_zscore_per_participant',
            'split_participants_trainvaltest',
            'chunk_sequences',
            'scale_zscorechannelwise'],
    }
}

DREAMTSequenceRegression = {
    'metrics': ['MAE', 'MSE', 'RMSE'],
    'n_categories': CALCULATE_N_CATEGORIES,
    'task': Tasks.SEQUENCE_REGRESSION,
    'raw_load_fn': load_DREAMTRegression,
    'col_mapping': {'label_field': 'SAO2', 'label_agg': 'mean'},
    'remix_data': False,
    'preproc_config': {
        'preproc_info': {
            'split_percents': [0.7, 0.1, 0.2],
            'chunk_size': 150,
            'also_chunk_y': True,
            'overlap_chunking': False,
            'scale_y': True,
            'exclude_features': ['TIMESTAMP'],
            },
        'strategies': ['exclude_features', 'chunk_sequences', 'split_combined_trainvaltest', 'scale_zscorechannelwise'],
    }
}
