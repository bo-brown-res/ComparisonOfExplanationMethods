import copy

import numpy as np

from dataloading.data_builtin_preprocessing import BUILTIN_PREPROC_FNS
from utils.constants import FLOAT_TOLERANCE


def apply_preprocessing(train_val_test_dict, preprocess_config, ds_config, inplace=False):
    if not inplace:
        train_val_test_dict = copy.deepcopy(train_val_test_dict)
    for preproc_fn in [x for x in preprocess_config['strategies']]:
        if isinstance(preproc_fn, str):
            actual_fn = BUILTIN_PREPROC_FNS[preproc_fn]
            train_val_test_dict = actual_fn(train_val_test_dict, preprocess_config, ds_config)
        elif callable(preproc_fn):
            train_val_test_dict = preproc_fn(train_val_test_dict, preprocess_config, ds_config)
        else:
            raise NotImplementedError()

    return train_val_test_dict