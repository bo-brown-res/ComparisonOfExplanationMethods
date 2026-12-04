import os
import pathlib
import matplotlib
import numpy as np
import torch

from utils.enums import Tasks

matplotlib.use('Agg')

def MAE(out_raw, out_probs, out_labels, y_true, m_info):
    return np.mean(np.abs(out_raw-y_true))

def MSE(out_raw, out_probs, out_labels, y_true, m_info):
    return np.mean((out_raw-y_true)**2)

def RMSE(out_raw, out_probs, out_labels, y_true, m_info):
    return np.sqrt(MSE(out_raw, out_probs, out_labels, y_true, m_info))

def BinaryAUROC(out_raw, out_probs, out_labels, y_true, m_info):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y_true, out_probs.squeeze()[:,1], average='micro')

def BinaryAUCPR(out_raw, out_probs, out_labels, y_true, m_info):
    from torcheval.metrics.functional import binary_auprc
    return binary_auprc(torch.from_numpy(out_probs.squeeze()[:,1]), torch.from_numpy(y_true.squeeze()))

def MicroAccuracy(out_raw, out_probs, out_labels, y_true, m_info):
    return ((out_labels == y_true).sum()) / np.prod(y_true.shape)

def SequenceMultilabelAUROC(out_raw, out_probs, out_labels, y_true, m_info):
    from torchmetrics.classification import MultilabelAUROC

    n_labels = m_info['output_shape'][-2]
    if n_labels < 2:
        print(f"WARNING - SequenceMultilabelAUROC requires >= 2 labels but output_shape[0]={n_labels}. Skipping.")
        return None
    avg_type = m_info['averaging_type']
    # out_probs: (N, n_labels, 2) — take positive class probability
    preds = torch.from_numpy(out_probs[:, :, 1]).float()
    target = torch.from_numpy(y_true).to(torch.long)
    return MultilabelAUROC(num_labels=n_labels, average=avg_type)(preds, target).numpy()

def SequenceMulticlassAUROC(out_raw, out_probs, out_labels, y_true, m_info):
    from torchmetrics.classification import MulticlassAUROC

    num_classes = out_probs.shape[-1]
    if num_classes < 2:
        print(f"WARNING - SequenceMulticlassAUROC requires >= 2 classes but got {num_classes}. Skipping.")
        return None
    avg_type = m_info['averaging_type']
    # out_probs: (N, T, num_classes), y_true: (N, T) with integer class labels
    preds = torch.from_numpy(out_probs.reshape(-1, num_classes)).float()
    target = torch.from_numpy(y_true.reshape(-1)).to(torch.long)
    return MulticlassAUROC(num_classes=num_classes, average=avg_type)(preds, target).numpy()

def BalancedAccuracy(out_raw, out_probs, out_labels, y_true, m_info):
    from sklearn.metrics import balanced_accuracy_score
    return balanced_accuracy_score(y_true.flatten(), out_labels.flatten())

def F1Score(out_raw, out_probs, out_labels, y_true, m_info):
    from sklearn.metrics import f1_score
    return f1_score(y_true.flatten(), out_labels.flatten(), average='macro')

def PhysioNetCardioChallengeScore(out_raw, out_probs, out_labels, y_true, m_info):
    from _external_libs.evaluation_2020.evaluate_12ECG_score import (compute_challenge_metric,
                                                                     load_weights)
    from _external_libs.evaluation_2020.evaluate_12ECG_score import replace_equivalent_classes
    weights_file = pathlib.Path(os.path.abspath(__file__)).parent.parent / '_external_libs' / 'evaluation_2020' / 'weights.csv'

    normal_class = '426783006'
    equivalent_classes = [['713427006', '59118001'], ['284470004', '63593006'], ['427172004', '17338001']]

    classes, weights = load_weights(weights_file, equivalent_classes)

    label_codes = [[m_info['label_names'][z] for z in np.argwhere(x == 1).flatten()] for x in y_true]

    num_recordings = len(label_codes)
    num_classes = len(classes)

    tmp_labels = list()
    for i in range(num_recordings):
        dxs = label_codes[i]
        dxs = replace_equivalent_classes(dxs, equivalent_classes)
        tmp_labels.append(dxs)
    labels = np.zeros((num_recordings, num_classes), dtype=bool)
    for i in range(num_recordings):
        dxs = tmp_labels[i]
        for j, x in enumerate(classes):
            if int(x) in dxs:
                labels[i, j] = 1

    subset_of_diags_used_idxs = [m_info['label_names'].index(int(z)) for z in classes if int(z) in m_info['label_names']]
    subset_out_labels = out_labels[:, subset_of_diags_used_idxs]

    challenge_metric = compute_challenge_metric(weights, labels, subset_out_labels, classes, normal_class)
    return challenge_metric

def R2Score(out_raw, out_probs, out_labels, y_true, m_info):
    from sklearn.metrics import r2_score
    try:
        return r2_score(y_true.flatten(), out_raw.flatten())
    except Exception:
        pass

def CohenKappa(out_raw, out_probs, out_labels, y_true, m_info):
    from sklearn.metrics import cohen_kappa_score
    return cohen_kappa_score(y_true.flatten(), out_labels.flatten())

def DiagnosticAccuracy(out_raw, out_probs, out_labels, y_true, m_info):
    diagnosis_locs = np.argwhere(y_true == 1)
    return ((out_labels[diagnosis_locs[:, 0], diagnosis_locs[:, 1]] == 1).sum()) / len(diagnosis_locs)


METRIC_MAP = {
    'MSE': MSE,
    'RMSE': RMSE,
    'MAE': MAE,
    'Accuracy': MicroAccuracy,
    'BinaryAUROC': BinaryAUROC,
    'BinaryAUCPR': BinaryAUCPR,
    'SequenceMultilabelAUROC': SequenceMultilabelAUROC,
    'SequenceMulticlassAUROC': SequenceMulticlassAUROC,
    'R2Score': R2Score,
    'DiagnosticAccuracy': DiagnosticAccuracy,
    'PhysioNetCardioChallengeScore': PhysioNetCardioChallengeScore,
    'F1Score': F1Score,
    'WeightedAccuracy': BalancedAccuracy,
    'CohenKappa': CohenKappa,
}

METRIC_ALIASES = {
    'auc': 'BinaryAUROC',
    'auroc': 'BinaryAUROC',
    'auprc': 'BinaryAUCPR',
    'aucpr': 'BinaryAUCPR',
    'accuracy': 'Accuracy',
    'acc': 'Accuracy',
    'f1': 'F1Score',
    'weighted_accuracy': 'WeightedAccuracy',
    'weighted_acc': 'WeightedAccuracy',
    'mse': 'MSE',
    'mae': 'MAE',
    'rmse': 'RMSE',
    'r2': 'R2Score',
    'kappa': 'CohenKappa',
}


def resolve_metric_name(name):
    if name in METRIC_MAP or name == 'loss':
        return name
    resolved = METRIC_ALIASES.get(name.lower())
    if resolved:
        return resolved
    valid_names = sorted(list(METRIC_MAP.keys()) + list(METRIC_ALIASES.keys()) + ['loss'])
    raise ValueError(f"Unknown metric '{name}'. Valid options: {valid_names}")


def compute_metrics(epoch_type, config, logits, y_true, y_prob=None, y_pred=None):
    # --- Convert logits to numpy (single cat + transfer for list-of-CPU-tensors) ---
    if isinstance(logits, list):
        logits = torch.cat(logits, dim=0).numpy()
    elif isinstance(logits, torch.Tensor):
        logits = logits.cpu().detach().numpy()

    # --- Convert y_true to numpy ---
    if isinstance(y_true, list):
        y_true = torch.cat(y_true, dim=0).numpy()
    elif isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().detach().numpy()

    # --- Derive y_prob/y_pred from logits if not provided ---
    _has_prob = y_prob is not None and not (isinstance(y_prob, (list, np.ndarray)) and len(y_prob) == 0)
    _has_pred = y_pred is not None and not (isinstance(y_pred, (list, np.ndarray)) and len(y_pred) == 0)

    if _has_prob:
        # Provided externally (sklearn path) — ensure numpy
        if isinstance(y_prob, torch.Tensor):
            y_prob = y_prob.cpu().detach().numpy()
    elif Tasks.REQUIRES_LABEL(config['task']):
        # Deferred softmax: one vectorized pass on CPU instead of per-batch GPU softmax
        e_x = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        y_prob = e_x / e_x.sum(axis=-1, keepdims=True)
    else:
        y_prob = np.array([])

    if _has_pred:
        if isinstance(y_pred, torch.Tensor):
            y_pred = y_pred.cpu().detach().numpy()
    elif Tasks.REQUIRES_LABEL(config['task']):
        y_pred = logits.argmax(axis=-1)
    else:
        y_pred = np.array([])

    m_info = {
        'output_shape': config['output_shape'],
        'averaging_type': 'macro',
        'label_names': config.get('label_names'),
        'config_folder': config['config_folder'],
    }
    metric_values = {}
    for metric_name in config['metrics']:
        m_val = METRIC_MAP[metric_name](logits.squeeze(), y_prob.squeeze(), y_pred.squeeze(), y_true.squeeze(), m_info=m_info)
        if m_val is not None:
            metric_values[metric_name] = m_val

    return metric_values


def display_metrics(metrics_dict):
    from tabulate import tabulate

    formatted_data = []
    headers = []
    for m_name, m_val in metrics_dict.items():
        headers.append(m_name)
        formatted_data.append(m_val)

    table_str = tabulate([formatted_data], headers=headers, tablefmt="plain")
    print(f"\n{table_str}")


_FIXED_PREFIX_ORDER = [
    'Config Id', 'Experiment Name', 'Trial Numbers', 'random_seed',
    'Dataset', 'Model', 'Epoch',
]


def process_multiple_metrics(metrics_dict, headers_list, print_csv=False, do_print=False):
    from tabulate import tabulate
    import pandas as pd

    # --- Identify mean/std pairs ---
    mean_headers = {h[:-5]: h for h in headers_list if h.endswith(' Mean')}  # base -> full
    std_headers = {h[:-5]: h for h in headers_list if h.endswith(' Std.')}   # base -> full
    non_metric = [h for h in headers_list if not h.endswith(' Mean') and not h.endswith(' Std.')]

    # --- Fixed prefix columns (in order, only those present) ---
    prefix_cols = [h for h in _FIXED_PREFIX_ORDER if h in non_metric]
    extra_non_metric = [h for h in non_metric if h not in _FIXED_PREFIX_ORDER]

    # --- Metric ordering: loss first, then alphabetical ---
    metric_bases = sorted(mean_headers.keys())
    if 'loss' in metric_bases:
        metric_bases = ['loss'] + [m for m in metric_bases if m != 'loss']

    # --- Build display (combined mean +- std) ---
    display_headers = prefix_cols + extra_non_metric + metric_bases
    display_data = []
    for row_dict in metrics_dict:
        row = []
        for h in prefix_cols + extra_non_metric:
            row.append(row_dict.get(h, ''))
        for m in metric_bases:
            mean_val = row_dict.get(mean_headers[m], '')
            std_val = row_dict.get(std_headers.get(m, ''), '')
            if isinstance(mean_val, (int, float)) and isinstance(std_val, (int, float)):
                row.append(f"{mean_val:.6f} +- {std_val:.6f}")
            else:
                row.append(f"{mean_val} +- {std_val}")
        display_data.append(row)

    if do_print:
        print("\n\n" + "=" * 80)
        print("(format: mean +- std)")
        table_str = tabulate(display_data, headers=display_headers, tablefmt="plain")
        print(f"\n{table_str}")
        if print_csv:
            print("-" * 80)
            print(",".join(display_headers))
            for row in display_data:
                print(",".join([str(x) for x in row]))
        print("=" * 80)

    # --- DataFrame keeps separate numeric columns (for .to_csv file saves) ---
    df_headers = prefix_cols + extra_non_metric
    for m in metric_bases:
        df_headers.append(mean_headers[m])
        if m in std_headers:
            df_headers.append(std_headers[m])

    df_data = []
    for row_dict in metrics_dict:
        df_data.append([row_dict.get(h, '') for h in df_headers])
    return pd.DataFrame(df_data, columns=df_headers)


def flatten_metrics_dict(all_experiment_results, summarize_trials, sub_training_results=False):
    constant_headers = ['Experiment Name', 'Trial Number', 'Dataset', 'Model', "Epoch", "random_seed", "Config Id"]
    flat_dict_records = []
    headers_set = []
    for expname, exp_results_results in all_experiment_results.items():
        if summarize_trials:
            trial_records = []
            trial_headers = []
            for config_label, config_data in exp_results_results.items():
                for trialnum, trialdata in config_data.items():
                    new_trial_data = {}
                    new_trial_data['Config Id'] = config_label
                    new_trial_data['Experiment Name'] = expname
                    new_trial_data['Trial Number'] = trialnum
                    if sub_training_results:
                        alternates = {k:v for k,v in trialdata.items() if k != 'training_results'}
                        new_trial_data.update(alternates)
                        new_trial_data.update(trialdata['training_results'])
                    else:
                        new_trial_data.update(trialdata)
                    trial_records.append(new_trial_data)
                    trial_headers = list(new_trial_data.keys())

                combined_trial_record = {}
                for k in trial_headers:
                    if k in constant_headers:
                        if k == 'Trial Number':
                            combined_trial_record['Trial Numbers'] = f"{min([tr[k] for tr in trial_records])} - {max([tr[k] for tr in trial_records])}"
                            if 'Trial Numbers' not in headers_set:
                                headers_set.append('Trial Numbers')
                        else:
                            combined_trial_record[k] = trial_records[-1][k]
                            if k not in headers_set:
                                headers_set.append(k)
                    else:
                        only_this_metrics = [tr[k] for tr in trial_records]
                        mean = np.mean(only_this_metrics)
                        std = np.std(only_this_metrics)

                        std_header = f"{k} Std."
                        mean_header = f"{k} Mean"
                        combined_trial_record[mean_header] = mean
                        combined_trial_record[std_header] = std

                        if mean_header not in headers_set:
                            headers_set.append(mean_header)
                        if std_header not in headers_set:
                            headers_set.append(std_header)
                flat_dict_records.append(combined_trial_record)
        else:
            for trialnum, trialdata in exp_results_results['trial_results'].items():
                new_trial_data = {}
                new_trial_data['Experiment Name'] = expname
                new_trial_data['Trial Number'] = trialnum
                new_trial_data.update(trialdata)
                flat_dict_records.append(new_trial_data)

                for k in new_trial_data.keys():
                    if k not in headers_set:
                        headers_set.append(k)

    sorted_dicts = []
    for m_dict in flat_dict_records:
        for k in headers_set:
            if k not in m_dict:
                m_dict[k] = np.nan
        initial_sorted = [x for x in m_dict.keys() if x in constant_headers]
        sorted_keys = initial_sorted + sorted([q for q in m_dict.keys() if q not in constant_headers])
        sorted_dicts.append({s_k: m_dict[s_k] for s_k in sorted_keys})

    return sorted_dicts, headers_set
