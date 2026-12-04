import csv
import os
from collections import defaultdict
from itertools import combinations

import numpy as np
from tqdm import tqdm

from analysis._shared import (
    COUNTERFACTUAL_METHODS, RULE_METHODS, MASTER_INSTANCES,
    get_method_type as _get_method_type, build_flat_lookup, summarize_values,
)
from analysis.similarity_metrics import (
    complexity_spectral_entropy, SIMILARITY_FNS,
    to_comparison_vector,
)


# ---------------------------------------------------------------------------
# Helpers: comparison arrays, prediction indexing
# ---------------------------------------------------------------------------

def _get_comparison_array(method_data, method_name, run_id):
    if method_name in COUNTERFACTUAL_METHODS or method_name in RULE_METHODS:
        masks = method_data.get('masks', {})
        if run_id in masks:
            return masks[run_id]
    return method_data['runs'].get(run_id)


def _resolve_col(label, timepoint):
    if timepoint is not None:
        return timepoint
    if label is not None:
        return label
    return -1


def _get_bb_pred(blackbox_preds, loc, label=None, timepoint=None):
    if blackbox_preds.ndim == 2:
        return int(blackbox_preds[loc, _resolve_col(label, timepoint)])
    return int(blackbox_preds[loc])


def _get_bb_preds_masked(blackbox_preds, mask, label=None, timepoint=None):
    if blackbox_preds.ndim == 2:
        return blackbox_preds[mask, _resolve_col(label, timepoint)].astype(int)
    return blackbox_preds[mask].astype(int)


def _get_raw_pred(raw_preds, loc, label=None, timepoint=None):
    if raw_preds.ndim == 2:
        return float(raw_preds[loc, _resolve_col(label, timepoint)])
    return float(raw_preds[loc])


def _get_raw_preds_masked(raw_preds, mask, label=None, timepoint=None):
    if raw_preds.ndim == 2:
        return raw_preds[mask, _resolve_col(label, timepoint)]
    return raw_preds[mask]


# ---------------------------------------------------------------------------
# LIME surrogate fidelity
# ---------------------------------------------------------------------------

def _reconstruct_lime_surrogate(raw, n_flat_features, is_regression=False):
    model_coefs = raw.get('model_coefs')
    model_intercept = raw.get('model_intercept')
    if model_coefs is None or model_intercept is None:
        return None
    label_key = '1'
    if label_key not in model_coefs or label_key not in model_intercept:
        return None
    coefs = np.zeros(n_flat_features, dtype=np.float64)
    for feat_id, coef in model_coefs[label_key]:
        idx = int(feat_id)
        if idx < n_flat_features:
            coefs[idx] = coef
    intercept = float(model_intercept[label_key])
    if not is_regression and raw.get('model_mode') == 'regression':
        coefs = -coefs
        intercept = 1.0 - intercept
    return coefs, intercept


def _collect_lime_surrogates(instances, n_flat_features, method_key='LIME',
                              blackbox_preds=None, n_test=None,
                              is_regression=False):
    """Returns list of (explained_flat, coefs, intercept, label, timepoint, loc, explained_class)."""
    surrogates = []
    for inst_data in instances.values():
        mdata = inst_data['methods'].get(method_key)
        if mdata is None:
            continue
        loc = inst_data.get('loc')
        if n_test is not None and (loc is None or loc >= n_test):
            continue
        run_meta = mdata.get('run_meta', {})
        rmeta = run_meta.get(0) or run_meta.get('0')
        if rmeta is None:
            continue
        raw = rmeta.get('raw')
        if not isinstance(raw, dict):
            continue
        result = _reconstruct_lime_surrogate(raw, n_flat_features, is_regression=is_regression)
        if result is None:
            continue
        coefs, intercept = result
        run0_arr = mdata.get('runs', {}).get(0)
        if run0_arr is None:
            continue
        explained_flat = run0_arr.squeeze().reshape(-1)
        if explained_flat.shape[0] != n_flat_features:
            continue
        inst_label = inst_data.get('label')
        inst_tp = inst_data.get('timepoint')
        explained_class = None
        if blackbox_preds is not None and loc is not None:
            explained_class = int(_get_bb_pred(blackbox_preds, loc,
                                               label=inst_label, timepoint=inst_tp))
        surrogates.append((explained_flat, coefs, intercept,
                           inst_label, inst_tp, loc, explained_class))
    return surrogates


def _surrogate_distance(train_x, test_x_loc, timepoint, exp_type):
    """Euclidean distance from each training instance to test_x_loc,
    using only the model-relevant timepoint window.

    seqreg: fixed 31-timepoint window (t-30 to t), zero-filled when t < 30.
    seqlbl: all timepoints 0 through t.
    Others: full sequence.
    """
    n_features = train_x.shape[2]

    if timepoint is None:
        # Non-sequence: full instance
        train_flat = train_x.reshape(len(train_x), -1)
        test_flat = test_x_loc.reshape(1, -1)
        return np.linalg.norm(train_flat - test_flat, axis=1)

    if exp_type == 'seqreg':
        # XGBoost window: t-30 to t, normalized by sqrt(n_dims)
        # so surrogates near t=0 (fewer real values) are comparable to t=100
        t_end = timepoint + 1
        t_start = max(0, timepoint - 30)
        train_window = train_x[:, t_start:t_end, :].reshape(len(train_x), -1)
        test_window = test_x_loc[t_start:t_end, :].reshape(1, -1)
        n_dims = train_window.shape[1]
        return np.linalg.norm(train_window - test_window, axis=1) / np.sqrt(n_dims)

    if exp_type == 'seqlbl':
        # GRU: all timepoints 0 through t, normalized by sqrt(n_dims)
        # so distances are comparable across surrogates with different timepoints
        train_window = train_x[:, :timepoint + 1, :].reshape(len(train_x), -1)
        test_window = test_x_loc[:timepoint + 1, :].reshape(1, -1)
        n_dims = train_window.shape[1]
        return np.linalg.norm(train_window - test_window, axis=1) / np.sqrt(n_dims)

    # Default: full sequence
    train_flat = train_x.reshape(len(train_x), -1)
    test_flat = test_x_loc.reshape(1, -1)
    return np.linalg.norm(train_flat - test_flat, axis=1)


def _prepare_lime_surrogates(instances, train_x, bb_train, test_x, exp_type,
                              method_key='LIME', is_regression=False):
    """Shared setup: collect surrogates and compute per-surrogate distances.

    Returns (surrogates, train_flat, dists_per_surrogate) where
    dists_per_surrogate[s_idx] is shape (n_train,).
    Returns (None, None, None) if no surrogates found.
    """
    n_train = len(train_x)
    train_flat = train_x.reshape(n_train, -1)
    n_flat = train_flat.shape[1]
    n_test = len(test_x)

    surrogates = _collect_lime_surrogates(
        instances, n_flat, method_key=method_key,
        blackbox_preds=bb_train, n_test=n_test,
        is_regression=is_regression)
    if not surrogates:
        return None, None, None

    # Per-surrogate distances: timepoint-aware
    dists_per_surrogate = []
    for s in surrogates:
        dists_per_surrogate.append(
            _surrogate_distance(train_x, test_x[s[5]], s[4], exp_type))

    return surrogates, train_flat, dists_per_surrogate


def _eval_surrogate_on_mask(coefs, intercept, train_flat, bb_preds, mask,
                             label, timepoint, mode, regression_tol=0.1,
                             surrogate_threshold=0.5):
    """Precision of one surrogate on masked training instances.

    surrogate_threshold: value to threshold surrogate output for classification.
    For true classification tasks this is 0.5 (probability space).
    For regression tasks discretized at median, this is the median value.
    """
    subset = train_flat[mask]
    surrogate_raw = subset @ coefs + intercept
    bb = _get_bb_preds_masked(bb_preds, mask, label=label, timepoint=timepoint)
    if mode == 'classification':
        return float(((surrogate_raw > surrogate_threshold).astype(int) == bb.astype(int)).mean())
    else:
        rel_err = np.abs(surrogate_raw - bb) / (np.abs(bb) + 1e-8)
        return float((rel_err < regression_tol).mean())


def _compute_lime_fidelity(instances, train_x, bb_train, mode,
                            test_x, exp_type,
                            regression_tol=0.1, method_key='LIME',
                            raw_train_preds=None, surrogate_threshold=None):
    """LIME surrogate fidelity via Voronoi assignment.

    Distances: from training instances to the original test instance at
    test_x[loc] (timepoint-aware window).
    Evaluation: surrogate vs blackbox on training data.
    surrogate_threshold: for regression tasks, the median used to discretize.
                         For classification, None means use 0.5.
    """
    threshold = surrogate_threshold if surrogate_threshold is not None else 0.5

    surrogates, train_flat, dists_per_surrogate = _prepare_lime_surrogates(
        instances, train_x, bb_train, test_x, exp_type,
        method_key=method_key, is_regression=(raw_train_preds is not None))
    if surrogates is None:
        return None

    n_train = len(train_flat)

    # Voronoi assignment: each training instance -> nearest surrogate
    dist_matrix = np.column_stack(dists_per_surrogate)  # (n_train, n_surrogates)
    assignments = dist_matrix.argmin(axis=1)

    pred_var = None
    if raw_train_preds is not None:
        pred_var = float(np.var(raw_train_preds))
        if pred_var < 1e-12:
            pred_var = None

    precision_values = []
    coverage_values = []
    pred_distance_values = []

    for s_idx, s in enumerate(surrogates):
        mask = (assignments == s_idx)
        n_assigned = int(mask.sum())
        coverage_values.append(n_assigned / n_train)

        if n_assigned == 0:
            precision_values.append(0.0)
            continue

        coefs, intercept, s_label, s_tp, loc = s[1], s[2], s[3], s[4], s[5]
        precision = _eval_surrogate_on_mask(
            coefs, intercept, train_flat, bb_train, mask,
            s_label, s_tp, mode, regression_tol,
            surrogate_threshold=threshold)
        precision_values.append(precision)

        if raw_train_preds is not None and pred_var is not None:
            # Pred-distance: MSE(surrogate, blackbox) / σ² (prediction variance) on
            # covered instances, per the paper's variance normalization.
            surrogate_raw = train_flat[mask] @ coefs + intercept
            bb_raw = _get_raw_preds_masked(raw_train_preds, mask,
                                            label=s_label, timepoint=s_tp)
            mse = float(np.mean((surrogate_raw - bb_raw) ** 2))
            pred_distance_values.append(mse / pred_var)

    result = {}
    for vk, vals in [('precision', precision_values), ('coverage', coverage_values),
                      ('pred_distance', pred_distance_values)]:
        if vals:
            arr = np.array(vals)
            result[vk] = float(arr.mean())
            result[f'{vk}_std'] = float(arr.std())
            result[f'{vk}_values'] = vals
    return result if result else None


# ---------------------------------------------------------------------------
# Rule-based fidelity (Anchors, LORESA)
# ---------------------------------------------------------------------------

def _apply_op(values, op, threshold):
    if op == '<=':
        return values <= threshold
    elif op == '<':
        return values < threshold
    elif op == '>=':
        return values >= threshold
    elif op == '>':
        return values > threshold
    elif op == '==' or op == '=':
        return np.isclose(values, threshold, atol=1e-6)
    elif op == '!=':
        return ~np.isclose(values, threshold, atol=1e-6)
    return np.ones(len(values), dtype=bool)


def _evaluate_rule_premises(raw, flat_lookup, data_flat):
    n = len(data_flat)
    fires = np.ones(n, dtype=bool)
    valid_premises = 0
    for premise in raw:
        if not isinstance(premise, dict):
            continue
        attr = premise.get('attr')
        val = premise.get('val')
        op = premise.get('op')
        if attr is None or val is None or op is None:
            continue
        col_idx = flat_lookup.get(attr)
        if col_idx is None:
            continue
        try:
            threshold = float(val)
        except (ValueError, TypeError):
            continue
        fires &= _apply_op(data_flat[:, col_idx], op, threshold)
        valid_premises += 1
    return fires if valid_premises > 0 else None


def _parse_anchor_rules(explanation_strings):
    import re
    _NUM = r'([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)'
    _RANGE = re.compile(r'^' + _NUM + r'\s*<\s*(.+?)\s*<=\s*' + _NUM + r'$')
    _LEQ = re.compile(r'^(.+?)\s*<=\s*' + _NUM + r'$')
    _GT = re.compile(r'^(.+?)\s*>\s*' + _NUM + r'$')
    _EQ = re.compile(r'^(.+?)\s*=\s*' + _NUM + r'$')

    premises = []
    for rule_str in explanation_strings:
        rule_str = rule_str.strip()
        m = _RANGE.match(rule_str)
        if m:
            lower, attr, upper = m.group(1), m.group(2).strip(), m.group(3)
            premises.append({'attr': attr, 'op': '>', 'val': lower})
            premises.append({'attr': attr, 'op': '<=', 'val': upper})
            continue
        m = _LEQ.match(rule_str)
        if m:
            premises.append({'attr': m.group(1).strip(), 'op': '<=', 'val': m.group(2)})
            continue
        m = _GT.match(rule_str)
        if m:
            premises.append({'attr': m.group(1).strip(), 'op': '>', 'val': m.group(2)})
            continue
        m = _EQ.match(rule_str)
        if m:
            premises.append({'attr': m.group(1).strip(), 'op': '=', 'val': m.group(2)})
            continue
    return premises


def _extract_premises(raw, method_name):
    if method_name == 'Anchors':
        if not isinstance(raw, dict):
            return None
        explanation = raw.get('explanation')
        if not isinstance(explanation, list) or not explanation:
            return None
        premises = _parse_anchor_rules(explanation)
        return premises if premises else None
    if method_name == 'LORESA':
        if not isinstance(raw, list) or not raw:
            return None
        return raw
    return None


def _compute_rule_fidelity_core(instances, test_x, blackbox_preds, feature_names,
                                method_names, group_fn, train_x=None,
                                blackbox_train_preds=None, raw_test_preds=None,
                                raw_train_preds=None):
    """Rule fidelity. group_fn(raw, explained_class) -> group_key."""
    n_test = len(test_x)
    n_timepoints = test_x.shape[1]
    n_features = test_x.shape[2]

    eval_x = train_x if train_x is not None else test_x
    eval_preds = blackbox_train_preds if blackbox_train_preds is not None else blackbox_preds
    n_eval = len(eval_x)
    eval_flat = eval_x.reshape(n_eval, -1)

    flat_lookup = build_flat_lookup(n_timepoints, n_features, feature_names)

    coverage_preds = raw_train_preds if (raw_train_preds is not None and train_x is not None) else raw_test_preds
    pred_var = None
    if coverage_preds is not None:
        pred_var = float(np.var(coverage_preds))
        if pred_var < 1e-12:
            pred_var = None

    if isinstance(method_names, str):
        method_names = [method_names]

    grouped = {}

    for inst_data in instances.values():
        loc = inst_data.get('loc')
        if loc is None or loc >= n_test:
            continue
        inst_label = inst_data.get('label')
        inst_tp = inst_data.get('timepoint')
        explained_class = int(_get_bb_pred(blackbox_preds, loc,
                                           label=inst_label, timepoint=inst_tp))

        for method_name in method_names:
            mdata = inst_data['methods'].get(method_name)
            if mdata is None:
                continue
            run_meta = mdata.get('run_meta', {})
            for _, rmeta in run_meta.items():
                raw = rmeta.get('raw')
                premises = _extract_premises(raw, method_name)
                if premises is None:
                    continue

                gkey = group_fn(raw, explained_class)
                entry = grouped.setdefault(gkey, {
                    'precision_values': [], 'coverage_values': [],
                    'pred_distance_values': [], 'n_instances': 0})
                entry['n_instances'] += 1

                fires = _evaluate_rule_premises(premises, flat_lookup, eval_flat)
                if fires is None:
                    continue

                n_fires = int(fires.sum())
                entry['coverage_values'].append(n_fires / n_eval)

                if n_fires > 0:
                    bb_on_fired = _get_bb_preds_masked(
                        eval_preds, fires, label=inst_label, timepoint=inst_tp)
                    precision = float((bb_on_fired == explained_class).mean())
                    entry['precision_values'].append(precision)

                    if coverage_preds is not None and raw_test_preds is not None and pred_var is not None:
                        explained_pred = _get_raw_pred(raw_test_preds, loc,
                                                       label=inst_label, timepoint=inst_tp)
                        fired_preds = _get_raw_preds_masked(coverage_preds, fires,
                                                             label=inst_label, timepoint=inst_tp)
                        mse_v = float(np.mean((fired_preds - explained_pred) ** 2))
                        entry['pred_distance_values'].append(mse_v / pred_var)

    return grouped if grouped else None


def _summarize_fidelity_group(entry):
    result = {}
    for vk in ('precision', 'coverage', 'pred_distance'):
        vals = entry.get(f'{vk}_values', [])
        if vals:
            arr = np.array(vals)
            result[vk] = float(arr.mean())
            result[f'{vk}_std'] = float(arr.std())
            result[f'{vk}_values'] = vals
    return result


# ---------------------------------------------------------------------------
# Anchors outcome classification
# ---------------------------------------------------------------------------

def _classify_anchors_outcome(raw, threshold=0.95):
    if not isinstance(raw, dict):
        return 'Failed'
    if raw.get('budget_exhausted', False):
        return 'Failed'
    explanation = raw.get('explanation', [])
    if not explanation:
        return 'Failed'
    precision = raw.get('precision', [])
    if not precision or precision[-1] < threshold:
        return 'Failed'
    return 'Converged'


# ---------------------------------------------------------------------------
# Validity
# ---------------------------------------------------------------------------

def _compute_validity_for_dataset(instances, all_methods, anchors_threshold=0.95,
                                   master_keys=None):
    if master_keys is None:
        raise ValueError(
            'No master_keys provided. Add this dataset to MASTER_INSTANCES in _shared.py.')
    master_keys = master_keys & set(instances.keys())
    n_master = len(master_keys)

    method_expected = {}
    for method in all_methods:
        max_r = 0
        for ik in master_keys:
            md = instances[ik]['methods'].get(method)
            if md:
                max_r = max(max_r, len(md.get('runs', {})), md.get('n_runs', 0))
        method_expected[method] = max(max_r, 1)

    counts = {}
    for method in all_methods:
        exp_runs = method_expected[method]
        n_total = n_master * exp_runs
        n_success = n_failed = n_missing = 0
        n_inst_missing = n_inst_all_failed = 0

        for ik in master_keys:
            mdata = instances[ik]['methods'].get(method)
            if mdata is None:
                n_missing += exp_runs
                n_inst_missing += 1
                continue

            actual_runs = mdata.get('runs', {})
            inst_ok = 0

            if method == 'Anchors':
                run_meta = mdata.get('run_meta', {})
                seen = set()
                for rid, rm in run_meta.items():
                    if _classify_anchors_outcome(rm.get('raw'), anchors_threshold) == 'Converged':
                        n_success += 1; inst_ok += 1
                    else:
                        n_failed += 1
                    seen.add(rid)
                for rid in actual_runs:
                    if rid not in seen:
                        n_success += 1; inst_ok += 1; seen.add(rid)
                shortfall = exp_runs - len(seen)
            elif method in RULE_METHODS:
                # Non-Anchors rule methods (e.g. LORESA): a rule with zero
                # conditions is invalid (it carries no information). Judge from
                # the run's premises (available at load time) rather than the
                # rule mask, which is reconstructed only after validity runs.
                run_meta = mdata.get('run_meta', {})
                for rid in actual_runs:
                    rmeta = run_meta.get(rid)
                    if rmeta is None:
                        rmeta = run_meta.get(str(rid))
                    if isinstance(rmeta, dict) and 'raw' in rmeta:
                        if _extract_premises(rmeta.get('raw'), method) is not None:
                            n_success += 1; inst_ok += 1
                        else:
                            n_failed += 1  # empty rule (0 premises) -> invalid
                    else:
                        # No premise metadata: cannot judge emptiness, keep as success.
                        n_success += 1; inst_ok += 1
                shortfall = exp_runs - len(actual_runs)
            else:
                inst_ok = len(actual_runs)
                n_success += inst_ok
                shortfall = exp_runs - inst_ok

            if shortfall > 0:
                n_missing += shortfall
            if inst_ok == 0:
                n_inst_all_failed += 1

        counts[method] = {
            'n_total': n_total, 'n_success': n_success,
            'n_failed': n_failed, 'n_missing': n_missing,
            'n_total_instances': n_master,
            'n_inst_missing': n_inst_missing,
            'n_inst_all_failed': n_inst_all_failed,
            'failure_rate': (n_failed + n_missing) / n_total if n_total > 0 else 0.0,
            'success_rate': n_success / n_total if n_total > 0 else 0.0,
        }
    return counts


def compute_validity(all_data, anchors_threshold=0.95, method_sets=None):
    """Compute validity across all datasets using MASTER_INSTANCES."""
    results = {}
    for exp_type, instances in all_data.items():
        master_keys = MASTER_INSTANCES.get(exp_type)
        data_methods = set()
        for inst in instances.values():
            data_methods.update(inst['methods'].keys())

        validity = _compute_validity_for_dataset(
            instances, data_methods, anchors_threshold, master_keys=master_keys)

        if method_sets and exp_type in method_sets:
            n_master = len(master_keys & set(instances.keys())) if master_keys else len(instances)
            for method in method_sets[exp_type] - data_methods:
                validity[method] = {
                    'n_total': n_master, 'n_success': 0,
                    'n_failed': 0, 'n_missing': n_master,
                    'n_total_instances': n_master,
                    'n_inst_missing': n_master,
                    'n_inst_all_failed': 0,
                    'failure_rate': 1.0,
                    'success_rate': 0.0,
                }
        results[exp_type] = validity
    return results


# ---------------------------------------------------------------------------
# Unchanged-feature counts for counterfactual / rule-based explanations
# ---------------------------------------------------------------------------

_CHANGE_TOL = 1e-6


def compute_unchanged_feature_counts(all_data, threshold_pct=100.0):
    """How many features each CF/rule-based explanation leaves untouched.

    A feature counts as changed by :func:`analysis.load_explanations.changed_features`
    — the same test ``filter_all_change_counterfactuals`` uses — i.e. more than
    *threshold_pct* of that feature's timepoints were modified by the counterfactual
    or constrained by the rule.  ``n_unchanged = n_features - n_changed``, so a run
    with ``n_unchanged == 1`` changed "all but 1" feature, and ``n_unchanged == 0``
    is exactly the run that filter would call all-change.

    Must be called on unfiltered data (before ``--successes_only`` and
    ``--all_change_percent``), since those filters remove exactly the degenerate
    explanations this is meant to count.  Requires ``reconstruct_rule_masks``
    and ``recompute_counterfactual_masks`` to have run first so every mask is at
    feature-timepoint level.

    Call this after :func:`filter_failed_explanations` so failed generations are
    already gone, but BEFORE ``filter_all_change_counterfactuals`` — the all-change
    runs are what we are counting, so they must still be present.

    Returns {exp_type: {method: {'n_features': int, 'n_instances': int,
                                 'unchanged': [int, ...]}}} with one entry in
    ``unchanged`` per explanation run.
    """
    from analysis.load_explanations import changed_features
    target_methods = COUNTERFACTUAL_METHODS | RULE_METHODS
    results = {}
    missing_masks = {}
    feature_mismatch = {}

    for exp_type, instances in all_data.items():
        per_method = {}
        for inst_data in instances.values():
            for method_name, mdata in inst_data['methods'].items():
                if method_name not in target_methods:
                    continue
                masks = mdata.get('masks') or {}
                runs = mdata.get('runs') or {}
                entry = per_method.setdefault(
                    method_name, {'n_features': None, 'n_instances': 0,
                                  'unchanged': []})
                entry['n_instances'] += 1

                for run_id in sorted(set(masks) | set(runs)):
                    # Prefer the explicit mask; for rule methods the run array
                    # IS the mask, but a counterfactual run array holds values,
                    # not a mask, so it must never stand in for one.
                    arr = masks.get(run_id)
                    if arr is None:
                        if method_name in COUNTERFACTUAL_METHODS:
                            key = (exp_type, method_name)
                            missing_masks[key] = missing_masks.get(key, 0) + 1
                            continue
                        arr = runs.get(run_id)
                    if arr is None or arr.ndim < 2:
                        key = (exp_type, method_name)
                        missing_masks[key] = missing_masks.get(key, 0) + 1
                        continue

                    n_features = arr.shape[-1]
                    if entry['n_features'] is None:
                        entry['n_features'] = n_features
                    elif entry['n_features'] != n_features:
                        feature_mismatch.setdefault((exp_type, method_name), set()).update(
                            (entry['n_features'], n_features))

                    if method_name in COUNTERFACTUAL_METHODS:
                        # Same test filter_all_change_counterfactuals applies, which
                        # is defined for counterfactuals only.
                        feat_changed = changed_features(arr, threshold_pct)
                        if feat_changed is None:
                            continue
                    else:
                        # A rule premise pins individual timepoints (0.5-2.4% of a
                        # feature's span), so the >threshold test can never fire for
                        # a rule. A feature is in the rule if it carries any premise,
                        # matching plot_features_changed_vs_complexity.
                        sq = arr.squeeze(0) if arr.ndim == 3 else arr
                        feat_changed = (np.abs(sq) > _CHANGE_TOL).any(axis=0)
                    entry['unchanged'].append(n_features - int(feat_changed.sum()))

        if per_method:
            results[exp_type] = per_method

    if feature_mismatch:
        detail = '; '.join(f'{et}/{m}: {sorted(v)}' for (et, m), v in sorted(feature_mismatch.items()))
        raise ValueError(f'Inconsistent feature counts across runs — {detail}')
    if missing_masks:
        detail = '; '.join(f'{et}/{m}: {n} runs' for (et, m), n in sorted(missing_masks.items()))
        raise ValueError(
            'Cannot count changed features: no usable feature-timepoint mask for '
            f'{detail}. Check that recompute_counterfactual_masks/reconstruct_rule_masks '
            'ran and that the explanation arrays match the dataset shape.')

    return results


def compute_explanation_totals(all_data):
    """Total generated explanation runs per task, over every method.

    Returns {exp_type: {'n_instances': int, 'n_runs': int,
                        'per_method': {method: n_runs}}}.  Counts run arrays, so
    one entry per generated explanation (seed repeats counted separately), and
    must be called on unfiltered data to match the CF/rule-based counts.
    """
    totals = {}
    for exp_type, instances in all_data.items():
        per_method = {}
        inst_keys = set()
        for inst_key, inst_data in instances.items():
            inst_keys.add(inst_key)
            for method_name, mdata in inst_data['methods'].items():
                runs = mdata.get('runs') or {}
                masks = mdata.get('masks') or {}
                per_method[method_name] = per_method.get(method_name, 0) + len(set(runs) | set(masks))
        totals[exp_type] = {
            'n_instances': len(inst_keys),
            'n_runs': sum(per_method.values()),
            'per_method': per_method,
        }
    return totals


def _totals_csv_rows(totals):
    """Per-task explanation totals as CSV rows (header first)."""
    from analysis.visualize_explanations import DATASET_DISPLAY, DATASET_ORDER

    known = [d for d in DATASET_ORDER if d in totals]
    order = known + sorted(d for d in totals if d not in DATASET_ORDER)

    out = [['dataset', 'n_instances', 'n_runs_all_methods', 'n_runs_cf',
            'n_runs_rb', 'n_runs_cf_rb', 'n_methods']]
    sums = [0, 0, 0, 0]
    for exp_type in order:
        t = totals[exp_type]
        pm = t['per_method']
        cf = sum(n for m, n in pm.items() if m in COUNTERFACTUAL_METHODS)
        rb = sum(n for m, n in pm.items() if m in RULE_METHODS)
        out.append([DATASET_DISPLAY.get(exp_type, exp_type), t['n_instances'],
                    t['n_runs'], cf, rb, cf + rb, len(pm)])
        sums[0] += t['n_instances']; sums[1] += t['n_runs']; sums[2] += cf; sums[3] += rb
    out.append(['TOTAL', sums[0], sums[1], sums[2], sums[3], sums[2] + sums[3], ''])
    return out


def _cf_rb_rows(counts):
    """Flatten compute_unchanged_feature_counts output into table rows.

    Each row is (dataset_label, group, method_label, n_features, n_instances,
    unchanged_list, changed_list).  ``changed`` is derived per method, before
    pooling, so a pooled row stays correct even if feature counts ever differ.
    """
    from analysis.visualize_explanations import (DATASET_DISPLAY, DATASET_ORDER,
                                                 METHOD_ORDER)

    def _sorted_ds(keys):
        known = [d for d in DATASET_ORDER if d in keys]
        return known + sorted(k for k in keys if k not in DATASET_ORDER)

    def _sorted_m(keys):
        known = [m for m in METHOD_ORDER if m in keys]
        return known + sorted(k for k in keys if k not in METHOD_ORDER)

    rows = []
    for exp_type in _sorted_ds(counts.keys()):
        per_method = counts[exp_type]
        ds_label = DATASET_DISPLAY.get(exp_type, exp_type)
        for group_name, group in (('CF', COUNTERFACTUAL_METHODS),
                                  ('RB', RULE_METHODS)):
            group_methods = [m for m in _sorted_m(per_method.keys()) if m in group]
            if not group_methods:
                continue
            for method in group_methods:
                e = per_method[method]
                changed = [e['n_features'] - u for u in e['unchanged']]
                rows.append((ds_label, group_name, method, e['n_features'],
                             e['n_instances'], e['unchanged'], changed))
            if len(group_methods) > 1:
                pooled_u, pooled_c = [], []
                for m in group_methods:
                    e = per_method[m]
                    pooled_u.extend(e['unchanged'])
                    pooled_c.extend(e['n_features'] - u for u in e['unchanged'])
                nf = {per_method[m]['n_features'] for m in group_methods}
                rows.append((ds_label, group_name, f'ALL {group_name}',
                             next(iter(nf)) if len(nf) == 1 else -1,
                             None, pooled_u, pooled_c))
    return rows


def _feature_count_csv_rows(rows, max_k, quantity):
    """(cumulative_rows, exact_rows) as CSV rows, header first.

    *quantity* is 'unchanged' or 'changed' and selects which per-run list of
    `rows` to tabulate.  Percentages are written as bare numbers so a spreadsheet
    reads them as numeric.
    """
    idx = 5 if quantity == 'unchanged' else 6
    ks = list(range(max_k + 1))

    lead_cols = ['dataset', 'type', 'method', 'n_features', 'n_instances', 'n_runs']
    cum = [list(lead_cols)]
    for k in ks:
        cum[0] += [f'le_{k}_n', f'le_{k}_pct']
    exact = [list(lead_cols)]
    exact[0] += [f'eq_{k}' for k in ks] + [f'gt_{max_k}']

    for row in rows:
        arr = np.asarray(row[idx], dtype=int)
        n = arr.size
        n_feat = row[3] if row[3] >= 0 else ''
        n_inst = row[4] if row[4] is not None else ''
        lead = [row[0], row[1], row[2], n_feat, n_inst, n]

        c_row = list(lead)
        for k in ks:
            if n == 0:
                c_row += ['', '']
            else:
                c = int((arr <= k).sum())
                c_row += [c, round(100.0 * c / n, 2)]
        cum.append(c_row)

        e_row = list(lead)
        e_row += [int((arr == k).sum()) for k in ks]
        e_row.append(int((arr > max_k).sum()))
        exact.append(e_row)

    return cum, exact


_CF_RB_PREAMBLE = [
    'COUNTERFACTUALS: a feature counts as changed when MORE THAN <threshold>% of that',
    'feature timepoints were modified - the same changed_features() test that',
    'filter_all_change_counterfactuals applies (it is defined for counterfactuals only).',
    'RULE METHODS: a feature counts as used if it carries any premise, matching',
    'plot_features_changed_vs_complexity. A premise pins individual timepoints (0.5-2.4%',
    'of a feature span), so the >threshold test can never fire for a rule.',
    'Failed generations are removed first by filter_failed_explanations; the all-change',
    'counterfactuals are NOT removed, since counting them is the point.',
    'Computed on UNFILTERED explanations, before --successes_only and --all_change_percent,',
    'so degenerate explanations that those filters would remove are still counted here.',
    'One entry per generated explanation run (seed repeats counted separately).',
]


def _write_csv(rows, output_path, filename, preamble=()):
    """Write CSV rows, with any preamble as leading '#' comment lines."""
    os.makedirs(output_path, exist_ok=True)
    out_file = os.path.join(output_path, filename)
    with open(out_file, 'w', newline='') as f:
        for line in preamble:
            f.write(f'# {line}\n')
        csv.writer(f).writerows(rows)
    return out_file


def _write_feature_count_csvs(counts, output_path, max_k, quantity, stem,
                              extra_preamble, totals=None, threshold_pct=100.0):
    """Write the totals / cumulative / exact CSVs for one quantity."""
    preamble = [l.replace('<threshold>', f'{threshold_pct:g}') for l in _CF_RB_PREAMBLE]
    preamble += list(extra_preamble)
    cum, exact = _feature_count_csv_rows(_cf_rb_rows(counts), max_k, quantity)
    written = []
    if totals:
        written.append(_write_csv(
            _totals_csv_rows(totals), output_path, 'cf_rb_explanation_totals.csv',
            preamble=['Total generated explanations per task, all methods, unfiltered.']))
    written.append(_write_csv(
        cum, output_path, f'{stem}_cumulative.csv',
        preamble=preamble + [f'Cumulative: runs with <= N {quantity} features. '
                             f'le_N_pct is a percentage of that row\'s n_runs.']))
    written.append(_write_csv(
        exact, output_path, f'{stem}_exact.csv',
        preamble=preamble + [f'Exact: run counts by number of {quantity} features; '
                             f'gt_{max_k} is everything above {max_k}.']))
    return written


def write_unchanged_feature_table(counts, output_path, max_unchanged=5,
                                  stem='cf_rb_unchanged_features', totals=None,
                                  threshold_pct=100.0):
    """Write the "changes all but N features" tables as CSV.

    N is the number of features the explanation left alone, so N = 0 is a
    counterfactual that changed every feature, or a rule that put a condition on
    every feature.  *totals*, from :func:`compute_explanation_totals`, also writes
    the per-task explanation totals.  Returns the list of files written.
    """
    return _write_feature_count_csvs(
        counts, output_path, max_unchanged, 'unchanged', stem,
        ['n_unchanged = n_features - n_changed: the number of features the explanation',
         'left alone. n_unchanged=0 means a counterfactual changed EVERY feature, or a',
         'rule put a condition on EVERY feature. Small N flags whole-input explanations.'],
        totals=totals, threshold_pct=threshold_pct)


def write_changed_feature_table(counts, output_path, max_changed=5,
                                stem='cf_rb_changed_features', totals=None,
                                threshold_pct=100.0):
    """Write the "changes exactly N features" tables as CSV.

    The complement of :func:`write_unchanged_feature_table`: this counts how many
    features each explanation actually touched, so small N means a surgical
    explanation.  Returns the list of files written.
    """
    return _write_feature_count_csvs(
        counts, output_path, max_changed, 'changed', stem,
        ['n_changed = number of distinct features touched; n_changed=0 means the',
         'explanation touched no feature at all.'],
        threshold_pct=threshold_pct)


# ---------------------------------------------------------------------------
# Filter failed explanations
# ---------------------------------------------------------------------------

def filter_failed_explanations(all_data, anchors_threshold=0.95):
    """Remove failed runs in-place. Returns {exp_type: {method: n_removed}}."""
    removed = {}
    for exp_type, instances in all_data.items():
        exp_removed = {}
        for inst_key, inst_data in list(instances.items()):
            for method_name in list(inst_data['methods'].keys()):
                mdata = inst_data['methods'][method_name]
                if method_name == 'Anchors':
                    run_meta = mdata.get('run_meta', {})
                    for run_id in list(run_meta.keys()):
                        if _classify_anchors_outcome(run_meta[run_id].get('raw'),
                                                      threshold=anchors_threshold) == 'Failed':
                            mdata['runs'].pop(run_id, None)
                            if 'masks' in mdata:
                                mdata['masks'].pop(run_id, None)
                            del run_meta[run_id]
                            exp_removed[method_name] = exp_removed.get(method_name, 0) + 1
                if not mdata.get('runs'):
                    del inst_data['methods'][method_name]
                    if method_name != 'Anchors':
                        exp_removed[method_name] = exp_removed.get(method_name, 0) + 1
            if not inst_data['methods']:
                del instances[inst_key]
        if exp_removed:
            removed[exp_type] = exp_removed
    return removed


# ---------------------------------------------------------------------------
def compute_rank_agreement(all_data, k_map=None, k=5, level='feature',
                            rank_metric='jaccard'):
    """Rank agreement on binarized vectors for ALL method pairs.

    Attribution methods: binarized by top-k absolute values.
    CF/rule methods: binary masks used as-is.

    k_map: {exp_type: int} per-dataset top-k values. Falls back to k if not in map.
    rank_metric: 'jaccard' (|A&B|/|AuB|) or 'overlap' (|A&B|/min(|A|,|B|)).
    """
    from analysis.similarity_metrics import binarize_top_k, RANK_METRIC_FNS
    sim_fn = RANK_METRIC_FNS[rank_metric]
    if k_map is None:
        k_map = {}

    rank_agreement_out = {}
    rank_stability_out = {}

    for exp_type, instances in all_data.items():
        k_val = k_map.get(exp_type, k)
        all_methods = set()
        rank_vectors = {}

        for inst_key, inst_data in instances.items():
            for method, mdata in inst_data['methods'].items():
                all_methods.add(method)
                mtype = _get_method_type(method)
                for run_id in mdata['runs']:
                    arr = _get_comparison_array(mdata, method, run_id)
                    if arr is not None:
                        is_bin = mtype in ('cf', 'rb')
                        vec = to_comparison_vector(arr, level, is_binary=is_bin)
                        if mtype == 'at':
                            vec = binarize_top_k(vec, k_val)
                        rank_vectors[(inst_key, method, run_id)] = vec

        method_list = sorted(all_methods)

        # Rank stability: pairwise jaccard within same method
        stab = {}
        for method in method_list:
            inst_sims = []
            for inst_key, inst_data in instances.items():
                mdata = inst_data['methods'].get(method)
                if mdata is None:
                    continue
                run_ids = sorted(mdata['runs'].keys())
                if len(run_ids) < 2:
                    continue
                pair_sims = []
                for r1, r2 in combinations(run_ids, 2):
                    v1 = rank_vectors.get((inst_key, method, r1))
                    v2 = rank_vectors.get((inst_key, method, r2))
                    if v1 is not None and v2 is not None:
                        pair_sims.append(sim_fn(v1, v2))
                if pair_sims:
                    inst_sims.append(float(np.mean(pair_sims)))
            stab[method] = summarize_values(inst_sims) if inst_sims else {
                'mean': np.nan, 'std': np.nan, 'values': []}
        rank_stability_out[exp_type] = stab

        # Rank agreement: pairwise jaccard across all method pairs
        agr = {}
        for m1, m2 in combinations(method_list, 2):
            inst_sims = []
            for inst_key, inst_data in instances.items():
                methods = inst_data['methods']
                if m1 not in methods or m2 not in methods:
                    continue
                cross = []
                for u in methods[m1]['runs']:
                    for v in methods[m2]['runs']:
                        v1 = rank_vectors.get((inst_key, m1, u))
                        v2 = rank_vectors.get((inst_key, m2, v))
                        if v1 is not None and v2 is not None:
                            cross.append(sim_fn(v1, v2))
                if cross:
                    inst_sims.append(float(np.mean(cross)))
            if inst_sims:
                arr = np.array(inst_sims)
                agr[(m1, m2)] = {
                    'mean': float(arr.mean()), 'std': float(arr.std()),
                    'metric': f'rank_{rank_metric}_top{k_val}', 'values': inst_sims}
        rank_agreement_out[exp_type] = agr

    return rank_agreement_out, rank_stability_out


# compute_all_metrics — single entry point for all metrics
# ---------------------------------------------------------------------------

def compute_all_metrics(all_data, level='feature', test_data_map=None,
                        train_data_map=None, blackbox_preds_map=None,
                        blackbox_train_preds_map=None,
                        mode_map=None, regression_tol=0.1,
                        feature_names_map=None, forward_pass_map=None,
                        similarity='cosine',
                        raw_test_preds_map=None, raw_train_preds_map=None,
                        regression_threshold_map=None,
                        lime_pr_rc=False):
    """Compute all metrics in one pass per dataset.

    Returns dict with keys: stability, agreement, complexity, runtime,
    validity, fidelity, pr_rc.
    """
    sim_fn = SIMILARITY_FNS[similarity]

    stability_out, agreement_out, complexity_out = {}, {}, {}
    runtime_out, validity_out, fidelity_out = {}, {}, {}
    pr_rc_out = {}

    for exp_type, instances in all_data.items():
        # === Single pass: vectors, complexity, runtime ===
        all_methods = set()
        vectors = {}
        complexity_per_inst = defaultdict(list)
        runtime_per_inst = defaultdict(list)

        for inst_key, inst_data in instances.items():
            for method, mdata in inst_data['methods'].items():
                all_methods.add(method)
                run_complexities = []
                is_binary = method in COUNTERFACTUAL_METHODS or method in RULE_METHODS
                for run_id in mdata['runs']:
                    arr = _get_comparison_array(mdata, method, run_id)
                    if arr is not None:
                        vectors[(inst_key, method, run_id)] = to_comparison_vector(
                            arr, level, is_binary=is_binary)
                        run_complexities.append(complexity_spectral_entropy(
                            arr, level=level, is_binary=is_binary))
                if run_complexities:
                    complexity_per_inst[method].append(float(np.mean(run_complexities)))

                run_meta = mdata.get('run_meta', {})
                if run_meta:
                    seed_rts = [float(rm['runtime_s']) for rm in run_meta.values()
                                if rm.get('runtime_s') is not None]
                    if seed_rts:
                        runtime_per_inst[method].append(float(np.mean(seed_rts)))
                elif mdata.get('runtime_s') is not None:
                    runtime_per_inst[method].append(float(mdata['runtime_s']))

        method_list = sorted(all_methods)

        # === Stability ===
        stab = {}
        for method in tqdm(method_list, desc=f'Stability [{exp_type}]'):
            inst_sims = []
            for inst_key, inst_data in instances.items():
                mdata = inst_data['methods'].get(method)
                if mdata is None:
                    continue
                run_ids = sorted(mdata['runs'].keys())
                if len(run_ids) < 2:
                    continue
                pair_sims = []
                for r1, r2 in combinations(run_ids, 2):
                    v1, v2 = vectors.get((inst_key, method, r1)), vectors.get((inst_key, method, r2))
                    if v1 is not None and v2 is not None:
                        pair_sims.append(sim_fn(v1, v2))
                if pair_sims:
                    inst_sims.append(float(np.mean(pair_sims)))
            stab[method] = summarize_values(inst_sims) if inst_sims else {'mean': np.nan, 'std': np.nan, 'values': []}
        stability_out[exp_type] = stab

        # === Agreement ===
        agr = {}
        for m1, m2 in tqdm(list(combinations(method_list, 2)), desc=f'Agreement [{exp_type}]'):
            inst_sims = []
            for inst_key, inst_data in instances.items():
                methods = inst_data['methods']
                if m1 not in methods or m2 not in methods:
                    continue
                cross = []
                for u in methods[m1]['runs']:
                    for v in methods[m2]['runs']:
                        v1, v2 = vectors.get((inst_key, m1, u)), vectors.get((inst_key, m2, v))
                        if v1 is not None and v2 is not None:
                            cross.append(sim_fn(v1, v2))
                if cross:
                    inst_sims.append(float(np.mean(cross)))
            if inst_sims:
                arr = np.array(inst_sims)
                agr[(m1, m2)] = {'mean': float(arr.mean()), 'std': float(arr.std()),
                                 'metric': similarity, 'values': inst_sims}
        agreement_out[exp_type] = agr

        # === Complexity ===
        comp = {}
        for method in method_list:
            vals = complexity_per_inst.get(method, [])
            comp[method] = summarize_values(vals) if vals else {'mean': np.nan, 'std': np.nan, 'values': []}
        complexity_out[exp_type] = comp

        # === Runtime ===
        fp_time = (forward_pass_map or {}).get(exp_type)
        rt = {}
        for method in method_list:
            rts = runtime_per_inst.get(method, [])
            if fp_time and fp_time > 0:
                rts = [v / fp_time for v in rts]
            if rts:
                arr = np.array(rts)
                rt[method] = {'mean': float(arr.mean()), 'std': float(arr.std()),
                              'n': len(rts), 'values': rts}
        runtime_out[exp_type] = rt

        # === Validity ===
        validity_out[exp_type] = _compute_validity_for_dataset(
            instances, all_methods,
            master_keys=MASTER_INSTANCES.get(exp_type))

        # === Fidelity (all variants in one block per dataset) ===
        train_x = (train_data_map or {}).get(exp_type)
        bb_train = (blackbox_train_preds_map or {}).get(exp_type)
        test_x = (test_data_map or {}).get(exp_type)
        bb_test = (blackbox_preds_map or {}).get(exp_type)
        mode = (mode_map or {}).get(exp_type, 'classification')
        feature_names = (feature_names_map or {}).get(exp_type)
        raw_train = (raw_train_preds_map or {}).get(exp_type)
        raw_test = (raw_test_preds_map or {}).get(exp_type)
        reg_threshold = (regression_threshold_map or {}).get(exp_type)

        fidelity = {}

        # LIME Voronoi fidelity
        if train_x is not None and bb_train is not None and test_x is not None and mode_map and exp_type in mode_map:
            for lime_key in ('LIME', 'LIMEL1'):
                result = _compute_lime_fidelity(
                    instances, train_x, bb_train, mode, test_x, exp_type,
                    regression_tol=regression_tol, method_key=lime_key,
                    raw_train_preds=raw_train,
                    surrogate_threshold=reg_threshold)
                if result:
                    fidelity[lime_key] = result

        # Rule fidelity
        if test_x is not None and bb_test is not None and feature_names is not None:
            rule_kwargs = dict(train_x=train_x, blackbox_train_preds=bb_train,
                               raw_test_preds=raw_test, raw_train_preds=raw_train)

            for rule_method in ('LORESA', 'Anchors'):
                grouped = _compute_rule_fidelity_core(
                    instances, test_x, bb_test, feature_names,
                    method_names=rule_method, group_fn=lambda raw, ec: None,
                    **rule_kwargs)
                if grouped and None in grouped:
                    fidelity[rule_method] = _summarize_fidelity_group(grouped[None])

        fidelity_out[exp_type] = fidelity

        # === PR-RC coverage curves ===
        if lime_pr_rc and train_x is not None and test_x is not None and bb_train is not None:
            pr_rc_out[exp_type] = _compute_pr_rc_for_dataset(
                instances, test_x, train_x, bb_train,
                raw_train, exp_type,
                surrogate_threshold=reg_threshold)

    return {
        'stability': stability_out,
        'agreement': agreement_out,
        'complexity': complexity_out,
        'runtime': runtime_out,
        'validity': validity_out,
        'fidelity': fidelity_out,
        'pr_rc': pr_rc_out,
    }


def _compute_pr_rc_for_dataset(instances, test_x, train_x, bb_train_preds,
                                raw_train_preds, exp_type, n_pct_steps=100,
                                surrogate_threshold=None):
    """PR-RC coverage curves for one dataset.

    Uses _prepare_lime_surrogates (shared with Voronoi) for surrogate
    collection and distance computation.  For each surrogate, sorts training
    instances by distance, then uses cumsum for fast accuracy at each
    coverage level — equivalent to calling _eval_surrogate_on_mask at each
    coverage % but O(N log N) instead of O(N * n_pct_steps).

    surrogate_threshold: for regression tasks, the median used to discretize.
                         For classification, None means use 0.5.

    Returns {method: {pcts, mean_accuracy, std_accuracy, ...}}.
    """
    n_train = len(train_x)
    is_regression = raw_train_preds is not None

    majority_baseline = None
    uniform_baseline = None
    pred_var = None
    if not is_regression:
        flat_preds = bb_train_preds.ravel()
        classes, counts = np.unique(flat_preds, return_counts=True)
        proportions = counts / counts.sum()
        majority_baseline = float(proportions.max())
        uniform_baseline = 1.0 / len(classes)
    else:
        # σ² for pred-distance normalization (regression tasks only)
        pred_var = float(np.var(raw_train_preds))
        if pred_var < 1e-12:
            pred_var = None

    pcts = list(range(1, n_pct_steps + 1))
    n_keeps = [max(1, int(n_train * p / 100)) for p in pcts]

    exp_results = {}
    for lime_key in ('LIME', 'LIMEL1'):
        # Shared setup: surrogates + distances (same as Voronoi)
        surrogates, train_flat, dists_per_surrogate = _prepare_lime_surrogates(
            instances, train_x, bb_train_preds, test_x, exp_type,
            method_key=lime_key, is_regression=is_regression)
        if surrogates is None:
            continue

        n_surrogates = len(surrogates)
        accuracy_curves = np.full((n_surrogates, n_pct_steps), np.nan)
        majority_acc_curves = np.full((n_surrogates, n_pct_steps), np.nan) if not is_regression else None
        pred_dist_curves = np.full((n_surrogates, n_pct_steps), np.nan) if is_regression else None

        for s_idx, (_, coefs, intercept, s_label, s_tp, loc, _) in enumerate(surrogates):
            if loc is None or loc >= len(test_x):
                continue

            # Sort by distance (same distances as Voronoi would use)
            sorted_indices = np.argsort(dists_per_surrogate[s_idx])

            # Surrogate & BB predictions on all training instances
            surrogate_all_preds = train_flat @ coefs + intercept
            if bb_train_preds.ndim == 2:
                col = s_tp if s_tp is not None else (s_label if s_label is not None else -1)
                bb_col = bb_train_preds[:, col].astype(int)
            else:
                bb_col = bb_train_preds.astype(int)

            # Cumsum over sorted matches — equivalent to calling
            # _eval_surrogate_on_mask(mask=sorted_indices[:n_keep]) at each %
            threshold = surrogate_threshold if surrogate_threshold is not None else 0.5
            sorted_surrogate_class = (surrogate_all_preds[sorted_indices] > threshold).astype(float)
            sorted_bb_class = bb_col[sorted_indices].astype(float)
            matches = (sorted_surrogate_class == sorted_bb_class).astype(float)
            cumsum_matches = np.cumsum(matches)
            for p_idx, n_keep in enumerate(n_keeps):
                accuracy_curves[s_idx, p_idx] = cumsum_matches[n_keep - 1] / n_keep

            # Local majority baseline: at each coverage %, what fraction of the
            # nearest training instances belong to the local majority class?
            if majority_acc_curves is not None:
                sorted_labels = bb_col[sorted_indices]
                unique_classes = np.unique(bb_col)
                # Cumsum per class, then take max at each coverage level
                class_cumsums = np.stack([
                    np.cumsum((sorted_labels == c).astype(float))
                    for c in unique_classes
                ])  # (n_classes, n_train)
                for p_idx, n_keep in enumerate(n_keeps):
                    max_class_count = float(class_cumsums[:, n_keep - 1].max())
                    majority_acc_curves[s_idx, p_idx] = max_class_count / n_keep

            if pred_dist_curves is not None and raw_train_preds is not None:
                bb_raw_col = _get_raw_preds_masked(
                    raw_train_preds, np.ones(n_train, dtype=bool),
                    label=s_label, timepoint=s_tp)
                # MSE: squared errors (not absolute), matching paper formula
                sorted_sq_diffs = (surrogate_all_preds[sorted_indices] - bb_raw_col[sorted_indices]) ** 2
                cumsum_sq_diffs = np.cumsum(sorted_sq_diffs)
                for p_idx, n_keep in enumerate(n_keeps):
                    pred_dist_curves[s_idx, p_idx] = cumsum_sq_diffs[n_keep - 1] / n_keep

        valid_mask = ~np.all(np.isnan(accuracy_curves), axis=1)
        if not valid_mask.any():
            continue
        accuracy_curves = accuracy_curves[valid_mask]

        method_result = {
            'pcts': pcts,
            'accuracy_curves': accuracy_curves,
            'mean_accuracy': np.nanmean(accuracy_curves, axis=0),
            'std_accuracy': np.nanstd(accuracy_curves, axis=0),
            'pred_dist_curves': None,
            'mean_pred_dist': None,
            'std_pred_dist': None,
            'mean_local_majority': None,
        }

        if pred_dist_curves is not None:
            pred_dist_curves = pred_dist_curves[valid_mask]
            # Normalize by σ² (prediction variance) — matching violin fidelity
            if pred_var is not None and pred_var > 0:
                pred_dist_curves = pred_dist_curves / pred_var
            method_result['pred_dist_curves'] = pred_dist_curves
            method_result['mean_pred_dist'] = np.nanmean(pred_dist_curves, axis=0)
            method_result['std_pred_dist'] = np.nanstd(pred_dist_curves, axis=0)

        if majority_acc_curves is not None:
            majority_acc_curves = majority_acc_curves[valid_mask]
            method_result['mean_local_majority'] = np.nanmean(majority_acc_curves, axis=0)

        if majority_baseline is not None:
            method_result['majority_baseline'] = majority_baseline
            method_result['uniform_baseline'] = uniform_baseline

        exp_results[lime_key] = method_result
        print(f'  {lime_key}: {valid_mask.sum()} surrogates, '
              f'accuracy@1%={method_result["mean_accuracy"][0]:.3f}, '
              f'accuracy@100%={method_result["mean_accuracy"][-1]:.3f}')

    return exp_results


# ---------------------------------------------------------------------------
# Top-k agreement (attribution methods only)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------

_CSV_FIELDS = [
    ('stability', 'stability__mean', 'mean'),
    ('stability', 'stability__std', 'std'),
    ('complexity', 'complexity__mean', 'mean'),
    ('complexity', 'complexity__std', 'std'),
    ('runtime', 'runtime__mean_xfp', 'mean'),
    ('runtime', 'runtime__std_xfp', 'std'),
    ('runtime', 'runtime__n', 'n'),
    ('fidelity', 'fidelity__precision', 'precision'),
    ('fidelity', 'fidelity__coverage', 'coverage'),
    ('fidelity', 'fidelity__pred_distance', 'pred_distance'),
    ('validity', 'validity__success_rate', 'success_rate'),
    ('validity', 'validity__failure_rate', 'failure_rate'),
    ('validity', 'validity__n_total', 'n_total'),
    ('validity', 'validity__n_failed', 'n_failed'),
    ('validity', 'validity__n_missing', 'n_missing'),
    ('validity', 'validity__n_total_instances', 'n_total_instances'),
    ('validity', 'validity__n_inst_missing', 'n_inst_missing'),
    ('validity', 'validity__n_inst_all_failed', 'n_inst_all_failed'),
]


def save_metrics_csv(metrics, exp_type, output_path):
    os.makedirs(output_path, exist_ok=True)
    all_methods = set()
    for cat in set(c for c, _, _ in _CSV_FIELDS):
        all_methods.update(metrics.get(cat, {}).get(exp_type, {}).keys())
    methods = sorted(all_methods)
    if not methods:
        return

    cats = {cat: metrics.get(cat, {}).get(exp_type, {})
            for cat in set(c for c, _, _ in _CSV_FIELDS)}
    agreement = metrics['agreement'].get(exp_type, {})
    stability = cats['stability']

    fieldnames = ['method'] + [col for _, col, _ in _CSV_FIELDS]
    fieldnames += [f'agreement__{m}__mean' for m in methods]

    filepath = os.path.join(output_path, f'metrics_{exp_type}.csv')
    with open(filepath, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for method in methods:
            row = {'method': method}
            for cat, col, key in _CSV_FIELDS:
                row[col] = cats[cat].get(method, {}).get(key, '')
            for other in methods:
                col = f'agreement__{other}__mean'
                if method == other:
                    row[col] = stability.get(method, {}).get('mean', '')
                else:
                    pair_key = (min(method, other), max(method, other))
                    row[col] = agreement.get(pair_key, {}).get('mean', '')
            writer.writerow(row)
    print(f"Saved metrics CSV: {filepath}")
