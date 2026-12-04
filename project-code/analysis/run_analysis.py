import argparse
import gc
import os
import sys
import time

import numpy as np

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, _PROJECT_ROOT)

from analysis.load_explanations import load_explanations, validate_instance_consistency, reconstruct_rule_masks, recompute_counterfactual_masks, filter_all_change_counterfactuals
from analysis.explanation_metrics import compute_all_metrics, save_metrics_csv, compute_validity, filter_failed_explanations, compute_rank_agreement, compute_unchanged_feature_counts, write_unchanged_feature_table, write_changed_feature_table, compute_explanation_totals
from analysis.visualize_explanations import plot_all_metric_figures, plot_validity_figures, plot_lime_only_pr_rc_summary, plot_rank_agreement_figures, plot_features_changed_vs_complexity, plot_metric_tradeoffs_method_level, plot_metric_tradeoffs_instance_level, REGRESSION_DATASETS


def _proj(rel_path):
    return os.path.join(_PROJECT_ROOT, rel_path)

DATASET_CONFIGS = {
    'ihm': {
        'data_path': _proj('data/v2_mimic-ihm.npz'),
        'model_path': _proj('data/v2_ihm_xgboost.skl'),
    },
    'los': {
        'data_path': _proj('data/v3_mimic-los.npz'),
        'model_path': _proj('data/v3_los_xgboost.skl'),
    },
    'physionet': {
        'data_path': _proj('data/v2_physionet.npz'),
        'model_path': _proj('data/v2_physionet_minirocket.pyt'),
    },
    'seqlbl': {
        'data_path': _proj('data/v14_seqlbl.npz'),
        'model_path': _proj('data/v14_seqlbl_gru.pyt'),
    },
    'seqreg': {
        'data_path': _proj('data/v7_seqreg.npz'),
        'model_path': _proj('data/v7_seqreg_xgboost.skl'),
    },
}


def _get_dataset_config(exp_type):
    return DATASET_CONFIGS.get(exp_type)


def _load_feature_names(data_path):
    try:
        loaded = np.load(data_path, allow_pickle=False)
        return list(loaded['col_names'])
    except Exception as e:
        print(f'  WARNING: Could not load feature names from {data_path}: {e}')
        return None



def _load_fidelity_for_dataset(exp_type, ds_config):
    import torch
    from dataloading.data_loading import load_data
    from utils.enums import Tasks

    data_path = ds_config.get('data_path')
    model_path = ds_config.get('model_path')
    if not data_path or not model_path:
        return None

    missing = []
    if not os.path.isfile(data_path):
        missing.append(data_path)
    if not os.path.isfile(model_path):
        missing.append(model_path)
    if missing:
        print(f'  Skipping fidelity for {exp_type}: missing {", ".join(missing)}')
        return None

    print(f'  Loading {exp_type}: data={data_path}, model={model_path}')
    data_dict = load_data(data_path)
    test_x = data_dict['test']['x']
    train_x = data_dict['train']['x']

    model = torch.load(model_path, weights_only=False, map_location='cpu')
    if hasattr(model, 'config'):
        model.config['device'] = 'cpu'
        model.config['num_threads'] = 1
    if hasattr(model, 'eval'):
        model.eval()

    task = model.config.get('task') if hasattr(model, 'config') else None
    is_regression = Tasks.IS_REGRESSION(task) if task is not None else False
    mode = 'regression' if is_regression else 'classification'

    is_torch = isinstance(model, torch.nn.Module)

    def _run_model(x, batch_size=512):
        """Run model on x, batching to avoid OOM on large datasets."""
        if len(x) <= batch_size:
            if is_torch:
                inp = {'x': torch.as_tensor(x, dtype=torch.float32)}
            else:
                inp = {'x': x}
            with torch.no_grad():
                out = model(inp)
            if isinstance(out, torch.Tensor):
                out = out.detach().cpu().numpy()
            return out
        # Process in batches and concatenate
        parts = []
        for i in range(0, len(x), batch_size):
            chunk = x[i:i + batch_size]
            if is_torch:
                inp = {'x': torch.as_tensor(chunk, dtype=torch.float32)}
            else:
                inp = {'x': chunk}
            with torch.no_grad():
                out = model(inp)
            if isinstance(out, torch.Tensor):
                out = out.detach().cpu().numpy()
            parts.append(out)
        return np.concatenate(parts, axis=0)

    is_multilabel = Tasks.IS_MULTILABEL(task) if task is not None else False
    is_seq_multiclass = (task == Tasks.SEQUENCE_MULTICLASS) if task is not None else False
    is_seq_regression = (task == Tasks.SEQUENCE_REGRESSION) if task is not None else False

    def _discretize_classification(raw):
        sq = raw.squeeze() if raw.ndim > 1 else raw
        if is_multilabel:
            if sq.ndim == 4:
                sq = sq[:, -1, :, :]
            if sq.ndim == 3:
                return sq.argmax(axis=-1)
            elif sq.ndim == 2:
                return (sq > 0.5).astype(int)
            else:
                return (sq > 0.5).astype(int)
        elif is_seq_multiclass:
            if sq.ndim >= 2:
                return sq.argmax(axis=-1)
            else:
                return (sq > 0.5).astype(int)
        else:
            if sq.ndim > 1:
                preds = sq.argmax(axis=-1)
            else:
                preds = (sq > 0.5).astype(int)
            if preds.ndim > 1:
                preds = preds[:, -1]
            return preds

    raw_preds = _run_model(test_x)
    raw_train_out = _run_model(train_x)

    if mode == 'classification':
        blackbox_preds = _discretize_classification(raw_preds)
        blackbox_train_preds = _discretize_classification(raw_train_out)
        if is_multilabel:
            print(f'    Multi-label preds shape: {blackbox_preds.shape}')
        elif is_seq_multiclass:
            print(f'    Sequence multiclass preds shape: {blackbox_preds.shape}')

        return (test_x, train_x, blackbox_preds, blackbox_train_preds,
                mode, None, None, None)
    else:
        blackbox_preds = raw_preds.squeeze()
        raw_train_preds_sq = raw_train_out.squeeze()

        if is_seq_regression:
            raw_test_preds = blackbox_preds.copy()
            raw_train_preds = raw_train_preds_sq.copy()
            threshold = float(np.median(blackbox_preds))
            blackbox_preds = (blackbox_preds >= threshold).astype(int)
            blackbox_train_preds = (raw_train_preds_sq >= threshold).astype(int)
            mode = 'classification'
            print(f'    Seq regression discretized at median={threshold:.4f} -> '
                  f'classification, shape={blackbox_preds.shape}')
        else:
            if blackbox_preds.ndim > 1:
                blackbox_preds = blackbox_preds.mean(axis=tuple(range(1, blackbox_preds.ndim)))
            raw_test_preds = blackbox_preds.copy()
            raw_train_preds = raw_train_preds_sq
            if raw_train_preds.ndim > 1:
                raw_train_preds = raw_train_preds.mean(
                    axis=tuple(range(1, raw_train_preds.ndim)))
            threshold = float(np.median(blackbox_preds))
            blackbox_preds = (blackbox_preds >= threshold).astype(int)
            blackbox_train_preds = (raw_train_preds >= threshold).astype(int)
            mode = 'classification'
            print(f'    Regression discretized at median={threshold:.4f} -> classification')

        return (test_x, train_x, blackbox_preds, blackbox_train_preds,
                mode, raw_test_preds, raw_train_preds, threshold)


def _time_forward_pass(ds_config, n_instances=100, n_repeats=10):
    import torch

    data_path = ds_config.get('data_path')
    model_path = ds_config.get('model_path')
    if not data_path or not model_path:
        return None
    if not os.path.isfile(data_path) or not os.path.isfile(model_path):
        return None

    loaded = np.load(data_path, allow_pickle=False)
    train_x = loaded['train_x']
    idxs = np.random.choice(len(train_x), size=min(n_instances, len(train_x)), replace=False)
    samples = train_x[idxs]  # (n_instances, T, F)

    model = torch.load(model_path, weights_only=False, map_location='cpu')
    if hasattr(model, 'config'):
        model.config['device'] = 'cpu'
        model.config['num_threads'] = 1
    if hasattr(model, 'eval'):
        model.eval()

    is_torch = isinstance(model, torch.nn.Module)

    # Warmup
    warmup = {'x': torch.as_tensor(samples[:1], dtype=torch.float32)} if is_torch else {'x': samples[:1]}
    with torch.no_grad():
        for _ in range(5):
            model(warmup)

    # Time each instance n_repeats times
    times = []
    with torch.no_grad():
        for i in range(len(samples)):
            inp = {'x': torch.as_tensor(samples[i:i+1], dtype=torch.float32)} if is_torch else {'x': samples[i:i+1]}
            for _ in range(n_repeats):
                t0 = time.perf_counter()
                model(inp)
                times.append(time.perf_counter() - t0)

    return float(np.mean(times))



def main():
    parser = argparse.ArgumentParser(description='Compute explanation metrics and generate figures.')
    parser.add_argument('input_dir',
                        help='Directory containing <task>/<task>_explanations.zip '
                             '(task in ihm, los, physionet, seqlbl, seqreg)')
    parser.add_argument('-o', '--output', default='analysis/results', help='Output directory for CSVs and PNGs')
    parser.add_argument('--level', default='feature', choices=['feature', 'feature_time', 'both'],
                        help='Similarity granularity (default: feature)')
    parser.add_argument('--fidelity', action='store_true',
                        help='Compute LIME fidelity using per-dataset model+data from DATASET_CONFIGS')
    parser.add_argument('--lime_pr_rc', action='store_true',
                        help='Compute LIME precision-coverage curves. Implies --fidelity.')
    parser.add_argument('--all_change_percent', type=float, default=None,
                        help='Filter counterfactual explanations where >= this %% of feature-timepoint '
                             'cells are modified (e.g. 80 removes CFs that change >=80%% of cells). '
                             'Operates at the cell level, so surgical edits across many features remain valid.')
    parser.add_argument('--similarity', default='cosine',
                        choices=['cosine', 'jaccard'],
                        help='Similarity metric for stability and agreement (default: cosine)')
    parser.add_argument('--rank_top_k', type=int, default=5,
                        help='Default top-K features for rank agreement binarization '
                             '(attribution methods only, default: 5)')
    parser.add_argument('--rank_top_k_override', type=str, default=None,
                        help='Per-dataset top-K overrides, e.g. "seqlbl=3,seqreg=3"')
    parser.add_argument('--rank_metric', default='jaccard',
                        choices=['jaccard', 'overlap'],
                        help='Metric for rank agreement: jaccard (|A&B|/|AuB|) '
                             'or overlap (|A&B|/min(|A|,|B|)) (default: jaccard)')
    parser.add_argument('--per-task-only', '--per_task_only', dest='per_task_only',
                        action='store_true',
                        help='For the combined_* metric figures: drop the summary '
                             'ridge panel and lay the per-task panels out in two '
                             'columns (odd final panel centered) at the same '
                             'overall figure size')
    parser.add_argument('--max-unchanged-features', '--max_unchanged_features',
                        dest='max_unchanged_features', type=int, default=5,
                        help='Largest N reported in the "changes all but N features" table '
                             'written for counterfactual and rule-based methods (default: 5). '
                             'Columns run N=0..max. Counted before any filtering.')
    parser.add_argument('--max-changed-features', '--max_changed_features',
                        dest='max_changed_features', type=int, default=5,
                        help='Largest N reported in the "changed exactly N features" table '
                             'written for counterfactual and rule-based methods (default: 5). '
                             'Columns run N=0..max. Counted before any filtering.')
    parser.add_argument('--feature-change-only', '--feature_change_only',
                        dest='feature_change_only', action='store_true',
                        help='Only compute the counterfactual/rule-based feature-change '
                             'tables and exit. Skips metrics, fidelity and all figures.')
    parser.add_argument('--successes_only', action='store_true',
                        help='Filter out failed explanations (e.g. Anchors budget exhaustion) '
                             'before computing metrics. Validity figures are always generated.')
    args = parser.parse_args()

    data, config_map = load_explanations(args.input_dir)
    gc.collect()
    validate_instance_consistency(data)

    # Snapshot method sets before any filtering (so removed methods still appear in validity)
    prefilter_method_sets = {}
    for exp_type, instances in data.items():
        methods = set()
        for inst in instances.values():
            methods.update(inst['methods'].keys())
        prefilter_method_sets[exp_type] = methods

    # Compute validity on unfiltered data (before --successes_only removes failures)
    prefilter_validity = compute_validity(data)

    # Mask reconstruction runs before any filtering: the unchanged-feature counts
    # below need every CF/rule mask at feature-timepoint level, and they must see
    # the degenerate explanations that --successes_only / --all_change_percent
    # would otherwise remove.  Neither reconstruction adds or removes runs, so
    # doing it here does not change what the filters go on to remove.
    feature_names_map = {}
    for exp_type in data:
        ds_cfg = _get_dataset_config(exp_type)
        if ds_cfg and os.path.isfile(ds_cfg.get('data_path', '')):
            names = _load_feature_names(ds_cfg['data_path'])
            if names:
                feature_names_map[exp_type] = names
                print(f'  Feature names for {exp_type}: {names}')
        else:
            print(f'  WARNING: No feature names available for {exp_type}, '
                  f'plots will use generic feature labels')

    if feature_names_map:
        reconstruct_rule_masks(data, feature_names_map)

    # Recompute counterfactual masks at feature-timepoint level from raw CF arrays
    print('Recomputing counterfactual masks...')
    cf_test_x_map = {}
    for exp_type in data:
        ds_cfg = _get_dataset_config(exp_type)
        if ds_cfg and os.path.isfile(ds_cfg.get('data_path', '')):
            from dataloading.data_loading import load_data
            data_dict = load_data(ds_cfg['data_path'])
            cf_test_x_map[exp_type] = data_dict['test']['x']
            del data_dict
            gc.collect()
    if cf_test_x_map:
        recompute_counterfactual_masks(data, cf_test_x_map)
        del cf_test_x_map
        gc.collect()

    # Failed generations come out first, using the existing filter -- the same
    # notion of "successful generation" the validity metric applies.  The
    # all-change counterfactuals stay in: they are what the counts are about, so
    # filter_all_change_counterfactuals must not run until after this.
    if args.successes_only or args.feature_change_only:
        print('Filtering failed explanations...')
        removed = filter_failed_explanations(data)
        for exp_type, method_counts in sorted(removed.items()):
            parts = [f'{m}: {n}' for m, n in sorted(method_counts.items())]
            print(f'  {exp_type}: removed runs \u2014 {", ".join(parts)}')
        gc.collect()

    change_threshold = (args.all_change_percent
                        if args.all_change_percent is not None else 100.0)
    if change_threshold >= 100.0:
        # changed_features() tests `pct > threshold`, so at 100 nothing can ever
        # qualify and every feature would be reported unchanged.
        print(f'  WARNING: --all_change_percent={change_threshold:.0f} makes the '
              f'"> threshold" test unsatisfiable, so no feature can count as '
              f'changed. Pass a value below 100 (the main analysis uses 80).')
    print(f'Counting changed features for counterfactual/rule-based explanations '
          f'(a feature counts as changed when >{change_threshold:.0f}% of its '
          f'timepoints changed)...')
    t0 = time.time()
    explanation_totals = compute_explanation_totals(data)
    unchanged_feature_counts = compute_unchanged_feature_counts(
        data, threshold_pct=change_threshold)
    n_runs_counted = sum(len(e['unchanged'])
                         for pm in unchanged_feature_counts.values()
                         for e in pm.values())
    n_all = sum(t['n_runs'] for t in explanation_totals.values())
    print(f'  {n_runs_counted} CF/rule-based runs of {n_all} total '
          f'counted in {time.time() - t0:.1f}s')

    if args.feature_change_only:
        _write_feature_change_tables(args, unchanged_feature_counts,
                                     explanation_totals, change_threshold)
        return

    if args.all_change_percent is not None:
        print(f'Filtering counterfactuals with >={args.all_change_percent:.0f}% cells changed...')
        filter_all_change_counterfactuals(data, threshold_pct=args.all_change_percent)
        # Recompute validity so removed CFs count as invalid
        prefilter_validity = compute_validity(data, method_sets=prefilter_method_sets)

    forward_pass_map = {}
    print('Timing forward pass per dataset...')
    for exp_type in data:
        ds_cfg = _get_dataset_config(exp_type)
        if ds_cfg:
            fp_time = _time_forward_pass(ds_cfg)
            if fp_time is not None:
                forward_pass_map[exp_type] = fp_time
                print(f'  {exp_type}: {fp_time*1000:.3f} ms per forward pass')
            else:
                print(f'  {exp_type}: model/data not available, runtime will be absolute')

    test_data_map = None
    train_data_map = None
    blackbox_preds_map = None
    blackbox_train_preds_map = None
    mode_map = None
    raw_test_preds_map = None
    raw_train_preds_map = None
    regression_threshold_map = {}
    if args.fidelity or args.lime_pr_rc:
        print('Loading per-dataset models and data for fidelity...')
        test_data_map = {}
        train_data_map = {}
        blackbox_preds_map = {}
        blackbox_train_preds_map = {}
        mode_map = {}
        raw_test_preds_map = {}
        raw_train_preds_map = {}
        for exp_type in data:
            ds_cfg = _get_dataset_config(exp_type)
            if not ds_cfg:
                print(f'  Skipping fidelity for {exp_type}: no entry in DATASET_CONFIGS')
                continue
            result = _load_fidelity_for_dataset(exp_type, ds_cfg)
            if result is not None:
                (test_x, train_x, bb_preds, bb_train_preds,
                 mode, raw_test, raw_train, reg_threshold) = result
                test_data_map[exp_type] = test_x
                train_data_map[exp_type] = train_x
                blackbox_preds_map[exp_type] = bb_preds
                blackbox_train_preds_map[exp_type] = bb_train_preds
                mode_map[exp_type] = mode
                if raw_test is not None:
                    raw_test_preds_map[exp_type] = raw_test
                if raw_train is not None:
                    raw_train_preds_map[exp_type] = raw_train
                if reg_threshold is not None:
                    regression_threshold_map[exp_type] = reg_threshold
                print(f'    mode={mode}, test_instances={len(test_x)}, train_instances={len(train_x)}')

    # --- Compute all metrics (single call) ---
    levels = ['feature', 'feature_time'] if args.level == 'both' else [args.level]
    per_level_metrics = {}
    for level in levels:
        t0 = time.time()
        metrics = compute_all_metrics(data, level=level,
                                      test_data_map=test_data_map,
                                      train_data_map=train_data_map,
                                      blackbox_preds_map=blackbox_preds_map,
                                      blackbox_train_preds_map=blackbox_train_preds_map,
                                      mode_map=mode_map,
                                      feature_names_map=feature_names_map,
                                      forward_pass_map=forward_pass_map,
                                      similarity=args.similarity,
                                      raw_test_preds_map=raw_test_preds_map,
                                      raw_train_preds_map=raw_train_preds_map,
                                      regression_threshold_map=regression_threshold_map,
                                      lime_pr_rc=args.lime_pr_rc)
        print(f'Metrics ({level}) computed in {time.time() - t0:.1f}s')
        metrics['validity'] = prefilter_validity
        per_level_metrics[level] = metrics

    # Rank agreement (all methods, top-K binarization for attribution)
    rank_top_k_map = {}
    if args.rank_top_k_override:
        for pair in args.rank_top_k_override.split(','):
            ds, val = pair.strip().split('=')
            rank_top_k_map[ds.strip()] = int(val.strip())
    for et in data:
        rank_top_k_map.setdefault(et, args.rank_top_k)
    print(f'Computing rank agreement (k per dataset: {rank_top_k_map})...')
    rank_agreement, rank_stability = compute_rank_agreement(
        data, k_map=rank_top_k_map, level=levels[0],
        rank_metric=args.rank_metric)

    # Compute classification baselines for fidelity reference lines
    classification_baselines = {}  # {exp_type: {'majority': float, 'uniform': float}}
    if blackbox_train_preds_map:
        for exp_type, bb_train in blackbox_train_preds_map.items():
            if exp_type in REGRESSION_DATASETS:
                continue
            flat_preds = bb_train.ravel()
            classes, counts = np.unique(flat_preds, return_counts=True)
            proportions = counts / counts.sum()
            classification_baselines[exp_type] = {
                'majority': float(proportions.max()),
                'uniform': 1.0 / len(classes),
            }
            print(f'  Baselines for {exp_type}: majority={proportions.max():.3f}, '
                  f'uniform={1.0/len(classes):.3f} '
                  f'(classes: {dict(zip(classes.tolist(), counts.tolist()))})')

    # Compute median prediction baselines for regression tasks
    # RMSE of predicting the median vs actual blackbox predictions, normalized by std
    median_baselines = {}
    if raw_train_preds_map:
        for exp_type in REGRESSION_DATASETS:
            raw_train = raw_train_preds_map.get(exp_type)
            if raw_train is None:
                continue
            flat = raw_train.ravel()
            median_val = float(np.median(flat))
            std_val = float(np.std(flat))
            if std_val > 1e-12:
                rmse = float(np.sqrt(np.mean((flat - median_val) ** 2)))
                median_baselines[exp_type] = rmse / std_val
                print(f'  Median baseline for {exp_type}: {median_baselines[exp_type]:.3f}σ')

    # Build state for figure generation
    state = {
        'per_level_metrics': per_level_metrics,
        'mode_map': mode_map,
        'rank_agreement': rank_agreement, 'rank_stability': rank_stability,
        'rank_top_k_map': rank_top_k_map, 'rank_metric': args.rank_metric,
        'data': data,
        'feature_names_map': feature_names_map,
        'levels': levels,
        'classification_baselines': classification_baselines,
        'median_baselines': median_baselines,
        'unchanged_feature_counts': unchanged_feature_counts,
        'explanation_totals': explanation_totals,
        'change_threshold': change_threshold,
    }

    _generate_all_figures(args, state)


def _write_feature_change_tables(args, unchanged_feature_counts, explanation_totals,
                                 change_threshold=100.0):
    """Write both CF/rule-based feature-change tables. Used by the full run and by
    --feature-change-only."""
    written = write_unchanged_feature_table(
        unchanged_feature_counts, args.output,
        max_unchanged=args.max_unchanged_features, totals=explanation_totals,
        threshold_pct=change_threshold)
    written += write_changed_feature_table(
        unchanged_feature_counts, args.output,
        max_changed=args.max_changed_features, threshold_pct=change_threshold)
    for path in written:
        print(f'  wrote {path}')


def _generate_all_figures(args, state):
    """Generate all figures from pre-computed state."""
    per_level_metrics = state['per_level_metrics']
    mode_map = state['mode_map']
    data = state.get('data')
    levels = state['levels']
    classification_baselines = state.get('classification_baselines', {})
    median_baselines = state.get('median_baselines', {})
    rank_agreement = state.get('rank_agreement', {})
    rank_stability = state.get('rank_stability', {})
    rank_top_k_map = state.get('rank_top_k_map', {})
    rank_metric = state.get('rank_metric', 'jaccard')

    unchanged_feature_counts = state.get('unchanged_feature_counts')
    if unchanged_feature_counts:
        _write_feature_change_tables(args, unchanged_feature_counts,
                                     state.get('explanation_totals'),
                                     state.get('change_threshold', 100.0))
    elif unchanged_feature_counts is None:
        print('No unchanged-feature counts in state (saved before this metric '
              'existed) \u2014 skipping cf_rb_unchanged_features.txt')

    for level in levels:
        metrics = per_level_metrics[level]
        out_dir = os.path.join(args.output, level) if len(levels) > 1 else args.output

        for et in sorted(metrics['stability']):
            save_metrics_csv(metrics, et, out_dir)

        plot_all_metric_figures(metrics, out_dir,
                               mode_map=mode_map,
                               classification_baselines=classification_baselines,
                               median_baselines=median_baselines,
                               data=data,
                               per_task_only=args.per_task_only)

        validity_dir = os.path.join(out_dir, 'validity')
        plot_validity_figures(metrics, validity_dir)
        print(f'Validity figures saved to {validity_dir}')

        if data is not None:
            plot_features_changed_vs_complexity(data, out_dir,
                                                level=level)
            print(f'Features-changed vs complexity figure saved to {out_dir}')

        if rank_agreement:
            plot_rank_agreement_figures(rank_agreement, rank_stability, out_dir,
                                          k_map=rank_top_k_map,
                                          rank_metric=rank_metric)
            print(f'Rank agreement figures saved to {out_dir}')

        tradeoff_method_dir = os.path.join(out_dir, 'tradeoffs_method')
        plot_metric_tradeoffs_method_level(metrics, tradeoff_method_dir)
        print(f'Method-level tradeoff figures saved to {tradeoff_method_dir}')

        tradeoff_inst_dir = os.path.join(out_dir, 'tradeoffs_instance')
        plot_metric_tradeoffs_instance_level(data, metrics, tradeoff_inst_dir)
        print(f'Instance-level tradeoff figures saved to {tradeoff_inst_dir}')

        print(f'Figures ({level}) saved to {out_dir}')

    # Fidelity variants from last level's metrics
    last_metrics = per_level_metrics[levels[-1]]
    pr_rc = last_metrics.get('pr_rc')

    if pr_rc:
        pr_rc_dir = os.path.join(args.output, 'lime_pr_rc')
        plot_lime_only_pr_rc_summary(pr_rc, pr_rc_dir,
                                         median_baselines=median_baselines)
        print(f'LIME PR-RC figures saved to {pr_rc_dir}')

    _print_summary_stats(state, args)


def _print_summary_stats(state, args):
    """Print summary statistics at the end of a run."""
    from analysis._shared import COUNTERFACTUAL_METHODS, RULE_METHODS, MASTER_INSTANCES
    from analysis.explanation_metrics import _classify_anchors_outcome

    data = state.get('data')
    per_level_metrics = state.get('per_level_metrics', {})
    levels = state.get('levels', ['feature'])
    if not data:
        return

    metrics = per_level_metrics[levels[0]]
    validity = metrics.get('validity', {})
    fidelity = metrics.get('fidelity', {})

    datasets = sorted(d for d in data.keys() if d in MASTER_INSTANCES)
    cf_rule_methods = sorted(COUNTERFACTUAL_METHODS | RULE_METHODS)

    # ================================================================
    # 1. Validity: invalid count + rates for CF/rule methods
    # ================================================================
    print('\n' + '=' * 80)
    print('1. VALIDITY — Counterfactual & Rule-Based Methods')
    print('=' * 80)

    # Per-dataset table
    method_totals = {m: {'n_success': 0, 'n_total': 0} for m in cf_rule_methods}
    for ds in datasets:
        ds_val = validity.get(ds, {})
        print(f'\n  {ds}:')
        for method in cf_rule_methods:
            mv = ds_val.get(method, {})
            n_total = mv.get('n_total', 0)
            n_success = mv.get('n_success', 0)
            n_failed = mv.get('n_failed', 0)
            n_missing = mv.get('n_missing', 0)
            n_invalid = n_failed + n_missing
            rate = mv.get('success_rate', 0.0)
            if n_total > 0:
                print(f'    {method:20s}: {n_invalid:5d}/{n_total:5d} invalid  '
                      f'({rate*100:5.1f}% valid)')
                method_totals[method]['n_success'] += n_success
                method_totals[method]['n_total'] += n_total

    # Pooled validity across all instances
    print(f'\n  Pooled validity (all instances combined):')
    for method in cf_rule_methods:
        t = method_totals[method]
        if t['n_total'] > 0:
            rate = t['n_success'] / t['n_total']
            print(f'    {method:20s}: {t["n_success"]:5d}/{t["n_total"]:5d} = {rate*100:5.1f}%')

    # ================================================================
    # 2. Runtime: absolute seconds + relative to SHAP
    # ================================================================
    print('\n' + '=' * 80)
    print('2. RUNTIME — Mean seconds per instance, and relative to SHAP')
    print('=' * 80)

    all_methods = set()
    for ds in datasets:
        for inst in data[ds].values():
            all_methods.update(inst['methods'].keys())
    all_methods = sorted(all_methods)

    # Collect per-instance runtimes in seconds from raw data
    # runtime_per_inst[(ds, method)] = list of per-instance mean runtimes
    runtime_per_inst = {}
    runtime_seconds = {}  # (ds, method) -> dataset-level mean (for per-dataset table)
    for ds in datasets:
        instances = data[ds]
        for m in all_methods:
            runtime_per_inst[(ds, m)] = []
        for inst_data in instances.values():
            for method, mdata in inst_data['methods'].items():
                run_meta = mdata.get('run_meta', {})
                if run_meta:
                    rts = [float(rm['runtime_s']) for rm in run_meta.values()
                           if rm.get('runtime_s') is not None]
                    if rts:
                        runtime_per_inst[(ds, method)].append(float(np.mean(rts)))
                elif mdata.get('runtime_s') is not None:
                    runtime_per_inst[(ds, method)].append(float(mdata['runtime_s']))
        for m in all_methods:
            vals = runtime_per_inst[(ds, m)]
            if vals:
                runtime_seconds[(ds, m)] = float(np.mean(vals))

    # Per-dataset table
    for ds in datasets:
        shap_rt = runtime_seconds.get((ds, 'SHAP'))
        print(f'\n  {ds}:')
        print(f'    {"Method":20s}  {"Mean (s)":>10s}  {"x SHAP":>8s}')
        print(f'    {"-"*20}  {"-"*10}  {"-"*8}')
        for method in all_methods:
            rt = runtime_seconds.get((ds, method))
            if rt is None:
                continue
            rel = rt / shap_rt if shap_rt and shap_rt > 0 else float('nan')
            print(f'    {method:20s}  {rt:10.2f}  {rel:8.2f}x')

    # Pooled across all instances
    print(f'\n  Pooled across all instances:')
    print(f'    {"Method":20s}  {"Mean (s)":>10s}  {"Med (s)":>10s}  '
          f'{"Mean xSHAP":>10s}  {"Med xSHAP":>10s}')
    print(f'    {"-"*20}  {"-"*10}  {"-"*10}  {"-"*10}  {"-"*10}')
    # Pool SHAP runtimes for relative computation
    shap_all = []
    for ds in datasets:
        shap_all.extend(runtime_per_inst.get((ds, 'SHAP'), []))
    shap_mean = float(np.mean(shap_all)) if shap_all else None

    for method in all_methods:
        all_rts = []
        for ds in datasets:
            all_rts.extend(runtime_per_inst.get((ds, method), []))
        if all_rts:
            m_mean = float(np.mean(all_rts))
            m_med = float(np.median(all_rts))
            rel_mean = m_mean / shap_mean if shap_mean else float('nan')
            rel_med = m_med / shap_mean if shap_mean else float('nan')
            print(f'    {method:20s}  {m_mean:10.2f}  {m_med:10.2f}  '
                  f'{rel_mean:10.2f}x  {rel_med:10.2f}x')

    # ================================================================
    # 3. Fidelity gap: self-reported vs computed (Anchors + LORESA)
    # ================================================================
    print('\n' + '=' * 80)
    print('3. FIDELITY GAP — Self-reported vs computed on training data')
    print('=' * 80)

    ds_gaps = {ds: {'precision': [], 'coverage': []} for ds in datasets}
    for ds in datasets:
        instances = data[ds]
        ds_fid = fidelity.get(ds, {})

        for method_name in ('Anchors', 'LORESA'):
            reported_precs, reported_covs = [], []
            for inst_data in instances.values():
                mdata = inst_data['methods'].get(method_name)
                if mdata is None:
                    continue
                run_meta = mdata.get('run_meta', {})
                for run_id, rmeta in run_meta.items():
                    raw = rmeta.get('raw')
                    # Anchors: precision/coverage inside the raw dict
                    if isinstance(raw, dict):
                        rp = raw.get('precision')
                        rc = raw.get('coverage')
                        if rp is not None:
                            if isinstance(rp, list) and rp:
                                reported_precs.append(float(rp[-1]))
                            elif isinstance(rp, (int, float)):
                                reported_precs.append(float(rp))
                        if rc is not None:
                            if isinstance(rc, list) and rc:
                                reported_covs.append(float(rc[-1]))
                            elif isinstance(rc, (int, float)):
                                reported_covs.append(float(rc))
                    # LORESA: fidelity stored as top-level field in run_meta
                    lore_fid = rmeta.get('fidelity')
                    if lore_fid is not None:
                        reported_precs.append(float(lore_fid))

            computed = ds_fid.get(method_name, {})
            comp_prec = computed.get('precision')
            comp_cov = computed.get('coverage')

            if not reported_precs and not reported_covs:
                continue

            rep_prec_mean = float(np.mean(reported_precs)) if reported_precs else None
            rep_cov_mean = float(np.mean(reported_covs)) if reported_covs else None

            print(f'\n  {ds} / {method_name} (n={len(reported_precs)} rules):')
            if rep_prec_mean is not None and comp_prec is not None:
                gap_p = rep_prec_mean - comp_prec
                print(f'    Precision:  reported={rep_prec_mean:.4f}  '
                      f'computed={comp_prec:.4f}  gap={gap_p:+.4f}')
                ds_gaps[ds]['precision'].append(gap_p)
            if rep_cov_mean is not None and comp_cov is not None:
                gap_c = rep_cov_mean - comp_cov
                print(f'    Coverage:   reported={rep_cov_mean:.4f}  '
                      f'computed={comp_cov:.4f}  gap={gap_c:+.4f}')
                ds_gaps[ds]['coverage'].append(gap_c)

    # Mean/median gaps across datasets
    all_prec_gaps = [g for ds in datasets for g in ds_gaps[ds]['precision']]
    all_cov_gaps = [g for ds in datasets for g in ds_gaps[ds]['coverage']]
    if all_prec_gaps or all_cov_gaps:
        print(f'\n  Across all datasets/methods:')
        if all_prec_gaps:
            print(f'    Precision gap: mean={np.mean(all_prec_gaps):+.4f}  '
                  f'median={np.median(all_prec_gaps):+.4f}')
        if all_cov_gaps:
            print(f'    Coverage gap:  mean={np.mean(all_cov_gaps):+.4f}  '
                  f'median={np.median(all_cov_gaps):+.4f}')

    print('\n' + '=' * 80)


if __name__ == '__main__':
    main()
