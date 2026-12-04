import copy
import json
import math
import os
import time
import traceback

import numpy as np
import torch

from explain.explain_utils import SingleValueOutputWrapper
from explain.methods import get_explain_fn
from utils.enums import ExplainSampling, Tasks
from utils.model_processing import set_random_seed


def _run_single_method(run_number, exp_method_fn, exp_method_fn_name, model, config,
                       xy_to_explain, background_pool, n_background, unusable_indices,
                       activate_thresholding, retry_item, retry_v_update,
                       time_to_explain=None, label_to_explain=None, exp_idx=None):
    """Run one explanation method for one seed. Caller must set random seed beforehand."""

    # Sample a fresh background dataset for this seed
    x_bg, y_bg = get_background(background_pool, n_background, unusable_indices=unusable_indices)
    xy_background = {'x': x_bg, 'y': y_bg}

    # Apply task-specific background transforms
    if Tasks.IS_REGRESSION(config['task']):
        model.activate_thresholding = activate_thresholding
        if activate_thresholding:
            xy_background = {'x': xy_background['x'], 'y': model(xy_background['x']).argmax(-1)}
        if time_to_explain is not None and xy_background['y'].ndim > 1:
            xy_background = {'x': xy_background['x'], 'y': xy_background['y'][:, time_to_explain]}
    if Tasks.IS_MULTICLASS(config['task']):
        xy_background = {'x': xy_background['x'], 'y': model({'x': xy_background['x']}).argmax(-1)}
    if config['task'] == Tasks.MULTILABEL_BINARY and label_to_explain is not None:
        xy_background = {'x': xy_background['x'], 'y': xy_background['y'][:, :, label_to_explain]}

    try:
        model.output_type = 'np'
        if model.config['model_type'] != 'sklearn':
            model.eval()

        inst_tag = f" inst {exp_idx}" if exp_idx is not None else ""
        print(f"INFO - Starting {exp_method_fn_name}{inst_tag} (seed {run_number})")
        succeeded = False
        n_fails = 0

        local_config = copy.copy(config)

        while not succeeded and n_fails < config['max_n_fail_retry']:
            start_time = time.time()

            raw_exp, succeeded = exp_method_fn(
                model=model,
                explanation_config=local_config,
                xy_to_explain=xy_to_explain,
                xy_background=xy_background
            )

            end_time = time.time()

            if not succeeded:
                n_fails += 1
                if retry_item is None:
                    break

                if isinstance(retry_item, tuple):
                    print(f"FAIL for method {exp_method_fn_name} run {run_number}. Retrying with:")
                    for item, update in zip(retry_item, retry_v_update):
                        print(f"Now using {item} -> {local_config[item] + update}")
                        local_config[item] += update
                else:
                    updated_val = local_config[retry_item] + retry_v_update
                    local_config[retry_item] = updated_val
                    print(f"FAIL for method {exp_method_fn_name} run {run_number}. Retrying with {retry_item}={updated_val}")


        import gc
        gc.collect()

        result = {
            'run_number': run_number,
            'success': succeeded,
            'raw_exp': raw_exp,
            'runtime_s': (end_time - start_time),
            'n_fails': n_fails,
        }
        np_seed_state = np.random.get_state()[1][0]
        print(f"Runtime for {exp_method_fn_name}{inst_tag} seed {run_number}: {end_time - start_time:.2f}s | np_seed_check={np_seed_state}")

        model.eval()
        return result

    except Exception as ex:
        print(f"ERROR! Explanation method {exp_method_fn_name} run {run_number} failed with error {traceback.format_exc()}")
        return {
            'run_number': run_number,
            'success': False,
            'error': str(ex),
        }


def _explain_instance_single_seed(model, config, resolved_methods, xy_to_explain, background_pool,
                                  n_background, unusable_indices, run_number, exp_idx=None,
                                  time_to_explain=None, label_to_explain=None):
    """Run all explanation methods for one instance, one seed. Caller sets the random seed."""
    by_method_results = {}

    for exp_method_fn_name, exp_method_fn, activate_thresholding, retry_item, retry_v_update in resolved_methods:
        if Tasks.IS_MULTICLASS(config['task']) and label_to_explain is not None:
            model.set_dim2_to_explain(label_to_explain)
        else:
            model.set_dim2_to_explain(-1)

        result = _run_single_method(
            run_number=run_number,
            exp_method_fn=exp_method_fn, exp_method_fn_name=exp_method_fn_name,
            model=model, config=config, xy_to_explain=xy_to_explain,
            background_pool=background_pool, n_background=n_background,
            unusable_indices=unusable_indices, activate_thresholding=activate_thresholding,
            retry_item=retry_item, retry_v_update=retry_v_update,
            time_to_explain=time_to_explain, label_to_explain=label_to_explain,
            exp_idx=exp_idx,
        )
        by_method_results[exp_method_fn_name] = result

    return by_method_results


def _sample_top10_remaining90(scores, n_half, exclude=None):
    """Return (n_half indices sampled at random from the top 10% of `scores`,
    n_half indices sampled at random from the remaining 90%), skipping indices in `exclude`."""
    order = scores.argsort()
    n_top10 = round(scores.shape[0] * 0.10)
    picks = []
    for pool_name, pool in (('top 10%', order[-n_top10:]), ('remaining 90%', order[:-n_top10])):
        if exclude:
            pool = pool[~torch.isin(pool, torch.tensor(exclude, dtype=pool.dtype))]
        if pool.shape[0] < n_half:
            raise ValueError(f"Cannot sample {n_half} instances from the {pool_name} pool: "
                             f"only {pool.shape[0]} available")
        picks.append(pool[torch.randperm(pool.shape[0])[:n_half]])
    return picks[0], picks[1]


def sample_locs_to_explain(config, avail_explain_data, unusable_locs=[], model=None, **kwargs):
    strat = config['sample_strategy']

    n_samples = config['n_to_explain']

    idx_time_to_explain = None
    classes_to_explain = None

    if strat == ExplainSampling.BALANCE_90_10:
        # Paper: regression -- half of the instances are sampled at random from the top 10% of
        # predicted scores and half from the remaining 90%. Classification -- ceil(n / n_classes)
        # instances per class; within each class, half are sampled at random from the top 10% of
        # predicted class scores and half from the remaining 90%. Sequence tasks have one predicted
        # score per (instance, timepoint), so (instance, timepoint) pairs are sampled.
        outputs = kwargs['raw_train_x_preds']
        task = config['task']

        if task in (Tasks.REGRESSION, Tasks.SEQUENCE_REGRESSION):
            chosen = torch.concatenate(
                _sample_top10_remaining90(outputs.reshape(-1), n_samples // 2, exclude=None), dim=0).to(int)
            if task == Tasks.SEQUENCE_REGRESSION:
                n_time = outputs.shape[-2]
                idx_inst_to_explain = chosen // n_time
                idx_time_to_explain = chosen % n_time
            else:
                idx_inst_to_explain = chosen

        elif task in (Tasks.BINARY, Tasks.MULTILABEL_BINARY) or Tasks.IS_MULTICLASS(task):
            if task == Tasks.MULTILABEL_BINARY:
                outputs = outputs.squeeze()  # (N, n_labels, 2)
                n_classes = outputs.shape[1]
                class_scores = [outputs[:, c, -1].reshape(-1) for c in range(n_classes)]
            else:
                n_classes = outputs.shape[-1]  # (N, T, n_classes); T = 1 for non-sequence tasks
                class_scores = [outputs[:, :, c].reshape(-1) for c in range(n_classes)]
            n_half = math.ceil(n_samples / n_classes) // 2
            print(f"INFO - Sampling {2 * n_half} instances for each of {n_classes} classes")

            chosen_flat, chosen_classes = [], []
            for c in range(n_classes):
                picks = torch.concatenate(
                    _sample_top10_remaining90(class_scores[c], n_half, exclude=chosen_flat), dim=0)
                chosen_flat += picks.tolist()
                chosen_classes += [c] * picks.shape[0]
            chosen = torch.tensor(chosen_flat, dtype=torch.long)

            if Tasks.IS_MULTICLASS(task):
                n_time = outputs.shape[-2]
                idx_inst_to_explain = chosen // n_time
                idx_time_to_explain = chosen % n_time
                classes_to_explain = torch.tensor(chosen_classes, dtype=torch.long)
            elif task == Tasks.MULTILABEL_BINARY:
                idx_inst_to_explain = chosen
                classes_to_explain = torch.tensor(chosen_classes, dtype=torch.long)
            else:  # BINARY: the wrapper explains the model's positive-class output
                idx_inst_to_explain = chosen

        else:
            raise NotImplementedError()

        n_unique = len(set(idx_inst_to_explain.tolist()))
        print(f"INFO - Selected {len(idx_inst_to_explain)} instances from {n_unique} unique locs")

    else:
        raise NotImplementedError()

    if isinstance(idx_inst_to_explain, torch.Tensor):
        idx_inst_to_explain = idx_inst_to_explain.cpu().numpy()
    if isinstance(idx_time_to_explain, torch.Tensor):
        idx_time_to_explain = idx_time_to_explain.cpu().numpy()
    if isinstance(classes_to_explain, torch.Tensor):
        classes_to_explain = classes_to_explain.cpu().numpy()

    exp_x = avail_explain_data['x'][idx_inst_to_explain]
    exp_y = avail_explain_data['y'][idx_inst_to_explain.squeeze()]
    inst_to_explain = {'x': exp_x, 'y': exp_y}
    return inst_to_explain, idx_inst_to_explain, idx_time_to_explain, classes_to_explain


def get_background(background_data, n_background, balance_targets=None, unusable_indices=[], config=None):
    x_data = background_data['x']
    y_data = background_data['y']

    if balance_targets is None:
        base_indices = np.arange(x_data.shape[0])
        usable_indices = [x for x in base_indices if x not in unusable_indices]
        idxs = np.random.choice(usable_indices, size=n_background, replace=False)
        return x_data[idxs], y_data[idxs]
    else:
        raise NotImplementedError


def generate_explanations(model, config, train_data=None, val_data=None, test_data=None,
                          explain_indices=None, explain_locs=None):
    background_data_type = config['background_data_type']
    if background_data_type == 'train':
        avail_background_data = train_data
    elif background_data_type == 'val':
        avail_background_data = val_data
    elif background_data_type == 'test':
        avail_background_data = test_data
    else:
        raise NotImplementedError()

    explained_data_type = config['explained_data_type']
    if explained_data_type == 'train':
        avail_explain_data = train_data
    elif explained_data_type == 'val':
        avail_explain_data = val_data
    elif explained_data_type == 'test':
        avail_explain_data = test_data
    else:
        raise NotImplementedError()

    # GPU optimizations for explanations (TF32/cuDNN — same as training)
    if 'cuda' in str(config.get('device', '')):
        torch.backends.cudnn.benchmark = config.get('cudnn_benchmark', True)
        if config.get('allow_tf32', True):
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

    if model.config['model_type'] == 'torch' and config.get('explain_compile', False):
        try:
            model = torch.compile(model)
            print("INFO - Compiled model with torch.compile() for explanations")
        except Exception as e:
            print(f"WARNING - torch.compile() failed ({e}), continuing without compilation.")

    wrappedmodel = SingleValueOutputWrapper(model, config)
    if model.config['model_type'] == 'torch':
        wrappedmodel.input_type = 'torch'

    wrappedmodel.eval()
    wrappedmodel.to(config['device'])
    wrappedmodel.device = config['device']

    if model.config['model_type'] == 'torch':
        # Microbatch to avoid huge intermediate tensors (e.g. MiniROCKET PPV broadcast)
        chunk_size = config.get('svow_batch_size', 7000)
        all_x = avail_explain_data['x'].astype(np.float32)
        chunks = []
        with torch.no_grad():
            for i in range(0, all_x.shape[0], chunk_size):
                chunk_tensor = torch.from_numpy(all_x[i:i + chunk_size]).to(config['device'])
                chunks.append(wrappedmodel.model({'x': chunk_tensor}).cpu())
                del chunk_tensor
            torch.cuda.empty_cache()
        raw_preds = torch.cat(chunks, dim=0)  # CPU tensor
        del chunks
    else:
        raw_preds = wrappedmodel.model({'x': avail_explain_data['x']})
    if isinstance(raw_preds, np.ndarray):
        raw_preds = torch.from_numpy(raw_preds)
    elif isinstance(raw_preds, torch.Tensor) and raw_preds.is_cuda:
        raw_preds = raw_preds.cpu()

    if wrappedmodel._is_multiclass:
        probe = raw_preds.detach().cpu().numpy()
        if wrappedmodel._is_sequence:
            probe = probe[:, 0, :]
        else:
            probe = probe.squeeze(1)
        needs_sm = not np.allclose(probe.sum(axis=-1), 1.0, atol=1e-2)
        wrappedmodel.needs_softmax = needs_sm
        if needs_sm:
            print(f"  Model outputs logits (not probabilities) — softmax will be applied in wrapper")

    if explain_locs is not None:
        # Bypass sample_locs_to_explain entirely — use raw (loc, timepoint) pairs directly
        locs_to_explain = np.array([loc for loc, tp in explain_locs], dtype=int)
        tp_values = [tp for loc, tp in explain_locs]
        times_to_explain = np.array(tp_values, dtype=int) if tp_values[0] is not None else None

        samples_to_explain = {
            'x': avail_explain_data['x'][locs_to_explain],
            'y': avail_explain_data['y'][locs_to_explain],
        }

        # Derive classes_to_explain from model predictions for multiclass/multilabel tasks
        if Tasks.IS_MULTICLASS(config['task']) and times_to_explain is not None:
            classes_to_explain = np.array([
                raw_preds[loc, tp, :].argmax().item()
                for loc, tp in zip(locs_to_explain, times_to_explain)
            ], dtype=int)
        elif Tasks.IS_MULTICLASS(config['task']):
            classes_to_explain = np.array([
                raw_preds[loc].squeeze().argmax().item()
                for loc in locs_to_explain
            ], dtype=int)
        elif config['task'] == Tasks.MULTILABEL_BINARY:
            # Pick the label with the highest predicted positive-class probability
            classes_to_explain = np.array([
                raw_preds[loc].squeeze()[:, -1].argmax().item()
                for loc in locs_to_explain
            ], dtype=int)
        else:
            classes_to_explain = None

        print(f"INFO - explain_locs: directly explaining {len(locs_to_explain)} raw locs for {config['ds_display_name']}")
    else:
        (samples_to_explain,
         locs_to_explain,
         times_to_explain,
         classes_to_explain) = sample_locs_to_explain(
            config,
            avail_explain_data,
            model=wrappedmodel,
            raw_train_x_preds=raw_preds
        )

        print(f"BEFORE - There are {len(locs_to_explain)} total instances to explain for {config['ds_display_name']}")

        if explain_indices is not None:
            samples_to_explain = {k: v[explain_indices] for k, v in samples_to_explain.items()}
            locs_to_explain = locs_to_explain[explain_indices]
            times_to_explain = times_to_explain[explain_indices] if times_to_explain is not None else None
            classes_to_explain = classes_to_explain[explain_indices] if classes_to_explain is not None else None

    print(f"INFO - Indices to explain are: {locs_to_explain.tolist()}")
    unusable_indices = []
    if explained_data_type == background_data_type:
        unusable_indices = locs_to_explain
        assert len(unusable_indices) != len(avail_explain_data['x']), (
            f"FATAL! Using {explained_data_type} for both background and to-explain data, "
            f"but there are not enough instances to have separate sets. "
            f"Explaining {len(unusable_indices)} instances out of {len(avail_explain_data['x'])}")

    n_background = config['n_background']
    n_repeats = config['n_repeats']
    n_jobs = config.get('num_parallel_configs', 1)

    # Pre-resolve explanation functions once (avoids repeated get_explain_fn per instance)
    resolved_methods = []
    for method_name in config['explanation_methods']:
        try:
            exp_method_fn, activate_thresholding, retry_item, retry_v_update = get_explain_fn(method_name, config=config)
            resolved_methods.append((method_name, exp_method_fn, activate_thresholding, retry_item, retry_v_update))
        except Exception as ex:
            print(f"ERROR - Could not find or load explanation method {method_name}. Exception is: {traceback.format_exc()}")

    # Pre-build per-instance args (model wrapper copy + xy data) so threads don't share mutable state
    instance_args = []
    for exp_idx in range(len(locs_to_explain)):
        example_loc = locs_to_explain[exp_idx]
        time_to_explain = times_to_explain[exp_idx] if times_to_explain is not None else None
        label_to_explain = classes_to_explain[exp_idx].item() if classes_to_explain is not None else None

        x_to_explain = samples_to_explain['x'][exp_idx:exp_idx + config['explanation_batch_size']]
        y_to_explain = samples_to_explain['y'][exp_idx:exp_idx + config['explanation_batch_size']]

        xy_to_explain = {'x': x_to_explain, 'y': y_to_explain}

        # Create a lightweight wrapper copy for this instance (shares underlying model)
        inst_model = copy.copy(wrappedmodel)
        inst_model.set_dim1_to_explain(-1)
        inst_model.set_dim2_to_explain(-1)

        if config['task'] == Tasks.MULTILABEL_BINARY:
            inst_model.set_dim1_to_explain(label_to_explain)
            xy_to_explain = {'x': x_to_explain, 'y': y_to_explain[:, :, label_to_explain]}

        if Tasks.IS_SEQUENCE(config['task']):
            inst_model.set_dim1_to_explain(time_to_explain)
            inst_model.set_dim2_to_explain(label_to_explain)

        if Tasks.IS_REGRESSION(config['task']):
            if time_to_explain is not None:
                xy_to_explain = {'x': x_to_explain, 'y': y_to_explain[:, time_to_explain]}
            y_median = get_thresholds_median(inst_model, config, preds=raw_preds)
            inst_model.set_regression_threshold(y_median)

        if time_to_explain is None:
            xy_to_explain['gt_y_to_explain'] = avail_explain_data['y'][locs_to_explain[exp_idx]]
        else:
            xy_to_explain['gt_y_to_explain'] = avail_explain_data['y'][locs_to_explain[exp_idx], time_to_explain]

        instance_args.append({
            'exp_idx': exp_idx,
            'example_loc': example_loc,
            'time_to_explain': time_to_explain,
            'label_to_explain': label_to_explain,
            'xy_to_explain': xy_to_explain,
            'inst_model': inst_model,
        })

    # raw_preds is no longer needed — free GPU memory before explanation loop
    del raw_preds
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print(f"INFO - GPU memory before explanations: {torch.cuda.memory_allocated() / 1024**3:.2f} GB allocated, "
              f"{torch.cuda.memory_reserved() / 1024**3:.2f} GB reserved")

    # Outer loop: seeds (sequential) — Inner loop: instances (parallel threads)
    # Each seed sets the random state once, then all instances run in parallel.
    # Thread interleaving within a seed is acceptable; what matters is each seed
    # starts from a deterministic state.
    per_instance_explanations = {}
    use_parallel = n_jobs > 1 and len(instance_args) > 1

    for run_number in range(n_repeats):
        new_seed_val = set_random_seed(config['random_seed'], run_number)
        print(f"INFO - Seed repeat {run_number}/{n_repeats} (parallel_instances={use_parallel}, n_jobs={n_jobs})")

        def _run_instance(inst, _run_number=run_number):
            try:
                print(f"INFO - Explaining instance {inst['exp_idx']}/{len(instance_args)} (seed {_run_number})")
                return inst['exp_idx'], _explain_instance_single_seed(
                    model=inst['inst_model'], config=config,
                    resolved_methods=resolved_methods,
                    xy_to_explain=inst['xy_to_explain'],
                    background_pool=avail_background_data, n_background=n_background,
                    unusable_indices=unusable_indices, run_number=_run_number,
                    exp_idx=inst['exp_idx'],
                    time_to_explain=inst['time_to_explain'],
                    label_to_explain=inst['label_to_explain'],
                )
            except Exception as ex:
                print(f"FATAL! Explaining instance {inst['exp_idx']} seed {_run_number} failed: {traceback.format_exc()}")
                return inst['exp_idx'], {}

        if use_parallel:
            from concurrent.futures import ThreadPoolExecutor
            n_workers = min(n_jobs, len(instance_args))
            with ThreadPoolExecutor(max_workers=n_workers) as executor:
                futures = []
                for inst in instance_args:
                    futures.append(executor.submit(_run_instance, inst) )
                seed_results = [f.result() for f in futures]
        else:
            seed_results = []
            for inst in instance_args: 
                seed_results.append(_run_instance(inst) )

        # Merge this seed's results into per_instance_explanations
        for exp_idx, method_results in seed_results:
            inst = instance_args[exp_idx]
            if exp_idx not in per_instance_explanations:
                per_instance_explanations[exp_idx] = {
                    'exp_loc': inst['example_loc'],
                    'exp_timepoint': inst['time_to_explain'],
                    'exp_label': inst['label_to_explain'],
                    'explanation_methods_used': [],
                    'raw_explanation_outputs': {},
                    'orig_instance': inst['xy_to_explain'],
                }
            pkg = per_instance_explanations[exp_idx]
            for method_name, result in method_results.items():
                if method_name not in pkg['raw_explanation_outputs']:
                    pkg['raw_explanation_outputs'][method_name] = {}
                    if method_name not in pkg['explanation_methods_used']:
                        pkg['explanation_methods_used'].append(method_name)
                if result.get('success', False):
                    pkg['raw_explanation_outputs'][method_name][run_number] = {
                        'raw_exp': result['raw_exp'],
                        'runtime_s': result['runtime_s'],
                        'max_mem_MB': '0',
                        'n_fails': result['n_fails'],
                    }

        import gc
        gc.collect()

        # Save intermediate progress after each seed pass
        save_explanations(per_instance_explanations, config['experiment_name'], config)
        print(f"INFO - Saved intermediate results after seed {new_seed_val} for run{run_number}/{n_repeats}")

    return per_instance_explanations


COUNTERFACTUAL_METHODS = {'CoMTE', 'DiCE', 'TSEvo'}
RULE_METHODS = {'Anchors', 'LORESA'}


def _raw_exp_to_binary_mask(method_name, raw_exp, orig_x, feature_names=None):
    """Convert a raw explanation to a binary mask with the same shape as orig_x.

    Counterfactual methods (CoMTE, DiCE, TSEvo):
        1.0 for every timepoint of features that differ from the original.
    Rule-based methods (Anchors, LORESA):
        1.0 at the specific (timepoint, feature) referenced in each rule.
    Returns None for unsupported methods or unparseable explanations.
    """
    if method_name in COUNTERFACTUAL_METHODS:
        cf = raw_exp
        if isinstance(cf, dict) and 'exp' in cf:
            cf = cf['exp']
        if not isinstance(cf, np.ndarray):
            return None
        if cf.ndim == 2:  # TSEvo returns (time, features)
            cf = cf[np.newaxis, ...]
        if cf.shape[1:] != orig_x.shape[1:]:
            return None
        cf = cf[:orig_x.shape[0]]
        mask = (np.abs(cf - orig_x) > 1e-6)
        return mask.astype(np.float32)

    elif method_name == 'Anchors':
        if not isinstance(raw_exp, dict) or 'features' not in raw_exp:
            return None
        n_features = orig_x.shape[-1]
        mask = np.zeros(orig_x.shape, dtype=np.float32)
        for flat_idx in raw_exp['features']:
            time_idx = flat_idx // n_features
            feat_idx = flat_idx % n_features
            if time_idx < orig_x.shape[1]:
                mask[:, time_idx, feat_idx] = 1.0
        return mask

    elif method_name == 'LORESA':
        # raw_exp can be a list (legacy) or a dict with 'premises' key (new format)
        premises = raw_exp
        if isinstance(raw_exp, dict):
            premises = raw_exp.get('premises')
        if not isinstance(premises, list):
            return None
        n_features = orig_x.shape[-1]
        n_timepoints = orig_x.shape[1]
        mask = np.zeros(orig_x.shape, dtype=np.float32)

        # Build lookup: flat column name -> (time_idx, feat_idx)
        # Matches naming convention in LORE.py: f"{name.lower().replace(' ','_')}_{t}"
        flat_lookup = {}
        if feature_names is not None:
            for t in range(n_timepoints):
                for f_idx, fname in enumerate(feature_names):
                    col_name = f"{fname.lower().replace(' ', '_')}_{t}"
                    flat_lookup[col_name] = (t, f_idx)

        for premise in premises:
            # Expression objects (live) have .variable; dicts (JSON) have 'attr'
            var_name = getattr(premise, 'variable', None)
            if var_name is None and isinstance(premise, dict):
                var_name = premise.get('attr')
            if var_name is None:
                continue

            if isinstance(var_name, (int, np.integer)):
                time_idx = var_name // n_features
                feat_idx = var_name % n_features
            elif isinstance(var_name, str) and var_name in flat_lookup:
                time_idx, feat_idx = flat_lookup[var_name]
            else:
                continue

            if time_idx < n_timepoints:
                mask[:, time_idx, feat_idx] = 1.0
        return mask

    return None


def _to_json_native(obj):
    """Convert an object to JSON-serializable native Python types."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, dict):
        return {str(k): _to_json_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_native(item) for item in obj]
    return obj


def _config_for_json(obj):
    """Recursively filter a config object for JSON serialization.

    Strips callables (e.g. raw_load_fn, y_transform_fn) and private keys
    (starting with '_') so the config can be embedded in the explanation JSON.
    """
    if isinstance(obj, dict):
        result = {}
        for k, v in obj.items():
            if isinstance(k, str) and k.startswith('_'):
                continue
            if callable(v):
                continue
            result[str(k)] = _config_for_json(v)
        return result
    if isinstance(obj, (list, tuple)):
        return [_config_for_json(item) for item in obj if not callable(item)]
    return _to_json_native(obj)


def save_explanations(all_exps_data, experiment_name, config):
    base_path = config['output_folder'] / f'{experiment_name}_explanations'
    os.makedirs(base_path.parent, exist_ok=True)

    arrays = {}
    metadata = {
        'experiment_name': experiment_name,
        'config': _config_for_json(config),
        'instances': {},
    }

    for exp_idx, inst_data in all_exps_data.items():
        inst_meta = {
            'loc': int(inst_data['exp_loc']) if inst_data['exp_loc'] is not None else None,
            'timepoint': int(inst_data['exp_timepoint']) if inst_data['exp_timepoint'] is not None else None,
            'label': int(inst_data['exp_label']) if inst_data['exp_label'] is not None else None,
            'methods': {}
        }
        for method, runs in inst_data['raw_explanation_outputs'].items():
            run_metas = {}
            orig_x = inst_data['orig_instance']['x']
            for run_id, run_data in runs.items():
                key = f'inst{exp_idx}_{method}_run{run_id}'
                raw = run_data['raw_exp']

                # LORESA: decompose {'premises': [...], 'fidelity': float}
                # into separate fields so raw stays a premises list
                loresa_fidelity = None
                if method == 'LORESA' and isinstance(raw, dict) and 'premises' in raw:
                    loresa_fidelity = raw.get('fidelity')
                    raw = raw['premises']

                if isinstance(raw, np.ndarray):
                    arrays[key] = raw
                elif isinstance(raw, dict) and 'exp' in raw:
                    arrays[key] = raw['exp']
                if method in COUNTERFACTUAL_METHODS or method in RULE_METHODS:
                    mask = _raw_exp_to_binary_mask(method, raw, orig_x,
                                                   feature_names=config.get('feature_names'))
                    if mask is not None:
                        arrays[f'{key}_mask'] = mask
                run_meta = {
                    'runtime_s': run_data.get('runtime_s'),
                    'max_mem_MB': run_data.get('max_mem_MB'),
                    'n_fails': run_data.get('n_fails', 0),
                }
                if loresa_fidelity is not None:
                    run_meta['fidelity'] = float(loresa_fidelity)
                # Promote budget_exhausted to top-level for easy access
                if isinstance(raw, dict) and raw.get('budget_exhausted'):
                    run_meta['budget_exhausted'] = True
                # Always persist the raw explanation dict/list in JSON
                # (covers Anchors, LORESA, and any future non-array methods)
                if isinstance(raw, dict):
                    run_meta['raw'] = _to_json_native(raw)
                elif isinstance(raw, list):
                    run_meta['raw'] = [_to_json_native(item) for item in raw]
                run_metas[str(run_id)] = run_meta
            inst_meta['methods'][method] = {
                'n_runs': len(runs),
                'runs': run_metas,
            }
        metadata['instances'][str(exp_idx)] = inst_meta

    np.savez_compressed(str(base_path) + '.npz', **arrays)
    with open(str(base_path) + '.json', 'w') as f:
        json.dump(metadata, f, indent=2, default=str)

    if config.get('save_zip', True):
        import zipfile
        npz_file = str(base_path) + '.npz'
        json_file = str(base_path) + '.json'
        timestamp = time.strftime('%H%M%S')
        zip_name = f'{experiment_name}_{timestamp}_explanations'
        zip_path = zip_name + '.zip'  # CWD so HTC Condor can transfer it
        # Delete the previous zip from this run (kept in config to avoid cross-job collisions)
        prev_zip = config.get('_prev_explanation_zip')
        if prev_zip and os.path.exists(prev_zip):
            try:
                os.remove(prev_zip)
            except OSError:
                pass
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
            for fpath in (npz_file, json_file):
                if os.path.exists(fpath):
                    zf.write(fpath, os.path.basename(fpath))
        config['_prev_explanation_zip'] = zip_path
        print(f"Zip archive created: {zip_path}")


def get_thresholds_median(model, config, preds):
    y_median = np.median(preds)
    return y_median
