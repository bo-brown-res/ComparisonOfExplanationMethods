import gc
import io
import json
import os
import re
import zipfile
import numpy as np

from analysis._shared import (
    ATTRIBUTION_METHODS, COUNTERFACTUAL_METHODS, RULE_METHODS, build_flat_lookup_2d,
)


def _peek_zip_config(zip_path):
    config = None
    array_shape = None
    try:
        with zipfile.ZipFile(zip_path, 'r') as zf:
            json_file, npz_file = _find_explanation_files(zf)
            if json_file is None:
                return None, None
            with zf.open(json_file) as f:
                metadata = json.load(f)
            config = metadata.get('config')
            if npz_file is not None:
                with zf.open(npz_file) as f:
                    npz = np.load(io.BytesIO(f.read()))
                    for key in npz.files:
                        if not key.endswith('_mask'):
                            array_shape = tuple(npz[key].shape)
                            break
                    npz.close()
    except Exception:
        pass
    return config, array_shape


def _dataset_fingerprint(config, array_shape):
    parts = []
    if config is not None:
        for key in ('raw_data_dir', 'load_path', 'data_load_path'):
            val = config.get(key)
            if val:
                parts.append(('data_src', os.path.basename(str(val))))
                break
        task = config.get('task')
        if task is not None:
            parts.append(('task', str(task)))
        for key in ('n_categories', 'sequence_length', 'num_features'):
            val = config.get(key)
            if val is not None:
                parts.append((key, val))
        preproc = config.get('preproc_config')
        if isinstance(preproc, dict):
            info = preproc.get('preproc_info', {})
            if isinstance(info, dict):
                for key in ('chunk_size', 'truncate_len', 'filter_len_x'):
                    val = info.get(key)
                    if val is not None:
                        parts.append((key, val))
    if not parts and array_shape is not None:
        parts.append(('shape', array_shape))
    return tuple(sorted(parts)) if parts else None


def _config_group_label(config, array_shape):
    if config is not None:
        for key in ('raw_data_dir', 'load_path', 'data_load_path'):
            val = config.get(key)
            if val:
                name = os.path.splitext(os.path.basename(str(val)))[0]
                if name:
                    return name
    if array_shape is not None:
        if len(array_shape) >= 3:
            return f'{array_shape[1]}tp_{array_shape[2]}feat'
        if len(array_shape) >= 2:
            return f'{array_shape[0]}tp_{array_shape[1]}feat'
    return 'unknown'


def _group_zips_by_config(exp_dir, zip_files):
    fp_to_zips = {}
    fp_to_info = {}

    for zip_name in zip_files:
        zip_path = os.path.join(exp_dir, zip_name)
        config, array_shape = _peek_zip_config(zip_path)
        fp = _dataset_fingerprint(config, array_shape)
        if fp is None:
            return {'': zip_files}, {'': None}
        fp_to_zips.setdefault(fp, []).append(zip_name)
        if fp not in fp_to_info:
            fp_to_info[fp] = (config, array_shape)

    if len(fp_to_zips) <= 1:
        fp = next(iter(fp_to_info)) if fp_to_info else None
        cfg = fp_to_info[fp][0] if fp else None
        return {'': zip_files}, {'': cfg}

    groups = {}
    group_configs = {}
    used_labels = set()
    for fp, zips in sorted(fp_to_zips.items(), key=lambda kv: kv[1][0]):
        config, array_shape = fp_to_info[fp]
        label = _config_group_label(config, array_shape)
        base_label = label
        counter = 2
        while label in used_labels:
            label = f'{base_label}_{counter}'
            counter += 1
        used_labels.add(label)
        groups[label] = zips
        group_configs[label] = config

    print(f"  Auto-grouped {len(zip_files)} zips into {len(groups)} datasets: "
          f"{', '.join(sorted(groups.keys()))}")
    return groups, group_configs


def load_explanations(base_folder):
    all_data = {}
    all_diagnostics = {}
    config_map = {}

    for experiment_type in sorted(os.listdir(base_folder)):
        exp_dir = os.path.join(base_folder, experiment_type)
        if not os.path.isdir(exp_dir):
            continue

        zip_files = [f for f in os.listdir(exp_dir) if f.endswith('.zip')]

        if zip_files:
            groups, group_configs = _group_zips_by_config(exp_dir, zip_files)
            for group_label, group_zips in sorted(groups.items()):
                group_exp_type = (f'{experiment_type}__{group_label}'
                                  if group_label else experiment_type)
                if group_exp_type not in all_data:
                    all_data[group_exp_type] = {}
                cfg = group_configs.get(group_label)
                if cfg and group_exp_type not in config_map:
                    config_map[group_exp_type] = cfg
                print(f"Loading {group_exp_type}: {len(group_zips)} zips...")
                diagnostics = []
                for zip_name in sorted(group_zips):
                    zip_path = os.path.join(exp_dir, zip_name)
                    _load_single_zip(zip_path, all_data[group_exp_type], diagnostics)
                all_diagnostics[group_exp_type] = diagnostics
                gc.collect()


    _print_load_report(all_diagnostics)
    _diagnose_outlier_locs(all_data)
    _print_summary(all_data)
    return all_data, config_map


def _find_explanation_files(zf):
    json_files = [n for n in zf.namelist() if n.endswith('_explanations.json')]
    npz_files = [n for n in zf.namelist() if n.endswith('_explanations.npz')]

    if not json_files or not npz_files:
        return None, None

    json_file = min(json_files, key=len)
    npz_file = min(npz_files, key=len)
    return json_file, npz_file


_KEY_PATTERN = re.compile(r'^inst(\d+)_(.+?)_run(\d+?)(_mask)?$')


def _load_single_zip(zip_path, experiment_dict, diagnostics):
    zip_name = os.path.basename(zip_path)
    diag = {'zip': zip_name, 'issues': []}

    with zipfile.ZipFile(zip_path, 'r') as zf:
        json_file, npz_file = _find_explanation_files(zf)
        if json_file is None:
            diag['issues'].append("No _explanations.json/.npz files found in zip")
            print(f"  WARNING: No explanation files found in {zip_path}, skipping.")
            diagnostics.append(diag)
            return

        with zf.open(json_file) as f:
            metadata = json.load(f)

        instances_meta = metadata.get('instances', {})
        n_instances = len(instances_meta)

        n_with_methods = sum(
            1 for inst in instances_meta.values()
            if inst.get('methods')
        )
        if n_instances > 0 and n_with_methods == 0:
            diag['issues'].append(
                f"JSON has {n_instances} instances but ALL have empty methods "
                f"(explanation run produced no results)"
            )

        with zf.open(npz_file) as f:
            npz_data = np.load(io.BytesIO(f.read()))
            array_keys = npz_data.files

            if n_with_methods > 0 and len(array_keys) == 0:
                diag['issues'].append("NPZ file is empty (0 arrays) despite methods in JSON")

            unparsed_keys = []
            parsed_arrays = {}
            for key in array_keys:
                m = _KEY_PATTERN.match(key)
                if not m:
                    unparsed_keys.append(key)
                    continue
                inst_idx = int(m.group(1))
                method = m.group(2)
                run_id = int(m.group(3))
                is_mask = m.group(4) is not None

                if inst_idx not in parsed_arrays:
                    parsed_arrays[inst_idx] = {}
                if method not in parsed_arrays[inst_idx]:
                    parsed_arrays[inst_idx][method] = {'runs': {}, 'masks': {}}

                if is_mask:
                    parsed_arrays[inst_idx][method]['masks'][run_id] = npz_data[key]
                else:
                    parsed_arrays[inst_idx][method]['runs'][run_id] = npz_data[key]

            if unparsed_keys:
                diag['issues'].append(
                    f"{len(unparsed_keys)} NPZ keys did not match expected pattern "
                    f"(first: {unparsed_keys[0]!r})"
                )

            npz_data.close()
            del npz_data

        mask_only_methods = set()
        for inst_idx, methods in parsed_arrays.items():
            for method_name, arrs in methods.items():
                if arrs['masks'] and not arrs['runs']:
                    mask_only_methods.add(method_name)
                    arrs['runs'] = arrs['masks']
        if mask_only_methods:
            diag['issues'].append(
                f"Mask-only data (no separate run arrays) for: "
                f"{', '.join(sorted(mask_only_methods))}. "
                f"Using masks as run arrays"
            )

        for inst_str, inst_meta in instances_meta.items():
            seq_idx = int(inst_str)  # sequential index within this job's zip
            exp_loc = inst_meta.get('loc')
            if exp_loc is None:
                diag['issues'].append(f"Instance {inst_str} has no 'loc' field, skipping")
                continue
            exp_loc = int(exp_loc)
            exp_tp = inst_meta.get('timepoint')
            inst_key = (exp_loc, int(exp_tp)) if exp_tp is not None else (exp_loc, None)

            if inst_key not in experiment_dict:
                experiment_dict[inst_key] = {
                    'loc': exp_loc,
                    'timepoint': exp_tp,
                    'label': inst_meta.get('label'),
                    'methods': {},
                    '_source_zips': set(),
                }
            experiment_dict[inst_key]['_source_zips'].add(zip_name)

            inst_arrays = parsed_arrays.get(seq_idx, {})

            for method_name, method_meta in inst_meta.get('methods', {}).items():
                method_entry = {
                    'n_runs': method_meta.get('n_runs', 0),
                    'runtime_s': method_meta.get('runtime_s'),
                    'runs': {},
                }

                per_run_meta = method_meta.get('runs', {})

                if method_name in inst_arrays:
                    method_entry['runs'] = inst_arrays[method_name]['runs']
                    masks = inst_arrays[method_name]['masks']
                    if masks:
                        method_entry['masks'] = masks

                if per_run_meta:
                    for run_id_str, run_info in per_run_meta.items():
                        run_id = int(run_id_str)
                        if run_id in method_entry['runs']:
                            pass  # array is already there
                        method_entry.setdefault('run_meta', {})[run_id] = run_info

                experiment_dict[inst_key]['methods'][method_name] = method_entry

    diagnostics.append(diag)


def _print_load_report(all_diagnostics):
    has_issues = any(
        d['issues']
        for diags in all_diagnostics.values()
        for d in diags
    )
    if not has_issues:
        return

    print("\n" + "=" * 70)
    print("LOAD ISSUES")
    print("=" * 70)

    for exp_type in sorted(all_diagnostics.keys()):
        issues_in_exp = [d for d in all_diagnostics[exp_type] if d['issues']]
        if not issues_in_exp:
            continue

        mask_only_methods = set()
        other_issues = []
        for diag in issues_in_exp:
            for issue in diag['issues']:
                if issue.startswith("Mask-only data"):
                    import re as _re
                    m = _re.search(r'for: (.+?)\.', issue)
                    if m:
                        for name in m.group(1).split(', '):
                            mask_only_methods.add(name.strip())
                else:
                    other_issues.append((diag['zip'], issue))

        if mask_only_methods or other_issues:
            print(f"\n  {exp_type}:")
        if mask_only_methods:
            print(f"    Mask-only data (using as runs): {', '.join(sorted(mask_only_methods))}")
        for zip_name, issue in other_issues:
            print(f"    {zip_name}: {issue}")

    print("=" * 70)


def _print_summary(all_data):
    print("\n" + "=" * 70)
    print("EXPLANATION DATA SUMMARY")
    print("=" * 70)

    for exp_type, instances in sorted(all_data.items()):
        n_instances = len(instances)
        all_methods = set()
        for inst in instances.values():
            all_methods.update(inst['methods'].keys())

        print(f"\n  {exp_type}: {n_instances} instances, {len(all_methods)} methods")
        for method in sorted(all_methods):
            has_data = []       # method present with loaded run arrays
            json_no_arrays = [] # method in JSON but 0 run arrays loaded
            not_present = []    # method not in this instance at all

            for inst_key, inst in sorted(instances.items(), key=lambda kv: kv[0]):
                if method not in inst['methods']:
                    not_present.append(inst_key)
                elif len(inst['methods'][method]['runs']) == 0:
                    json_no_arrays.append(inst_key)
                else:
                    has_data.append(inst_key)

            n_with = len(has_data)
            sample_inst = next(
                (inst for inst in instances.values()
                 if method in inst['methods'] and len(inst['methods'][method]['runs']) > 0),
                None
            )
            if sample_inst:
                m = sample_inst['methods'][method]
                n_runs = m['n_runs']
                sample_run = next(iter(m['runs'].values()), None)
                shape_str = f", shape={sample_run.shape}" if sample_run is not None else ""
                has_masks = 'masks' in m and len(m['masks']) > 0
                mask_str = " +masks" if has_masks else ""
                print(f"    {method}: {n_with}/{n_instances} instances, "
                      f"{n_runs} runs{shape_str}{mask_str}")
            else:
                print(f"    {method}: {n_with}/{n_instances} instances (no arrays loaded)")

            if json_no_arrays:
                locs = sorted(set(k[0] if isinstance(k, tuple) else k for k in json_no_arrays))
                idx_str = _format_index_ranges(locs)
                print(f"      -> {len(json_no_arrays)} had metadata entry but no explanation arrays "
                      f"(method likely failed or produced empty output): locs {idx_str}")
            if not_present:
                locs = sorted(set(k[0] if isinstance(k, tuple) else k for k in not_present))
                idx_str = _format_index_ranges(locs)
                print(f"      -> {len(not_present)} had no entry for this method: locs {idx_str}")

    print("=" * 70)


def _diagnose_outlier_locs(all_data):
    for exp_type, instances in sorted(all_data.items()):
        loc_methods = {}
        for inst_key, inst_data in instances.items():
            loc = inst_key[0] if isinstance(inst_key, tuple) else inst_key
            for method_name, mdata in inst_data['methods'].items():
                if mdata.get('runs'):
                    loc_methods.setdefault(loc, set()).add(method_name)

        if not loc_methods:
            continue

        all_methods = set()
        for methods in loc_methods.values():
            all_methods.update(methods)
        n_total = len(all_methods)
        if n_total < 2:
            continue

        threshold = n_total / 2
        outlier_locs = {loc for loc, methods in loc_methods.items()
                        if len(methods) < threshold}
        if not outlier_locs:
            continue

        if len(outlier_locs) > len(loc_methods) * 0.5:
            print(f"\n  SKIP outlier removal [{exp_type}]: {len(outlier_locs)}/{len(loc_methods)} "
                  f"locs below threshold — non-overlapping method coverage is expected")
            continue

        print(f"\n  OUTLIER LOCS [{exp_type}] ({n_total} methods, "
              f"threshold: >={threshold:.0f}):")
        for loc in sorted(outlier_locs):
            methods_present = sorted(loc_methods[loc])
            print(f"    loc {loc}: only {len(methods_present)}/{n_total} methods "
                  f"({', '.join(methods_present)})")

        to_remove = [k for k in instances
                      if (k[0] if isinstance(k, tuple) else k) in outlier_locs]
        for k in to_remove:
            del instances[k]
        print(f"    Removed {len(to_remove)} outlier instances, "
              f"{len(instances)} remain")


def validate_instance_consistency(all_data):
    errors = []

    for exp_type, instances in sorted(all_data.items()):
        method_instances = {}
        for inst_key, inst in instances.items():
            for method_name, mdata in inst['methods'].items():
                if mdata['runs']:  # only count instances with actual arrays
                    method_instances.setdefault(method_name, set()).add(inst_key)

        if len(method_instances) < 2:
            continue

        methods = sorted(method_instances.keys())
        largest_method = max(methods, key=lambda m: len(method_instances[m]))
        largest_set = method_instances[largest_method]
        master_set = set().union(*method_instances.values())

        if master_set != largest_set:
            overlap_ratio = len(largest_set) / len(master_set)
            if overlap_ratio < 0.5:
                print(f"  SKIP consistency [{exp_type}]: methods have mostly disjoint "
                      f"instance sets ({len(largest_set)}/{len(master_set)} overlap ratio "
                      f"= {overlap_ratio:.1%})")
                continue

            conflicting = []
            for method in methods:
                extra = method_instances[method] - largest_set
                if extra:
                    locs = sorted(set(k[0] if isinstance(k, tuple) else k for k in extra))
                    conflicting.append(
                        f"    {method} has {len(extra)} instances not in "
                        f"{largest_method}: locs {_format_index_ranges(locs)}")
            errors.append(
                f"  {exp_type}: methods were computed on DIFFERENT instance sets!\n"
                f"    {largest_method} ({len(largest_set)} instances) is the largest.\n"
                + "\n".join(conflicting))
            continue  # skip the warning for this exp_type since it's an error

        incomplete = []
        for method in methods:
            missing = largest_set - method_instances[method]
            if missing:
                locs = sorted(set(k[0] if isinstance(k, tuple) else k for k in missing))
                incomplete.append(
                    f"    {method}: {len(method_instances[method])}/{len(largest_set)} "
                    f"instances (missing locs {_format_index_ranges(locs)})")
        if incomplete:
            print(f"  WARNING [{exp_type}]: some methods have incomplete instance coverage "
                  f"(subsets of {largest_method}'s {len(largest_set)} instances):")
            for line in incomplete:
                print(line)

    if errors:
        raise ValueError(
            "Instance consistency check FAILED — methods were computed on "
            "different instance sets:\n\n" + "\n\n".join(errors) + "\n\n"
            "All explanation methods within a dataset must be computed on the "
            "same set of instances. Check that all jobs used the same config/seed."
        )

    print("Instance consistency check PASSED: all methods use consistent instance sets.")


def _format_index_ranges(indices):
    if not indices:
        return ""
    indices = sorted(indices)
    ranges = []
    start = indices[0]
    end = start
    for i in indices[1:]:
        if i == end + 1:
            end = i
        else:
            ranges.append(f"{start}-{end}" if end > start else str(start))
            start = end = i
    ranges.append(f"{start}-{end}" if end > start else str(start))
    result = ", ".join(ranges)
    if len(result) > 120:
        return result[:117] + "..."
    return result


def reconstruct_rule_masks(all_data, feature_names_map):
    total_fixed = 0

    for exp_type, instances in all_data.items():
        feature_names = feature_names_map.get(exp_type)
        if feature_names is None:
            continue

        for inst_key, inst_data in instances.items():
            mdata = inst_data['methods'].get('LORESA')
            if mdata is None:
                continue

            run_meta = mdata.get('run_meta', {})
            if not run_meta:
                continue

            sample_arr = next(iter(mdata['runs'].values()), None)
            if sample_arr is None:
                continue
            mask_shape = sample_arr.shape  # e.g. (1, 48, 17)
            n_timepoints = mask_shape[1] if len(mask_shape) >= 3 else mask_shape[0]
            n_features = mask_shape[-1]

            flat_lookup = build_flat_lookup_2d(n_timepoints, feature_names)

            for run_id, run_arr in list(mdata['runs'].items()):
                if np.any(run_arr != 0):
                    continue

                rmeta = run_meta.get(run_id) or run_meta.get(str(run_id))
                if rmeta is None:
                    continue
                raw = rmeta.get('raw')
                if not isinstance(raw, list):
                    continue

                mask = np.zeros(mask_shape, dtype=np.float32)
                n_set = 0
                for premise in raw:
                    attr = premise.get('attr') if isinstance(premise, dict) else None
                    if attr is None:
                        continue
                    coords = flat_lookup.get(attr)
                    if coords is None:
                        continue
                    t_idx, f_idx = coords
                    if t_idx < n_timepoints:
                        mask[:, t_idx, f_idx] = 1.0
                        n_set += 1

                if n_set > 0:
                    mdata['runs'][run_id] = mask
                    if 'masks' in mdata:
                        mdata['masks'][run_id] = mask
                    total_fixed += 1

    if total_fixed > 0:
        print(f"  Reconstructed {total_fixed} LORESA masks from JSON premises")


def recompute_counterfactual_masks(all_data, test_data_map):
    """Recompute counterfactual binary masks from raw CF arrays and original instances.

    For each counterfactual method run, the mask is set to 1.0 where the
    counterfactual and original differ by more than 1e-6 at each
    (batch, timepoint, feature) cell.
    """
    from analysis._shared import COUNTERFACTUAL_METHODS

    total_fixed = 0
    for exp_type, instances in all_data.items():
        test_x = test_data_map.get(exp_type)
        if test_x is None:
            continue

        for inst_key, inst_data in instances.items():
            loc = inst_data.get('loc')
            if loc is None or loc >= len(test_x):
                continue
            orig_x = test_x[loc]

            for method_name, mdata in inst_data['methods'].items():
                if method_name not in COUNTERFACTUAL_METHODS:
                    continue
                for run_id, cf_arr in mdata.get('runs', {}).items():
                    cf = cf_arr
                    if cf.ndim == 2:
                        cf = cf[np.newaxis, ...]
                    orig = orig_x
                    if orig.ndim == 2:
                        orig = orig[np.newaxis, ...]
                    cf = cf[:orig.shape[0]]
                    if cf.shape != orig.shape:
                        continue
                    mask = (np.abs(cf - orig) > 1e-6).astype(np.float32)
                    mdata.setdefault('masks', {})[run_id] = mask
                    total_fixed += 1

    if total_fixed > 0:
        print(f"  Recomputed {total_fixed} counterfactual masks at feature-timepoint level")


def changed_features(mask, threshold_pct=100.0):
    """Per-feature boolean: did this feature change in >threshold_pct of its timepoints?

    This is the single definition of "a feature was changed" used by the analysis.
    At threshold_pct=100 a feature counts only if EVERY timepoint of it changed; at
    80 it counts if more than 80% did.  Returns a (F,) bool array, or None when the
    mask has no timepoints.
    """
    sq = mask.squeeze(0) if mask.ndim == 3 else mask  # (T, F)
    n_timepoints = sq.shape[0]
    if n_timepoints == 0:
        return None
    changed = (np.abs(sq) > 1e-6)  # (T, F)
    pct_per_feature = changed.sum(axis=0) / n_timepoints  # (F,)
    return pct_per_feature > (threshold_pct / 100.0)


def filter_all_change_counterfactuals(all_data, threshold_pct=100.0):
    """Remove counterfactual runs where every feature is heavily modified.

    For each feature, compute the percentage of timepoints that changed.
    If that percentage > *threshold_pct* for ALL features, the CF is invalid.

    At threshold_pct=100 this only removes CFs where every timepoint of
    every feature changed.  At 80, a CF is invalid if every feature has
    >80% of its timepoints changed — catching methods like DiCE that
    rewrite the entire input, while keeping methods like TSEvo that make
    surgical edits to a small number of timepoints per feature.
    """
    from analysis._shared import COUNTERFACTUAL_METHODS

    removed = {}
    for exp_type, instances in all_data.items():
        n_removed = 0
        for inst_data in instances.values():
            for method_name in list(inst_data['methods'].keys()):
                if method_name not in COUNTERFACTUAL_METHODS:
                    continue
                mdata = inst_data['methods'][method_name]
                masks = mdata.get('masks', {})
                runs = mdata.get('runs', {})

                for run_id in list(masks.keys()):
                    feat_changed = changed_features(masks[run_id], threshold_pct)
                    if feat_changed is None:
                        continue
                    # Invalid if ALL features exceed the threshold
                    if feat_changed.all():
                        del masks[run_id]
                        runs.pop(run_id, None)
                        if 'run_meta' in mdata:
                            mdata['run_meta'].pop(run_id, None)
                        n_removed += 1

                # Remove method if no runs remain
                if not runs and not masks:
                    del inst_data['methods'][method_name]

        if n_removed > 0:
            removed[exp_type] = n_removed
            print(f'  {exp_type}: removed {n_removed} counterfactuals '
                  f'(all features >{threshold_pct:.0f}% timepoints changed)')

    return removed


