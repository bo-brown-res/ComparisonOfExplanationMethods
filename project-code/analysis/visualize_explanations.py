import math
import os
from itertools import combinations

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
from scipy.stats import gaussian_kde, pearsonr, kendalltau

from analysis._shared import get_method_type as _get_method_type

DATASET_DISPLAY = {
    'ihm': 'MIMIC-III IHM',
    'los': 'MIMIC-III LOS',
    'physionet': 'PhysioNet Cardiopathy',
    'seqlbl': 'DREAMT Sequence Labeling',
    'seqreg': 'DREAMT Sequence Regression',
}

DATASET_ORDER = ['ihm', 'los', 'physionet', 'seqreg', 'seqlbl']

REGRESSION_DATASETS = {'los', 'seqreg'}

METHOD_ORDER = [
    'SHAP', 'KernelSHAP', 'MedianSHAP',
    'LIME', 'LIMEL1',
    'IntegratedGradients', 'DeepLIFT',
    'FeaturePermutation', 'FeatureTimePermutation',
    'CoMTE', 'DiCE', 'TSEvo',
    'Anchors', 'LORESA',
]

_METHOD_DISPLAY = {
    'SHAP':                   'SHAP',
    'KernelSHAP':             'KernelSHAP',
    'MedianSHAP':             'MedianSHAP',
    'LIME':                   'LIME-L2',
    'LIMEL1':                 'LIME-L1',
    'IntegratedGradients':    'IntGrad',
    'DeepLIFT':               'DeepLIFT',
    'FeaturePermutation':     'Feature Perm.',
    'FeatureTimePermutation': 'FeatTime Perm.',
    'CoMTE':                  'CoMTE',
    'DiCE':                   'DiCE',
    'TSEvo':                  'TSEvo',
    'Anchors':                'Anchors',
    'LORESA':                 'LORE-SA',
}


_METHOD_COLORS = {
    'SHAP':                   '#b71c1c',  # dark red
    'KernelSHAP':             '#ff1744',  # vivid scarlet
    'MedianSHAP':             '#ef9a9a',  # light pink
    'LIME':                   '#e65100',  # deep orange
    'LIMEL1':                 '#fb8c00',  # orange
    'IntegratedGradients':    '#ad1457',  # magenta
    'DeepLIFT':               '#6a1b9a',  # purple
    'FeaturePermutation':     '#a0522d',  # sienna / warm brown-orange
    'FeatureTimePermutation': '#d4a017',  # warm golden
    'CoMTE':                  '#0d47a1',  # dark blue
    'DiCE':                   '#1e88e5',  # medium blue
    'TSEvo':                  '#00838f',  # dark cyan
    'Anchors':                '#2e7d32',  # forest green
    'LORESA':                 '#7cb342',  # light green
}

_METHOD_LABEL_COLORS = {
    'SHAP':                   '#7f0000',
    'KernelSHAP':             '#d50000',
    'MedianSHAP':             '#c62828',
    'LIME':                   '#bf360c',
    'LIMEL1':                 '#e65100',
    'IntegratedGradients':    '#880e4f',
    'DeepLIFT':               '#4a148c',
    'FeaturePermutation':     '#7b3a14',
    'FeatureTimePermutation': '#a07c00',
    'CoMTE':                  '#0d47a1',
    'DiCE':                   '#1565c0',
    'TSEvo':                  '#006064',
    'Anchors':                '#1b5e20',
    'LORESA':                 '#558b2f',
}


def _method_color(method_name):
    return _METHOD_COLORS.get(method_name, '#333333')


def _lighten_color(hex_color, factor=0.5):
    r = int(hex_color[1:3], 16)
    g = int(hex_color[3:5], 16)
    b = int(hex_color[5:7], 16)
    r = int(r + (255 - r) * factor)
    g = int(g + (255 - g) * factor)
    b = int(b + (255 - b) * factor)
    return f'#{r:02x}{g:02x}{b:02x}'


def _darken_color(hex_color, factor=0.7):
    r = int(hex_color[1:3], 16)
    g = int(hex_color[3:5], 16)
    b = int(hex_color[5:7], 16)
    r = int(r * (1 - factor))
    g = int(g * (1 - factor))
    b = int(b * (1 - factor))
    return f'#{r:02x}{g:02x}{b:02x}'


def _method_label_color(method_name):
    return _METHOD_LABEL_COLORS.get(method_name, '#333333')


def _display_name(method_name):
    return _METHOD_DISPLAY.get(method_name, method_name)


def _display_names(methods):
    return [_display_name(m) for m in methods]


def _color_tick_labels(labels, methods):
    for label, method in zip(labels, methods):
        color = _method_label_color(method)
        label.set_color(color)
        label.set_fontweight('semibold')


_METHOD_GROUPS = [
    ('Attribution', {'SHAP', 'KernelSHAP', 'MedianSHAP', 'LIME', 'LIMEL1',
                 'IntegratedGradients', 'DeepLIFT',
                 'FeaturePermutation', 'FeatureTimePermutation'}),
    ('Counterfactual', {'CoMTE', 'DiCE', 'TSEvo'}),
    ('Rule-based', {'Anchors', 'LORESA'}),
]

_METHOD_GROUPS_AGREEMENT = [
    ('Attribution', {'SHAP', 'KernelSHAP', 'MedianSHAP', 'LIME', 'LIMEL1',
                 'IntegratedGradients', 'DeepLIFT',
                 'FeaturePermutation', 'FeatureTimePermutation'}),
    ('Counterf.', {'CoMTE', 'DiCE', 'TSEvo'}),
    ('Rule.', {'Anchors', 'LORESA'}),
]


def _add_method_group_braces_y(ax, methods, fontsize=12, x_base=-0.33,
                                method_groups=None):
    """Draw rightward-facing bracket + label left of y-axis labels for each method group."""
    if not methods:
        return
    if method_groups is None:
        method_groups = _METHOD_GROUPS
    tick_positions = ax.get_yticks()
    if len(tick_positions) >= len(methods):
        pos = {m: float(tick_positions[i]) for i, m in enumerate(methods)}
    else:
        pos = {m: float(i) for i, m in enumerate(methods)}

    trans = ax.get_yaxis_transform()
    tick_w = 0.03

    for group_label, group_set in method_groups:
        indices = [pos[m] for m in methods if m in group_set]
        if not indices:
            continue
        y_top = min(indices) - 0.4
        y_bot = max(indices) + 0.4
        y_mid = (y_top + y_bot) / 2

        x_line = x_base
        ax.plot([x_line + tick_w, x_line, x_line, x_line + tick_w],
                [y_top, y_top, y_bot, y_bot],
                color='#555555', linewidth=1.2, clip_on=False, transform=trans)
        ax.text(x_line - 0.02, y_mid, group_label,
                ha='right', va='center', fontsize=fontsize, rotation=90,
                color='#333333', transform=trans, clip_on=False)


def _add_method_group_braces(ax, methods, fontsize=12, y_base=-0.40,
                              method_groups=None):
    """Draw upward-facing bracket + label below x-tick labels for each method group.

    y_base controls how far below the axis the brace sits (in axis transform units).
    """
    if not methods:
        return
    if method_groups is None:
        method_groups = _METHOD_GROUPS
    tick_positions = ax.get_xticks()
    if len(tick_positions) >= len(methods):
        pos = {m: float(tick_positions[i]) for i, m in enumerate(methods)}
    else:
        pos = {m: float(i) for i, m in enumerate(methods)}

    trans = ax.get_xaxis_transform()
    tick_h = 0.03

    for group_label, group_set in method_groups:
        indices = [pos[m] for m in methods if m in group_set]
        if not indices:
            continue
        x_left = min(indices) - 0.4
        x_right = max(indices) + 0.4
        x_mid = (x_left + x_right) / 2

        # Upward-facing bracket: ticks point up toward the labels
        y_line = y_base
        ax.plot([x_left, x_left, x_right, x_right],
                [y_line + tick_h, y_line, y_line, y_line + tick_h],
                color='#555555', linewidth=1.2, clip_on=False, transform=trans)
        ax.text(x_mid, y_line - 0.02, group_label,
                ha='center', va='top', fontsize=fontsize,
                color='#333333', transform=trans, clip_on=False)


def _sorted_methods(methods):
    known = [m for m in METHOD_ORDER if m in methods]
    unknown = sorted(m for m in methods if m not in METHOD_ORDER)
    return known + unknown


def _sorted_datasets(exp_types):
    known = [d for d in DATASET_ORDER if d in exp_types]
    unknown = sorted(d for d in exp_types if d not in DATASET_ORDER)
    return known + unknown


_LOG_BASE = 2

_SUPERSCRIPT_DIGITS = str.maketrans('0123456789-', '⁰¹²³⁴⁵⁶⁷⁸⁹⁻')

def _log_multiplier_fmt(x, pos):
    exp = int(round(x))
    sup = str(exp).translate(_SUPERSCRIPT_DIGITS)
    return f'2{sup}'


def _build_agreement_matrix(agreement, methods, stability=None):
    n = len(methods)
    matrix = np.full((n, n), np.nan)
    for i, m1 in enumerate(methods):
        if stability and m1 in stability:
            matrix[i, i] = stability[m1].get('mean', np.nan)
        else:
            matrix[i, i] = np.nan
        for j, m2 in enumerate(methods):
            if j <= i:
                continue
            key = (min(m1, m2), max(m1, m2))
            val = agreement.get(key, {}).get('mean', np.nan)
            matrix[i, j] = val
            matrix[j, i] = val
    return matrix


def _plot_heatmap_on_ax(ax, matrix, methods, title):
    n = len(methods)
    display = matrix.copy()
    for i in range(n):
        for j in range(i):  # mask lower triangle only, keep diagonal
            display[i, j] = np.nan

    # Alternating gray column bands (visible in masked lower triangle)
    for i in range(0, n, 2):
        ax.axvspan(i - 0.5, i + 0.5, color='#f5f5f5', zorder=0)

    masked = np.ma.masked_where(np.isnan(display), display)
    im = ax.imshow(masked, cmap='Blues', vmin=0, vmax=1, aspect='equal', zorder=1)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticks([x - 0.5 for x in range(n + 1)], minor=True)
    ax.set_yticks([y - 0.5 for y in range(n + 1)], minor=True)
    ax.grid(which='minor', color='#d0d0d0', linewidth=0.5, zorder=2)
    ax.tick_params(which='minor', length=0)
    xlabels = ax.set_xticklabels(_display_names(methods), rotation=90, ha='center', fontsize=11)
    ylabels = ax.set_yticklabels(_display_names(methods), fontsize=11)
    _color_tick_labels(xlabels, methods)
    _color_tick_labels(ylabels, methods)

    for i in range(n):
        for j in range(i, n):  # include diagonal (stability)
            if not np.isnan(display[i, j]):
                color = 'white' if display[i, j] > 0.5 else 'black'
                ax.text(j, i, f'{display[i, j]:.2f}', ha='center', va='center',
                        color=color, fontsize=8, zorder=3)

    ax.set_title(title, fontsize=15)
    return im


def _plot_agreement_combined(all_metrics, output_path):
    """2x3 grid of agreement matrices: IHM, LOS, PhysioNet on top;
    DREAMT SeqReg, DREAMT SeqLbl, and Summary (average) on the bottom."""
    all_agreement = all_metrics.get('agreement', {})
    if not all_agreement:
        return

    all_methods_set = set()
    for exp_type in all_agreement:
        for (a, b) in all_agreement[exp_type].keys():
            all_methods_set.add(a)
            all_methods_set.add(b)
    methods = _sorted_methods(all_methods_set)

    n = len(methods)
    if n < 2:
        return

    # Fixed layout: top row IHM, LOS, PhysioNet; bottom row SeqReg, SeqLbl, Summary
    panel_order = ['ihm', 'los', 'physionet', 'seqreg', 'seqlbl']
    panel_labels = {k: DATASET_DISPLAY.get(k, k) for k in panel_order}

    ds_matrices = {}
    for et in panel_order:
        if et in all_agreement:
            stability = all_metrics.get('stability', {}).get(et, {})
            ds_matrices[et] = _build_agreement_matrix(all_agreement[et], methods, stability)

    # Summary matrix (average across ALL datasets)
    all_mats = []
    for et in _sorted_datasets(all_agreement.keys()):
        if et in ds_matrices:
            all_mats.append(ds_matrices[et])
        else:
            stability = all_metrics.get('stability', {}).get(et, {})
            all_mats.append(_build_agreement_matrix(all_agreement[et], methods, stability))
    avg_matrix = np.nanmean(np.stack(all_mats, axis=0), axis=0)

    panels = [(panel_labels[et], ds_matrices[et]) for et in panel_order if et in ds_matrices]
    panels.append(('Average Across Tasks', avg_matrix))

    cell_w = max(3.5, n * 0.42)
    cell_h = max(3.5, n * 0.45)
    n_cols = 3
    n_rows = 2
    fig, axes = plt.subplots(n_rows, n_cols,
                              figsize=(cell_w * n_cols + 0.5, cell_h * n_rows))
    fig.subplots_adjust(wspace=0.02, hspace=0.57)

    for idx, (title, matrix) in enumerate(panels):
        row, col = divmod(idx, n_cols)
        ax = axes[row, col]
        _plot_heatmap_on_ax(ax, matrix, methods, title)
        if col != 0:
            ax.set_yticklabels([])
        if row == n_rows - 1:
            _add_method_group_braces(ax, methods, fontsize=11, y_base=-0.455,
                                          method_groups=_METHOD_GROUPS_AGREEMENT)

    # Hide any unused axes
    for idx in range(len(panels), n_rows * n_cols):
        row, col = divmod(idx, n_cols)
        axes[row, col].set_visible(False)

    os.makedirs(output_path, exist_ok=True)
    plt.savefig(os.path.join(output_path, 'combined_agreement.png'),
                dpi=300, bbox_inches='tight')
    plt.close()

    # --- Standalone average-across-tasks summary figure ---
    summary_w = max(6, n * 0.7)
    summary_h = max(5, n * 0.6)
    fig, ax = plt.subplots(figsize=(summary_w, summary_h))
    _plot_heatmap_on_ax(ax, avg_matrix, methods, 'Average Across Tasks')
    _add_method_group_braces(ax, methods, fontsize=11, y_base=-0.33,
                              method_groups=_METHOD_GROUPS_AGREEMENT)
    _add_method_group_braces_y(ax, methods, fontsize=11, x_base=-0.33,
                                method_groups=_METHOD_GROUPS_AGREEMENT)
    fig.tight_layout()
    plt.savefig(os.path.join(output_path, 'summary_agreement.png'),
                dpi=300, bbox_inches='tight')
    plt.close()


def plot_rank_agreement_figures(rank_agreement, rank_stability, output_path,
                                k_map=None, rank_metric='jaccard'):
    """Generate combined and summary rank agreement heatmaps (all methods)."""
    if not rank_agreement:
        return
    if k_map is None:
        k_map = {}

    os.makedirs(output_path, exist_ok=True)

    all_methods_set = set()
    for exp_type in rank_agreement:
        for (a, b) in rank_agreement[exp_type].keys():
            all_methods_set.add(a)
            all_methods_set.add(b)
    methods = _sorted_methods(all_methods_set)
    n = len(methods)
    if n < 2:
        return

    panel_order = ['ihm', 'los', 'physionet', 'seqreg', 'seqlbl']

    def _panel_label(et):
        k_val = k_map.get(et, '?')
        return f'{DATASET_DISPLAY.get(et, et)} (k={k_val})'

    ds_matrices = {}
    for et in panel_order:
        if et in rank_agreement:
            stab = rank_stability.get(et, {})
            ds_matrices[et] = _build_agreement_matrix(rank_agreement[et], methods, stab)

    all_mats = [ds_matrices[et] for et in panel_order if et in ds_matrices]
    if not all_mats:
        return
    avg_matrix = np.nanmean(np.stack(all_mats, axis=0), axis=0)

    panels = [(_panel_label(et), ds_matrices[et]) for et in panel_order if et in ds_matrices]
    panels.append(('Average Across Tasks', avg_matrix))

    # --- Combined figure ---
    cell_w = max(3.5, n * 0.42)
    cell_h = max(3.5, n * 0.45)
    n_cols = 3
    n_rows = 2
    fig, axes = plt.subplots(n_rows, n_cols,
                              figsize=(cell_w * n_cols + 0.5, cell_h * n_rows))
    fig.subplots_adjust(wspace=0.02, hspace=0.57)

    for idx, (title, matrix) in enumerate(panels):
        row, col = divmod(idx, n_cols)
        ax = axes[row, col]
        _plot_heatmap_on_ax(ax, matrix, methods, title)
        if col != 0:
            ax.set_yticklabels([])
        if row == n_rows - 1:
            _add_method_group_braces(ax, methods, fontsize=11, y_base=-0.455,
                                          method_groups=_METHOD_GROUPS_AGREEMENT)

    for idx in range(len(panels), n_rows * n_cols):
        row, col = divmod(idx, n_cols)
        axes[row, col].set_visible(False)

    plt.savefig(os.path.join(output_path, 'combined_rank_agreement.png'),
                dpi=300, bbox_inches='tight')
    plt.close()

    # --- Summary figure ---
    summary_w = max(6, n * 0.7)
    summary_h = max(5, n * 0.6)
    fig, ax = plt.subplots(figsize=(summary_w, summary_h))
    _plot_heatmap_on_ax(ax, avg_matrix, methods,
                        f'Rank Agreement — {rank_metric} (Avg. Across Tasks)')
    _add_method_group_braces(ax, methods, fontsize=11, y_base=-0.33,
                              method_groups=_METHOD_GROUPS_AGREEMENT)
    _add_method_group_braces_y(ax, methods, fontsize=11, x_base=-0.33,
                                method_groups=_METHOD_GROUPS_AGREEMENT)
    fig.tight_layout()
    plt.savefig(os.path.join(output_path, 'summary_rank_agreement.png'),
                dpi=300, bbox_inches='tight')
    plt.close()


def _split_fidelity_by_task(fidelity, mode_map=None):
    cls_types, reg_types = [], []
    for et in _sorted_datasets(fidelity.keys()):
        if not fidelity[et]:
            continue
        is_reg = (et in REGRESSION_DATASETS)
        (reg_types if is_reg else cls_types).append(et)
    return cls_types, reg_types


def _plot_fidelity_violin_on_ax(ax, methods_with_data, value_key, title, ylabel,
                                y_bounds=None, show_group_braces=False,
                                majority_baseline=None, uniform_baseline=None,
                                median_baseline=None,
                                brace_y_base=-0.468, font_scale=1.0):
    fs = font_scale
    filtered = [(m, d) for m, d in methods_with_data if d.get(value_key)]
    if filtered:
        positions = list(range(len(filtered)))
        # Alternating gray background strips
        for i in range(0, len(filtered), 2):
            ax.axvspan(i - 0.5, i + 0.5, color='#f0f0f0', zorder=0)
        for i, (m, d) in enumerate(filtered):
            vals = d[value_key]
            color = _method_color(m)
            parts = ax.violinplot([vals], positions=[i],
                                  showmeans=True, showmedians=False,
                                  showextrema=False)
            for pc in parts['bodies']:
                pc.set_facecolor(_lighten_color(color, 0.4))
                pc.set_edgecolor(color)
                pc.set_alpha(0.8)
            parts['cmeans'].set_color(color)
            parts['cmeans'].set_linewidth(2)
        method_keys = [m for m, _ in filtered]
        ax.set_xticks(positions)
        xlabels = ax.set_xticklabels(
            _display_names(method_keys),
            rotation=90, ha='center', fontsize=16 * fs)
        _color_tick_labels(xlabels, method_keys)
        if show_group_braces:
            _add_method_group_braces(ax, method_keys, fontsize=16 * fs, y_base=brace_y_base)
    else:
        ax.text(0.5, 0.5, f'No {ylabel.lower()} data', ha='center',
                va='center', transform=ax.transAxes, fontsize=18 * fs)

    # Classification baselines (fidelity precision only)
    if value_key == 'precision_values':
        if majority_baseline is not None:
            ax.axhline(y=majority_baseline, color='#555555', linestyle='--', linewidth=1.5,
                       label=f'Majority ({majority_baseline:.2f})', zorder=0)
        if uniform_baseline is not None:
            ax.axhline(y=uniform_baseline, color='#aaaaaa', linestyle=':', linewidth=1.5,
                       label=f'Uniform ({uniform_baseline:.2f})', zorder=0)

    # Regression baseline (pred_distance only)
    if value_key == 'pred_distance_values' and median_baseline is not None:
        ax.axhline(y=median_baseline, color='#d4880e', linestyle=(0, (2, 3)),
                   linewidth=1.5, label=f'Median pred. ({median_baseline:.2f}\u03c3)', zorder=0)

    ax.set_title(title, fontsize=22 * fs)
    if y_bounds is not None:
        ax.set_ylim(y_bounds[0] - 0.02, y_bounds[1] + 0.02)
    ax.set_ylabel(ylabel, fontsize=20 * fs)
    ax.grid(alpha=0.3, axis='y')


def _plot_fidelity_summary_combined(all_metrics, output_path, mode_map=None,
                                     classification_baselines=None,
                                     median_baselines=None,
                                     method_filter=None,
                                     filename='summary_fidelity_combined.png',
                                     font_scale=1.0, show_legend=False,
                                     hspace=0.64, brace_y_base=-0.62,
                                     sync_reg_yaxes=True):
    """Combined summary: per-dataset columns, classification left + regression right.

    method_filter: optional set of method names to include. If None, all methods shown.
    """
    from matplotlib.gridspec import GridSpec

    fidelity = all_metrics.get('fidelity', {})
    cls_types, reg_types = _split_fidelity_by_task(fidelity, mode_map)

    if not cls_types and not reg_types:
        return

    n_cls = len(cls_types)
    n_reg = len(reg_types)
    n_rows = 2
    has_both = n_cls > 0 and n_reg > 0

    # GridSpec columns: cls columns + gap column + reg columns
    if has_both:
        ratios = [1] * n_cls + [0.12] + [1] * n_reg
    else:
        ratios = [1] * (n_cls + n_reg)
    n_gs_cols = len(ratios)

    fsc = font_scale
    subplot_w = 4.5 * fsc
    gap_w = 0.8 * fsc if has_both else 0
    fig_w = subplot_w * (n_cls + n_reg) + gap_w
    fig = plt.figure(figsize=(fig_w, 3.34 * n_rows * fsc))
    gs = GridSpec(n_rows, n_gs_cols, figure=fig, width_ratios=ratios,
                  wspace=0.35, hspace=hspace)

    # Row specs for each group
    cls_row_specs = [
        ('precision_values', 'Fidelity', (0, 1)),
        ('coverage_values', 'Coverage', (0, 1)),
    ]
    reg_row_specs = [
        ('pred_distance_values', 'Pred. Dist. (\u03c3)', None),
        ('coverage_values', 'Coverage', (0, 1)),
    ]

    # --- Left group: classification datasets ---
    all_axes = []
    cls_axes = []
    for col_idx, et in enumerate(cls_types):
        methods_data = fidelity.get(et, {})
        methods = _sorted_methods(methods_data.keys())
        if method_filter is not None:
            methods = [m for m in methods if m in method_filter]
        valid = [(m, methods_data[m]) for m in methods if methods_data[m]]
        display_name = DATASET_DISPLAY.get(et, et).replace('DREAMT ', 'DREAMT\n')
        bl = (classification_baselines or {}).get(et, {})
        maj_bl = bl.get('majority') if bl else None
        uni_bl = bl.get('uniform') if bl else None

        for row_idx, (vk, ylabel, y_bounds) in enumerate(cls_row_specs):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            cls_axes.append(ax)
            all_axes.append(ax)
            title = display_name if row_idx == 0 else ''
            is_bottom = (row_idx == len(cls_row_specs) - 1)
            _plot_fidelity_violin_on_ax(ax, valid, vk, title, ylabel,
                                        y_bounds=y_bounds,
                                        show_group_braces=is_bottom,
                                        majority_baseline=maj_bl,
                                        brace_y_base=brace_y_base,
                                        font_scale=fsc)
            if col_idx > 0:
                ax.set_ylabel('')

    # --- Right group: regression datasets ---
    reg_axes = []
    reg_offset = n_cls + (1 if has_both else 0)
    for col_idx, et in enumerate(reg_types):
        methods_data = fidelity.get(et, {})
        methods = _sorted_methods(methods_data.keys())
        if method_filter is not None:
            methods = [m for m in methods if m in method_filter]
        valid = [(m, methods_data[m]) for m in methods if methods_data[m]]
        display_name = DATASET_DISPLAY.get(et, et).replace('DREAMT ', 'DREAMT\n')
        med_bl = (median_baselines or {}).get(et)

        for row_idx, (vk, ylabel, y_bounds) in enumerate(reg_row_specs):
            ax = fig.add_subplot(gs[row_idx, reg_offset + col_idx])
            reg_axes.append(ax)
            all_axes.append(ax)
            title = display_name if row_idx == 0 else ''
            is_bottom = (row_idx == len(reg_row_specs) - 1)
            _plot_fidelity_violin_on_ax(ax, valid, vk, title, ylabel,
                                        y_bounds=y_bounds,
                                        show_group_braces=is_bottom,
                                        median_baseline=med_bl,
                                        brace_y_base=brace_y_base,
                                        font_scale=fsc)
            if col_idx > 0:
                ax.set_ylabel('')

    # Synchronize y-axes for rows without explicit bounds (pred distance)
    if sync_reg_yaxes:
        for row_idx, (vk, ylabel, y_bounds) in enumerate(reg_row_specs):
            if y_bounds is None and n_reg > 1:
                row_axes = [reg_axes[col_idx * n_rows + row_idx]
                            for col_idx in range(n_reg)]
                all_ylims = [ax.get_ylim() for ax in row_axes]
                shared_lo = min(lo for lo, hi in all_ylims)
                shared_hi = max(hi for lo, hi in all_ylims)
                for ax in row_axes:
                    ax.set_ylim(shared_lo, shared_hi)

    # Group titles above each group
    fig.canvas.draw()
    if cls_axes:
        top_cls = cls_axes[::n_rows]
        left = top_cls[0].get_position().x0
        right = top_cls[-1].get_position().x1
        top = top_cls[0].get_position().y1
        y_off = 0.06 + 35.0 / (fig.get_size_inches()[1] * fig.dpi)
        fig.text((left + right) / 2, top + y_off,
                 'Discrete Target Tasks', ha='center', va='bottom',
                 fontsize=25 * fsc, fontweight='bold')
    if reg_axes:
        top_reg = reg_axes[::n_rows]
        left = top_reg[0].get_position().x0
        right = top_reg[-1].get_position().x1
        top = top_reg[0].get_position().y1
        y_off = 0.06 + 35.0 / (fig.get_size_inches()[1] * fig.dpi)
        fig.text((left + right) / 2, top + y_off,
                 'Regression Target Tasks', ha='center', va='bottom',
                 fontsize=25 * fsc, fontweight='bold')

    # Custom legend
    if show_legend:
        from matplotlib.patches import Patch
        from matplotlib.lines import Line2D
        from matplotlib.legend_handler import HandlerBase

        # Custom handler: draws a single patch with vertical color strips
        class _MultiColorHandler(HandlerBase):
            def __init__(self, colors, **kwargs):
                self._colors = colors
                super().__init__(**kwargs)
            def create_artists(self, legend, orig_handle, xdescent, ydescent,
                               width, height, fontsize, trans):
                artists = []
                n = len(self._colors)
                strip_w = width / n
                for i, c in enumerate(self._colors):
                    r = plt.Rectangle((xdescent + i * strip_w, ydescent),
                                       strip_w, height, facecolor=c,
                                       edgecolor='#888888', linewidth=0.5,
                                       transform=trans)
                    artists.append(r)
                return artists

        # Build color strips from the methods actually shown
        if method_filter and method_filter == {'Anchors', 'LORESA'}:
            strip_methods = ('Anchors', 'LORESA')
        else:
            strip_methods = ('LIME', 'LIMEL1', 'Anchors', 'LORESA')
        strip_colors = [_lighten_color(_METHOD_COLORS.get(m, '#888888'), 0.4)
                        for m in strip_methods]
        multi_patch = Patch(label='Distrib. of Values')

        legend_handles = []
        handler_map = {}

        # 1. Mean lines — one per method with its own color
        if method_filter:
            for m in METHOD_ORDER:
                if m in method_filter:
                    legend_handles.append(Line2D([0], [0],
                                                  color=_METHOD_COLORS.get(m, 'black'),
                                                  linewidth=2,
                                                  label=f'{_display_name(m)} Mean'))
        else:
            legend_handles.append(Line2D([0], [0], color='black', linewidth=2,
                                          label='Mean'))
        # 2. Multi-color patch = "Distrib. of Values"
        legend_handles.append(multi_patch)
        handler_map[multi_patch] = _MultiColorHandler(strip_colors)
        # 3. Grey dashed line = "Majority Class Pred."
        legend_handles.append(Line2D([0], [0], color='#555555', linestyle='--',
                                      linewidth=1.5, label='Majority Class Pred.'))
        # 4. Gold dotted line = "Median Pred."
        legend_handles.append(Line2D([0], [0], color='#d4880e',
                                      linestyle=(0, (2, 3)), linewidth=1.5,
                                      label='Median Pred.'))

        fig.legend(handles=legend_handles, handler_map=handler_map,
                   loc='center right',
                   fontsize=12 * fsc, bbox_to_anchor=(1.01, 0.5),
                   borderaxespad=0.5)

    os.makedirs(output_path, exist_ok=True)
    plt.savefig(os.path.join(output_path, filename),
                dpi=300, bbox_inches='tight')
    plt.close()


def _get_pr_rc_metric_spec(exp_type, exp_data):
    """Return the single metric spec for this dataset type."""
    is_reg = (exp_type in REGRESSION_DATASETS)
    has_pred_dist = any(md.get('mean_pred_dist') is not None for md in exp_data.values())
    if is_reg and has_pred_dist:
        return ('pred_dist', 'Pred. Dist.', None)
    return ('accuracy', 'Fidelity', (0, 1))


def plot_lime_only_pr_rc_summary(pr_rc_data, output_path, median_baselines=None):
    """Summary figure with LIME/LIMEL1 curves only + baselines + unified legend."""
    if not pr_rc_data:
        return

    os.makedirs(output_path, exist_ok=True)

    sorted_types = _sorted_datasets(pr_rc_data.keys())
    valid_types = [et for et in sorted_types if pr_rc_data.get(et)]
    if not valid_types:
        return

    cls_types = [et for et in valid_types if et not in REGRESSION_DATASETS]
    reg_types = [et for et in valid_types if et in REGRESSION_DATASETS]
    n_cls = len(cls_types)
    n_reg = len(reg_types)
    n_cols = n_cls + n_reg

    from matplotlib.gridspec import GridSpec
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.legend_handler import HandlerBase

    col_w = 5
    gap_w = 0.8
    total_w = col_w * n_cols + (gap_w if n_cls and n_reg else 0)
    fig = plt.figure(figsize=(total_w, 3.6))

    if n_cls and n_reg:
        width_ratios = [col_w] * n_cls + [gap_w] + [col_w] * n_reg
        gs = GridSpec(1, n_cols + 1, figure=fig, width_ratios=width_ratios)
    else:
        width_ratios = [col_w] * n_cols
        gs = GridSpec(1, n_cols, figure=fig, width_ratios=width_ratios)

    gap_offset = n_cls + 1 if (n_cls and n_reg) else n_cls
    all_types = cls_types + reg_types
    fs = 1.3

    cls_axes, reg_axes = [], []
    for et_idx, exp_type in enumerate(all_types):
        gc = et_idx if et_idx < n_cls else gap_offset + (et_idx - n_cls)
        ax = fig.add_subplot(gs[0, gc])
        if et_idx < n_cls:
            cls_axes.append(ax)
        else:
            reg_axes.append(ax)

        exp_data = pr_rc_data[exp_type]
        metric_key, ylabel, y_bounds = _get_pr_rc_metric_spec(exp_type, exp_data)
        display_name = DATASET_DISPLAY.get(exp_type, exp_type)

        # Plot LIME/LIMEL1 curves
        for method in ('LIME', 'LIMEL1'):
            md = exp_data.get(method)
            if md is None:
                continue
            pcts = md['pcts']
            color = _method_color(method)

            if metric_key == 'accuracy':
                mean_curve = md['mean_accuracy']
                std_curve = md['std_accuracy']
            else:
                mean_curve = md.get('mean_pred_dist')
                std_curve = md.get('std_pred_dist')
                if mean_curve is None:
                    continue

            ax.plot(pcts, mean_curve, color=color, linewidth=2)
            ax.fill_between(pcts, mean_curve - std_curve, mean_curve + std_curve,
                            color=color, alpha=0.2)

        # Local majority baseline (classification)
        if metric_key == 'accuracy':
            for method in ('LIME', 'LIMEL1'):
                md = exp_data.get(method)
                if md is not None and md.get('mean_local_majority') is not None:
                    pcts = md['pcts']
                    ax.plot(pcts, md['mean_local_majority'], color='#555555',
                            linestyle='--', linewidth=1.5, zorder=0)
                    break

        # Median baseline (regression)
        if metric_key != 'accuracy' and median_baselines:
            med_bl = median_baselines.get(exp_type)
            if med_bl is not None:
                ax.axhline(y=med_bl, color='#d4880e',
                           linestyle=(0, (2, 3)), linewidth=1.5, zorder=0)

        ax.set_xlabel('Coverage (%)', fontsize=12 * fs)
        ax.set_ylabel(ylabel, fontsize=12 * fs)
        if y_bounds is not None:
            margin = (y_bounds[1] - y_bounds[0]) * 0.03
            ax.set_ylim(y_bounds[0] - margin, y_bounds[1] + margin)
        ax.set_xlim(-2, 103)
        ax.grid(alpha=0.3)
        ax.set_title(display_name, fontsize=14 * fs)
        ax.tick_params(labelsize=10 * fs)

        is_first_in_group = (et_idx == 0) or (et_idx == n_cls)
        if not is_first_in_group:
            ax.set_ylabel('')

    fig.tight_layout()

    # Group subtitles
    subtitle_fs = 18
    if cls_axes:
        left = cls_axes[0].get_position().x0
        right = cls_axes[-1].get_position().x1
        top = cls_axes[0].get_position().y1
        y_off = 0.06 + 35.0 / (fig.get_size_inches()[1] * fig.dpi)
        fig.text((left + right) / 2, top + y_off,
                 'Discrete Target Tasks', ha='center', va='bottom',
                 fontsize=subtitle_fs, fontweight='bold')
    if reg_axes:
        left = reg_axes[0].get_position().x0
        right = reg_axes[-1].get_position().x1
        top = reg_axes[0].get_position().y1
        y_off = 0.06 + 35.0 / (fig.get_size_inches()[1] * fig.dpi)
        fig.text((left + right) / 2, top + y_off,
                 'Regression Target Tasks', ha='center', va='bottom',
                 fontsize=subtitle_fs, fontweight='bold')

    # Unified legend on the right
    class _MultiColorHandler(HandlerBase):
        def __init__(self, colors, **kwargs):
            self._colors = colors
            super().__init__(**kwargs)
        def create_artists(self, legend, orig_handle, xdescent, ydescent,
                           width, height, fontsize, trans):
            artists = []
            n = len(self._colors)
            strip_w = width / n
            for i, c in enumerate(self._colors):
                r = plt.Rectangle((xdescent + i * strip_w, ydescent),
                                   strip_w, height, facecolor=c,
                                   edgecolor='#888888', linewidth=0.5,
                                   transform=trans)
                artists.append(r)
            return artists

    strip_colors = [_lighten_color(_METHOD_COLORS.get(m, '#888888'), 0.4)
                    for m in ('LIME', 'LIMEL1')]
    multi_patch = Patch(label='Std. Dev.')

    legend_handles = []
    handler_map = {}

    # Mean lines per method
    for m in ('LIME', 'LIMEL1'):
        legend_handles.append(Line2D([0], [0], color=_METHOD_COLORS.get(m, 'black'),
                                      linewidth=2, label=f'{_display_name(m)} Mean'))
    # Shaded band
    legend_handles.append(multi_patch)
    handler_map[multi_patch] = _MultiColorHandler(strip_colors)
    # Local majority baseline
    legend_handles.append(Line2D([0], [0], color='#555555', linestyle='--',
                                  linewidth=1.5, label='Local Majority'))
    # Median baseline
    legend_handles.append(Line2D([0], [0], color='#d4880e',
                                  linestyle=(0, (2, 3)), linewidth=1.5,
                                  label='Median Pred.'))

    fig.legend(handles=legend_handles, handler_map=handler_map,
               loc='center right', fontsize=11,
               bbox_to_anchor=(1.03, 0.5), borderaxespad=0.5)

    plt.savefig(os.path.join(output_path, 'lime_pr_rc_summary_lime_only.png'),
                dpi=300, bbox_inches='tight')
    plt.close()


# Per-task-only layout: inches reserved below a row for rotated method tick
# labels, and the font size those labels are drawn at.
_PER_TASK_ROW_GAP_IN = 2.6
_PER_TASK_TITLE_GAP_IN = 0.7
_PER_TASK_TICK_FONTSIZE = 20


def _plot_combined_metric(all_metrics, metric_key, output_path, label,
                          log_scale=False, bounds=None, ylabel=None,
                          summary_title=None, per_task_only=False):
    """Combined figure: per-dataset violins stacked vertically on the left (40%)
    and summary ridge plot on the right (60%), centered vertically.

    When per_task_only is True the summary ridge plot is dropped and the
    per-dataset violins are laid out in two columns (odd final panel centered)
    in a figure of the same overall dimensions, so each panel is taller.
    """
    from matplotlib.gridspec import GridSpec

    per_ds = all_metrics.get(metric_key, {})
    if not per_ds:
        return

    exp_types = _sorted_datasets(per_ds.keys())
    if not exp_types:
        return

    # Collect summary data across all datasets
    method_vals = {}
    for exp_type, methods_data in per_ds.items():
        for method, entry in methods_data.items():
            vals = entry.get('values', [])
            if vals:
                method_vals.setdefault(method, []).extend(vals)

    methods_summary = _sorted_methods(method_vals.keys())
    methods_summary = [m for m in methods_summary if len(method_vals[m]) >= 2]
    if not methods_summary and not per_task_only:
        return

    n_ds = len(exp_types)
    n_sm = len(methods_summary)

    # Sizing: +25% width on top of previous 23.4, all to left column
    # left 10.8→16.65, right stays 12.6
    row_h = 3.24  # reduced row height
    fig = plt.figure(figsize=(29.25, row_h * n_ds))
    if per_task_only:
        # Two columns of per-task panels; 4 grid columns so an unpaired final
        # panel can be centered by spanning the middle two.
        n_grid_rows = (n_ds + 1) // 2
        centered_idx = n_ds - 1 if n_ds % 2 else None
        # One x-axis per column: bottom-most panel of each column (plus the
        # centered panel, which sits below both columns).
        col_bottom = {}
        for i in range(n_ds):
            if i != centered_idx:
                col_bottom[i % 2] = i
        x_label_idxs = set(col_bottom.values())
        if centered_idx is not None:
            x_label_idxs.add(centered_idx)
        # One y-axis per row: left panel of each row (the centered panel is
        # alone in its row, so it keeps its own).
        y_label_idxs = {i for i in range(n_ds) if i % 2 == 0}
        if centered_idx is not None:
            y_label_idxs.add(centered_idx)

        # Spacer rows sized in inches: a row carrying rotated method tick labels
        # needs a tall gap beneath it, every other boundary only needs room for
        # the next row's title.
        rows_with_x = {i // 2 for i in x_label_idxs}
        gaps_in = [_PER_TASK_ROW_GAP_IN if r in rows_with_x else _PER_TASK_TITLE_GAP_IN
                   for r in range(n_grid_rows - 1)]
        gs_top, gs_bottom = 0.95, 0.06
        avail_in = (row_h * n_ds) * (gs_top - gs_bottom)
        panel_h_in = (avail_in - sum(gaps_in)) / n_grid_rows
        height_ratios = []
        for r in range(n_grid_rows):
            height_ratios.append(panel_h_in)
            if r < n_grid_rows - 1:
                height_ratios.append(gaps_in[r])
        gs = GridSpec(2 * n_grid_rows - 1, 4, figure=fig,
                      height_ratios=height_ratios, wspace=0.31, hspace=0,
                      top=gs_top, bottom=gs_bottom)
        brace_y_base = -(_PER_TASK_ROW_GAP_IN * 0.94) / panel_h_in
    else:
        n_grid_rows = n_ds
        centered_idx = None
        brace_y_base = -1.38
        x_label_idxs = {n_ds - 1}
        y_label_idxs = set(range(n_ds))
        gs = GridSpec(n_ds, 2, figure=fig, width_ratios=[16.65, 12.6],
                      wspace=0.31, hspace=0.25)

    # Global method list (union across all datasets) for consistent x-axis
    all_global_methods = set()
    for methods_data in per_ds.values():
        all_global_methods.update(methods_data.keys())
    global_methods = _sorted_methods(all_global_methods)
    global_positions = {m: i + 1 for i, m in enumerate(global_methods)}

    # --- Left column: per-dataset violin subplots ---
    left_axes = []
    for ds_idx, exp_type in enumerate(exp_types):
        if per_task_only:
            grid_row = ds_idx // 2
            gs_row = 2 * grid_row  # odd gridspec rows are spacers
            if ds_idx == centered_idx:
                ax = fig.add_subplot(gs[gs_row, 1:3])
            else:
                c0 = (ds_idx % 2) * 2
                ax = fig.add_subplot(gs[gs_row, c0:c0 + 2])
        else:
            grid_row = ds_idx
            ax = fig.add_subplot(gs[ds_idx, 0])
        left_axes.append(ax)
        methods_data = per_ds[exp_type]

        valid = [(m, methods_data[m]['values'])
                 for m in global_methods
                 if m in methods_data
                 and methods_data[m].get('values') and len(methods_data[m]['values']) > 0]
        if not valid:
            ax.set_title(DATASET_DISPLAY.get(exp_type, exp_type))
            ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                    transform=ax.transAxes)
            continue

        names, data_lists = zip(*valid)
        positions = [global_positions[m] for m in names]
        colors = [_method_color(m) for m in names]
        pos_to_color = dict(zip(positions, colors))

        # Alternating gray bands at global positions
        for gp in range(1, len(global_methods) + 1, 2):
            ax.axvspan(gp - 0.5, gp + 0.5, color='#f0f0f0', zorder=0)

        if log_scale:
            data_lists = [(np.log(np.clip(d, 1e-6, None))
                           / np.log(_LOG_BASE)).tolist()
                          for d in data_lists]

        parts = ax.violinplot(data_lists, positions=positions,
                              showmedians=True, showextrema=True)
        for i, pc in enumerate(parts['bodies']):
            pc.set_facecolor(colors[i])
            pc.set_alpha(0.7)
        dark_pos_colors = {p: _darken_color(c, 0.7) for p, c in pos_to_color.items()}
        for key in ('cbars', 'cmins', 'cmaxes', 'cmedians'):
            if key in parts:
                segs = parts[key].get_segments()
                parts[key].set_linewidth(2.8)
                seg_colors = []
                for seg in segs:
                    x_mid = (seg[0][0] + seg[-1][0]) / 2
                    closest_pos = min(positions, key=lambda p: abs(p - x_mid))
                    seg_colors.append(dark_pos_colors.get(closest_pos, '#333333'))
                parts[key].set_colors(seg_colors)

        # Always use global x-axis
        all_pos = list(range(1, len(global_methods) + 1))
        ax.set_xticks(all_pos)
        ax.set_xlim(0.5, len(global_methods) + 0.5)
        if ds_idx in x_label_idxs:
            tick_fs = _PER_TASK_TICK_FONTSIZE if per_task_only else 22
            xlabels = ax.set_xticklabels(_display_names(global_methods), rotation=90,
                                         ha='center', fontsize=tick_fs)
            _color_tick_labels(xlabels, global_methods)
            # Braces only below the bottom grid row, where they can hang off
            # the figure instead of colliding with the panel underneath.
            if grid_row == n_grid_rows - 1:
                _add_method_group_braces(ax, global_methods, fontsize=tick_fs,
                                         y_base=brace_y_base)
        else:
            ax.set_xticklabels([])
        ax.set_title(DATASET_DISPLAY.get(exp_type, exp_type), fontsize=25)
        if ds_idx in y_label_idxs:
            ax.set_ylabel(ylabel or label, fontsize=25)
        else:
            ax.tick_params(axis='y', labelleft=False)
        if log_scale:
            ax.yaxis.set_major_formatter(FuncFormatter(_log_multiplier_fmt))
        if bounds is not None:
            ax.set_ylim(bounds[0] - 0.02, bounds[1] + 0.02)
            ax.set_yticks([bounds[0], bounds[0] + (bounds[1] - bounds[0]) * 0.25,
                           bounds[0] + (bounds[1] - bounds[0]) * 0.5,
                           bounds[0] + (bounds[1] - bounds[0]) * 0.75,
                           bounds[1]])
        elif log_scale:
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.set_xlim(0.5, len(global_methods) + 0.5)
        ax.tick_params(axis='y', labelsize=22)
        ax.grid(alpha=0.3, axis='y')

    # Synchronize y-axes across left-column subplots when no explicit bounds
    if bounds is None and left_axes:
        all_ylims = [ax.get_ylim() for ax in left_axes]
        shared_lo = min(lo for lo, hi in all_ylims)
        shared_hi = max(hi for lo, hi in all_ylims)
        for ax in left_axes:
            ax.set_ylim(shared_lo, shared_hi)

    if per_task_only:
        fig.canvas.draw()
        top = max(ax.get_position().y1 for ax in left_axes)
        fig.text(0.5, top + 0.02, f'Per-Task {label}', ha='center', va='bottom',
                 fontsize=26, fontweight='bold')
        os.makedirs(output_path, exist_ok=True)
        plt.savefig(os.path.join(output_path, f'combined_{metric_key}.png'),
                    dpi=300, bbox_inches='tight')
        plt.close()
        return

    # --- Right column: summary ridge plot spanning all rows ---
    ax_r = fig.add_subplot(gs[:, 1])
    row_spacing = 0.4

    for i in range(n_sm):
        y_lo = i * row_spacing - 0.05
        y_hi = (i + 1) * row_spacing - 0.05
        if i % 2 == 0:
            ax_r.axhspan(y_lo, y_hi, color='#f5f5f5', zorder=0)

    for i, method in enumerate(reversed(methods_summary)):
        vals = np.array(method_vals[method])
        if log_scale:
            vals = np.log(np.clip(vals, 1e-6, None)) / np.log(_LOG_BASE)

        y_offset = i * row_spacing
        color = _method_color(method)

        ax_r.axhline(y=y_offset, color='#d0d0d0', linewidth=0.5, zorder=1)

        try:
            kde = gaussian_kde(vals, bw_method='scott')
            lo, hi = vals.min(), vals.max()
            margin = (hi - lo) * 0.15
            grid_lo = lo - margin
            grid_hi = hi + margin
            if bounds is not None:
                grid_lo = max(grid_lo, bounds[0])
                grid_hi = min(grid_hi, bounds[1])
            x_grid = np.linspace(grid_lo, grid_hi, 200)
            density = kde(x_grid)
            density = density / density.max() * row_spacing * 0.75
            fill_color = _lighten_color(color, 0.5)
            outline_color = _lighten_color(color, 0.25)
            ax_r.fill_between(x_grid, y_offset, y_offset + density,
                              color=fill_color, zorder=n_sm - i + 1)
            ax_r.plot(x_grid, y_offset + density, color=outline_color,
                      linewidth=1, zorder=n_sm - i + 1)
        except np.linalg.LinAlgError:
            pass

        mean_val = float(vals.mean())
        std_val = float(vals.std())
        y_mid = y_offset + row_spacing * 0.35
        ax_r.vlines(mean_val, y_offset, y_offset + row_spacing * 0.7,
                     color=color, linestyle='--', linewidth=1.5,
                     zorder=n_sm - i + 1.5)
        ax_r.errorbar(mean_val, y_mid, xerr=std_val, fmt='none',
                      ecolor=color, elinewidth=1, capsize=3, capthick=1,
                      zorder=n_sm - i + 1.6)

    ax_r.set_yticks([i * row_spacing for i in range(n_sm)])
    reversed_methods = list(reversed(methods_summary))
    ylabels = ax_r.set_yticklabels(_display_names(reversed_methods), fontsize=22)
    _color_tick_labels(ylabels, reversed_methods)
    if log_scale:
        ax_r.xaxis.set_major_formatter(FuncFormatter(_log_multiplier_fmt))
    ax_r.set_xlabel(label, fontsize=25)
    ax_r.tick_params(axis='x', labelsize=22)
    ax_r.set_ylim(-0.1, n_sm * row_spacing + 0.3)
    if bounds is not None:
        ax_r.set_xlim(bounds[0] - 0.02, bounds[1] + 0.02)
    ax_r.spines['top'].set_visible(False)
    ax_r.spines['right'].set_visible(False)
    ax_r.spines['left'].set_visible(False)
    ax_r.tick_params(left=False)
    ax_r.grid(alpha=0.2, axis='x')

    # Column titles above left and right columns, aligned at same y
    if left_axes:
        left_pos = left_axes[0].get_position()
        title_y = left_pos.y1 + 0.03
        fig.text((left_pos.x0 + left_pos.x1) / 2, title_y,
                 f'Per-Task {label}', ha='center', va='bottom',
                 fontsize=26, fontweight='bold')
        right_pos = ax_r.get_position()
        right_title = summary_title or f'Summary of {label} Across Tasks'
        fig.text((right_pos.x0 + right_pos.x1) / 2, title_y,
                 right_title, ha='center', va='bottom',
                 fontsize=26, fontweight='bold')

    os.makedirs(output_path, exist_ok=True)
    plt.savefig(os.path.join(output_path, f'combined_{metric_key}.png'),
                dpi=300, bbox_inches='tight')
    plt.close()


def _plot_fidelity_gap(all_metrics, data, output_path,
                       filename='summary_fidelity_gap.png'):
    """Bar chart: self-reported vs computed fidelity for Anchors (and LORE-SA
    when available).

    For each dataset, shows paired bars — self-reported (from synthetic data)
    and computed (on real training data) — for precision and coverage.
    Demonstrates that synthetic-data fidelity diverges from real-data fidelity.
    """
    import numpy as np

    fidelity = all_metrics.get('fidelity', {})
    datasets = _sorted_datasets(fidelity.keys())
    if not datasets:
        return

    # --- Extract self-reported values from raw run_meta ---
    reported = {}  # {(ds, method): {'precision': [...], 'coverage': [...]}}
    for ds in datasets:
        instances = data.get(ds, {})
        for method_name in ('Anchors', 'LORESA'):
            precs, covs = [], []
            for inst_data in instances.values():
                mdata = inst_data['methods'].get(method_name)
                if mdata is None:
                    continue
                for _, rmeta in mdata.get('run_meta', {}).items():
                    raw = rmeta.get('raw')
                    if isinstance(raw, dict):
                        rp = raw.get('precision')
                        if rp is not None:
                            precs.append(float(rp[-1]) if isinstance(rp, list) and rp
                                         else float(rp))
                        rc = raw.get('coverage')
                        if rc is not None:
                            covs.append(float(rc[-1]) if isinstance(rc, list) and rc
                                        else float(rc))
                    lf = rmeta.get('fidelity')
                    if lf is not None:
                        precs.append(float(lf))
            if precs or covs:
                reported[(ds, method_name)] = {
                    'precision': precs, 'coverage': covs}

    # Methods that have at least some self-reported data
    methods_with_reported = sorted({m for (_, m) in reported})
    if not methods_with_reported:
        return

    # --- Build figure: one row per metric (precision, coverage), one column per dataset ---
    metric_specs = [('precision', 'Fidelity (Precision)', (0, 1)),
                    ('coverage', 'Coverage', (0, 1))]
    n_ds = len(datasets)

    fig, axes = plt.subplots(len(metric_specs), n_ds,
                              figsize=(4.5 * n_ds, 4 * len(metric_specs)),
                              squeeze=False)

    bar_colors = {'reported': '#ef9a9a', 'computed': '#81c784'}

    for row_idx, (mk, ylabel, ybounds) in enumerate(metric_specs):
        for col_idx, ds in enumerate(datasets):
            ax = axes[row_idx, col_idx]
            labels, rep_vals, comp_vals = [], [], []

            for method in methods_with_reported:
                rep_data = reported.get((ds, method), {}).get(mk, [])
                comp_entry = fidelity.get(ds, {}).get(method, {})
                comp_data = comp_entry.get(f'{mk}_values', [])

                if not rep_data and not comp_data:
                    continue

                disp = _display_name(method)
                labels.append(disp)
                rep_vals.append(float(np.mean(rep_data)) if rep_data else None)
                comp_vals.append(float(np.mean(comp_data)) if comp_data else None)

            if not labels:
                ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                        transform=ax.transAxes)
                if row_idx == 0:
                    ax.set_title(DATASET_DISPLAY.get(ds, ds), fontsize=14)
                continue

            x = np.arange(len(labels))
            w = 0.35

            for i, (rv, cv) in enumerate(zip(rep_vals, comp_vals)):
                if rv is not None:
                    b = ax.bar(x[i] - w/2, rv, w, color=bar_colors['reported'],
                               edgecolor='#c62828', linewidth=0.8,
                               label='Self-reported (synthetic)' if i == 0 else '')
                    ax.text(x[i] - w/2, rv + 0.02, f'{rv:.2f}',
                            ha='center', va='bottom', fontsize=9, fontweight='bold')
                if cv is not None:
                    b = ax.bar(x[i] + w/2, cv, w, color=bar_colors['computed'],
                               edgecolor='#2e7d32', linewidth=0.8,
                               label='Computed (real data)' if i == 0 else '')
                    ax.text(x[i] + w/2, cv + 0.02, f'{cv:.2f}',
                            ha='center', va='bottom', fontsize=9, fontweight='bold')

            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=11)
            if ybounds:
                ax.set_ylim(ybounds[0] - 0.05, ybounds[1] + 0.12)
            ax.grid(alpha=0.3, axis='y')
            if row_idx == 0:
                ax.set_title(DATASET_DISPLAY.get(ds, ds), fontsize=14,
                             fontweight='bold')
            if col_idx == 0:
                ax.set_ylabel(ylabel, fontsize=13)
            if row_idx == 0 and col_idx == n_ds - 1:
                ax.legend(fontsize=9, loc='upper right')

    fig.suptitle('Self-Reported (Synthetic Data) vs Computed (Real Data) Fidelity\n'
                 'Anchors & LORE-SA',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    os.makedirs(output_path, exist_ok=True)
    plt.savefig(os.path.join(output_path, filename),
                dpi=300, bbox_inches='tight')
    plt.close()


def plot_all_metric_figures(all_metrics, output_path, mode_map=None,
                           classification_baselines=None,
                           median_baselines=None,
                           data=None, per_task_only=False):
    os.makedirs(output_path, exist_ok=True)

    _plot_combined_metric(all_metrics, 'stability', output_path,
                          'Stability', bounds=(0, 1), per_task_only=per_task_only)
    _plot_combined_metric(all_metrics, 'complexity', output_path,
                          'Complexity', bounds=(0, 1), per_task_only=per_task_only)
    _plot_combined_metric(all_metrics, 'runtime', output_path,
                          'Runtime', log_scale=True,
                          ylabel='Runtime',
                          summary_title='Summary of Runtime Across Tasks\n(x forward pass time)',
                          per_task_only=per_task_only)

    _plot_agreement_combined(all_metrics, output_path)
    _plot_fidelity_summary_combined(all_metrics, output_path, mode_map=mode_map,
                                     classification_baselines=classification_baselines,
                                     median_baselines=median_baselines,
                                     method_filter={'Anchors', 'LORESA'},
                                     filename='summary_fidelity_rules_only.png',
                                     font_scale=0.5, show_legend=True,
                                     hspace=0.70, brace_y_base=-0.67,
                                     sync_reg_yaxes=False)

    if data is not None:
        _plot_fidelity_gap(all_metrics, data, output_path)


_VALIDITY_METHODS = {'CoMTE', 'DiCE', 'TSEvo', 'Anchors', 'LORESA'}


def _plot_validity_per_dataset(all_metrics, output_path):
    """Bar plot of success rate per method for each task, single row."""
    validity = all_metrics.get('validity', {})
    if not validity:
        return
    exp_types = _sorted_datasets(validity.keys())
    if not exp_types:
        return

    n = len(exp_types)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 5.2), squeeze=False)
    axes = axes[0]
    for idx, exp_type in enumerate(exp_types):
        ax = axes[idx]
        ds_data = validity[exp_type]
        methods = [m for m in METHOD_ORDER if m in ds_data and m in _VALIDITY_METHODS]
        methods += sorted(m for m in ds_data if m not in METHOD_ORDER and m in _VALIDITY_METHODS)
        success_rates = [1.0 - ds_data[m]['failure_rate'] for m in methods]
        colors = [_method_color(m) for m in methods]

        for i in range(0, len(methods), 2):
            ax.axvspan(i - 0.5, i + 0.5, color='#f0f0f0', zorder=0)
        bars = ax.bar(range(len(methods)), success_rates, width=0.9,
                      color=colors, alpha=0.85, zorder=2)
        for i, bar in enumerate(bars):
            val = f'{success_rates[i]:.2f}'
            if success_rates[i] > 0.9:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() - 0.02,
                        val, ha='center', va='top', fontsize=15, fontweight='bold', color='white')
            else:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                        val, ha='center', va='bottom', fontsize=15, fontweight='bold')

        ax.set_xticks(range(len(methods)))
        xlabels = ax.set_xticklabels(_display_names(methods), rotation=90,
                                      ha='center', fontsize=17)
        _color_tick_labels(xlabels, methods)
        if idx == 0:
            ax.set_ylabel('Validity', fontsize=18)
        ax.tick_params(axis='y', labelsize=16)
        ax.set_title(DATASET_DISPLAY.get(exp_type, exp_type), fontsize=19)
        ax.set_xlim(-0.5, len(methods) - 0.5)
        ax.set_ylim(0, 1.05)
        ax.spines['top'].set_visible(False)
        ax.axhline(y=0, color='grey', linewidth=0.5)

    # Reserve bottom space for tick labels + braces
    fig.tight_layout(rect=[0, 0.35, 1, 1])
    # Draw braces after layout so axis positions are stable.
    # Measure actual tick label extent to place braces below them.
    fig.canvas.draw()
    for ax in axes:
        ds_idx = list(axes).index(ax)
        exp_type = exp_types[ds_idx]
        ds_data = validity[exp_type]
        methods = [m for m in METHOD_ORDER if m in ds_data and m in _VALIDITY_METHODS]
        methods += sorted(m for m in ds_data if m not in METHOD_ORDER and m in _VALIDITY_METHODS)
        # Find lowest tick label extent in axis fraction
        renderer = fig.canvas.get_renderer()
        lowest_y = 0.0
        for label in ax.get_xticklabels():
            bbox = label.get_window_extent(renderer=renderer)
            bbox_ax = bbox.transformed(ax.transAxes.inverted())
            lowest_y = min(lowest_y, bbox_ax.y0)
        # Place braces 0.06 below the lowest label
        _add_method_group_braces(ax, methods, fontsize=14, y_base=lowest_y - 0.06)

    plt.savefig(os.path.join(output_path, 'validity_per_dataset.png'),
                dpi=300, bbox_inches='tight')
    plt.close()


def plot_validity_figures(all_metrics, output_path):
    """Generate validity figures."""
    os.makedirs(output_path, exist_ok=True)
    _plot_validity_per_dataset(all_metrics, output_path)


_TRADEOFF_METRICS = [
    ('stability', 'Stability'),
    ('complexity', 'Complexity'),
    ('runtime', 'Runtime (x fwd pass)'),
    ('fidelity_precision', 'Fidelity'),
    ('fidelity_coverage', 'Coverage'),
]

_LOG_TRADEOFF = {'runtime'}


def plot_metric_tradeoffs_method_level(all_metrics, output_path):
    """One figure per dataset: lower-triangle grid of scatterplots, each point = one method's mean."""
    os.makedirs(output_path, exist_ok=True)

    metrics_keys = [k for k, _ in _TRADEOFF_METRICS]
    metrics_labels = [l for _, l in _TRADEOFF_METRICS]
    n_m = len(metrics_keys)

    fidelity = all_metrics.get('fidelity', {})

    for exp_type in _sorted_datasets(all_metrics.get('stability', {}).keys()):
        # Collect per-method means
        method_vals = {}  # method -> {metric_key: mean}
        all_methods_here = set()
        for mk in metrics_keys:
            if mk.startswith('fidelity_'):
                # Pull from fidelity sub-dict
                fid_key = mk.replace('fidelity_', '')  # 'precision' or 'coverage'
                for method, entry in fidelity.get(exp_type, {}).items():
                    mean_val = entry.get(fid_key)
                    if mean_val is not None and not np.isnan(mean_val):
                        method_vals.setdefault(method, {})[mk] = mean_val
                        all_methods_here.add(method)
            else:
                for method, entry in all_metrics.get(mk, {}).get(exp_type, {}).items():
                    mean_val = entry.get('mean')
                    if mean_val is not None and not np.isnan(mean_val):
                        method_vals.setdefault(method, {})[mk] = mean_val
                        all_methods_here.add(method)

        methods = _sorted_methods(all_methods_here)
        if len(methods) < 2:
            continue

        # Lower triangle only (no diagonal): n_pairs rows/cols
        pairs = [(r, c) for r in range(1, n_m) for c in range(r)]
        n_pairs = len(pairs)
        n_cols = min(n_m - 1, 4)
        n_rows = math.ceil(n_pairs / n_cols)

        fig, axes = plt.subplots(n_rows, n_cols,
                                  figsize=(4.5 * n_cols, 4 * n_rows), squeeze=False)

        for p_idx, (row, col) in enumerate(pairs):
            ax = axes[p_idx // n_cols][p_idx % n_cols]
            mk_x, mk_y = metrics_keys[col], metrics_keys[row]
            all_x, all_y = [], []
            for method in methods:
                x_val = method_vals.get(method, {}).get(mk_x)
                y_val = method_vals.get(method, {}).get(mk_y)
                if x_val is None or y_val is None:
                    continue
                all_x.append(x_val)
                all_y.append(y_val)
                color = _METHOD_COLORS.get(method, '#888888')
                ax.scatter(x_val, y_val, c=color, s=80, zorder=3,
                           edgecolors='white', linewidth=0.5)
                ax.annotate(_display_name(method), (x_val, y_val),
                            fontsize=7, ha='left', va='bottom',
                            xytext=(4, 4), textcoords='offset points',
                            color=color)

            if len(all_x) >= 3:
                r_p, _ = pearsonr(all_x, all_y)
                tau, _ = kendalltau(all_x, all_y)
                ax.text(0.03, 0.97, f'Pearson r={r_p:.2f}\nKendall \u03c4={tau:.2f}',
                        transform=ax.transAxes, fontsize=9, va='top',
                        bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8))

            if mk_x in _LOG_TRADEOFF:
                ax.set_xscale('log')
            if mk_y in _LOG_TRADEOFF:
                ax.set_yscale('log')
            ax.set_xlabel(metrics_labels[col], fontsize=11)
            ax.set_ylabel(metrics_labels[row], fontsize=11)
            ax.grid(alpha=0.2)

        # Hide unused axes
        for p_idx in range(n_pairs, n_rows * n_cols):
            axes[p_idx // n_cols][p_idx % n_cols].set_visible(False)

        fig.suptitle(f'{DATASET_DISPLAY.get(exp_type, exp_type)} — Method-Level Metric Tradeoffs',
                     fontsize=16, fontweight='bold')
        fig.tight_layout()
        plt.savefig(os.path.join(output_path, f'tradeoff_method_{exp_type}.png'),
                    dpi=300, bbox_inches='tight')
        plt.close()

    # --- Summary figure: average across datasets ---
    fidelity = all_metrics.get('fidelity', {})
    all_exp_types = _sorted_datasets(all_metrics.get('stability', {}).keys())
    if len(all_exp_types) < 2:
        return

    # Collect per-method means averaged across datasets
    method_avg = {}  # method -> {metric_key: [values across datasets]}
    for exp_type in all_exp_types:
        for mk in metrics_keys:
            if mk.startswith('fidelity_'):
                fid_key = mk.replace('fidelity_', '')
                for method, entry in fidelity.get(exp_type, {}).items():
                    mean_val = entry.get(fid_key)
                    if mean_val is not None and not np.isnan(mean_val):
                        method_avg.setdefault(method, {}).setdefault(mk, []).append(mean_val)
            else:
                for method, entry in all_metrics.get(mk, {}).get(exp_type, {}).items():
                    mean_val = entry.get('mean')
                    if mean_val is not None and not np.isnan(mean_val):
                        method_avg.setdefault(method, {}).setdefault(mk, []).append(mean_val)

    # Average across datasets
    method_vals_avg = {}
    for method, mk_lists in method_avg.items():
        method_vals_avg[method] = {mk: float(np.mean(vals)) for mk, vals in mk_lists.items()}

    methods = _sorted_methods(method_vals_avg.keys())
    if len(methods) < 2:
        return

    pairs = [(r, c) for r in range(1, n_m) for c in range(r)]
    n_pairs = len(pairs)
    n_cols_s = min(n_m - 1, 4)
    n_rows_s = math.ceil(n_pairs / n_cols_s)

    fig, axes = plt.subplots(n_rows_s, n_cols_s,
                              figsize=(4.5 * n_cols_s, 4 * n_rows_s), squeeze=False)

    for p_idx, (row, col) in enumerate(pairs):
        ax = axes[p_idx // n_cols_s][p_idx % n_cols_s]
        mk_x, mk_y = metrics_keys[col], metrics_keys[row]
        all_x, all_y = [], []
        for method in methods:
            x_val = method_vals_avg.get(method, {}).get(mk_x)
            y_val = method_vals_avg.get(method, {}).get(mk_y)
            if x_val is None or y_val is None:
                continue
            all_x.append(x_val)
            all_y.append(y_val)
            color = _METHOD_COLORS.get(method, '#888888')
            ax.scatter(x_val, y_val, c=color, s=80, zorder=3,
                       edgecolors='white', linewidth=0.5)
            ax.annotate(_display_name(method), (x_val, y_val),
                        fontsize=7, ha='left', va='bottom',
                        xytext=(4, 4), textcoords='offset points',
                        color=color)

        if len(all_x) >= 3:
            r_p, _ = pearsonr(all_x, all_y)
            tau, _ = kendalltau(all_x, all_y)
            ax.text(0.03, 0.97, f'Pearson r={r_p:.2f}\nKendall \u03c4={tau:.2f}',
                    transform=ax.transAxes, fontsize=9, va='top',
                    bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8))

        if mk_x in _LOG_TRADEOFF:
            ax.set_xscale('log')
        if mk_y in _LOG_TRADEOFF:
            ax.set_yscale('log')
        ax.set_xlabel(metrics_labels[col], fontsize=11)
        ax.set_ylabel(metrics_labels[row], fontsize=11)
        ax.grid(alpha=0.2)

    for p_idx in range(n_pairs, n_rows_s * n_cols_s):
        axes[p_idx // n_cols_s][p_idx % n_cols_s].set_visible(False)

    fig.suptitle('Average Across Tasks — Method-Level Metric Tradeoffs',
                 fontsize=16, fontweight='bold')
    fig.tight_layout()
    plt.savefig(os.path.join(output_path, 'tradeoff_method_summary.png'),
                dpi=300, bbox_inches='tight')
    plt.close()


def plot_metric_tradeoffs_instance_level(all_data, all_metrics, output_path,
                                         forward_pass_map=None):
    """One figure per dataset: grid of scatterplots, each point = one instance, colored by method.

    Uses the per-instance values from the 'values' lists in all_metrics.
    Since values lists may not align across metrics (different filtering),
    this recomputes per-instance metrics from the raw data.
    """
    from analysis.explanation_metrics import _get_comparison_array
    from analysis.similarity_metrics import (
        complexity_spectral_entropy, SIMILARITY_FNS, to_comparison_vector,
    )
    from analysis._shared import get_method_type as _get_method_type

    os.makedirs(output_path, exist_ok=True)
    complexity_fn = complexity_spectral_entropy

    metrics_keys = [k for k, _ in _TRADEOFF_METRICS]
    metrics_labels = [l for _, l in _TRADEOFF_METRICS]
    n_m = len(metrics_keys)

    for exp_type in _sorted_datasets(all_data.keys()):
        instances = all_data[exp_type]

        # Compute per-instance metrics: {(inst_key, method): {metric: value}}
        inst_metrics = {}

        fp_time = None
        rt_data = all_metrics.get('runtime', {}).get(exp_type, {})
        # Infer forward pass normalization from ratio of raw to normalized values
        # (forward_pass_map not available here, so use runtime values directly)

        for inst_key, inst_data in instances.items():
            for method, mdata in inst_data['methods'].items():
                key = (inst_key, method)
                vals = {}

                # Complexity
                mtype = _get_method_type(method)
                is_bin = mtype in ('cf', 'rb')
                run_complexities = []
                for run_id in mdata['runs']:
                    arr = _get_comparison_array(mdata, method, run_id)
                    if arr is not None:
                        run_complexities.append(complexity_fn(arr, level='feature',
                                                              is_binary=is_bin))
                if run_complexities:
                    vals['complexity'] = float(np.mean(run_complexities))

                # Stability
                run_ids = sorted(mdata['runs'].keys())
                if len(run_ids) >= 2:
                    metric_name = 'cosine'  # default; could use sim_config
                    fast_fn = SIMILARITY_FNS[metric_name]
                    pair_sims = []
                    for r1, r2 in combinations(run_ids, 2):
                        a1 = _get_comparison_array(mdata, method, r1)
                        a2 = _get_comparison_array(mdata, method, r2)
                        if a1 is not None and a2 is not None:
                            v1 = to_comparison_vector(a1, 'feature', is_binary=is_bin)
                            v2 = to_comparison_vector(a2, 'feature', is_binary=is_bin)
                            pair_sims.append(fast_fn(v1, v2))
                    if pair_sims:
                        vals['stability'] = float(np.mean(pair_sims))

                # Runtime
                run_meta = mdata.get('run_meta', {})
                if run_meta:
                    seed_rts = [float(rm['runtime_s']) for rm in run_meta.values()
                                if rm.get('runtime_s') is not None]
                    if seed_rts:
                        vals['runtime'] = float(np.mean(seed_rts))
                elif mdata.get('runtime_s') is not None:
                    vals['runtime'] = float(mdata['runtime_s'])

                if vals:
                    inst_metrics[key] = vals

        if not inst_metrics:
            continue

        # Instance-level uses only stability/complexity/runtime (computable per-instance)
        inst_keys_list = [k for k, _ in _TRADEOFF_METRICS if not k.startswith('fidelity_')]
        inst_labels = [l for k, l in _TRADEOFF_METRICS if not k.startswith('fidelity_')]
        n_inst_m = len(inst_keys_list)

        all_methods_here = sorted({m for (_, m) in inst_metrics.keys()})
        methods = [m for m in METHOD_ORDER if m in all_methods_here]
        methods += [m for m in all_methods_here if m not in METHOD_ORDER]

        pairs = [(r, c) for r in range(1, n_inst_m) for c in range(r)]
        n_pairs = len(pairs)
        n_cols = min(n_inst_m - 1, 4)
        n_rows_fig = math.ceil(n_pairs / n_cols)

        fig, axes = plt.subplots(n_rows_fig, n_cols,
                                  figsize=(4.5 * n_cols, 4 * n_rows_fig), squeeze=False)

        for p_idx, (row, col) in enumerate(pairs):
            ax = axes[p_idx // n_cols][p_idx % n_cols]
            mk_x, mk_y = inst_keys_list[col], inst_keys_list[row]
            all_x, all_y = [], []
            for method in methods:
                x_vals, y_vals = [], []
                for k, v in inst_metrics.items():
                    if k[1] != method:
                        continue
                    xv = v.get(mk_x)
                    yv = v.get(mk_y)
                    if xv is not None and yv is not None:
                        x_vals.append(xv)
                        y_vals.append(yv)
                if x_vals:
                    color = _METHOD_COLORS.get(method, '#888888')
                    ax.scatter(x_vals, y_vals, c=color, s=12, alpha=0.4,
                               edgecolors='none', label=_display_name(method))
                    all_x.extend(x_vals)
                    all_y.extend(y_vals)

            if len(all_x) >= 10:
                r_p, _ = pearsonr(all_x, all_y)
                tau, _ = kendalltau(all_x, all_y)
                ax.text(0.03, 0.97, f'Pearson r={r_p:.2f}\nKendall \u03c4={tau:.2f}',
                        transform=ax.transAxes, fontsize=9, va='top',
                        bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8))

            if mk_x in _LOG_TRADEOFF:
                ax.set_xscale('log')
            if mk_y in _LOG_TRADEOFF:
                ax.set_yscale('log')
            ax.set_xlabel(inst_labels[col], fontsize=11)
            ax.set_ylabel(inst_labels[row], fontsize=11)
            ax.grid(alpha=0.2)

        # Hide unused axes
        for p_idx in range(n_pairs, n_rows_fig * n_cols):
            axes[p_idx // n_cols][p_idx % n_cols].set_visible(False)

        # Legend
        handles = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=
                    _METHOD_COLORS.get(m, '#888888'), markersize=8, label=_display_name(m))
                    for m in methods]
        fig.legend(handles=handles, loc='upper right', fontsize=8, ncol=1,
                   bbox_to_anchor=(0.99, 0.99))

        fig.suptitle(f'{DATASET_DISPLAY.get(exp_type, exp_type)} — Instance-Level Metric Tradeoffs',
                     fontsize=16, fontweight='bold')
        fig.tight_layout(rect=[0, 0, 0.88, 0.96])
        plt.savefig(os.path.join(output_path, f'tradeoff_instance_{exp_type}.png'),
                    dpi=300, bbox_inches='tight')
        plt.close()


def plot_features_changed_vs_complexity(all_data, output_path,
                                         complexity_metric='spectral_entropy',
                                         level='feature'):
    """Scatter plot: proportion of features changed vs complexity for CF/rule methods.

    Produces two figures:
    - Per-dataset: one subplot per dataset
    - Summary: all datasets pooled into one plot
    """
    from analysis._shared import COUNTERFACTUAL_METHODS, RULE_METHODS
    from analysis.similarity_metrics import complexity_spectral_entropy
    from analysis.explanation_metrics import _get_comparison_array

    complexity_fn = complexity_spectral_entropy
    target_methods = COUNTERFACTUAL_METHODS | RULE_METHODS

    os.makedirs(output_path, exist_ok=True)
    sorted_types = _sorted_datasets(all_data.keys())
    n_ds = len(sorted_types)
    if n_ds == 0:
        return

    # Collect data per (dataset, method)
    scatter_data = {}  # (exp_type, method) -> (props_list, complexities_list)
    for exp_type in sorted_types:
        instances = all_data[exp_type]
        for method in METHOD_ORDER:
            if method not in target_methods:
                continue
            props = []
            complexities = []
            for inst_data in instances.values():
                mdata = inst_data['methods'].get(method)
                if mdata is None:
                    continue
                masks = mdata.get('masks', {})
                for run_id in mdata['runs']:
                    mask = masks.get(run_id)
                    if mask is None:
                        continue
                    sq = mask.squeeze(0) if mask.ndim == 3 else mask  # (T, F)
                    n_features = sq.shape[-1]
                    feature_changed = (np.abs(sq) > 1e-6).any(axis=0)
                    prop_changed = float(feature_changed.sum()) / n_features

                    arr = _get_comparison_array(mdata, method, run_id)
                    if arr is not None:
                        c = complexity_fn(arr, level=level, is_binary=True)
                        props.append(prop_changed)
                        complexities.append(c)
            if props:
                scatter_data[(exp_type, method)] = (props, complexities)

    # --- Per-dataset figure ---
    fig, axes = plt.subplots(1, n_ds, figsize=(5 * n_ds, 4.5), squeeze=False)
    axes = axes[0]

    for ds_idx, exp_type in enumerate(sorted_types):
        ax = axes[ds_idx]
        for method in METHOD_ORDER:
            if (exp_type, method) not in scatter_data:
                continue
            props, complexities = scatter_data[(exp_type, method)]
            color = _METHOD_COLORS.get(method, '#888888')
            ax.scatter(props, complexities, c=color, alpha=0.3, s=12,
                       edgecolors='none', label=_display_name(method))

        ax.set_xlabel('Proportion of Features in Explanation', fontsize=15)
        ax.set_ylabel('Complexity', fontsize=15)
        ax.set_title(DATASET_DISPLAY.get(exp_type, exp_type), fontsize=17)
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.tick_params(labelsize=12)
        leg = ax.legend(fontsize=11, loc='best')
        for lh in leg.legend_handles:
            lh.set_alpha(1.0)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_path, 'features_changed_vs_complexity.png'),
                dpi=300, bbox_inches='tight')
    plt.close()

    # --- Summary figure: all datasets pooled ---
    fig, ax = plt.subplots(figsize=(6, 5))

    for method in METHOD_ORDER:
        if method not in target_methods:
            continue
        all_props = []
        all_comp = []
        for exp_type in sorted_types:
            if (exp_type, method) in scatter_data:
                p, c = scatter_data[(exp_type, method)]
                all_props.extend(p)
                all_comp.extend(c)
        if not all_props:
            continue
        color = _METHOD_COLORS.get(method, '#888888')
        ax.scatter(all_props, all_comp, c=color, alpha=0.3, s=12,
                   edgecolors='none', label=_display_name(method))

    ax.set_xlabel('Proportion of Features in Explanation', fontsize=16)
    ax.set_ylabel('Complexity', fontsize=16)
    ax.set_title('All Tasks — Features Changed vs Complexity', fontsize=18)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.tick_params(labelsize=13)
    leg = ax.legend(fontsize=12, loc='best')
    for lh in leg.legend_handles:
        lh.set_alpha(1.0)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_path, 'summary_features_changed_vs_complexity.png'),
                dpi=300, bbox_inches='tight')
    plt.close()
