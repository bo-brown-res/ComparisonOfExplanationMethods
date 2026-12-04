import numpy as np

import torch
from utils.enums import Tasks


def explain_FeaturePermutation(model, explanation_config, xy_to_explain, xy_background):
    x_to_explain = xy_to_explain['x']
    gt_y_to_explain = xy_to_explain['gt_y_to_explain']
    background_x = xy_background['x']
    x_original_shape = xy_to_explain['x'].shape

    orig_instance_out = model({'x': x_to_explain})

    # When force_binary_output=True, wrapper collapses output to [other, target]
    # so target is always at index -1 regardless of the original class index
    dim2_idx = model.dim2_to_explain
    if dim2_idx is not None and getattr(model, 'force_binary_output', False):
        dim2_idx = -1

    feature_importance = None
    succeeded = True
    try:
        if Tasks.IS_MULTILABEL(explanation_config['task']):
            orig_instance_out = orig_instance_out[:, None]
            gt_y_to_explain = gt_y_to_explain[:, model.dim1_to_explain:model.dim1_to_explain+1]
        if Tasks.IS_SEQUENCE(explanation_config['task']) or Tasks.IS_REGRESSION(explanation_config['task']):
            orig_instance_out = orig_instance_out[:, None]
            gt_y_to_explain = gt_y_to_explain.reshape(1,1)

        if dim2_idx is not None:
            orig_out = orig_instance_out[..., dim2_idx]
        else:
            orig_out = orig_instance_out

        feature_importance = np.zeros_like(x_to_explain)

        with torch.no_grad():
            for f_num in range(x_to_explain.shape[-1]):
                perturbed_f_data = np.repeat(x_to_explain, background_x.shape[0], axis=0)
                perturbed_f_data[:, :, f_num] = np.tile(background_x[:, :, f_num], (x_to_explain.shape[0], 1))

                outs_perturbed_f = model({'x': perturbed_f_data})

                if Tasks.IS_MULTILABEL(explanation_config['task']) or Tasks.IS_SEQUENCE(explanation_config['task']) or Tasks.IS_REGRESSION(explanation_config['task']):
                    outs_perturbed_f = outs_perturbed_f[:, None]

                if dim2_idx is not None:
                    perturbed_out = outs_perturbed_f[..., dim2_idx]
                else:
                    raise NotImplementedError("Feature permutation only implemented for dim2_to_explain set models")

                diffs = (np.repeat(orig_out, background_x.shape[0], axis=0) - perturbed_out)
                diffs = diffs.reshape(x_to_explain.shape[0], background_x.shape[0], *diffs.shape[1:])
                pred_diff = np.mean(diffs, axis=1)
                shaped_pred_diff = np.repeat(pred_diff[:,None], feature_importance.shape[1], axis=1)
                # if pred_diff > 2.0:
                #     import xgboost as xgb
                #     import matplotlib
                #     matplotlib.use("agg")
                #     import matplotlib.pyplot as plt
                #     xgb.plot_importance(model.model.model, max_num_features=10)
                #     plt.savefig("feature_importance.png")
                                
                if shaped_pred_diff.ndim == 2:
                    shaped_pred_diff = shaped_pred_diff[:,:,None]
                feature_importance[:, :, f_num:f_num+1] = shaped_pred_diff

        feature_importance = feature_importance.reshape(x_original_shape)
    except Exception as ex:
        import traceback
        print(f"Exception running FeaturePermutation was {traceback.format_exc()}")
        succeeded = False

    return feature_importance, succeeded


def explain_FeatureTimePermutation(model, explanation_config, xy_to_explain, xy_background):
    x_to_explain = xy_to_explain['x']
    gt_y_to_explain = xy_to_explain['gt_y_to_explain']
    background_x = xy_background['x']
    x_original_shape = xy_to_explain['x'].shape

    max_bg = explanation_config.get('n_background_limited', 1000)
    if background_x.shape[0] > max_bg:
        bg_indices = np.random.choice(background_x.shape[0], max_bg, replace=False)
        background_x = background_x[bg_indices]

    orig_instance_out = model({'x': x_to_explain})

    # When force_binary_output=True, wrapper collapses output to [other, target]
    # so target is always at index -1 regardless of the original class index
    dim2_idx = model.dim2_to_explain
    if dim2_idx is not None and getattr(model, 'force_binary_output', False):
        dim2_idx = -1

    feature_importance = None
    succeeded = True
    try:
        if Tasks.IS_MULTILABEL(explanation_config['task']):
            orig_instance_out = orig_instance_out[:, None]
            gt_y_to_explain = gt_y_to_explain[:, model.dim1_to_explain:model.dim1_to_explain+1]
        if Tasks.IS_SEQUENCE(explanation_config['task']) or Tasks.IS_REGRESSION(explanation_config['task']):
            orig_instance_out = orig_instance_out[:, None]
            gt_y_to_explain = gt_y_to_explain.reshape(1,1)

        if dim2_idx is not None:
            orig_out = orig_instance_out[..., dim2_idx]
        else:
            orig_out = orig_instance_out

        feature_importance = np.zeros_like(x_to_explain)
        bg_sz = background_x.shape[0]
        f_sz = background_x.shape[-1]
        batch_sz = x_to_explain.shape[0]
        t_sz = x_to_explain.shape[-2]
        samples_per_t = bg_sz * f_sz
        time_batch_size = explanation_config.get('time_batch_size', 50)

        is_multilabel_or_seq = (Tasks.IS_MULTILABEL(explanation_config['task'])
                                or Tasks.IS_SEQUENCE(explanation_config['task']))

        with torch.no_grad():
            for inst_id in range(batch_sz):
                inst_x = x_to_explain[inst_id:inst_id+1]
                inst_out = orig_out[inst_id:inst_id+1]

                for t_start in range(0, t_sz, time_batch_size):
                    t_end = min(t_start + time_batch_size, t_sz)
                    n_t = t_end - t_start
                    total_samples = n_t * samples_per_t

                    perturbed = np.tile(inst_x, (total_samples, 1, 1))

                    for t_off in range(n_t):
                        t_num = t_start + t_off
                        for f_num in range(f_sz):
                            idx = (t_off * f_sz + f_num) * bg_sz
                            perturbed[idx:idx + bg_sz, t_num, f_num] = background_x[:, t_num, f_num]

                    outs_perturbed = model({'x': perturbed})

                    if is_multilabel_or_seq or Tasks.IS_REGRESSION(explanation_config['task']):
                        outs_perturbed = outs_perturbed[:, None]

                    if dim2_idx is not None:
                        perturbed_out = outs_perturbed[..., dim2_idx]
                    else:
                        raise NotImplementedError("Feature permutation only implemented for dim2_to_explain set models")

                    for t_off in range(n_t):
                        t_num = t_start + t_off
                        for f_num in range(f_sz):
                            idx = (t_off * f_sz + f_num) * bg_sz
                            pred_diff = np.mean(inst_out - perturbed_out[idx:idx + bg_sz])
                            feature_importance[inst_id, t_num, f_num] = pred_diff

        feature_importance = feature_importance.reshape(x_original_shape)

    except Exception as ex:
        import traceback
        print(f"Exception running FeatureTimePermutation was {traceback.format_exc()}")
        succeeded = False

    return feature_importance, succeeded
