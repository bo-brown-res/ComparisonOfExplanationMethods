import traceback

import numpy as np
import torch


def explain_LIME(model, explanation_config, xy_to_explain, xy_background):
    m_device = model.device if hasattr(model, 'device') else 'cpu'
    x_to_explain = torch.from_numpy(xy_to_explain['x']).to(m_device)
    background_x = torch.from_numpy(xy_background['x']).to(m_device)
    x_original_shape = xy_to_explain['x'].shape

    from _external_libs.lime.lime.lime_tabular import LimeTabularExplainer

    flat_background = background_x.flatten(1).cpu().numpy()
    flat_feature_names = []
    for i in range(background_x.shape[1]):
        flat_feature_names += [f"{x}_{i}" for x in explanation_config['feature_names']]

    from utils.enums import Tasks
    output_mode = "regression" if Tasks.IS_REGRESSION(explanation_config['task']) else "classification"
    print(f"LIME output mode is {output_mode} with y shape {xy_background['y'].shape}")

    explainer = LimeTabularExplainer(
        flat_background,
        mode=output_mode,
        feature_names=flat_feature_names,
        discretize_continuous=False
    )

    lime_dict = None
    succeeded = True
    try:
        exp = explainer.explain_instance(
            x_to_explain.cpu().numpy().flatten(),
            model,
            num_features=flat_background.shape[-1],
            top_labels=None
        )
        fin_exp = np.zeros(flat_background.shape[-1])
        for exp_loc, exp_val in exp.local_exp[1]:
            fin_exp[exp_loc] = exp_val
        fin_exp = fin_exp.reshape(x_original_shape)
        lime_dict = {
            'exp': fin_exp,
            'model_mode': exp.mode,
            'model_intercept': exp.intercept,
            'model_coefs': exp.local_exp,
            'model_map': exp.as_list(),
            'model_local_pred': exp.local_pred,
        }
    except Exception:
        print(f"Exception running LIME: {traceback.format_exc()}")
        succeeded = False

    return lime_dict, succeeded


def explain_LIMEL1(model, explanation_config, xy_to_explain, xy_background):
    m_device = model.device if hasattr(model, 'device') else 'cpu'
    x_to_explain = torch.from_numpy(xy_to_explain['x']).to(m_device)
    background_x = torch.from_numpy(xy_background['x']).to(m_device)
    x_original_shape = xy_to_explain['x'].shape

    from _external_libs.lime.lime.lime_tabular import LimeTabularExplainer
    from sklearn.linear_model import Lasso

    flat_background = background_x.flatten(1).cpu().numpy()
    flat_feature_names = []
    for i in range(background_x.shape[1]):
        flat_feature_names += [f"{x}_{i}" for x in explanation_config['feature_names']]

    from utils.enums import Tasks
    output_mode = "regression" if Tasks.IS_REGRESSION(explanation_config['task']) else "classification"
    print(f"LIME output mode is {output_mode} with y shape {xy_background['y'].shape}")

    explainer = LimeTabularExplainer(
        flat_background,
        mode=output_mode,
        feature_names=flat_feature_names,
        discretize_continuous=False
    )

    lime_dict = None
    succeeded = True
    try:
        exp = explainer.explain_instance(
            x_to_explain.cpu().numpy().flatten(),
            model,
            num_features=flat_background.shape[-1],
            top_labels=None,
            model_regressor=Lasso(alpha=0.01, fit_intercept=True, max_iter=10000)
        )
        fin_exp = np.zeros(flat_background.shape[-1])
        for exp_loc, exp_val in exp.local_exp[1]:
            fin_exp[exp_loc] = exp_val
        fin_exp = fin_exp.reshape(x_original_shape)
        lime_dict = {
            'exp': fin_exp,
            'model_mode': exp.mode,
            'model_intercept': exp.intercept,
            'model_coefs': exp.local_exp,
            'model_map': exp.as_list(),
            'model_local_pred': exp.local_pred,
        }
    except Exception:
        print(f"Exception running LIME: {traceback.format_exc()}")
        succeeded = False

    return lime_dict, succeeded
