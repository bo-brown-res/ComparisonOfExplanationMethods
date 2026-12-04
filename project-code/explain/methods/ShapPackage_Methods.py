import gc

import numpy as np

from explain.explain_utils import Tasks


def explain_SHAP(model, explanation_config, xy_to_explain, xy_background):
    import shap
    from shap import maskers

    x_to_explain = xy_to_explain['x'].reshape(xy_to_explain['x'].shape[0], -1)
    background_x = xy_background['x'].reshape(-1, x_to_explain.shape[-1])
    n_sampling_per = explanation_config['n_sampling_per']
    n_iters_per = explanation_config['shap_numiters']
    x_original_shape = xy_to_explain['x'].shape
    num_features = x_to_explain.shape[-1]
    assert isinstance(background_x, np.ndarray), f"background_x must by of type np.ndarray, found {type(background_x)}"
    assert isinstance(x_to_explain, np.ndarray), f"x_to_explain must by of type np.ndarray, found {type(x_to_explain)}"

    auto_nsamples = explanation_config.get('shap_auto_nsamples', True)
    recommended = 2 * num_features + 1
    if auto_nsamples and n_sampling_per < recommended:
        print(f"INFO - SHAP auto_nsamples: bumping n_sampling_per from {n_sampling_per} to {recommended}")
        n_sampling_per = recommended

    try:
        model.eval()
    except:
        print(f"INFO - Model of type {type(model)} does not have eval() method.")

    fast_model = model.get_callable('SHAP')

    if auto_nsamples:
        shap_masker = maskers.Independent(
            background_x,
            max_samples=n_iters_per
        )
    else:
        shap_masker = maskers.Independent(background_x)

    shap_masker.default_batch_size = explanation_config['shap_batchsize']

    explainer_SHAP = shap.Explainer(
        fast_model,
        masker=shap_masker,
        algorithm="permutation",
    )

    attribution_final = None
    succeeded = True
    try:
        attribution_values = explainer_SHAP(x_to_explain, max_evals=n_sampling_per)

        if Tasks.IS_REGRESSION(explanation_config['task']):
            attribution_final = attribution_values.values.reshape(x_original_shape)
        else:
            parts = []
            pred_dim = model(x_to_explain).argmax(-1)
            for inst_id, px in enumerate(pred_dim):
                parts.append(attribution_values.values[inst_id, ..., px].reshape([1]+list(x_original_shape)[1:]))
            attribution_final = np.concatenate(parts, axis=0)

    except Exception as ex:
        import traceback
        print(f"Exception running SHAP was {traceback.format_exc()}")
        succeeded = False

    del explainer_SHAP, shap_masker, background_x
    gc.collect()

    return attribution_final, succeeded


def explain_MedianSHAP(model, explanation_config, xy_to_explain, xy_background):
    import shap
    from shap import maskers

    x_to_explain = xy_to_explain['x'].reshape(xy_to_explain['x'].shape[0], -1)
    background_x = xy_background['x'].reshape(-1, x_to_explain.shape[-1])
    n_sampling_per = explanation_config['n_sampling_per']
    n_iters_per = explanation_config['shap_numiters']
    x_original_shape = xy_to_explain['x'].shape
    num_features = x_to_explain.shape[-1]
    assert isinstance(background_x, np.ndarray), f"background_x must by of type np.ndarray, found {type(background_x)}"
    assert isinstance(x_to_explain, np.ndarray), f"x_to_explain must by of type np.ndarray, found {type(x_to_explain)}"

    auto_nsamples = explanation_config.get('shap_auto_nsamples', True)
    recommended = 2 * num_features + 1
    if auto_nsamples and n_sampling_per < recommended:
        print(f"INFO - MedianSHAP auto_nsamples: bumping n_sampling_per from {n_sampling_per} to {recommended}")
        n_sampling_per = recommended

    background_x = np.expand_dims(np.median(background_x, axis=0), axis=0)

    fast_model = model.get_callable('MedianSHAP')

    if auto_nsamples:
        shap_masker = maskers.Independent(background_x, max_samples=n_iters_per)
    else:
        shap_masker = maskers.Independent(background_x)
    explainer_SHAP = shap.Explainer(fast_model, masker=shap_masker)

    attribution_final = None
    succeeded = True
    try:
        attribution_values = explainer_SHAP(x_to_explain, max_evals=n_sampling_per)

        if Tasks.IS_REGRESSION(explanation_config['task']):
            attribution_final = attribution_values.values.reshape(x_original_shape)
        else:
            parts = []
            pred_dim = model(x_to_explain).argmax(-1)
            for inst_id, px in enumerate(pred_dim):
                parts.append(attribution_values.values[inst_id, ..., px].reshape([1]+list(x_original_shape)[1:]))
            attribution_final = np.concatenate(parts, axis=0)

    except Exception as ex:
        import traceback
        print(f"Exception running MedianSHAP was {traceback.format_exc()}")
        succeeded = False

    del explainer_SHAP, shap_masker, background_x
    gc.collect()

    return attribution_final, succeeded


def explain_KernelSHAP(model, explanation_config, xy_to_explain, xy_background):
    import shap

    x_to_explain = xy_to_explain['x'].reshape(xy_to_explain['x'].shape[0],-1)
    background_x = xy_background['x'].reshape(-1, x_to_explain.shape[-1])
    x_original_shape = xy_to_explain['x'].shape

    n_sampling_per = explanation_config['n_sampling_per']
    num_features = x_to_explain.shape[-1]

    auto_nsamples = explanation_config.get('shap_auto_nsamples', True)
    recommended = 2 * num_features + 1
    if auto_nsamples:
        if n_sampling_per < recommended:
            print(f"INFO - KernelSHAP auto_nsamples: bumping n_sampling_per from {n_sampling_per} to {recommended}")
            n_sampling_per = recommended
        if 'shap_samples' in explanation_config:
            subset_size = explanation_config['shap_samples']
            background_x = background_x[:subset_size]

    if model.config['model_type'] != 'sklearn':
        model.eval()

    fast_model = model.get_callable('KernelSHAP')

    explainer_KernelSHAP = shap.KernelExplainer(
        fast_model,
        data=background_x,
        use_batching=True)

    attribution_final = None
    succeeded = True
    try:
        attribution_values = explainer_KernelSHAP(
            x_to_explain,
            silent=False,
            gc_collect=True,
            nsamples=n_sampling_per,
        )

        if Tasks.IS_REGRESSION(explanation_config['task']):
            attribution_final = attribution_values.values.reshape(x_original_shape)
        else:
            parts = []
            pred_dim = model(x_to_explain).argmax(-1)
            for inst_id, px in enumerate(pred_dim):
                parts.append(attribution_values.values[inst_id, ..., px].reshape([1]+list(x_original_shape)[1:]))
            attribution_final = np.concatenate(parts, axis=0)

    except Exception as ex:
        import traceback
        print(f"Exception running KernelSHAP was {traceback.format_exc()}")
        succeeded = False

    del explainer_KernelSHAP, background_x
    gc.collect()

    return attribution_final, succeeded
