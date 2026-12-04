import numpy as np
import torch


def explain_TSEvo(model, explanation_config, xy_to_explain, xy_background):
    x_to_explain = xy_to_explain['x']
    background_x = xy_background['x']

    model.eval()
    model.output_type = 'np'
    model.force_binary_output = False

    # Recompute labels with full multiclass output (not binary)
    background_y = model(background_x).argmax(-1).astype(np.int64)
    instance_label = model(x_to_explain).argmax(-1)

    from _external_libs.TSInterpret.TSInterpret.InterpretabilityModels.counterfactual.TSEvoCF import TSEvo

    explainer = TSEvo(
        model,
        data=(background_x, background_y.flatten()),
        backend='PYT',
        mode='time',
        epochs=explanation_config['tsevo_epochs'],
        transformer=explanation_config['tsevo_transformer'],
    )

    cf_explanation = None
    succeeded = True
    try:
        cf_explanation, cf_label = explainer.explain(
            original_x=x_to_explain,
            original_y=instance_label.item())
        cf_explanation = cf_explanation.transpose()

        diff_value = abs(x_to_explain - cf_explanation).squeeze().sum()
        if diff_value == 0:
            succeeded = False
    except Exception as ex:
        import traceback
        print(f"Exception running TSEVO was {traceback.format_exc()}")
        succeeded = False

    model.output_type = 'np'
    model.force_binary_output = True

    return cf_explanation, succeeded


def explain_CoMTE(model, explanation_config, xy_to_explain, xy_background):
    x_to_explain = xy_to_explain['x']
    background_x = xy_background['x']
    from _external_libs.TSInterpret.TSInterpret.InterpretabilityModels.counterfactual.COMTECF import COMTECF

    model.eval()
    model.force_binary_output = False
    background_y = model(background_x).argmax(-1).astype(np.int64)

    explainer = COMTECF(
        model,
        data=(background_x, background_y.flatten()),
        backend='SK',
        mode='time',
        method="opt",
        number_distractors=explanation_config['comte_ndistractors'],
        max_attempts=explanation_config['comte_maxattempts'],
        max_iter=explanation_config['comte_iters'],
        silent=False,
    )

    cf_explanations = []
    succeeded = True
    try:
        for idx_explained in range(x_to_explain.shape[0]):
            x_instance = x_to_explain[idx_explained:idx_explained+1]
            cf_explanation, _ = explainer.explain(
                x=x_instance,
            )

            diff_value = abs(x_to_explain - cf_explanation).squeeze().sum()
            if diff_value == 0:
                succeeded = False
            cf_explanations.append(cf_explanation)
        cf_explanations = np.concatenate(cf_explanations, axis=0)
    except Exception as ex:
        import traceback
        print(f"Exception running CoMTE was {traceback.format_exc()}")
        succeeded = False

    model.force_binary_output = True
    return cf_explanations, succeeded
