import time
import numpy as np
import pandas as pd


def explain_LORESA(model, explanation_config, xy_to_explain, xy_background):
    flat_cols = sum([[f"{c.lower().replace(' ', '_')}_{l}" for c in explanation_config['feature_names']] for l in range(xy_to_explain['x'].shape[1])], [])
    x_to_explain = pd.DataFrame(xy_to_explain['x'].reshape(xy_to_explain['x'].shape[0],-1).astype(np.float32), columns=flat_cols)
    ytrue_col = 'y_true'
    background_x = pd.DataFrame(xy_background['x'].reshape(-1,x_to_explain.shape[-1]).astype(np.float32), columns=flat_cols)

    from _external_libs.lore_sa_new.lore import TabularGeneticGeneratorLore, TabularRandGenGeneratorLore, TabularRandomGeneratorLore
    from _external_libs.lore_sa_new.dataset.tabular_dataset import TabularDataset
    from explain.explain_utils import get_categorical_continuous_feats

    categorical_f_names, _ = get_categorical_continuous_feats(background_x, explanation_config)
    categorical_f_names += [ytrue_col]

    model.force_binary_output = False

    # Recompute background_y with full multiclass output (not binary)
    # The background_y from _run_single_method was computed with force_binary_output=True,
    # giving only {0,1}. With force_binary_output=False, the model outputs all classes.
    background_y_raw = model(xy_background['x']).argmax(-1).squeeze().astype(np.int32)
    background_y = pd.DataFrame(background_y_raw, columns=[ytrue_col])

    combined_background = pd.concat([background_x, background_y], axis=1).sample(frac=1)
    dataset = TabularDataset(
        data=combined_background,
        class_name=ytrue_col,
        categorial_columns=categorical_f_names,
    )

    explainer = TabularGeneticGeneratorLore(
        model,
        dataset,
        ngen=explanation_config['lore_ngen']
    )

    fin_exp = None
    fidelity_val = None
    succeeded = True
    try:
        explanation = explainer.explain(
            x_to_explain.squeeze().values,
            num_instances=explanation_config['lore_numinstances']
        )

        fin_exp = explanation['rule']['premises']
        fidelity_val = explanation.get('fidelity')
        if len(fin_exp) == 0:
            raise ValueError("LORE returned empty explanation")
    except Exception as ex:
        import traceback
        print(f"Exception running LORE was {traceback.format_exc()}")
        succeeded = False

    model.force_binary_output = True

    # Wrap premises + fidelity so the save pipeline can persist both
    if fin_exp is not None:
        raw_result = {'premises': fin_exp, 'fidelity': fidelity_val}
    else:
        raw_result = fin_exp
    return raw_result, succeeded
