import numpy as np
import pandas as pd

from _external_libs.DiCE import dice_ml
from explain.explain_utils import get_categorical_continuous_feats
from utils.enums import Tasks


def explain_DiCE(model, explanation_config, xy_to_explain, xy_background):
    clist = [[f"{c.lower().replace(' ', '_')}_{l}" for c in explanation_config['feature_names']] for l in range(xy_to_explain['x'].shape[1])]
    og_cols_names = [x.lower().replace(' ', '_') for x in explanation_config['feature_names']]

    temp_x_explain = xy_to_explain['x']
    temp_x_backgrd = xy_background['x']

    flat_cols = sum(clist, [])
    x_to_explain = pd.DataFrame(temp_x_explain.reshape(temp_x_explain.shape[0],-1), columns=flat_cols).astype(np.float32)
    y_val = model(xy_to_explain['x']).argmax(-1).flatten()
    y_to_explain = pd.DataFrame(y_val.reshape(1, -1), columns=['y_true'])
    background_x = pd.DataFrame(temp_x_backgrd.reshape(-1,x_to_explain.shape[-1]), columns=flat_cols).astype(np.float32)
    background_y_raw = model(xy_background['x']).argmax(-1).flatten().astype(np.int32)
    background_y = pd.DataFrame(background_y_raw, columns=['y_true'])
    x_original_shape = temp_x_explain.shape

    categorical_f_names, continuous_f_names = get_categorical_continuous_feats(background_x, explanation_config)
    combined_background = pd.concat([
        pd.concat((background_x,x_to_explain),axis=0).reset_index(drop=True), 
        pd.concat((background_y,y_to_explain),axis=0).reset_index(drop=True)
    ], axis=1)

    permitted_range = None

    dice_data = dice_ml.Data(
        dataframe=combined_background,
        continuous_features=continuous_f_names,
        outcome_name='y_true')

    dice_model = dice_ml.Model(model, backend='sklearn')
    explainer = dice_ml.Dice(
        dice_data, 
        dice_model, 
        method='genetic', #    Random = 'random', 'genetic', 'kdtree', 'gradient'
        )
    explainer._population_multiplier = explanation_config['dice_population_multiplier']

    if not Tasks.IS_REGRESSION(explanation_config['task']):
        old_needs_softmax = model.needs_softmax
        model.needs_softmax = True

    final_exp = None
    succeeded = True
    try:
        dice_exp = explainer.generate_counterfactuals(
            x_to_explain,
            total_CFs=1,
            desired_class="opposite",
            maxiterations=explanation_config['dice_max_iters'],
            permitted_range=permitted_range,
            stopping_threshold=0.5, 
            posthoc_sparsity_param=0.1,
            proximity_weight=0.2, 
            sparsity_weight=0.2, 
            diversity_weight=5.0,
            categorical_penalty=0.1,
            posthoc_sparsity_algorithm="linear"
        )
        final_exp = []
        for i in range(len(dice_exp.cf_examples_list)):
            indiv_exp = dice_exp.cf_examples_list[i].final_cfs_df.to_numpy()[:, :x_to_explain.shape[-1]].reshape(x_original_shape[1:])
            final_exp.append(indiv_exp)
        final_exp = np.stack(final_exp)

    except Exception as ex:
        import traceback
        print(f"Exception running DiCE was {traceback.format_exc()}")
        succeeded = False

    if not Tasks.IS_REGRESSION(explanation_config['task']):
        model.needs_softmax = old_needs_softmax
    return final_exp, succeeded
