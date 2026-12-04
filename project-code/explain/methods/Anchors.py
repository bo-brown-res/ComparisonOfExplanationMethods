from typing import Dict, List, Union
import numpy as np
import pandas as pd


def explain_Anchors(model, explanation_config, xy_to_explain, xy_background):
    flat_cols = sum([[f"{c.lower().replace(' ', '_')}_{l}" for c in explanation_config['feature_names']] for l in range(xy_to_explain['x'].shape[1])], [])
    x_to_explain = pd.DataFrame(xy_to_explain['x'].reshape(xy_to_explain['x'].shape[0],-1), columns=flat_cols)
    background_x = pd.DataFrame(xy_background['x'].reshape(-1,x_to_explain.shape[-1]), columns=flat_cols)

    from anchor import anchor_tabular
    from explain.explain_utils import get_categorical_continuous_feats
    categorical_f_names, _ = get_categorical_continuous_feats(background_x, explanation_config, makemap=True)

    explainer = anchor_tabular.AnchorTabularExplainer(
        class_names=["0","1"],
        feature_names=flat_cols,
        train_data=background_x.to_numpy(dtype=np.float32),
        categorical_names=categorical_f_names,
        discretizer='quartile',
    )

    succeeded = True
    exp = None
    try:
        explanation = explainer.explain_instance(
            data_row=x_to_explain.to_numpy(dtype=np.float32),
            classifier_fn=model.predict,
            threshold=explanation_config['anchors_threshold'],
            delta=explanation_config['anchors_delta'],
            tau=explanation_config['anchors_tau'],
            batch_size=explanation_config['anchors_batchsize'],
            max_anchor_size=10,
            desired_label=None,
            beam_size=explanation_config['anchors_beamsize'],
            verbose=False,
            stop_on_first=True,
            n_batches_before_fail=explanation_config['anchors_nbatchesbeforefail'],
            max_samples=explanation_config['anchors_maxsamples'],
            min_samples_start=explanation_config['anchors_batchsize'],
        )
        exp = {'coverage': explanation.exp_map['coverage'],
           'precision': explanation.exp_map['precision'],
           'explanation': explanation.names(),
           'features': explanation.features(),
           'budget_exhausted': explanation.exp_map.get('budget_exhausted', False)}
        del explanation, explainer
    except Exception as ex:
        import traceback
        print(f"Exception running Anchors was {traceback.format_exc()}")
        del explainer
        succeeded = False

    return exp, succeeded
