def get_explain_fn(fn_name, config=None):
    match fn_name:
        case 'FeaturePermutation':
            from explain.methods.Manual_Methods import explain_FeaturePermutation
            needs_binary_outs = False
            retry_item = None
            retry_v_update = None
            return explain_FeaturePermutation, needs_binary_outs, retry_item, retry_v_update
        case 'FeatureTimePermutation':
            from explain.methods.Manual_Methods import explain_FeatureTimePermutation
            needs_binary_outs = False
            retry_item = None
            retry_v_update = None
            return explain_FeatureTimePermutation, needs_binary_outs, retry_item, retry_v_update
        case 'LIME':
            from explain.methods.CaptumPackage_Methods import explain_LIME
            needs_binary_outs = False
            retry_item = None
            retry_v_update = None
            return explain_LIME, needs_binary_outs, retry_item, retry_v_update
        case 'LIMEL1':
            from explain.methods.CaptumPackage_Methods import explain_LIMEL1
            needs_binary_outs = False
            retry_item = None
            retry_v_update = None
            return explain_LIMEL1, needs_binary_outs, retry_item, retry_v_update
        case 'KernelSHAP':
            from explain.methods.ShapPackage_Methods import explain_KernelSHAP
            needs_binary_outs = False
            retry_item = None
            retry_v_update = None
            return explain_KernelSHAP, needs_binary_outs, retry_item, retry_v_update
        case 'SHAP':
            from explain.methods.ShapPackage_Methods import explain_SHAP
            needs_binary_outs = False
            retry_item = 'shap_numiters'
            retry_v_update = 100
            return explain_SHAP, needs_binary_outs, retry_item, retry_v_update
        case 'MedianSHAP':
            from explain.methods.ShapPackage_Methods import explain_MedianSHAP
            needs_binary_outs = False
            retry_item = 'shap_numiters'
            retry_v_update = 100
            return explain_MedianSHAP, needs_binary_outs, retry_item, retry_v_update
        case 'TSEvo':
            from explain.methods.TSInterpretMethods import explain_TSEvo
            needs_binary_outs = True
            retry_item = 'tsevo_epochs'
            retry_v_update = 500
            return explain_TSEvo, needs_binary_outs, retry_item, retry_v_update
        case 'CoMTE':
            from explain.methods.TSInterpretMethods import explain_CoMTE
            needs_binary_outs = True
            retry_item = 'comte_iters'
            retry_v_update = 1000
            return explain_CoMTE, needs_binary_outs, retry_item, retry_v_update
        case 'DiCE':
            from explain.methods.DiCE import explain_DiCE
            needs_binary_outs = True
            retry_item = ('dice_max_iters', 'dice_population_multiplier')
            retry_v_update = (1000, 50)
            return explain_DiCE, needs_binary_outs, retry_item, retry_v_update
        case 'LORESA':
            from explain.methods.LORE import explain_LORESA
            needs_binary_outs = True
            retry_item = ('lore_numinstances', 'lore_ngen')
            retry_v_update = (1000, 30)
            return explain_LORESA, needs_binary_outs, retry_item, retry_v_update
        case 'Anchors':
            from explain.methods.Anchors import explain_Anchors
            needs_binary_outs = True
            retry_item = 'anchors_threshold'
            retry_v_update = config['anchors_t_modifier'] if config else -0.10
            return explain_Anchors, needs_binary_outs, retry_item, retry_v_update

