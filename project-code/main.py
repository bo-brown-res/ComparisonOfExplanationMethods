import argparse
import importlib
import importlib.util
import sys
import pandas as pd
import os

import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=pd.errors.PerformanceWarning)

if __name__ == "__main__":

    def strtobool(val):
        if val.lower() in ['true', 't', '1']:
            return True
        elif val.lower() in ['false', 'f', '0']:
            return False
        else:
            raise ValueError(f"{val} cannot be converted to a boolean!")

    def strtolist(val, sep=','):
        return val.split(',')

    parser = argparse.ArgumentParser(description="Train models and generate explanations for the clinical time series explanation benchmark.")
    parser.add_argument("--experiment", help="Path to the python file that contains a 'main_experiment(**kwargs)' function to call.")
    parser.add_argument("--output_dir", help="Folder to store experiment outputs.")
    parser.add_argument("--raw_data_dir", required=False, help="Path to the folder containing the data folders/files.")
    parser.add_argument("--data_load_path", required=False, help="Path to the .acdata file to load.")
    parser.add_argument("--data_save_path", required=False, help="Path to the file that saves the processed data (should end with .acdata).")
    parser.add_argument("--n_repetitions", type=int, default=3, help="Number of repeated runs of each experiment under different random seeds.")
    parser.add_argument("--model_classes", type=strtolist, default=[], help="Model classes to run (comma-separated).")
    parser.add_argument("--model_load_path", type=str, default=None, help="The path from which to load a model.")
    parser.add_argument("--model_save_path", type=str, default=None, help="Path to save the final best model after training.")
    parser.add_argument("--random_seed", type=int, default=12345, help="The random seed.")
    parser.add_argument("--device", type=str, default='cpu', help="The device (cpu, cuda, or cuda:x) on which the model is to run")
    parser.add_argument("--explain_indices", type=strtolist, default=None, help="Comma-separated list of the indices from the selected set to explain")
    parser.add_argument("--explain_locs", type=str, default=None,
                        help="Comma-separated raw dataset locs to explain, bypassing random sampling. "
                             "For sequence tasks use loc:timepoint pairs (e.g. '399:117,400:21'). "
                             "For non-sequence tasks use plain locs (e.g. '399,400,401').")
    parser.add_argument("--explain_methods", type=strtolist, default=None, help="Comma-separated list of explanation methods to run")
    parser.add_argument("--experiment_name", type=str, default=None, help="Override the experiment name.")
    parser.add_argument("--num_threads", type=int, default=1, help="Number of threads for parallel operations.")
    parser.add_argument("--num_parallel_configs", type=int, default=1, help="Number of parallel workers for training jobs.")
    parser.add_argument("--svow_batch_size", type=int, default=7000, help="Batch size for SVOW explanation method.")
    parser.add_argument("--use_cross_validation", type=strtobool, default=False, help="Use n-fold CV (n=n_repetitions) for hyperparameter selection, then train final model on full data.")
    parser.add_argument("--build_data_only", type=strtobool, default=False, help="Build the dataset (and save it with --data_save_path), then exit without training.")
    parser.add_argument("--train_selected", type=strtobool, default=False, help="Train only the configuration selected in the paper (SELECTED_CONFIG in the experiment file), without hyperparameter search.")
    parser.add_argument("--explanation_batch_size", type=int, default=1, help="The batch size for explanation generation.")
    parser.add_argument("--best_model_metric", type=str, default='loss', help="Metric for selecting best model during training (default: loss).")
    parser.add_argument("--best_model_metric_mode", type=str, default='min', choices=['min', 'max'], help="Minimize or maximize the metric (default: min).")
    parser.add_argument("--explain_autocast", type=strtobool, default=False, help="Use AMP autocast (float16) during explanation forward passes.")
    parser.add_argument("--explain_compile", type=strtobool, default=False, help="Use torch.compile on model during explanations.")


    args = parser.parse_args()

    from metrics.metrics import resolve_metric_name
    args.best_model_metric = resolve_metric_name(args.best_model_metric)

    mainfile_dir = os.path.dirname(os.path.abspath(__file__))
    print(f"main.py located in {mainfile_dir}")

    sys.path.append(os.path.join(mainfile_dir, "_external_libs/TSInterpret"))
    sys.path.append(os.path.join(mainfile_dir, "_external_libs/lime"))
    sys.path.append(os.path.join(mainfile_dir, "_external_libs/shap"))
    sys.path.append(os.path.join(mainfile_dir, "_external_libs/DiCE"))
    sys.path.append(os.path.join(mainfile_dir, "_external_libs/lore_sa_new"))
    sys.path.append(os.path.join(mainfile_dir, "_external_libs/anchor"))
    
    if args.experiment == 'mimic-ihm':
        import experiments.exps_CG.MIMIC3_Mortality as experiment_module
    elif args.experiment == 'mimic-los':
        import experiments.exps_CG.MIMIC3_LOS as experiment_module
    elif args.experiment == 'physionet':
        import experiments.exps_CG.PhysioNetECGChallenge as experiment_module
    elif args.experiment == 'dreamt-lbl':
        import experiments.exps_CG.DREAMTSeqLabel as experiment_module
    elif args.experiment == 'dreamt-reg':
        import experiments.exps_CG.DREAMTSeqRegression as experiment_module
    else:
        raise ValueError(f"Unknown experiment: {args.experiment}")

    if args.explain_methods and args.model_load_path is None:
        parser.error("--explain_methods requires --model_load_path (a trained model is needed for explanations)")

    args_dict = vars(args)
    area = experiment_module.main_experiment(**args_dict)
