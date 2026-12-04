# A large-scale empirical evaluation of explanation methods for clinical time series tasks

Code to build the five task datasets, train the explained model for each task, generate the 12 explanations, and compute the metrics and figures. No data or trained models are included.

## Setup

Python 3.12. Install a torch build for your CUDA version, then:

```
pip install -r requirements.txt
```

Run all commands from this folder. `_external_libs/` contains modified copies of shap, lime, DiCE, anchor, TSInterpret and LORE-SA that the explanation code depends on; do not replace them with pip installs.

## Commands

| Command | What it does |
|---|---|
| `main.py --build_data_only True` | Reads the raw dataset, preprocesses and splits it, saves an `.npz`, exits |
| `main.py --train_selected True` | Trains the model configuration analyzed in the paper (`SELECTED_CONFIG` in `experiments/exps_CG/<task>.py`) and saves it |
| `main.py --explain_methods ...` | Loads a trained model and generates explanations for the listed instances, 20 random seeds each |
| `analysis/run_analysis.py` | Computes the six metrics from the explanation zips and writes the figures and tables |

`--experiment` selects the task: `mimic-ihm`, `mimic-los`, `physionet`, `dreamt-lbl`, `dreamt-reg`.

## 1. Build the datasets

| Task | Raw data (`--raw_data_dir`) |
|---|---|
| `mimic-ihm` | `in-hospital-mortality/` produced by the mimic3-benchmarks scripts (Harutyunyan et al.) |
| `mimic-los` | `length-of-stay/` produced by the mimic3-benchmarks scripts |
| `physionet` | PhysioNet/CinC Challenge 2020 training data (`.hea`/`.mat` folders) |
| `dreamt-lbl`, `dreamt-reg` | DREAMT 2.0.0 (`participant_info.csv`, `data_64Hz/`, `data_100Hz/`) |

```
python main.py --experiment mimic-ihm  --raw_data_dir RAW/in-hospital-mortality --data_save_path data/v2_mimic-ihm.npz --build_data_only True --random_seed 12345 --output_dir outputs/build
python main.py --experiment mimic-los  --raw_data_dir RAW/length-of-stay        --data_save_path data/v3_mimic-los.npz --build_data_only True --random_seed 12345 --output_dir outputs/build
python main.py --experiment physionet  --raw_data_dir RAW/physionet2020         --data_save_path data/v2_physionet.npz --build_data_only True --random_seed 12345 --output_dir outputs/build
python main.py --experiment dreamt-lbl --raw_data_dir RAW/dreamt               --data_save_path data/v14_seqlbl.npz  --build_data_only True --random_seed 12345 --output_dir outputs/build
python main.py --experiment dreamt-reg --raw_data_dir RAW/dreamt               --data_save_path data/v7_seqreg.npz   --build_data_only True --random_seed 12345 --output_dir outputs/build
```

## 2. Train the explained models

```
python main.py --experiment mimic-ihm  --data_load_path data/v2_mimic-ihm.npz --train_selected True --model_save_path data/v2_ihm_xgboost.skl         --best_model_metric BinaryAUROC --best_model_metric_mode max --random_seed 12345 --device cpu  --output_dir outputs/train
python main.py --experiment mimic-los  --data_load_path data/v3_mimic-los.npz --train_selected True --model_save_path data/v3_los_xgboost.skl         --best_model_metric RMSE --best_model_metric_mode min --random_seed 12345 --device cpu  --output_dir outputs/train
python main.py --experiment physionet  --data_load_path data/v2_physionet.npz --train_selected True --model_save_path data/v2_physionet_minirocket.pyt --best_model_metric PhysioNetCardioChallengeScore --best_model_metric_mode max --random_seed 12345 --device cuda --output_dir outputs/train
python main.py --experiment dreamt-lbl --data_load_path data/v14_seqlbl.npz  --train_selected True --model_save_path data/v14_seqlbl_gru.pyt         --best_model_metric CohenKappa --best_model_metric_mode max --random_seed 12345 --device cuda --output_dir outputs/train
python main.py --experiment dreamt-reg --data_load_path data/v7_seqreg.npz   --train_selected True --model_save_path data/v7_seqreg_xgboost.skl      --best_model_metric RMSE --best_model_metric_mode min --random_seed 12345 --device cuda --output_dir outputs/train
```

## 3. Generate explanations

Each command selects the test instances to explain (`sample_locs_to_explain` in `explain/explain_models.py`) and runs all 12 methods with 20 random seeds per instance:

```
METHODS=FeaturePermutation,FeatureTimePermutation,LIME,LIMEL1,SHAP,KernelSHAP,MedianSHAP,DiCE,TSEvo,CoMTE,Anchors,LORESA

python main.py --experiment mimic-ihm  --data_load_path data/v2_mimic-ihm.npz --model_load_path data/v2_ihm_xgboost.skl         --model_classes BenchmarkXGBoostClassifier --explain_methods $METHODS --n_repetitions 20 --random_seed 12345 --device cpu  --experiment_name ihm       --output_dir outputs/explain
python main.py --experiment mimic-los  --data_load_path data/v3_mimic-los.npz --model_load_path data/v3_los_xgboost.skl         --model_classes BenchmarkXGBoostRegressor  --explain_methods $METHODS --n_repetitions 20 --random_seed 12345 --device cpu  --experiment_name los       --output_dir outputs/explain
python main.py --experiment physionet  --data_load_path data/v2_physionet.npz --model_load_path data/v2_physionet_minirocket.pyt --model_classes BenchmarkMiniROCKET        --explain_methods $METHODS --n_repetitions 20 --random_seed 12345 --device cuda --experiment_name physionet --output_dir outputs/explain
python main.py --experiment dreamt-lbl --data_load_path data/v14_seqlbl.npz  --model_load_path data/v14_seqlbl_gru.pyt         --model_classes BenchmarkGRU               --explain_methods $METHODS --n_repetitions 20 --random_seed 12345 --device cuda --experiment_name seqlbl    --output_dir outputs/explain
python main.py --experiment dreamt-reg --data_load_path data/v7_seqreg.npz   --model_load_path data/v7_seqreg_xgboost.skl      --model_classes BenchmarkXGBoostRegressor  --explain_methods $METHODS --n_repetitions 20 --random_seed 12345 --device cuda --experiment_name seqreg    --output_dir outputs/explain
```

Each run writes `<experiment_name>_<HHMMSS>_explanations.zip` to the current directory.

## 4. Metrics and figures

Place one folder per task (`ihm`, `los`, `physionet`, `seqlbl`, `seqreg`) containing that task's explanation zip(s), e.g. `EXPL/ihm/ihm_explanations.zip`. The datasets and models must be at the `data/` paths used above.

```
python analysis/run_analysis.py EXPL -o results --level feature --fidelity --lime_pr_rc --successes_only --all_change_percent 80 --similarity cosine --rank_top_k 5 --rank_top_k_override seqlbl=3,seqreg=3 --rank_metric jaccard | tee results/stdout.txt
```

| Paper output | File in `results/` |
|---|---|
| Fig 1 | `validity/validity_per_dataset.png` |
| Fig 2, 5, 6 | `combined_stability.png`, `combined_complexity.png`, `combined_runtime.png` |
| Fig 3, 4 | `combined_agreement.png`, `combined_rank_agreement.png` |
| Fig 7 | `summary_fidelity_rules_only.png` |
| Fig 8 | `lime_pr_rc/lime_pr_rc_summary_lime_only.png` |
| Table 3 | `stdout.txt`, section "3. FIDELITY GAP" |
| S2 Appendix | `cf_rb_*.csv` |
| S3 Appendix | `features_changed_vs_complexity.png` |
