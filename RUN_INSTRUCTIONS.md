# Run instructions

Run commands from the repository root. The shared implementation is in `src/`,
and all generated outputs are saved in `artifacts/`.

## 1. Set up Python

Use Python 3.12 and install the dependencies from the repository root.

Ubuntu/WSL Bash:

```bash
python3.12 -m venv .venv312
source .venv312/bin/activate
python -m pip install -r requirements.txt
```

Windows PowerShell:

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## 2. Prepare the data

If `data/processed/shots.csv` and `data/processed/pipeline_report.json` are
already present, use them and skip preprocessing.

Otherwise, download StatsBomb Open Data and preprocess it:

```bash
git clone --depth 1 https://github.com/hudl/open-data.git data/open-data
python src/data_processing.py
```

The preprocessing script writes `data/processed/shots.csv` and
`data/processed/pipeline_report.json`.

## 3. Train the logistic-regression model

Create the shared output folder first (`New-Item -ItemType Directory -Force artifacts`
in PowerShell).

```bash
mkdir -p artifacts
python -u src/train_logistic.py \
  --learning-rate-range 0.0001 0.1 \
  --batch-sizes 32 64 128 256 512 1024 \
  --n-trials 20 \
  --epochs 100 \
  2>&1 | tee artifacts/logistic_training_run.log
```

This saves the selected model and baseline comparison in `artifacts/` using
`logistic_` filenames. 

## 4. Train the neural network

```bash
python -u src/train_neural.py \
  --learning-rate-range 0.0001 0.01 \
  --batch-sizes 128 256 512 \
  --n-trials 10 \
  --epochs 100 \
  --patience 10 \
  2>&1 | tee artifacts/neural_training_run.log
```

By default, it searches hidden-layer layouts `(32,)`, `(32, 16)`, and
`(64, 32)`. To use one specified layout while still searching learning rate
and batch size, add `--neurons-per-layer 64 32`. Neural-network artifacts,
including the training/validation loss plot, are saved in `artifacts/` with
`neural_` filename prefixes. This script uses the same match-level
split and selects settings by validation loss; it does not evaluate the test
split. NOTE: While random seeds are kept the same throughout runs, slight 
differences in training and validation losses can occur with different compute 
environments.

In PowerShell, enter each training command on one line, or use the PowerShell
backtick for line continuation instead of Bash's `\`.

Run its final test evaluation only after training.

## 5. Train the XGBoost Model

```bash
python -u src/train_xgboost.py \
  --learning-rate-range 0.001 0.2 \
  --max-depth 2 3 4 5 6 7 8 \
  --min-child-weight 1 3 5 7 10 \
  --subsample 0.7 1.0 \
  --colsample-bytree 0.7 1.0 \
  --reg-lambda 0.1 10.0 \
  --reg-alpha 0.001 10.0 \
  --gamma 0.0 5.0 \
  --n-estimators 2000 \
  --early-stopping-rounds 50 \
  --n-trials 10 \
  2>&1 | tee artifacts/xgboost_training_run.log
```
The specified values above are defaults. XGBoost artifacts, including the training/validation loss plot, are saved in `artifacts/` with `xgboost_` filename prefixes. This script uses the same match-level split and selects settings by validation loss; it does not evaluate the test split.

In PowerShell, enter each training command on one line, or use the PowerShell backtick for line continuation instead of Bash's \.

Run its final test evaluation only after training.


## 6. Train the random forest

```bash
python -u src/train_random_forest.py \
  --n-trials 20 \
  --seed 42 \
  2>&1 | tee artifacts/rf_training_run.log
```
The specified values above are defaults. The script runs a random search over the number of trees, maximum depth, minimum samples per leaf and features per split, and keeps the trial with the lowest validation cross-entropy. Random-forest artifacts, including the training/validation loss plot by number of trees and the feature importance plot, are saved in `artifacts/` with `rf_` filename prefixes, and the selected model is saved as `random_forest.joblib`. This script uses the same match-level split and selects settings by validation loss; it does not evaluate the test split.

In PowerShell, enter each training command on one line, or use the PowerShell backtick for line continuation instead of Bash's \.

Run its final test evaluation only after training.


## 7. Evaluate the Models

```bash
python src/evaluate.py
```

Test evaluation outputs are also written to `artifacts/`.

There will be 2 .csv files and 2 plots. The first csv file contains CE Loss, Brier Score, and ROC AUC scores for all models and baselines. The second compares the percent improvement in CE Loss and Brier Score to all of the baselines for each model. The 2 plots are calibration curves; one with uniform strategy and the other with quantile strategy. The file names are respectively:
* `eval_models_improvement_percentage_wrt_baseline.csv`
* `eval_models_test_set_model_evaluations.csv`
* `uniform_datapoints_calibration_curve.png`
* `quantile_datapoints_calibration_curve.png`


## 8. Export test predictions for error analysis

Run this after all models are trained.

```bash
python src/export_test_predictions.py
```

This saves `test_predictions_all_models.csv` to `artifacts/`. It has one row per test shot with the shot details, the actual outcome and each model's predicted xG, using the same test split as `evaluate.py`.
