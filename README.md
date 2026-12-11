# Expected Goals (xG) Prediction in Soccer

Predict the probability that a shot results in a goal using StatsBomb shot
location, technique, body part, pressure, and defensive positioning.
Shared project code is in `src/`. All generated models, plots, and results
are saved under `artifacts/`.

## Project files

- `src/data_processing.py`: combine raw match JSON files into cleaned shot records and construct model features.
- `src/models.py`: logistic regression, baselines, and the PyTorch feedforward network.
- `src/train_logistic.py`: match-based splitting, logistic-regression hyperparameter search, validation comparison, and saving.
- `src/train_neural.py`: neural-network hyperparameter search, validation-based early stopping, and saving.
- `src/train_xgboost.py`: xgboost hyperparameter search, validation based boosting rounds, and saving
- `src/evaluate.py`: final test evaluation for the trained models and baselines.
- `requirements.txt`: Python dependencies.

Run commands from the repository root. All training scripts use the same
match-level train/validation/test split. They use the
validation split to tune hyperparameters and leave test evaluation for a later step.

## Setup

Run commands from the repository root. Python 3.12 was used for the recorded run.

### Ubuntu / WSL

```bash
python3.12 -m venv .venv312
source .venv312/bin/activate
python -m pip install -r requirements.txt
```

If virtual-environment creation reports missing `ensurepip`, install the matching
`python3.12-venv` package with your system package manager first.
For later sessions, activate the environment again before running scripts.

### Windows PowerShell

Using an installed Python 3.12 interpreter:

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Windows and WSL use separate Python installations and virtual environments.
Use a distinct environment folder if working in both systems.

## Download and preprocess data

Download [StatsBomb Open Data](https://github.com/hudl/open-data) once:

```bash
git clone --depth 1 https://github.com/hudl/open-data.git data/open-data
```

Skip cloning if `data/open-data` already exists. Expected input layout:

```text
data/open-data/data/events/*.json
data/open-data/data/matches/<competition_id>/<season_id>.json
```

Run preprocessing:

```bash
python src/data_processing.py
```

This writes `data/processed/shots.csv` and `pipeline_report.json`.
The recorded dataset contains 4,235 match files and 108,281 raw shots;
363 shootout shots and 7 off-pitch shots were removed, leaving 107,911 shots
and 11,838 goals. There are 1,065 retained shots without a freeze frame.

Training loads this cleaned CSV and calls `build_feature_matrix()` to create
40 numeric/flag/one-hot feature columns and the binary `is_goal` target.
Match/event IDs, outcome, and StatsBomb xG are excluded from model inputs.

## Train and Validate

Logistic Regression, Neural Networks, and XGBoost models were used to achieve this task. The following instructions describe the steps to train and validate each model.

Downloaded/processed data, virtual environments, logs, and generated artifacts
are excluded by `.gitignore`; rerun the commands to regenerate them.
The result summary above remains in version control.

### Logistic Regression

Default run:

```bash
python src/train_logistic.py
```

Defaults: 10 random-search trials, 100 epochs per trial, learning rate sampled
uniformly in log space from 0.001 to 0.1, batch size chosen from 256 or 1024,
and seed 42. The implementation runs on the CPU, not the GPU.

The recorded 20-trial experiment used this WSL/Bash command:

```bash
mkdir -p artifacts
python -u src/train_logistic.py \
  --learning-rate-range 0.0001 0.1 \
  --batch-sizes 32 64 128 256 512 1024 \
  --n-trials 20 \
  --epochs 100 \
  2>&1 | tee artifacts/logistic_training_run.log
```

For PowerShell, put the arguments on one line instead of using Bash's `\`.
Use `python src/train_logistic.py --help` for available arguments.

Matches are split approximately 70/15/15 into training, validation, and test
sets. All shots from one match stay together. The recorded split contains
75,429 training shots, 16,148 validation shots, and 16,334 test shots.

Logistic regression learns training-only scaling, weights, and bias using
manual mini-batch gradient descent and binary cross-entropy. Validation uses
the model's same manual cross-entropy implementation. No class weighting or
regularization is applied. The lowest validation-loss trial is selected;
test shots remain reserved for final evaluation.

After the logistic search completes, `artifacts/` contains:

- `logistic_regression.joblib`: selected fitted model, including scaling and loss history.
- `majority.joblib`, `constant_probability.joblib`: fitted baseline models.
- `logistic_search_results.csv`: all trial settings and training/validation losses, sorted by validation loss.
- `logistic_baseline_comparison.csv`: baseline, selected model, and StatsBomb comparisons.
- `logistic_splits.csv`: one train/validation/test assignment per match.
- `logistic_training_config.json`: selected settings and ordered feature names.
- `logistic_training_loss.png`: selected model's training cross-entropy by epoch (when Matplotlib is available).

Repeated runs overwrite matching model files in `artifacts/`. Logistic and
neural outputs use model-specific names to avoid collisions.

For evaluation, make `src/` importable before loading the custom
models with `joblib`. Feed raw features from `build_feature_matrix()` in the
saved feature order to `model.predict_probability(X)`; scaling is internal.
`model.predict(X, threshold=0.5)` produces binary labels. Tune thresholds on
validation data only and reserve test data for final assessment.

### Neural Network

Run the neural-network hyperparameter search from the repository root:

```bash
mkdir -p artifacts
python -u src/train_neural.py \
  --learning-rate-range 0.0001 0.01 \
  --batch-sizes 128 256 512 \
  --n-trials 10 \
  --epochs 100 \
  --patience 10 \
  2>&1 | tee artifacts/neural_training_run.log
```

By default, the search tries hidden-layer layouts `(32,)`, `(32, 16)`, and
`(64, 32)`. To search one chosen layout while still tuning learning rate and
batch size, add `--neurons-per-layer 64 32`. Outputs are saved in
`artifacts/` with `neural_` filename prefixes; the test split is not evaluated by
this training script.

The recorded 10-trial search selected trial 9: one hidden layer with 32 neurons,
learning rate 0.0012857886092104667, and batch size 512. Its lowest validation
cross-entropy was **0.264268** at epoch 20. For comparison, the recorded
logistic-regression and StatsBomb validation losses were **0.266354** and
**0.264980**. This is a small validation improvement. On the held-out test
split, the neural network scored **0.2705** cross-entropy, **0.0773** Brier,
and **0.8161** ROC-AUC, nearly matching logistic regression.

The neural run saves `neural_model.pt`, `neural_scaler.pkl`,
`neural_search_results.csv`, `neural_training_config.json`,
`neural_training_history.csv`, `neural_training_loss.png`, and
`neural_splits.csv`. The command above also saves `neural_training_run.log`.

For Windows PowerShell, enter the command on one line or use PowerShell's
backtick for line continuation.

NOTE: While random seeds are kept the same throughout runs, slight differences in training and validation losses can occur with different compute environments.

### XGBoost

Run the XGBoost hyperparameter search from the repository root:

```bash
mkdir -p artifacts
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

The recorded 10-trial search selected trial 9:

* max tree depth = 5
* minimum child node (weight to make new node) =  3
* learning rate = 0.0113757
* subsample (weight controlling random training row size) = 0.742
* colsample (weight controlling random training features) = 0.734
* lambda (L2 regularization term) = 2.1717
* alpha (L1 regularization term) = 0.0766
* gamma = 2.862 (controls loss improvement needed to use split)
* number of estimators (trees): 2000
* early stopping rounds = 50

Its lowest validation
cross-entropy was **0.263035** at boosting round 740. The training loss at this point was **0.256809**. For comparison, the recorded
logistic-regression and StatsBomb validation losses were **0.266354** and
**0.264980**. The XGBoost model incurs lower validation loss than both models.

The XGBoost run saves `xgboost.joblib`,
`xgboost_search_results.csv`, `xgboost_training_config.json`,
`xgboost_training_history.csv`, and `xgboost_training_loss.png`.
 The command above also saves `xgboost_training_run.log`.

## Preliminary validation results

The recorded run used 20 trials and 100 epochs. Trial 20 was selected with
learning rate **0.011198164932559393** and batch size **32**.
Reported wall-clock runtime was approximately **3 minutes 16 seconds** on the
contributor's laptop; runtime varies by environment.

| Model/reference | Training cross-entropy | Validation cross-entropy |
| --- | ---: | ---: |
| Majority class | 3.025423 | 3.016689 |
| Constant training goal probability | 0.345455 | 0.344793 |
| Selected logistic regression | 0.269440 | 0.266354 |
| Selected neural network | 0.264061 | 0.264268 |
| Selected XGBoost | 0.256809 | 0.263035 |
| Supplied StatsBomb xG | ? | 0.264980 |

Lower loss is better. Logistic regression reduces validation loss by about
22.8% versus constant probability. Its loss is 0.001374 above the supplied
StatsBomb benchmark. These are validation results after model selection,
not final test results or evidence of equivalent performance. StatsBomb's
training-data overlap is unknown. The majority baseline predicts hard
probabilities, clipped to avoid log(0), which explains its large loss.
Blank hyperparameters for baselines mean they are not applicable.

## Final Evaluation on Test Set

Before evaluating the test set, ensure pre processing is complete and the training
stage is complete. The `artifacts/` directory must be populated
accordingly. To run the evaluation:

Default run:

```bash
python src/evaluate.py
```

This tests the trained models side by side with the baselines. The following
tables summarize the results:

*Test results for trained models and baselines*

| Model/Reference | Test Cross-Entropy | Test Brier Score | Test ROC-AUC Score |
| --- | ---: | ---: | ---: |
| Majority class | 3.07199 | 0.111179 | 0.5 |
| Constant training goal probability | 0.348988 | 0.098821 | 0.5|
| Selected logistic regression | 0.270382 | 0.077240 | 0.816711|
| Selected neural network | 0.2705 | 0.0773 | 0.8161 |
| Selected random forest | 0.2693 | 0.0771 | 0.8173 |
| Selected XGBoost | 0.268117 | 0.076817 | 0.820094|
| Supplied StatsBomb xG | 0.270069 | 0.076434 | 0.817325|

*Percentage Improvement in Scores for Trained LR Model vs each Baseline*
| Model/Reference | Test CE Loss Improvement (%) | Test Brier Score Improvement (%) |
| --- | ---: | ---: |
| Majority class | 91.1985 | 30.5266 | 
| Constant training goal probability | 22.5239 | 21.8387 | 
| Supplied StatsBomb xG | -0.11598 | -1.05390 |

*Approximate percentage improvement for the trained neural network, calculated from the rounded test scores above*

| Model/Reference | Test CE Loss Improvement (%) | Test Brier Score Improvement (%) |
| --- | ---: | ---: |
| Majority class | 91.1944 | 30.43 |
| Constant training goal probability | 22.49 | 21.73 |
| Supplied StatsBomb xG | -0.16 | -1.20 |

*Approximate percentage improvement for the trained random forest, calculated from the rounded test scores above*

| Model/Reference | Test CE Loss Improvement (%) | Test Brier Score Improvement (%) |
| --- | ---: | ---: |
| Majority class | 91.23445 | 30.678 |
| Constant training goal probability | 22.84059 | 22.00951 |
| Supplied StatsBomb xG | 0.293244 | -0.83307 |

*Percentage Improvement in Scores for Trained XGBoost Model vs each Baseline*
| Model/Reference | Test CE Loss Improvement (%) | Test Brier Score Improvement (%) |
| --- | ---: | ---: |
| Majority class | 91.2722 | 30.9067 | 
| Constant training goal probability | 23.1730 | 22.2663 | 
| Supplied StatsBomb xG | 0.72280 | -0.50102 |

As can be observed by the cross entropy loss values, all trained models vastly outperform
the majority and constant probability baselines. The LR model incurs slightly greater loss than the Supplied StatsBomb xG model. This is reasonable since this model is highly optimized with XGBoost techniques instead of a simple LR model. However, our trained XGBoost model results in a marginally less loss, but a marginally higher brier score than the StatsBomb xG baseline. This suggests that these models perform relatively similarly.

A similar observation
can be made from the percent improvements: the logistic regression model is performing
very slightly worse than the StatsBomb model. The ROC-AUC score indicates that the two
constant probability baselines are essentially predicting probabilities randomly. The higher
values for this score suggest that for both the other models, 81% of the time they predict
a higher expected goal probability, it is actually turning into a goal. This figure is
generally good, and since our model is close to the baseline, it further reaffirms it is
performing well. The XGBoost model has a 0.3% higher ROC AUC score than the StatsBomb baseline, so overall the XGBoost model performs better in 2/3 metrics. But since all these values are extremely close, it is insufficient to conclude that the XGBoost model is better than the StatsBomb baseline. It is more accurate to say that these models are of an equal standard. This makes sense as the StatsBomb model also uses XGBoost at its core.

For the trained LR and XGBoost models, there are no significant differences in the loss measured during the
validation and test stages (both validation and test datasets were roughly equal in data
points), further suggesting that the models are generalizing quite well.

From the generated calibration curves, the quantile graph suggests that most chances
are assigned probabilities between 0-0.3. All models demonstrate relatively good
calibration within this range, with their predictions remaining close to the ideal diagonal.
Therefore, the prediction is very close to the observed goal frequency for this range.
As the probability gets higher, both models become a lot more erratic in the uniform graph
due to less training data being available for these chances, making the prediction a lot more
sensitive to individual outcomes in the training data instead of providing a general result. The XGBoost model is less erratic which is indicative of the model's boosting behaviour that corrects unsure predictions from previous trees.

Therefore, the trained LR, XGBoost models are quite a powerful model overall. When compared
to an industry standard tool like the StatsBomb xG predictor, LR performs nearly as well. On the other hand, the trained XGBoost model performs to a similar caliber as StatsBomb, if not better.
This is shown by its comparable cross entropy losses, Brier Scores, ROC AUC Scores, and calibration.

After the evaluation completes, `artifacts/` also contains:

- `eval_models_test_set_model_evaluations.csv`: all evaluated scores and loss functions for the trained models and baseline models.
- `eval_models_improvement_percentage_wrt_baseline.csv`: all improvement percentages for the trained models with respect to each baseline.
- `uniform_datapoints_calibration_curve.png`: calibration curves when evaluating the test set with all trained models and StatsBomb Baseline compared to a perfect predictor. Uses 25 bins, with bins spaced uniformly across probabilities from 0 to 1.
- `quantile_datapoints_calibration_curve.png`: calibration curves when evaluating the test set with all trained models and StatsBomb Baseline compared to a perfect predictor. Uses 25 bins, with quantile bin spacing. This means the data points were sorted and assigned to evenly sized bins in ascending order.

## Data credit

Data source: StatsBomb Open Data. Follow the repository's
[attribution and usage terms](https://github.com/hudl/open-data#terms--conditions)
when publishing results, including the requested StatsBomb credit and logo.
