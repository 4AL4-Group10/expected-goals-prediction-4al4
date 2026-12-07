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
`logistic_` filenames. Run its final test evaluation only after training:

```bash
python src/evaluate.py
```

Test evaluation outputs are also written to `artifacts/`.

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
split.

In PowerShell, enter each training command on one line, or use the PowerShell
backtick for line continuation instead of Bash's `\`.
