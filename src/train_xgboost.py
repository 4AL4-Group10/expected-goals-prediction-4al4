import numpy as np
import pandas as pd

import argparse
import json
import joblib

from pathlib import Path
from xgboost import XGBClassifier

from train_logistic import split_data
from data_processing import OUT_DIR, build_feature_matrix


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent


def load_data(path):
    df = pd.read_csv(path)
    X, y = build_feature_matrix(df)
    return df, X, y

def prepare_data(df, X, y, seed):
    labels, indices = split_data(df, seed)
    train_idx = indices["train"]
    val_idx = indices["validation"]
    # Fit scaling on training data only to avoid leaking validation/test information.
    X_train = X.iloc[train_idx].astype(np.float32)
    X_val = X.iloc[val_idx].astype(np.float32)
    y_train = y.iloc[train_idx].to_numpy(dtype=np.float32)
    y_val = y.iloc[val_idx].to_numpy(dtype=np.float32)

    return X_train, X_val, y_train, y_val, labels

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(OUT_DIR) / "shots.csv")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "artifacts")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-trials", type=int, default=10)
    # hyperparameters
    parser.add_argument("--learning-rate-range", type=float, nargs=2, default=[0.001, 0.2], metavar=("MIN", "MAX"))
    parser.add_argument("--max-depth", type=int, nargs="+", default=[2, 3, 4, 5, 6, 7, 8], metavar="DEPTH")
    parser.add_argument("--min-child-weight", type=float, nargs="+", default=[1, 3, 5, 7, 10], metavar="WEIGHT")
    parser.add_argument("--subsample", type=float, nargs=2, default=[0.7, 1.0], metavar=("MIN", "MAX"))
    parser.add_argument("--colsample-bytree", type=float, nargs=2, default=[0.7, 1.0], metavar=("MIN", "MAX"))
    parser.add_argument("--reg-lambda", type=float, nargs=2, default=[0.1, 10.0], metavar=("MIN", "MAX"))
    parser.add_argument("--reg-alpha", type=float, nargs=2, default=[0.001, 10.0], metavar=("MIN", "MAX"))
    parser.add_argument("--gamma", type=float, nargs=2, default=[0.0, 5.0], metavar=("MIN", "MAX"))
    parser.add_argument("--n-estimators", type=int, default=2000)
    parser.add_argument("--early-stopping-rounds", type=int, default=50)

    return parser.parse_args()


def search_hyperparameters(
    X_train, y_train, X_val, y_val, n_trials,
    learning_rate_range, max_depths, min_child_weights,
    subsample_range, colsample_bytree_range,
    reg_lambda_range, reg_alpha_range, gamma_range,
    n_estimators, early_stopping_rounds, seed
):
    search_rng = np.random.default_rng(seed)
    trial_records = []
    trial_results = {}

    low, high = np.log10(learning_rate_range)
    lambda_low, lambda_high = np.log10(reg_lambda_range)
    alpha_low, alpha_high = np.log10(reg_alpha_range)

    for trial_id in range(1, n_trials + 1):
        # Randomly sample hyperparameters
        learning_rate = float(10 ** search_rng.uniform(low, high))
        max_depth = int(search_rng.choice(max_depths))
        min_child_weight = float(search_rng.choice(min_child_weights))

        subsample = float(search_rng.uniform(*subsample_range))
        colsample_bytree = float(search_rng.uniform(*colsample_bytree_range))

        reg_lambda = float(10 ** search_rng.uniform(lambda_low, lambda_high))
        reg_alpha = float(10 ** search_rng.uniform(alpha_low, alpha_high))
        gamma = float(search_rng.uniform(*gamma_range))

        trial_seed = seed + trial_id

        # Create model
        model = XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            min_child_weight=min_child_weight,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_lambda=reg_lambda,
            reg_alpha=reg_alpha,
            gamma=gamma,
            objective="binary:logistic",
            eval_metric="logloss",
            early_stopping_rounds=early_stopping_rounds,
            tree_method="hist",
            random_state=trial_seed,
            n_jobs=-1
        )

        # Train model with early stopping
        model.fit(
            # first 2 args do the training each round
            X_train,
            y_train,
            # these ones are evaluated on so i get the train and val loss each round
            eval_set=[
                (X_train, y_train),
                (X_val, y_val)
            ],
            verbose=False
        )

        # Retrieve training history, i.e. losses after each round
        history = model.evals_result()


        train_loss = history["validation_0"]["logloss"][model.best_iteration]
        validation_loss = history["validation_1"]["logloss"][model.best_iteration]

        # Store configuration
        config = {
            "learning_rate": learning_rate,
            "max_depth": max_depth,
            "min_child_weight": min_child_weight,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "reg_lambda": reg_lambda,
            "reg_alpha": reg_alpha,
            "gamma": gamma,
            "n_estimators": n_estimators,
            "best_iteration": model.best_iteration,
            "early_stopping_rounds": early_stopping_rounds,
            "seed": trial_seed
        }

        trial_results[trial_id] = {
            "model": model,
            "history": history,
            "config": config
        }

        trial_records.append({
            "trial_id": trial_id,
            **config,
            "train_loss": train_loss,
            "validation_loss": validation_loss
        })

        # print trial hyper params and progress
        print(
            f"Trial {trial_id}/{n_trials}: "
            f"depth={max_depth}, "
            f"lr={learning_rate:.6g}, "
            f"min_child={min_child_weight}, "
            f"subsample={subsample:.3f}, "
            f"colsample={colsample_bytree:.3f}, "
            f"lambda={reg_lambda:.4f}, "
            f"alpha={reg_alpha:.4f}, "
            f"gamma={gamma:.4f}, "
            f"train={train_loss:.5f}, "
            f"validation={validation_loss:.5f}",
            flush=True
        )

    # Rank trials by validation loss
    leaderboard = (
        pd.DataFrame(trial_records)
        .sort_values("validation_loss")
        .reset_index(drop=True)
    )

    best_trial_id = int(leaderboard.iloc[0]["trial_id"])
    best_trial = trial_results[best_trial_id]

    print("Selected trial:", best_trial_id)

    return best_trial["model"],best_trial["history"],best_trial["config"],leaderboard

def save_results(output, model, history, leaderboard, config, df, labels):
    output.mkdir(parents=True, exist_ok=True)

    # Save trained model
    joblib.dump(model, output / "xgboost.joblib")

    # Save training history
    history_df = pd.DataFrame({
        "iteration": range(len(history["validation_0"]["logloss"])),
        "train_loss": history["validation_0"]["logloss"],
        "validation_loss": history["validation_1"]["logloss"]
    })

    history_df.to_csv(output / "xgboost_training_history.csv", index=False)

    # Save hyperparameter search results
    leaderboard.to_csv(output / "xgboost_search_results.csv", index=False)

    # Save best configuration
    with open(output / "xgboost_training_config.json", "w", encoding="utf-8") as file:
        json.dump(config, file, indent=2)

    # Save training loss plot
    plot_training_loss(history_df, output)

def plot_training_loss(history, output):
    """Plot training and validation cross-entropy by boosting round."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.plot(history["iteration"], history["train_loss"], label="Training loss")
    ax.plot(history["iteration"], history["validation_loss"], label="Validation loss")

    ax.set_xlabel("Boosting Round")
    ax.set_ylabel("Binary cross-entropy")
    ax.set_title("XGBoost training and validation loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output / "xgboost_training_loss.png", dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    seed = args.seed
    np.random.seed(seed)

    df, X, y = load_data(args.data)

    X_train, X_val, y_train, y_val, labels = prepare_data(
        df, X, y, seed
    )

    model, history, best_config, leaderboard = search_hyperparameters(
        X_train, y_train, X_val, y_val,
        args.n_trials,
        args.learning_rate_range,
        args.max_depth,
        args.min_child_weight,
        args.subsample,
        args.colsample_bytree,
        args.reg_lambda,
        args.reg_alpha,
        args.gamma,
        args.n_estimators,
        args.early_stopping_rounds,
        seed
    )

    save_results(
        args.output, model, history,
        leaderboard, best_config, df, labels
    )


if __name__ == "__main__":
    main()
