# Train a random forest with a random hyperparameter search and reserve test matches for evaluation.

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from data_processing import OUT_DIR
from models import RandomForestModel
from train_logistic import prepare_data

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent

# Options the random search picks from.
# Small leaves memorise single shots and give 0/1 probabilities, so larger leaves are included.
SEARCH_SPACE = {
    "n_estimators": [200, 300, 500],
    "max_depth": [8, 12, 16, 20, None],
    "min_samples_leaf": [5, 10, 20, 50, 100],
    "max_features": ["sqrt", 0.3, 0.5],
}


# Random hyperparameter search. Each trial is scored on validation cross-entropy and the lowest one is kept
def search_hyperparameters(X_train, y_train, X_val, y_val, n_trials, seed):
    search_rng = np.random.default_rng(seed)
    trial_records, trial_models = [], {}

    for trial_id in range(1, n_trials + 1):
        settings = {name: options[search_rng.integers(len(options))] for name, options in SEARCH_SPACE.items()}
        # numpy returns its own number types, convert them back so they save cleanly to json
        settings = {k: (v.item() if hasattr(v, "item") else v) for k, v in settings.items()}

        start = time.time()
        model = RandomForestModel(**settings, seed=seed).fit(X_train, y_train)
        train_loss = model.cross_entropy(X_train, y_train)
        validation_loss = model.cross_entropy(X_val, y_val)

        trial_models[trial_id] = model
        trial_records.append({
            "trial_id": trial_id,
            **settings,
            "seed": seed,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "fit_seconds": round(time.time() - start, 1),
        })
        print(f"Trial {trial_id}/{n_trials}: {settings}, train={train_loss:.5f}, "
              f"validation={validation_loss:.5f}", flush=True)

    leaderboard = pd.DataFrame(trial_records).sort_values("validation_loss").reset_index(drop=True)
    print(leaderboard.to_string(index=False))
    best_trial_id = int(leaderboard.iloc[0]["trial_id"])
    print("Selected trial:", best_trial_id)
    return trial_models[best_trial_id], leaderboard


# Save outputs to be used for evaluation
def save_results(output, model, leaderboard, df, labels, features):
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output / "random_forest.joblib")
    leaderboard.to_csv(output / "rf_search_results.csv", index=False)
    df[["match_id"]].assign(split=labels).drop_duplicates().to_csv(output / "rf_splits.csv", index=False)

    importances = model.feature_importances(features)
    importances.rename("importance").to_csv(output / "rf_feature_importances.csv", index_label="feature")

    config = {
        "n_estimators": model.n_estimators,
        "max_depth": model.max_depth,
        "min_samples_leaf": model.min_samples_leaf,
        "max_features": model.max_features,
        "seed": model.seed,
        "features": list(features),
    }
    with open(output / "rf_training_config.json", "w", encoding="utf-8") as file:
        json.dump(config, file, indent=2)
    return importances


def plot_feature_importances(importances, output, top_n=15):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    top = importances.head(top_n)[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top.index, top.values)
    ax.set_xlabel("Mean decrease in impurity")
    ax.set_title(f"Random forest: top {top_n} feature importances")
    fig.tight_layout()
    fig.savefig(output / "rf_feature_importances.png", dpi=150)
    plt.close(fig)


def loss_by_number_of_trees(model, X_train, y_train, X_val, y_val):
    # A random forest has no epochs. Its prediction is the average of its trees,
    # so the closest thing to a training curve is the loss as trees are added one at a time.
    def running_losses(X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        total = np.zeros(len(X))
        losses = []
        for n, tree in enumerate(model.forest.estimators_, start=1):
            total += tree.predict_proba(X)[:, 1]
            p = np.clip(total / n, 1e-12, 1 - 1e-12)
            losses.append(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
        return losses

    train = running_losses(X_train, y_train)
    validation = running_losses(X_val, y_val)
    return pd.DataFrame({"n_trees": np.arange(1, len(train) + 1), "train_loss": train, "validation_loss": validation})


def plot_training_loss(history, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(history["n_trees"], history["train_loss"], label="Training loss")
    ax.plot(history["n_trees"], history["validation_loss"], label="Validation loss")
    ax.set_xlabel("Number of trees")
    ax.set_ylabel("Binary cross-entropy")
    ax.set_title("Random forest training and validation loss")
    # The first few trees give very high losses, so zoom in on the useful range
    ax.set_ylim(0.2, 0.32)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output / "rf_training_loss.png", dpi=150)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="Train a random forest with a random hyperparameter search and reserve test matches for evaluation.")
    parser.add_argument("--data", type=Path, default=Path(OUT_DIR) / "shots.csv")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "artifacts")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-trials", type=int, default=20)
    return parser.parse_args()


def main():
    args = parse_args()
    # Same match-level split as logistic regression and the neural network
    df, X, y, labels, indices, training, validation = prepare_data(args.data, args.seed)
    X_train, y_train = training
    X_val, y_val = validation

    best, leaderboard = search_hyperparameters(X_train, y_train, X_val, y_val, args.n_trials, args.seed)
    importances = save_results(args.output, best, leaderboard, df, labels, X.columns)
    plot_feature_importances(importances, args.output)

    history = loss_by_number_of_trees(best, X_train, y_train, X_val, y_val)
    history.to_csv(args.output / "rf_training_history.csv", index=False)
    plot_training_loss(history, args.output)

    print("\nTop 10 features:\n" + importances.head(10).to_string())
    print(f"Best validation cross-entropy: {leaderboard.iloc[0]['validation_loss']:.6f}")
    print(f"Saved random forest outputs to {args.output.resolve()}")


if __name__ == "__main__":
    main()
