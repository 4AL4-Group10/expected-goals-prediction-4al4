"""Train and evaluate the feedforward neural network for shot outcome prediction."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from data_processing import OUT_DIR, build_feature_matrix
from models import FeedForwardNet
from train_logistic import split_data

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent


def load_data(path):
    df = pd.read_csv(path)
    X, y = build_feature_matrix(df)
    return df, X, y


def prepare_data(df, X, y, seed):
    """Prepare scaled train and validation tensors using the shared match split."""
    labels, indices = split_data(df, seed)
    train_idx = indices["train"]
    val_idx = indices["validation"]
    # Fit scaling on training data only to avoid leaking validation/test information.
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X.iloc[train_idx]).astype(np.float32)
    X_val = scaler.transform(X.iloc[val_idx]).astype(np.float32)
    y_train = y.iloc[train_idx].to_numpy(dtype=np.float32).reshape(-1, 1)
    y_val = y.iloc[val_idx].to_numpy(dtype=np.float32).reshape(-1, 1)

    tensors = {
        "X_train": torch.tensor(X_train),
        "y_train": torch.tensor(y_train),
        "X_val": torch.tensor(X_val),
        "y_val": torch.tensor(y_val),
    }
    return labels, indices, scaler, tensors


def evaluate(model, X, y, criterion, device):
    model.eval()
    with torch.no_grad():
        logits = model(X.to(device))
        loss = criterion(logits, y.to(device)).item()
        probabilities = torch.sigmoid(logits).cpu().numpy().ravel()
    return loss, probabilities


def train_model(model, train_loader, X_val, y_val, criterion, optimizer, epochs, patience, n_train, device):
    best_val_loss = float("inf")
    best_state = None
    stale_epochs = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item() * len(xb)

        train_loss = total_train_loss / n_train
        val_loss, _ = evaluate(model, X_val, y_val, criterion, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss})
        print(f"Epoch {epoch}/{epochs}: train loss={train_loss:.5f}, validation loss={val_loss:.5f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                print(f"Early stopping after epoch {epoch}; best validation loss={best_val_loss:.5f}")
                break

    model.load_state_dict(best_state)
    return model, history, best_val_loss


def search_hyperparameters(X_train, y_train, X_val, y_val, input_size, n_trials,
                           learning_rate_range, batch_sizes, architectures,
                           epochs, patience, seed, device):
    search_rng = np.random.default_rng(seed)
    trial_records = []
    trial_results = {}
    low, high = np.log10(learning_rate_range)
    criterion = torch.nn.BCEWithLogitsLoss()

    for trial_id in range(1, n_trials + 1):
        learning_rate = float(10 ** search_rng.uniform(low, high))
        batch_size = int(search_rng.choice(batch_sizes))
        architecture_index = int(search_rng.integers(len(architectures)))
        neurons_per_layer = architectures[architecture_index]
        trial_seed = seed + trial_id
        torch.manual_seed(trial_seed)

        generator = torch.Generator().manual_seed(trial_seed)
        train_loader = DataLoader(
            TensorDataset(X_train, y_train), batch_size=batch_size,
            shuffle=True, generator=generator,
        )
        model = FeedForwardNet(input_size, neurons_per_layer=neurons_per_layer).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        model, history, validation_loss = train_model(
            model, train_loader, X_val, y_val, criterion, optimizer,
            epochs, patience, len(X_train), device,
        )
        train_loss = history[-1]["train_loss"]
        config = {
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "neurons_per_layer": list(neurons_per_layer),
            "epochs": len(history),
            "patience": patience,
            "seed": trial_seed,
        }
        trial_results[trial_id] = {"model": model, "history": history, "config": config}
        trial_records.append({
            "trial_id": trial_id,
            **config,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
        })
        print(
            f"Trial {trial_id}/{n_trials}: layers={neurons_per_layer}, lr={learning_rate:.6g}, "
            f"batch={batch_size}, train={train_loss:.5f}, validation={validation_loss:.5f}",
            flush=True,
        )

    leaderboard = pd.DataFrame(trial_records).sort_values("validation_loss").reset_index(drop=True)
    print(leaderboard.to_string(index=False))
    best_trial_id = int(leaderboard.iloc[0]["trial_id"])
    best_trial = trial_results[best_trial_id]
    print("Selected trial:", best_trial_id)
    return best_trial["model"], best_trial["history"], best_trial["config"], leaderboard


def save_results(output, model, scaler, history, leaderboard, config, df, labels):
    output.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output / "neural_model.pt")
    pd.to_pickle(scaler, output / "neural_scaler.pkl")
    history_df = pd.DataFrame(history)
    history_df.to_csv(output / "neural_training_history.csv", index=False)
    leaderboard.to_csv(output / "neural_search_results.csv", index=False)
    with open(output / "neural_training_config.json", "w", encoding="utf-8") as file:
        json.dump(config, file, indent=2)
    plot_training_loss(history_df, output)
    pd.DataFrame({"match_id": df["match_id"], "split": labels}).drop_duplicates().to_csv(
        output / "neural_splits.csv", index=False
    )


def plot_training_loss(history, output):
    """Plot training and validation cross-entropy by epoch."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(history["epoch"], history["train_loss"], label="Training loss")
    ax.plot(history["epoch"], history["validation_loss"], label="Validation loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Binary cross-entropy")
    ax.set_title("Neural network training and validation loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output / "neural_training_loss.png", dpi=150)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(OUT_DIR) / "shots.csv")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "artifacts")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-trials", type=int, default=10)
    parser.add_argument("--learning-rate-range", type=float, nargs=2, default=[0.0001, 0.01], metavar=("MIN", "MAX"))
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[128, 256, 512])
    parser.add_argument(
        "--neurons-per-layer", type=int, nargs="+", default=None,
        help="Set one architecture, e.g. --neurons-per-layer 64 32. By default, search candidate architectures.",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df, X, y = load_data(args.data)
    labels, _, scaler, tensors = prepare_data(df, X, y, args.seed)
    X_train = tensors["X_train"]
    y_train = tensors["y_train"]
    X_val = tensors["X_val"]
    y_val = tensors["y_val"]

    if args.neurons_per_layer is None:
        architectures = [(32,), (32, 16), (64, 32)]
    else:
        if any(neurons <= 0 for neurons in args.neurons_per_layer):
            raise ValueError("Each hidden layer must have at least one neuron.")
        architectures = [tuple(args.neurons_per_layer)]
    model, history, best_config, leaderboard = search_hyperparameters(
        X_train, y_train, X_val, y_val, X_train.shape[1], args.n_trials,
        args.learning_rate_range, args.batch_sizes, architectures,
        args.epochs, args.patience, args.seed, device,
    )

    save_results(args.output, model, scaler, history, leaderboard, best_config, df, labels)
    print(f"Best validation cross-entropy: {leaderboard.iloc[0]['validation_loss']:.5f}")
    print(f"Selected settings: {best_config}")
    print(f"Saved neural-network outputs to {args.output.resolve()}")


if __name__ == "__main__":
    main()
