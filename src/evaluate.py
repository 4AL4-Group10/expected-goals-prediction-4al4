import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from data_processing import OUT_DIR, build_feature_matrix
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
import os
import json
import torch
from models import FeedForwardNet

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = PROJECT_ROOT / "artifacts"

EVAL_RESULTS = ARTIFACTS

LR = "logistic_regression"
XGBOOST = "xgboost"
NEURAL_NET = "neural_network"
RANDOM_FOREST = "random_forest"
MAJORITY = "majority"
CONST_PROB = "constant_probability"
STATSBOMB = "statsbomb"

def recover_test_set():
    # Read processed dataset and recreate matching feature matrices
    df = pd.read_csv(Path(OUT_DIR) / "shots.csv")
    X, y = build_feature_matrix(df)

    # Based on exported splits, recreate the train/test/validation split
    splits = pd.read_csv(ARTIFACTS / "logistic_splits.csv")
    split_map = splits.drop_duplicates("match_id").set_index("match_id")["split"]

    # Get just test rows. Also get statsbomb xg to use as another baseline
    test_mask = df["match_id"].map(split_map).eq("test")
    X_test = X.loc[test_mask]
    y_test = y.loc[test_mask]
    statsbomb_xg = df.loc[test_mask, "statsbomb_xg"]

    return X_test, y_test, statsbomb_xg

# The neural network is saved as PyTorch weights plus a scaler instead of a .joblib file,
# so this wraps it to give it the same predict_probability method as the other models
class NeuralNetPredictor:
    def __init__(self, folder):
        config = json.loads((folder / "neural_training_config.json").read_text())
        self.scaler = pd.read_pickle(folder / "neural_scaler.pkl")
        self.net = FeedForwardNet(self.scaler.n_features_in_, neurons_per_layer=tuple(config["neurons_per_layer"]))
        self.net.load_state_dict(torch.load(folder / "neural_model.pt", map_location="cpu"))
        self.net.eval()

    def predict_probability(self, X):
        X_scaled = self.scaler.transform(X).astype(np.float32)
        with torch.no_grad():
            return torch.sigmoid(self.net(torch.tensor(X_scaled))).numpy().ravel()

def load_model(model_name):
    if model_name == NEURAL_NET:
        if not (ARTIFACTS / "neural_model.pt").exists():
            print(f"Model not found: {ARTIFACTS / 'neural_model.pt'}")
            return None
        return NeuralNetPredictor(ARTIFACTS)
    model_path = ARTIFACTS / f"{model_name}.joblib"
    try:
        model = joblib.load(model_path)
    except FileNotFoundError:
        print(f"Model not found: {model_path}")
        model = None
    return model


## Our LR and majority models don't follow same predict_proba as standard sklearn
## API and changing that now isn't worth it, so use this if as a workaround

# You may need to add a method to this based on how your model predicts a probability
# Same goes for Cross Entropy
def predict_probability(model, X):

    # Support custom model wrappers
    if hasattr(model, "predict_probability"):
        y_pred = model.predict_probability(X)

    # Support scikit-learn and XGBoost classifiers
    elif hasattr(model, "predict_proba"):
        y_pred = model.predict_proba(X)

        # Extract probability of positive class
        if y_pred.ndim == 2:
            y_pred = y_pred[:, 1]

    else:
        raise AttributeError(
            f"{type(model).__name__} does not support probability predictions"
        )

    return np.asarray(y_pred).ravel()

def cross_entropy(model, X,y):
    p = predict_probability(model, X)
    p = np.clip(p, 1e-12, 1 - 1e-12)
    y = np.asarray(y)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


#==========================================
#   CROSS ENTROPY HELPERS AND CALCULATOR  #
#==========================================
def statsbomb_cross_entropy(X_test, y_test,statsbomb_xg):
    return -np.mean(y_test * np.log(statsbomb_xg) + (1 - y_test) * np.log(1 - statsbomb_xg))

def model_baseline_name_merge(eval_name, baseline_name):
    return eval_name+" wrt "+baseline_name

# Calculates eval model ce, and all baselines including the statsbomb loss as well
# Returns eval model cross entropy followed by map with all baseline cross entropies and the eval LR model too
# Exports all cross entropies into a csv
def calculate_model_cross_entropies(X_test, y_test, eval_models, baseline_models,statsbomb_xg):
    print("\n============================\n")
    print("Calculating cross entropy...\n")
    baseline_ce = {}
    eval_ce = {}
    # cross entropies for all our models
    for name, eval_model in eval_models.items():
        eval_model_ce = cross_entropy(eval_model, X_test, y_test)
        eval_ce[name] = eval_model_ce
        print(f"{name}: {eval_model_ce}")

    # cross entropies for all baselines
    for name, baseline in baseline_models.items():
        baseline_ce_val = cross_entropy(baseline, X_test, y_test)
        baseline_ce[name]  = baseline_ce_val
        print(f"{name} : {baseline_ce_val}")

    # cross entropy for statsbomb
    statsbomb_ce_val = statsbomb_cross_entropy(X_test, y_test,statsbomb_xg)
    baseline_ce[STATSBOMB] = statsbomb_ce_val

    print(f"{STATSBOMB}: {statsbomb_ce_val}")
    return eval_ce, baseline_ce

# Get the cross entropy improvement percentage
# Exports improvement percentages wrt each baseline into a csv
def compare_cross_entropy(X_test, y_test, eval_models, baseline_models, statsbomb_xg):
    all_eval_ce, all_baseline_ce = calculate_model_cross_entropies(X_test, y_test, eval_models, baseline_models,statsbomb_xg)
    percent_improvements = {}

    print(f"\nImprovement in CE Loss (%) with Models wrt All Baselines...\n")
    for eval_name, eval_ce in all_eval_ce.items():
        for baseline_name, baseline_ce in all_baseline_ce.items():
            merged_name = model_baseline_name_merge(eval_name, baseline_name)
            percent_improvement = (baseline_ce - eval_ce)/baseline_ce
            percent_improvements.setdefault(eval_name,{})[baseline_name]=percent_improvement
            print(f"{merged_name}: {percent_improvement*100}%")
    print("\n============================\n")
    return all_eval_ce|all_baseline_ce, percent_improvements

#==========================================
#   BRIER SCORE HELPERS AND CALCULATOR    #
#==========================================

def compare_brier_scores(X_test, y_test, eval_models, baseline_models,statsbomb_xg):
    all_eval_brier, all_baseline_brier = calculate_model_brier_scores(X_test, y_test, eval_models, baseline_models,statsbomb_xg)
    percent_improvements = {}
    print(f"\nImprovement (%) with Models wrt Baseline...\n")
    for eval_name, eval_brier in all_eval_brier.items():
        for baseline_name, baseline_brier in all_baseline_brier.items():
            merged_name = model_baseline_name_merge(eval_name, baseline_name)
            percent_improvement = (baseline_brier - eval_brier) / baseline_brier
            percent_improvements.setdefault(eval_name,{})[baseline_name]=percent_improvement
            print(f"{merged_name}: {percent_improvement * 100}%")
    print("\n============================\n")
    return all_eval_brier|all_baseline_brier, percent_improvements

def calculate_model_brier_scores(X_test, y_test, eval_models, baseline_models,statsbomb_xg):
    print("\n============================\n")
    print("Calculating brier scores...\n")
    eval_brier_scores = {}
    baseline_brier_scores = {}

    for name, eval_model in eval_models.items():
        eval_model_brier = brier_score(X_test, y_test,eval_model)
        eval_brier_scores[name] = eval_model_brier
        print(f"{name}: {eval_model_brier}")

    for name, baseline in baseline_models.items():
        brier_score_val = brier_score(X_test, y_test,baseline)
        baseline_brier_scores[name] = brier_score_val
        print(f"{name} : {brier_score_val}")

    statsbomb_brier_score_val = statsbomb_brier_score(X_test, y_test,statsbomb_xg)
    baseline_brier_scores[STATSBOMB] = statsbomb_brier_score_val
    print(f"{STATSBOMB} : {statsbomb_brier_score_val}")
    return eval_brier_scores, baseline_brier_scores

def brier_score(X_test, y_test, model):
    y_pred = predict_probability(model, X_test)
    return np.mean((y_test - y_pred) ** 2)

def statsbomb_brier_score(X_test, y_test,statsbomb_xg):
    return np.mean((y_test - statsbomb_xg) ** 2)

#==========================================
#      MODEL AUC WITH SCIKIT-LEARN        #
#==========================================

def calculate_model_auc(X_test, y_test, eval_models, baseline_models, statsbomb_xg):
    print("\n============================\n")
    print("Calculating ROC-AUC scores...\n")
    eval_auc_scores = {}
    baseline_auc_scores={}
    # Our Models
    for eval_name, eval_model in eval_models.items():
        auc=roc_auc_score(y_test, predict_probability(eval_model, X_test))
        eval_auc_scores[eval_name] = auc
        print(f"{eval_name} : {auc}")

    # Baselines
    for name, model in baseline_models.items():
        baseline_auc = roc_auc_score(y_test, predict_probability(model, X_test))
        baseline_auc_scores[name] = baseline_auc
        print(f"{name} : {baseline_auc}")
    statsbomb_auc = roc_auc_score(y_test, statsbomb_xg)
    baseline_auc_scores[STATSBOMB] = statsbomb_auc
    print(f"{STATSBOMB} : {statsbomb_auc}")
    print("\n============================\n")
    return eval_auc_scores|baseline_auc_scores

#==========================================
#   CALIBRATION CURVE WITH SCIKIT-LEARN   #
#==========================================

def plot_calibration_curve(X_test, y_test, eval_models, statsbomb_xg):
    plt.figure(figsize=(8, 6))

    for name, eval_model in eval_models.items():
        y_pred_eval =  predict_probability(eval_model, X_test)

        # calibration curve data for 25 bins, uniform strategy - evenly spaced probability intervals
        actual_bin_goal_fraction_lr_uni, mean_pred_xg_lr_uni = calibration_curve_general(y_test, y_pred_eval)

        plt.plot(
            mean_pred_xg_lr_uni,
            actual_bin_goal_fraction_lr_uni,
            marker="o",
            label=(name.replace("_"," ")).capitalize()
        )

    actual_bin_goal_fraction_statsbomb_uni, mean_pred_xg_statsbomb_uni = calibration_curve_general(y_test, statsbomb_xg)
    plt.plot(
        mean_pred_xg_statsbomb_uni,
        actual_bin_goal_fraction_statsbomb_uni,
        marker="o",
        label="Statsbomb Baseline"
    )

    # Perfect calibration reference line
    plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect Calibration")

    plt.xlabel("Mean Predicted Probability (xG)")
    plt.ylabel("Observed Goal Frequency")
    plt.title("Calibration Curve (25 bins, Uniform Strategy)")
    plt.legend()
    plt.grid(True)
    plt.savefig(EVAL_RESULTS/"uniform_datapoints_calibration_curve.png", dpi=300, bbox_inches="tight")

    # calibration curve for 25 bins, quantile strategy - each bin has ~same number of data points
    plt.figure(figsize=(8, 6))

    for name, eval_model in eval_models.items():
        y_pred_eval =  predict_probability(eval_model, X_test)
        actual_bin_goal_fraction_lr_qu, mean_pred_xg_lr_qu = calibration_curve_general(y_test, y_pred_eval,"quantile")

        plt.plot(
            mean_pred_xg_lr_qu,
            actual_bin_goal_fraction_lr_qu,
            marker="o",
            label=(name.replace("_"," ")).capitalize()
        )

    actual_bin_goal_fraction_statsbomb_qu, mean_pred_xg_statsbomb_qu = calibration_curve_general(y_test, statsbomb_xg,"quantile")

    plt.plot(
        mean_pred_xg_statsbomb_qu,
        actual_bin_goal_fraction_statsbomb_qu,
        marker="o",
        label="Statsbomb Baseline"
    )

    # Perfect calibration reference line
    plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect Calibration")

    plt.xlabel("Mean Predicted Probability (xG)")
    plt.ylabel("Observed Goal Frequency")
    plt.title("Calibration Curve (25 bins, Quantile Strategy)")
    plt.legend()
    plt.grid(True)
    plt.savefig(EVAL_RESULTS / "quantile_datapoints_calibration_curve.png", dpi=300, bbox_inches="tight")


def calibration_curve_general(y_test, y_pred, strategy="uniform"):
    fraction_of_positives, mean_predicted_value = calibration_curve(y_test, y_pred, n_bins=25,strategy=strategy)
    return fraction_of_positives, mean_predicted_value

#==========================================
#                   MAIN                  #
#==========================================

def main():

    # Make output directory for all evaluation artifacts
    os.makedirs(EVAL_RESULTS, exist_ok=True)

    print("Recovering Test Set...", end="\n")
    # Recover the same test data from the train/test/validation split
    X_test, y_test, statsbomb_xg = recover_test_set()

    # Load the trained model and baselines
    model_names = [LR, NEURAL_NET, RANDOM_FOREST, XGBOOST]
    baseline_names = [MAJORITY, CONST_PROB]

    models = {}
    baselines = {}
    print("Loading Models...", end="\n")

    for model_name in model_names:
        model = load_model(model_name)
        if model is not None:
            models[model_name] = model

    for baseline_name in baseline_names:
        model = load_model(baseline_name)
        if model is not None:
            baselines[baseline_name] = model


    ### NO NEED TO TOUCH ANYTHING PAST THIS

    # Perform all evaluations

    ce_results, ce_improvements = compare_cross_entropy(X_test, y_test, models, baselines, statsbomb_xg)
    brier_results, brier_improvements = compare_brier_scores(X_test, y_test, models, baselines, statsbomb_xg)
    auc_results = calculate_model_auc(X_test, y_test, models, baselines, statsbomb_xg)
    plot_calibration_curve(X_test, y_test, models, statsbomb_xg)

    # Export data frame w/ all scores
    loss_df = pd.DataFrame({
        "Name": ce_results.keys(),
        "Cross Entropy Loss": ce_results.values(),
        "Brier Score": brier_results.values(),
        "ROC-AUC Score": auc_results.values()
    })

    loss_df.to_csv(os.path.join(EVAL_RESULTS, "eval_models_test_set_model_evaluations.csv"),index=False)

    improvements_df = pd.DataFrame([
        {
            "Model Name": model_name,
            **{
                f"Cross Entropy Improvement (%) wrt {baseline_name}": improvement*100
                for baseline_name, improvement in ce_improvements[model_name].items()
            },
            **{
                f"Brier Score Improvement (%) wrt {baseline_name}": improvement*100
                for baseline_name, improvement in brier_improvements[model_name].items()
            }
        }
        for model_name in model_names
    ])

    improvements_df.to_csv(os.path.join(EVAL_RESULTS, "eval_models_improvement_percentage_wrt_baseline.csv"),index=False)

if __name__ == "__main__":
    main()
