# Saves every test shot's predicted xG from each trained model into one CSV for error analysis.
# Run after training all models. Uses the same models and test set as evaluate.py.

from pathlib import Path

import pandas as pd

from data_processing import OUT_DIR, build_feature_matrix
from evaluate import ARTIFACTS, LR, NEURAL_NET, RANDOM_FOREST, XGBOOST, load_model, predict_probability


def main():
    # Same test matches as evaluate.py
    df = pd.read_csv(Path(OUT_DIR) / "shots.csv")
    X, y = build_feature_matrix(df)
    splits = pd.read_csv(ARTIFACTS / "logistic_splits.csv").drop_duplicates("match_id").set_index("match_id")["split"]
    test = df["match_id"].map(splits).eq("test")

    # Shot details and the actual result, then one column per model
    out = df.loc[test, ["match_id", "event_id", "shot_type", "body_part", "distance", "angle",
                        "defenders_in_way", "outcome", "is_goal"]].copy()
    for name in [LR, NEURAL_NET, RANDOM_FOREST, XGBOOST]:
        model = load_model(name)
        if model is not None:
            out["p_" + name] = predict_probability(model, X[test])
    out["p_statsbomb"] = df.loc[test, "statsbomb_xg"]

    out.to_csv(ARTIFACTS / "test_predictions_all_models.csv", index=False)
    print(f"Saved {len(out)} test shots to {ARTIFACTS / 'test_predictions_all_models.csv'}")


if __name__ == "__main__":
    main()
