"""Step 4: fit a ridge-regression decoder from image features to human ratings.

The decoder is fit on the training split; its regularization strength (alpha) is the
one with the lowest validation RMSE. Saves the fitted model, the alpha search, and
validation/test predictions.

Usage:
    python -m scripts.train_decoder --encoder siglip2
"""

import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    ENCODERS,
    METRICS_DIR,
    MODELS_DIR,
    PREDICTIONS_DIR,
    RIDGE_ALPHAS,
    features_path,
)


def load_features(encoder: str, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = features_path(encoder, split)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run: python -m scripts.extract_features --encoder {encoder}"
        )
    data = np.load(path)
    return data["X"], data["y"], data["index"]


def make_decoder(alpha: float):
    # Standardizing puts all embedding dimensions on the same scale before the ridge penalty.
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", choices=list(ENCODERS), default="siglip2")
    args = parser.parse_args()

    X_train, y_train, _ = load_features(args.encoder, "train")
    X_val, y_val, idx_val = load_features(args.encoder, "validation")
    X_test, y_test, idx_test = load_features(args.encoder, "test")
    print(f"Features: train {X_train.shape}, validation {X_val.shape}, test {X_test.shape}")

    search = []
    for alpha in RIDGE_ALPHAS:
        model = make_decoder(alpha).fit(X_train, y_train)
        search.append(
            {
                "alpha": alpha,
                "train_rmse": root_mean_squared_error(y_train, model.predict(X_train)),
                "val_rmse": root_mean_squared_error(y_val, model.predict(X_val)),
            }
        )
    search = pd.DataFrame(search)
    print(search.to_string(index=False))

    best_alpha = float(search.loc[search["val_rmse"].idxmin(), "alpha"])
    print(f"Best alpha (lowest validation RMSE): {best_alpha:g}")
    model = make_decoder(best_alpha).fit(X_train, y_train)

    method = f"{args.encoder}_ridge"
    search.to_csv(METRICS_DIR / f"{method}_alpha_search.csv", index=False)
    joblib.dump(model, MODELS_DIR / f"{method}.joblib")

    for split, X, y, idx in (("validation", X_val, y_val, idx_val), ("test", X_test, y_test, idx_test)):
        pd.DataFrame(
            {"index": idx, "human_rating": y, "predicted_rating": model.predict(X)}
        ).to_csv(PREDICTIONS_DIR / f"{method}_{split}.csv", index=False)

    print(f"Saved model to {MODELS_DIR / f'{method}.joblib'} and predictions to {PREDICTIONS_DIR}")


if __name__ == "__main__":
    main()
