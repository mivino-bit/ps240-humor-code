"""Step 5: compare every method's test predictions against the training-mean baseline.

Reads all outputs/predictions/*_test.csv files (ridge decoders and zero-shot models),
writes outputs/metrics/test_metrics.csv, and saves a predicted-vs-human plot per method.
If a method only covers part of the test set (e.g. a partial zero-shot run), the
baseline is also scored on exactly those images so the comparison stays fair.

Usage:
    python -m scripts.evaluate
"""

import numpy as np
import pandas as pd
from datasets import load_dataset

from src.config import DATASET_NAME, FIGURES_DIR, METRICS_DIR, PREDICTIONS_DIR, TARGET_COLUMN
from src.evaluation import plot_predicted_vs_human, regression_metrics


def main() -> None:
    pred_files = sorted(PREDICTIONS_DIR.glob("*_test.csv"))
    if not pred_files:
        raise SystemExit(f"No *_test.csv files in {PREDICTIONS_DIR}. Train a decoder first.")

    train_mean = float(np.mean(load_dataset(DATASET_NAME, split="train")[TARGET_COLUMN]))
    test_ratings = np.asarray(load_dataset(DATASET_NAME, split="test")[TARGET_COLUMN])
    print(f"Baseline: always predict the training mean = {train_mean:.3f}")

    rows = [
        {
            "method": "mean_baseline",
            **regression_metrics(test_ratings, np.full_like(test_ratings, train_mean)),
        }
    ]
    for path in pred_files:
        method = path.stem.removesuffix("_test")
        df = pd.read_csv(path).dropna(subset=["predicted_rating"])
        y_true = df["human_rating"].to_numpy()
        y_pred = df["predicted_rating"].to_numpy()

        rows.append({"method": method, **regression_metrics(y_true, y_pred)})
        if len(df) < len(test_ratings):
            matched = regression_metrics(y_true, np.full_like(y_true, train_mean))
            rows.append({"method": f"mean_baseline (same items as {method})", **matched})

        plot_predicted_vs_human(
            y_true, y_pred, title=f"{method} (test)", path=FIGURES_DIR / f"{method}_test_scatter.png"
        )

    results = pd.DataFrame(rows)
    results.to_csv(METRICS_DIR / "test_metrics.csv", index=False)
    with pd.option_context("display.float_format", "{:.3f}".format):
        print(results.to_string(index=False))
    print(f"\nSaved {METRICS_DIR / 'test_metrics.csv'} and plots in {FIGURES_DIR}")


if __name__ == "__main__":
    main()
