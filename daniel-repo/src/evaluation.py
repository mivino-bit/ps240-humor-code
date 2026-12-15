"""Error metrics and the predicted-vs-human rating plot."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    metrics = {
        "n": len(y_true),
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": root_mean_squared_error(y_true, y_pred),
    }
    # Correlations are undefined for constant predictions (e.g. the mean baseline).
    if np.std(y_pred) > 0:
        metrics["pearson_r"] = pearsonr(y_true, y_pred).statistic
        metrics["spearman_rho"] = spearmanr(y_true, y_pred).statistic
    else:
        metrics["pearson_r"] = metrics["spearman_rho"] = float("nan")
    return metrics


def plot_predicted_vs_human(
    y_true: np.ndarray, y_pred: np.ndarray, title: str, path: Path
) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_true, y_pred, s=10, alpha=0.5)
    lo = min(y_true.min(), y_pred.min()) - 0.25
    hi = max(y_true.max(), y_pred.max()) + 0.25
    ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="perfect prediction")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Human rating (range_ratings_mean)")
    ax.set_ylabel("Predicted rating")
    m = regression_metrics(y_true, y_pred)
    ax.set_title(f"{title}\nMAE={m['mae']:.3f}  RMSE={m['rmse']:.3f}  r={m['pearson_r']:.3f}")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
