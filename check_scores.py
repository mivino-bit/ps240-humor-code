"""Independent held-out metrics with a scene-level paired bootstrap for improvement."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

root = Path(__file__).resolve().parent
labels = np.array(pq.read_table(root/"data/train.parquet", columns=["range_ratings_mean"]).column(0))
df = pd.read_csv(root/"daniel-repo/outputs/predictions/siglip2_ridge_test.csv").sort_values("index")
pairs = pd.read_csv(root/"pairs/test_pairs.csv")
y = df.human_rating.to_numpy()
yhat = df.predicted_rating.to_numpy()
assert np.array_equal(df["index"].to_numpy(), np.arange(len(y)))
baseline_error = (y-labels.mean())**2
ridge_error = (y-yhat)**2
group = np.arange(len(y))
group[pairs.edited_index] = group[pairs.original_index]
_, inverse = np.unique(group, return_inverse=True)
n = np.bincount(inverse)
b = np.bincount(inverse,weights=baseline_error)
m = np.bincount(inverse,weights=ridge_error)
draw = np.random.default_rng(20261128).integers(len(n),size=(5000,len(n)))
change = np.sqrt(b[draw].sum(1)/n[draw].sum(1))-np.sqrt(m[draw].sum(1)/n[draw].sum(1))
scores = dict(n=len(y),independent_resampling_units=len(n), train_mean=float(labels.mean()),
              baseline_rmse=float(np.sqrt(baseline_error.mean())),model_rmse=float(np.sqrt(ridge_error.mean())),
              baseline_mae=float(np.abs(y-labels.mean()).mean()),model_mae=float(np.abs(y-yhat).mean()),
              rmse_improvement_95ci=np.quantile(change,[.025,.975]).tolist())
print(scores)
(root/"results/checked_scores.json").write_text(json.dumps(scores,indent=2)+"\n")
