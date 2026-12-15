"""Join Daniel's test predictions to the verified HumorDB original/edited mapping.

Run from this directory: .venv/bin/python paired_analysis.py path/to/test_predictions.csv
Effects use original minus edited. Ties in human ratings are excluded only
from direction scores. Test images never enter model selection here.
"""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
preds = pd.read_csv(sys.argv[1]).set_index("index", verify_integrity=True).sort_index()
rows = pd.read_csv(ROOT / "pairs/test_rows.csv").set_index("index", verify_integrity=True).sort_index()
assert len(rows) == len(preds) == 706 and rows.index.equals(preds.index)
np.testing.assert_allclose(rows.human_rating, preds.human_rating, rtol=0, atol=1e-6)
assert np.isfinite(preds.predicted_rating).all()
pairs = pd.read_csv(ROOT / "pairs/test_pairs.csv")
for role in ("original", "edited"):
    ix = pairs[f"{role}_index"]
    assert (rows.loc[ix, "filename"].to_numpy() == pairs[f"{role}_filename"].to_numpy()).all()
    pairs[f"{role}_prediction"] = preds.loc[ix, "predicted_rating"].to_numpy()
assert len(set(pairs.original_index) | set(pairs.edited_index)) == 2*len(pairs)
pairs["model_delta"] = pairs.original_prediction - pairs.edited_prediction
pairs["direction_match"] = np.where(np.isclose(pairs.human_delta, 0), np.nan,
                                     np.sign(pairs.human_delta) == np.sign(pairs.model_delta))
pairs.to_csv(OUT / "paired_predictions.csv", index=False)

def summarize(frame):
    x = frame.human_delta.to_numpy()
    y = frame.model_delta.to_numpy()
    nonzero = ~np.isclose(x, 0)
    # Resample whole original/edited pairs to quantify uncertainty across scenes.
    rng = np.random.default_rng(20261128)
    draws = rng.integers(len(x), size=(2000, len(x)))
    corrs = [spearmanr(x[idx], y[idx]).statistic for idx in draws]
    def interval(vals):
        return np.quantile(vals, [0.025, 0.975]).tolist()
    return dict(n=len(x), human_ties=int(sum(~nonzero)), human_original_higher=int(sum(x[nonzero]>0)),
                correct_when_humans_prefer_original=int(sum((x>0)&(y>0))),
                human_edited_higher=int(sum(x<0)), correct_when_humans_prefer_edit=int(sum((x<0)&(y<0))),
                mean_pair_change_abs_error=float(np.abs(x-y).mean()),
                model_original_higher=int(sum(y>0)), mean_human_change=float(x.mean()), mean_model_change=float(y.mean()),
                median_human_change=float(np.median(x)), median_model_change=float(np.median(y)),
                mean_absolute_human_change=float(np.abs(x).mean()), mean_absolute_model_change=float(np.abs(y).mean()),
                direction_correct=int(sum(np.sign(x[nonzero]) == np.sign(y[nonzero]))), direction_total=int(nonzero.sum()),
                direction_fraction=float(frame.direction_match.mean()), always_original_fraction=float((x[nonzero]>0).mean()),
                spearman=float(spearmanr(x,y).statistic), spearman_ci=interval(corrs),
                model_change_mean_ci=interval(y[draws].mean(axis=1)))
summary = {"all_verified_pairs":summarize(pairs),
           "opposite_binary_labels":summarize(pairs.loc[pairs.opposite_binary.eq(1)])}
(OUT / "paired_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
fig, ax = plt.subplots(figsize=(7.0,5.3),layout="constrained")
ax.scatter(pairs.human_delta, pairs.model_delta, s=23, alpha=.65, color="#205d73",linewidths=0)
all_vals = np.r_[pairs.human_delta, pairs.model_delta]
lims = [min(-1,np.floor(all_vals.min())), max(1,np.ceil(all_vals.max()))]
ax.plot(lims,lims,color="#93897b",lw=1.2,ls="--",label="Equal change")
for method in (ax.axhline,ax.axvline): method(0,color="#aeb5b9",lw=.85,zorder=0)
ax.set(xlim=lims,ylim=lims,xlabel="Change in mean human rating (points)",ylabel="Change in predicted rating (points)")
ax.set_aspect("equal", adjustable="box")
ax.set_title("Sensitivity to the edit within the same scene",fontsize=14,pad=10)
ax.legend(frameon=False,loc="upper left")
ax.spines[["top","right"]].set_visible(False)
fig.text(.5,-.015,f"Each dot is one of {len(pairs)} test pairs. Change = original rating minus edited rating.",ha="center",fontsize=9)
for ext in ("pdf","png"):
    fig.savefig(OUT / f"matched_image_changes.{ext}",dpi=220,bbox_inches="tight",pad_inches=.15)
print(json.dumps(summary,indent=2))
