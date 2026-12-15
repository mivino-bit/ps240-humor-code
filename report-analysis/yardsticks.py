"""Yardsticks for the main results: what can be scored without looking at the picture, and
what a second group of people would score.

Two "one-fact" predictors that never look at an image:
  - edited or not: predict the training mean of edited copies for an edited copy, and the
    training mean of unedited images for an unedited one;
  - funny label only: predict the training mean of funny images for an image people labelled
    funny, and the training mean of not-funny images otherwise.
They show how much of people's rating follows from one known fact about the image.

A second human measure from the released data: each image was compared with 8 anchor images by
a different group of raters. The field comparison_ratings holds one value per anchor (+1, 0 or
-1; missing for some). Its sign is not documented; +1 is read as "judged funnier than the
anchor" because every anchor's value rises with people's mean rating. The comparison score used
here is the sum of the available values.

For every run this also gives the correlation with people's ratings among unedited images only
and among edited copies only, the correlation with the edited-or-not fact held fixed, the mean
drop over the pairs in units of the run's own spread, and the correlation with the comparison
score.

Intervals: 10,000 resamples of scenes (pairs for pair statistics), 95% percentile.

Run from anywhere (about two minutes):
  humor-interim/.venv/bin/python humor-interim/report-analysis/yardsticks.py
Writes report-analysis/out/yardsticks.json.
"""
import json
import re

import numpy as np
import pyarrow.parquet as pq
from scipy.stats import rankdata

from common import OUT, ROOT, interval, load, scene_bootstrap

N_BOOT = 10000
D = load()
people, funny, edited, orig, edit, pairs = D["people"], D["funny"], D["edited"], D["orig"], D["edit"], D["pairs"]
BOOT = list(scene_bootstrap(D["members"], N_BOOT))
PAIR_BOOT = np.random.default_rng(241).integers(0, len(pairs), (N_BOOT, len(pairs)))

pearson = lambda a, b: float(np.corrcoef(a, b)[0, 1])
spearman = lambda a, b: pearson(rankdata(a), rankdata(b))
rmse = lambda p, y: float(np.sqrt(np.mean((p - y) ** 2)))
mae = lambda p, y: float(np.mean(np.abs(p - y)))


def auc(score, label):
    ranks = rankdata(score)
    n1, n0 = label.sum(), (~label).sum()
    return float((ranks[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def stat(f, keep=None):
    rows = np.arange(len(people)) if keep is None else np.where(keep)[0]
    draws = [f(b if keep is None else b[keep[b]]) for b in BOOT]
    return {"value": round(f(rows), 3), "interval": interval(draws)}


def pair_stat(f):
    return {"value": round(f(np.arange(len(pairs))), 3), "interval": interval([f(i) for i in PAIR_BOOT])}


def partial_r(p, y, fact, rows):
    """Correlation between p and y after removing the group means of a yes/no fact from both."""
    p, y, g = p[rows].astype(float).copy(), y[rows].astype(float).copy(), fact[rows]
    for value in (True, False):
        m = g == value
        if m.any():
            p[m] -= p[m].mean()
            y[m] -= y[m].mean()
    return pearson(p, y)


# ---------- training facts for the one-fact predictors ----------
train = pq.read_table(ROOT / "data/train.parquet", columns=["image", "range_ratings_mean", "binary_rating"])
train_y = np.asarray(train["range_ratings_mean"].to_pylist(), float)
train_funny = np.asarray(train["binary_rating"].to_pylist()) == 1
train_edited = np.isin([re.match(r"[A-Za-z]+", row.as_py()["path"]).group() for row in train["image"]], ["M", "FM"])
means = {"edited copies": float(train_y[train_edited].mean()), "unedited images": float(train_y[~train_edited].mean()),
         "funny": float(train_y[train_funny].mean()), "not funny": float(train_y[~train_funny].mean()), "all": float(train_y.mean())}
one_fact = {"Edited copy or not (one fact)": np.where(edited, means["edited copies"], means["unedited images"]),
            "Funny label only (one fact)": np.where(funny, means["funny"], means["not funny"])}

EDIT_YARD, LABEL_YARD = one_fact["Edited copy or not (one fact)"], one_fact["Funny label only (one fact)"]

# ---------- people's second measure ----------
comp = pq.read_table(ROOT / "pairs/sources/test.parquet", columns=["comparison_ratings"])["comparison_ratings"].to_pylist()
anchors = list(comp[0].keys())
values = np.array([[np.nan if row[a] is None else row[a] for a in anchors] for row in comp], float)
comparison = np.nansum(values, axis=1)
filled = (~np.isnan(values)).sum(1)

out = {"how_intervals_were_made": f"{N_BOOT} resamples of scenes (pairs for pair statistics), 95% percentile",
       "training_means": {k: round(v, 3) for k, v in means.items()},
       "variance_of_peoples_test_ratings_explained_by": {"edited or not": round(pearson(edited.astype(float), people) ** 2, 3), "funny label": round(pearson(funny.astype(float), people) ** 2, 3)},
       "one_fact_predictors": {}, "peoples_comparison_score": {}, "runs": {}}

for name, p in one_fact.items():
    out["one_fact_predictors"][name] = {
        "mae": stat(lambda r: mae(p[r], people[r])), "rmse": stat(lambda r: rmse(p[r], people[r])), "pearson_r": stat(lambda r: pearson(p[r], people[r])),
        "spearman_rho": round(spearman(p, people), 3), "r2_vs_test_mean": round(1 - float(np.sum((people - p) ** 2) / np.sum((people - people.mean()) ** 2)), 3),
        "sd": round(float(p.std(ddof=1)), 2)}
    print(f"{name:34s} MAE {out['one_fact_predictors'][name]['mae']['value']:.3f} RMSE {out['one_fact_predictors'][name]['rmse']['value']:.3f} {out['one_fact_predictors'][name]['rmse']['interval']} r {out['one_fact_predictors'][name]['pearson_r']['value']:.3f} {out['one_fact_predictors'][name]['pearson_r']['interval']}", flush=True)

people_drop = people[orig] - people[edit]
comp_drop = comparison[orig] - comparison[edit]
out["peoples_comparison_score"] = {
    "anchors": anchors, "values_filled_per_image": {"min": int(filled.min()), "median": float(np.median(filled)), "max": int(filled.max()), "images_with_fewer_than_6": int((filled < 6).sum())},
    "r_with_mean_rating_all": stat(lambda r: pearson(comparison[r], people[r])),
    "r_with_mean_rating_funny": stat(lambda r: pearson(comparison[r], people[r]), funny),
    "r_with_mean_rating_not_funny": stat(lambda r: pearson(comparison[r], people[r]), ~funny),
    "r_with_mean_rating_unedited": stat(lambda r: pearson(comparison[r], people[r]), ~edited),
    "r_with_mean_rating_edited": stat(lambda r: pearson(comparison[r], people[r]), edited),
    "spearman_with_mean_rating_all": stat(lambda r: spearman(comparison[r], people[r])),
    "auc_for_funny_label_all": stat(lambda r: auc(comparison[r], funny[r])),
    "auc_for_funny_label_unedited": stat(lambda r: auc(comparison[r], funny[r]), ~edited),
    "pair_drops_vs_rating_drops_spearman": pair_stat(lambda i: spearman(comp_drop[i], people_drop[i])),
    "pair_original_higher_share": round(float(np.mean(comp_drop > 0)), 3),
}
c = out["peoples_comparison_score"]
print(f"people's comparison score vs mean rating: all {c['r_with_mean_rating_all']['value']} {c['r_with_mean_rating_all']['interval']} | funny {c['r_with_mean_rating_funny']['value']} | not funny {c['r_with_mean_rating_not_funny']['value']} | AUC label {c['auc_for_funny_label_all']['value']} | drops {c['pair_drops_vs_rating_drops_spearman']['value']} {c['pair_drops_vs_rating_drops_spearman']['interval']}", flush=True)

low = people < 2
out["images_rated_below_2"] = {"images": int(low.sum()), "labelled_not_funny": int((low & ~funny).sum()), "edited_copies": int((low & edited).sum())}

for name, p in {**D["ratings"], **one_fact}.items():
    d = p[orig] - p[edit]
    run = {
        "r_unedited_images": stat(lambda r: pearson(p[r], people[r]), ~edited) if name in D["ratings"] else None,
        "r_edited_copies": stat(lambda r: pearson(p[r], people[r]), edited) if name in D["ratings"] else None,
        "r_with_edited_or_not_held_fixed": stat(lambda r: partial_r(p, people, edited, r)) if name in D["ratings"] else None,
        "r_with_comparison_score_all": stat(lambda r: pearson(p[r], comparison[r])),
        "r_with_comparison_score_funny": stat(lambda r: pearson(p[r], comparison[r]), funny) if name in D["ratings"] else None,
        # paired differences from the two one-fact predictors, on the same resampled scenes (run minus yardstick)
        "minus_edited_or_not_yardstick": {
            "rmse": stat(lambda r: rmse(p[r], people[r]) - rmse(EDIT_YARD[r], people[r])), "mae": stat(lambda r: mae(p[r], people[r]) - mae(EDIT_YARD[r], people[r])),
            "pearson_r": stat(lambda r: pearson(p[r], people[r]) - pearson(EDIT_YARD[r], people[r]))} if name in D["ratings"] else None,
        "minus_funny_label_yardstick": {
            "rmse": stat(lambda r: rmse(p[r], people[r]) - rmse(LABEL_YARD[r], people[r])), "mae": stat(lambda r: mae(p[r], people[r]) - mae(LABEL_YARD[r], people[r])),
            "pearson_r": stat(lambda r: pearson(p[r], people[r]) - pearson(LABEL_YARD[r], people[r]))} if name in D["ratings"] else None,
        "mean_drop_in_own_sds": round(float(d.mean() / p.std(ddof=1)), 2),
        "r_with_edited_or_not": round(pearson(p, (~edited).astype(float)), 3),
        "mean_rating_images_rated_below_2": round(float(p[low].mean()), 2),
    }
    out["runs"][name] = {k: v for k, v in run.items() if v is not None}
    if name in D["ratings"]:
        print(f"{name:34s} r unedited {run['r_unedited_images']['value']:.3f} {run['r_unedited_images']['interval']} | edited {run['r_edited_copies']['value']:.3f} | edit held fixed {run['r_with_edited_or_not_held_fixed']['value']:.3f} | with comparison score {run['r_with_comparison_score_all']['value']:.3f}, funny {run['r_with_comparison_score_funny']['value']:.3f} | drop in own SDs {run['mean_drop_in_own_sds']}", flush=True)
out["people"] = {"mean_drop_in_own_sds": round(float(people_drop.mean() / people.std(ddof=1)), 2), "r_with_edited_or_not": round(pearson(people, (~edited).astype(float)), 3)}

# ---------- the SigLIP 2 readout fitted without edited images, on its own scale ----------
# Same recipe as the main readout (StandardScaler, Ridge with penalty 10,000, the value artem-tests/split_test.py chose
# on unedited validation images). The point: its pair drop is smaller in points, but its ratings are also less spread out.
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

feat = {k: np.load(ROOT / f"daniel-repo/outputs/features/siglip2_{k}.npz") for k in ("train", "test")}
assert np.allclose(feat["train"]["y"], train_y, atol=1e-5) and np.allclose(feat["test"]["y"], people, atol=1e-5)
blind = {}
for label, rows in (("all training images", np.ones(len(train_y), bool)), ("unedited training images only", ~train_edited)):
    pred = make_pipeline(StandardScaler(), Ridge(alpha=10000.0)).fit(feat["train"]["X"][rows], train_y[rows]).predict(feat["test"]["X"])
    d = pred[orig] - pred[edit]
    blind[label] = {"training_images": int(rows.sum()), "sd_of_test_ratings": round(float(pred.std(ddof=1)), 3), "mean_pair_drop": round(float(d.mean()), 3),
                    "mean_pair_drop_in_own_sds": round(float(d.mean() / pred.std(ddof=1)), 2), "original_rated_higher_share": round(float(np.mean(d > 0)), 3)}
assert np.allclose(make_pipeline(StandardScaler(), Ridge(alpha=10000.0)).fit(feat["train"]["X"], train_y).predict(feat["test"]["X"]), D["ratings"]["SigLIP 2 + ridge"], atol=1e-3)
out["siglip2_readout_with_and_without_edited_training_images"] = blind
print("readout with and without edited training images:", blind, flush=True)

(OUT / "yardsticks.json").write_text(json.dumps(out, indent=2))
print("saved", OUT / "yardsticks.json")
