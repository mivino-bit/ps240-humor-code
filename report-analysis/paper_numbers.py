"""Every number in the report's main tables, from one script.

For each of the six runs that has a rating for every test image, this computes the error
measures, the spread of the ratings, the funny-or-not and within-funny scores and the edited-pair
scores, each with a 95% interval. It also tabulates the dataset and lists the images on which
Opus 5.5 was furthest from people.

Opus 5.5 is the Dec 14 run asked the same way as the GPT models (see common.py). The earlier Opus run's
own yes/no answers and its practice round on 240 validation images are no longer computed here
(they belong to that run only; see claude-ratings/README.md).

Intervals: 10,000 bootstrap resamples of scenes. A scene is an original image together with its
edited copy (an unpaired image is its own scene), so the two versions of a picture always stay
together. Intervals are the 2.5th and 97.5th percentiles of the resampled values.

Run from anywhere (about two minutes):
  humor-interim/.venv/bin/python humor-interim/report-analysis/paper_numbers.py
Writes report-analysis/out/paper_numbers.json.
"""
import json
import re

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import rankdata

from common import OUT, ROOT, interval, load, scene_bootstrap

N_BOOT = 10000
D = load()
people, funny, edited = D["people"], D["funny"], D["edited"]
orig, edit, pairs = D["orig"], D["edit"], D["pairs"]
BOOT = list(scene_bootstrap(D["members"], N_BOOT))          # image rows, whole scenes resampled
PAIR_BOOT = np.random.default_rng(241).integers(0, len(pairs), (N_BOOT, len(pairs)))   # each pair is one scene

pearson = lambda a, b: float(np.corrcoef(a, b)[0, 1])
spearman = lambda a, b: pearson(rankdata(a), rankdata(b))
rmse = lambda p, y: float(np.sqrt(np.mean((p - y) ** 2)))
mae = lambda p, y: float(np.mean(np.abs(p - y)))


def with_interval(stat, rows_filter=None):
    """Value on the full test set and its scene-bootstrap interval. stat takes an array of image rows."""
    everyone = np.arange(len(people)) if rows_filter is None else np.where(rows_filter)[0]
    draws = []
    for rows in BOOT:
        rows = rows if rows_filter is None else rows[rows_filter[rows]]
        draws.append(stat(rows))
    return {"value": round(stat(everyone), 3), "interval": interval(draws)}


def pair_interval(per_pair_stat):
    """Value over the 301 pairs and its interval from resampling pairs. per_pair_stat takes pair rows."""
    return {"value": round(per_pair_stat(np.arange(len(pairs))), 3), "interval": interval([per_pair_stat(i) for i in PAIR_BOOT])}


def top_half_accuracy(p, rows):
    """Call the images a run rates above its own median 'funny' and compare with people's label."""
    return float(np.mean((p[rows] > np.median(p[rows])) == funny[rows]))


# ---------------- dataset ----------------
def split_facts(path):
    t = pq.read_table(path, columns=["image", "range_ratings_mean", "binary_rating"])
    names = [row.as_py()["path"] for row in t["image"]]
    y = np.asarray(t["range_ratings_mean"].to_pylist(), float)
    f = np.asarray(t["binary_rating"].to_pylist()) == 1
    e = np.isin([re.match(r"[A-Za-z]+", n).group() for n in names], ["M", "FM"])
    return {
        "images": int(len(y)), "funny": int(f.sum()), "not_funny": int((~f).sum()),
        "edited_copies": int(e.sum()), "unedited": int((~e).sum()),
        "rating_mean": round(float(y.mean()), 3), "rating_sd": round(float(y.std(ddof=1)), 3),
        "rating_min": round(float(y.min()), 2), "rating_max": round(float(y.max()), 2),
        "funny_rating_mean": round(float(y[f].mean()), 3), "funny_rating_sd": round(float(y[f].std(ddof=1)), 3),
        "not_funny_rating_mean": round(float(y[~f].mean()), 3), "not_funny_rating_sd": round(float(y[~f].std(ddof=1)), 3),
        "label_by_edit": {"unedited and funny": int((~e & f).sum()), "unedited and not funny": int((~e & ~f).sum()),
                          "edited and funny": int((e & f).sum()), "edited and not funny": int((e & ~f).sum())},
    }


dataset = {"train": split_facts(ROOT / "data/train.parquet"), "validation": split_facts(ROOT / "data/validation.parquet"),
           "test": split_facts(ROOT / "pairs/sources/test.parquet")}
dataset["all_images"] = sum(dataset[s]["images"] for s in ("train", "validation", "test"))
train_mean = float(np.mean(pq.read_table(ROOT / "data/train.parquet", columns=["range_ratings_mean"]).column(0).to_pylist()))
people_drop = people[orig] - people[edit]
dataset["test_pairs"] = {
    "pairs": int(len(pairs)), "scenes_in_test_set": int(len(D["members"])), "unpaired_test_images": int(len(people) - 2 * len(pairs)),
    "pairs_with_opposite_labels": int(pairs.opposite_binary.sum()),
    "people_mean_drop": pair_interval(lambda i: float(people_drop[i].mean())),
    "people_original_rated_higher_share": round(float(np.mean(people_drop > 0)), 3),
    "people_edited_rated_higher_share": round(float(np.mean(people_drop < 0)), 3),
    "people_ties": int(np.sum(np.isclose(people_drop, 0))),
}

# ---------------- baseline ----------------
base = np.full(len(people), train_mean)
out = {"how_intervals_were_made": f"{N_BOOT} bootstrap resamples of scenes (an original and its edited copy stay together); percentile 95% intervals",
       "dataset": dataset, "training_mean": round(train_mean, 4),
       "people": {"sd": round(float(people.std(ddof=1)), 3), "mean": round(float(people.mean()), 3)},
       "baseline_training_mean": {"mae": with_interval(lambda r: mae(base[r], people[r])), "rmse": with_interval(lambda r: rmse(base[r], people[r])),
                                  "r2_vs_test_mean": round(1 - float(np.sum((people - base) ** 2) / np.sum((people - people.mean()) ** 2)), 3)},
       "runs": {}}

# ---------------- every run ----------------
low, high, mid = people < 2, people >= 8, (people >= 4) & (people < 5)
nonzero = ~np.isclose(people_drop, 0)
for name, p in D["ratings"].items():
    d = p[orig] - p[edit]
    run = {
        "mae": with_interval(lambda r: mae(p[r], people[r])),
        "rmse": with_interval(lambda r: rmse(p[r], people[r])),
        "pearson_r": with_interval(lambda r: pearson(p[r], people[r])),
        "spearman_rho": with_interval(lambda r: spearman(p[r], people[r])),
        "r2_vs_test_mean": round(1 - float(np.sum((people - p) ** 2) / np.sum((people - people.mean()) ** 2)), 3),
        "mean_error": with_interval(lambda r: float(np.mean(p[r] - people[r]))),
        "sd": round(float(p.std(ddof=1)), 3), "lowest": round(float(p.min()), 2), "highest": round(float(p.max()), 2),
        "distinct_values": int(len(np.unique(np.round(p, 3)))),
        "within_one_point_share": with_interval(lambda r: float(np.mean(np.abs(p[r] - people[r]) <= 1))),
        "rmse_lead_over_baseline": with_interval(lambda r: rmse(base[r], people[r]) - rmse(p[r], people[r])),
        "mae_images_rated_below_2": {"images": int(low.sum()), "mae": round(mae(p[low], people[low]), 3), "mean_rating_given": round(float(p[low].mean()), 2)},
        "mae_images_rated_4_to_5": {"images": int(mid.sum()), "mae": round(mae(p[mid], people[mid]), 3)},
        "mae_images_rated_8_or_more": {"images": int(high.sum()), "mae": round(mae(p[high], people[high]), 3), "mean_rating_given": round(float(p[high].mean()), 2),
                                       "people_mean": round(float(people[high].mean()), 2)},
        "funny_or_not_accuracy_top_half": with_interval(lambda r: top_half_accuracy(p, r)),
        "share_rated_above_own_median": round(float(np.mean(p > np.median(p))), 3),
        "r_among_funny": with_interval(lambda r: pearson(p[r], people[r]), funny),
        "r_among_not_funny": with_interval(lambda r: pearson(p[r], people[r]), ~funny),
        "pair_mean_drop": pair_interval(lambda i: float(d[i].mean())),
        "pair_original_rated_higher_share": pair_interval(lambda i: float(np.mean(d[i] > 0))),
        "pair_ties_share": round(float(np.mean(np.isclose(d, 0))), 3),
        "pair_direction_agrees_with_people_share": round(float(np.mean(np.sign(d[nonzero]) == np.sign(people_drop[nonzero]))), 3),
        "pair_drops_vs_people_spearman": pair_interval(lambda i: spearman(d[i], people_drop[i])),
        "pair_drops_vs_people_pearson": pair_interval(lambda i: pearson(d[i], people_drop[i])),
    }
    out["runs"][name] = run
    print(f"{name:34s} MAE {run['mae']['value']:.3f} RMSE {run['rmse']['value']:.3f} r {run['pearson_r']['value']:.3f} {run['pearson_r']['interval']} "
          f"rho {run['spearman_rho']['value']:.3f} | funny-or-not {run['funny_or_not_accuracy_top_half']['value']:.3f} | r funny {run['r_among_funny']['value']:.3f} "
          f"| drop {run['pair_mean_drop']['value']:.2f} | drops vs people {run['pair_drops_vs_people_spearman']['value']:.3f}", flush=True)

# ---------------- where Opus 5.5 was furthest from people ----------------
# The eight images it rated furthest above people's mean rating and the eight furthest below, with the
# words HumorDB releases for each image (for the error table). The earlier Opus run also wrote a
# one-line description of the joke for each image; the run used now gives only the number.
OPUS = "Claude Opus 5.5"
words = pq.read_table(ROOT / "pairs/sources/test.parquet", columns=["words"])["words"].to_pylist()
names = D["rows"].filename.tolist()
signed = D["ratings"][OPUS] - people
misses = lambda order: [{"image": names[i], "people": round(float(people[i]), 2), "opus": float(D["ratings"][OPUS][i]), "peoples_words": words[i] or [],
                         "edited_copy": bool(edited[i]), "people_said_funny": bool(funny[i])} for i in order]
out["opus_largest_misses"] = {"what": "the 8 test images with the largest rating minus people's mean rating, and the 8 with the smallest; ties broken by test-row order",
                              "opus_rated_much_higher_than_people": misses(np.argsort(-signed, kind="stable")[:8]),
                              "opus_rated_much_lower_than_people": misses(np.argsort(signed, kind="stable")[:8])}

(OUT / "paper_numbers.json").write_text(json.dumps(out, indent=2))
print("saved", OUT / "paper_numbers.json")
