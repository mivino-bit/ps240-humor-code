"""How well does each set of ratings separate the images people labelled funny from the rest?

The funny label and the 1 to 10 rating come from different groups of raters, so people's own
mean rating can be scored against the label in exactly the same way as a model's rating. That
gives a yardstick for the funny-or-not numbers.

For people's mean rating and for each of the six runs this computes, on the 706 test images:
  - funny-or-not accuracy by the top-half rule (ratings above the run's own median count as funny);
  - the area under the ROC curve (AUC): the chance that a randomly chosen funny image is rated
    above a randomly chosen not-funny image (ties count half). 0.5 is chance, 1 is perfect.
    Unlike the top-half rule it needs no cutoff;
  - the gap between the mean rating of funny and not-funny images, in points and in pooled SDs;
  - the same AUC among unedited images only (330 funny, 46 not funny) and among edited copies
    only (22 funny, 308 not funny), because most not-funny images are edited copies;
  - the difference in AUC between each run and people's own rating (same resamples for both).

Intervals: 10,000 resamples of scenes, 95% percentile.

Run from anywhere (about a minute):
  humor-interim/.venv/bin/python humor-interim/report-analysis/label_separation.py
Writes report-analysis/out/label_separation.json.
"""
import json

import numpy as np
from scipy.stats import rankdata

from common import OUT, interval, load, scene_bootstrap

N_BOOT = 10000
D = load()
people, funny, edited = D["people"], D["funny"], D["edited"]
BOOT = list(scene_bootstrap(D["members"], N_BOOT))


def auc(score, label):
    """Area under the ROC curve from ranks (ties get the average rank, so they count half)."""
    if label.all() or not label.any():
        return float("nan")
    ranks = rankdata(score)
    n1, n0 = label.sum(), (~label).sum()
    return float((ranks[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def top_half(score, label):
    return float(np.mean((score > np.median(score)) == label))


def with_interval(stat, keep=None):
    rows = np.arange(len(people)) if keep is None else np.where(keep)[0]
    draws = []
    for b in BOOT:
        b = b if keep is None else b[keep[b]]
        draws.append(stat(b))
    return {"value": round(stat(rows), 3), "interval": interval(np.array(draws)[~np.isnan(draws)])}


sets = {"People's own mean rating": people, **D["ratings"]}
out = {"how_intervals_were_made": f"{N_BOOT} resamples of scenes, 95% percentile",
       "images": {"funny": int(funny.sum()), "not_funny": int((~funny).sum()),
                  "unedited_funny": int((~edited & funny).sum()), "unedited_not_funny": int((~edited & ~funny).sum()),
                  "edited_funny": int((edited & funny).sum()), "edited_not_funny": int((edited & ~funny).sum())},
       "ratings": {}}
for name, s in sets.items():
    gap = s[funny].mean() - s[~funny].mean()
    pooled = np.sqrt((s[funny].var(ddof=1) + s[~funny].var(ddof=1)) / 2)
    out["ratings"][name] = {
        "funny_or_not_accuracy_top_half": with_interval(lambda r: top_half(s[r], funny[r])),
        "auc_all_images": with_interval(lambda r: auc(s[r], funny[r])),
        "auc_unedited_images_only": with_interval(lambda r: auc(s[r], funny[r]), ~edited),
        "auc_edited_copies_only": with_interval(lambda r: auc(s[r], funny[r]), edited),
        "mean_rating_funny": round(float(s[funny].mean()), 2), "mean_rating_not_funny": round(float(s[~funny].mean()), 2),
        "gap_in_means": round(float(gap), 2), "gap_in_pooled_sds": round(float(gap / pooled), 2),
        "mean_rating_unedited_not_funny": round(float(s[~edited & ~funny].mean()), 2), "mean_rating_edited_not_funny": round(float(s[edited & ~funny].mean()), 2),
    }
    if name != "People's own mean rating":
        out["ratings"][name]["auc_minus_auc_of_peoples_rating"] = with_interval(lambda r: auc(s[r], funny[r]) - auc(people[r], funny[r]))
        out["ratings"][name]["auc_minus_auc_of_peoples_rating_unedited_only"] = with_interval(lambda r: auc(s[r], funny[r]) - auc(people[r], funny[r]), ~edited)
    v = out["ratings"][name]
    print(f"{name:34s} top half {v['funny_or_not_accuracy_top_half']['value']:.3f} | AUC {v['auc_all_images']['value']:.3f} {v['auc_all_images']['interval']} | "
          f"unedited only {v['auc_unedited_images_only']['value']:.3f} {v['auc_unedited_images_only']['interval']} | edited only {v['auc_edited_copies_only']['value']:.3f} | gap {v['gap_in_means']:.2f} ({v['gap_in_pooled_sds']:.2f} SD)", flush=True)

(OUT / "label_separation.json").write_text(json.dumps(out, indent=2))
print("saved", OUT / "label_separation.json")
