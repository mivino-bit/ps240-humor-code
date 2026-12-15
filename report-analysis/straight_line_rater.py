"""What would a rater that follows funniness along one straight line look like in this test?

Among the 352 test images that people labelled funny, every model's ratings correlate less with
people's ratings than they do over all 706 images. Two things lower that correlation without the
model doing anything differently among funny images:
  1. the funny images' ratings are closer together (a narrower range), and
  2. people's mean rating is itself noisy (6 to 8 raters per image), and inside a narrow range
     that noise is a bigger share of what is left.
This script asks how low the correlation would go from those two things alone.

The simulation, step by step:
  1. Pick a noise level for people's mean rating. The individual ratings are not released, so we
     try three values for the SD of one person's rating of one image: 2.0, 2.5 and 3.0 points.
     (The HumorDB paper reports that single raters miss the mean by 2.72 points RMSE, which
     points to about 2.5.) With 7 raters the noise in the mean has SD 0.76, 0.94 or 1.13.
  2. Give every image a "true" funniness: the observed ratings, shuffled across images and pulled
     toward the mean by just enough that true funniness plus noise has the observed spread.
  3. Observed rating = true funniness + noise.
  4. Funny label: 7 separate voters each say "funny" with a probability that rises with true
     funniness; the label is funny if at least half say so. The steepness of that rise is set so
     that the label and the observed rating correlate as they do in the real data (0.58), and its
     midpoint so that half the images are funny.
  5. The straight-line rater: rating = a + b x true funniness + its own noise, with b and the
     noise set so that its overall correlation with the observed ratings and its spread equal
     those of the real run.
  6. Compute, on the simulated data, the correlation among funny images, the correlation among
     not-funny images, and the "step at the label" (the coefficient on the funny label when the
     rater's rating is regressed on the observed rating and the label).
  7. Repeat 2,000 times, and compare the real run's values with the simulated range.

If a real run's value sits inside the simulated range, the narrower range and the noise are
enough to explain it.

Run from anywhere (about two minutes):
  humor-interim/.venv/bin/python humor-interim/report-analysis/straight_line_rater.py
Writes report-analysis/out/straight_line_rater.json.
"""
import json

import numpy as np

from common import OUT, load

REPS = 2000
VOTERS = 7
RATERS = 7
D = load()
X, Z = D["people"], D["funny"]
n = len(X)
mu, sd_x = X.mean(), X.std(ddof=1)
label_rating_corr = float(np.corrcoef(X, Z.astype(float))[0, 1])
rng = np.random.default_rng(2026)


def step_at_label(x, z, y):
    A = np.c_[np.ones(len(x)), x, z.astype(float)]
    return float(np.linalg.lstsq(A, y, rcond=None)[0][2])


def observed(p):
    return {"r_all": float(np.corrcoef(p, X)[0, 1]), "r_funny": float(np.corrcoef(p[Z], X[Z])[0, 1]),
            "r_not_funny": float(np.corrcoef(p[~Z], X[~Z])[0, 1]), "step_at_label": step_at_label(X, Z, p), "sd": float(p.std(ddof=1))}


def one_world(reliability, steepness, midpoint):
    """Simulate true funniness, the observed rating and the funny label for all images."""
    true = mu + np.sqrt(reliability) * (rng.permutation(X) - mu)
    seen = true + rng.normal(0, sd_x * np.sqrt(1 - reliability), n)
    votes = rng.binomial(VOTERS, 1 / (1 + np.exp(-steepness * (true - midpoint)))) / VOTERS
    return true, seen, votes >= 0.5, votes


def calibrate(reliability):
    """Choose the vote curve so the label relates to the observed rating as in the real data."""
    best = None
    for steepness in (0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.3, 1.7, 2.2, 3.0):
        for midpoint in mu + np.array([-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3]):
            got = np.array([[np.corrcoef(s, z)[0, 1], z.mean()] for _, s, z, _ in (one_world(reliability, steepness, midpoint) for _ in range(60))]).mean(0)
            miss = abs(got[0] - label_rating_corr) + abs(got[1] - Z.mean())
            if best is None or miss < best[0]:
                best = (miss, steepness, float(midpoint))
    return best[1], best[2]


runs = {name: observed(p) for name, p in D["ratings"].items()}
out = {"observed": {"label_rating_correlation": round(label_rating_corr, 3), "share_funny": round(float(Z.mean()), 3),
                    "sd_of_ratings": {"all": round(float(sd_x), 3), "funny": round(float(X[Z].std(ddof=1)), 3), "not_funny": round(float(X[~Z].std(ddof=1)), 3)},
                    "runs": {k: {a: round(b, 3) for a, b in v.items()} for k, v in runs.items()}},
       "simulations": {}}

for person_sd in (2.0, 2.5, 3.0):
    reliability = 1 - (person_sd ** 2 / RATERS) / sd_x ** 2
    steepness, midpoint = calibrate(reliability)
    draws = {name: [] for name in runs}
    world = []
    for _ in range(REPS):
        true, seen, label, votes = one_world(reliability, steepness, midpoint)
        world.append([np.corrcoef(seen, label)[0, 1], label.mean(), seen[label].std(ddof=1), seen[~label].std(ddof=1), votes[label].mean(), votes[~label].mean()])
        for name, o in runs.items():
            if o["r_all"] ** 2 >= reliability:
                continue                      # this run tracks the observed ratings too well to be possible at this noise level
            slope = o["r_all"] * o["sd"] / (reliability * sd_x)
            rater = slope * (true - mu) + rng.normal(0, o["sd"] * np.sqrt(1 - o["r_all"] ** 2 / reliability), n)
            draws[name].append([np.corrcoef(seen, rater)[0, 1], np.corrcoef(seen[label], rater[label])[0, 1], np.corrcoef(seen[~label], rater[~label])[0, 1], step_at_label(seen, label, rater)])
    w = np.array(world).mean(0)
    block = {"sd_of_one_persons_rating": person_sd, "noise_sd_of_the_mean_rating": round(person_sd / np.sqrt(RATERS), 2), "reliability_of_the_mean_rating": round(float(reliability), 2),
             "vote_curve": {"steepness": steepness, "midpoint": round(midpoint, 2)},
             "simulated_world": {"label_rating_correlation": round(float(w[0]), 3), "share_funny": round(float(w[1]), 3), "sd_of_ratings_funny": round(float(w[2]), 2), "sd_of_ratings_not_funny": round(float(w[3]), 2),
                                 "mean_vote_among_funny": round(float(w[4]), 2), "mean_vote_among_not_funny": round(float(w[5]), 2)},
             "straight_line_rater": {}}
    print(f"\none person's rating SD {person_sd}: reliability of the mean {reliability:.2f}; simulated SD of ratings among funny {w[2]:.2f} (real 1.38), not funny {w[3]:.2f} (real 1.69)")
    for name, d in draws.items():
        if not d:
            continue
        d = np.array(d)
        o = runs[name]
        summary = {}
        for j, key in enumerate(["r_all", "r_funny", "r_not_funny", "step_at_label"]):
            lo, hi = np.percentile(d[:, j], [2.5, 97.5])
            summary[key] = {"real_run": round(o[key], 3), "simulated_mean": round(float(d[:, j].mean()), 3), "simulated_95_range": [round(float(lo), 3), round(float(hi), 3)],
                            "real_run_inside_range": bool(lo <= o[key] <= hi)}
        block["straight_line_rater"][name] = summary
        print(f"  {name:34s} r among funny: real {o['r_funny']:.3f}, straight-line rater {summary['r_funny']['simulated_mean']:.3f} {summary['r_funny']['simulated_95_range']}"
              f" | among not funny: real {o['r_not_funny']:.3f}, sim {summary['r_not_funny']['simulated_mean']:.3f} {summary['r_not_funny']['simulated_95_range']}"
              f" | step: real {o['step_at_label']:+.2f}, sim {summary['step_at_label']['simulated_mean']:+.2f} {summary['step_at_label']['simulated_95_range']}", flush=True)
    out["simulations"][f"one person's rating SD {person_sd}"] = block

(OUT / "straight_line_rater.json").write_text(json.dumps(out, indent=2))
print("\nsaved", OUT / "straight_line_rater.json")
