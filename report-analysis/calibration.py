"""Ranking the images versus using the 1 to 10 scale, for every run.

The question: how much of each run's error comes from putting the images in the wrong order
(ranking), and how much from using the 1 to 10 scale differently from people (mean and spread)?

For the six runs that have a rating for every one of the 706 test images, this script:

  1. Splits the mean squared error (MSE) into three parts that add up exactly:
        bias^2  = (mean of the run's ratings - mean of people's ratings)^2
        scale   = (SD of the run's ratings - SD of people's ratings)^2
        ranking = 2 x SD of the run's ratings x SD of people's ratings x (1 - r)
     SD is the population standard deviation (divide by n) and r is the Pearson correlation.
     The same MSE is also split a second way, which says what a straight-line rescaling can fix:
        MSE = SD_people^2 x (1 - r^2)      what no straight line can remove
            + (SD_run - r x SD_people)^2   the run's spread is not the one that minimizes error
            + bias^2
  2. Rescales each run's ratings with a straight line (new rating = a + b x rating):
        (a) a and b fitted on all 706 test images. The RMSE left is SD_people x sqrt(1 - r^2).
        (b) cross-validated: the 405 scenes are dealt into 10 folds; a and b are fitted on nine
            folds and applied to the tenth. Still fitted on test ratings, so it describes how well
            a run ranks the images. It is not a result one could have deployed.
        (c) a and b fitted on validation images only, for the runs that have validation ratings
            (CLIP and SigLIP 2). The frontier runs rated test images only.
     A check: a monotone curve (isotonic regression) in place of the straight line in (b).
  3. Compares every pair of runs on Pearson r, RMSE and MAE (15 pairs x 3 measures = 45
     comparisons) with paired bootstrap intervals, bootstrap p-values and Holm-corrected p-values.
  4. Tabulates each run's error by people's rating, in the bins [1,2), [2,3), ..., [7,8), [8,10].
  5. Asks whether the SigLIP 2 ridge prediction adds anything to a frontier model's rating:
     a cross-validated straight-line combination of the two, against the rescaled frontier run alone.
  Extra: what can be worked out for Dan's API runs of Terra and Sol from the summary numbers he
  reported.

Opus 5.5 is the Dec 14 run that was asked the same way as the GPT models (one instruction, one image,
one number; all-models/run_claude_via_cli.py). The earlier Opus run with 24 rated examples, its
practice round on 240 validation images and its validation-fitted line are no longer used here
(see claude-ratings/README.md).

Intervals: 10,000 bootstrap resamples of scenes (the same resamples as paper_numbers.py). A scene
is an original image together with its edited copy; an unpaired image is its own scene. Every run
is scored on the same resample, so differences between runs are paired. Intervals are the 2.5th
and 97.5th percentiles. Inside each resample the straight lines of steps 2(a), 2(b) and 5 are
fitted again; a scene and all its repeats always stay in the same fold.

A resample is stored as a count per image (how many times the image was drawn), and every number
is computed as a weighted mean with those counts. That gives the same value as computing it on
the list of drawn images, and it is checked below.

Run from anywhere (about 10 seconds):
  humor-interim/.venv/bin/python humor-interim/report-analysis/calibration.py
Writes report-analysis/out/calibration.json, calibration_mse_parts.pdf/.png and
calibration_rescaled_rmse.pdf/.png.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import norm
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import BLACK, COLOR, GRAY, OUT, ROOT, SHORT, interval, load, scene_bootstrap
from common import RUNS as RUN_FILES

N_BOOT = 10000        # scene resamples
FOLDS = 10            # folds for the cross-validated straight lines
FOLD_SEED = 240       # fixes which scene goes to which fold
SPLITS_TRIED = 200    # other ways of dealing the scenes into folds, to see how much the split matters
SIGLIP, CLAUDE = "SigLIP 2 + ridge", "Claude Opus 5.5"
BASELINE = "Training-mean baseline"

D = load()
y, scene, members = D["people"], D["scene"], D["members"]
n = len(y)
NAMES = list(D["ratings"])                                   # CLIP, SigLIP 2, Terra (none), Terra (medium), Sol, Opus 5.5
FRONTIER = [name for name in NAMES if RUN_FILES[name][2] == "frontier"]
checks = {}


# ---------------- the resamples, as counts per image ----------------
W = np.zeros((N_BOOT, n))
for b, drawn in enumerate(scene_bootstrap(members, N_BOOT)):          # seed 240, as in paper_numbers.py
    W[b] = np.bincount(drawn, minlength=n)
ONE = np.ones((1, n))                                                 # the test set itself: every image once


def measures(pred, w, target=None):
    """Means, population SDs, Pearson r, MSE, RMSE, MAE and mean error: one value per row of w.

    pred holds one rating per image (or one set of ratings per row of w); w holds how many times
    each image counts; target is people's rating (the test set's unless another is given).
    """
    t = y if target is None else target
    total = w.sum(1)
    avg = lambda v: (w * v).sum(1) / total
    mean_p, mean_y = avg(pred), avg(t)
    sd_p, sd_y = np.sqrt(np.maximum(avg(pred * pred) - mean_p ** 2, 0)), np.sqrt(avg(t * t) - mean_y ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (avg(pred * t) - mean_p * mean_y) / (sd_p * sd_y)
    e = pred - t
    return {"mean_p": mean_p, "mean_y": mean_y, "sd_p": sd_p, "sd_y": sd_y, "r": r,
            "mse": avg(e * e), "rmse": np.sqrt(avg(e * e)), "mae": avg(np.abs(e)), "mean_error": avg(e)}


def point_of(pred, target=None):
    """The measures on the images themselves, every image counted once (single values)."""
    return {k: v[0] for k, v in measures(pred, np.ones((1, len(pred))), target).items()}


def both(pred, w=W, target=None):
    """The measures on the images themselves and on every resample (one value per resample)."""
    return point_of(pred, target), measures(pred, w, target)


def ci(draws):
    return [v + 0.0 for v in interval(draws)]                 # adding 0.0 turns a rounded "-0.0" into "0.0"


def vi(value, draws):
    return {"value": round(float(value), 3) + 0.0, "interval": ci(draws)}


def boot_p(draws):
    """Two-sided bootstrap p-value: twice the smaller share of resampled differences on one side of zero."""
    draws = np.asarray(draws)
    return float(min(1.0, 2 * min((np.sum(draws <= 0) + 1) / (len(draws) + 1), (np.sum(draws >= 0) + 1) / (len(draws) + 1))))


def holm(p):
    """Holm's step-down correction. Returns adjusted p-values in the order given."""
    p = np.asarray(p, float)
    adjusted, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p, kind="stable")):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def difference(value, draws):
    """A difference with its paired bootstrap interval and p-values.

    borderline: an end of the interval is within 0.005 of zero, so whether the interval excludes
    zero could change with other resamples.
    """
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"value": round(float(value), 3) + 0.0, "interval": ci(draws), "interval_excludes_zero": bool(lo > 0 or hi < 0),
            "borderline": bool(min(abs(lo), abs(hi)) < 0.005), "bootstrap_p": round(boot_p(draws), 4),
            "normal_approximation_p": float(f"{2 * norm.sf(abs(value) / np.std(draws, ddof=1)):.2e}")}


# ---------------- checks that the rows line up ----------------
opus_file = pd.read_csv(RUN_FILES[CLAUDE][0])
checks["opus_file_is_in_test_row_order_with_peoples_ratings"] = bool(
    (opus_file["index"].to_numpy() == np.arange(n)).all() and np.allclose(opus_file.human_rating.to_numpy(float), y, atol=1e-3))
# The scenes built from the authors' pair map (mod2org.csv) are the same as the ones common.py builds from test_pairs.csv.
to_original = dict(pd.read_csv(ROOT / "pairs/sources/mod2org.csv", header=None).values)
other = pd.factorize(D["rows"].filename.map(lambda name: to_original.get(name, name)))[0]
groups = lambda ids: sorted(tuple(np.where(ids == k)[0]) for k in np.unique(ids))
checks["scenes_match_the_authors_pair_map"] = bool(groups(other) == groups(scene))
checks["scenes"] = int(len(members))
checks["scenes_with_two_images"] = int(sum(len(m) == 2 for m in members))

# The weighted formulas give the same numbers as scoring the list of drawn images.
gap = 0.0
for b, drawn in enumerate(scene_bootstrap(members, 25)):
    for name in NAMES:
        p = D["ratings"][name]
        m = measures(p, W[b:b + 1])
        direct = [np.corrcoef(p[drawn], y[drawn])[0, 1], np.sqrt(np.mean((p[drawn] - y[drawn]) ** 2)), np.mean(np.abs(p[drawn] - y[drawn])), p[drawn].std()]
        gap = max(gap, float(np.max(np.abs(np.array([m["r"][0], m["rmse"][0], m["mae"][0], m["sd_p"][0]]) - direct))))
checks["weighted_formulas_vs_scoring_the_drawn_images_largest_gap"] = gap
assert gap < 1e-9

# ---------------- every run as given ----------------
RAW = {name: both(D["ratings"][name]) for name in NAMES}
sd_people, mean_people = RAW[NAMES[0]][0]["sd_y"], RAW[NAMES[0]][0]["mean_y"]
out = {
    "what_this_is": "Ranking versus use of the 1 to 10 scale for the six runs on the 706 HumorDB test images. Written by calibration.py.",
    "how_intervals_were_made": f"{N_BOOT} bootstrap resamples of scenes (an original and its edited copy stay together), seed 240, the same resamples for every run; "
                               "percentile 95% intervals. Straight lines fitted on test images are refitted inside every resample.",
    "people": {"images": n, "scenes": len(members), "mean": round(float(mean_people), 4), "sd_population": round(float(sd_people), 4),
               "sd_sample": round(float(y.std(ddof=1)), 4)},
}

# The intervals here should equal those of paper_numbers.py, which scores the drawn images directly.
paper_file = OUT / "paper_numbers.json"
if paper_file.exists():
    paper = json.loads(paper_file.read_text())["runs"]
    worst = 0.0
    for name in NAMES:
        for mine, theirs in [("r", "pearson_r"), ("rmse", "rmse"), ("mae", "mae"), ("mean_error", "mean_error")]:
            got = vi(RAW[name][0][mine], RAW[name][1][mine])
            worst = max(worst, abs(got["value"] - paper[name][theirs]["value"]), *np.abs(np.array(got["interval"]) - paper[name][theirs]["interval"]))
    checks["largest_gap_to_paper_numbers_json_values_and_intervals"] = round(float(worst), 4)
    assert worst < 0.0015, "the resamples here are not the ones paper_numbers.py used"

# ---------------- 1. the three parts of the mean squared error ----------------
train_y = np.load(ROOT / "daniel-repo/outputs/features/siglip2_train.npz")["y"]
train_mean = float(train_y.mean())
assert len(train_y) == 2136
BASE = both(np.full(n, train_mean))
PART_KEYS = ("bias2", "scale", "ranking", "not_removable_by_a_straight_line", "wrong_spread_for_this_r")


def parts(m, constant=False):
    """The three parts, and the second split, from the measures m (single values or arrays)."""
    sd_p = 0.0 if constant else m["sd_p"]                   # the same rating for every image: SD exactly zero,
    r = 0.0 if constant else m["r"]                         # no correlation to speak of, and so a ranking part of zero
    bias2 = (m["mean_p"] - m["mean_y"]) ** 2
    scale = (sd_p - m["sd_y"]) ** 2
    ranking = 2 * sd_p * m["sd_y"] * (1 - r)
    return {"bias2": bias2, "scale": scale, "ranking": ranking,
            "not_removable_by_a_straight_line": m["sd_y"] ** 2 * (1 - r ** 2), "wrong_spread_for_this_r": (sd_p - r * m["sd_y"]) ** 2}


def parts_entry(point, boot, constant=False):
    """One run's row: MSE, the parts, each part's share of the MSE, all with intervals. Also returns the largest gaps in the two identities."""
    pp, pb = parts(point, constant), parts(boot, constant)
    entry = {"mse": vi(point["mse"], boot["mse"]), "rmse": vi(point["rmse"], boot["rmse"]),
             "mean_of_ratings": round(float(point["mean_p"]), 3), "sd_of_ratings_population": 0.0 if constant else round(float(point["sd_p"]), 3),
             "pearson_r": None if constant else round(float(point["r"]), 3)}
    for key in PART_KEYS:
        entry[key] = vi(pp[key], pb[key])
        entry[key]["share_of_mse"] = vi(pp[key] / point["mse"], pb[key] / boot["mse"])
    entry["spread_that_would_minimize_error_r_times_sd_people"] = None if constant else round(float(point["r"] * point["sd_y"]), 3)
    # What the MSE would be with the same r but people's own mean and spread: 2 x SD_people^2 x (1 - r).
    entry["mse_if_the_run_had_peoples_mean_and_spread"] = None if constant else vi(2 * point["sd_y"] ** 2 * (1 - point["r"]), 2 * boot["sd_y"] ** 2 * (1 - boot["r"]))
    first = max(abs(point["mse"] - (pp["bias2"] + pp["scale"] + pp["ranking"])), float(np.max(np.abs(boot["mse"] - (pb["bias2"] + pb["scale"] + pb["ranking"])))))
    second = abs(point["mse"] - (pp["not_removable_by_a_straight_line"] + pp["wrong_spread_for_this_r"] + pp["bias2"]))
    return entry, first, second


out["mse_parts"] = {"formula": "MSE = bias^2 + scale + ranking; bias^2 = (mean_run - mean_people)^2, scale = (SD_run - SD_people)^2, "
                               "ranking = 2 SD_run SD_people (1 - r); population SDs",
                    "second_split": "MSE = SD_people^2 (1 - r^2) + (SD_run - r SD_people)^2 + bias^2; the first part is what no straight-line rescaling can remove",
                    "units": "squared rating points", "runs": {}}
identity_gap, second_gap = 0.0, 0.0
for name in NAMES + [BASELINE]:
    point, boot = BASE if name == BASELINE else RAW[name]
    out["mse_parts"]["runs"][name], first, second = parts_entry(point, boot, name == BASELINE)
    identity_gap, second_gap = max(identity_gap, first), max(second_gap, second)
checks["mse_minus_sum_of_three_parts_largest_gap_test_set_and_all_resamples"] = identity_gap
checks["mse_minus_sum_of_second_split_largest_gap"] = second_gap
assert identity_gap < 1e-9 and second_gap < 1e-9
out["training_mean"] = round(train_mean, 4)


# ---------------- 2. straight-line rescaling ----------------
def deal_folds(seed):
    """Deal the scenes into FOLDS folds at random; returns the fold of every image."""
    order = np.random.default_rng(seed).permutation(len(members))
    fold_of_scene = np.empty(len(members), int)
    fold_of_scene[order] = np.arange(len(members)) % FOLDS
    return fold_of_scene[scene]


def design(*columns):
    return np.column_stack([np.ones(n), *columns])


def fold_sums(X, fold, w):
    """Weighted sums that least squares needs, per fold: X'X (flattened) and X'y."""
    k = X.shape[1]
    XX, Xy = (X[:, :, None] * X[:, None, :]).reshape(n, k * k), X * y[:, None]
    G, c = np.empty((len(w), FOLDS, k * k)), np.empty((len(w), FOLDS, k))
    for f in range(FOLDS):
        inside = fold == f
        G[:, f], c[:, f] = w[:, inside] @ XX[inside], w[:, inside] @ Xy[inside]
    return G, c


def held_out(X, fold, w):
    """Least-squares fit on nine folds, applied to the tenth, for every row of w. Returns ratings (rows of w x 706)."""
    k = X.shape[1]
    G, c = fold_sums(X, fold, w)
    G, c = G.sum(1, keepdims=True) - G, c.sum(1, keepdims=True) - c                    # sums over the other nine folds
    coef = np.linalg.solve(G.reshape(len(w), FOLDS, k, k), c[..., None])[..., 0]        # one fit per resample and fold
    pred = np.empty((len(w), n))
    for f in range(FOLDS):
        inside = fold == f
        pred[:, inside] = coef[:, f] @ X[inside].T
    return pred


def fitted_on_all(X, w):
    """Least-squares coefficients fitted on all (resampled) test images, for every row of w."""
    k = X.shape[1]
    G, c = fold_sums(X, np.zeros(n, int), w)                                            # everything in fold 0
    return np.linalg.solve(G[:, 0].reshape(len(w), k, k), c[:, 0][..., None])[..., 0]


def held_out_curve(p, fold):
    """A monotone curve (isotonic regression) fitted on nine folds and applied to the tenth."""
    pred = np.empty(n)
    for f in range(FOLDS):
        inside = fold == f
        pred[inside] = IsotonicRegression(out_of_bounds="clip").fit(p[~inside], y[~inside]).predict(p[inside])
    return pred


FOLD = deal_folds(FOLD_SEED)
checks["images_per_fold"] = np.bincount(FOLD, minlength=FOLDS).tolist()
checks["scenes_per_fold"] = [int(len(np.unique(scene[FOLD == f]))) for f in range(FOLDS)]
assert all(len(np.unique(FOLD[m])) == 1 for m in members)                               # no scene is split between folds

# The fast cross-validation gives the same numbers as fitting the lines one resample at a time.
gap = 0.0
for b, drawn in enumerate(scene_bootstrap(members, 5)):
    for name in (SIGLIP, CLAUDE):
        p = D["ratings"][name]
        fast = measures(held_out(design(p), FOLD, W[b:b + 1]), W[b:b + 1])["rmse"][0]
        slow = np.empty(len(drawn))
        for f in range(FOLDS):
            test, train = FOLD[drawn] == f, FOLD[drawn] != f
            slope, intercept = np.polyfit(p[drawn][train], y[drawn][train], 1)
            slow[test] = intercept + slope * p[drawn][test]
        gap = max(gap, abs(fast - np.sqrt(np.mean((slow - y[drawn]) ** 2))))
checks["fast_cross_validation_vs_one_resample_at_a_time_largest_gap_in_rmse"] = float(gap)
assert gap < 1e-9

BINS = [(k, k + 1) for k in range(1, 8)] + [(8, 10)]
BIN_LABELS = [f"[{lo},{hi})" for lo, hi in BINS[:-1]] + ["[8,10]"]
IN_BIN = [(y >= lo) & ((y < hi) if hi < 10 else (y <= hi)) for lo, hi in BINS]
assert sum(int(m.sum()) for m in IN_BIN) == n


def by_bin(pred_point, pred_boot):
    """Mean absolute error, mean error (rating minus people) and how many images are rated above people's rating, in each bin of people's rating."""
    rows = []
    for inside in IN_BIN:
        w = W[:, inside]
        e_boot = (pred_boot[:, inside] if pred_boot.ndim == 2 else pred_boot[inside]) - y[inside]
        with np.errstate(divide="ignore", invalid="ignore"):
            mae_b, err_b = (w * np.abs(e_boot)).sum(1) / w.sum(1), (w * e_boot).sum(1) / w.sum(1)
        e = pred_point[inside] - y[inside]
        rows.append({"mae": round(float(np.abs(e).mean()), 3), "mae_interval": [round(float(v), 3) + 0.0 for v in np.nanpercentile(mae_b, [2.5, 97.5])],
                     "mean_error": round(float(e.mean()), 3) + 0.0, "mean_error_interval": [round(float(v), 3) + 0.0 for v in np.nanpercentile(err_b, [2.5, 97.5])],
                     "mean_rating_given": round(float(pred_point[inside].mean()), 3), "images_rated_above_people": int((e > 0).sum())})
    return rows


CV, CV_BINS = {}, {}
out["rescaling"] = {"what": "new rating = a + b x rating. in_sample: a, b fitted on all 706 test images. cross_validated: fitted on nine folds of scenes, applied to the tenth "
                            f"({FOLDS} folds, fold seed {FOLD_SEED}); refitted inside every bootstrap resample. Both use test ratings, so they describe ranking and are not deployable results. "
                            "monotone_curve_cross_validated: isotonic regression in place of the straight line, same folds; its interval resamples scenes with the fitted line and curve held fixed.",
                    "runs": {}}
formula_gap = 0.0
split_seeds = [1000 + k for k in range(SPLITS_TRIED)]
split_folds = [deal_folds(seed) for seed in split_seeds]
for name in NAMES:
    p = D["ratings"][name]
    point, boot = RAW[name]
    X = design(p)
    intercept, slope = fitted_on_all(X, ONE)[0]
    line_boot = fitted_on_all(X, W)
    in_point, in_boot = point_of(intercept + slope * p), measures(line_boot[:, [0]] + line_boot[:, [1]] * p, W)
    formula = sd_people * np.sqrt(1 - point["r"] ** 2)
    formula_gap = max(formula_gap, abs(in_point["rmse"] - formula), float(np.max(np.abs(in_boot["rmse"] - boot["sd_y"] * np.sqrt(1 - boot["r"] ** 2)))))
    cv_point_pred, cv_boot_pred = held_out(X, FOLD, ONE)[0], held_out(X, FOLD, W)
    cv_point, cv_boot = point_of(cv_point_pred), measures(cv_boot_pred, W)
    CV[name] = (cv_point, cv_boot)
    CV_BINS[name] = by_bin(cv_point_pred, cv_boot_pred)
    line_splits = np.array([measures(held_out(X, fold, ONE), ONE)["rmse"][0] for fold in split_folds])
    curve_point, curve_boot = both(held_out_curve(p, FOLD))
    line_fixed = measures(cv_point_pred, W)                                               # the fitted lines held fixed, for a like-for-like interval with the curve
    curve_splits = np.array([measures(held_out_curve(p, fold), ONE)["rmse"][0] for fold in split_folds])
    out["rescaling"]["runs"][name] = {
        "as_given": {"rmse": vi(point["rmse"], boot["rmse"]), "mae": vi(point["mae"], boot["mae"]), "pearson_r": vi(point["r"], boot["r"])},
        "in_sample": {"slope_b": vi(slope, line_boot[:, 1]), "intercept_a": vi(intercept, line_boot[:, 0]),
                      "rmse": vi(in_point["rmse"], in_boot["rmse"]), "mae": vi(in_point["mae"], in_boot["mae"]),
                      "rmse_from_formula_sd_people_sqrt_1_minus_r2": round(float(formula), 4), "rmse_minus_formula": float(in_point["rmse"] - formula)},
        "cross_validated": {"rmse": vi(cv_point["rmse"], cv_boot["rmse"]), "mae": vi(cv_point["mae"], cv_boot["mae"]), "pearson_r": vi(cv_point["r"], cv_boot["r"]),
                            "sd_of_rescaled_ratings": round(float(cv_point["sd_p"]), 3),
                            f"rmse_over_{SPLITS_TRIED}_other_fold_splits": {"lowest": round(float(line_splits.min()), 4), "mean": round(float(line_splits.mean()), 4), "highest": round(float(line_splits.max()), 4)}},
        "change_cross_validated_minus_as_given": {"rmse": difference(cv_point["rmse"] - point["rmse"], cv_boot["rmse"] - boot["rmse"]),
                                                  "mae": difference(cv_point["mae"] - point["mae"], cv_boot["mae"] - boot["mae"])},
        "monotone_curve_cross_validated": {"rmse": round(float(curve_point["rmse"]), 3), "mae": round(float(curve_point["mae"]), 3),
                                           "rmse_minus_straight_line": difference(curve_point["rmse"] - cv_point["rmse"], curve_boot["rmse"] - line_fixed["rmse"]),
                                           f"rmse_minus_straight_line_mean_over_{SPLITS_TRIED}_other_fold_splits": round(float((curve_splits - line_splits).mean()), 4)},
    }
checks["in_sample_rescaled_rmse_minus_sd_people_sqrt_1_minus_r2_largest_gap_test_set_and_all_resamples"] = formula_gap
assert formula_gap < 1e-9

# (c) the line fitted on validation images only: possible for the runs that have validation ratings.
ridge_validation = {}
for name, folder, prefix in [("CLIP + ridge", ROOT / "all-models/features", "clip"), (SIGLIP, ROOT / "daniel-repo/outputs/features", "siglip2")]:
    feats = {s: np.load(folder / f"{prefix}_{s}.npz") for s in ("train", "validation", "test")}
    model = make_pipeline(StandardScaler(), Ridge(alpha=1e4)).fit(feats["train"]["X"], feats["train"]["y"])      # the readout of the main results
    refit_gap = float(np.max(np.abs(model.predict(feats["test"]["X"]) - D["ratings"][name])))
    checks[f"{name}: refitted readout vs its saved test ratings, largest gap"] = refit_gap
    assert refit_gap < 1e-3 and np.allclose(feats["test"]["y"], y, atol=1e-3) and (feats["validation"]["index"] == np.arange(len(feats["validation"]["y"]))).all()
    ridge_validation[name] = (model.predict(feats["validation"]["X"]).astype(float), feats["validation"]["y"].astype(float))     # float32 features give float32 ratings

out["rescaling"]["line_fitted_on_validation_images"] = {
    "what": "a and b fitted on validation images and applied unchanged to the test ratings, so no test rating is used. Intervals resample test scenes with the line held fixed.",
    "runs": {}}
fitted_from = {"CLIP + ridge": ridge_validation["CLIP + ridge"], SIGLIP: ridge_validation[SIGLIP]}
VAL = {}
for name in NAMES:
    if name not in fitted_from:
        out["rescaling"]["line_fitted_on_validation_images"]["runs"][name] = "UNKNOWN: this run has no ratings of validation images. Rating validation images with the same prompt would settle it."
        continue
    val_pred, val_y = fitted_from[name]
    slope, intercept = np.polyfit(val_pred, val_y, 1)
    VAL[name] = both(intercept + slope * D["ratings"][name])
    point, boot = VAL[name]
    out["rescaling"]["line_fitted_on_validation_images"]["runs"][name] = {
        "validation_images_used": int(len(val_y)), "slope_b": round(float(slope), 3), "intercept_a": round(float(intercept), 3),
        "rmse": vi(point["rmse"], boot["rmse"]), "mae": vi(point["mae"], boot["mae"]), "pearson_r": round(float(point["r"]), 3),
        "change_from_as_given": {"rmse": difference(point["rmse"] - RAW[name][0]["rmse"], boot["rmse"] - RAW[name][1]["rmse"]),
                                 "mae": difference(point["mae"] - RAW[name][0]["mae"], boot["mae"] - RAW[name][1]["mae"])}}
# The two runs that can be rescaled without test ratings, compared with each other after that rescaling.
out["rescaling"]["line_fitted_on_validation_images"]["differences_after_the_validation_line"] = {
    f"{a} minus {b_}": {m: difference(VAL[a][0][m] - VAL[b_][0][m], VAL[a][1][m] - VAL[b_][1][m]) for m in ("rmse", "mae")}
    for a, b_ in [(SIGLIP, "CLIP + ridge")]}

# ---------------- 3. every pair of runs ----------------
MEASURES = [("pearson_r", "r"), ("rmse", "rmse"), ("mae", "mae")]
PAIRS = [(later, earlier) for i, earlier in enumerate(NAMES) for later in NAMES[i + 1:]]          # 15 pairs: the run lower in the table minus the run above it


def add_holm(family, label):
    """Add Holm-corrected p-values to a family of differences, from both kinds of p-value."""
    for p_key, tag in [("bootstrap_p", ""), ("normal_approximation_p", "_normal_approximation")]:
        for d, adjusted in zip(family, holm([d[p_key] for d in family])):
            d[f"{label}{tag}"] = round(float(adjusted), 4)


def flipped(d):
    """The same comparison the other way round (second run minus first)."""
    return {**d, "value": -d["value"] + 0.0, "interval": [-d["interval"][1] + 0.0, -d["interval"][0] + 0.0]}


pairs_out = {f"{a} minus {b_}": {key: difference(RAW[a][0][m] - RAW[b_][0][m], RAW[a][1][m] - RAW[b_][1][m]) for key, m in MEASURES} for a, b_ in PAIRS}
add_holm([d[key] for d in pairs_out.values() for key, _ in MEASURES], "holm_p_45")
for key, _ in MEASURES:
    add_holm([d[key] for d in pairs_out.values()], "holm_p_15")
matrix = {key: {a: {b_: None if a == b_ else (pairs_out[f"{a} minus {b_}"][key] if (a, b_) in PAIRS else flipped(pairs_out[f"{b_} minus {a}"][key]))
                    for b_ in NAMES} for a in NAMES} for key, _ in MEASURES}
count = lambda test: {key: int(sum(test(d[key]) for d in pairs_out.values())) for key, _ in MEASURES}
listed = lambda test: [f"{pair}: {key}" for pair, d in pairs_out.items() for key, _ in MEASURES if test(d[key])]
rescaled_pairs = {f"{a} minus {b_}": {m: difference(CV[a][0][m] - CV[b_][0][m], CV[a][1][m] - CV[b_][1][m]) for m in ("rmse", "mae")} for a, b_ in PAIRS}
for m in ("rmse", "mae"):
    add_holm([d[m] for d in rescaled_pairs.values()], "holm_p_15")
out["pairwise"] = {
    "what": "difference = first run minus second run, on the same scene resamples. For pearson_r a positive difference means the first run tracks people "
            "more closely; for rmse and mae a negative difference means the first run has the smaller error.",
    "comparisons": len(PAIRS) * len(MEASURES),
    "intervals": "95% percentile intervals, not corrected for the number of comparisons. borderline = an end of the interval is within 0.005 of zero.",
    "p_values": f"bootstrap_p = twice the smaller share of resampled differences on one side of zero (cannot go below 2/{N_BOOT + 1}). "
                "holm_p_15: Holm correction over the 15 pairs of one measure. holm_p_45: over all 45 comparisons. "
                "normal_approximation_p and the Holm values ending in _normal_approximation use difference / bootstrap SD instead.",
    "pairs": pairs_out, "matrix_row_minus_column": matrix,
    "summary": {"intervals_that_exclude_zero": count(lambda d: d["interval_excludes_zero"]),
                "of_those_borderline": listed(lambda d: d["interval_excludes_zero"] and d["borderline"]),
                "holm_p_45_below_0.05": count(lambda d: d["holm_p_45"] < 0.05), "holm_p_15_below_0.05": count(lambda d: d["holm_p_15"] < 0.05),
                "holm_p_45_below_0.05_normal_approximation": count(lambda d: d["holm_p_45_normal_approximation"] < 0.05),
                "holm_p_15_below_0.05_normal_approximation": count(lambda d: d["holm_p_15_normal_approximation"] < 0.05),
                "interval_excludes_zero_but_holm_p_45_is_0.05_or_more": listed(lambda d: d["interval_excludes_zero"] and d["holm_p_45"] >= 0.05),
                "interval_excludes_zero_but_holm_p_15_is_0.05_or_more": listed(lambda d: d["interval_excludes_zero"] and d["holm_p_15"] >= 0.05)},
    "after_cross_validated_rescaling": {"what": "the same 15 pairs on the cross-validated rescaled ratings. Descriptive; not among the 45 comparisons.", "pairs": rescaled_pairs}}

# ---------------- 4. error by people's rating ----------------
out["error_by_peoples_rating"] = {
    "what": "mean absolute error (mae) and mean error (rating given minus people's rating) among the test images whose people's rating falls in each bin. "
            "Intervals resample scenes; a resample in which a bin is empty is left out for that bin.",
    "bins": BIN_LABELS, "images": [int(m.sum()) for m in IN_BIN], "scenes": [int(len(np.unique(scene[m]))) for m in IN_BIN],
    "edited_copies": [int(D["edited"][m].sum()) for m in IN_BIN], "peoples_mean_rating": [round(float(y[m].mean()), 3) for m in IN_BIN],
    "resamples_in_which_the_bin_was_empty": [int(np.sum(W[:, m].sum(1) == 0)) for m in IN_BIN],
    "as_given": {name: by_bin(D["ratings"][name], D["ratings"][name]) for name in NAMES},
    "after_cross_validated_rescaling": CV_BINS}
out["error_by_peoples_rating"]["as_given"][BASELINE] = by_bin(np.full(n, train_mean), np.full(n, train_mean))

# ---------------- 5. does the SigLIP 2 ridge prediction add anything to a frontier model? ----------------
s = D["ratings"][SIGLIP]
out["combining"] = {"what": "new rating = a + b1 x frontier rating + b2 x SigLIP 2 ridge rating, fitted on nine folds of scenes and applied to the tenth (same folds as the rescaling), "
                            "against the cross-validated rescaling of the frontier run alone. Fitted on test ratings, so descriptive.", "runs": {}}
for name in FRONTIER:
    p = D["ratings"][name]
    X = design(p, s)
    pred_point, pred_boot = held_out(X, FOLD, ONE)[0], held_out(X, FOLD, W)
    point, boot = point_of(pred_point), measures(pred_boot, W)
    alone_point, alone_boot = CV[name]
    sig_point, sig_boot = CV[SIGLIP]
    weights, weights_boot = fitted_on_all(X, ONE)[0], fitted_on_all(X, W)
    fit_all = point_of(X @ weights)
    out["combining"]["runs"][name] = {
        "frontier_run_alone_rescaled": {"rmse": vi(alone_point["rmse"], alone_boot["rmse"]), "mae": vi(alone_point["mae"], alone_boot["mae"]), "pearson_r": vi(alone_point["r"], alone_boot["r"])},
        "with_siglip2": {"rmse": vi(point["rmse"], boot["rmse"]), "mae": vi(point["mae"], boot["mae"]), "pearson_r": vi(point["r"], boot["r"])},
        "change_with_siglip2_minus_alone": {"rmse": difference(point["rmse"] - alone_point["rmse"], boot["rmse"] - alone_boot["rmse"]),
                                            "mae": difference(point["mae"] - alone_point["mae"], boot["mae"] - alone_boot["mae"]),
                                            "pearson_r": difference(point["r"] - alone_point["r"], boot["r"] - alone_boot["r"])},
        "change_with_siglip2_minus_siglip2_alone_rescaled": {"rmse": difference(point["rmse"] - sig_point["rmse"], boot["rmse"] - sig_boot["rmse"]),
                                                             "pearson_r": difference(point["r"] - sig_point["r"], boot["r"] - sig_boot["r"])},
        "weights_fitted_on_all_test_images": {"intercept_a": vi(weights[0], weights_boot[:, 0]), "frontier_b1": vi(weights[1], weights_boot[:, 1]),
                                              "siglip2_b2": vi(weights[2], weights_boot[:, 2]), "siglip2_b2_bootstrap_p": round(boot_p(weights_boot[:, 2]), 4),
                                              "rmse_in_sample": round(float(fit_all["rmse"]), 3), "r_in_sample": round(float(fit_all["r"]), 3)},
        "correlation_between_the_two_sets_of_ratings": round(float(np.corrcoef(p, s)[0, 1]), 3)}

# ---------------- extra: Dan's runs through the OpenAI API ----------------
# Their per-image ratings are not on this machine, only the summary numbers he reported (copied in
# final-report/notes/claims_and_dan_numbers.md). Two things can still be worked out from them:
# bias^2 (from the mean error) and the error left after the best straight-line rescaling (from r and
# people's SD). Both are in-sample and have no interval. For Sol he also gave the SD of the ratings,
# so its scale and ranking parts follow too.
DAN_REPORTED = {  # run: (RMSE, r, mean error, SD of its ratings); None where he gave no number
    "GPT-6.1 Terra (no reasoning)": (1.756, 0.601, -0.435, None), "GPT-6.1 Terra (medium reasoning)": (1.797, 0.578, -0.618, None),
    "GPT-6.2 Sol": (1.597, 0.635, -0.332, 1.760), "GPT-6.2 Sol (high reasoning)": (1.592, 0.639, None, None)}
out["dans_api_runs_from_his_reported_numbers"] = {
    "what": "worked out from the RMSE, r, mean error and SD that Dan reported for his API runs, which are rounded to three decimals; in-sample, no intervals. "
            "rerun_on_this_machine is the run of the same model and setting used everywhere else in this file.", "runs": {}}
for name, (rmse_, r_, mean_error_, sd_) in DAN_REPORTED.items():
    entry = {"rmse_reported": rmse_, "pearson_r_reported": r_, "mean_error_reported": mean_error_, "sd_of_ratings_reported": sd_,
             "mse": round(rmse_ ** 2, 3), "rmse_after_best_straight_line": round(float(sd_people * np.sqrt(1 - r_ ** 2)), 3)}
    if mean_error_ is not None:
        entry["bias2"], entry["bias2_share_of_mse"] = round(mean_error_ ** 2, 3), round(mean_error_ ** 2 / rmse_ ** 2, 3)
    if sd_ is not None:
        entry["scale"], entry["ranking"] = round(float((sd_ - sd_people) ** 2), 3), round(float(2 * sd_ * sd_people * (1 - r_)), 3)
        entry["sum_of_the_three_parts"] = round(float(mean_error_ ** 2 + (sd_ - sd_people) ** 2 + 2 * sd_ * sd_people * (1 - r_)), 3)       # equals mse up to rounding of his numbers
    if name in RAW:
        mine = RAW[name][0]
        floor = float(sd_people * np.sqrt(1 - mine["r"] ** 2))
        entry["rerun_on_this_machine"] = {"rmse": round(float(mine["rmse"]), 3), "pearson_r": round(float(mine["r"]), 3), "mean_error": round(float(mine["mean_error"]), 3),
                                          "bias2": round(float(mine["mean_error"] ** 2), 3), "rmse_after_best_straight_line": round(floor, 3),
                                          "rmse_gap_rerun_minus_dans": round(float(mine["rmse"]) - rmse_, 3),
                                          "gap_after_best_straight_line_rerun_minus_dans": round(floor - float(sd_people * np.sqrt(1 - r_ ** 2)), 3)}
    out["dans_api_runs_from_his_reported_numbers"]["runs"][name] = entry
out["checks"] = checks

(OUT / "calibration.json").write_text(json.dumps(out, indent=2))

# ---------------- what the screen shows ----------------
print(f"people: mean {mean_people:.3f}, SD {sd_people:.3f} (population); {n} images, {len(members)} scenes; {N_BOOT} scene resamples\n")
print(f"{'run':34s} {'MSE':>6s} = {'bias^2':>6s} + {'scale':>6s} + {'ranking':>7s} | {'RMSE':>5s}  rescaled: in-sample  cross-validated [95% interval]")
for name in NAMES + [BASELINE]:
    e = out["mse_parts"]["runs"][name]
    line = f"{name:34s} {e['mse']['value']:6.3f} = {e['bias2']['value']:6.3f} + {e['scale']['value']:6.3f} + {e['ranking']['value']:7.3f} | {e['rmse']['value']:5.3f}"
    if name != BASELINE:
        rr = out["rescaling"]["runs"][name]
        line += f"            {rr['in_sample']['rmse']['value']:.3f}      {rr['cross_validated']['rmse']['value']:.3f} {rr['cross_validated']['rmse']['interval']}"
    print(line)
print("\npairwise differences (first minus second); * = 95% interval excludes zero, H = Holm-corrected p below 0.05 over all 45")
for pair, d in pairs_out.items():
    cells = [f"{k} {d[k]['value']:+.3f} {d[k]['interval']}{'*' if d[k]['interval_excludes_zero'] else ' '}{'H' if d[k]['holm_p_45'] < 0.05 else ' '}" for k, _ in MEASURES]
    print(f"  {pair:66s} " + " | ".join(cells))
print("  intervals that exclude zero:", out["pairwise"]["summary"]["intervals_that_exclude_zero"], "| Holm over 45 below 0.05:", out["pairwise"]["summary"]["holm_p_45_below_0.05"])
print("\ncombining with SigLIP 2 (cross-validated): change in RMSE and r against the rescaled frontier run alone")
for name, c in out["combining"]["runs"].items():
    ch = c["change_with_siglip2_minus_alone"]
    print(f"  {name:34s} RMSE {c['frontier_run_alone_rescaled']['rmse']['value']:.3f} -> {c['with_siglip2']['rmse']['value']:.3f} ({ch['rmse']['value']:+.3f} {ch['rmse']['interval']}), "
          f"r {ch['pearson_r']['value']:+.3f} {ch['pearson_r']['interval']}, weight on SigLIP 2 {c['weights_fitted_on_all_test_images']['siglip2_b2']['value']:.2f} {c['weights_fitted_on_all_test_images']['siglip2_b2']['interval']}")

# ---------------- figures ----------------
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "hatch.linewidth": 0.6,
                     "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "text.color": BLACK,
                     "axes.labelcolor": BLACK, "axes.edgecolor": BLACK, "xtick.color": BLACK, "ytick.color": BLACK})
WIDTH = 5.5                                                   # inches: the report's text width
ROWS = [BASELINE] + NAMES                                     # top to bottom
LABEL = {**SHORT, BASELINE: "Training-mean\nbaseline"}
SHADE = {**COLOR, BASELINE: GRAY}
height_of = {name: len(ROWS) - 1 - k for k, name in enumerate(ROWS)}


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})         # no date stamp, so the file is the same on every run
    fig.savefig(OUT / f"{name}.png", dpi=220)
    plt.close(fig)
    print("saved", name)


# Figure (i): the three parts of each run's mean squared error.
fig = plt.figure(figsize=(WIDTH, 3.2))
ax = fig.add_axes([0.175, 0.14, 0.805, 0.635])
for name in ROWS:
    e, k, c = out["mse_parts"]["runs"][name], height_of[name], SHADE[name]
    ranking, scale, bias2 = e["ranking"]["value"], e["scale"]["value"], e["bias2"]["value"]
    ax.barh(k, ranking, height=0.62, color=c, edgecolor=c, linewidth=0.8)
    ax.barh(k, scale, left=ranking, height=0.62, facecolor="white", edgecolor=c, hatch="/////", linewidth=0.8)
    ax.barh(k, bias2, left=ranking + scale, height=0.62, facecolor="white", edgecolor=c, linewidth=0.8)
    lo, hi = e["mse"]["interval"]
    ax.errorbar(e["mse"]["value"], k, xerr=[[e["mse"]["value"] - lo], [hi - e["mse"]["value"]]], color=BLACK, linewidth=0.9, capsize=2.2, capthick=0.9, zorder=4)
    if name != BASELINE:
        left = out["rescaling"]["runs"][name]["cross_validated"]["rmse"]["value"] ** 2
        ax.plot([left, left], [k - 0.42, k + 0.42], color=BLACK, linewidth=1.6, solid_capstyle="butt", zorder=5)
ax.set_yticks([height_of[name] for name in ROWS]); ax.set_yticklabels([LABEL[name] for name in ROWS])
ax.set_ylim(-0.6, len(ROWS) - 0.4); ax.set_xlim(0, 4.3)
ax.set_xlabel("Mean squared error (squared rating points)")
keys = [Patch(facecolor=BLACK, edgecolor=BLACK, label="ranking"), Patch(facecolor="white", edgecolor=BLACK, hatch="/////", label="scale (spread of the ratings)"),
        Patch(facecolor="white", edgecolor=BLACK, label="bias (mean of the ratings)"),
        Line2D([0], [0], color=BLACK, linewidth=0.9, marker="|", markersize=5, markeredgewidth=0.9, label="95% interval of the total"),
        Line2D([0], [0], color=BLACK, linestyle="none", marker="|", markersize=11, markeredgewidth=1.6, label="error left after a straight-line rescaling")]
fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(0.165, 1.0), ncol=2, fontsize=8, handlelength=1.6, columnspacing=2.0, labelspacing=0.45, borderaxespad=0.3)
save(fig, "calibration_mse_parts")

# Figure (ii): RMSE of the ratings as given, next to the cross-validated rescaled RMSE.
fig = plt.figure(figsize=(WIDTH, 2.9))
ax = fig.add_axes([0.175, 0.155, 0.805, 0.72])
base = out["mse_parts"]["runs"][BASELINE]["rmse"]
ax.axvline(base["value"], color=GRAY, linewidth=0.7, zorder=1)
for name in ROWS:
    k, c = height_of[name], SHADE[name]
    if name == BASELINE:
        ax.plot(base["interval"], [k, k], color=BLACK, linewidth=0.9, zorder=2)
        ax.plot(base["value"], k, "o", color=c, markeredgecolor=c, markersize=5.5, zorder=3)
        continue
    given, rescaled = out["rescaling"]["runs"][name]["as_given"]["rmse"], out["rescaling"]["runs"][name]["cross_validated"]["rmse"]
    ax.plot(given["interval"], [k + 0.17] * 2, color=BLACK, linewidth=0.9, zorder=2)
    ax.plot(given["value"], k + 0.17, "o", color=c, markeredgecolor=c, markersize=5.5, zorder=3)
    ax.plot(rescaled["interval"], [k - 0.17] * 2, color=BLACK, linewidth=0.9, zorder=2)
    ax.plot(rescaled["value"], k - 0.17, "o", markerfacecolor="white", markeredgecolor=c, markeredgewidth=1.4, markersize=5.5, zorder=3)
ax.set_yticks([height_of[name] for name in ROWS]); ax.set_yticklabels([LABEL[name] for name in ROWS])
ax.set_ylim(-0.6, len(ROWS) - 0.4); ax.set_xlim(1.25, 2.05)
ax.set_xlabel("Root mean squared error (rating points)")
keys = [Line2D([0], [0], color=BLACK, linewidth=0.9, marker="o", markerfacecolor=BLACK, markeredgecolor=BLACK, markersize=5.5, label="ratings as given"),
        Line2D([0], [0], color=BLACK, linewidth=0.9, marker="o", markerfacecolor="white", markeredgecolor=BLACK, markeredgewidth=1.4, markersize=5.5,
               label="after a straight-line rescaling (cross-validated)")]
fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(0.165, 1.0), ncol=2, fontsize=8, handlelength=2.2, columnspacing=1.6, borderaxespad=0.3)
save(fig, "calibration_rescaled_rmse")
print("saved", OUT / "calibration.json")
