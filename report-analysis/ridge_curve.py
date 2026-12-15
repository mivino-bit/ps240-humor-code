"""How the ridge readout depends on its training images and on its penalty.

The readout is the one in the main results: standardize every feature (scikit-learn's
StandardScaler), then ridge regression (Ridge). The penalty, called alpha, is picked from nine
values (0.001, 0.01, ... 100,000) as the one with the lowest RMSE on the 703 validation images.
The encoders stay frozen. Only this readout is refitted here, on the saved features.

Steps, each run for SigLIP 2 (768 features), CLIP (512) and the two joined side by side (1,280):
  0. Checks: the rows of the feature files line up with the data files and with common.py, and
     the script reproduces the known test results (SigLIP 2: MAE 1.331, RMSE 1.633, r 0.528;
     CLIP: 1.355, 1.659, 0.507) and the saved per-image ratings.
  1. Learning curve: refit on 25, 50, 100, 200, 400, 800 and 1,600 training images (30 random
     subsets each) and on all 2,136. The penalty is chosen again on the validation images every
     time. A second version chooses it by five-fold cross-validation inside the subset, so that
     no validation image is used at all.
  2. Penalty: training, validation and test RMSE at each of the nine values, and how often each
     value would be chosen if the validation set were redrawn.
  3. Resampling the training set: 200 bootstrap resamples of the 2,136 training images (drawn
     with replacement), penalty chosen again each time. This is the readout's stand-in for
     repeated training runs. A second version resamples whole scenes.
  4. Simple alternatives on the same features, each tuned on validation images only: ridge on
     the top principal components, nearest neighbours, and a funny-or-not classifier whose
     probability is turned into a rating by a straight line.
  5. The two encoders joined: the same readout on the 1,280 joined features.

A sensitivity check runs through every step. The nine penalties are a factor of ten apart, and
the best one lies between two of them. So each step is repeated with a finer grid (33 values, a
quarter of a factor-of-ten step apart, over the same range). The finer grid is also chosen on
validation images only. It was added after the main results were known, so the nine-value
results stay the main ones and the finer grid shows how much they depend on the grid.

Nothing is tuned on the test images. Where a test number is shown for several settings (step 2)
it is for description, and the reported model is always the one chosen on validation.
Intervals over test images resample scenes (an original and its edited copy stay together).

Run from anywhere (about four minutes on a laptop):
  humor-interim/.venv/bin/python humor-interim/report-analysis/ridge_curve.py
Add --figures-only to redraw the figures from the saved JSON without refitting.
Writes report-analysis/out/ridge_curve.json and ridge_curve_learning, ridge_curve_learning_r
and ridge_curve_penalty (each as .pdf and .png).
"""
import json
import platform
import sys
import time
import warnings
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import sklearn
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import BLUE, GRAY, ORANGE, OUT, ROOT, RUNS, SHORT, interval, load, scene_bootstrap

SEED = 240
ALPHAS = [10.0 ** k for k in range(-3, 6)]                             # the nine penalties of the main pipeline
FINE_ALPHAS = [float(10.0 ** k) for k in np.arange(-3, 5.01, 0.25)]    # the finer grid: 33 values over the same range
NINE = np.arange(0, len(FINE_ALPHAS), 4)                               # where the nine main values sit in the finer grid
GRIDS = {"nine_values": NINE, "finer_grid": np.arange(len(FINE_ALPHAS))}
assert [FINE_ALPHAS[i] for i in NINE] == ALPHAS
SIZES = [25, 50, 100, 200, 400, 800, 1600]                             # training-set sizes below the full 2,136
N_SUBSETS = 30                                                         # random subsets per size
N_TRAIN_BOOT = 200                                                     # resamples of the training set
N_TEST_BOOT = 10000                                                    # scene resamples of the test set (as in paper_numbers.py)
N_VAL_BOOT = 2000                                                      # scene resamples of the validation set
FOLDS = 5
PCA_K = [8, 16, 32, 64, 128, 256]
KNN_K = [1, 2, 3, 5, 8, 12, 20, 30, 50, 75, 100, 150, 200, 300]
ENCODERS = ["SigLIP 2", "CLIP"]
BOTH = "SigLIP 2 and CLIP joined"
NAMES = ENCODERS + [BOTH]
FEATURES = {"SigLIP 2": "daniel-repo/outputs/features/siglip2_{}.npz", "CLIP": "all-models/features/clip_{}.npz"}
PARQUET = {"train": ROOT / "data/train.parquet", "validation": ROOT / "data/validation.parquet", "test": ROOT / "pairs/sources/test.parquet"}
RUN_NAME = {"SigLIP 2": "SigLIP 2 + ridge", "CLIP": "CLIP + ridge"}
KNOWN = {"SigLIP 2": {"mae": 1.331, "rmse": 1.633, "r": 0.528}, "CLIP": {"mae": 1.355, "rmse": 1.659, "r": 0.507}}
# HumorDB paper, Table 3, full test set: LLaVA fine-tuned with word descriptors, mean and SD over 5 runs.
PAPER_BEST = {"rmse": 1.68, "sd_over_5_runs": 0.28, "model": "LLaVA fine-tuned with word descriptors", "source": "Jain, Feitosa and Kreiman (2025), Table 3, full test set"}

rmse = lambda p, y: float(np.sqrt(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2)))
mae = lambda p, y: float(np.mean(np.abs(np.asarray(p, float) - np.asarray(y, float))))
rmse_rows = lambda P, y: np.sqrt(((np.asarray(P) - y) ** 2).mean(1))     # one RMSE per row of predictions
r6 = lambda v: round(float(v), 6)
tidy = lambda a: float(f"{a:.6g}")


def pearson(p, y):
    return float(np.corrcoef(p, y)[0, 1]) if np.std(p) > 0 else float("nan")


def scores(p, y):
    return {"rmse": rmse(p, y), "mae": mae(p, y), "r": pearson(p, y)}


def readout(alpha):
    """The main pipeline's readout: standardize, then ridge."""
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def slow_fit_every_alpha(Xtr, ytr, others, alphas=FINE_ALPHAS):
    """The scikit-learn pipeline, fitted once per alpha. Used to check the faster function below."""
    preds = [np.empty((len(alphas), len(X))) for X in others]
    for j, a in enumerate(alphas):
        model = readout(a).fit(Xtr, ytr)
        for k, X in enumerate(others):
            preds[k][j] = model.predict(X)
    return preds


def fit_every_alpha(Xtr, ytr, others, alphas=FINE_ALPHAS):
    """The same readout for every alpha at once, much faster than refitting the pipeline.

    The slow part of a ridge fit is the table of products between features (or between images,
    when there are fewer images than features). That table does not depend on alpha. It is built
    and decomposed once (an eigendecomposition), after which the ridge solution for any alpha is
    a cheap rescaling. The answer is the same as scikit-learn's; step 0 checks this.
    Returns, for each matrix in others, predictions with one row per alpha.
    """
    mean, scale = Xtr.mean(0), Xtr.std(0)
    scale = np.where(scale < 10 * np.finfo(float).eps, 1.0, scale)          # StandardScaler leaves a constant feature unscaled
    Z, y_mean, a = (Xtr - mean) / scale, ytr.mean(), np.asarray(alphas, float)
    n, p = Z.shape
    if p > n:                                                               # fewer images than features: work in the space of images
        lam, U = np.linalg.eigh(Z @ Z.T)
        coef = Z.T @ (U @ ((U.T @ (ytr - y_mean))[:, None] / (lam[:, None] + a[None, :])))
    else:
        lam, V = np.linalg.eigh(Z.T @ Z)
        coef = V @ ((V.T @ (Z.T @ (ytr - y_mean)))[:, None] / (lam[:, None] + a[None, :]))
    return [(((X - mean) / scale) @ coef).T + y_mean for X in others]


def choose(val_rmse, grid):
    """Position in the finer grid of the alpha with the lowest validation RMSE, among the positions in grid.

    If two tie, the smaller alpha wins, as in the main pipeline."""
    return int(grid[np.argmin(np.asarray(val_rmse)[grid])])


def summary(values):
    v = np.asarray(values, float)
    return {"mean": r6(v.mean()), "sd": r6(v.std(ddof=1)), "min": r6(v.min()), "max": r6(v.max())}


def spread(values):
    """Mean, SD and the middle 95% of a set of resampled values."""
    v = np.asarray(values, float)
    lo, hi = np.percentile(v, [2.5, 97.5])
    return {"mean": r6(v.mean()), "sd": r6(v.std(ddof=1)), "middle_95_percent": [r6(lo), r6(hi)]}


def alpha_counts(chosen):
    values, counts = np.unique(np.asarray(chosen, float), return_counts=True)
    return {f"{tidy(a):g}": int(c) for a, c in zip(values, counts)}


def split_table(split, pair_map):
    """Ratings, funny labels, file names and scenes of one split, in the row order of the data file."""
    t = pq.read_table(PARQUET[split], columns=["image", "range_ratings_mean", "binary_rating"])
    names = [row.as_py()["path"] for row in t["image"]]
    y = np.asarray(t["range_ratings_mean"].to_pylist(), float)
    funny = np.asarray(t["binary_rating"].to_pylist()) == 1
    row = {n: i for i, n in enumerate(names)}
    both = pair_map[pair_map.edited.isin(row) & pair_map.original.isin(row)]
    scene = np.arange(len(names))
    scene[both.edited.map(row).to_numpy()] = both.original.map(row).to_numpy()   # an edited copy joins its original's scene
    _, scene = np.unique(scene, return_inverse=True)
    members = [np.where(scene == k)[0] for k in range(scene.max() + 1)]
    return {"names": names, "y": y, "funny": funny, "scene": scene, "members": members, "pairs": int(len(both))}


def compute():
    started = time.time()
    clock = lambda label: print(f"[{time.time() - started:6.1f} s] {label}", flush=True)
    D = load()
    people = D["people"]
    pair_map = pd.read_csv(ROOT / "pairs/sources/mod2org.csv", header=None, names=["edited", "original"])
    S = {s: split_table(s, pair_map) for s in PARQUET}
    ytr, yva, yte = S["train"]["y"], S["validation"]["y"], S["test"]["y"]
    n_train = len(ytr)

    # ------------------------------------------------------------------ 0. checks
    checks = {}
    X = {}
    worst = 0.0
    for enc, pattern in FEATURES.items():
        X[enc] = {}
        for s in PARQUET:
            z = np.load(ROOT / pattern.format(s))
            assert (z["index"] == np.arange(len(S[s]["y"]))).all(), f"{enc} {s}: index is not 0, 1, 2, ..."
            gap = float(np.abs(z["y"].astype(float) - S[s]["y"]).max())
            assert gap < 1e-5, f"{enc} {s}: ratings in the feature file do not match the data file"
            worst = max(worst, gap)
            X[enc][s] = z["X"].astype(np.float64)
    X[BOTH] = {s: np.hstack([X["SigLIP 2"][s], X["CLIP"][s]]) for s in PARQUET}
    checks["feature_rows_match_data_files"] = {"largest_rating_gap": float(f"{worst:.1e}"), "splits": {s: int(len(S[s]["y"])) for s in S},
                                               "features": {k: int(v["train"].shape[1]) for k, v in X.items()}}
    # common.py's rows against the test data file used here
    assert np.allclose(yte, people, atol=1e-6) and (S["test"]["funny"] == D["funny"]).all() and S["test"]["names"] == list(D["rows"].filename)
    same_scenes = all(S["test"]["scene"][o] == S["test"]["scene"][e] for o, e in zip(D["orig"], D["edit"])) and len(S["test"]["members"]) == len(D["members"])
    assert same_scenes
    checks["common_py_rows_match"] = {"test_images": int(len(people)), "ratings_labels_and_file_names_identical": True, "test_scenes": int(len(D["members"]))}
    checks["scenes"] = {s: {"images": int(len(S[s]["y"])), "pairs": S[s]["pairs"], "scenes": int(len(S[s]["members"]))} for s in S}
    checks["funny_label"] = {s: {"funny": int(S[s]["funny"].sum()), "not_funny": int((~S[s]["funny"]).sum()),
                                 "mean_rating_funny": r6(S[s]["y"][S[s]["funny"]].mean()), "mean_rating_not_funny": r6(S[s]["y"][~S[s]["funny"]].mean())} for s in S}

    # the main pipeline exactly as it was run (features and ratings in the number format they were saved in)
    checks["reproduction"] = {}
    for enc, pattern in FEATURES.items():
        z = {s: np.load(ROOT / pattern.format(s)) for s in PARQUET}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                                 # 32-bit fits with almost no penalty warn about precision; those fits are never chosen
            val = [rmse(readout(a).fit(z["train"]["X"], z["train"]["y"]).predict(z["validation"]["X"]), z["validation"]["y"]) for a in ALPHAS]
            best = ALPHAS[int(np.argmin(val))]
            p = readout(best).fit(z["train"]["X"], z["train"]["y"]).predict(z["test"]["X"]).astype(float)
        got = {"mae": round(mae(p, yte), 3), "rmse": round(rmse(p, yte), 3), "r": round(pearson(p, yte), 3)}
        saved_gap = float(np.abs(p - D["ratings"][RUN_NAME[enc]]).max())
        assert got == KNOWN[enc], f"{enc}: got {got}, expected {KNOWN[enc]}"
        assert saved_gap < 1e-4, f"{enc}: per-image ratings differ from the saved file"
        checks["reproduction"][enc] = {"alpha": best, **got, "known": KNOWN[enc], "matches_known": True,
                                       "largest_gap_to_saved_per_image_ratings": float(f"{saved_gap:.1e}")}
    # the faster solver used for all refits below gives the same ratings as the scikit-learn pipeline
    small = np.random.default_rng([SEED, 0]).permutation(n_train)[:100]
    redrawn = np.random.default_rng([SEED, 0]).integers(0, n_train, n_train)
    worst = 0.0
    for name in NAMES:
        for rows in (np.arange(n_train), small, redrawn):
            others = [X[name]["validation"], X[name]["test"]]
            quick, slow = fit_every_alpha(X[name]["train"][rows], ytr[rows], others), slow_fit_every_alpha(X[name]["train"][rows], ytr[rows], others)
            worst = max(worst, max(float(np.abs(q - s).max()) for q, s in zip(quick, slow)))
    assert worst < 1e-6, "the faster solver and the scikit-learn pipeline disagree"
    checks["faster_solver_matches_scikit_learn_pipeline"] = {"largest_gap_in_any_rating": float(f"{worst:.1e}"),
                                                             "compared_on": "all 33 alphas, three feature sets; all 2,136 training images, a 100-image subset and one resample with repeats"}
    clock("checks passed: rows line up and the known test results are reproduced")

    # scene resamples of the test set, stored as how often each image is drawn
    W = np.stack([np.bincount(rows, minlength=len(people)) for rows in scene_bootstrap(D["members"], N_TEST_BOOT, seed=SEED)]).astype(float)
    NW = W.sum(1)
    my = W @ people / NW
    vy = W @ people ** 2 / NW - my ** 2

    def test_draws(p):
        """RMSE, MAE and Pearson r of ratings p in every scene resample of the test set."""
        e = p - people
        mp = W @ p / NW
        with np.errstate(invalid="ignore", divide="ignore"):
            r = (W @ (p * people) / NW - mp * my) / np.sqrt((W @ p ** 2 / NW - mp ** 2) * vy)
        return {"rmse": np.sqrt(W @ e ** 2 / NW), "mae": W @ np.abs(e) / NW, "r": r}

    def with_intervals(p):
        d, s = test_draws(p), scores(p, people)
        return {k: {"value": r6(s[k]), "interval": interval(d[k])} for k in ("rmse", "mae", "r")}

    def lead(p, reference):
        """p minus reference in test RMSE and r, with paired 95% intervals (the same scene resamples for both)."""
        a, b, sa, sb = test_draws(p), test_draws(reference), scores(p, people), scores(reference, people)
        return {"rmse_difference": {"value": r6(sa["rmse"] - sb["rmse"]), "interval": interval(a["rmse"] - b["rmse"])},
                "r_difference": {"value": r6(sa["r"] - sb["r"]), "interval": interval(a["r"] - b["r"])}}

    train_mean = float(ytr.mean())
    base = np.full(len(people), train_mean)
    base_draws = test_draws(base)
    reference = {
        "training_mean": r6(train_mean),
        "training_mean_baseline": {"test_rmse": {"value": r6(rmse(base, people)), "interval": interval(base_draws["rmse"])},
                                   "test_mae": {"value": r6(mae(base, people)), "interval": interval(base_draws["mae"])},
                                   "validation_rmse": r6(rmse(np.full(len(yva), train_mean), yva)), "training_rmse": r6(rmse(np.full(n_train, train_mean), ytr))},
        "paper_best_fine_tuned": PAPER_BEST,
        "all_six_runs_on_the_full_test_set": {name: {**with_intervals(p), "kind": RUNS[name][2], "short_name": SHORT[name]} for name, p in D["ratings"].items()},
    }
    numbers = json.loads((OUT / "paper_numbers.json").read_text()) if (OUT / "paper_numbers.json").exists() else None
    if numbers:                                                                # same resamples as paper_numbers.py, so the intervals must agree
        for name, v in reference["all_six_runs_on_the_full_test_set"].items():
            assert v["rmse"]["interval"] == numbers["runs"][name]["rmse"]["interval"] and v["r"]["interval"] == numbers["runs"][name]["pearson_r"]["interval"], name
        assert reference["training_mean_baseline"]["test_rmse"]["interval"] == numbers["baseline_training_mean"]["rmse"]["interval"]
    checks["intervals_match_paper_numbers_json"] = True if numbers else "not checked: paper_numbers.json is missing"
    base_rmse = rmse(base, people)

    # ------------------------------------------------------------------ full training set and step 2 (penalty)
    full, penalty, FIT, AT = {}, {}, {}, {}
    val_rows = np.stack([np.bincount(rows, minlength=len(yva)) for rows in scene_bootstrap(S["validation"]["members"], N_VAL_BOOT, seed=SEED + 2)]).astype(float)
    for name in NAMES:
        Xtr, Xva, Xte = X[name]["train"], X[name]["validation"], X[name]["test"]
        ptr, pva, pte = fit_every_alpha(Xtr, ytr, [Xtr, Xva, Xte])
        train_curve, val_curve, test_curve = rmse_rows(ptr, ytr), rmse_rows(pva, yva), rmse_rows(pte, yte)
        test_r = np.array([pearson(p, yte) for p in pte])
        FIT[name] = {"test": pte, "val": pva}
        AT[name] = {g: choose(val_curve, grid) for g, grid in GRIDS.items()}
        full[name] = {"features": int(Xtr.shape[1])}
        for g, j in AT[name].items():
            full[name][g] = {"alpha": tidy(FINE_ALPHAS[j]), "validation_rmse": r6(val_curve[j]), "training_rmse": r6(train_curve[j]),
                             "test": with_intervals(pte[j]), "sd_of_test_ratings": r6(pte[j].std(ddof=1))}
        j = AT[name]["nine_values"]
        order = NINE[np.argsort(val_curve[NINE], kind="stable")]              # the nine values from best to worst on validation
        where = int(np.where(NINE == j)[0][0])
        low_test9, low_test = int(NINE[np.argmin(test_curve[NINE])]), int(np.argmin(test_curve))
        # redraw the validation scenes: which value would have been chosen, and the test RMSE that follows
        sq = val_rows @ ((pva - yva) ** 2).T                                 # resamples x alphas (ordering by this is ordering by validation RMSE)
        redraw = {"resamples_of_validation_scenes": N_VAL_BOOT}
        for g, grid in GRIDS.items():
            chosen = grid[np.argmin(sq[:, grid], axis=1)]
            redraw[g] = {"share_choosing_each_alpha": {f"{tidy(FINE_ALPHAS[i]):g}": r6(np.mean(chosen == i)) for i in sorted(set(chosen))},
                         "test_rmse_that_follows": spread(test_curve[chosen]), "test_r_that_follows": spread(test_r[chosen])}
        fj = AT[name]["finer_grid"]
        penalty[name] = {
            "nine_values": [{"alpha": ALPHAS[k], "training_rmse": r6(train_curve[i]), "validation_rmse": r6(val_curve[i]), "test_rmse": r6(test_curve[i]),
                             "test_rmse_interval": interval(test_draws(pte[i])["rmse"]), "test_r": r6(test_r[i])} for k, i in enumerate(NINE)],
            "chosen_alpha": ALPHAS[where], "chosen_is_at_an_end_of_the_grid": bool(where in (0, len(ALPHAS) - 1)),
            "runner_up_alpha": tidy(FINE_ALPHAS[order[1]]), "validation_rmse_margin_over_runner_up": r6(val_curve[order[1]] - val_curve[order[0]]),
            "test_rmse_at_chosen": r6(test_curve[j]), "test_rmse_at_runner_up": r6(test_curve[order[1]]),
            "test_rmse_one_step_smaller_alpha": r6(test_curve[NINE[where - 1]]) if where > 0 else None,
            "test_rmse_one_step_larger_alpha": r6(test_curve[NINE[where + 1]]) if where < len(ALPHAS) - 1 else None,
            "description_only_alpha_with_lowest_test_rmse": tidy(FINE_ALPHAS[low_test9]), "description_only_lowest_test_rmse": r6(test_curve[low_test9]),
            "finer_grid": {"alpha": [tidy(a) for a in FINE_ALPHAS], "training_rmse": [r6(v) for v in train_curve], "validation_rmse": [r6(v) for v in val_curve],
                           "test_rmse": [r6(v) for v in test_curve], "test_r": [r6(v) for v in test_r],
                           "alpha_chosen_on_validation": tidy(FINE_ALPHAS[fj]), "validation_rmse_there": r6(val_curve[fj]), "test_rmse_there": r6(test_curve[fj]), "test_r_there": r6(test_r[fj]),
                           "description_only_alpha_with_lowest_test_rmse": tidy(FINE_ALPHAS[low_test]), "description_only_lowest_test_rmse": r6(test_curve[low_test])},
            "validation_redrawn": redraw,
        }
    plain = {name: {g: FIT[name]["test"][j] for g, j in AT[name].items()} for name in NAMES}      # test ratings of the readout chosen on each grid
    for enc in ENCODERS:        # the fits made here in full precision give the same ratings as the saved files
        p = plain[enc]["nine_values"]
        gap = float(np.abs(p - D["ratings"][RUN_NAME[enc]]).max())
        assert gap < 1e-4 and {k: round(v, 3) for k, v in scores(p, yte).items()} == KNOWN[enc], f"{enc}: the 64-bit fit does not reproduce the known results"
        assert numbers is None or full[enc]["nine_values"]["test"]["rmse"]["interval"] == numbers["runs"][RUN_NAME[enc]]["rmse"]["interval"]
        checks["reproduction"][enc]["largest_gap_of_the_64_bit_fit_to_saved_per_image_ratings"] = float(f"{gap:.1e}")
    clock("full training set and penalty curves done")

    # ------------------------------------------------------------------ 1. learning curve
    scene_rank = np.random.default_rng([SEED, 4]).permutation(len(S["train"]["members"]))     # a fixed random order of the training scenes, for the folds

    def alpha_by_cross_validation(Xs, ys, scenes):
        """Pick one of the nine alphas by five-fold cross-validation inside the given training rows. Scenes stay within one fold."""
        _, position = np.unique(scene_rank[scenes], return_inverse=True)
        fold = position % FOLDS
        sse = np.zeros(len(FINE_ALPHAS))
        for f in range(FOLDS):
            held = fold == f
            (p,) = fit_every_alpha(Xs[~held], ys[~held], [Xs[held]])
            sse += ((p - ys[held]) ** 2).sum(1)
        return choose(sse, NINE)

    orders = [np.random.default_rng([SEED, 1, rep]).permutation(n_train) for rep in range(N_SUBSETS)]   # subset of size n = first n of a random order
    curve = {}
    for name in NAMES:
        Xtr, Xva, Xte = X[name]["train"], X[name]["validation"], X[name]["test"]
        with_cv = name in ENCODERS
        curve[name] = {}
        for n in SIZES:
            rec = defaultdict(list)
            for order in orders:
                rows = order[:n]
                pva, pte = fit_every_alpha(Xtr[rows], ytr[rows], [Xva, Xte])
                val_curve = rmse_rows(pva, yva)
                for g, grid in GRIDS.items():
                    j = choose(val_curve, grid)
                    for k, v in scores(pte[j], yte).items():
                        rec[g, k].append(v)
                    rec[g, "alpha"].append(FINE_ALPHAS[j])
                    rec[g, "validation_rmse"].append(val_curve[j])
                rec["subset_mean_baseline"].append(rmse(np.full(len(yte), ytr[rows].mean()), yte))
                if with_cv:
                    c = alpha_by_cross_validation(Xtr[rows], ytr[rows], S["train"]["scene"][rows])
                    for k, v in scores(pte[c], yte).items():
                        rec["cv", k].append(v)
                    rec["cv", "alpha"].append(FINE_ALPHAS[c])
            g = "nine_values"
            block = {"subsets": N_SUBSETS, "test_rmse": summary(rec[g, "rmse"]), "test_mae": summary(rec[g, "mae"]), "test_r": summary(rec[g, "r"]),
                     "validation_rmse": summary(rec[g, "validation_rmse"]), "alpha_chosen_counts": alpha_counts(rec[g, "alpha"]),
                     "subset_mean_baseline_test_rmse": summary(rec["subset_mean_baseline"]),
                     "share_of_subsets_below_training_mean_baseline": r6(np.mean(np.asarray(rec[g, "rmse"]) < base_rmse)),
                     "share_of_subsets_at_or_below_paper_best": r6(np.mean(np.asarray(rec[g, "rmse"]) <= PAPER_BEST["rmse"])),
                     "each_subset_test_rmse": [r6(v) for v in rec[g, "rmse"]], "each_subset_test_r": [r6(v) for v in rec[g, "r"]]}
            g = "finer_grid"
            block[g] = {"test_rmse": summary(rec[g, "rmse"]), "test_mae": summary(rec[g, "mae"]), "test_r": summary(rec[g, "r"]), "alpha_chosen_counts": alpha_counts(rec[g, "alpha"]),
                        "alpha_chosen_median": tidy(np.median(rec[g, "alpha"])), "share_of_subsets_at_or_below_paper_best": r6(np.mean(np.asarray(rec[g, "rmse"]) <= PAPER_BEST["rmse"])),
                        "mean_test_rmse_minus_nine_values": r6(np.mean(rec[g, "rmse"]) - np.mean(rec["nine_values", "rmse"]))}
            if with_cv:
                block["alpha_chosen_inside_the_subset"] = {"test_rmse": summary(rec["cv", "rmse"]), "test_mae": summary(rec["cv", "mae"]), "test_r": summary(rec["cv", "r"]),
                                                           "alpha_chosen_counts": alpha_counts(rec["cv", "alpha"]),
                                                           "mean_test_rmse_minus_validation_chosen": r6(np.mean(rec["cv", "rmse"]) - np.mean(rec["nine_values", "rmse"]))}
            curve[name][str(n)] = block
        nine, fine = full[name]["nine_values"], full[name]["finer_grid"]
        block = {"subsets": 1, "test_rmse": {"mean": nine["test"]["rmse"]["value"], "sd": 0.0}, "test_mae": {"mean": nine["test"]["mae"]["value"], "sd": 0.0},
                 "test_r": {"mean": nine["test"]["r"]["value"], "sd": 0.0}, "alpha_chosen_counts": {f"{nine['alpha']:g}": 1},
                 "finer_grid": {"test_rmse": {"mean": fine["test"]["rmse"]["value"], "sd": 0.0}, "test_mae": {"mean": fine["test"]["mae"]["value"], "sd": 0.0},
                                "test_r": {"mean": fine["test"]["r"]["value"], "sd": 0.0}, "alpha_chosen_counts": {f"{fine['alpha']:g}": 1}, "alpha_chosen_median": fine["alpha"]}}
        if with_cv:
            rows = np.random.default_rng([SEED, 1, 999]).permutation(n_train)
            c = alpha_by_cross_validation(Xtr[rows], ytr[rows], S["train"]["scene"][rows])
            block["alpha_chosen_inside_the_subset"] = {"alpha": tidy(FINE_ALPHAS[c]), "test_rmse": {"mean": r6(rmse(FIT[name]["test"][c], yte))}, "test_r": {"mean": r6(pearson(FIT[name]["test"][c], yte))}}
        curve[name][str(n_train)] = block

        def plain_summary(get):
            means = {n: get(curve[name][str(n)])["test_rmse"]["mean"] for n in SIZES + [n_train]}
            rs = {n: get(curve[name][str(n)])["test_r"]["mean"] for n in SIZES + [n_train]}
            f = means[n_train]
            return {"smallest_size_with_mean_rmse_below_training_mean_baseline": next((n for n in SIZES + [n_train] if means[n] < base_rmse), None),
                    "smallest_size_with_mean_rmse_at_or_below_paper_best": next((n for n in SIZES + [n_train] if means[n] <= PAPER_BEST["rmse"]), None),
                    "share_of_the_full_gain_over_baseline_reached": {str(n): r6((base_rmse - means[n]) / (base_rmse - f)) for n in SIZES},
                    "mean_rmse_minus_full_set_rmse": {str(n): r6(means[n] - f) for n in SIZES},
                    "rmse_change_800_to_1600": r6(means[1600] - means[800]), "rmse_change_1600_to_all": r6(f - means[1600]),
                    "rmse_change_per_doubling_at_the_end": r6((f - means[1600]) / np.log2(n_train / 1600)),
                    "r_change_800_to_1600": r6(rs[1600] - rs[800]), "r_change_1600_to_all": r6(rs[n_train] - rs[1600]),
                    "r_change_per_doubling_at_the_end": r6((rs[n_train] - rs[1600]) / np.log2(n_train / 1600))}
        curve[name]["summary"] = {"nine_values": plain_summary(lambda b: b), "finer_grid": plain_summary(lambda b: b["finer_grid"])}
        clock(f"learning curve done for {name}")

    # ------------------------------------------------------------------ 3. resampling the training set
    def resample_training(samples):
        """Refit on each resample (alpha chosen again on validation). Returns test scores per feature set and grid."""
        res = {name: defaultdict(list) for name in NAMES}
        for rows in samples:
            for name in NAMES:
                pva, pte = fit_every_alpha(X[name]["train"][rows], ytr[rows], [X[name]["validation"], X[name]["test"]])
                val_curve = rmse_rows(pva, yva)
                for g, grid in GRIDS.items():
                    j = choose(val_curve, grid)
                    for k, v in scores(pte[j], yte).items():
                        res[name][g, k].append(v)
                    res[name][g, "alpha"].append(FINE_ALPHAS[j])
                fixed = AT[name]["nine_values"]                               # the main fit's alpha, kept fixed
                res[name]["fixed", "rmse"].append(rmse(pte[fixed], yte))
                res[name]["fixed", "r"].append(pearson(pte[fixed], yte))
                res[name]["ratings"].append(pte[choose(val_curve, NINE)])
        return res

    def describe(res, name):
        v, out = res[name], {}
        for g in GRIDS:
            out[g] = {"test_rmse": spread(v[g, "rmse"]), "test_mae": spread(v[g, "mae"]), "test_r": spread(v[g, "r"]), "alpha_chosen_counts": alpha_counts(v[g, "alpha"]),
                      "full_fit_for_comparison": {"test_rmse": full[name][g]["test"]["rmse"]["value"], "test_r": full[name][g]["test"]["r"]["value"]}}
        out["alpha_fixed_at_the_main_value"] = {"alpha": full[name]["nine_values"]["alpha"], "test_rmse": spread(v["fixed", "rmse"]), "test_r": spread(v["fixed", "r"])}
        return out

    def paired(res, a, b):
        out = {}
        for g in GRIDS:
            d_rmse, d_r = np.asarray(res[a][g, "rmse"]) - np.asarray(res[b][g, "rmse"]), np.asarray(res[a][g, "r"]) - np.asarray(res[b][g, "r"])
            out[g] = {"rmse_difference": spread(d_rmse), "share_of_resamples_with_lower_rmse": r6(np.mean(d_rmse < 0)),
                      "r_difference": spread(d_r), "share_of_resamples_with_higher_r": r6(np.mean(d_r > 0))}
        return out

    image_samples = list(np.random.default_rng([SEED, 3]).integers(0, n_train, (N_TRAIN_BOOT, n_train)))
    by_image = resample_training(image_samples)
    clock("training set resampled by image")
    members = S["train"]["members"]
    scene_samples = [np.concatenate([members[k] for k in draw]) for draw in np.random.default_rng([SEED, 31]).integers(0, len(members), (N_TRAIN_BOOT, len(members)))]
    by_scene = resample_training(scene_samples)
    clock("training set resampled by scene")
    boot = {"resamples": N_TRAIN_BOOT,
            "images_per_resample": n_train, "distinct_images_per_resample_mean": r6(np.mean([len(np.unique(r)) for r in image_samples])),
            "scene_version": {"scenes_per_resample": int(len(members)), "images_per_resample_mean": r6(np.mean([len(r) for r in scene_samples])),
                              "distinct_images_per_resample_mean": r6(np.mean([len(np.unique(r)) for r in scene_samples]))}}
    for name in NAMES:
        boot[name] = {"resampling_images": describe(by_image, name), "resampling_scenes": describe(by_scene, name),
                      "each_resample_test_rmse": [r6(v) for v in by_image[name]["nine_values", "rmse"]], "each_resample_test_r": [r6(v) for v in by_image[name]["nine_values", "r"]]}
        # both sources of chance at once: each training resample is scored on 50 scene resamples of the test set
        ratings = np.asarray(by_image[name]["ratings"])
        per = N_TEST_BOOT // N_TRAIN_BOOT
        both_rmse, both_r = [], []
        for b in range(N_TRAIN_BOOT):
            rows = slice(b * per, (b + 1) * per)
            e, p = ratings[b] - people, ratings[b]
            both_rmse.append(np.sqrt(W[rows] @ e ** 2 / NW[rows]))
            mp = W[rows] @ p / NW[rows]
            both_r.append((W[rows] @ (p * people) / NW[rows] - mp * my[rows]) / np.sqrt((W[rows] @ p ** 2 / NW[rows] - mp ** 2) * vy[rows]))
        d = test_draws(plain[name]["nine_values"])
        boot[name]["test_set_resampled_only"] = {"test_rmse_sd": r6(d["rmse"].std(ddof=1)), "test_r_sd": r6(d["r"].std(ddof=1))}
        boot[name]["training_and_test_sets_resampled_together"] = {"test_rmse": spread(np.concatenate(both_rmse)), "test_r": spread(np.concatenate(both_r))}
    boot["paired_differences_same_resamples"] = {
        "SigLIP 2 minus CLIP": {"resampling_images": paired(by_image, "SigLIP 2", "CLIP"), "resampling_scenes": paired(by_scene, "SigLIP 2", "CLIP")},
        "joined minus SigLIP 2": {"resampling_images": paired(by_image, BOTH, "SigLIP 2"), "resampling_scenes": paired(by_scene, BOTH, "SigLIP 2")},
        "joined minus CLIP": {"resampling_images": paired(by_image, BOTH, "CLIP"), "resampling_scenes": paired(by_scene, BOTH, "CLIP")},
    }

    # ------------------------------------------------------------------ 4. simple alternatives (tuned on validation only)
    def against_ridge(p, enc, g):
        """Compare an alternative's test ratings with the plain ridge on the same encoder, tuned on the same grid."""
        out = lead(p, plain[enc][g])
        sd = boot[enc]["resampling_images"][g]
        out["rmse_difference_in_training_resample_sds"] = r6(out["rmse_difference"]["value"] / sd["test_rmse"]["sd"])
        out["r_difference_in_training_resample_sds"] = r6(out["r_difference"]["value"] / sd["test_r"]["sd"])
        out["r_between_its_ratings_and_plain_ridge_ratings"] = r6(pearson(p, plain[enc][g]))
        return out

    def knn(T, yT, queries, weighted):
        """Nearest neighbours by cosine distance (scikit-learn). Returns, for each query matrix, one row of predictions per k."""
        preds = [[] for _ in queries]
        for k in KNN_K:
            model = KNeighborsRegressor(n_neighbors=k, weights="distance" if weighted else "uniform", metric="cosine", algorithm="brute").fit(T, yT)
            for i, Q in enumerate(queries):
                preds[i].append(model.predict(Q))
        return [np.stack(p) for p in preds]

    train_fold = (scene_rank % FOLDS)[S["train"]["scene"]]                    # five folds of training images, scenes kept together
    alternatives = {}
    for enc in ENCODERS:
        Xtr, Xva, Xte = X[enc]["train"], X[enc]["validation"], X[enc]["test"]
        scaler = StandardScaler().fit(Xtr)
        Ztr, Zva, Zte = scaler.transform(Xtr), scaler.transform(Xva), scaler.transform(Xte)
        alt = {}

        # (a) ridge on the top k principal components of the standardized training features
        pca = PCA(n_components=max(PCA_K), svd_solver="full").fit(Ztr)
        Ptr, Pva, Pte = pca.transform(Ztr), pca.transform(Zva), pca.transform(Zte)
        val, test = {}, {}
        for k in PCA_K:
            models = [Ridge(alpha=a).fit(Ptr[:, :k], ytr) for a in FINE_ALPHAS]
            val[k], test[k] = np.stack([m.predict(Pva[:, :k]) for m in models]), np.stack([m.predict(Pte[:, :k]) for m in models])
        block = {"how": "StandardScaler, then the top k principal components of the training features, then Ridge; k and alpha chosen together by validation RMSE"}
        for g, grid in GRIDS.items():
            rows, best = [], None
            for k in PCA_K:
                v = rmse_rows(val[k], yva)
                j = choose(v, grid)
                rows.append({"components": k, "variance_explained": r6(pca.explained_variance_ratio_[:k].sum()), "alpha": tidy(FINE_ALPHAS[j]), "validation_rmse": r6(v[j]),
                             "test_rmse": r6(rmse(test[k][j], yte)), "test_r": r6(pearson(test[k][j], yte))})
                if best is None or v[j] < best[0]:
                    best = (v[j], k, j)
            p = test[best[1]][best[2]]
            block[g] = {"by_number_of_components": rows, "chosen": {"components": best[1], "alpha": tidy(FINE_ALPHAS[best[2]]), "validation_rmse": r6(best[0])},
                        "test": with_intervals(p), "against_plain_ridge": against_ridge(p, enc, g)}
        alt["ridge_on_principal_components"] = block

        # (b) nearest neighbours with cosine distance
        tried, best = [], None
        for standardized in (False, True):
            A, B, C = (Ztr, Zva, Zte) if standardized else (Xtr, Xva, Xte)
            for weighted in (False, True):
                v_all, t_all = knn(A, ytr, [B, C], weighted)
                v = rmse_rows(v_all, yva)
                j = int(np.argmin(v))
                tried.append({"features": "standardized" if standardized else "as saved", "weights": "one over distance" if weighted else "equal", "neighbours": KNN_K[j],
                              "validation_rmse": r6(v[j]), "test_rmse": r6(rmse(t_all[j], yte)), "test_r": r6(pearson(t_all[j], yte))})
                if best is None or v[j] < best[0]:
                    best = (v[j], standardized, weighted, KNN_K[j], t_all[j], [r6(x) for x in v], [r6(x) for x in rmse_rows(t_all, yte)])
        alt["nearest_neighbours"] = {"how": "scikit-learn KNeighborsRegressor with cosine distance: the mean rating of the k most similar training images; k, the weighting and whether to standardize first chosen by validation RMSE",
                                     "settings_tried": tried, "chosen": {"features": "standardized" if best[1] else "as saved", "weights": "one over distance" if best[2] else "equal",
                                                                         "neighbours": best[3], "validation_rmse": r6(best[0])},
                                     "chosen_setting_by_neighbours": {"neighbours": KNN_K, "validation_rmse": best[5], "test_rmse": best[6]},
                                     "test": with_intervals(best[4]),
                                     "against_plain_ridge": {g: against_ridge(best[4], enc, g) for g in GRIDS}}

        # (c) funny-or-not classifier, probability turned into a rating by a straight line fitted on training images
        ftr, fva, fte = S["train"]["funny"], S["validation"]["funny"], S["test"]["funny"]
        val, test, val_x, test_x, facts = [], [], {}, {}, []
        for i, a in enumerate(FINE_ALPHAS):
            C = 1.0 / a                                                       # scikit-learn's C is one over the penalty strength
            clf = LogisticRegression(C=C, max_iter=20000).fit(Ztr, ftr)
            assert clf.n_iter_[0] < 20000, "the classifier did not converge"
            qtr, qva, qte = (clf.predict_proba(Z)[:, 1] for Z in (Ztr, Zva, Zte))
            slope, intercept = np.polyfit(qtr, ytr, 1)                        # line fitted on the classifier's own training images
            val.append(intercept + slope * qva); test.append(intercept + slope * qte)
            fact = {"C": tidy(C), "one_over_C": tidy(a), "training_accuracy": r6(np.mean((qtr > 0.5) == ftr)), "validation_accuracy": r6(np.mean((qva > 0.5) == fva)),
                    "test_accuracy": r6(np.mean((qte > 0.5) == fte)), "line_intercept_and_slope": [r6(intercept), r6(slope)],
                    "validation_rmse": r6(rmse(val[-1], yva)), "test_rmse": r6(rmse(test[-1], yte)), "test_r": r6(pearson(test[-1], yte))}
            if i in NINE:                                                     # the same line fitted on probabilities for images the classifier did not see
                held = np.empty(n_train)
                for f in range(FOLDS):
                    held[train_fold == f] = LogisticRegression(C=C, max_iter=20000).fit(Ztr[train_fold != f], ftr[train_fold != f]).predict_proba(Ztr[train_fold == f])[:, 1]
                slope_x, intercept_x = np.polyfit(held, ytr, 1)
                val_x[i], test_x[i] = intercept_x + slope_x * qva, intercept_x + slope_x * qte
                fact.update({"cross_fitted_line_intercept_and_slope": [r6(intercept_x), r6(slope_x)], "cross_fitted_validation_rmse": r6(rmse(val_x[i], yva)),
                             "cross_fitted_test_rmse": r6(rmse(test_x[i], yte))})
            facts.append(fact)
        block = {"how": "StandardScaler, then logistic regression on the funny label (L2 penalty, C = one over the ridge alphas); rating = a + b x probability, with a and b fitted by least squares on the training images; C chosen by validation RMSE of the rating"}
        v = rmse_rows(np.stack(val), yva)
        for g, grid in GRIDS.items():
            j = choose(v, grid)
            block[g] = {"chosen": {**{k: facts[j][k] for k in ("C", "one_over_C", "validation_rmse", "line_intercept_and_slope")}, "test_accuracy_funny_or_not": facts[j]["test_accuracy"]},
                        "test": with_intervals(test[j]), "against_plain_ridge": against_ridge(test[j], enc, g)}
        block["nine_values"]["by_C"] = [facts[i] for i in NINE]
        jx = min(val_x, key=lambda i: rmse(val_x[i], yva))
        block["line_fitted_on_held_out_probabilities"] = {
            "how": "the same with the nine values, but a and b are fitted on training probabilities from five-fold cross-fitting (scenes kept together), so the line sees probabilities for images the classifier was not trained on",
            "chosen": {"C": facts[jx]["C"], "one_over_C": facts[jx]["one_over_C"], "validation_rmse": facts[jx]["cross_fitted_validation_rmse"], "line_intercept_and_slope": facts[jx]["cross_fitted_line_intercept_and_slope"]},
            "test": with_intervals(test_x[jx]), "against_plain_ridge": against_ridge(test_x[jx], enc, "nine_values")}
        alt["funny_or_not_classifier"] = block
        alternatives[enc] = alt
        clock(f"alternatives done for {enc}")

    # ------------------------------------------------------------------ 5. the two encoders joined
    joined = {"features": full[BOTH]["features"]}
    compared = {}
    for g in GRIDS:
        joined[g] = {"alpha": full[BOTH][g]["alpha"], "validation_rmse": full[BOTH][g]["validation_rmse"], "test": full[BOTH][g]["test"],
                     "validation_rmse_SigLIP_2_alone": full["SigLIP 2"][g]["validation_rmse"], "validation_rmse_CLIP_alone": full["CLIP"][g]["validation_rmse"],
                     "against_SigLIP_2_alone": against_ridge(plain[BOTH][g], "SigLIP 2", g), "against_CLIP_alone": against_ridge(plain[BOTH][g], "CLIP", g),
                     "training_resamples_joined_minus_SigLIP_2": boot["paired_differences_same_resamples"]["joined minus SigLIP 2"]["resampling_images"][g],
                     "training_resamples_joined_minus_CLIP": boot["paired_differences_same_resamples"]["joined minus CLIP"]["resampling_images"][g]}
        get = (lambda b: b) if g == "nine_values" else (lambda b: b["finer_grid"])
        joined[g]["learning_curve_mean_rmse_joined_minus_SigLIP_2"] = {str(n): r6(get(curve[BOTH][str(n)])["test_rmse"]["mean"] - get(curve["SigLIP 2"][str(n)])["test_rmse"]["mean"]) for n in SIZES + [n_train]}
        joined[g]["learning_curve_mean_rmse_joined_minus_CLIP"] = {str(n): r6(get(curve[BOTH][str(n)])["test_rmse"]["mean"] - get(curve["CLIP"][str(n)])["test_rmse"]["mean"]) for n in SIZES + [n_train]}
        joined[g]["against_each_frontier_run"] = {name: lead(plain[BOTH][g], p) for name, p in D["ratings"].items() if RUNS[name][2] == "frontier"}
        compared[g] = {"SigLIP 2 minus CLIP on the test set": lead(plain["SigLIP 2"][g], plain["CLIP"][g]),
                       "SigLIP 2 minus CLIP over training resamples": boot["paired_differences_same_resamples"]["SigLIP 2 minus CLIP"]["resampling_images"][g]}

    how = {
        "readout": "StandardScaler then Ridge (scikit-learn); alpha from the nine values 0.001 to 100,000 by lowest RMSE on the 703 validation images",
        "finer_grid": "a sensitivity check: the same readout with alpha chosen, also on validation, from 33 values a quarter of a factor-of-ten step apart (0.001, 0.00178, ... 100,000); added after the main results were known",
        "number_format": "fits here use 64-bit numbers; the saved features are 32-bit. The check section shows the 32-bit pipeline gives the same test results.",
        "seed": SEED, "sizes": SIZES + [n_train], "subsets_per_size": N_SUBSETS,
        "subsets": "subset of size n = the first n images of a random order of the 2,136 training images; 30 random orders (seeds 240, 1, 0 to 29); the same subsets for every feature set",
        "training_resamples": f"{N_TRAIN_BOOT} draws of {n_train} training images with replacement (seed 240, 3); scene version draws {len(members)} scenes with replacement (seed 240, 31)",
        "test_intervals": f"percentile 95% intervals from {N_TEST_BOOT} resamples of the 405 test scenes (seed 240, the same resamples as paper_numbers.py)",
        "validation_resamples": f"{N_VAL_BOOT} resamples of the {len(S['validation']['members'])} validation scenes (seed 242)",
        "cross_validation_inside_a_subset": f"{FOLDS} folds, scenes kept within a fold, nine alphas, pooled squared error",
        "sd": "SDs use n - 1 in the denominator",
        "software": {"python": platform.python_version(), "numpy": np.__version__, "scikit-learn": sklearn.__version__, "pandas": pd.__version__, "matplotlib": matplotlib.__version__},
    }
    clock("all fits done")
    return {"how_it_was_run": how, "checks": checks, "reference": reference, "full_training_set": full, "learning_curve": curve, "penalty": penalty,
            "training_set_resampled": boot, "alternatives": alternatives, "joined_features": joined, "encoders_compared": compared}


# ============================================================================ figures
STYLE = {"SigLIP 2": dict(ls="-", marker="o", mfc=BLUE), "CLIP": dict(ls="--", marker="s", mfc="white")}
WIDTH = 5.5


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.pdf", metadata={"CreationDate": None})          # no date stamp, so a rerun gives the same file
    fig.savefig(OUT / f"{stem}.png", dpi=300)
    plt.close(fig)
    print("saved", stem)


def draw_learning(out, key, label, ylim, yticks):
    """Learning curve for one measure (key is test_rmse or test_r), with all six runs on the full test set at the right."""
    short = "rmse" if key == "test_rmse" else "r"
    sizes = out["how_it_was_run"]["sizes"]
    fig = plt.figure(figsize=(WIDTH, 2.85))
    ax = fig.add_axes([0.09, 0.155, 0.63, 0.825])
    bx = fig.add_axes([0.745, 0.155, 0.25, 0.825], sharey=ax)
    refs = []
    if key == "test_rmse":
        refs = [(out["reference"]["training_mean_baseline"]["test_rmse"]["value"], ":", "training-mean baseline"),
                (out["reference"]["paper_best_fine_tuned"]["rmse"], "--", "best fine-tuned model in the HumorDB paper")]
        for value, ls, _ in refs:
            for a in (ax, bx):
                a.axhline(value, color=GRAY, ls=ls, lw=1.0, zorder=1)
    for enc in ("CLIP", "SigLIP 2"):
        c = out["learning_curve"][enc]
        mean = np.array([c[str(n)][key]["mean"] for n in sizes])
        sd = np.array([c[str(n)][key]["sd"] for n in sizes])
        fine = np.array([c[str(n)]["finer_grid"][key]["mean"] for n in sizes])
        ax.fill_between(sizes[:-1], (mean - sd)[:-1], (mean + sd)[:-1], color=BLUE, alpha=0.30 if enc == "SigLIP 2" else 0.13, lw=0, zorder=2)
        ax.plot(sizes, fine, color=BLUE, lw=0.7, ls=STYLE[enc]["ls"], zorder=3)                     # the same readout with the penalty chosen from the finer grid
        ax.plot(sizes, mean, color=BLUE, lw=1.4, ms=4, mec=BLUE, mew=1.0, zorder=4, label=f"{enc} + ridge", **STYLE[enc])
    ax.plot([], [], color=BLUE, lw=0.7, label="thin lines: finer penalty grid")
    ax.set_xscale("log")
    ax.set_xlim(20, 2700)
    ax.set_xticks(sizes[:-1], [f"{n:,}" for n in sizes[:-1]])
    ax.set_xticks([sizes[-1]], minor=True)
    ax.tick_params(axis="x", which="minor", length=2.5, width=0.6)
    ax.set_xlabel("Number of labelled training images (log scale)")
    ax.set_ylabel(label)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    # all six runs, scored on the full test set, with 95% intervals from resampling test scenes
    runs = out["reference"]["all_six_runs_on_the_full_test_set"]
    for x, (name, v) in enumerate(runs.items()):
        color = BLUE if v["kind"] == "ridge" else ORANGE
        lo, hi = v[short]["interval"]
        bx.errorbar([x], [v[short]["value"]], yerr=[[v[short]["value"] - lo], [hi - v[short]["value"]]], ls="none", marker="s" if name == "CLIP + ridge" else "o", ms=4, color=color,
                    mfc="white" if name == "CLIP + ridge" else color, mec=color, mew=1.0, elinewidth=1.0, capsize=2, capthick=1.0, zorder=3)
    bx.set_xlim(-0.6, len(runs) - 0.4)
    bx.set_xticks([])
    bx.spines["left"].set_visible(False)
    bx.tick_params(axis="y", left=False, labelleft=False)
    bx.set_xlabel("All six runs, full test set\n(bars: 95% interval)", linespacing=1.15)
    return fig, ax, bx, runs, refs


def draw_penalty(out):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.995, bottom=0.165, top=0.925, wspace=0.07)
    base = out["reference"]["training_mean_baseline"]["test_rmse"]["value"]
    for ax, enc, letter in zip(axes, ("SigLIP 2", "CLIP"), "ab"):
        p = out["penalty"][enc]
        fine, grid = p["finer_grid"], p["nine_values"]
        alphas = [g["alpha"] for g in grid]
        ax.axhline(base, color=GRAY, ls=":", lw=1.0, zorder=1, label="training-mean baseline")
        ax.axvline(p["chosen_alpha"], color=GRAY, lw=1.0, zorder=1, label="chosen penalty")
        for which, ls, marker, mfc, name in (("training_rmse", ":", "^", BLUE, "training images"), ("validation_rmse", "--", "o", "white", "validation images"),
                                             ("test_rmse", "-", "o", BLUE, "test images")):
            ax.plot(fine["alpha"], fine[which], color=BLUE, ls=ls, lw=1.2, zorder=2)
            ax.plot(alphas, [g[which] for g in grid], ls="none", marker=marker, ms=4, color=BLUE, mfc=mfc, mec=BLUE, mew=1.0, zorder=4)
            ax.plot([], [], color=BLUE, ls=ls, lw=1.2, marker=marker, ms=4, mfc=mfc, mec=BLUE, mew=1.0, label=name)
        lo = np.array([g["test_rmse_interval"][0] for g in grid]); hi = np.array([g["test_rmse_interval"][1] for g in grid]); mid = np.array([g["test_rmse"] for g in grid])
        ax.errorbar(alphas, mid, yerr=[mid - lo, hi - mid], fmt="none", ecolor=BLUE, elinewidth=0.9, capsize=1.8, capthick=0.9, zorder=3)
        ax.set_xscale("log")
        ax.set_xlim(10 ** -3.4, 10 ** 5.4)
        ax.set_xticks([0.01, 1, 100, 10000], ["0.01", "1", "100", "10,000"])          # plain numbers, so that no label is smaller than 8 pt
        ax.set_xticks([10.0 ** k for k in range(-3, 6, 2)], minor=True)
        ax.tick_params(axis="x", which="minor", length=2.5, width=0.6, labelbottom=False)
        ax.set_xlabel("Ridge penalty, alpha (log scale)")
        ax.text(0.0, 1.035, letter, transform=ax.transAxes, ha="left", va="bottom", fontsize=10, fontweight="bold")
        ax.text(0.075, 1.04, f"{enc} + ridge", transform=ax.transAxes, ha="left", va="bottom", fontsize=8)
    axes[0].set_ylabel("RMSE (rating points)")
    return fig, axes


def draw(out):
    plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.labelsize": 8})
    n_all = out["how_it_was_run"]["sizes"][-1]
    white = dict(boxstyle="square,pad=0.15", fc="white", ec="none")
    key = "thick lines: mean of 30 random subsets\nbands: ± 1 SD across subsets"
    leader = dict(arrowstyle="-", color=GRAY, lw=0.8, shrinkA=0, shrinkB=1)

    # (i) learning curve, test RMSE
    fig, ax, bx, runs, refs = draw_learning(out, "test_rmse", "Test RMSE (rating points)", (1.40, 2.10), np.arange(1.4, 2.11, 0.1))
    ax.text(2600, refs[0][0] - 0.01, f"{refs[0][2]}, {refs[0][0]:.2f}", ha="right", va="top")
    ax.text(21.5, refs[1][0] - 0.012, f"best fine-tuned model in\nthe HumorDB paper, {refs[1][0]:.2f}", ha="left", va="top", linespacing=1.15)
    ax.text(21.5, 1.415, key, ha="left", va="bottom", linespacing=1.15)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0), handlelength=2.6, borderaxespad=0.2, labelspacing=0.3)
    end = out["learning_curve"]["SigLIP 2"][str(n_all)]["finer_grid"]["test_rmse"]["mean"]
    ax.annotate(f"all {n_all:,}", xy=(n_all, end - 0.012), xytext=(n_all, end - 0.075), ha="center", va="top", arrowprops=leader)
    place = {"CLIP + ridge": "below", "SigLIP 2 + ridge": "below", "GPT-6.1 Terra (no reasoning)": "below", "GPT-6.1 Terra (medium reasoning)": "below", "GPT-6.2 Sol": "above", "Claude Opus 5.5": "below"}
    for x, (name, v) in enumerate(runs.items()):
        lo, hi = v["rmse"]["interval"]
        bx.text(x, lo - 0.014 if place[name] == "below" else hi + 0.014, v["short_name"], rotation=90, ha="center", va="top" if place[name] == "below" else "bottom", bbox=white, zorder=2)
    save(fig, "ridge_curve_learning")

    # the same for Pearson r
    fig, ax, bx, runs, _ = draw_learning(out, "test_r", "Test Pearson r with people's ratings", (0.0, 0.76), np.arange(0.0, 0.71, 0.1))
    ax.legend(loc="lower right", handlelength=2.6, borderaxespad=0.3, labelspacing=0.3, title=key, title_fontsize=8, alignment="left")
    end = out["learning_curve"]["SigLIP 2"][str(n_all)]["test_r"]["mean"]
    ax.annotate(f"all {n_all:,}", xy=(n_all, end + 0.012), xytext=(n_all, end + 0.085), ha="center", va="bottom", arrowprops=leader)
    for x, (name, v) in enumerate(runs.items()):
        lo, hi = v["r"]["interval"]
        bx.text(x, lo - 0.014, v["short_name"], rotation=90, ha="center", va="top")
    save(fig, "ridge_curve_learning_r")

    # (ii) penalty sensitivity
    fig, axes = draw_penalty(out)
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles[2:], labels[2:], loc="center left", bbox_to_anchor=(0.0, 0.42), handlelength=2.8, borderaxespad=0.3, labelspacing=0.35)
    axes[1].legend(handles[:2], labels[:2], loc="center left", bbox_to_anchor=(0.0, 0.36), handlelength=2.0, borderaxespad=0.3, labelspacing=0.35)
    axes[0].set_ylim(1.18, 2.10)
    save(fig, "ridge_curve_penalty")


def main():
    path = OUT / "ridge_curve.json"
    if "--figures-only" in sys.argv:
        out = json.loads(path.read_text())
    else:
        out = compute()
        path.write_text(json.dumps(out, indent=2))
        print("saved", path.name)
    draw(out)
    f, c, b = out["full_training_set"], out["learning_curve"], out["training_set_resampled"]
    for name in NAMES:
        nine, fine = f[name]["nine_values"], f[name]["finer_grid"]
        print(f"\n{name}: alpha {nine['alpha']:g}, test RMSE {nine['test']['rmse']['value']:.3f}, r {nine['test']['r']['value']:.3f}"
              f"   (finer grid: alpha {fine['alpha']:g}, RMSE {fine['test']['rmse']['value']:.3f}, r {fine['test']['r']['value']:.3f})")
        print("   size: mean test RMSE (SD), r (SD), alphas chosen | finer grid: RMSE (SD), r")
        for n in out["how_it_was_run"]["sizes"]:
            k = c[name][str(n)]
            print(f"  {n:5d}: {k['test_rmse']['mean']:.3f} ({k['test_rmse']['sd']:.3f}), {k['test_r']['mean']:.3f} ({k['test_r']['sd']:.3f}), {k['alpha_chosen_counts']}"
                  f" | {k['finer_grid']['test_rmse']['mean']:.3f} ({k['finer_grid']['test_rmse']['sd']:.3f}), {k['finer_grid']['test_r']['mean']:.3f}")
        for g in GRIDS:
            v = b[name]["resampling_images"][g]
            print(f"  training set resampled, {g}: RMSE mean {v['test_rmse']['mean']:.3f}, SD {v['test_rmse']['sd']:.4f}, middle 95% {[round(x, 3) for x in v['test_rmse']['middle_95_percent']]}; "
                  f"r mean {v['test_r']['mean']:.3f}, SD {v['test_r']['sd']:.4f}; alphas {v['alpha_chosen_counts']}")
    print("\nAlternatives (test RMSE, r; difference from the plain ridge tuned on the same grid):")
    for enc, alt in out["alternatives"].items():
        for g in GRIDS:
            rows = [("ridge on principal components", alt["ridge_on_principal_components"][g]), ("funny-or-not classifier + line", alt["funny_or_not_classifier"][g]),
                    ("nearest neighbours", {"test": alt["nearest_neighbours"]["test"], "against_plain_ridge": alt["nearest_neighbours"]["against_plain_ridge"][g]})]
            for label, v in rows:
                d = v["against_plain_ridge"]["rmse_difference"]
                print(f"  {enc:9s} {g:12s} {label:31s} {v['test']['rmse']['value']:.3f}, {v['test']['r']['value']:.3f}; RMSE difference {d['value']:+.3f} {d['interval']}")
    for g in GRIDS:
        d = out["joined_features"][g]["against_SigLIP_2_alone"]
        print(f"Joined features, {g}: RMSE {out['joined_features'][g]['test']['rmse']['value']:.3f}; against SigLIP 2 alone {d['rmse_difference']['value']:+.3f} {d['rmse_difference']['interval']}, "
              f"r {d['r_difference']['value']:+.3f} {d['r_difference']['interval']}")


if __name__ == "__main__":
    main()
