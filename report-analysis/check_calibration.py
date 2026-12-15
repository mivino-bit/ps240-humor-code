"""Independent check of calibration.py (ranking versus use of the 1 to 10 scale).

Written by a second reviewer. It imports nothing from calibration.py and does not use its method
of storing a resample as a count per image. Instead it

  - reads the raw files itself (the Hugging Face test file, the authors' pair map, each run's
    file) and lines the runs up on the "index" column, then confirms that the shared loader
    common.load() gives the same people's ratings, the same runs and the same scenes;
  - scores every bootstrap resample as a plain list of drawn images;
  - fits every straight line from means and covariances, and every two-rating combination with
    numpy's least-squares routine;
  - compares what it gets with report-analysis/out/calibration.json, number by number.

Terms. A run is one model's ratings of the 706 test images. A scene is an original image
together with its edited copy (an unpaired image is its own scene). MSE is the mean squared
error, RMSE its square root, MAE the mean absolute error, SD the standard deviation, r the
Pearson correlation. A fold is one of 10 groups of scenes used for cross-validation.

Part 1  Loading and line-up of the files.
Part 2  The three parts of the MSE, and the second split, with the SD convention checked.
Part 3  Straight-line rescaling: fitted on all test images, cross-validated, and fitted on
        validation images (CLIP and SigLIP 2 only; the frontier runs rated test images only).
Part 4  The 45 pairwise differences, their intervals, bootstrap p-values and the Holm correction.
Part 5  Error by people's rating.
Part 6  Combining a frontier run with the SigLIP 2 rating.
Part 7  Checks that go beyond calibration.py:
        (a) other ways of dealing scenes into folds, made with a different procedure;
        (b) the rescaled RMSE is fixed by r, so it is not a second piece of evidence;
        (c) other bootstrap seeds for the borderline calls;
        (d) undocumented near-copies inside the test set (looked for with SigLIP 2 features);
        (e) is the gain from adding SigLIP 2 more than the gain from adding any second rating?
        (g) Dan's reported numbers, recomputed by hand formulas;
        (h) the validation-line intervals with the uncertainty of the line itself added (SigLIP 2).
        (Part 7(f), on the earlier Opus run's practice round, was dropped on Dec 14 when Opus 5.5
        was rerun the same way as the GPT models.)

Run from anywhere (about one minute):
  humor-interim/.venv/bin/python humor-interim/report-analysis/check_calibration.py
It prints its results. It writes a file only if asked: add  --save some/path.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPORTED = json.loads((HERE / "out" / "calibration.json").read_text())
N_BOOT = 10000
T0 = time.time()

FILES = {  # typed again here on purpose, then compared with the shared loader's list
    "CLIP + ridge": ("all-models/predictions/clip_ridge_test.csv", "predicted_rating"),
    "SigLIP 2 + ridge": ("daniel-repo/outputs/predictions/siglip2_ridge_test.csv", "predicted_rating"),
    "GPT-6.1 Terra (no reasoning)": ("daniel-repo/outputs/predictions/openai_gpt-6.1-terra_effort-none_zeroshot_test.csv", "predicted_rating"),
    "GPT-6.1 Terra (medium reasoning)": ("daniel-repo/outputs/predictions/openai_gpt-6.1-terra_effort-medium_zeroshot_test.csv", "predicted_rating"),
    "GPT-6.2 Sol": ("daniel-repo/outputs/predictions/openai_gpt-6.2-sol_effort-medium_zeroshot_test.csv", "predicted_rating"),
    "Claude Opus 5.5": ("all-models/predictions/anthropic_claude-opus-5-5_effort-medium_zeroshot_cli_test.csv", "predicted_rating"),
}
NAMES = list(FILES)
CLIP, SIGLIP, TERRA0, TERRAM, SOL, CLAUDE = NAMES
FRONTIER = [TERRA0, TERRAM, SOL, CLAUDE]
K = len(NAMES)

results = {}                 # what this script found, for --save
comparisons = []             # (label, gap, inside tolerance?)


def compare(label, mine, reported, tol=0.0011):
    """Record one comparison with calibration.json. Numbers there are rounded to 3 decimals."""
    mine, reported = np.atleast_1d(np.asarray(mine, float)), np.atleast_1d(np.asarray(reported, float))
    gap = float(np.max(np.abs(mine - reported)))
    comparisons.append((label, gap, gap <= tol))
    return gap


def say(text=""):
    print(text, flush=True)


def pct(values, lo=2.5, hi=97.5):
    a, b = np.percentile(np.asarray(values, float), [lo, hi])
    return [float(a), float(b)]


# =====================================================================================
# Part 1. Loading, and whether the files line up
# =====================================================================================
say("PART 1. Loading and line-up")
table = pq.read_table(ROOT / "pairs/sources/test.parquet", columns=["image", "range_ratings_mean", "binary_rating"])
filename = np.array([row.as_py()["path"] for row in table["image"]])
y = np.asarray(table["range_ratings_mean"].to_pylist(), float)          # people's mean rating, in the order of the test file
funny = np.asarray(table["binary_rating"].to_pylist()) == 1
n = len(y)
assert n == 706 and len(set(filename)) == 706

ratings = {}
for name, (path, column) in FILES.items():
    d = pd.read_csv(ROOT / path)
    assert len(d) == 706 and d["index"].is_unique
    d = d.set_index("index").loc[np.arange(n)]                          # line up on the index column, not on file order
    worst = float(np.max(np.abs(d["human_rating"].to_numpy(float) - y)))
    assert worst < 1e-5, f"{path}: people's ratings differ from the test file by up to {worst}"
    assert d[column].notna().all() and d[column].between(1, 10).all()
    ratings[name] = d[column].to_numpy(float)
P = np.column_stack([ratings[name] for name in NAMES])                  # 706 x 6

# Scenes from the authors' pair map, by file name (common.py builds them from pairs/test_pairs.csv instead).
pair_map = pd.read_csv(ROOT / "pairs/sources/mod2org.csv", header=None, names=["edited", "original"])
assert pair_map["edited"].is_unique
original_of = dict(zip(pair_map["edited"], pair_map["original"]))
row_of = {name: i for i, name in enumerate(filename)}
anchor = np.array([row_of[original_of[f]] if (f in original_of and original_of[f] in row_of) else i for i, f in enumerate(filename)])
_, scene = np.unique(anchor, return_inverse=True)                       # scene number of every image, 0 to 404
members = [np.where(scene == s)[0] for s in range(scene.max() + 1)]
n_scenes = len(members)
sizes = np.array([len(m) for m in members])
say(f"  {n} test images, {n_scenes} scenes: {int((sizes == 2).sum())} pairs and {int((sizes == 1).sum())} single images")
assert n_scenes == 405 and set(sizes) == {1, 2}

# The shared loader should give exactly the same thing.
sys.path.insert(0, str(HERE))
import common                                                           # noqa: E402  (the shared loader, not calibration.py)
D = common.load()
assert np.array_equal(D["people"], y) and np.array_equal(D["scene"], scene) and np.array_equal(D["funny"], funny)
for name in NAMES:
    assert str(common.RUNS[name][0]) == str(ROOT / FILES[name][0]) and np.array_equal(D["ratings"][name], ratings[name])
say("  common.load() gives the same people's ratings, runs and scenes as the raw files")


def draw_resamples(member_list, n_boot, seed):
    """Lists of image rows; each list is one resample of whole scenes, drawn with repeats."""
    rng = np.random.default_rng(seed)
    count = len(member_list)
    return [np.concatenate([member_list[s] for s in rng.integers(0, count, count)]) for _ in range(n_boot)]


DRAWS = draw_resamples(members, N_BOOT, 240)
for mine, theirs in zip(DRAWS[:5], common.scene_bootstrap(D["members"], 5)):
    assert np.array_equal(mine, theirs)
# In every resample both images of a pair are drawn equally often, so no scene is ever split.
first_of_pair = np.array([m[0] for m in members if len(m) == 2])
second_of_pair = np.array([m[1] for m in members if len(m) == 2])
for rows in DRAWS:
    counts = np.bincount(rows, minlength=n)
    assert np.array_equal(counts[first_of_pair], counts[second_of_pair])
say(f"  {N_BOOT} scene resamples (seed 240), the same ones as common.scene_bootstrap; pairs always stay together")

# =====================================================================================
# Part 2. The three parts of the MSE
# =====================================================================================
say("\nPART 2. MSE = bias^2 + scale + ranking")
SD_Y, MEAN_Y = float(np.std(y)), float(np.mean(y))                      # numpy's std divides by n: the population SD
compare("people: mean", MEAN_Y, REPORTED["people"]["mean"], 0.0001)
compare("people: population SD", SD_Y, REPORTED["people"]["sd_population"], 0.0001)
train_y = np.load(ROOT / "daniel-repo/outputs/features/siglip2_train.npz")["y"].astype(float)
TRAIN_MEAN = float(train_y.mean())
compare("training mean", TRAIN_MEAN, REPORTED["training_mean"], 0.0001)


def three_parts(p, target):
    """bias^2, scale, ranking, then the second split: not removable, wrong spread. Population SDs."""
    sd_p, sd_t = np.std(p), np.std(target)
    if sd_p < 1e-12:                                                    # the same rating for every image: no spread, no correlation
        sd_p, r = 0.0, 0.0
    else:
        r = np.corrcoef(p, target)[0, 1]
    bias2 = (np.mean(p) - np.mean(target)) ** 2
    return np.array([bias2, (sd_p - sd_t) ** 2, 2 * sd_p * sd_t * (1 - r), sd_t ** 2 * (1 - r ** 2), (sd_p - r * sd_t) ** 2]), r, sd_p


PARTS = ("bias2", "scale", "ranking", "not_removable_by_a_straight_line", "wrong_spread_for_this_r")
results["mse_parts"] = {}
worst_identity, worst_sample_sd = 0.0, 0.0
say(f"  {'run':34s} {'MSE':>6s} = {'bias^2':>6s} + {'scale':>6s} + {'ranking':>7s}   second split: {'fixed':>6s} + {'spread':>6s} + bias^2    r      SD")
for name in NAMES + ["Training-mean baseline"]:
    p = np.full(n, TRAIN_MEAN) if name == "Training-mean baseline" else ratings[name]
    mse = float(np.mean((p - y) ** 2))
    parts, r, sd_p = three_parts(p, y)
    worst_identity = max(worst_identity, abs(mse - parts[:3].sum()), abs(mse - (parts[3] + parts[4] + parts[0])))
    if sd_p > 0:                                                        # with n - 1 in the SDs the three parts do not add up to the MSE
        s_p, s_y = np.std(p, ddof=1), np.std(y, ddof=1)
        worst_sample_sd = max(worst_sample_sd, abs(mse - (parts[0] + (s_p - s_y) ** 2 + 2 * s_p * s_y * (1 - r))))
    rep = REPORTED["mse_parts"]["runs"][name]
    compare(f"MSE parts, {name}: MSE", mse, rep["mse"]["value"])
    for key, value in zip(PARTS, parts):
        compare(f"MSE parts, {name}: {key}", value, rep[key]["value"])
        compare(f"MSE parts, {name}: {key} share", value / mse, rep[key]["share_of_mse"]["value"])
    results["mse_parts"][name] = {"mse": mse, **dict(zip(PARTS, parts.tolist())), "r": float(r), "sd": float(sd_p)}
    say(f"  {name:34s} {mse:6.3f} = {parts[0]:6.3f} + {parts[1]:6.3f} + {parts[2]:7.3f}                 {parts[3]:6.3f} + {parts[4]:6.3f} + {parts[0]:5.3f}   {r:5.3f}  {sd_p:4.2f}")
say(f"  largest gap between the MSE and the sum of its parts (both splits): {worst_identity:.1e}")
say(f"  with n - 1 in the SDs the three parts miss the MSE by up to {worst_sample_sd:.4f}, so the population SD is the right one here")
assert worst_identity < 1e-12

# =====================================================================================
# Bootstrap, written as a loop over lists of drawn images
# =====================================================================================
# The folds calibration.py used: scenes dealt out in the order of a random permutation (seed 240).
perm = np.random.default_rng(240).permutation(n_scenes)
fold_of_scene = np.empty(n_scenes, int)
for position, s in enumerate(perm):
    fold_of_scene[s] = position % 10
FOLD = fold_of_scene[scene]
assert all(len(set(FOLD[m])) == 1 for m in members)
compare("images per fold", np.bincount(FOLD, minlength=10), REPORTED["checks"]["images_per_fold"], 0)


def line_from(p_train, y_train):
    """Least-squares slope and intercept for y = a + b p (one column of p per run), from means and covariances."""
    mp, my = p_train.mean(0), y_train.mean()
    slope = ((p_train - mp) * (y_train - my)[:, None]).sum(0) / ((p_train - mp) ** 2).sum(0)
    return my - slope * mp, slope


def cross_validated(p_rows, y_rows, fold_rows):
    """Fit the line on nine folds, apply it to the tenth. p_rows has one column per run."""
    out = np.empty_like(p_rows)
    for f in range(10):
        test = fold_rows == f
        a, b = line_from(p_rows[~test], y_rows[~test])
        out[test] = a + b * p_rows[test]
    return out


def cross_validated_combo(columns, y_rows, fold_rows):
    """Fit y = a + b1 x1 + b2 x2 (+ ...) on nine folds with numpy's least squares, apply to the tenth."""
    X = np.column_stack([np.ones(len(y_rows))] + list(columns))
    out = np.empty(len(y_rows))
    for f in range(10):
        test = fold_rows == f
        out[test] = X[test] @ np.linalg.lstsq(X[~test], y_rows[~test], rcond=None)[0]
    return out


def scores(pred, target):
    """r, RMSE, MAE and mean error for every column of pred."""
    e = pred - target[:, None]
    pc, tc = pred - pred.mean(0), target - target.mean()
    r = (pc * tc[:, None]).sum(0) / np.sqrt((pc ** 2).sum(0) * (tc ** 2).sum())
    return r, np.sqrt((e ** 2).mean(0)), np.abs(e).mean(0), e.mean(0)


BINS = [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 10.000001)]
which_bin = np.array([next(k for k, (lo, hi) in enumerate(BINS) if lo <= v < hi) for v in y])
COMBOS = [(name, SIGLIP) for name in FRONTIER]                          # step 5 of calibration.py
EXTRA = [("Terra (none) + Terra (medium)", (TERRA0, TERRAM)), ("Terra (none) + Terra (medium) + SigLIP 2", (TERRA0, TERRAM, SIGLIP)),
         ("Sol + Opus", (SOL, CLAUDE)), ("Sol + Opus + SigLIP 2", (SOL, CLAUDE, SIGLIP))]        # controls for part 7(e)
col = {name: k for k, name in enumerate(NAMES)}

# Point values on the test set itself.
r0, rmse0, mae0, me0 = scores(P, y)
assert np.allclose(r0, [np.corrcoef(P[:, k], y)[0, 1] for k in range(K)])
CV0 = cross_validated(P, y, FOLD)
cv_r0, cv_rmse0, cv_mae0, _ = scores(CV0, y)
a_all, b_all = line_from(P, y)
IN0 = a_all + b_all * P
_, in_rmse0, in_mae0, _ = scores(IN0, y)
for k, name in enumerate(NAMES):                                        # numpy's own line fit gives the same slope and intercept
    slope, intercept = np.polyfit(P[:, k], y, 1)
    assert abs(slope - b_all[k]) < 1e-9 and abs(intercept - a_all[k]) < 1e-9
combo0 = {name: cross_validated_combo([ratings[name], ratings[other]], y, FOLD) for name, other in COMBOS}
extra0 = {label: cross_validated_combo([ratings[c] for c in cols], y, FOLD) for label, cols in EXTRA}

say("\nrunning the bootstrap loop (10,000 resamples, lines refitted inside every resample) ...")
B = N_BOOT
boot = {key: np.empty((B, K)) for key in ("r", "rmse", "mae", "me", "sd", "mean", "cv_r", "cv_rmse", "cv_mae", "in_rmse", "in_mae", "slope")}
boot["sd_y"], boot["mean_y"], boot["base_mse"] = np.empty(B), np.empty(B), np.empty(B)
boot["combo_rmse"], boot["combo_r"], boot["combo_mae"] = np.empty((B, len(COMBOS))), np.empty((B, len(COMBOS))), np.empty((B, len(COMBOS)))
boot["weight_on_siglip2"] = np.empty((B, len(COMBOS)))                  # fitted on the whole resample, as in the note's Table 13
boot["extra_rmse"] = np.empty((B, len(EXTRA)))
boot["bin_mae"], boot["bin_me"] = np.full((B, len(BINS), K), np.nan), np.full((B, len(BINS), K), np.nan)
for b, rows in enumerate(DRAWS):
    yb, Pb, fb = y[rows], P[rows], FOLD[rows]
    boot["r"][b], boot["rmse"][b], boot["mae"][b], boot["me"][b] = scores(Pb, yb)
    boot["sd"][b], boot["mean"][b], boot["sd_y"][b], boot["mean_y"][b] = Pb.std(0), Pb.mean(0), yb.std(), yb.mean()
    boot["base_mse"][b] = np.mean((TRAIN_MEAN - yb) ** 2)
    a, slope = line_from(Pb, yb)                                        # refit on the resample itself (in-sample)
    boot["slope"][b] = slope
    _, boot["in_rmse"][b], boot["in_mae"][b], _ = scores(a + slope * Pb, yb)
    boot["cv_r"][b], boot["cv_rmse"][b], boot["cv_mae"][b], _ = scores(cross_validated(Pb, yb, fb), yb)
    for j, (name, other) in enumerate(COMBOS):
        pred = cross_validated_combo([Pb[:, col[name]], Pb[:, col[other]]], yb, fb)
        cr, crmse, cmae, _ = scores(pred[:, None], yb)
        boot["combo_r"][b, j], boot["combo_rmse"][b, j], boot["combo_mae"][b, j] = cr[0], crmse[0], cmae[0]
        boot["weight_on_siglip2"][b, j] = np.linalg.lstsq(np.column_stack([np.ones(len(yb)), Pb[:, col[name]], Pb[:, col[other]]]), yb, rcond=None)[0][2]
    for j, (label, cols) in enumerate(EXTRA):
        pred = cross_validated_combo([Pb[:, col[c]] for c in cols], yb, fb)
        boot["extra_rmse"][b, j] = np.sqrt(np.mean((pred - yb) ** 2))
    wb = which_bin[rows]
    for k_bin in range(len(BINS)):
        inside = wb == k_bin
        if inside.any():
            e = Pb[inside] - yb[inside][:, None]
            boot["bin_mae"][b, k_bin], boot["bin_me"][b, k_bin] = np.abs(e).mean(0), e.mean(0)
    if b % 2500 == 2499:
        say(f"  {b + 1} resamples done ({time.time() - T0:.0f} s)")

# ---------------- Part 2, continued: intervals of the parts ----------------
for k, name in enumerate(NAMES):
    rep = REPORTED["mse_parts"]["runs"][name]
    mse_b = boot["rmse"][:, k] ** 2
    bias2_b = (boot["mean"][:, k] - boot["mean_y"]) ** 2
    scale_b = (boot["sd"][:, k] - boot["sd_y"]) ** 2
    ranking_b = 2 * boot["sd"][:, k] * boot["sd_y"] * (1 - boot["r"][:, k])
    fixed_b = boot["sd_y"] ** 2 * (1 - boot["r"][:, k] ** 2)
    spread_b = (boot["sd"][:, k] - boot["r"][:, k] * boot["sd_y"]) ** 2
    assert np.max(np.abs(mse_b - (bias2_b + scale_b + ranking_b))) < 1e-10 and np.max(np.abs(mse_b - (fixed_b + spread_b + bias2_b))) < 1e-10
    compare(f"MSE parts, {name}: MSE interval", pct(mse_b), rep["mse"]["interval"])
    for key, draws in zip(PARTS, (bias2_b, scale_b, ranking_b, fixed_b, spread_b)):
        compare(f"MSE parts, {name}: {key} interval", pct(draws), rep[key]["interval"])
        compare(f"MSE parts, {name}: {key} share interval", pct(draws / mse_b), rep[key]["share_of_mse"]["interval"])
compare("MSE parts, baseline: MSE interval", pct(boot["base_mse"]), REPORTED["mse_parts"]["runs"]["Training-mean baseline"]["mse"]["interval"])

# =====================================================================================
# Part 3. Straight-line rescaling
# =====================================================================================
say("\nPART 3. Straight-line rescaling (RMSE)")
say(f"  {'run':34s} as given  all test  SD_y*sqrt(1-r^2)  cross-validated [95% interval]      change [95% interval]         slope b")
results["rescaling"] = {}
formula_gap = 0.0
for k, name in enumerate(NAMES):
    rep = REPORTED["rescaling"]["runs"][name]
    formula = SD_Y * np.sqrt(1 - r0[k] ** 2)
    formula_gap = max(formula_gap, abs(in_rmse0[k] - formula), float(np.max(np.abs(boot["in_rmse"][:, k] - boot["sd_y"] * np.sqrt(1 - boot["r"][:, k] ** 2)))))
    change = boot["cv_rmse"][:, k] - boot["rmse"][:, k]
    change_mae = boot["cv_mae"][:, k] - boot["mae"][:, k]
    compare(f"rescaling, {name}: RMSE as given", rmse0[k], rep["as_given"]["rmse"]["value"])
    compare(f"rescaling, {name}: RMSE as given interval", pct(boot["rmse"][:, k]), rep["as_given"]["rmse"]["interval"])
    compare(f"rescaling, {name}: MAE as given", mae0[k], rep["as_given"]["mae"]["value"])
    compare(f"rescaling, {name}: MAE as given interval", pct(boot["mae"][:, k]), rep["as_given"]["mae"]["interval"])
    compare(f"rescaling, {name}: r as given", r0[k], rep["as_given"]["pearson_r"]["value"])
    compare(f"rescaling, {name}: r as given interval", pct(boot["r"][:, k]), rep["as_given"]["pearson_r"]["interval"])
    compare(f"rescaling, {name}: slope", b_all[k], rep["in_sample"]["slope_b"]["value"])
    compare(f"rescaling, {name}: slope interval", pct(boot["slope"][:, k]), rep["in_sample"]["slope_b"]["interval"])
    compare(f"rescaling, {name}: intercept", a_all[k], rep["in_sample"]["intercept_a"]["value"])
    compare(f"rescaling, {name}: in-sample RMSE", in_rmse0[k], rep["in_sample"]["rmse"]["value"])
    compare(f"rescaling, {name}: in-sample RMSE interval", pct(boot["in_rmse"][:, k]), rep["in_sample"]["rmse"]["interval"])
    compare(f"rescaling, {name}: in-sample MAE", in_mae0[k], rep["in_sample"]["mae"]["value"])
    compare(f"rescaling, {name}: cross-validated RMSE", cv_rmse0[k], rep["cross_validated"]["rmse"]["value"])
    compare(f"rescaling, {name}: cross-validated RMSE interval", pct(boot["cv_rmse"][:, k]), rep["cross_validated"]["rmse"]["interval"])
    compare(f"rescaling, {name}: cross-validated MAE", cv_mae0[k], rep["cross_validated"]["mae"]["value"])
    compare(f"rescaling, {name}: cross-validated MAE interval", pct(boot["cv_mae"][:, k]), rep["cross_validated"]["mae"]["interval"])
    compare(f"rescaling, {name}: cross-validated r", cv_r0[k], rep["cross_validated"]["pearson_r"]["value"])
    compare(f"rescaling, {name}: change in RMSE", cv_rmse0[k] - rmse0[k], rep["change_cross_validated_minus_as_given"]["rmse"]["value"])
    compare(f"rescaling, {name}: change in RMSE interval", pct(change), rep["change_cross_validated_minus_as_given"]["rmse"]["interval"])
    compare(f"rescaling, {name}: change in MAE", cv_mae0[k] - mae0[k], rep["change_cross_validated_minus_as_given"]["mae"]["value"])
    compare(f"rescaling, {name}: change in MAE interval", pct(change_mae), rep["change_cross_validated_minus_as_given"]["mae"]["interval"])
    lo, hi = pct(boot["cv_rmse"][:, k])
    clo, chi = pct(change)
    results["rescaling"][name] = {"rmse_as_given": float(rmse0[k]), "rmse_in_sample": float(in_rmse0[k]), "rmse_cross_validated": float(cv_rmse0[k]),
                                  "rmse_cross_validated_interval": [lo, hi], "change": float(cv_rmse0[k] - rmse0[k]), "change_interval": [clo, chi],
                                  "mae_as_given": float(mae0[k]), "mae_cross_validated": float(cv_mae0[k]), "slope": float(b_all[k]), "intercept": float(a_all[k])}
    say(f"  {name:34s} {rmse0[k]:.3f}     {in_rmse0[k]:.3f}     {formula:.3f}             {cv_rmse0[k]:.3f} [{lo:.3f}, {hi:.3f}]   {cv_rmse0[k] - rmse0[k]:+.3f} [{clo:+.3f}, {chi:+.3f}]   {b_all[k]:.2f}")
say(f"  largest gap between the in-sample RMSE and SD_people x sqrt(1 - r^2), test set and all resamples: {formula_gap:.1e}")
say("  MAE as given -> cross-validated: " + "; ".join(f"{mae0[k]:.3f} -> {cv_mae0[k]:.3f}" for k in range(K)))
assert formula_gap < 1e-10


# ---------------- (c) the line fitted on validation images only ----------------
def ridge_predict(X_train, y_train, X_new, alpha=1e4):
    """The readout of the main results, written out: standardize the features, ridge with an unpenalized intercept."""
    mean, sd = X_train.mean(0), X_train.std(0)
    Z, Z_new = (X_train - mean) / sd, (X_new - mean) / sd
    beta = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (y_train - y_train.mean()))
    return y_train.mean() + Z_new @ beta


val_table = pq.read_table(ROOT / "data/validation.parquet", columns=["image", "range_ratings_mean"])
val_name = np.array([row.as_py()["path"] for row in val_table["image"]])
val_y = np.asarray(val_table["range_ratings_mean"].to_pylist(), float)
saved_val = pd.read_csv(ROOT / "daniel-repo/outputs/predictions/siglip2_ridge_validation.csv").set_index("index").loc[np.arange(len(val_y))]
assert np.allclose(saved_val["human_rating"].to_numpy(float), val_y, atol=1e-5)
siglip_val = saved_val["predicted_rating"].to_numpy(float)              # the saved validation ratings of the main pipeline, not a refit
feats = {s: np.load(ROOT / f"daniel-repo/outputs/features/siglip2_{s}.npz") for s in ("train", "validation", "test")}
refit_val = ridge_predict(feats["train"]["X"].astype(float), feats["train"]["y"].astype(float), feats["validation"]["X"].astype(float))
refit_test = ridge_predict(feats["train"]["X"].astype(float), feats["train"]["y"].astype(float), feats["test"]["X"].astype(float))
say(f"\n  SigLIP 2 readout written out by hand: largest gap to the saved validation ratings {np.max(np.abs(refit_val - siglip_val)):.1e}, to the saved test ratings {np.max(np.abs(refit_test - ratings[SIGLIP])):.1e}")
assert np.max(np.abs(refit_val - siglip_val)) < 1e-3 and np.max(np.abs(refit_test - ratings[SIGLIP])) < 1e-3
cfe = {s: np.load(ROOT / f"all-models/features/clip_{s}.npz") for s in ("train", "validation", "test")}
assert np.allclose(cfe["validation"]["y"], val_y, atol=1e-5) and np.allclose(cfe["test"]["y"], y, atol=1e-5)
clip_val = ridge_predict(cfe["train"]["X"].astype(float), cfe["train"]["y"].astype(float), cfe["validation"]["X"].astype(float))
clip_test_refit = ridge_predict(cfe["train"]["X"].astype(float), cfe["train"]["y"].astype(float), cfe["test"]["X"].astype(float))
assert np.max(np.abs(clip_test_refit - ratings[CLIP])) < 1e-3

val_sources = {CLIP: (clip_val, val_y), SIGLIP: (siglip_val, val_y)}
VAL_PRED = {}
say("  line fitted on validation images only, applied to the test ratings:")
for name, (vp, vy) in val_sources.items():
    a, b_ = line_from(vp[:, None], vy)
    pred = a[0] + b_[0] * ratings[name]
    VAL_PRED[name] = pred
    rmse_v, mae_v = float(np.sqrt(np.mean((pred - y) ** 2))), float(np.mean(np.abs(pred - y)))
    draws = np.array([np.sqrt(np.mean((pred[rows] - y[rows]) ** 2)) for rows in DRAWS])
    rep = REPORTED["rescaling"]["line_fitted_on_validation_images"]["runs"][name]
    compare(f"validation line, {name}: slope", b_[0], rep["slope_b"])
    compare(f"validation line, {name}: intercept", a[0], rep["intercept_a"])
    compare(f"validation line, {name}: RMSE", rmse_v, rep["rmse"]["value"])
    compare(f"validation line, {name}: RMSE interval", pct(draws), rep["rmse"]["interval"])
    compare(f"validation line, {name}: MAE", mae_v, rep["mae"]["value"])
    results.setdefault("validation_line", {})[name] = {"images": int(len(vy)), "slope": float(b_[0]), "intercept": float(a[0]), "rmse": rmse_v, "mae": mae_v, "rmse_interval": pct(draws)}
    say(f"    {name:20s} {len(vy)} images, slope {b_[0]:.3f}, intercept {a[0]:+.3f}: RMSE {rmse_v:.3f} [{pct(draws)[0]:.3f}, {pct(draws)[1]:.3f}], MAE {mae_v:.3f}")
for v_name, v_entry in REPORTED["rescaling"]["line_fitted_on_validation_images"]["runs"].items():
    if v_name not in val_sources:
        assert isinstance(v_entry, str) and v_entry.startswith("UNKNOWN"), v_name          # the frontier runs have no validation ratings
d_val = np.array([np.sqrt(np.mean((VAL_PRED[SIGLIP][rows] - y[rows]) ** 2)) - np.sqrt(np.mean((VAL_PRED[CLIP][rows] - y[rows]) ** 2)) for rows in DRAWS])
v_val = float(np.sqrt(np.mean((VAL_PRED[SIGLIP] - y) ** 2)) - np.sqrt(np.mean((VAL_PRED[CLIP] - y) ** 2)))
rep = REPORTED["rescaling"]["line_fitted_on_validation_images"]["differences_after_the_validation_line"]["SigLIP 2 + ridge minus CLIP + ridge"]["rmse"]
compare("validation lines: SigLIP 2 minus CLIP, RMSE", v_val, rep["value"])
compare("validation lines: SigLIP 2 minus CLIP, RMSE interval", pct(d_val), rep["interval"])
say(f"    SigLIP 2 minus CLIP after validation lines: RMSE {v_val:+.3f} [{pct(d_val)[0]:+.3f}, {pct(d_val)[1]:+.3f}]")


# =====================================================================================
# Part 4. Pairwise differences
# =====================================================================================
def boot_p(draws):
    """Two-sided bootstrap p-value, the definition calibration.py states: twice the smaller share on one side of zero."""
    draws = np.asarray(draws)
    return min(1.0, 2 * min((np.sum(draws <= 0) + 1) / (len(draws) + 1), (np.sum(draws >= 0) + 1) / (len(draws) + 1)))


def holm(p_values):
    """Holm's step-down correction: sort, multiply the j-th smallest by (m - j + 1), keep the running maximum."""
    p_values = np.asarray(p_values, float)
    m = len(p_values)
    order = np.argsort(p_values, kind="stable")
    adjusted = np.empty(m)
    highest = 0.0
    for j, i in enumerate(order):
        highest = max(highest, min(1.0, (m - j) * p_values[i]))
        adjusted[i] = highest
    return adjusted


assert np.allclose(holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])     # the textbook example (R: p.adjust(..., "holm"))

say("\nPART 4. Pairwise differences (first run minus second run), 45 comparisons")
MEASURES = {"pearson_r": ("r", r0), "rmse": ("rmse", rmse0), "mae": ("mae", mae0)}
rows_out = []
for j in range(K):
    for i in range(j + 1, K):                                           # the run lower in the table minus the run above it
        first, second = NAMES[i], NAMES[j]
        rep = REPORTED["pairwise"]["pairs"][f"{first} minus {second}"]
        for measure, (key, point) in MEASURES.items():
            draws = boot[key][:, i] - boot[key][:, j]
            value, (lo, hi) = float(point[i] - point[j]), pct(draws)
            compare(f"pairwise, {first} minus {second}, {measure}: value", value, rep[measure]["value"])
            compare(f"pairwise, {first} minus {second}, {measure}: interval", [lo, hi], rep[measure]["interval"])
            compare(f"pairwise, {first} minus {second}, {measure}: bootstrap p", boot_p(draws), rep[measure]["bootstrap_p"], 0.00006)
            assert bool(lo > 0 or hi < 0) == rep[measure]["interval_excludes_zero"]
            # the matrix (row minus column) must hold the same cell, and its mirror image
            cell = REPORTED["pairwise"]["matrix_row_minus_column"][measure][first][second]
            mirror = REPORTED["pairwise"]["matrix_row_minus_column"][measure][second][first]
            assert cell["value"] == rep[measure]["value"] and cell["interval"] == rep[measure]["interval"]
            assert abs(mirror["value"] + cell["value"]) < 1e-12 and abs(mirror["interval"][0] + cell["interval"][1]) < 1e-12 and abs(mirror["interval"][1] + cell["interval"][0]) < 1e-12
            rows_out.append({"first": first, "second": second, "measure": measure, "value": value, "lo": lo, "hi": hi, "p": boot_p(draws),
                             "excludes_zero": bool(lo > 0 or hi < 0), "reported_holm_45": rep[measure]["holm_p_45"], "reported_holm_15": rep[measure]["holm_p_15"]})
pw = pd.DataFrame(rows_out)
assert len(pw) == 45
pw["holm_45"] = holm(pw["p"].to_numpy())
pw["holm_15"] = np.nan
for measure in MEASURES:
    pick = pw["measure"] == measure
    pw.loc[pick, "holm_15"] = holm(pw.loc[pick, "p"].to_numpy())
compare("pairwise: Holm p over 45", pw["holm_45"], pw["reported_holm_45"], 0.004)
compare("pairwise: Holm p over 15", pw["holm_15"], pw["reported_holm_15"], 0.002)
summary = {m: {"excludes_zero": int(pw[pw.measure == m].excludes_zero.sum()), "holm_45_below_0.05": int((pw[pw.measure == m].holm_45 < 0.05).sum()),
               "holm_15_below_0.05": int((pw[pw.measure == m].holm_15 < 0.05).sum())} for m in MEASURES}
rep = REPORTED["pairwise"]["summary"]
for m in MEASURES:
    assert summary[m]["excludes_zero"] == rep["intervals_that_exclude_zero"][m], (m, summary[m])
    assert summary[m]["holm_45_below_0.05"] == rep["holm_p_45_below_0.05"][m] and summary[m]["holm_15_below_0.05"] == rep["holm_p_15_below_0.05"][m], (m, summary[m])
say(f"  intervals that exclude zero: {summary}")
say(f"  totals: {int(pw.excludes_zero.sum())} of 45 intervals exclude zero; Holm over 45 keeps {int((pw.holm_45 < 0.05).sum())}; Holm within each measure keeps {int((pw.holm_15 < 0.05).sum())}")
short = {CLIP: "CLIP", SIGLIP: "SigLIP 2", TERRA0: "Terra (none)", TERRAM: "Terra (medium)", SOL: "Sol", CLAUDE: "Opus"}
for first, second in [(CLAUDE, SIGLIP), (CLAUDE, SOL), (SOL, SIGLIP), (TERRA0, SIGLIP), (TERRAM, TERRA0), (SIGLIP, CLIP), (TERRAM, CLIP)]:
    cells = []
    for m in MEASURES:
        q = pw[(pw["first"] == first) & (pw["second"] == second) & (pw["measure"] == m)].iloc[0]
        cells.append(f"{m} {q.value:+.3f} [{q.lo:+.3f}, {q.hi:+.3f}] p {q.p:.4f} Holm45 {q.holm_45:.3f} Holm15 {q.holm_15:.3f}")
    say(f"  {short[first]:14s} minus {short[second]:12s} " + " | ".join(cells))
results["pairwise"] = pw.drop(columns=["reported_holm_45", "reported_holm_15"]).to_dict(orient="records")
results["pairwise_summary"] = summary
# After cross-validated rescaling (Table 10 of the note).
for j in range(K):
    for i in range(j + 1, K):
        rep = REPORTED["pairwise"]["after_cross_validated_rescaling"]["pairs"][f"{NAMES[i]} minus {NAMES[j]}"]
        compare(f"after rescaling, {NAMES[i]} minus {NAMES[j]}: RMSE", cv_rmse0[i] - cv_rmse0[j], rep["rmse"]["value"])
        compare(f"after rescaling, {NAMES[i]} minus {NAMES[j]}: RMSE interval", pct(boot["cv_rmse"][:, i] - boot["cv_rmse"][:, j]), rep["rmse"]["interval"])
        compare(f"after rescaling, {NAMES[i]} minus {NAMES[j]}: MAE", cv_mae0[i] - cv_mae0[j], rep["mae"]["value"])
        compare(f"after rescaling, {NAMES[i]} minus {NAMES[j]}: MAE interval", pct(boot["cv_mae"][:, i] - boot["cv_mae"][:, j]), rep["mae"]["interval"])

# =====================================================================================
# Part 5. Error by people's rating
# =====================================================================================
say("\nPART 5. Error by people's rating")
counts = np.bincount(which_bin, minlength=len(BINS))
compare("bins: images", counts, REPORTED["error_by_peoples_rating"]["images"], 0)
say(f"  images per bin [1,2) ... [8,10]: {counts.tolist()}; highest people's rating {y.max():.2f}, lowest {y.min():.2f}")
results["bins"] = {"images": counts.tolist(), "runs": {}}
for k, name in enumerate(NAMES):
    rep = REPORTED["error_by_peoples_rating"]["as_given"][name]
    mae_bins, me_bins, above = [], [], []
    for k_bin in range(len(BINS)):
        e = ratings[name][which_bin == k_bin] - y[which_bin == k_bin]
        mae_bins.append(float(np.abs(e).mean())); me_bins.append(float(e.mean())); above.append(int((e > 0).sum()))
        compare(f"bins, {name}, bin {k_bin}: MAE", mae_bins[-1], rep[k_bin]["mae"])
        compare(f"bins, {name}, bin {k_bin}: mean error", me_bins[-1], rep[k_bin]["mean_error"])
        compare(f"bins, {name}, bin {k_bin}: MAE interval", np.nanpercentile(boot["bin_mae"][:, k_bin, k], [2.5, 97.5]), rep[k_bin]["mae_interval"])
        compare(f"bins, {name}, bin {k_bin}: mean error interval", np.nanpercentile(boot["bin_me"][:, k_bin, k], [2.5, 97.5]), rep[k_bin]["mean_error_interval"])
        assert above[-1] == rep[k_bin]["images_rated_above_people"]
        rep_cv = REPORTED["error_by_peoples_rating"]["after_cross_validated_rescaling"][name][k_bin]
        e_cv = CV0[which_bin == k_bin, k] - y[which_bin == k_bin]
        compare(f"bins after rescaling, {name}, bin {k_bin}: MAE", np.abs(e_cv).mean(), rep_cv["mae"])
        compare(f"bins after rescaling, {name}, bin {k_bin}: mean error", e_cv.mean(), rep_cv["mean_error"])
    results["bins"]["runs"][name] = {"mae": mae_bins, "mean_error": me_bins, "rated_above_people": above}
    say(f"  {short[name]:14s} MAE " + " ".join(f"{v:5.2f}" for v in mae_bins) + "   mean error " + " ".join(f"{v:+5.2f}" for v in me_bins) + f"   rated above people in the top bin: {above[-1]} of {counts[-1]}")
assert not np.isnan(boot["bin_mae"]).any()                              # no bin was ever empty in a resample
low, high = y < 3, y >= 7
say(f"  ridge models: images below 3 rated above people: CLIP {int((ratings[CLIP][low] > y[low]).sum())}, SigLIP 2 {int((ratings[SIGLIP][low] > y[low]).sum())} of {int(low.sum())}; "
    f"images at 7 or more rated below people: CLIP {int((ratings[CLIP][high] < y[high]).sum())}, SigLIP 2 {int((ratings[SIGLIP][high] < y[high]).sum())} of {int(high.sum())}")
# What the binning alone produces: for a rating with correlation r and spread SD, the expected error at people's rating v is
# bias + (r SD / SD_people - 1)(v - mean of people). Its slope is negative for every run here.
say("  slope of the error against people's rating implied by r and the spreads (r x SD_run / SD_people - 1): " + ", ".join(f"{short[name]} {r0[k] * P[:, k].std() / SD_Y - 1:+.2f}" for k, name in enumerate(NAMES)))

# =====================================================================================
# Part 6. Combining a frontier run with SigLIP 2
# =====================================================================================
say("\nPART 6. Adding the SigLIP 2 rating to a frontier run (cross-validated, same folds)")
results["combining"] = {}
for j, (name, other) in enumerate(COMBOS):
    k = col[name]
    cr, crmse, cmae, _ = scores(combo0[name][:, None], y)
    rep = REPORTED["combining"]["runs"][name]
    d_rmse, d_r = boot["combo_rmse"][:, j] - boot["cv_rmse"][:, k], boot["combo_r"][:, j] - boot["cv_r"][:, k]
    compare(f"combining, {name}: RMSE with SigLIP 2", crmse[0], rep["with_siglip2"]["rmse"]["value"])
    compare(f"combining, {name}: RMSE with SigLIP 2 interval", pct(boot["combo_rmse"][:, j]), rep["with_siglip2"]["rmse"]["interval"])
    compare(f"combining, {name}: r with SigLIP 2", cr[0], rep["with_siglip2"]["pearson_r"]["value"])
    compare(f"combining, {name}: change in RMSE", crmse[0] - cv_rmse0[k], rep["change_with_siglip2_minus_alone"]["rmse"]["value"])
    compare(f"combining, {name}: change in RMSE interval", pct(d_rmse), rep["change_with_siglip2_minus_alone"]["rmse"]["interval"])
    compare(f"combining, {name}: change in r", cr[0] - cv_r0[k], rep["change_with_siglip2_minus_alone"]["pearson_r"]["value"])
    compare(f"combining, {name}: change in r interval", pct(d_r), rep["change_with_siglip2_minus_alone"]["pearson_r"]["interval"])
    X = np.column_stack([np.ones(n), ratings[name], ratings[other]])
    weights = np.linalg.lstsq(X, y, rcond=None)[0]
    compare(f"combining, {name}: weight on SigLIP 2", weights[2], rep["weights_fitted_on_all_test_images"]["siglip2_b2"]["value"])
    compare(f"combining, {name}: weight on the run", weights[1], rep["weights_fitted_on_all_test_images"]["frontier_b1"]["value"])
    compare(f"combining, {name}: weight on SigLIP 2, interval", pct(boot["weight_on_siglip2"][:, j]), rep["weights_fitted_on_all_test_images"]["siglip2_b2"]["interval"])
    results["combining"][name] = {"rmse_alone": float(cv_rmse0[k]), "rmse_with_siglip2": float(crmse[0]), "change_rmse": float(crmse[0] - cv_rmse0[k]), "change_rmse_interval": pct(d_rmse),
                                  "change_r": float(cr[0] - cv_r0[k]), "change_r_interval": pct(d_r), "weight_on_run": float(weights[1]), "weight_on_siglip2": float(weights[2]),
                                  "weight_on_siglip2_interval": pct(boot["weight_on_siglip2"][:, j])}
    say(f"  {short[name]:14s} RMSE {cv_rmse0[k]:.3f} -> {crmse[0]:.3f}, change {crmse[0] - cv_rmse0[k]:+.3f} [{pct(d_rmse)[0]:+.3f}, {pct(d_rmse)[1]:+.3f}]; "
        f"change in r {cr[0] - cv_r0[k]:+.3f} [{pct(d_r)[0]:+.3f}, {pct(d_r)[1]:+.3f}]; weights: run {weights[1]:.2f}, SigLIP 2 {weights[2]:.2f} "
        f"[{pct(boot['weight_on_siglip2'][:, j])[0]:.2f}, {pct(boot['weight_on_siglip2'][:, j])[1]:.2f}]")

# =====================================================================================
# Part 7. Checks that go beyond calibration.py
# =====================================================================================
say("\nPART 7(a). Other ways of dealing the scenes into folds (a different procedure from calibration.py's)")
other_rng = np.random.default_rng(20261210)
other = []
for _ in range(100):
    # give every scene a random number and cut the sorted list into 10 nearly equal runs
    order = np.argsort(other_rng.random(n_scenes))
    f_scene = np.empty(n_scenes, int)
    for f, chunk in enumerate(np.array_split(order, 10)):
        f_scene[chunk] = f
    other.append(scores(cross_validated(P, y, f_scene[scene]), y)[1])
other = np.array(other)
# leave one scene out: the most folds possible
loo = np.empty_like(P)
tot_n, sum_p, sum_y, sum_pp, sum_py = n, P.sum(0), y.sum(), (P ** 2).sum(0), (P * y[:, None]).sum(0)
for m in members:
    nn = tot_n - len(m)
    sp, sy, spp, spy = sum_p - P[m].sum(0), sum_y - y[m].sum(), sum_pp - (P[m] ** 2).sum(0), sum_py - (P[m] * y[m][:, None]).sum(0)
    slope = (spy - sp * sy / nn) / (spp - sp ** 2 / nn)
    loo[m] = (sy / nn - slope * sp / nn) + slope * P[m]
loo_rmse = scores(loo, y)[1]
results["other_folds"] = {}
for k, name in enumerate(NAMES):
    results["other_folds"][name] = {"lowest": float(other[:, k].min()), "mean": float(other[:, k].mean()), "highest": float(other[:, k].max()), "leave_one_scene_out": float(loo_rmse[k]), "reported": float(cv_rmse0[k])}
    say(f"  {short[name]:14s} reported {cv_rmse0[k]:.3f}; 100 other 10-fold splits: {other[:, k].min():.3f} to {other[:, k].max():.3f} (mean {other[:, k].mean():.3f}); leave one scene out: {loo_rmse[k]:.3f}")

say("\nPART 7(b). After a straight-line rescaling the RMSE is fixed by r")
say("  RMSE after the best line = SD_people x sqrt(1 - r^2). So ordering runs by rescaled RMSE is ordering them by r, by construction.")
for k, name in enumerate(NAMES):
    say(f"  {short[name]:14s} r {r0[k]:.3f} -> formula {SD_Y * np.sqrt(1 - r0[k] ** 2):.3f}; cross-validated {cv_rmse0[k]:.3f} (gap {cv_rmse0[k] - SD_Y * np.sqrt(1 - r0[k] ** 2):+.4f})")
signs_agree = float(np.mean(np.sign(boot["cv_rmse"][:, col[CLAUDE]] - boot["cv_rmse"][:, col[SIGLIP]]) == -np.sign(boot["r"][:, col[CLAUDE]] - boot["r"][:, col[SIGLIP]])))
corr_draws = float(np.corrcoef(boot["cv_rmse"][:, col[CLAUDE]] - boot["cv_rmse"][:, col[SIGLIP]], boot["r"][:, col[CLAUDE]] - boot["r"][:, col[SIGLIP]])[0, 1])
say(f"  across resamples, the Opus minus SigLIP 2 difference in rescaled RMSE and the difference in r correlate {corr_draws:+.3f}; their signs are opposite in {100 * signs_agree:.1f}% of resamples")
results["rescaled_rmse_is_a_function_of_r"] = {"correlation_of_resampled_differences_opus_minus_siglip2": corr_draws}

say("\nPART 7(c). Other bootstrap seeds for the calls near zero (10,000 scene resamples each)")
watch = [(CLAUDE, SIGLIP, "rmse"), (TERRAM, CLIP, "r"), (CLAUDE, SOL, "r"), (CLAUDE, SOL, "rmse"), (CLAUDE, SOL, "mae"), (TERRA0, SIGLIP, "r"), (CLAUDE, SIGLIP, "mae")]
seed_results = {f"{short[a]} minus {short[b_]}, {m}": [] for a, b_, m in watch}
for seed in (1, 2, 3, 4, 5):
    stats = {"r": np.empty((N_BOOT, K)), "rmse": np.empty((N_BOOT, K)), "mae": np.empty((N_BOOT, K))}
    for b, rows in enumerate(draw_resamples(members, N_BOOT, seed)):
        stats["r"][b], stats["rmse"][b], stats["mae"][b], _ = scores(P[rows], y[rows])
    for a, b_, m in watch:
        draws = stats[m][:, col[a]] - stats[m][:, col[b_]]
        seed_results[f"{short[a]} minus {short[b_]}, {m}"].append(pct(draws) + [boot_p(draws)])
for label, rows_ in seed_results.items():
    rows_ = np.array(rows_)
    say(f"  {label:34s} lower end {rows_[:, 0].min():+.4f} to {rows_[:, 0].max():+.4f}; upper end {rows_[:, 1].min():+.4f} to {rows_[:, 1].max():+.4f}; p {rows_[:, 2].min():.4f} to {rows_[:, 2].max():.4f}")
results["other_seeds"] = {k_: np.array(v).tolist() for k_, v in seed_results.items()}

say("\nPART 7(d). Near-copies inside the test set that the pair map does not list (SigLIP 2 features)")
Xs = feats["test"]["X"].astype(float)
Xs /= np.linalg.norm(Xs, axis=1, keepdims=True)
S = Xs @ Xs.T
pair_sims = np.array([S[m[0], m[1]] for m in members if len(m) == 2])
S[scene[:, None] == scene[None, :]] = -1                               # ignore an image's own scene
found = [(i, j, S[i, j]) for i in range(n) for j in range(i + 1, n) if S[i, j] > 0.90]
say(f"  similarity inside the 301 listed pairs: median {np.median(pair_sims):.3f}. Image pairs from different scenes above 0.90: {len(found)}")
for i, j, s in found:
    say(f"    {filename[i]} (people {y[i]:.2f}, scene of {int(sizes[scene[i]])}) and {filename[j]} (people {y[j]:.2f}, scene of {int(sizes[scene[j]])}): similarity {s:.3f}")
merged = scene.copy()
for i, j, _ in found:
    merged[merged == merged[j]] = merged[i]
_, merged = np.unique(merged, return_inverse=True)
merged_members = [np.where(merged == s)[0] for s in range(merged.max() + 1)]
stats = {"r": np.empty((N_BOOT, K)), "rmse": np.empty((N_BOOT, K)), "mae": np.empty((N_BOOT, K))}
for b, rows in enumerate(draw_resamples(merged_members, N_BOOT, 240)):
    stats["r"][b], stats["rmse"][b], stats["mae"][b], _ = scores(P[rows], y[rows])
say(f"  with those merged ({len(merged_members)} scenes instead of {n_scenes}), the same intervals:")
results["merged_scenes"] = {"scenes": len(merged_members), "pairs_found": [[str(filename[i]), str(filename[j]), float(s)] for i, j, s in found]}
for a, b_, m in [(CLAUDE, SIGLIP, "r"), (CLAUDE, SIGLIP, "rmse"), (CLAUDE, SOL, "r"), (TERRA0, SIGLIP, "r")]:
    before = pct(boot[m][:, col[a]] - boot[m][:, col[b_]])
    after = pct(stats[m][:, col[a]] - stats[m][:, col[b_]])
    results["merged_scenes"][f"{short[a]} minus {short[b_]}, {m}"] = {"before": before, "after": after}
    say(f"    {short[a]} minus {short[b_]}, {m}: [{before[0]:+.3f}, {before[1]:+.3f}] with 405 scenes, [{after[0]:+.3f}, {after[1]:+.3f}] merged")

say("\nPART 7(e). Is the gain from adding SigLIP 2 special, or does any second rating help?")
say("  Cross-validated RMSE on the same folds. 'Change' is against the first run rescaled alone, or against the two-run combination for the three-run rows.")
results["second_rating_control"] = {}
ex_rmse0 = {label: float(np.sqrt(np.mean((extra0[label] - y) ** 2))) for label, _ in EXTRA}
ex_col = {label: j for j, (label, _) in enumerate(EXTRA)}
against = [("Terra (none) + Terra (medium)", "alone", TERRA0), ("Terra (none) + Terra (medium)", "alone", TERRAM),
           ("Terra (none) + Terra (medium) + SigLIP 2", "extra", "Terra (none) + Terra (medium)"),
           ("Sol + Opus", "alone", SOL), ("Sol + Opus", "alone", CLAUDE), ("Sol + Opus + SigLIP 2", "extra", "Sol + Opus")]
for label, kind, ref in against:
    ref_point = cv_rmse0[col[ref]] if kind == "alone" else ex_rmse0[ref]
    ref_boot = boot["cv_rmse"][:, col[ref]] if kind == "alone" else boot["extra_rmse"][:, ex_col[ref]]
    d = boot["extra_rmse"][:, ex_col[label]] - ref_boot
    results["second_rating_control"][f"{label}, against {short.get(ref, ref)}"] = {"rmse": ex_rmse0[label], "reference_rmse": float(ref_point), "change": float(ex_rmse0[label] - ref_point), "change_interval": pct(d)}
    say(f"  {label:42s} RMSE {ex_rmse0[label]:.3f}; change {ex_rmse0[label] - ref_point:+.3f} [{pct(d)[0]:+.3f}, {pct(d)[1]:+.3f}] against {short.get(ref, ref)} ({ref_point:.3f})")
say("  correlation between two runs' ratings: " + ", ".join(f"{short[a]} and {short[b_]} {np.corrcoef(ratings[a], ratings[b_])[0, 1]:.2f}" for a, b_ in [(TERRA0, TERRAM), (SOL, CLAUDE), (TERRA0, SIGLIP), (CLAUDE, SIGLIP), (CLIP, SIGLIP)]))

say("\nPART 7(g). Dan's API runs, from the numbers in final-report/notes/claims_and_dan_numbers.md")
DAN = {"GPT-6.1 Terra (no reasoning)": (1.756, 0.601, -0.435), "GPT-6.1 Terra (medium reasoning)": (1.797, 0.578, -0.618), "GPT-6.2 Sol": (1.597, 0.635, -0.332)}
for name, (rmse_d, r_d, me_d) in DAN.items():
    after = SD_Y * np.sqrt(1 - r_d ** 2)
    rep = REPORTED["dans_api_runs_from_his_reported_numbers"]["runs"][name]
    compare(f"Dan's runs, {name}: RMSE after the best line", after, rep["rmse_after_best_straight_line"])
    compare(f"Dan's runs, {name}: bias^2 share", me_d ** 2 / rmse_d ** 2, rep["bias2_share_of_mse"])
    k = col[name]
    say(f"  {short[name]:14s} Dan: RMSE {rmse_d:.3f}, after the best line {after:.3f}, bias^2 {100 * me_d ** 2 / rmse_d ** 2:.0f}% of MSE | rerun here: {rmse0[k]:.3f}, {in_rmse0[k]:.3f} | "
        f"gap as given {rmse0[k] - rmse_d:+.3f}, after the line {in_rmse0[k] - after:+.3f}")

say("\nPART 7(h). Validation lines: adding the uncertainty of the line itself")
say("  calibration.py resamples test scenes with the line held fixed. Here the validation scenes behind the line are resampled too, and the line is refitted each time.")
_, val_scene = np.unique(np.array([original_of.get(f, f) for f in val_name]), return_inverse=True)
val_members = [np.where(val_scene == s)[0] for s in range(val_scene.max() + 1)]
rng_h = np.random.default_rng(7)
fixed_s = line_from(siglip_val[:, None], val_y)
both_ways = np.empty((N_BOOT, 2))
for b in range(N_BOOT):
    t = np.concatenate([members[s] for s in rng_h.integers(0, n_scenes, n_scenes)])
    vs_rows = np.concatenate([val_members[s] for s in rng_h.integers(0, len(val_members), len(val_members))])
    new_s = line_from(siglip_val[vs_rows][:, None], val_y[vs_rows])
    err = lambda line, p: np.sqrt(np.mean((line[0][0] + line[1][0] * p[t] - y[t]) ** 2))
    both_ways[b] = [err(fixed_s, ratings[SIGLIP]), err(new_s, ratings[SIGLIP])]
results["validation_line_with_line_uncertainty"] = {"siglip2_line_fixed": pct(both_ways[:, 0]), "siglip2_line_resampled": pct(both_ways[:, 1])}
say(f"  SigLIP 2: [{pct(both_ways[:, 0])[0]:.3f}, {pct(both_ways[:, 0])[1]:.3f}] line fixed; [{pct(both_ways[:, 1])[0]:.3f}, {pct(both_ways[:, 1])[1]:.3f}] line resampled too ({len(val_members)} validation scenes)")

# =====================================================================================
# Summary of the comparison with calibration.json
# =====================================================================================
failed = [(label, gap) for label, gap, ok in comparisons if not ok]
largest = max(gap for _, gap, _ in comparisons)
say(f"\nCOMPARISON WITH calibration.json: {len(comparisons)} numbers or intervals compared; largest gap {largest:.4f}; outside tolerance: {len(failed)}")
for label, gap in failed:
    say(f"  DIFFERENT: {label} (gap {gap:.4f})")
results["comparison"] = {"compared": len(comparisons), "largest_gap": largest, "outside_tolerance": [list(f) for f in failed]}
say(f"done in {time.time() - T0:.0f} s")

if "--save" in sys.argv:
    target = Path(sys.argv[sys.argv.index("--save") + 1])
    target.write_text(json.dumps(results, indent=2, default=float))
    say(f"saved {target}")
