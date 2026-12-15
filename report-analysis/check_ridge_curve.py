"""Independent check of ridge_curve.py.

ridge_curve.py describes the ridge readout: how many labelled images it needs (learning curve),
how much its test score depends on the penalty, how much the score moves when the training set
is redrawn, whether simple alternatives do better, and whether joining the two encoders helps.
This script recomputes its numbers with separate code and compares them with
out/ridge_curve.json. It imports nothing from ridge_curve.py.

Terms (as in ridge_curve.py):
  readout   the small model fitted on a frozen encoder's features: standardize each feature
            (subtract the training mean, divide by the training SD), then ridge regression.
  penalty   the ridge setting called alpha. A larger alpha pulls the weights harder toward zero.
  nine values   the main pipeline's alphas, 0.001, 0.01, ... 100,000.
  finer grid    33 alphas over the same range, a quarter of a factor-of-ten step apart.
  RMSE, MAE     root mean squared error and mean absolute error, in rating points.
  r             Pearson correlation between predicted ratings and people's mean ratings.
  SD            standard deviation (n - 1 in the denominator unless stated).
  scene         an original image together with its edited copy; an unpaired image is its own scene.
  resample      a data set of the same size drawn at random with repeats allowed (a bootstrap).

What is done differently here, so that a shared mistake is unlikely:
  - The data are read from the raw files (the three data files, the feature files, the pair map).
    Scenes are built by linking pair members (union-find). Only then are they compared with the
    shared loader common.py.
  - Ridge is solved through a singular value decomposition of the standardized training matrix
    (ridge_curve.py decomposes the table of products between features). Both are compared with
    the plain scikit-learn pipeline.
  - Ridge on principal components is written in closed form from the same decomposition.
    Nearest neighbours is written in numpy. The funny-or-not classifier is fitted with my own
    Newton solver (ridge_curve.py uses scikit-learn for all three).
  - Each headline number is recomputed twice: once on the same random subsets and resamples
    (same seeds, so the numbers must agree almost exactly), and once on fresh ones (different
    seeds, so they should agree within chance error).
  - Intervals over test images: once with the shared scene resampler and seed (must agree to
    0.001), once with my own resampler and seed (should agree to about 0.005).

Extra checks go beyond the brief. They are marked "EXTRA":
  a. feature rows against the images: a sample of images is encoded again with the cached
     encoders and matched to the saved rows (only with --encode N);
  b. is the bootstrap SD a fair estimate of the spread across separate training sets? Random
     halves of the training set are two separate sets of 1,068 images. Their spread is compared
     with the bootstrap's estimate at that size;
  c. the smallest training sets without any help from the validation set: penalty chosen inside
     the subset, compared with the subset's own mean rating as the baseline;
  d. is the finer grid's gain over the nine values larger than chance (paired interval)?
  e. does the fit on all 2,136 images beat every subset of 1,600?
  f. how wide the middle 95% of the training resamples is around the real fit.

Run from anywhere (about six minutes; --quick skips the fresh draws and extras, about three):
  humor-interim/.venv/bin/python humor-interim/report-analysis/check_ridge_curve.py
Prints to the screen. Writes no file unless --json PATH is given.
"""
import argparse
import csv
import json
import os
import time
import warnings
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import expit
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import load, scene_bootstrap          # the shared loader: used to confirm my loading and to redraw the same test scenes

parser = argparse.ArgumentParser()
parser.add_argument("--json", default=None, help="optional path for a JSON copy of the comparison (nothing is written without it)")
parser.add_argument("--quick", action="store_true", help="skip the fresh draws and the extra checks")
parser.add_argument("--fresh-subsets", type=int, default=100, help="fresh random subsets per training-set size")
parser.add_argument("--fresh-resamples", type=int, default=400, help="fresh resamples of the training set")
parser.add_argument("--halvings", type=int, default=200, help="random splits of the training set into separate parts (extra b)")
parser.add_argument("--encode", type=int, default=0, help="extra a: encode this many images per split again and match them to the saved feature rows")
args = parser.parse_args()

T0 = time.time()
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
THEIRS = json.loads((HERE / "out" / "ridge_curve.json").read_text())

SPLITS = {"train": ROOT / "data/train.parquet", "validation": ROOT / "data/validation.parquet", "test": ROOT / "pairs/sources/test.parquet"}
FEATURES = {"SigLIP 2": "daniel-repo/outputs/features/siglip2_{}.npz", "CLIP": "all-models/features/clip_{}.npz"}
CHECKPOINT = {"SigLIP 2": "google/siglip2-base-patch16-224", "CLIP": "openai/clip-vit-base-patch32"}
SAVED_RATINGS = {"SigLIP 2": ROOT / "daniel-repo/outputs/predictions/siglip2_ridge_test.csv", "CLIP": ROOT / "all-models/predictions/clip_ridge_test.csv"}
ENCODERS = ["SigLIP 2", "CLIP"]
JOINED = "SigLIP 2 and CLIP joined"
NAMES = ENCODERS + [JOINED]
FINE = 10.0 ** (np.arange(33) / 4 - 3)            # 0.001, 0.00178, ... 100,000
NINE = np.arange(0, 33, 4)                        # where 0.001, 0.01, ... 100,000 sit in FINE
GRIDS = {"nine_values": NINE, "finer_grid": np.arange(33)}
SIZES = [25, 50, 100, 200, 400, 800, 1600]
KNOWN = {"SigLIP 2": (1.331, 1.633, 0.528), "CLIP": (1.355, 1.659, 0.507)}      # MAE, RMSE, r of the main table
PAPER_BEST = 1.68

ROWS = []          # every comparison: (section, label, theirs, mine, allowed difference, agrees)


def say(text=""):
    print(text, flush=True)


def head(title):
    say(f"\n[{time.time() - T0:5.0f} s] ===== {title}")


def compare(section, label, theirs, mine, allowed):
    """Record one comparison of a number from ridge_curve.json with my number."""
    ok = bool(abs(float(theirs) - float(mine)) <= allowed)
    ROWS.append({"section": section, "label": label, "theirs": float(theirs), "mine": float(mine), "allowed": allowed, "agrees": ok})
    return ok


def compare_same(section, label, theirs, mine):
    """Record one comparison of two things that must be identical (a count, a setting)."""
    ok = theirs == mine
    ROWS.append({"section": section, "label": label, "theirs": str(theirs), "mine": str(mine), "allowed": 0, "agrees": ok})
    return ok


def report(section):
    rows = [r for r in ROWS if r["section"] == section]
    bad = [r for r in rows if not r["agrees"]]
    worst = max((abs(r["theirs"] - r["mine"]) for r in rows if isinstance(r["theirs"], float)), default=0.0)
    say(f"   compared {len(rows)} numbers with ridge_curve.json: {len(rows) - len(bad)} agree, {len(bad)} differ (largest difference {worst:.2g})")
    for r in bad:
        say(f"      DIFFERENT  {r['label']}: theirs {r['theirs']}, mine {r['mine']} (allowed {r['allowed']})")


# ---------------------------------------------------------------- scores
def rmse(p, y):
    return float(np.sqrt(np.mean((p - y) ** 2)))


def mae(p, y):
    return float(np.mean(np.abs(p - y)))


def corr(p, y):
    a, b = p - p.mean(), y - y.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def rmse_cols(P, y):
    """RMSE of every column of P (one column per alpha)."""
    return np.sqrt(((P - y[:, None]) ** 2).mean(0))


def sd(v):
    return float(np.std(np.asarray(v, float), ddof=1))


def alpha_tally(chosen):
    """How often each alpha was chosen, as {alpha rounded to 6 figures: count}."""
    values, counts = np.unique(np.round(np.asarray(chosen, float), 10), return_counts=True)
    return {float(f"{a:.6g}"): int(c) for a, c in zip(values, counts)}


def their_tally(d):
    return {float(f"{float(k):.6g}"): int(v) for k, v in d.items()}


# ---------------------------------------------------------------- the readout, my way
def ridge_path(Xtr, ytr, others, alphas=FINE, route="svd"):
    """Standardize, then ridge for every alpha at once. Returns one array per matrix in others, with one column per alpha.

    route "svd": singular value decomposition of the standardized training matrix Z = U S V'.
                 The ridge weights are V diag(s / (s^2 + alpha)) U'(y - mean of y).
    route "gram": the same solution from the eigenvalues of Z'Z (or of ZZ' when there are fewer
                 images than features). Faster for the larger feature sets. Used where many
                 refits are needed, after it has been checked against route "svd".
    """
    mu, scale = Xtr.mean(0), Xtr.std(0)
    scale = np.where(scale == 0, 1.0, scale)
    Z, y0, a = (Xtr - mu) / scale, ytr.mean(), np.asarray(alphas, float)
    yc = ytr - y0
    if route == "svd":
        U, s, Vt = np.linalg.svd(Z, full_matrices=False)
        coef = Vt.T @ ((s[:, None] / (s[:, None] ** 2 + a[None, :])) * (U.T @ yc)[:, None])
    else:
        n, p = Z.shape
        if p <= n:
            lam, V = np.linalg.eigh(Z.T @ Z)
            coef = V @ ((V.T @ (Z.T @ yc))[:, None] / (lam[:, None] + a[None, :]))
        else:
            lam, U = np.linalg.eigh(Z @ Z.T)
            coef = Z.T @ (U @ ((U.T @ yc)[:, None] / (lam[:, None] + a[None, :])))
    return [((X - mu) / scale) @ coef + y0 for X in others]


def pick(val_curve, positions):
    """Position in FINE of the alpha with the lowest validation RMSE among positions. A tie goes to the smaller alpha."""
    return int(positions[np.argmin(val_curve[positions])])


def scikit_pipeline(alpha):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


# ---------------------------------------------------------------- 0. loading, my way
head("0. Loading and alignment")


def read_split(split):
    t = pq.read_table(SPLITS[split], columns=["image.path", "range_ratings_mean", "binary_rating"])
    return t.column("path").to_pylist(), np.array(t.column("range_ratings_mean").to_pylist(), float), np.array(t.column("binary_rating").to_pylist()) == 1


with open(ROOT / "pairs/sources/mod2org.csv", newline="") as handle:
    PAIR_MAP = [tuple(row[:2]) for row in csv.reader(handle) if row]          # (edited file, original file)


def scenes_of(names):
    """Scene number of every image: images linked by a row of the pair map share a scene (union-find)."""
    row = {n: i for i, n in enumerate(names)}
    parent = list(range(len(names)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pairs = 0
    for edited, original in PAIR_MAP:
        if edited in row and original in row:
            pairs += 1
            a, b = find(row[edited]), find(row[original])
            if a != b:
                parent[max(a, b)] = min(a, b)
    _, scene = np.unique([find(i) for i in range(len(names))], return_inverse=True)
    return scene, pairs


DATA = {}
for split in SPLITS:
    names, y, funny = read_split(split)
    scene, pairs = scenes_of(names)
    DATA[split] = {"names": names, "y": y, "funny": funny, "scene": scene, "pairs": pairs}
ytr, yva, yte = DATA["train"]["y"], DATA["validation"]["y"], DATA["test"]["y"]
n_train = len(ytr)

where = {}
for split in SPLITS:
    for n in DATA[split]["names"]:
        assert n not in where, f"{n} is in two splits"
        where[n] = split
crossing = sum(1 for e, o in PAIR_MAP if e in where and o in where and where[e] != where[o])
say(f"   images: " + ", ".join(f"{s} {len(DATA[s]['y'])}" for s in SPLITS) + f"; pair-map rows {len(PAIR_MAP)}; pairs split across two splits: {crossing}")
assert crossing == 0
for split in SPLITS:
    t = THEIRS["checks"]["scenes"][split]
    compare_same("0", f"{split}: images", t["images"], len(DATA[split]["y"]))
    compare_same("0", f"{split}: pairs", t["pairs"], DATA[split]["pairs"])
    compare_same("0", f"{split}: scenes", t["scenes"], int(DATA[split]["scene"].max() + 1))
    f = THEIRS["checks"]["funny_label"][split]
    compare_same("0", f"{split}: funny images", f["funny"], int(DATA[split]["funny"].sum()))
    compare("0", f"{split}: mean rating of funny images", f["mean_rating_funny"], DATA[split]["y"][DATA[split]["funny"]].mean(), 2e-6)
    compare("0", f"{split}: mean rating of not-funny images", f["mean_rating_not_funny"], DATA[split]["y"][~DATA[split]["funny"]].mean(), 2e-6)

X32, X = {}, {}
for enc, pattern in FEATURES.items():
    X32[enc], X[enc] = {}, {}
    for split in SPLITS:
        z = np.load(ROOT / pattern.format(split))
        assert z["X"].shape[0] == len(DATA[split]["y"]) and (z["index"] == np.arange(len(DATA[split]["y"]))).all(), f"{enc} {split}: rows are not 0, 1, 2, ..."
        gap = float(np.abs(z["y"].astype(float) - DATA[split]["y"]).max())
        assert gap < 1e-5, f"{enc} {split}: ratings saved with the features differ from the data file by {gap}"
        assert np.isfinite(z["X"]).all()
        X32[enc][split] = (z["X"], z["y"])
        X[enc][split] = z["X"].astype(np.float64)
X[JOINED] = {s: np.hstack([X["SigLIP 2"][s], X["CLIP"][s]]) for s in SPLITS}
say("   feature files: rows are numbered 0, 1, 2, ... and the ratings saved with them equal the data files' ratings (both encoders, three splits)")
say(f"   note: only {len(np.unique(ytr))} different rating values among {n_train} training images, so equal ratings alone cannot prove the row order. Extra a (--encode) tests the order directly.")

# my test rows against the shared loader
D = load()
assert np.allclose(D["people"], yte, atol=1e-9) and (D["funny"] == DATA["test"]["funny"]).all() and list(D["rows"].filename) == DATA["test"]["names"]
mine_groups = {frozenset(np.where(DATA["test"]["scene"] == k)[0].tolist()) for k in range(DATA["test"]["scene"].max() + 1)}
assert mine_groups == {frozenset(m.tolist()) for m in D["members"]}, "my test scenes differ from common.py's"
say(f"   my test rows, funny labels and {len(mine_groups)} scenes are the same as common.py's")
report("0")

# resamples of test scenes: the shared ones (same as paper_numbers.py and ridge_curve.py) and my own
SHARED_ROWS = list(scene_bootstrap(D["members"], 10000, seed=240))


def my_scene_weights(scene, n_boot, seed):
    """My own scene resampler: how many times each image is drawn in each resample (whole scenes drawn with repeats)."""
    k = int(scene.max() + 1)
    counts = np.random.default_rng(seed).multinomial(k, np.full(k, 1.0 / k), size=n_boot)
    return counts[:, scene].astype(float)


W_MINE = my_scene_weights(DATA["test"]["scene"], 10000, seed=20261210)


def shared_draws(P):
    """RMSE, MAE and r of every column of P (one column per set of ratings) in every shared resample. Plain row gathering."""
    out = {k: np.empty((len(SHARED_ROWS), P.shape[1])) for k in ("rmse", "mae", "r")}
    for b, rows in enumerate(SHARED_ROWS):
        Q, y = P[rows], yte[rows]
        E = Q - y[:, None]
        out["rmse"][b], out["mae"][b] = np.sqrt((E ** 2).mean(0)), np.abs(E).mean(0)
        Qc, yc = Q - Q.mean(0), y - y.mean()
        out["r"][b] = (Qc * yc[:, None]).sum(0) / np.sqrt((Qc ** 2).sum(0) * (yc @ yc))
    return out


def my_draws(P, W=None, y=None):
    """The same three scores from my own resamples, computed from draw counts."""
    W = W_MINE if W is None else W
    y = yte if y is None else y
    n = W.sum(1, keepdims=True)
    E = P - y[:, None]
    mp, my = W @ P / n, W @ y[:, None] / n
    cov = W @ (P * y[:, None]) / n - mp * my
    with np.errstate(invalid="ignore", divide="ignore"):
        r = cov / np.sqrt((W @ P ** 2 / n - mp ** 2) * (W @ (y ** 2)[:, None] / n - my ** 2))
    return {"rmse": np.sqrt(W @ E ** 2 / n), "mae": W @ np.abs(E) / n, "r": r}


def ends(v):
    return [float(x) for x in np.percentile(v, [2.5, 97.5])]


def compare_interval(section, label, theirs, shared, mine, slack=0.0):
    """Interval ends in ridge_curve.json are rounded to 0.001. slack allows for a readout that I fit with a different solver."""
    for i, side in enumerate(("low", "high")):
        compare(section, f"{label}: {side} end, same resamples", theirs[i], shared[i], 0.0011 + slack)
        compare(section, f"{label}: {side} end, my resamples", theirs[i], mine[i], 0.006 + slack)


# ---------------------------------------------------------------- 1. the main pipeline again
head("1. The main pipeline, as it was run (32-bit features, nine values, scikit-learn)")
MAIN = {}
for enc in ENCODERS:
    (Xa, ya), (Xb, yb), (Xc, yc) = (X32[enc][s] for s in SPLITS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        val = [rmse(scikit_pipeline(a).fit(Xa, ya).predict(Xb).astype(float), yb.astype(float)) for a in FINE[NINE]]
        best = float(FINE[NINE][int(np.argmin(val))])
        p = scikit_pipeline(best).fit(Xa, ya).predict(Xc).astype(float)
    got = (round(mae(p, yte), 3), round(rmse(p, yte), 3), round(corr(p, yte), 3))
    saved = pd.read_csv(SAVED_RATINGS[enc]).sort_values("index").predicted_rating.to_numpy(float)
    MAIN[enc] = p
    say(f"   {enc}: alpha {best:g}; MAE {mae(p, yte):.4f}, RMSE {rmse(p, yte):.4f}, r {corr(p, yte):.4f}; known {KNOWN[enc]}; "
        f"{'MATCH' if got == KNOWN[enc] else 'NO MATCH'}; largest gap to the saved per-image ratings {np.abs(p - saved).max():.1e}")
    t = THEIRS["checks"]["reproduction"][enc]
    compare_same("1", f"{enc}: alpha", t["alpha"], best)
    for k, v in zip(("mae", "rmse", "r"), got):
        compare("1", f"{enc}: {k}", t[k], v, 0)
        compare("1", f"{enc}: {k} against the known result", KNOWN[enc][("mae", "rmse", "r").index(k)], v, 0)
    compare("1", f"{enc}: largest gap to saved ratings is small", 0.0, np.abs(p - saved).max(), 1e-4)
base = np.full(len(yte), ytr.mean())
BASE_RMSE = rmse(base, yte)
t = THEIRS["reference"]
compare("1", "training mean", t["training_mean"], ytr.mean(), 2e-6)
compare("1", "baseline: test RMSE", t["training_mean_baseline"]["test_rmse"]["value"], BASE_RMSE, 2e-6)
compare("1", "baseline: test MAE", t["training_mean_baseline"]["test_mae"]["value"], mae(base, yte), 2e-6)
compare("1", "baseline: validation RMSE", t["training_mean_baseline"]["validation_rmse"], rmse(np.full(len(yva), ytr.mean()), yva), 2e-6)
compare_interval("1", "baseline: test RMSE interval", t["training_mean_baseline"]["test_rmse"]["interval"],
                 ends(shared_draws(base[:, None])["rmse"][:, 0]), ends(my_draws(base[:, None])["rmse"][:, 0]))
say(f"   training-mean baseline: predict {ytr.mean():.3f} for every image; test RMSE {BASE_RMSE:.4f}, MAE {mae(base, yte):.4f}")
report("1")

# ---------------------------------------------------------------- 2. penalty, all training images
head("2. Penalty with all 2,136 training images")
solver_gap = 0.0
FULL = {}
for name in NAMES:
    Xa, Xb, Xc = (X[name][s] for s in SPLITS)
    P_tr, P_va, P_te = ridge_path(Xa, ytr, [Xa, Xb, Xc])
    G = ridge_path(Xa, ytr, [Xa, Xb, Xc], route="gram")
    solver_gap = max(solver_gap, max(float(np.abs(a - b).max()) for a, b in zip((P_tr, P_va, P_te), G)))
    for j in NINE:                                                     # the plain scikit-learn pipeline, 64-bit, one fit per alpha
        model = scikit_pipeline(FINE[j]).fit(Xa, ytr)
        solver_gap = max(solver_gap, float(np.abs(model.predict(Xc) - P_te[:, j]).max()), float(np.abs(model.predict(Xb) - P_va[:, j]).max()))
    curves = {"training_rmse": rmse_cols(P_tr, ytr), "validation_rmse": rmse_cols(P_va, yva), "test_rmse": rmse_cols(P_te, yte)}
    test_r = np.array([corr(P_te[:, j], yte) for j in range(33)])
    FULL[name] = {"val": P_va, "test": P_te, "curves": curves, "at": {g: pick(curves["validation_rmse"], pos) for g, pos in GRIDS.items()}}
    t = THEIRS["penalty"][name]
    for k, row in enumerate(t["nine_values"]):
        j = NINE[k]
        compare("2", f"{name}, alpha {row['alpha']:g}: alpha", row["alpha"], FINE[j], 1e-9 * FINE[j])
        for which in curves:
            compare("2", f"{name}, alpha {row['alpha']:g}: {which}", row[which], curves[which][j], 2e-6)
        compare("2", f"{name}, alpha {row['alpha']:g}: test r", row["test_r"], test_r[j], 2e-6)
    for which in curves:
        for j in range(33):
            compare("2", f"{name}, finer grid position {j}: {which}", t["finer_grid"][which][j], curves[which][j], 2e-6)
    for g in GRIDS:
        j = FULL[name]["at"][g]
        f = THEIRS["full_training_set"][name][g]
        compare("2", f"{name}, {g}: alpha chosen on validation", f["alpha"], FINE[j], 1e-5 * FINE[j])
        p = P_te[:, j]
        mine = {"rmse": rmse(p, yte), "mae": mae(p, yte), "r": corr(p, yte)}
        a, b = shared_draws(p[:, None]), my_draws(p[:, None])
        for k in mine:
            compare("2", f"{name}, {g}: test {k}", f["test"][k]["value"], mine[k], 2e-6)
            compare_interval("2", f"{name}, {g}: test {k} interval", f["test"][k]["interval"], ends(a[k][:, 0]), ends(b[k][:, 0]))
        FULL[name][g] = {"alpha": float(FINE[j]), "ratings": p, **mine, "validation_rmse": float(curves["validation_rmse"][j])}
    v = curves["validation_rmse"]
    say(f"   {name}: nine values choose alpha {FULL[name]['nine_values']['alpha']:g} (test RMSE {FULL[name]['nine_values']['rmse']:.4f}, r {FULL[name]['nine_values']['r']:.4f}); "
        f"finer grid chooses {FULL[name]['finer_grid']['alpha']:.5g} (test RMSE {FULL[name]['finer_grid']['rmse']:.4f}, r {FULL[name]['finer_grid']['r']:.4f})")
    say(f"      validation RMSE at 1,000 and 10,000: {v[NINE[6]]:.4f}, {v[NINE[7]]:.4f}; test RMSE there: {curves['test_rmse'][NINE[6]]:.4f}, {curves['test_rmse'][NINE[7]]:.4f}")
say(f"   my two solvers and the scikit-learn pipeline agree: largest gap in any rating {solver_gap:.1e}")
assert solver_gap < 1e-6
for enc in ENCODERS:                                                   # the 64-bit fit gives the main table's numbers too
    f = FULL[enc]["nine_values"]
    assert (round(f["mae"], 3), round(f["rmse"], 3), round(f["r"], 3)) == KNOWN[enc] and np.abs(f["ratings"] - MAIN[enc]).max() < 1e-4

# the validation set redrawn (their extra): how often would each of the nine values be chosen?
W_VAL = my_scene_weights(DATA["validation"]["scene"], 2000, seed=20261211)
for name in NAMES:
    sq = W_VAL @ (FULL[name]["val"][:, NINE] - yva[:, None]) ** 2
    chosen = FINE[NINE][np.argmin(sq, axis=1)]
    share = {float(f"{a:.6g}"): float(np.mean(chosen == a)) for a in np.unique(chosen)}
    theirs = their_tally({k: round(v * 2000) for k, v in THEIRS["penalty"][name]["validation_redrawn"]["nine_values"]["share_choosing_each_alpha"].items()})
    for a in sorted(set(share) | set(theirs)):
        compare("2", f"{name}: share of validation redraws choosing alpha {a:g} (my resamples)", theirs.get(a, 0) / 2000, share.get(a, 0.0), 0.035)
    say(f"   {name}: validation scenes redrawn 2,000 times (my resamples), share choosing each of the nine values: " + ", ".join(f"{a:g}: {s:.1%}" for a, s in sorted(share.items())))
report("2")

# ---------------------------------------------------------------- 3. learning curve
head("3. Learning curve, the same 30 subsets per size (seeds 240, 1, 0 to 29), my solver")
orders = [np.random.default_rng([240, 1, rep]).permutation(n_train) for rep in range(30)]
CURVE = {}
for name in NAMES:
    Xa, Xb, Xc = (X[name][s] for s in SPLITS)
    CURVE[name] = {}
    for n in SIZES:
        rec = {(g, k): [] for g in GRIDS for k in ("rmse", "mae", "r", "alpha")}
        rec["own_mean"] = []
        for order in orders:
            rows = order[:n]
            P_va, P_te = ridge_path(Xa[rows], ytr[rows], [Xb, Xc], route="svd" if name != JOINED else "gram")
            v = rmse_cols(P_va, yva)
            for g, pos in GRIDS.items():
                j = pick(v, pos)
                p = P_te[:, j]
                rec[g, "rmse"].append(rmse(p, yte)); rec[g, "mae"].append(mae(p, yte)); rec[g, "r"].append(corr(p, yte)); rec[g, "alpha"].append(FINE[j])
            rec["own_mean"].append(rmse(np.full(len(yte), ytr[rows].mean()), yte))
        CURVE[name][n] = rec
        t = THEIRS["learning_curve"][name][str(n)]
        tag = f"{name}, {n} images"
        g = "nine_values"
        for k in ("rmse", "mae", "r"):
            compare("3", f"{tag}: mean test {k}", t[f"test_{k}"]["mean"], np.mean(rec[g, k]), 2e-6)
            compare("3", f"{tag}: SD of test {k}", t[f"test_{k}"]["sd"], sd(rec[g, k]), 2e-6)
        compare("3", f"{tag}: lowest test rmse", t["test_rmse"]["min"], min(rec[g, "rmse"]), 2e-6)
        compare("3", f"{tag}: highest test rmse", t["test_rmse"]["max"], max(rec[g, "rmse"]), 2e-6)
        compare_same("3", f"{tag}: alphas chosen", their_tally(t["alpha_chosen_counts"]), alpha_tally(rec[g, "alpha"]))
        compare("3", f"{tag}: share of subsets below the baseline", t["share_of_subsets_below_training_mean_baseline"], np.mean(np.array(rec[g, "rmse"]) < BASE_RMSE), 1e-6)
        compare("3", f"{tag}: share of subsets at or below 1.68", t["share_of_subsets_at_or_below_paper_best"], np.mean(np.array(rec[g, "rmse"]) <= PAPER_BEST), 1e-6)
        compare("3", f"{tag}: subset-mean baseline", t["subset_mean_baseline_test_rmse"]["mean"], np.mean(rec["own_mean"]), 2e-6)
        compare("3", f"{tag}: every subset's test rmse (largest gap)", 0.0, np.abs(np.array(t["each_subset_test_rmse"]) - np.array(rec[g, "rmse"])).max(), 2e-6)
        compare("3", f"{tag}: every subset's test r (largest gap)", 0.0, np.abs(np.array(t["each_subset_test_r"]) - np.array(rec[g, "r"])).max(), 2e-6)
        g = "finer_grid"
        for k in ("rmse", "mae", "r"):
            compare("3", f"{tag}, finer grid: mean test {k}", t[g][f"test_{k}"]["mean"], np.mean(rec[g, k]), 2e-6)
            compare("3", f"{tag}, finer grid: SD of test {k}", t[g][f"test_{k}"]["sd"], sd(rec[g, k]), 2e-6)
        compare_same("3", f"{tag}, finer grid: alphas chosen", their_tally(t[g]["alpha_chosen_counts"]), alpha_tally(rec[g, "alpha"]))
        compare("3", f"{tag}, finer grid: share of subsets at or below 1.68", t[g]["share_of_subsets_at_or_below_paper_best"], np.mean(np.array(rec[g, "rmse"]) <= PAPER_BEST), 1e-6)
    for g, key in (("nine_values", None), ("finer_grid", "finer_grid")):
        full_rmse = FULL[name][g]["rmse"]
        t = THEIRS["learning_curve"][name]["summary"][g]
        for n in SIZES:
            compare("3", f"{name}, {g}: share of the full gain at {n}", t["share_of_the_full_gain_over_baseline_reached"][str(n)],
                    (BASE_RMSE - np.mean(CURVE[name][n][g, "rmse"])) / (BASE_RMSE - full_rmse), 2e-5)
        compare("3", f"{name}, {g}: r change 800 to 1,600", t["r_change_800_to_1600"], np.mean(CURVE[name][1600][g, "r"]) - np.mean(CURVE[name][800][g, "r"]), 5e-6)
        compare("3", f"{name}, {g}: r change 1,600 to all", t["r_change_1600_to_all"], FULL[name][g]["r"] - np.mean(CURVE[name][1600][g, "r"]), 5e-6)
        compare("3", f"{name}, {g}: rmse change 1,600 to all", t["rmse_change_1600_to_all"], full_rmse - np.mean(CURVE[name][1600][g, "rmse"]), 5e-6)
    say(f"   {name}: size: mean test RMSE (SD), mean r (SD), alphas chosen | finer grid: mean RMSE (SD), mean r")
    for n in SIZES:
        c = CURVE[name][n]
        say(f"      {n:5d}: {np.mean(c['nine_values', 'rmse']):.3f} ({sd(c['nine_values', 'rmse']):.3f}), {np.mean(c['nine_values', 'r']):.3f} ({sd(c['nine_values', 'r']):.3f}), "
            f"{ {f'{a:g}': k for a, k in alpha_tally(c['nine_values', 'alpha']).items()} } | {np.mean(c['finer_grid', 'rmse']):.3f} ({sd(c['finer_grid', 'rmse']):.3f}), {np.mean(c['finer_grid', 'r']):.3f}")
    say(f"       2136: {FULL[name]['nine_values']['rmse']:.3f}, {FULL[name]['nine_values']['r']:.3f}, alpha {FULL[name]['nine_values']['alpha']:g} | {FULL[name]['finer_grid']['rmse']:.3f}, {FULL[name]['finer_grid']['r']:.3f}")
report("3")

FRESH_CURVE = {}
if not args.quick:
    head(f"3b. Learning curve again on {args.fresh_subsets} fresh subsets per size (my seeds)")
    say("   A fresh draw should give means within chance error of theirs. 'z' is the gap between the two means in units of its chance error.")
    for enc in ENCODERS:
        Xa, Xb, Xc = (X[enc][s] for s in SPLITS)
        FRESH_CURVE[enc] = {}
        for n in SIZES:
            rec = {(g, k): [] for g in GRIDS for k in ("rmse", "r")}
            for rep in range(args.fresh_subsets):
                rows = np.random.default_rng([20261210, 3, n, rep]).choice(n_train, n, replace=False)
                P_va, P_te = ridge_path(Xa[rows], ytr[rows], [Xb, Xc], route="gram")
                v = rmse_cols(P_va, yva)
                for g, pos in GRIDS.items():
                    j = pick(v, pos)
                    rec[g, "rmse"].append(rmse(P_te[:, j], yte)); rec[g, "r"].append(corr(P_te[:, j], yte))
            FRESH_CURVE[enc][n] = rec
            line = f"      {enc:8s} {n:5d}:"
            for g in GRIDS:
                for k in ("rmse", "r"):
                    old = CURVE[enc][n][g, k]
                    z = (np.mean(old) - np.mean(rec[g, k])) / np.sqrt(sd(old) ** 2 / len(old) + sd(rec[g, k]) ** 2 / len(rec[g, k]))
                    ROWS.append({"section": "3b", "label": f"{enc}, {n} images, {g}: mean test {k}, theirs against a fresh draw (z)", "theirs": float(np.mean(old)), "mine": float(np.mean(rec[g, k])),
                                 "allowed": "z within 3.5", "agrees": bool(abs(z) <= 3.5), "z": float(z)})
                    line += f"  {g[:5]} {k}: theirs {np.mean(old):.3f} ({sd(old):.3f}), fresh {np.mean(rec[g, k]):.3f} ({sd(rec[g, k]):.3f}), z {z:+.1f};"
            say(line)
    rows3b = [r for r in ROWS if r["section"] == "3b"]
    say(f"   {sum(r['agrees'] for r in rows3b)} of {len(rows3b)} means within 3.5 chance errors; largest |z| {max(abs(r['z']) for r in rows3b):.1f}")

# ---------------------------------------------------------------- 4. training set resampled
head("4. Training set resampled: the same 200 resamples (seed 240, 3), my solver")
samples = np.random.default_rng([240, 3]).integers(0, n_train, (200, n_train))
BOOT = {name: {(g, k): [] for g in list(GRIDS) + ["fixed"] for k in ("rmse", "mae", "r", "alpha")} for name in NAMES}
FIXED_AT = {name: int(np.argmin(np.abs(FINE - FULL[name]["finer_grid"]["alpha"]))) for name in NAMES}      # alpha held at the full set's finer-grid choice
BOOT_RATINGS = {name: [] for name in NAMES}
for b, rows in enumerate(samples):
    for name in NAMES:
        P_va, P_te = ridge_path(X[name]["train"][rows], ytr[rows], [X[name]["validation"], X[name]["test"]], route="svd" if name != JOINED else "gram")
        v = rmse_cols(P_va, yva)
        for g, pos in GRIDS.items():
            j = pick(v, pos)
            p = P_te[:, j]
            BOOT[name][g, "rmse"].append(rmse(p, yte)); BOOT[name][g, "mae"].append(mae(p, yte)); BOOT[name][g, "r"].append(corr(p, yte)); BOOT[name][g, "alpha"].append(FINE[j])
            if g == "nine_values":
                BOOT_RATINGS[name].append(p)
        BOOT[name]["fixed", "rmse"].append(rmse(P_te[:, FIXED_AT[name]], yte)); BOOT[name]["fixed", "r"].append(corr(P_te[:, FIXED_AT[name]], yte))
    if b % 50 == 49:
        say(f"   [{time.time() - T0:5.0f} s] {b + 1} of 200 resamples")
for name in NAMES:
    t = THEIRS["training_set_resampled"][name]
    for g in GRIDS:
        for k in ("rmse", "mae", "r"):
            v = np.array(BOOT[name][g, k])
            u = t["resampling_images"][g][f"test_{k}"]
            compare("4", f"{name}, {g}: mean test {k}", u["mean"], v.mean(), 2e-6)
            compare("4", f"{name}, {g}: SD of test {k}", u["sd"], sd(v), 2e-6)
            compare("4", f"{name}, {g}: middle 95% of test {k}, low end", u["middle_95_percent"][0], np.percentile(v, 2.5), 2e-6)
            compare("4", f"{name}, {g}: middle 95% of test {k}, high end", u["middle_95_percent"][1], np.percentile(v, 97.5), 2e-6)
        compare_same("4", f"{name}, {g}: alphas chosen", their_tally(t["resampling_images"][g]["alpha_chosen_counts"]), alpha_tally(BOOT[name][g, "alpha"]))
    compare("4", f"{name}: every resample's test rmse (largest gap)", 0.0, np.abs(np.array(t["each_resample_test_rmse"]) - np.array(BOOT[name]["nine_values", "rmse"])).max(), 2e-6)
    compare("4", f"{name}: every resample's test r (largest gap)", 0.0, np.abs(np.array(t["each_resample_test_r"]) - np.array(BOOT[name]["nine_values", "r"])).max(), 2e-6)
    # the test set alone, and both at once (their extra), with my own test resamples
    alone = my_draws(FULL[name]["nine_values"]["ratings"][:, None])
    compare("4", f"{name}: SD of test rmse when only test scenes are redrawn (my resamples)", t["test_set_resampled_only"]["test_rmse_sd"], sd(alone["rmse"][:, 0]), 0.0015)
    compare("4", f"{name}: SD of test r when only test scenes are redrawn (my resamples)", t["test_set_resampled_only"]["test_r_sd"], sd(alone["r"][:, 0]), 0.0015)
    R = np.array(BOOT_RATINGS[name]).T                                 # 706 x 200
    both_rmse, both_r = [], []
    for b in range(200):
        d = my_draws(R[:, [b]], W=W_MINE[b * 50:(b + 1) * 50])
        both_rmse.append(d["rmse"][:, 0]); both_r.append(d["r"][:, 0])
    u = t["training_and_test_sets_resampled_together"]
    compare("4", f"{name}: SD of test rmse when both are redrawn (my test resamples)", u["test_rmse"]["sd"], sd(np.concatenate(both_rmse)), 0.002)
    compare("4", f"{name}: SD of test r when both are redrawn (my test resamples)", u["test_r"]["sd"], sd(np.concatenate(both_r)), 0.002)
    BOOT[name]["test_only_sd"] = {"rmse": sd(alone["rmse"][:, 0]), "r": sd(alone["r"][:, 0])}
    BOOT[name]["both_sd"] = {"rmse": sd(np.concatenate(both_rmse)), "r": sd(np.concatenate(both_r))}
    for g in GRIDS:
        v, w = np.array(BOOT[name][g, "rmse"]), np.array(BOOT[name][g, "r"])
        say(f"   {name}, {g}: test RMSE mean {v.mean():.4f}, SD {sd(v):.4f}, middle 95% {np.percentile(v, 2.5):.3f} to {np.percentile(v, 97.5):.3f}; r mean {w.mean():.4f}, SD {sd(w):.4f}, "
            f"middle 95% {np.percentile(w, 2.5):.3f} to {np.percentile(w, 97.5):.3f}; alphas { {f'{a:g}': k for a, k in alpha_tally(BOOT[name][g, 'alpha']).items()} }")
    say(f"      only test scenes redrawn: SD {BOOT[name]['test_only_sd']['rmse']:.4f} (RMSE), {BOOT[name]['test_only_sd']['r']:.4f} (r); both redrawn: {BOOT[name]['both_sd']['rmse']:.4f}, {BOOT[name]['both_sd']['r']:.4f}")
for label, a, b in (("SigLIP 2 minus CLIP", "SigLIP 2", "CLIP"), ("joined minus SigLIP 2", JOINED, "SigLIP 2"), ("joined minus CLIP", JOINED, "CLIP")):
    for g in GRIDS:
        t = THEIRS["training_set_resampled"]["paired_differences_same_resamples"][label]["resampling_images"][g]
        d_rmse = np.array(BOOT[a][g, "rmse"]) - np.array(BOOT[b][g, "rmse"])
        d_r = np.array(BOOT[a][g, "r"]) - np.array(BOOT[b][g, "r"])
        compare("4", f"{label}, {g}: mean rmse difference", t["rmse_difference"]["mean"], d_rmse.mean(), 2e-6)
        compare("4", f"{label}, {g}: SD of rmse difference", t["rmse_difference"]["sd"], sd(d_rmse), 2e-6)
        compare("4", f"{label}, {g}: share of resamples with lower rmse", t["share_of_resamples_with_lower_rmse"], np.mean(d_rmse < 0), 1e-6)
        compare("4", f"{label}, {g}: mean r difference", t["r_difference"]["mean"], d_r.mean(), 2e-6)
        compare("4", f"{label}, {g}: share of resamples with higher r", t["share_of_resamples_with_higher_r"], np.mean(d_r > 0), 1e-6)
        say(f"   {label}, {g}: RMSE difference mean {d_rmse.mean():+.4f} (SD {sd(d_rmse):.4f}), lower in {int((d_rmse < 0).sum())} of 200; r difference {d_r.mean():+.4f}, higher in {int((d_r > 0).sum())} of 200")
report("4")

FRESH_BOOT = {}
if not args.quick:
    head(f"4b. Training set resampled again: {args.fresh_resamples} fresh resamples (my seed)")
    say("   The SD of 200 resamples has a chance error of about 5%. A fresh draw should give an SD within about 15% of theirs.")
    fresh = np.random.default_rng([20261210, 4]).integers(0, n_train, (args.fresh_resamples, n_train))
    FRESH_BOOT = {name: {(g, k): [] for g in GRIDS for k in ("rmse", "r", "alpha")} for name in NAMES}
    for rows in fresh:
        for name in NAMES:
            P_va, P_te = ridge_path(X[name]["train"][rows], ytr[rows], [X[name]["validation"], X[name]["test"]], route="gram")
            v = rmse_cols(P_va, yva)
            for g, pos in GRIDS.items():
                j = pick(v, pos)
                FRESH_BOOT[name][g, "rmse"].append(rmse(P_te[:, j], yte)); FRESH_BOOT[name][g, "r"].append(corr(P_te[:, j], yte)); FRESH_BOOT[name][g, "alpha"].append(FINE[j])
    for name in NAMES:
        for g in GRIDS:
            for k in ("rmse", "r"):
                old, new = sd(BOOT[name][g, k]), sd(FRESH_BOOT[name][g, k])
                ROWS.append({"section": "4b", "label": f"{name}, {g}: SD of test {k}, theirs against a fresh draw", "theirs": old, "mine": new, "allowed": "ratio 0.80 to 1.25", "agrees": bool(0.80 <= old / new <= 1.25)})
            say(f"   {name}, {g}: SD of test RMSE theirs {sd(BOOT[name][g, 'rmse']):.4f}, fresh {sd(FRESH_BOOT[name][g, 'rmse']):.4f}; SD of r theirs {sd(BOOT[name][g, 'r']):.4f}, fresh {sd(FRESH_BOOT[name][g, 'r']):.4f}; "
                f"fresh mean RMSE {np.mean(FRESH_BOOT[name][g, 'rmse']):.4f}; fresh alphas { {f'{a:g}': k for a, k in alpha_tally(FRESH_BOOT[name][g, 'alpha']).items()} }")
    rows4b = [r for r in ROWS if r["section"] == "4b"]
    say(f"   {sum(r['agrees'] for r in rows4b)} of {len(rows4b)} SDs within the allowed ratio")

# ---------------------------------------------------------------- 5. simple alternatives, my own code
head("5. Simple alternatives, written again (principal components in closed form, neighbours in numpy, classifier by Newton's method)")


def principal_component_ridge(Xa, others, ks=(8, 16, 32, 64, 128, 256)):
    """Ridge on the top k principal components of the standardized training features, for every k and alpha.

    With Z = U S V', the top k components are the first k columns of V and the training scores are U_k S_k.
    Ridge on those scores has weights s / (s^2 + alpha) * U_k'(y - mean of y). Returns {k: [array per matrix, one column per alpha]}.
    """
    mu, scale = Xa.mean(0), Xa.std(0)
    U, s, Vt = np.linalg.svd((Xa - mu) / scale, full_matrices=False)
    proj = (U.T @ (ytr - ytr.mean()))[:, None] * (s[:, None] / (s[:, None] ** 2 + FINE[None, :]))        # weight of every component, per alpha
    explained = np.cumsum(s ** 2) / np.sum(s ** 2)
    return {k: [((Xo - mu) / scale) @ Vt[:k].T @ proj[:k] + ytr.mean() for Xo in others] for k in ks}, explained


def cosine_neighbours(A, yA, Q, ks, weighted):
    """Mean rating of the k most similar training rows by cosine distance (1 - cosine similarity). One column per k."""
    An, Qn = A / np.linalg.norm(A, axis=1, keepdims=True), Q / np.linalg.norm(Q, axis=1, keepdims=True)
    dist = np.clip(1.0 - Qn @ An.T, 0.0, 2.0)
    order = np.argsort(dist, axis=1, kind="stable")[:, :max(ks)]
    near, rating = np.take_along_axis(dist, order, axis=1), yA[order]
    out = np.empty((len(Q), len(ks)))
    for c, k in enumerate(ks):
        if weighted:
            with np.errstate(divide="ignore"):
                w = 1.0 / near[:, :k]
            exact = np.isinf(w)                                           # an identical image: it alone decides (scikit-learn's rule)
            w[exact.any(1)] = exact[exact.any(1)].astype(float)
            out[:, c] = (w * rating[:, :k]).sum(1) / w.sum(1)
        else:
            out[:, c] = rating[:, :k].mean(1)
    return out


def logistic_newton(Z, label, penalty, tolerance=1e-13, most=500):
    """Logistic regression with an L2 penalty by Newton's method.

    Minimises sum over images of the log loss + (penalty / 2) * (sum of squared weights). The constant term is not penalised.
    This is the function scikit-learn's LogisticRegression minimises with C = 1 / penalty. Returns the weights (constant last).
    """
    n, p = Z.shape
    A = np.hstack([Z, np.ones((n, 1))])
    t = label.astype(float)
    reg = np.r_[np.full(p, float(penalty)), 0.0]
    w = np.zeros(p + 1)

    def loss(w):
        m = A @ w
        return float(np.sum(np.logaddexp(0.0, m) - t * m) + 0.5 * np.sum(reg * w * w))

    f = loss(w)
    for _ in range(most):
        q = expit(A @ w)
        g = A.T @ (q - t) + reg * w
        H = (A * (q * (1 - q))[:, None]).T @ A + np.diag(reg)
        H[-1, -1] += 1e-12
        step = np.linalg.solve(H, g)
        decrement = float(g @ step)
        if decrement < tolerance * max(1.0, abs(f)):
            break
        size = 1.0
        while True:                                                       # halve the step until the loss goes down enough
            w_new = w - size * step
            f_new = loss(w_new)
            if f_new <= f - 1e-4 * size * decrement or size < 1e-10:
                break
            size /= 2
        w, f = w_new, f_new
    else:
        say(f"      warning: Newton's method stopped after {most} steps for penalty {penalty:g} (last decrement {decrement:.1e})")
    return w


def against(p, reference):
    """p minus reference in test RMSE and r, with paired intervals from the shared resamples and from my own."""
    P = np.column_stack([p, reference])
    a, b = shared_draws(P), my_draws(P)
    return {"rmse": rmse(p, yte) - rmse(reference, yte), "r": corr(p, yte) - corr(reference, yte),
            "rmse_shared": ends(a["rmse"][:, 0] - a["rmse"][:, 1]), "rmse_mine": ends(b["rmse"][:, 0] - b["rmse"][:, 1]),
            "r_shared": ends(a["r"][:, 0] - a["r"][:, 1]), "r_mine": ends(b["r"][:, 0] - b["r"][:, 1])}


def compare_against(section, label, theirs, mine):
    compare(section, f"{label}: rmse difference", theirs["rmse_difference"]["value"], mine["rmse"], TOL)
    compare(section, f"{label}: r difference", theirs["r_difference"]["value"], mine["r"], TOL)
    compare_interval(section, f"{label}: rmse difference interval", theirs["rmse_difference"]["interval"], mine["rmse_shared"], mine["rmse_mine"], slack=TOL)
    compare_interval(section, f"{label}: r difference interval", theirs["r_difference"]["interval"], mine["r_shared"], mine["r_mine"], slack=TOL)


def show(label, test_rmse, test_r, d):
    say(f"      {label}: test RMSE {test_rmse:.4f}, r {test_r:.4f}; minus plain ridge: RMSE {d['rmse']:+.4f} [{d['rmse_shared'][0]:+.3f}, {d['rmse_shared'][1]:+.3f}], r {d['r']:+.4f} [{d['r_shared'][0]:+.3f}, {d['r_shared'][1]:+.3f}]")


ALT = {}
KS = [1, 2, 3, 5, 8, 12, 20, 30, 50, 75, 100, 150, 200, 300]
for enc in ENCODERS:
    Xa, Xb, Xc = (X[enc][s] for s in SPLITS)
    mu, scale = Xa.mean(0), Xa.std(0)
    Za, Zb, Zc = (Xa - mu) / scale, (Xb - mu) / scale, (Xc - mu) / scale
    t_all = THEIRS["alternatives"][enc]
    ALT[enc] = {}
    say(f"   {enc}")

    # (a) ridge on principal components
    TOL = 2e-6
    fits, explained = principal_component_ridge(Xa, [Xb, Xc])
    for g, pos in GRIDS.items():
        best = None
        for row in t_all["ridge_on_principal_components"][g]["by_number_of_components"]:
            k = row["components"]
            v = rmse_cols(fits[k][0], yva)
            j = pick(v, pos)
            compare("5", f"{enc}, components {k}, {g}: alpha", row["alpha"], FINE[j], 1e-5 * FINE[j])
            compare("5", f"{enc}, components {k}, {g}: validation rmse", row["validation_rmse"], v[j], TOL)
            compare("5", f"{enc}, components {k}, {g}: test rmse", row["test_rmse"], rmse(fits[k][1][:, j], yte), TOL)
            compare("5", f"{enc}, components {k}, {g}: test r", row["test_r"], corr(fits[k][1][:, j], yte), TOL)
            compare("5", f"{enc}, components {k}: variance explained", row["variance_explained"], explained[k - 1], TOL)
            if best is None or v[j] < best[0]:
                best = (v[j], k, j)
        p = fits[best[1]][1][:, best[2]]
        t = t_all["ridge_on_principal_components"][g]
        compare_same("5", f"{enc}, principal components, {g}: components chosen", t["chosen"]["components"], best[1])
        compare("5", f"{enc}, principal components, {g}: alpha chosen", t["chosen"]["alpha"], FINE[best[2]], 1e-5 * FINE[best[2]])
        compare("5", f"{enc}, principal components, {g}: test rmse", t["test"]["rmse"]["value"], rmse(p, yte), TOL)
        compare("5", f"{enc}, principal components, {g}: test r", t["test"]["r"]["value"], corr(p, yte), TOL)
        d = against(p, FULL[enc][g]["ratings"])
        compare_against("5", f"{enc}, principal components, {g}", t["against_plain_ridge"], d)
        compare("5", f"{enc}, principal components, {g}: rmse difference in training-resample SDs", t["against_plain_ridge"]["rmse_difference_in_training_resample_sds"], d["rmse"] / sd(BOOT[enc][g, "rmse"]), 1e-3)
        ALT[enc]["pc", g] = {"k": best[1], "alpha": float(FINE[best[2]]), "ratings": p, "d": d}
        show(f"(a) principal components, {g}: {best[1]} components, alpha {FINE[best[2]]:.5g}", rmse(p, yte), corr(p, yte), d)

    # (b) nearest neighbours, cosine distance
    best = None
    for standardized in (False, True):
        A, B, C = (Za, Zb, Zc) if standardized else (Xa, Xb, Xc)
        for weighted in (False, True):
            v = rmse_cols(cosine_neighbours(A, ytr, B, KS, weighted), yva)
            j = int(np.argmin(v))
            if best is None or v[j] < best[0]:
                best = (v[j], standardized, weighted, KS[j], cosine_neighbours(A, ytr, C, KS, weighted)[:, j], v)
    t = t_all["nearest_neighbours"]
    compare_same("5", f"{enc}, neighbours: features chosen", t["chosen"]["features"], "standardized" if best[1] else "as saved")
    compare_same("5", f"{enc}, neighbours: weights chosen", t["chosen"]["weights"], "one over distance" if best[2] else "equal")
    compare_same("5", f"{enc}, neighbours: k chosen", t["chosen"]["neighbours"], best[3])
    compare("5", f"{enc}, neighbours: validation rmse", t["chosen"]["validation_rmse"], best[0], TOL)
    compare("5", f"{enc}, neighbours: validation rmse for every k (largest gap)", 0.0, np.abs(np.array(t["chosen_setting_by_neighbours"]["validation_rmse"]) - best[5]).max(), TOL)
    compare("5", f"{enc}, neighbours: test rmse", t["test"]["rmse"]["value"], rmse(best[4], yte), TOL)
    compare("5", f"{enc}, neighbours: test r", t["test"]["r"]["value"], corr(best[4], yte), TOL)
    for g in GRIDS:
        d = against(best[4], FULL[enc][g]["ratings"])
        compare_against("5", f"{enc}, neighbours, {g}", t["against_plain_ridge"][g], d)
        show(f"(b) nearest neighbours against the {g} ridge: k {best[3]}, {'one-over-distance' if best[2] else 'equal'} weights, features {'standardized' if best[1] else 'as saved'}", rmse(best[4], yte), corr(best[4], yte), d)
    ALT[enc]["nn"] = best[4]

    # (c) funny-or-not classifier, probability turned into a rating by a straight line fitted on the training images
    TOL = 1.5e-3                                                         # scikit-learn stops its solver early (tolerance 1e-4); Newton's method runs to the minimum
    label = DATA["train"]["funny"]
    val_r, test_r, lines, accuracy = [], [], [], []
    for a in FINE:
        w = logistic_newton(Za, label, a)
        qa, qb, qc = (expit(np.c_[Zs, np.ones(len(Zs))] @ w) for Zs in (Za, Zb, Zc))
        slope, intercept = np.linalg.lstsq(np.c_[qa, np.ones(n_train)], ytr, rcond=None)[0]
        val_r.append(intercept + slope * qb); test_r.append(intercept + slope * qc); lines.append((intercept, slope)); accuracy.append(float(np.mean((qc > 0.5) == DATA["test"]["funny"])))
    v = rmse_cols(np.column_stack(val_r), yva)
    for g, pos in GRIDS.items():
        j = pick(v, pos)
        p = test_r[j]
        t = t_all["funny_or_not_classifier"][g]
        compare("5", f"{enc}, classifier, {g}: one over C chosen", t["chosen"]["one_over_C"], FINE[j], 1e-5 * FINE[j])
        compare("5", f"{enc}, classifier, {g}: validation rmse", t["chosen"]["validation_rmse"], v[j], TOL)
        compare("5", f"{enc}, classifier, {g}: line intercept", t["chosen"]["line_intercept_and_slope"][0], lines[j][0], 0.03)
        compare("5", f"{enc}, classifier, {g}: line slope", t["chosen"]["line_intercept_and_slope"][1], lines[j][1], 0.05)
        compare("5", f"{enc}, classifier, {g}: share labelled correctly", t["chosen"]["test_accuracy_funny_or_not"], accuracy[j], 0.0045)
        compare("5", f"{enc}, classifier, {g}: test rmse", t["test"]["rmse"]["value"], rmse(p, yte), TOL)
        compare("5", f"{enc}, classifier, {g}: test r", t["test"]["r"]["value"], corr(p, yte), TOL)
        d = against(p, FULL[enc][g]["ratings"])
        compare_against("5", f"{enc}, classifier, {g}", t["against_plain_ridge"], d)
        compare("5", f"{enc}, classifier, {g}: r between its ratings and the plain ridge's", t["against_plain_ridge"]["r_between_its_ratings_and_plain_ridge_ratings"], corr(p, FULL[enc][g]["ratings"]), TOL)
        ALT[enc]["clf", g] = {"alpha": float(FINE[j]), "ratings": p, "d": d, "line": lines[j]}
        show(f"(c) classifier + line, {g}: C {1 / FINE[j]:.3g}, rating = {lines[j][0]:.2f} + {lines[j][1]:.2f} p, {accuracy[j]:.1%} labelled correctly", rmse(p, yte), corr(p, yte), d)
    for k, row in enumerate(t_all["funny_or_not_classifier"]["nine_values"]["by_C"]):
        j = NINE[k]
        loose = 0.02 if row["one_over_C"] < 5 else TOL                   # with almost no penalty scikit-learn's early stop matters more
        compare("5", f"{enc}, classifier, one over C {row['one_over_C']:g}: validation rmse", row["validation_rmse"], v[j], loose)
        compare("5", f"{enc}, classifier, one over C {row['one_over_C']:g}: test rmse", row["test_rmse"], rmse(test_r[j], yte), loose)
report("5")

# ---------------------------------------------------------------- 6. joined features and the encoders compared
head("6. The two encoders joined, and SigLIP 2 against CLIP")
TOL = 2e-6
for g in GRIDS:
    t = THEIRS["joined_features"][g]
    p = FULL[JOINED][g]["ratings"]
    for other, key in (("SigLIP 2", "against_SigLIP_2_alone"), ("CLIP", "against_CLIP_alone")):
        d = against(p, FULL[other][g]["ratings"])
        compare_against("6", f"joined minus {other}, {g}", t[key], d)
        compare("6", f"joined minus {other}, {g}: rmse difference in training-resample SDs", t[key]["rmse_difference_in_training_resample_sds"], d["rmse"] / sd(BOOT[other][g, "rmse"]), 1e-3)
        say(f"   joined minus {other}, {g}: RMSE {d['rmse']:+.4f} [{d['rmse_shared'][0]:+.3f}, {d['rmse_shared'][1]:+.3f}] (my resamples [{d['rmse_mine'][0]:+.3f}, {d['rmse_mine'][1]:+.3f}]), "
            f"r {d['r']:+.4f} [{d['r_shared'][0]:+.3f}, {d['r_shared'][1]:+.3f}]")
    for run, ratings in D["ratings"].items():
        if run in t["against_each_frontier_run"]:
            d = against(p, ratings)
            compare_against("6", f"joined minus {run}, {g}", t["against_each_frontier_run"][run], d)
            if g == "nine_values":
                say(f"   joined minus {run}: RMSE {d['rmse']:+.3f} [{d['rmse_shared'][0]:+.3f}, {d['rmse_shared'][1]:+.3f}], r {d['r']:+.3f} [{d['r_shared'][0]:+.3f}, {d['r_shared'][1]:+.3f}]")
    d = against(FULL["SigLIP 2"][g]["ratings"], FULL["CLIP"][g]["ratings"])
    compare_against("6", f"SigLIP 2 minus CLIP, {g}", THEIRS["encoders_compared"][g]["SigLIP 2 minus CLIP on the test set"], d)
    say(f"   SigLIP 2 minus CLIP, {g}: RMSE {d['rmse']:+.4f} [{d['rmse_shared'][0]:+.3f}, {d['rmse_shared'][1]:+.3f}], r {d['r']:+.4f} [{d['r_shared'][0]:+.3f}, {d['r_shared'][1]:+.3f}]")
    for n in SIZES:
        for other, key in (("SigLIP 2", "learning_curve_mean_rmse_joined_minus_SigLIP_2"), ("CLIP", "learning_curve_mean_rmse_joined_minus_CLIP")):
            compare("6", f"joined minus {other} at {n} images, {g}", t[key][str(n)], np.mean(CURVE[JOINED][n][g, "rmse"]) - np.mean(CURVE[other][n][g, "rmse"]), 5e-6)
report("6")

# ---------------------------------------------------------------- extras
EXTRA = {}
if not args.quick:
    # ---- d. the finer grid against the nine values, same encoder
    head("EXTRA d. Is the finer grid's gain over the nine values larger than chance? (paired intervals over test scenes)")
    for name in NAMES:
        d = against(FULL[name]["finer_grid"]["ratings"], FULL[name]["nine_values"]["ratings"])
        EXTRA[f"finer minus nine, {name}"] = d
        say(f"   {name}: finer grid minus nine values: RMSE {d['rmse']:+.4f} [{d['rmse_shared'][0]:+.3f}, {d['rmse_shared'][1]:+.3f}], r {d['r']:+.4f} [{d['r_shared'][0]:+.3f}, {d['r_shared'][1]:+.3f}]")

    # ---- e. all 2,136 against the subsets of 1,600
    head("EXTRA e. Does the fit on all 2,136 images beat the subsets of 1,600 (their 30 subsets)?")
    for name in NAMES:
        for g in GRIDS:
            a, b = np.array(CURVE[name][1600][g, "rmse"]), np.array(CURVE[name][1600][g, "r"])
            say(f"   {name}, {g}: lower RMSE than {int((FULL[name][g]['rmse'] < a).sum())} of 30 subsets; higher r than {int((FULL[name][g]['r'] > b).sum())} of 30")

    # ---- f. the middle 95% of the resamples against the real fit
    head("EXTRA f. Where the real fit sits among the 200 training resamples (nine values)")
    for name in NAMES:
        v, w = np.array(BOOT[name]["nine_values", "rmse"]), np.array(BOOT[name]["nine_values", "r"])
        f = FULL[name]["nine_values"]
        say(f"   {name}: real fit RMSE {f['rmse']:.4f}; {np.mean(v < f['rmse']):.1%} of resamples are lower (middle 95% {np.percentile(v, 2.5):.3f} to {np.percentile(v, 97.5):.3f}). "
            f"Real fit r {f['r']:.4f}; {np.mean(w > f['r']):.1%} of resamples are higher (middle 95% {np.percentile(w, 2.5):.3f} to {np.percentile(w, 97.5):.3f}).")
        say(f"      real fit plus or minus 1.96 SD: RMSE {f['rmse'] - 1.96 * sd(v):.3f} to {f['rmse'] + 1.96 * sd(v):.3f}; r {f['r'] - 1.96 * sd(w):.3f} to {f['r'] + 1.96 * sd(w):.3f}")

    # ---- c. smallest training sets without the validation set
    head("EXTRA c. Small training sets with no help from the validation set (their 30 subsets; penalty by five-fold cross-validation inside the subset)")
    say("   Folds keep scenes together. 'own mean' is the baseline that predicts the subset's own mean rating. Theirs = ridge_curve.json, which used different folds.")
    fold_order = np.random.default_rng([20261210, 5]).permutation(int(DATA["train"]["scene"].max() + 1))
    for enc in ENCODERS:
        Xa, Xb, Xc = (X[enc][s] for s in SPLITS)
        for n in SIZES:
            got, beats_fixed, beats_own, chosen = [], 0, 0, []
            for order, own in zip(orders, CURVE[enc][n]["own_mean"]):
                rows = order[:n]
                _, position = np.unique(fold_order[DATA["train"]["scene"][rows]], return_inverse=True)
                fold = position % 5
                sse = np.zeros(33)
                for f in range(5):
                    (P,) = ridge_path(Xa[rows][fold != f], ytr[rows][fold != f], [Xa[rows][fold == f]], route="gram")
                    sse += ((P - ytr[rows][fold == f][:, None]) ** 2).sum(0)
                j = pick(sse, NINE)
                (P_te,) = ridge_path(Xa[rows], ytr[rows], [Xc], route="gram")
                e = rmse(P_te[:, j], yte)
                got.append(e); chosen.append(FINE[j]); beats_fixed += e < BASE_RMSE; beats_own += e < own
            t = THEIRS["learning_curve"][enc][str(n)]["alpha_chosen_inside_the_subset"]["test_rmse"]
            z = (t["mean"] - np.mean(got)) / np.sqrt(t["sd"] ** 2 / 30 + sd(got) ** 2 / 30)
            ROWS.append({"section": "c", "label": f"{enc}, {n} images: mean test rmse with the penalty chosen inside the subset (different folds)", "theirs": t["mean"], "mine": float(np.mean(got)),
                         "allowed": "z within 3.5", "agrees": bool(abs(z) <= 3.5), "z": float(z)})
            EXTRA[f"inside-subset, {enc}, {n}"] = {"mean_rmse": float(np.mean(got)), "sd": sd(got), "beat_1.898": int(beats_fixed), "beat_own_mean": int(beats_own)}
            say(f"      {enc:8s} {n:5d}: mean test RMSE {np.mean(got):.3f} (SD {sd(got):.3f}); theirs {t['mean']:.3f} ({t['sd']:.3f}); below 1.898 in {beats_fixed} of 30; below the subset's own-mean baseline "
                f"({np.mean(CURVE[enc][n]['own_mean']):.3f} on average) in {beats_own} of 30; alphas { {f'{a:g}': k for a, k in alpha_tally(chosen).items()} }")
    for enc in ENCODERS:
        for n in (25, 50):
            v = np.array(CURVE[enc][n]["nine_values", "rmse"])
            say(f"      for comparison, penalty chosen on the 703 validation images: {enc} at {n}: below 1.898 in {int((v < BASE_RMSE).sum())} of 30; below the own-mean baseline in {int((v < np.array(CURVE[enc][n]['own_mean'])).sum())} of 30")

    # ---- b. separate training sets against the bootstrap
    head(f"EXTRA b. Is the bootstrap SD fair? Separate training sets from {args.halvings} random splits of the 2,136 images")
    say("   Parts of one split share no image, so they are separate training sets. Their variance (n - 1), averaged over splits, estimates the spread across separate sets of that size.")
    say("   The bootstrap is then run inside single parts of 1,068 images (1,068 draws with repeats) to see whether it recovers that spread.")
    HALF = {}
    for enc in ENCODERS:
        Xa, Xb, Xc = (X[enc][s] for s in SPLITS)

        def scores_of(rows):
            P_va, P_te = ridge_path(Xa[rows], ytr[rows], [Xb, Xc], route="gram")
            v = rmse_cols(P_va, yva)
            out = {}
            for g, pos in GRIDS.items():
                j = pick(v, pos)
                out[g] = (rmse(P_te[:, j], yte), corr(P_te[:, j], yte))
            j = FIXED_AT[enc]
            out["fixed"] = (rmse(P_te[:, j], yte), corr(P_te[:, j], yte))          # alpha fixed at the full set's finer-grid choice
            return out

        HALF[enc] = {}
        for parts in (2, 4, 8):
            size = n_train // parts
            var = {(g, k): [] for g in list(GRIDS) + ["fixed"] for k in (0, 1)}
            for rep in range(args.halvings if parts == 2 else max(args.halvings // 4, 25)):
                perm = np.random.default_rng([20261210, 6, parts, rep]).permutation(n_train)
                res = [scores_of(perm[i * size:(i + 1) * size]) for i in range(parts)]
                for g in list(GRIDS) + ["fixed"]:
                    for k in (0, 1):
                        var[g, k].append(np.var([r[g][k] for r in res], ddof=1))
            HALF[enc][size] = {key: float(np.sqrt(np.mean(v))) for key, v in var.items()}
            say(f"   {enc}, separate sets of {size}: SD of test RMSE {HALF[enc][size]['nine_values', 0]:.4f} (nine values), {HALF[enc][size]['finer_grid', 0]:.4f} (finer grid), {HALF[enc][size]['fixed', 0]:.4f} (alpha fixed); "
                f"SD of r {HALF[enc][size]['nine_values', 1]:.4f}, {HALF[enc][size]['finer_grid', 1]:.4f}, {HALF[enc][size]['fixed', 1]:.4f}")
        # the bootstrap inside single halves
        var = {(g, k): [] for g in list(GRIDS) + ["fixed"] for k in (0, 1)}
        for rep in range(12):
            half = np.random.default_rng([20261210, 6, 2, rep]).permutation(n_train)[:n_train // 2]
            draws = np.random.default_rng([20261210, 7, rep]).integers(0, len(half), (60, len(half)))
            res = [scores_of(half[d]) for d in draws]
            for g in list(GRIDS) + ["fixed"]:
                for k in (0, 1):
                    var[g, k].append(np.var([r[g][k] for r in res], ddof=1))
        boot_half = {key: float(np.sqrt(np.mean(v))) for key, v in var.items()}
        HALF[enc]["bootstrap_1068"] = boot_half
        say(f"   {enc}, bootstrap inside a set of 1,068 (12 sets, 60 resamples each): SD of test RMSE {boot_half['nine_values', 0]:.4f} (nine values), {boot_half['finer_grid', 0]:.4f} (finer grid), {boot_half['fixed', 0]:.4f} (alpha fixed); "
            f"SD of r {boot_half['nine_values', 1]:.4f}, {boot_half['finer_grid', 1]:.4f}, {boot_half['fixed', 1]:.4f}")
        ratio = {key: boot_half[key] / HALF[enc][1068][key] for key in boot_half}
        say(f"      bootstrap SD divided by the separate-set SD at 1,068: RMSE {ratio['nine_values', 0]:.2f} (nine values), {ratio['finer_grid', 0]:.2f} (finer grid), {ratio['fixed', 0]:.2f} (alpha fixed); "
            f"r {ratio['nine_values', 1]:.2f}, {ratio['finer_grid', 1]:.2f}, {ratio['fixed', 1]:.2f}")
        # a rough guide to 2,136: the separate-set SD shrinks as a power of the size
        for g in ("nine_values", "finer_grid", "fixed"):
            for k, what in ((0, "rmse"), (1, "r")):
                x, yv = np.log([267, 534, 1068]), np.log([HALF[enc][s][g, k] for s in (267, 534, 1068)])
                slope, const = np.polyfit(x, yv, 1)
                HALF[enc].setdefault("carried_to_2136", {})[g, k] = float(np.exp(const + slope * np.log(2136)))
                say(f"      {g}, {what}: the separate-set SD changes as size^{slope:+.2f} from 267 to 1,068; carried on to 2,136 it would be {np.exp(const + slope * np.log(2136)):.4f}; "
                    f"the bootstrap at 2,136 gave {sd(BOOT[enc][g, what]):.4f}")
    EXTRA["separate_sets"] = {enc: {str(k): {f"{a}|{'rmse' if b == 0 else 'r'}": v for (a, b), v in d.items()} for k, d in HALF[enc].items()} for enc in HALF}

# ---- a. feature rows against the images
if args.encode:
    head(f"EXTRA a. {args.encode} images per split encoded again and matched to the saved feature rows")
    import io

    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel

    for enc in ENCODERS:
        processor = AutoImageProcessor.from_pretrained(CHECKPOINT[enc])
        model = AutoModel.from_pretrained(CHECKPOINT[enc]).eval()
        for split in SPLITS:
            n = len(DATA[split]["y"])
            rows = np.unique(np.r_[0, n - 1, np.random.default_rng([20261210, 8]).choice(n, args.encode - 2, replace=False)])
            images = pq.read_table(SPLITS[split], columns=["image"]).column("image")
            batch = [Image.open(io.BytesIO(images[int(i)].as_py()["bytes"])).convert("RGB") for i in rows]
            with torch.no_grad():
                out = model.get_image_features(**processor(images=batch, return_tensors="pt"))
            fresh = (out if isinstance(out, torch.Tensor) else out.pooler_output).float().numpy().astype(float)
            saved = X[enc][split]
            similarity = (fresh / np.linalg.norm(fresh, axis=1, keepdims=True)) @ (saved / np.linalg.norm(saved, axis=1, keepdims=True)).T
            nearest = similarity.argmax(1)
            own = similarity[np.arange(len(rows)), rows]
            ok = bool((nearest == rows).all() and own.min() > 0.999)
            ROWS.append({"section": "a", "label": f"{enc} {split}: {len(rows)} images encoded again land on their own saved rows", "theirs": 1.0, "mine": float(own.min()), "allowed": "cosine above 0.999 and nearest row is its own", "agrees": ok})
            say(f"   {enc} {split}: {int((nearest == rows).sum())} of {len(rows)} images are nearest to their own saved row; cosine similarity to it {own.min():.5f} to {own.max():.5f}; "
                f"largest absolute gap {np.abs(fresh - saved[rows]).max():.1e}")
        del model

# ---------------------------------------------------------------- summary
head("Summary")
exact = [r for r in ROWS if r["section"] in "0123456" and len(r["section"]) == 1]
bad = [r for r in ROWS if not r["agrees"]]
say(f"   numbers compared with ridge_curve.json on the same subsets and resamples: {len(exact)}; different: {sum(not r['agrees'] for r in exact)}")
other = [r for r in ROWS if r not in exact]
say(f"   further comparisons (fresh draws, different folds, encoding again): {len(other)}; outside the allowed range: {sum(not r['agrees'] for r in other)}")
for r in bad:
    say(f"      DIFFERENT  [{r['section']}] {r['label']}: theirs {r['theirs']}, mine {r['mine']} (allowed {r['allowed']})")
say(f"   total time {time.time() - T0:.0f} s")
if args.json:
    Path(args.json).write_text(json.dumps({"compared": len(ROWS), "different": [r for r in bad], "all": ROWS, "extra": EXTRA}, indent=1, default=str))
    say(f"   wrote {args.json}")
