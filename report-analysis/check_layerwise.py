"""Independent check of layerwise.py (the layer-by-layer analysis of the SigLIP 2 image encoder).

layerwise.py asks two things about each depth of the encoder: how well a linear readout of that
layer predicts people's funniness ratings, and how unevenly the predicted rating rises when a joke
is faded back into an image. This script recomputes its headline numbers with separate code and
compares them with out/layerwise.json. It imports nothing from layerwise.py.

What is done differently here, so that a shared mistake is unlikely:
  - The data are read from the raw files (the three released split files and the pair list), not
    through the shared loader common.py. Scenes are built again from the pair list.
  - A sample of images and of faded pictures is encoded again by a different route: the layers of
    the image tower are called one after another by hand (no hooks, no output_hidden_states), on
    the processor (CPU) and not on the Apple graphics processor. Layer 0 is also computed with
    plain arithmetic from the patch-embedding weights. The results are compared with the features
    that layerwise.py saved, row by row. This checks the layer numbering, the pooling and the
    alignment between files.
  - The ridge readout is solved through a singular value decomposition (layerwise.py uses
    scikit-learn and a linear solve). The penalty is chosen on unrounded validation error.
  - Intervals use other random seeds, and scene resampling is done with weights instead of by
    copying rows, so interval ends should agree only to about 0.01.
  - The steepest-fifth share is written again as a plain loop over pairs and windows. A faster
    array version, used for the shuffled readouts, is tested against the loop.
  - The shuffled readouts use other shuffles (another seed).

Terms (as in layerwise.py):
  layer     L0 is the output of the patch-embedding layer, L1 to L12 the output of each transformer
            block (each averaged over the 196 patches), "pooled" the model's own pooled embedding.
  readout   StandardScaler + ridge regression from one layer's 768 features to people's mean
            rating, fitted on the training images, penalty (alpha) chosen on the validation images.
  scene     an original image together with its edited copy; an unpaired image is its own scene.
  fade      21 pictures per pair: (1 - t) x edited + t x original, t = 0, 0.05, ..., 1, made after
            the image processor; also for the mirror image of the pair.
  share     the share of the whole rise that falls inside the steepest fifth of the fade (a window
            of 4 steps). The window is found in one copy (plain or mirror) and the rise is read at
            the same place in the other copy, both ways, and the two are averaged.
  wiggle    a readout's noise unit: the SD, over pairs and steps, of the difference in curve shape
            between the plain and the mirror copy, divided by the square root of 2.
  clear rise  a rise of at least BAR wiggle units in both copies, where BAR makes the bar equal to
            0.5 rating points for the pooled readout.
  shuffled readout  the same ridge fit after the training ratings were shuffled among the images.
  SD        standard deviation.

Extra checks at the end go beyond the brief. They are marked "EXTRA":
  a. what one fact (is the image an edited copy? which of the four filename groups is it in?)
     already predicts, as a reference for the correlations by layer;
  b. the correlation inside the four filename groups (F, FM, O, M), a stricter version of "within
     edited copies and within unedited images";
  c. other ways of choosing the pairs that count at each layer (a bar in SDs of the layer's own
     ratings; the same number of pairs at every layer);
  d. the shape of single curves (largest single step, width of the main rise), to test the reading
     "S-shaped, not a step";
  e. how unusual the humor readout is among single shuffled readouts when both are scored on the
     same pairs (each shuffled readout takes the humor readout's place in turn).

Run from anywhere (about 3 minutes; about 1 minute with --skip-encode):
  humor-interim/.venv/bin/python humor-interim/report-analysis/check_layerwise.py
Writes out/check_layerwise.json and prints a summary.
"""
import argparse
import glob
import io
import json
import os
import time
import warnings
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "out"
FEAT = OUT / "layerwise_features"
SPLIT_FILES = {"train": ROOT / "data/train.parquet", "validation": ROOT / "data/validation.parquet", "test": ROOT / "pairs/sources/test.parquet"}
LAYER_NAMES = ["layer 0 (patch embedding)"] + [f"layer {k} (block {k})" for k in range(1, 13)] + ["final pooled"]
SHORT = ["L0"] + [f"L{k}" for k in range(1, 13)] + ["pooled"]
NL, POOLED = 14, 13
T = np.linspace(0.0, 1.0, 21)
WIN = 4
ALPHA_GRID = [10.0 ** k for k in range(-3, 6)]
SEED_BOOT, SEED_PAIRBOOT, SEED_SHUFFLE, SEED_SUBSET, SEED_PIXEL = 9051, 9052, 9053, 9054, 9055
N_BOOT, N_PAIRBOOT, N_SHUFFLE, N_STANDIN = 10000, 4000, 1000, 300


def say(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------------------------------------
# Data, read from the raw files
# ---------------------------------------------------------------------------------------------
def read_split(split):
    t = pq.read_table(SPLIT_FILES[split], columns=["image", "range_ratings_mean", "binary_rating"])
    image = t["image"].combine_chunks()
    names = image.field("path").to_pylist()
    y = np.asarray(t["range_ratings_mean"].to_pylist(), float)
    label = np.asarray([int(v) for v in t["binary_rating"].to_pylist()])
    return names, y, label


def prefix_of(names):
    return np.array(["".join(ch for ch in n.split(".")[0] if ch.isalpha()) for n in names])


def load_everything():
    D = {}
    for split in SPLIT_FILES:
        names, y, label = read_split(split)
        D[split] = dict(names=names, y=y, label=label, prefix=prefix_of(names), X=np.load(FEAT / f"readout_{split}.npy", mmap_mode="r"))
        assert D[split]["X"].shape == (len(names), NL, 768), f"{split}: saved features have the wrong shape"
    te = D["test"]
    pairs = pd.read_csv(ROOT / "pairs/test_pairs.csv")
    row_of = {n: i for i, n in enumerate(te["names"])}
    assert len(row_of) == 706, "test filenames are not unique"
    orig = np.array([row_of[n] for n in pairs.original_filename])
    edit = np.array([row_of[n] for n in pairs.edited_filename])
    # the pair list's own indices must point at the same rows as its filenames
    assert (orig == pairs.original_index.to_numpy()).all() and (edit == pairs.edited_index.to_numpy()).all()
    assert len(set(orig)) == len(orig) and len(set(edit)) == len(edit) and not set(orig) & set(edit), "an image is in two pairs"
    assert np.allclose(te["y"][orig], pairs.original_human) and np.allclose(te["y"][edit], pairs.edited_human)
    scene = np.arange(706)
    scene[edit] = orig                                  # an edited copy joins its original's scene
    _, scene = np.unique(scene, return_inverse=True)
    D.update(orig=orig, edit=edit, scene=scene, n_scenes=int(scene.max() + 1), edited=np.isin(te["prefix"], ["M", "FM"]), funny=te["label"] == 1)
    return D


# ---------------------------------------------------------------------------------------------
# Ridge readout through the singular value decomposition of the standardized training features
# ---------------------------------------------------------------------------------------------
class Readout:
    def __init__(self, X_train, y_train):
        X_train = np.asarray(X_train, np.float64)
        self.mu, self.sd = X_train.mean(0), X_train.std(0)
        self.sd[self.sd == 0] = 1.0
        self.U, self.s, self.Vt = np.linalg.svd((X_train - self.mu) / self.sd, full_matrices=False)
        self.ybar = float(y_train.mean())
        self.Uty = self.U.T @ (y_train - self.ybar)

    def z(self, X):
        return (np.asarray(X, np.float64) - self.mu) / self.sd

    def weights(self, alpha, centred_targets=None):
        """Ridge weights for the real ratings, or for other centred targets (one per column)."""
        f = self.s / (self.s ** 2 + alpha)
        if centred_targets is None:
            return self.Vt.T @ (f * self.Uty)
        return self.Vt.T @ (f[:, None] * (self.U.T @ centred_targets))


def rmse(p, y):
    return float(np.sqrt(np.mean((p - y) ** 2)))


def pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def scene_weights(scene, n_scenes, n_boot, seed):
    """One row per resample: how many times each test image is drawn when whole scenes are drawn with repeats."""
    rng = np.random.default_rng(seed)
    W = np.zeros((n_boot, len(scene)))
    for b in range(n_boot):
        W[b] = np.bincount(rng.integers(0, n_scenes, n_scenes), minlength=n_scenes)[scene]
    return W


def weighted_r(W, a, b):
    sw = W.sum(1)
    ma, mb = W @ a / sw, W @ b / sw
    return (W @ (a * b) / sw - ma * mb) / np.sqrt((W @ (a * a) / sw - ma ** 2) * (W @ (b * b) / sw - mb ** 2))


def weighted_r_within(W, a, b, groups):
    """Correlation after each group's own mean is removed from both variables, in every resample."""
    sab, saa, sbb = W @ (a * b), W @ (a * a), W @ (b * b)
    for g in np.unique(groups):
        Wg = W * (groups == g)
        n = Wg.sum(1)
        ma, mb = Wg @ a / n, Wg @ b / n
        sab, saa, sbb = sab - n * ma * mb, saa - n * ma * ma, sbb - n * mb * mb
    return sab / np.sqrt(saa * sbb)


def r_within(a, b, groups):
    a, b = a.astype(float).copy(), b.astype(float).copy()
    for g in np.unique(groups):
        a[groups == g] -= a[groups == g].mean()
        b[groups == g] -= b[groups == g].mean()
    return pearson(a, b)


def pct(values, lo=2.5, hi=97.5):
    values = np.asarray(values, float)
    values = values[~np.isnan(values)]
    return [round(float(v), 3) for v in np.percentile(values, [lo, hi])]


# ---------------------------------------------------------------------------------------------
# The steepest-fifth share: a plain loop (the reference) and an array version (for many readouts)
# ---------------------------------------------------------------------------------------------
def share_one_pair(plain, mirror):
    """plain, mirror: the 21 ratings of one pair along the fade, in the plain and in the mirror copy."""
    def window_rises(c):
        total = c[-1] - c[0]
        r = [(v - c[0]) / total for v in c]
        return [r[i + WIN] - r[i] for i in range(len(c) - WIN)]
    wp, wm = window_rises(plain), window_rises(mirror)
    ip = max(range(len(wp)), key=lambda i: wp[i])        # first of the steepest windows in the plain copy
    im = max(range(len(wm)), key=lambda i: wm[i])
    return 0.5 * (wm[ip] + wp[im]), ip, im, 0.5 * (wp[ip] + wm[im])


def shares_loop(curves):
    """curves: pair x copy x step. Returns the cross-read share, the window places and the same-copy share."""
    out = [share_one_pair(list(c[0]), list(c[1])) for c in curves]
    return (np.array([o[0] for o in out]), np.array([[o[1], o[2]] for o in out]), np.array([o[3] for o in out]))


def shares_array(S):
    """S: ... x pair x copy x step. The cross-read share for every pair."""
    with np.errstate(divide="ignore", invalid="ignore"):
        R = (S - S[..., :1]) / (S[..., -1:] - S[..., :1])
    Wd = R[..., WIN:] - R[..., :-WIN]
    ip, im = Wd[..., 0, :].argmax(-1), Wd[..., 1, :].argmax(-1)
    a = np.take_along_axis(Wd[..., 1, :], ip[..., None], -1)[..., 0]
    b = np.take_along_axis(Wd[..., 0, :], im[..., None], -1)[..., 0]
    return 0.5 * (a + b)


def bend_gap(S):
    """Curve shape (distance from the straight line between the two ends) in the plain copy minus the mirror copy."""
    chord = S[..., :1] + (S[..., -1:] - S[..., :1]) * T
    bend = S - chord
    return bend[..., 0, :] - bend[..., 1, :]


def wiggle_unit(S):
    return bend_gap(S).std(axis=(-2, -1)) / np.sqrt(2)


def keep_rise(S, bar_points):
    total = S[..., -1] - S[..., 0]
    return total.min(-1) >= np.asarray(bar_points)[..., None]


def keep_either(S, bar_points):
    total = S[..., -1] - S[..., 0]
    return (np.sign(total[..., 0]) == np.sign(total[..., 1])) & (np.abs(total).min(-1) >= np.asarray(bar_points)[..., None])


def curve_shape(curves):
    """For single curves (pair x copy x step): the largest single 5% step as a share of the rise, and the
    width of the main rise (from first reaching 10% of the rise to first reaching 90%), as a share of the fade."""
    R = (curves - curves[..., :1]) / (curves[..., -1:] - curves[..., :1])
    largest_step = np.diff(R, axis=-1).max(-1)

    def first_crossing(r, level):
        for i in range(1, len(r)):
            if r[i] >= level:
                return T[i - 1] + (level - r[i - 1]) / (r[i] - r[i - 1]) * (T[i] - T[i - 1]) if r[i] != r[i - 1] else T[i]
        return 1.0
    width = np.array([[first_crossing(r, 0.9) - first_crossing(r, 0.1) for r in pair] for pair in R])
    return largest_step, width


# ---------------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Independent check of layerwise.py")
    parser.add_argument("--skip-encode", action="store_true", help="skip part A (encoding a sample of images again)")
    parser.add_argument("--json", default=str(OUT / "check_layerwise.json"))
    args = parser.parse_args()
    t0 = time.time()
    theirs = json.loads((OUT / "layerwise.json").read_text())
    D = load_everything()
    te, orig, edit, scene, edited, funny = D["test"], D["orig"], D["edit"], D["scene"], D["edited"], D["funny"]
    people, n_pairs = te["y"], len(orig)
    res = {"seeds": dict(scene_resamples=SEED_BOOT, pair_resamples=SEED_PAIRBOOT, shuffles=SEED_SHUFFLE, sample_for_encoding=SEED_SUBSET, pixel_readouts=SEED_PIXEL)}
    compare = []        # every number set side by side: what, layer, theirs, mine, allowed difference

    def cmp(what, layer, theirs_value, mine, tol):
        if theirs_value is None or mine is None:
            return
        compare.append(dict(what=what, layer=layer, theirs=theirs_value, mine=round(float(mine), 4), difference=round(float(mine) - float(theirs_value), 4), allowed=tol,
                            agrees=bool(abs(float(mine) - float(theirs_value)) <= tol)))

    # =========================================================================================
    # Data checks
    # =========================================================================================
    say("Data checks")
    rows_csv = pd.read_csv(ROOT / "pairs/test_rows.csv").sort_values("index")
    from common import load as common_load      # only to compare the shared loader with the raw files
    C = common_load()
    same_partition = len(set(zip(scene.tolist(), C["scene"].tolist()))) == D["n_scenes"] == int(C["scene"].max() + 1)
    unmapped = np.where(edited & ~np.isin(np.arange(706), edit))[0]
    # do the edited-named test images with no row in the pair map have a near twin among the other test images?
    P = np.asarray(te["X"][:, POOLED], np.float64)
    Pn = P / np.linalg.norm(P, axis=1, keepdims=True)
    cos = Pn @ Pn.T
    np.fill_diagonal(cos, -1)
    pair_cos = np.array([cos[o, e] for o, e in zip(orig, edit)])
    twin = [(te["names"][i], te["names"][int(cos[i].argmax())], round(float(cos[i].max()), 3)) for i in unmapped]
    res["data"] = {
        "images": {s: len(D[s]["names"]) for s in SPLIT_FILES}, "test_pairs": n_pairs, "test_scenes": D["n_scenes"],
        "test_rows_csv_matches_test_file": bool((rows_csv.filename.to_numpy() == np.array(te["names"])).all() and np.allclose(rows_csv.human_rating, people)),
        "funny_label_matches_test_rows_csv": bool(((rows_csv.binary_rating.to_numpy() == 1) == funny).all()),
        "common_py_people_funny_edited_pairs_match": bool(np.allclose(C["people"], people) and (C["funny"] == funny).all() and (C["edited"] == edited).all() and (C["orig"] == orig).all() and (C["edit"] == edit).all()),
        "common_py_scenes_are_the_same_partition": bool(same_partition),
        "every_pair_inside_one_scene": bool((scene[orig] == scene[edit]).all()), "no_image_in_two_pairs": True,
        "test_images_by_filename_group": {g: int((te["prefix"] == g).sum()) for g in ["F", "FM", "O", "M"]},
        "pairs_by_kind": {"F with FM": int(((te["prefix"][orig] == "F") & (te["prefix"][edit] == "FM")).sum()), "O with M": int(((te["prefix"][orig] == "O") & (te["prefix"][edit] == "M")).sum())},
        "edited_named_test_images_with_no_row_in_the_pair_map": int(len(unmapped)),
        "of_those_with_another_test_image_above_0.85_cosine_in_the_pooled_embedding": int(sum(t[2] > 0.85 for t in twin)),
        "of_those_above_0.90": int(sum(t[2] > 0.90 for t in twin)),
        "closest_five_of_those": sorted(twin, key=lambda t: -t[2])[:5],
        "for_scale_cosine_between_an_original_and_its_own_edited_copy_median_and_5th_percentile": [round(float(np.median(pair_cos)), 3), round(float(np.percentile(pair_cos, 5)), 3)],
    }
    say(" ", json.dumps({k: v for k, v in res["data"].items() if k != "closest_five_of_those"}))

    # =========================================================================================
    # Part B. One readout per layer (own ridge, own resampling)
    # =========================================================================================
    say("Part B: readouts per layer")
    Wb = scene_weights(scene, D["n_scenes"], N_BOOT, SEED_BOOT)
    pair_draws = np.random.default_rng(SEED_PAIRBOOT).integers(0, n_pairs, (N_PAIRBOOT, n_pairs))
    ytr, yva = D["train"]["y"], D["validation"]["y"]
    train_mean = float(ytr.mean())
    fits, preds, alpha_of, boot_r, readout_rows = {}, {}, {}, {}, []
    preds_fixed = {}
    for L in range(NL):
        fit = Readout(D["train"]["X"][:, L], ytr)
        Zva, Zte = fit.z(D["validation"]["X"][:, L]), fit.z(te["X"][:, L])
        val_rmse = [rmse(Zva @ fit.weights(a) + fit.ybar, yva) for a in ALPHA_GRID]
        alpha = ALPHA_GRID[int(np.argmin(val_rmse))]
        w = fit.weights(alpha)
        p = Zte @ w + fit.ybar
        fits[L], preds[L], alpha_of[L] = (fit, w), p, alpha
        preds_fixed[L] = Zte @ fit.weights(1e4) + fit.ybar
        drop = p[orig] - p[edit]
        boot_r[L] = weighted_r(Wb, p, people)
        b_rmse = np.sqrt(Wb @ ((p - people) ** 2) / Wb.sum(1))
        b_lead = np.sqrt(Wb @ ((train_mean - people) ** 2) / Wb.sum(1)) - b_rmse
        row = dict(layer=SHORT[L], alpha=alpha, validation_rmse=round(min(val_rmse), 4), alpha_at_grid_edge=bool(alpha in (ALPHA_GRID[0], ALPHA_GRID[-1])),
                   r=round(pearson(p, people), 3), r_interval=pct(boot_r[L]), rmse=round(rmse(p, people), 3), rmse_interval=pct(b_rmse),
                   rmse_lead_over_training_mean=round(rmse(np.full(706, train_mean), people) - rmse(p, people), 3), rmse_lead_interval=pct(b_lead),
                   funny_or_not_top_half=round(float(np.mean((p > np.median(p)) == funny)), 3),
                   pair_mean_drop=round(float(drop.mean()), 3), pair_mean_drop_interval=pct(drop[pair_draws].mean(1)), original_rated_higher=round(float((drop > 0).mean()), 3),
                   sd_of_test_ratings=round(float(p.std(ddof=1)), 3), drop_in_sds=round(float(drop.mean() / p.std(ddof=1)), 3),
                   r_alpha_10000=round(pearson(preds_fixed[L], people), 3),
                   r_within_edit_status=round(r_within(p, people, edited), 3), r_within_edit_status_interval=pct(weighted_r_within(Wb, p, people, edited)),
                   r_among_unedited=round(pearson(p[~edited], people[~edited]), 3), r_among_unedited_interval=pct(weighted_r(Wb * ~edited, p, people)),
                   r_among_edited=round(pearson(p[edited], people[edited]), 3), r_among_edited_interval=pct(weighted_r(Wb * edited, p, people)),
                   # EXTRA b: inside the four filename groups
                   r_within_four_filename_groups=round(r_within(p, people, te["prefix"]), 3), r_within_four_filename_groups_interval=pct(weighted_r_within(Wb, p, people, te["prefix"])),
                   **{f"r_among_{g}": round(pearson(p[te["prefix"] == g], people[te["prefix"] == g]), 3) for g in ["F", "FM", "O", "M"]})
        # how well does the humor readout's rating tell edited copies from unedited images (area under the curve)?
        rank = pd.Series(p).rank().to_numpy()
        row["auc_edited_vs_unedited_from_the_humor_rating"] = round(float((rank[~edited].sum() - (~edited).sum() * ((~edited).sum() + 1) / 2) / ((~edited).sum() * edited.sum())), 3)
        readout_rows.append(row)
        t = theirs["readouts"][LAYER_NAMES[L]]
        cmp("alpha chosen on validation", SHORT[L], t["alpha_chosen_on_validation"], alpha, 0)
        cmp("test r", SHORT[L], t["test_pearson_r"]["value"], pearson(p, people), 0.0011)
        cmp("test r, interval low", SHORT[L], t["test_pearson_r"]["interval"][0], row["r_interval"][0], 0.012)
        cmp("test r, interval high", SHORT[L], t["test_pearson_r"]["interval"][1], row["r_interval"][1], 0.012)
        cmp("test RMSE", SHORT[L], t["test_rmse"]["value"], rmse(p, people), 0.0011)
        cmp("test RMSE, interval low", SHORT[L], t["test_rmse"]["interval"][0], row["rmse_interval"][0], 0.012)
        cmp("test RMSE, interval high", SHORT[L], t["test_rmse"]["interval"][1], row["rmse_interval"][1], 0.012)
        cmp("funny or not", SHORT[L], t["funny_or_not_accuracy_top_half"]["value"], row["funny_or_not_top_half"], 0.0011)
        cmp("pair mean drop", SHORT[L], t["pair_mean_drop"]["value"], drop.mean(), 0.0011)
        cmp("original rated higher", SHORT[L], t["pair_original_rated_higher_share"]["value"], (drop > 0).mean(), 0.0011)
        cmp("r within edit status", SHORT[L], t["test_pearson_r_within_edit_status"]["value"], row["r_within_edit_status"], 0.0011)
        cmp("r among unedited", SHORT[L], t["test_pearson_r_among_unedited_images"]["value"], row["r_among_unedited"], 0.0011)
        cmp("r among unedited, interval low", SHORT[L], t["test_pearson_r_among_unedited_images"]["interval"][0], row["r_among_unedited_interval"][0], 0.015)
        cmp("r among edited copies", SHORT[L], t["test_pearson_r_among_edited_copies"]["value"], row["r_among_edited"], 0.0011)
        cmp("r with alpha 10,000", SHORT[L], t["with_alpha_10000_at_every_layer"]["test_pearson_r"], row["r_alpha_10000"], 0.0011)
        cmp("RMSE lead over training mean", SHORT[L], t["rmse_lead_over_training_mean_baseline"]["value"], row["rmse_lead_over_training_mean"], 0.0011)
    res["readouts"] = readout_rows
    d = boot_r[POOLED] - boot_r[12]
    res["pooled_minus_block_12_in_r"] = dict(value=round(readout_rows[POOLED]["r"] - readout_rows[12]["r"], 3), interval=pct(d), share_of_resamples_at_or_below_zero=round(float((d <= 0).mean()), 4))
    t = theirs["readouts"][LAYER_NAMES[12]]["test_pearson_r_minus_final_pooled"]
    cmp("block 12 minus pooled in r, interval low", "L12", t["interval"][0], -pct(d)[1], 0.012)
    cmp("block 12 minus pooled in r, interval high", "L12", t["interval"][1], -pct(d)[0], 0.012)
    res["steps_in_r_from_one_layer_to_the_next"] = [dict(layer=SHORT[L], change=round(readout_rows[L]["r"] - readout_rows[L - 1]["r"], 3), interval=pct(boot_r[L] - boot_r[L - 1])) for L in range(1, NL)]
    res["r_never_falls_with_alpha_10000_from_block_1_to_12"] = bool(all(readout_rows[L]["r_alpha_10000"] >= readout_rows[L - 1]["r_alpha_10000"] - 1e-9 for L in range(2, 13)))
    # the main pipeline's own saved features and test ratings
    main = {s: np.load(ROOT / f"daniel-repo/outputs/features/siglip2_{s}.npz") for s in SPLIT_FILES}
    res["pooled_vs_main_pipeline_saved_features_max_abs_diff"] = {s: float(np.abs(main[s]["X"] - np.asarray(D[s]["X"][:, POOLED])).max()) for s in SPLIT_FILES}
    main_pred = pd.read_csv(ROOT / "daniel-repo/outputs/predictions/siglip2_ridge_test.csv").sort_values("index").predicted_rating.to_numpy()
    res["pooled_readout_vs_main_pipeline_test_ratings_max_abs_diff"] = float(np.abs(main_pred - preds[POOLED]).max())
    for r in readout_rows:
        say(f"  {r['layer']:6s} alpha {r['alpha']:<8g} r {r['r']:.3f} {r['r_interval']} RMSE {r['rmse']:.3f} funny {r['funny_or_not_top_half']:.3f} drop {r['pair_mean_drop']:.3f} higher {r['original_rated_higher']:.3f} "
            f"| within edit {r['r_within_edit_status']:.3f} within 4 groups {r['r_within_four_filename_groups']:.3f} {r['r_within_four_filename_groups_interval']} | AUC edit {r['auc_edited_vs_unedited_from_the_humor_rating']:.3f}")
    say("  pooled minus block 12 in r:", res["pooled_minus_block_12_in_r"])

    # ---------- EXTRA a: what one fact already predicts ----------
    def group_mean_predictor(groups_train, groups_test):
        means = {g: float(ytr[groups_train == g].mean()) for g in np.unique(groups_train)}
        return np.array([means[g] for g in groups_test]), means
    tr_edited = np.isin(D["train"]["prefix"], ["M", "FM"])
    one_fact = {}
    for name, (gtr, gte) in {"edited copy or not": (tr_edited, edited), "which of the four filename groups": (D["train"]["prefix"], te["prefix"])}.items():
        q, means = group_mean_predictor(gtr, gte)
        one_fact[name] = dict(training_means={str(k): round(v, 3) for k, v in means.items()}, test_r=round(pearson(q, people), 3), test_r_interval=pct(weighted_r(Wb, q, people)),
                              test_rmse=round(rmse(q, people), 3), funny_or_not_top_half_rule="not defined (ties)", layers_whose_r_interval_lies_wholly_above=[SHORT[L] for L in range(NL) if np.percentile(boot_r[L] - weighted_r(Wb, q, people), 2.5) > 0],
                              pooled_minus_this_in_r=dict(value=round(readout_rows[POOLED]["r"] - pearson(q, people), 3), interval=pct(boot_r[POOLED] - weighted_r(Wb, q, people))))
    one_fact["funny_or_not_accuracy_of_calling_every_unedited_image_funny"] = round(float(np.mean((~edited) == funny)), 3)
    res["extra_a_one_fact_references"] = one_fact
    say("  EXTRA a, one-fact references:", json.dumps(one_fact))

    # =========================================================================================
    # Part A. Encode a sample again by hand and compare with the saved features
    # =========================================================================================
    if not args.skip_encode:
        say("Part A: encoding a sample again (layers called by hand, on the CPU)")
        import torch
        from PIL import Image
        from transformers import AutoImageProcessor, AutoModel
        weights = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--google--siglip2-base-patch16-224/snapshots/*/"))[0]
        import copy
        processor, model = AutoImageProcessor.from_pretrained(weights), AutoModel.from_pretrained(weights).eval()
        tower = model.vision_model
        assert len(tower.encoder.layers) == 12
        conv_w = tower.embeddings.patch_embedding.weight.detach().double().numpy().reshape(768, -1)
        conv_b = tower.embeddings.patch_embedding.bias.detach().double().numpy()
        position = tower.embeddings.position_embedding.weight.detach().double().numpy()
        assert position.shape == (196, 768)
        have_mps = torch.backends.mps.is_available()
        models = {"cpu": model}
        if have_mps:
            models["mps"] = copy.deepcopy(model).to("mps").eval()

        def by_hand(pixels, device="cpu"):
            """Embedding layer, then the 12 blocks one at a time, then the final normalization and the pooling head."""
            m = models[device].vision_model
            with torch.no_grad():
                x = m.embeddings(pixels.to(device))
                assert x.shape[1:] == (196, 768)
                kept = [x.mean(1)]
                for block in m.encoder.layers:
                    x = block(x, None)
                    kept.append(x.mean(1))
                kept.append(m.head(m.post_layernorm(x)))
                library = models[device].get_image_features(pixel_values=pixels.to(device))
                library = library if isinstance(library, torch.Tensor) else library.pooler_output
                gap = float((library - kept[-1]).abs().max())
            return torch.stack(kept, 1).float().cpu().double().numpy(), gap

        def layer0_by_arithmetic(pixels):
            """Mean over patches of (patch pixels x weights + bias + position code) = weights x mean patch + bias + mean position code."""
            px = pixels.double().numpy()
            mean_patch = px.reshape(len(px), 3, 14, 16, 14, 16).mean(axis=(2, 4)).reshape(len(px), -1)
            return mean_patch @ conv_w.T + conv_b + position.mean(0)

        rng = np.random.default_rng(SEED_SUBSET)
        sample = {"test": np.sort(rng.choice(706, 64, replace=False)), "train": np.sort(rng.choice(2136, 48, replace=False)), "validation": np.sort(rng.choice(703, 32, replace=False))}
        feature_gap, rating_gap, l0_gap, pooled_gap, mps_gap = np.zeros(NL), np.zeros(NL), 0.0, 0.0, np.zeros(NL)
        n_images = 0
        for split, rows in sample.items():
            column = pq.read_table(SPLIT_FILES[split], columns=["image"])["image"]
            for start in range(0, len(rows), 16):
                chunk = rows[start:start + 16]
                pixels = processor(images=[Image.open(io.BytesIO(column[int(i)].as_py()["bytes"])).convert("RGB") for i in chunk], return_tensors="pt")["pixel_values"].float()
                mine, gap = by_hand(pixels)
                saved = np.asarray(D[split]["X"][chunk], np.float64)
                feature_gap = np.maximum(feature_gap, np.abs(mine - saved).max(axis=(0, 2)))
                for L in range(NL):
                    fit, w = fits[L]
                    rating_gap[L] = max(rating_gap[L], np.abs(fit.z(mine[:, L]) @ w - fit.z(saved[:, L]) @ w).max())
                l0_gap, pooled_gap = max(l0_gap, float(np.abs(layer0_by_arithmetic(pixels) - saved[:, 0]).max())), max(pooled_gap, gap)
                if have_mps:
                    mps_gap = np.maximum(mps_gap, np.abs(by_hand(pixels, "mps")[0] - saved).max(axis=(0, 2)))
                n_images += len(chunk)
        # faded pictures of a sample of pairs, blended again as fade_in_test.py does (after the processor; plain and mirrored)
        fade_saved = np.load(FEAT / "fade.npy", mmap_mode="r")
        column = pq.read_table(SPLIT_FILES["test"], columns=["image"])["image"]
        open_image = lambda i: Image.open(io.BytesIO(column[int(i)].as_py()["bytes"])).convert("RGB")
        fade_pairs = np.sort(rng.choice(n_pairs, 10, replace=False))
        t32 = torch.from_numpy(np.linspace(0, 1, 21).astype(np.float32))[:, None, None, None]
        fade_feature_gap, fade_rating_gap, fade_l0_gap, fade_mps_gap = np.zeros(NL), np.zeros(NL), 0.0, np.zeros(NL)
        pixel_weights = np.random.default_rng(SEED_PIXEL).standard_normal(3 * 224 * 224)
        pixel_shares, pixel_line_gap = [], 0.0
        anchor_pairs = np.arange(n_pairs)                 # the pixel anchor needs no encoder, so every pair is used
        unchanged = np.zeros(n_pairs)                     # share of pixels the edit leaves alone (the rule of blur_control.py)
        for k in range(n_pairs):
            e_px, o_px = processor(images=[open_image(edit[k]), open_image(orig[k])], return_tensors="pt")["pixel_values"].float()
            unchanged[k] = float(((e_px - o_px).abs().max(dim=0).values < 0.1).float().mean())
            scores = []
            for mirror in (0, 1):
                a, b = (e_px.flip(-1), o_px.flip(-1)) if mirror else (e_px, o_px)
                stack = (1 - t32) * a[None] + t32 * b[None]
                flat = stack.reshape(21, -1).double().numpy()
                scores.append(flat @ pixel_weights)
                if k in fade_pairs:
                    mine, _ = by_hand(stack)
                    saved = np.asarray(fade_saved[k, mirror], np.float64)
                    fade_feature_gap = np.maximum(fade_feature_gap, np.abs(mine - saved).max(axis=(0, 2)))
                    for L in range(NL):
                        fit, w = fits[L]
                        fade_rating_gap[L] = max(fade_rating_gap[L], np.abs(fit.z(mine[:, L]) @ w - fit.z(saved[:, L]) @ w).max())
                    fade_l0_gap = max(fade_l0_gap, float(np.abs(layer0_by_arithmetic(stack) - saved[:, 0]).max()))
                    if have_mps:
                        fade_mps_gap = np.maximum(fade_mps_gap, np.abs(by_hand(stack, "mps")[0] - saved).max(axis=(0, 2)))
                    n_images += 21
            # Part F: a random linear readout of the pixels must rise in a straight line
            s = np.array(scores)
            pixel_shares.append(share_one_pair(list(s[0]), list(s[1]))[0])
            pixel_line_gap = max(pixel_line_gap, float(np.abs(s - (s[:, :1] + (s[:, -1:] - s[:, :1]) * T)).max() / np.abs(s[:, -1] - s[:, 0]).min()))
        feature_scale = [float(np.asarray(D["train"]["X"][:, L], np.float64).std(0).mean()) for L in range(NL)]
        saved_unchanged = np.load(FEAT / "extras.npz")["unchanged"]
        res["well_aligned_pairs"] = {"my_share_of_unchanged_pixels_vs_saved_max_abs_diff": float(f"{np.abs(unchanged - saved_unchanged).max():.2g}"), "pairs_with_at_least_80pct_unchanged": int((unchanged >= 0.8).sum()),
                                     "count_in_layerwise_json": theirs["setup"]["well_aligned_pairs"]}
        D["aligned"] = unchanged >= 0.8
        res["part_a_encoded_again"] = {
            "images_encoded_again": n_images, "of_which_faded_pictures": int(len(fade_pairs) * 42), "sample": {s: int(len(r)) for s, r in sample.items()}, "fade_pairs": [int(k) for k in fade_pairs],
            "by_hand_pooled_vs_get_image_features_max_abs_diff": pooled_gap,
            "layer_0_by_arithmetic_vs_saved_max_abs_diff": max(l0_gap, fade_l0_gap),
            "typical_size_of_a_feature_sd_over_training_images": [round(v, 4) for v in feature_scale],
            "cpu_by_hand_vs_saved_features_max_abs_diff_by_layer": [float(f"{v:.2g}") for v in np.maximum(feature_gap, fade_feature_gap)],
            "cpu_by_hand_vs_saved_in_rating_points_by_layer": [float(f"{v:.2g}") for v in np.maximum(rating_gap, fade_rating_gap)],
            "mps_by_hand_vs_saved_features_max_abs_diff_by_layer": [float(f"{v:.2g}") for v in np.maximum(mps_gap, fade_mps_gap)] if have_mps else None,
            "pixel_anchor": {"pairs": int(len(anchor_pairs)), "median_share": round(float(np.median(pixel_shares)), 6), "largest_departure_from_0.20": float(f"{np.abs(np.array(pixel_shares) - 0.2).max():.2g}"),
                             "largest_distance_from_a_straight_line_as_share_of_the_change": float(f"{pixel_line_gap:.2g}")},
        }
        say(" ", json.dumps(res["part_a_encoded_again"]))
        say(" ", json.dumps(res["well_aligned_pairs"]))
        del model, tower, models

    # =========================================================================================
    # Part C. Fade-in per layer (own code)
    # =========================================================================================
    say("Part C: fade-in per layer")
    fade = np.load(FEAT / "fade.npy", mmap_mode="r")
    assert fade.shape == (n_pairs, 2, 21, NL, 768)
    saved_curves = np.load(OUT / "layerwise_curves.npz")
    Zf, curves, curves_fixed = {}, np.zeros((NL, n_pairs, 2, 21)), np.zeros((NL, n_pairs, 2, 21))
    align = []
    for L in range(NL):
        fit, w = fits[L]
        F = np.asarray(fade[:, :, :, L], np.float64)
        Zf[L] = fit.z(F)
        curves[L] = Zf[L] @ w + fit.ybar
        curves_fixed[L] = Zf[L] @ fit.weights(1e4) + fit.ybar
        # the two ends of every plain fade must be the edited image and the original of that pair, as rated in part B
        end_gap = max(np.abs(curves[L][:, 0, 0] - preds[L][edit]).max(), np.abs(curves[L][:, 0, -1] - preds[L][orig]).max())
        feat_gap = max(np.abs(F[:, 0, 0] - np.asarray(te["X"][edit, L], np.float64)).max(), np.abs(F[:, 0, -1] - np.asarray(te["X"][orig, L], np.float64)).max())
        # what the gap would be if the pair list were shifted by one row (to show the check has teeth)
        wrong = np.abs(curves[L][:, 0, 0] - preds[L][np.roll(edit, 1)]).max()
        align.append(dict(layer=SHORT[L], fade_ends_vs_test_images_in_rating_points=float(f"{end_gap:.2g}"), in_feature_units=float(f"{feat_gap:.2g}"), same_check_with_pairs_shifted_by_one=float(f"{wrong:.2g}"),
                          my_curves_vs_their_saved_curves_max_abs_diff=float(f"{np.abs(curves[L] - saved_curves['rating_curves'][L]).max():.2g}")))
    res["alignment_of_fade_with_pairs"] = align
    say("  fade ends vs test images (rating points), by layer:", [a["fade_ends_vs_test_images_in_rating_points"] for a in align], "| shifted by one:", [a["same_check_with_pairs_shifted_by_one"] for a in align][:3], "...")
    # layer 0 must be exactly linear in the fade (it is linear in the pixels)
    F0 = np.asarray(fade[:, :, :, 0], np.float64)
    chord0 = F0[:, :, :1] + (F0[:, :, -1:] - F0[:, :, :1]) * T[None, None, :, None]
    res["layer_0_features_distance_from_a_straight_line_as_share_of_the_change"] = float(f"{(np.linalg.norm(F0 - chord0, axis=-1).max(-1) / np.linalg.norm(F0[:, :, -1] - F0[:, :, 0], axis=-1)).max():.2g}")
    F1 = np.asarray(fade[:, :, :, 1], np.float64)
    chord1 = F1[:, :, :1] + (F1[:, :, -1:] - F1[:, :, :1]) * T[None, None, :, None]
    res["for_contrast_the_same_for_block_1_median"] = float(f"{np.median(np.linalg.norm(F1 - chord1, axis=-1).max(-1) / np.linalg.norm(F1[:, :, -1] - F1[:, :, 0], axis=-1)):.2g}")
    del F0, F1, chord0, chord1

    # the array version of the share must equal the plain loop
    loop_vs_array = max(float(np.nanmax(np.abs(shares_loop(curves[L])[0] - shares_array(curves[L])))) for L in range(1, NL))
    res["share_loop_vs_array_version_max_abs_diff"] = loop_vs_array
    # reference curves
    logistic = lambda width, centre=0.5: 1 / (1 + np.exp(-2 * np.log(9) / width * (T - centre)))
    step_at = lambda i: (np.arange(21) > i).astype(float)
    ref = lambda a, b=None: round(float(share_one_pair(list(a), list(a if b is None else b))[0]), 3)
    res["reference_curves"] = {
        "straight line": ref(T), "t squared": ref(T ** 2), "square root of t": ref(np.sqrt(T)),
        "S-curve, 10-90% rise over 80% of the fade": ref(logistic(0.8)), "over 44%": ref(logistic(0.44)), "over 33%": ref(logistic(0.33)),
        "one step, at the same place in both copies": ref(step_at(9)),
        "one step, 15% of the fade apart in the two copies": ref(step_at(8), step_at(11)),
        "one step, 25% of the fade apart in the two copies": ref(step_at(6), step_at(11)),
        "S-curve over 33%, centres 20% of the fade apart in the two copies": ref(logistic(0.33, 0.4), logistic(0.33, 0.6)),
    }
    for key, mine_key in (("straight line", "straight line"), ("t squared (slow start, then faster)", "t squared"), ("square root of t (fast start, then slower)", "square root of t"), ("one sudden step", "one step, at the same place in both copies"),
                          ("S-curve whose 10%-to-90% rise takes 80% of the fade", "S-curve, 10-90% rise over 80% of the fade"), ("S-curve whose 10%-to-90% rise takes 44% of the fade", "over 44%"), ("S-curve whose 10%-to-90% rise takes 33% of the fade", "over 33%")):
        cmp("reference curve: " + key, "-", theirs["reference_curves_share_in_steepest_fifth"][key], res["reference_curves"][mine_key], 0.0011)
    # the two single-curve descriptions used in EXTRA d, on curves of known shape (largest single step, width of the main rise)
    res["reference_curves_single_curve_shape"] = {name: [round(float(v[0, 0]), 3) for v in curve_shape(np.stack([c, c])[None])] for name, c in
                                                  (("straight line", T), ("t squared", T ** 2), ("S-curve over 80%", logistic(0.8)), ("S-curve over 44%", logistic(0.44)), ("S-curve over 33%", logistic(0.33)), ("one step", step_at(9)))}

    wig = np.array([float(wiggle_unit(curves[L])) for L in range(NL)])
    BAR = 0.5 / wig[POOLED]
    cmp("bar in wiggle units", "pooled", theirs["setup"]["bar_in_wiggle_units"], BAR, 0.0011)
    sd_pred = np.array([preds[L].std(ddof=1) for L in range(NL)])
    fade_rows, share, keep = [], {}, {}
    for L in range(NL):
        s = curves[L]
        share[L], where, same_copy = shares_loop(s)
        total = s[:, :, -1] - s[:, :, 0]
        keep[L] = total.min(1) >= BAR * wig[L]
        k = keep[L]
        row = dict(layer=SHORT[L], wiggle_in_rating_points=float(f"{wig[L]:.4g}"), bar_in_rating_points=float(f"{BAR * wig[L]:.4g}"), bar_in_sds_of_the_layers_test_ratings=round(float(BAR * wig[L] / sd_pred[L]), 3),
                   pairs_with_a_clear_rise=int(k.sum()), median_share=round(float(np.median(share[L][k])), 3), mean_rise_all_pairs_equals_pair_drop=bool(abs(total[:, 0].mean() - (preds[L][orig] - preds[L][edit]).mean()) < 1e-3))
        # interval: resample pairs; the wiggle unit and the pairs that count are worked out again each time
        gap = bend_gap(s)
        draws = np.full(N_PAIRBOOT, np.nan)
        for b in range(N_PAIRBOOT):
            i = pair_draws[b]
            kb = total[i].min(1) >= BAR * gap[i].std() / np.sqrt(2)
            if kb.sum() >= 30:
                draws[b] = np.median(share[L][i][kb])
        row["median_share_interval"] = pct(draws)
        if L > 0:
            row["median_share_window_found_and_read_in_the_same_copy"] = round(float(np.median(same_copy[k])), 3)
            row["steepest_window_within_10pct_in_the_two_copies"] = round(float((np.abs(where[k, 0] - where[k, 1]) <= 2).mean()), 3)
            # EXTRA d: the shape of single curves
            largest_step, width = curve_shape(s[k])
            row["single_curves"] = dict(median_largest_single_step_as_share_of_rise=round(float(np.median(largest_step)), 3), share_of_curves_with_one_step_over_half_the_rise=round(float((largest_step > 0.5).mean()), 3),
                                        median_width_of_main_rise_10_to_90pct_as_share_of_fade=round(float(np.median(width)), 3), share_of_pairs_with_share_above_0_8=round(float((share[L][k] > 0.8).mean()), 3),
                                        share_of_steps_that_go_up_median=round(float(np.median((np.diff(s[k], axis=-1) > 0).mean(axis=(1, 2)))), 3))
            # EXTRA c: other ways of choosing the pairs that count
            k_sd = total.min(1) >= (0.5 / sd_pred[POOLED]) * sd_pred[L]                 # the same bar in SDs of the layer's own test ratings
            top = np.argsort(-total.min(1))[:165]                                          # the 165 pairs with the largest rise at this layer
            k_fix = keep_rise(curves_fixed[L], 0.5 / float(wiggle_unit(curves_fixed[POOLED])) * float(wiggle_unit(curves_fixed[L])))
            row["other_rules"] = dict(bar_in_sds_of_the_layers_ratings=dict(pairs=int(k_sd.sum()), median_share=round(float(np.median(share[L][k_sd])), 3) if k_sd.sum() >= 30 else None),
                                      the_165_pairs_with_the_largest_rise=dict(smallest_rise_in_wiggle_units=round(float(total.min(1)[top].min() / wig[L]), 2), median_share=round(float(np.median(share[L][top])), 3)),
                                      alpha_10000=dict(pairs=int(k_fix.sum()), median_share=round(float(np.median(shares_loop(curves_fixed[L])[0][k_fix])), 3)))
        fade_rows.append(row)
        t = theirs["fade_in"][LAYER_NAMES[L]]
        if "aligned" in D and L > 0:       # pairs in which the edit leaves at least 80% of the pixels alone, from my own pixel comparison
            for label, sub, key in (("well_aligned_pairs", k & D["aligned"], "well_aligned_pairs_only"), ("other_pairs", k & ~D["aligned"], "other_pairs_only")):
                row[label] = dict(pairs=int(sub.sum()), median_share=round(float(np.median(share[L][sub])), 3))
                cmp(f"share on {label.replace('_', ' ')}", SHORT[L], t["sensitivity"][key]["median_share"], row[label]["median_share"], 0.0011)
                cmp(f"number of {label.replace('_', ' ')}", SHORT[L], t["sensitivity"][key]["pairs"], row[label]["pairs"], 0)
        cmp("pairs with a clear rise", SHORT[L], t["pairs_with_a_clear_rise"], k.sum(), 0)
        cmp("humor readout, median share", SHORT[L], t["median_share_in_steepest_fifth"]["value"], np.median(share[L][k]), 0.0011)
        cmp("humor readout, share interval low", SHORT[L], t["median_share_in_steepest_fifth"]["interval"][0], row["median_share_interval"][0], 0.02)
        cmp("humor readout, share interval high", SHORT[L], t["median_share_in_steepest_fifth"]["interval"][1], row["median_share_interval"][1], 0.02)
        if L > 0:
            cmp("humor share with alpha 10,000", SHORT[L], t["with_alpha_10000_at_every_layer"]["humor_median_share"], row["other_rules"]["alpha_10000"]["median_share"], 0.0011)
            cmp("pairs with alpha 10,000", SHORT[L], t["with_alpha_10000_at_every_layer"]["pairs_with_a_clear_rise"], row["other_rules"]["alpha_10000"]["pairs"], 0)
    every = np.all([keep[L] for L in range(1, NL)], axis=0)
    for L in range(NL):
        fade_rows[L]["same_pairs_at_every_layer_from_block_1"] = dict(pairs=int(every.sum()), median_share=round(float(np.median(share[L][every])), 3))
        cmp("share on the pairs that count at every layer", SHORT[L], theirs["fade_in"][LAYER_NAMES[L]]["sensitivity"]["pairs_with_a_clear_rise_at_every_layer_from_1_up"]["median_share"], np.median(share[L][every]), 0.0011)
    res["fade_in"] = fade_rows
    # the old result of fade_in_test.py, from the main pipeline's own saved features and my share
    old = np.load(ROOT / "artem-tests/fade_in_curves.npz")["scores"].astype(np.float64)
    old_keep = (old[:, :, -1] - old[:, :, 0]).min(1) >= 0.5
    res["fade_in_test_py_saved_curves"] = dict(pairs=int(old_keep.sum()), median_share=round(float(np.median(shares_loop(old[old_keep])[0])), 3), my_pooled_curves_vs_these_max_abs_diff=float(f"{np.abs(old - curves[POOLED]).max():.2g}"))
    for r in fade_rows:
        say(f"  {r['layer']:6s} pairs {r['pairs_with_a_clear_rise']:3d} share {r['median_share']:.3f} {r['median_share_interval']} bar {r['bar_in_rating_points']:.3g} pts = {r['bar_in_sds_of_the_layers_test_ratings']:.2f} SD"
            + (f" | SD-bar {r['other_rules']['bar_in_sds_of_the_layers_ratings']} top-165 {r['other_rules']['the_165_pairs_with_the_largest_rise']['median_share']} | step {r['single_curves']['median_largest_single_step_as_share_of_rise']} width {r['single_curves']['median_width_of_main_rise_10_to_90pct_as_share_of_fade']}" if "other_rules" in r else ""))

    # =========================================================================================
    # Part D. Shuffled readouts
    # =========================================================================================
    say(f"Part D: {N_SHUFFLE} shuffled readouts per layer, five sets of shuffles")
    centred = ytr - train_mean
    bar_fixed = 0.5 / float(wiggle_unit(curves_fixed[POOLED]))
    humor = {L: {"own": (share[L], keep[L]), "fixed": (shares_loop(curves_fixed[L])[0], keep_rise(curves_fixed[L], bar_fixed * float(wiggle_unit(curves_fixed[L]))))} for L in range(1, NL)}

    def shuffled_control(seed, n_shuffles, stand_ins=0, fixed_alpha=False):
        """Readouts fitted to shuffled training ratings, for every layer from block 1 up. The same shuffles at every layer."""
        rng = np.random.default_rng(seed)
        targets = np.stack([centred[rng.permutation(len(ytr))] for _ in range(n_shuffles)], 1)       # training image x shuffle
        boot = np.random.default_rng(seed + 1)
        rows = []
        for L in range(1, NL):
            fit, _ = fits[L]
            alpha, bar_here = (1e4, bar_fixed) if fixed_alpha else (alpha_of[L], BAR)
            h_share, h_keep = humor[L]["fixed" if fixed_alpha else "own"]
            S = np.ascontiguousarray(np.moveaxis((Zf[L].reshape(-1, 768) @ fit.weights(alpha, targets)).reshape(n_pairs, 2, 21, n_shuffles), 3, 0))     # shuffle x pair x copy x step
            sh = shares_array(S)
            ks = keep_either(S, bar_here * wiggle_unit(S))
            n_kept = ks.sum(1)
            med = np.array([np.median(sh[i][ks[i]]) if n_kept[i] >= 20 else np.nan for i in range(n_shuffles)])
            ok = ~np.isnan(med)
            h = float(np.median(h_share[h_keep]))
            block = dict(layer=SHORT[L], alpha=alpha, shuffles=n_shuffles, shuffles_with_at_least_20_pairs=int(ok.sum()), median_pairs_that_count=int(np.median(n_kept)),
                         mean_of_median_share=round(float(med[ok].mean()), 3), sd=round(float(med[ok].std()), 3), middle_95pct=pct(med[ok]),
                         humor_median_share=round(h, 3), share_of_shuffled_readouts_at_least_as_steep=round(float((med[ok] >= h).mean()), 3),
                         share_of_steps_in_the_direction_of_the_change_median=round(float(np.median((np.sign(np.diff(S, axis=-1)) == np.sign(S[..., -1] - S[..., 0])[..., None]).mean(axis=(-2, -1))[ks])), 3))
            # the same pairs: for every pair with a clear rise for the humor readout, the shuffled readouts for which that pair also changes clearly
            count = ks.sum(0)
            use = h_keep & (count >= 20)
            masked = np.where(ks[:, use], sh[:, use], np.nan)
            b = np.nanmedian(masked, axis=0)
            a = h_share[use]
            rank = np.nansum(masked < a, axis=0) / count[use]
            idx = boot.integers(0, use.sum(), (N_PAIRBOOT, use.sum()))
            block["same_pairs"] = dict(pairs=int(use.sum()), humor=round(float(np.median(a)), 3), shuffled=round(float(np.median(b)), 3), median_difference=round(float(np.median(a - b)), 3),
                                       interval_resampling_pairs=pct(np.median((a - b)[idx], 1)), mean_share_of_shuffled_readouts_less_steep_than_humor=round(float(rank.mean()), 3))
            if stand_ins:
                # EXTRA e: each shuffled readout takes the humor readout's place in turn and is scored against the other
                # shuffled readouts on its own pairs. This shows how far ONE readout typically sits from the typical one.
                d_i, r_i, n_i = [], [], []
                for i in range(stand_ins):
                    others = ks.copy()
                    others[i] = False
                    cnt = others.sum(0)
                    use_i = ks[i] & (cnt >= 20)
                    if use_i.sum() < 30:
                        continue
                    m = np.where(others[:, use_i], sh[:, use_i], np.nan)
                    d_i.append(float(np.median(sh[i, use_i] - np.nanmedian(m, axis=0))))
                    r_i.append(float((np.nansum(m < sh[i, use_i], axis=0) / cnt[use_i]).mean()))
                    n_i.append(int(use_i.sum()))
                d0, r0, d_i, r_i = float(np.median(a - b)), float(rank.mean()), np.array(d_i), np.array(r_i)
                block["one_shuffled_readout_in_the_humor_readouts_place"] = dict(
                    stand_ins=len(d_i), median_pairs_per_stand_in=int(np.median(n_i)), difference_mean=round(float(d_i.mean()), 3), difference_sd=round(float(d_i.std(ddof=1)), 3), difference_middle_95pct=pct(d_i),
                    share_of_stand_ins_with_a_difference_at_or_below_the_humor_readouts=round(float((d_i <= d0).mean()), 3),
                    two_sided_p_for_the_humor_readouts_difference=round(float((1 + np.sum(np.abs(d_i - d_i.mean()) >= abs(d0 - d_i.mean()))) / (1 + len(d_i))), 3),
                    rank_mean=round(float(r_i.mean()), 3), rank_middle_95pct=pct(r_i), humor_rank=round(r0, 3),
                    share_of_stand_ins_with_a_rank_at_or_below_the_humor_readouts=round(float((r_i <= r0).mean()), 3),
                    two_sided_p_for_the_humor_readouts_rank=round(float((1 + np.sum(np.abs(r_i - r_i.mean()) >= abs(r0 - r_i.mean()))) / (1 + len(r_i))), 3))
            rows.append(block)
            del S, sh, ks
        return rows

    # (1) layerwise.py's own shuffles (its seed, drawn the same way): my code must then give its numbers exactly
    THEIR_SEED = 2401
    with_their_shuffles = shuffled_control(THEIR_SEED, N_SHUFFLE)
    for block in with_their_shuffles:
        t = theirs["fade_in"][LAYER_NAMES[SHORT.index(block["layer"])]]
        sp = t["humor_minus_shuffled"]["pair_by_pair_on_the_same_pairs"]
        for what, a, b, tol in (("shuffled readouts used (their shuffles)", t["shuffled_readouts"]["shuffles_with_at_least_20_pairs"], block["shuffles_with_at_least_20_pairs"], 0),
                                ("pairs that count for one shuffled readout, median (their shuffles)", t["shuffled_readouts"]["median_pairs_with_a_clear_change"], block["median_pairs_that_count"], 0),
                                ("shuffled readouts, mean of median share (their shuffles)", t["shuffled_readouts"]["mean_of_median_share"], block["mean_of_median_share"], 0.0011),
                                ("shuffled readouts, SD (their shuffles)", t["shuffled_readouts"]["sd"], block["sd"], 0.0011),
                                ("shuffled readouts, middle 95% low (their shuffles)", t["shuffled_readouts"]["middle_95pct_of_shuffles"][0], block["middle_95pct"][0], 0.0011),
                                ("shuffled readouts, middle 95% high (their shuffles)", t["shuffled_readouts"]["middle_95pct_of_shuffles"][1], block["middle_95pct"][1], 0.0011),
                                ("share of shuffled readouts at least as steep (their shuffles)", t["humor_minus_shuffled"]["share_of_shuffles_at_least_as_abrupt_as_humor"], block["share_of_shuffled_readouts_at_least_as_steep"], 0.0011),
                                ("steps in the direction of the change, shuffled (their shuffles)", t["shuffled_readouts"]["median_share_of_steps_in_the_direction_of_the_change"], block["share_of_steps_in_the_direction_of_the_change_median"], 0.0011),
                                ("same pairs: pairs used (their shuffles)", sp["pairs"], block["same_pairs"]["pairs"], 0),
                                ("same pairs: humor median share (their shuffles)", sp["humor_median_share"], block["same_pairs"]["humor"], 0.0011),
                                ("same pairs: shuffled median share (their shuffles)", sp["shuffled_median_share"], block["same_pairs"]["shuffled"], 0.0011),
                                ("same pairs: humor minus shuffled (their shuffles)", sp["median_difference"]["value"], block["same_pairs"]["median_difference"], 0.0011),
                                ("same pairs: difference interval low (their shuffles, my resamples)", sp["median_difference"]["interval"][0], block["same_pairs"]["interval_resampling_pairs"][0], 0.012),
                                ("same pairs: difference interval high (their shuffles, my resamples)", sp["median_difference"]["interval"][1], block["same_pairs"]["interval_resampling_pairs"][1], 0.012),
                                ("same pairs: share of shuffled readouts less steep (their shuffles)", sp["share_of_shuffled_readouts_less_abrupt_than_humor"]["value"], block["same_pairs"]["mean_share_of_shuffled_readouts_less_steep_than_humor"], 0.0011)):
            cmp(what, block["layer"], a, b, tol)
    # (2) four other sets of shuffles: how much do the numbers move with the draw of shuffles?
    mine_main = shuffled_control(SEED_SHUFFLE, N_SHUFFLE, stand_ins=N_STANDIN)
    other_sets = {SEED_SHUFFLE: mine_main, **{seed: shuffled_control(seed, N_SHUFFLE) for seed in (SEED_SHUFFLE + 10, SEED_SHUFFLE + 20, SEED_SHUFFLE + 30)}}
    spread = []
    for j, L in enumerate(range(1, NL)):
        t = theirs["fade_in"][LAYER_NAMES[L]]
        sets = [with_their_shuffles] + list(other_sets.values())
        spread.append(dict(layer=SHORT[L],
                           shuffled_mean_of_median_share_in_layerwise_json=t["shuffled_readouts"]["mean_of_median_share"], over_five_sets=[min(x[j]["mean_of_median_share"] for x in sets), max(x[j]["mean_of_median_share"] for x in sets)],
                           at_least_as_steep_in_layerwise_json=t["humor_minus_shuffled"]["share_of_shuffles_at_least_as_abrupt_as_humor"],
                           at_least_as_steep_over_five_sets=[min(x[j]["share_of_shuffled_readouts_at_least_as_steep"] for x in sets), max(x[j]["share_of_shuffled_readouts_at_least_as_steep"] for x in sets)],
                           same_pairs_difference_in_layerwise_json=t["humor_minus_shuffled"]["pair_by_pair_on_the_same_pairs"]["median_difference"]["value"],
                           same_pairs_difference_over_five_sets=[min(x[j]["same_pairs"]["median_difference"] for x in sets), max(x[j]["same_pairs"]["median_difference"] for x in sets)],
                           same_pairs_interval_low_over_five_sets=[min(x[j]["same_pairs"]["interval_resampling_pairs"][0] for x in sets), max(x[j]["same_pairs"]["interval_resampling_pairs"][0] for x in sets)],
                           same_pairs_interval_high_over_five_sets=[min(x[j]["same_pairs"]["interval_resampling_pairs"][1] for x in sets), max(x[j]["same_pairs"]["interval_resampling_pairs"][1] for x in sets)]))
    # (3) the main pipeline's penalty (10,000) at every layer, 300 shuffles
    fixed_rows = shuffled_control(SEED_SHUFFLE, 300, fixed_alpha=True)
    for block in fixed_rows:
        L = SHORT.index(block["layer"])
        cmp("shuffled share with alpha 10,000 (200 shuffles of theirs, 300 of mine)", block["layer"], theirs["fade_in"][LAYER_NAMES[L]]["with_alpha_10000_at_every_layer"]["shuffled_mean_of_median_share_200_shuffles"], block["mean_of_median_share"], 0.02)
    res["shuffled_control"] = dict(with_the_shuffles_of_layerwise_py=with_their_shuffles, with_my_shuffles=mine_main, spread_over_five_sets_of_shuffles=spread, with_alpha_10000_at_every_layer=fixed_rows,
                                   seeds_of_the_five_sets=[THEIR_SEED] + list(other_sets))
    for j, o in enumerate(mine_main):
        e = o["one_shuffled_readout_in_the_humor_readouts_place"]
        say(f"  {o['layer']:6s} shuffled {o['mean_of_median_share']:.3f} {o['middle_95pct']} humor {o['humor_median_share']:.3f} at least as steep {o['share_of_shuffled_readouts_at_least_as_steep']:.3f} | same pairs {o['same_pairs']['median_difference']:+.3f} {o['same_pairs']['interval_resampling_pairs']}"
            f" over five sets {spread[j]['same_pairs_difference_over_five_sets']} | one shuffled readout in its place: middle 95% {e['difference_middle_95pct']}, at or below humor {e['share_of_stand_ins_with_a_difference_at_or_below_the_humor_readouts']:.3f}"
            f" (rank: {e['share_of_stand_ins_with_a_rank_at_or_below_the_humor_readouts']:.3f}) | alpha 10,000: same pairs {fixed_rows[j]['same_pairs']['median_difference']:+.3f}")

    # =========================================================================================
    # Part E. The features themselves: distance moved, and progress along the straight line
    # =========================================================================================
    say("Part E: distance moved by the features")
    path_rows = []
    for L in range(NL):
        Z = Zf[L]                                                            # pair x copy x step x feature, standardized
        step_len = np.sqrt(((Z[:, :, 1:] - Z[:, :, :-1]) ** 2).sum(-1))
        travelled = np.concatenate([np.zeros((n_pairs, 2, 1)), np.cumsum(step_len, -1)], -1)
        path_share = shares_loop(travelled)[0]
        chord = Z[:, :, -1] - Z[:, :, 0]
        progress = ((Z - Z[:, :, :1]) * chord[:, :, None]).sum(-1) / (chord ** 2).sum(-1)[..., None]
        progress_share = shares_loop(progress)[0]
        idx = pair_draws[:, :]
        row = dict(layer=SHORT[L], distance_moved_median_share=round(float(np.median(path_share)), 3), distance_moved_interval=pct(np.median(path_share[idx], 1)),
                   straight_line_progress_median_share=round(float(np.median(progress_share)), 3), straight_line_progress_interval=pct(np.median(progress_share[idx], 1)),
                   straightness_of_path_median=round(float(np.median((np.sqrt((chord ** 2).sum(-1)) / travelled[..., -1]).mean(-1))), 3))
        path_rows.append(row)
        t = theirs["path_length"][LAYER_NAMES[L]]
        cmp("distance moved, median share", SHORT[L], t["median_share_of_path_in_steepest_fifth"]["value"], row["distance_moved_median_share"], 0.0011)
        cmp("distance moved, interval low", SHORT[L], t["median_share_of_path_in_steepest_fifth"]["interval"][0], row["distance_moved_interval"][0], 0.01)
        cmp("distance moved, interval high", SHORT[L], t["median_share_of_path_in_steepest_fifth"]["interval"][1], row["distance_moved_interval"][1], 0.01)
        cmp("straight-line progress, median share", SHORT[L], t["progress_along_straight_line_median_share_in_steepest_fifth"]["value"], row["straight_line_progress_median_share"], 0.0011)
        cmp("straightness of path", SHORT[L], t["median_straightness_of_path"], row["straightness_of_path_median"], 0.0011)
    res["features_no_readout"] = path_rows
    say("  distance moved:", [r["distance_moved_median_share"] for r in path_rows])
    say("  straight-line progress:", [r["straight_line_progress_median_share"] for r in path_rows])

    # =========================================================================================
    # Summary
    # =========================================================================================
    table = pd.DataFrame(compare)
    summary = table.groupby("what", sort=False).agg(numbers=("agrees", "size"), agree=("agrees", "sum"), largest_difference=("difference", lambda v: float(np.abs(v).max())), allowed=("allowed", "max")).reset_index()
    res["comparison_summary"] = summary.to_dict(orient="records")
    res["comparison_disagreements"] = table[~table.agrees].to_dict(orient="records")
    res["comparison"] = compare
    res["numbers_compared"] = int(len(table))
    res["numbers_that_agree"] = int(table.agrees.sum())
    say("\nCOMPARISON WITH layerwise.json")
    say(summary.to_string(index=False))
    say(f"\n{int(table.agrees.sum())} of {len(table)} numbers agree within the allowed difference.")
    if (~table.agrees).any():
        say("Outside the allowed difference:")
        say(table[~table.agrees].to_string(index=False))
    Path(args.json).write_text(json.dumps(res, indent=2, default=float))
    say(f"saved {args.json} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
