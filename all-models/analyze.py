"""One set of numbers for every model that has a rating for each test image.

Drop a model's test predictions in all-models/predictions/ (Dan's format: index, human_rating,
predicted_rating) and rerun: it joins every chart. Today that is SigLIP 2 + ridge (Dan's file),
CLIP + ridge (our rerun of Dan's pipeline), the GPT second runs and Opus 5.5 (the Dec 14 run asked
the same way as the GPT models, made by run_claude_via_cli.py). The earlier Opus run with 24 rated
examples (claude-ratings/) is no longer read here.

Run from the PS240 folder (about 20 seconds):
  humor-interim/.venv/bin/python humor-interim/all-models/analyze.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
rng = np.random.default_rng(0)
DRAWS = 5000

test_rows = pd.read_csv(ROOT / "pairs/test_rows.csv").sort_values("index").reset_index(drop=True)
people = test_rows.human_rating.to_numpy(float)
funny = test_rows.binary_rating.to_numpy() == 1
row_of = dict(zip(test_rows.filename, range(len(test_rows))))
pairs = pd.read_csv(ROOT / "pairs/test_pairs.csv")
orig, edit = pairs.original_filename.map(row_of).to_numpy(), pairs.edited_filename.map(row_of).to_numpy()
people_drop = people[orig] - people[edit]

# Names for the files Dan's harness writes, in the order the results table uses.
KNOWN = [
    ("clip_ridge", "CLIP + ridge"),
    ("siglip2_ridge", "SigLIP 2 + ridge"),
    ("terra_effort-none", "GPT-6.1 Terra (no reasoning)"),
    ("terra_effort-medium", "GPT-6.1 Terra (medium reasoning)"),
    ("sol_effort-medium", "GPT-6.2 Sol"),
    ("claude-opus-5-5_effort-medium_zeroshot_cli_test", "Claude Opus 5.5"),
]
files = [ROOT / "daniel-repo/outputs/predictions/siglip2_ridge_test.csv"] + sorted((HERE / "predictions").glob("*.csv"))
ratings = {}
for key, name in KNOWN:
    for f in files:
        if key in f.name.lower() and name not in ratings:
            d = pd.read_csv(f).sort_values("index")
            assert len(d) == len(people) and np.allclose(d.human_rating, people, atol=1e-3), f"{f.name} does not line up with the test set"
            ratings[name] = d.predicted_rating.to_numpy(float)


def spearman(a, b):
    return float(pearsonr(rankdata(a), rankdata(b))[0])


def interval(stat, n):
    """95% interval from resampling test images (or pairs)."""
    draws = [stat(rng.integers(0, n, n)) for _ in range(DRAWS)]
    return [round(float(v), 3) for v in np.percentile(draws, [2.5, 97.5])]


def top_half_accuracy(p, y, rows=None):
    """Call the top-rated half of the images funny. Needs no training, so it works for every model."""
    if rows is not None:
        p, y = p[rows], y[rows]
    return float(np.mean((p > np.median(p)) == y))


out = {"people": {"sd": round(float(people.std(ddof=1)), 3), "pair_drop": round(float(people_drop.mean()), 3),
                  "pair_drop_interval": interval(lambda i: people_drop[i].mean(), len(pairs)),
                  "original_rated_higher_pct": round(float(np.mean(people_drop > 0) * 100), 1), "funny_images": int(funny.sum()), "pairs": int(len(pairs))},
       "models": {}}
fi = np.where(funny)[0]
for name, p in ratings.items():
    d = p[orig] - p[edit]
    m = {
        "mae": round(float(np.mean(np.abs(p - people))), 3),
        "rmse": round(float(np.sqrt(np.mean((p - people) ** 2))), 3),
        "r": round(float(pearsonr(p, people)[0]), 3),
        "r_interval": interval(lambda i: pearsonr(p[i], people[i])[0], len(p)),
        "sd": round(float(p.std(ddof=1)), 3), "lowest": round(float(p.min()), 2), "highest": round(float(p.max()), 2),
        "funny_or_not_accuracy": round(top_half_accuracy(p, funny) * 100, 1),
        "funny_or_not_interval": [round(v * 100, 1) for v in interval(lambda i: top_half_accuracy(p, funny, i), len(p))],
        "r_among_funny": round(float(pearsonr(p[fi], people[fi])[0]), 3),
        "r_among_funny_interval": interval(lambda i: pearsonr(p[fi[i]], people[fi[i]])[0], len(fi)),
        "pair_drop": round(float(d.mean()), 3),
        "pair_drop_interval": interval(lambda i: d[i].mean(), len(pairs)),
        "original_scored_higher_pct": round(float(np.mean(d > 0) * 100), 1),
        "drops_vs_people_spearman": round(spearman(d, people_drop), 3),
        "drops_vs_people_interval": interval(lambda i: spearman(d[i], people_drop[i]), len(pairs)),
    }
    out["models"][name] = m
    print(f"{name:34s} MAE {m['mae']:.3f} RMSE {m['rmse']:.3f} r {m['r']:.3f} | SD {m['sd']:.2f} | funny or not {m['funny_or_not_accuracy']:.1f}% | r among funny {m['r_among_funny']:.2f} | drop {m['pair_drop']:.2f} | drops vs people {m['drops_vs_people_spearman']:.2f}")

# Fade-in: how abrupt is the rise, and is a readout trained on shuffled ratings just as abrupt?
FADES = {"SigLIP 2 + ridge": (ROOT / "artem-tests/fade_in_curves.npz", ROOT / "daniel-repo/outputs/features/siglip2_train.npz", None),
         "CLIP + ridge": (HERE / "fade_clip.npz", HERE / "features/clip_train.npz", HERE / "features/clip_fade.npz")}
WINDOW = 4   # 4 steps of 5% = one fifth of the fade


def steepest_fifth(s):
    curve = (s - s[:, :, [0]]) / (s[:, :, -1] - s[:, :, 0])[:, :, None]
    rise = curve[:, :, WINDOW:] - curve[:, :, :-WINDOW]
    where, n = rise.argmax(2), np.arange(len(s))
    return (rise[n, 1, where[:, 0]] + rise[n, 0, where[:, 1]]) / 2   # steepest stretch found in one copy, measured in its mirror image


out["fade"] = {}
for name, (curves, train, feats) in FADES.items():
    if not curves.exists():
        continue
    s = np.load(curves)["scores"]
    total = s[:, :, -1] - s[:, :, 0]
    keep = total.min(1) >= 0.5
    out["fade"][name] = {"pairs_with_a_clear_rise": int(keep.sum()), "median_share_of_rise_in_steepest_fifth": round(float(np.median(steepest_fifth(s[keep]))), 3), "steady_rise_would_give": 0.2}
out["fade"]["SigLIP 2 + ridge"]["shuffled_ratings_readouts"] = json.loads((ROOT / "artem-tests/results_fade_in.json").read_text())["control_random_readouts"]["average"]
if (HERE / "features/clip_fade.npz").exists():
    from sklearn.preprocessing import StandardScaler
    tr = np.load(HERE / "features/clip_train.npz"); F = np.load(HERE / "features/clip_fade.npz")["F"]
    scale = StandardScaler().fit(tr["X"]); Z = scale.transform(tr["X"]); Fz = scale.transform(F.reshape(-1, F.shape[-1])).reshape(F.shape)
    solve = np.linalg.solve(Z.T @ Z + 1e4 * np.eye(Z.shape[1]), Z.T)
    FADE = np.linspace(0, 1, 21)
    def wiggle(s):
        bend = s - (s[:, :, [0]] + (s[:, :, -1] - s[:, :, 0])[:, :, None] * FADE)
        return (bend[:, 0] - bend[:, 1]).std() / np.sqrt(2)
    real = np.load(HERE / "fade_clip.npz")["scores"]; clear = 0.5 / wiggle(real); control = []
    for _ in range(200):
        s = Fz @ (solve @ rng.permutation(tr["y"] - tr["y"].mean()))
        t = s[:, :, -1] - s[:, :, 0]
        k = (np.sign(t[:, 0]) == np.sign(t[:, 1])) & (np.abs(t).min(1) >= clear * wiggle(s))
        if k.sum() >= 20:
            control.append(np.median(steepest_fifth(s[k])))
    out["fade"]["CLIP + ridge"]["shuffled_ratings_readouts"] = round(float(np.mean(control)), 3)
print(json.dumps(out["fade"], indent=1))
(HERE / "results.json").write_text(json.dumps(out, indent=2))
print("saved results.json with", list(out["models"]))
