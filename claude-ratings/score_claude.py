"""Score Claude's funniness ratings against people's, and against our SigLIP 2 model.

Run from the PS240 folder (takes about 15 seconds):
  humor-interim/.venv/bin/python humor-interim/claude-ratings/score_claude.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
test = pd.read_csv(HERE / "claude_test_ratings.csv")
practice = pd.read_csv(HERE / "claude_practice_ratings.csv")
pairs = pd.read_csv(ROOT / "pairs/test_pairs.csv")
feats = {s: np.load(ROOT / f"daniel-repo/outputs/features/siglip2_{s}.npz") for s in ("train", "validation", "test")}

# Our SigLIP 2 model, exactly as in the interim report.
ridge = make_pipeline(StandardScaler(), Ridge(alpha=1e4)).fit(feats["train"]["X"], feats["train"]["y"])
siglip, siglip_practice = ridge.predict(feats["test"]["X"]), ridge.predict(feats["validation"]["X"])[practice["index"]]

people, funny = test.human_rating.values, test.people_said_funny.values
claude = test.claude_rating.values
# "Rescaled" learns how people use the 1-10 scale from the 240 practice images. It never sees a test rating.
rescale = LinearRegression().fit(practice[["opus_with_examples"]].values, practice.human_rating)
rescaled = rescale.predict(claude.reshape(-1, 1))
both = LinearRegression().fit(np.c_[practice.opus_with_examples, siglip_practice], practice.human_rating).predict(np.c_[claude, siglip])

# Bootstrap over scenes, because an original and its edited copy are not independent.
edit_to_original = dict(pd.read_csv(ROOT / "pairs/sources/mod2org.csv", header=None).values)
scene = pd.factorize(test.filename.map(lambda n: edit_to_original.get(n, n)))[0]
members = [np.where(scene == k)[0] for k in range(scene.max() + 1)]
rng = np.random.default_rng(240)
BOOT = [np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))]) for _ in range(5000)]


def ci(stat, keep=None):
    return [round(float(v), 3) for v in np.percentile([stat(i if keep is None else i[keep[i]]) for i in BOOT], [2.5, 97.5])]


r = lambda p, i: np.corrcoef(people[i], p[i])[0, 1]
rmse = lambda p, i: np.sqrt(np.mean((people[i] - p[i]) ** 2))
mae = lambda p, i: np.abs(people[i] - p[i]).mean()
every = np.arange(len(test))
out = {"main results": {}}
for name, p in {"SigLIP 2": siglip, "Claude": claude, "Claude, rescaled": rescaled, "Claude + SigLIP 2": both}.items():
    out["main results"][name] = {"MAE": round(mae(p, every), 3), "RMSE": round(rmse(p, every), 3), "r": round(r(p, every), 3),
                                 "RMSE interval": ci(lambda i: rmse(p, i)), "r interval": ci(lambda i: r(p, i))}
out["Claude's lead over SigLIP 2"] = {"RMSE": round(rmse(siglip, every) - rmse(claude, every), 3), "RMSE interval": ci(lambda i: rmse(siglip, i) - rmse(claude, i)),
                                      "r": round(r(claude, every) - r(siglip, every), 3), "r interval": ci(lambda i: r(claude, i) - r(siglip, i))}

right = test.claude_said_funny.values == funny
out["funny or not"] = {"Claude right": round(right.mean(), 3), "interval": ci(lambda i: right[i].mean())}

laugh = practice.people_said_funny.values
fit = LinearRegression().fit(practice.opus_with_examples.values[laugh].reshape(-1, 1), practice.human_rating[laugh])
how_funny, average = fit.predict(claude.reshape(-1, 1)), np.full(len(test), 5.743)   # 5.743 = mean rating of funny training images
rows = np.where(funny)[0]
out["how funny (funny images only)"] = {"images": len(rows), "r": round(r(claude, rows), 3), "r interval": ci(lambda i: r(claude, i), funny),
                                        "better than guessing the average by": round(1 - rmse(how_funny, rows) / rmse(average, rows), 3),
                                        "interval": ci(lambda i: 1 - rmse(how_funny, i) / rmse(average, i), funny)}

o, e = pairs.original_index.values, pairs.edited_index.values
change = people[o] - people[e]
out["joke removed (301 pairs)"] = {"average drop, people": round(change.mean(), 2), "average drop, Claude": round((claude[o] - claude[e]).mean(), 2),
                                   "average drop, SigLIP 2": round((siglip[o] - siglip[e]).mean(), 2),
                                   "tracks people's drops (Spearman), Claude": round(spearmanr(claude[o] - claude[e], change)[0], 3),
                                   "tracks people's drops (Spearman), SigLIP 2": round(spearmanr(siglip[o] - siglip[e], change)[0], 3)}
print(json.dumps(out, indent=2, default=float))
(HERE / "results_claude.json").write_text(json.dumps(out, indent=2, default=float))
