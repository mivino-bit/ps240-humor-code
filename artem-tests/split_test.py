"""Artem's suggestion (Dec 4): split the humor problem in two, using our SigLIP 2 features.

  Test 1  Funny or not          -> can it tell funny images from not-funny ones?
  Test 2  How funny             -> among funny images only, can it predict the 1-10 rating?
  Test 3  Jokes or edits?       -> most "not funny" images are edited copies, so is it
                                   noticing the missing joke or just noticing the edit?
  Test 4  Does it hold up?      -> repeat with all 3,545 images instead of only the test images

Run from the PS240 folder (takes about 20 seconds):
  humor-interim/.venv/bin/python humor-interim/artem-tests/split_test.py

Every setting is picked on the validation images. The test images are only used for scoring.
"""
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
N_BOOT = 5000
results = {}


# ---------- load the features and labels ----------
def load(split, parquet):
    feats = np.load(ROOT / f"daniel-repo/outputs/features/siglip2_{split}.npz")
    table = pq.read_table(parquet, columns=["image", "range_ratings_mean", "binary_rating"])
    names = [row.as_py()["path"] for row in table["image"]]
    rating = np.array(table["range_ratings_mean"])
    assert np.allclose(feats["y"], rating, atol=1e-5), "features and labels are out of order"
    # Filenames starting with M or FM are the edited copies. O and F are the originals.
    prefix = np.array([re.match(r"[A-Za-z]+", n).group() for n in names])
    return dict(X=feats["X"], rating=rating, funny=np.array(table["binary_rating"]) == 1,
                edited=np.isin(prefix, ["M", "FM"]), names=names)


train = load("train", ROOT / "data/train.parquet")
val = load("validation", ROOT / "data/validation.parquet")
test = load("test", ROOT / "pairs/sources/test.parquet")

# An original and its edited copy are the same scene, so the bootstrap resamples whole scenes.
edit_to_original = dict(pd.read_csv(ROOT / "pairs/sources/mod2org.csv", header=None).values)
scene = pd.factorize(pd.Series([edit_to_original.get(n, n) for n in test["names"]]))[0]
members = [np.where(scene == k)[0] for k in range(scene.max() + 1)]
rng = np.random.default_rng(240)
BOOT = [np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))]) for _ in range(N_BOOT)]


def interval(stat, mask=None):
    values = []
    for rows in BOOT:
        rows = rows if mask is None else rows[mask[rows]]
        values.append(stat(rows))
    return [round(float(v), 3) for v in np.percentile(values, [2.5, 97.5])]


def save(name, value, ci=None):
    results[name] = {"value": round(float(value), 3)} | ({"95% interval": ci} if ci else {})
    print(f"  {name}: {value:.3f}" + (f"   95% interval {ci}" if ci else ""))


# ---------- model helpers ----------
def fit_ridge(train_rows, val_rows):
    """Standardize + ridge. The penalty with the lowest validation error wins."""
    best = None
    for alpha in [1e2, 3e2, 1e3, 3e3, 1e4, 3e4, 1e5]:
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(train["X"][train_rows], train["rating"][train_rows])
        error = np.sqrt(np.mean((val["rating"][val_rows] - model.predict(val["X"][val_rows])) ** 2))
        if best is None or error < best[0]:
            best = (error, alpha, model)
    return best[2], best[1]


def fit_classifier(labels, val_labels):
    """Standardize + logistic regression. The setting with the lowest validation log loss wins."""
    best = None
    for c in [1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 1e-1]:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000)).fit(train["X"], labels)
        loss = log_loss(val_labels, model.predict_proba(val["X"])[:, 1])
        if best is None or loss < best[0]:
            best = (loss, c, model)
    return best[2], best[1]


every_train, every_val = np.ones(len(train["rating"]), bool), np.ones(len(val["rating"]), bool)
y, funny, edited = test["rating"], test["funny"], test["edited"]
r = lambda rows, pred: np.corrcoef(y[rows], pred[rows])[0, 1]
rmse = lambda rows, pred: np.sqrt(np.mean((y[rows] - pred[rows]) ** 2))
everyone = np.arange(len(y))

# ---------- Test 1: funny or not ----------
print("\nTEST 1. Funny or not (706 test images, guessing gets 0.5)")
clf, c = fit_classifier(train["funny"], val["funny"])
prob = clf.predict_proba(test["X"])[:, 1]
right = (prob > 0.5) == funny
save("funny_or_not_accuracy", right.mean(), interval(lambda i: right[i].mean()))
save("funny_or_not_auc", roc_auc_score(funny, prob), interval(lambda i: roc_auc_score(funny[i], prob[i])))

# ---------- Test 2: how funny, among funny images only ----------
print("\nTEST 2. How funny, among the funny test images only")
ridge_all, _ = fit_ridge(every_train, every_val)
pred_all = ridge_all.predict(test["X"])
ridge_funny, alpha = fit_ridge(train["funny"], val["funny"])
pred_funny = ridge_funny.predict(test["X"])
guess = np.full(len(y), train["rating"][train["funny"]].mean())
rows = np.where(funny)[0]
results["funny_test_images"] = int(len(rows))
save("all_images_r", r(everyone, pred_all), interval(lambda i: r(i, pred_all)))
save("funny_only_r", r(rows, pred_funny), interval(lambda i: r(i, pred_funny), funny))
save("funny_only_rmse", rmse(rows, pred_funny))
save("funny_only_rmse_if_you_always_guess_the_average", rmse(rows, guess))
save("funny_only_error_cut", 1 - rmse(rows, pred_funny) / rmse(rows, guess),
     interval(lambda i: 1 - rmse(i, pred_funny) / rmse(i, guess), funny))

# ---------- Test 3: jokes or edits? ----------
print("\nTEST 3. Is it noticing jokes or edits?")
save("accuracy_if_you_only_know_which_images_were_edited", (funny == ~edited).mean())
print("  How often the Test 1 model says 'funny':")
table = {}
for e, e_name in [(False, "unedited"), (True, "edited")]:
    for f, f_name in [(True, "people said funny"), (False, "people said not funny")]:
        cell = (edited == e) & (funny == f)
        table[f"{e_name}, {f_name}"] = {"images": int(cell.sum()), "model says funny": round(float((prob[cell] > 0.5).mean()), 3)}
        print(f"    {e_name:9s} {f_name:22s} n={cell.sum():3d}   {100 * (prob[cell] > 0.5).mean():.0f}%")
results["how_often_model_says_funny"] = table
unedited = ~edited
rows = np.where(unedited)[0]
save("unedited_only_auc", roc_auc_score(funny[rows], prob[rows]), interval(lambda i: roc_auc_score(funny[i], prob[i]), unedited))

print("  Now retrain on unedited images only, so it can't learn 'edited = not funny':")
blind, blind_alpha = fit_ridge(~train["edited"], ~val["edited"])
pred_blind = blind.predict(test["X"])
results["unedited_training_images"] = int((~train["edited"]).sum())
save("unedited_test_r_normal_training", r(rows, pred_all), interval(lambda i: r(i, pred_all), unedited))
save("unedited_test_r_unedited_training", r(rows, pred_blind), interval(lambda i: r(i, pred_blind), unedited))
save("unedited_test_r_gain", r(rows, pred_blind) - r(rows, pred_all), interval(lambda i: r(i, pred_blind) - r(i, pred_all), unedited))

pairs = pd.read_csv(ROOT / "pairs/test_pairs.csv")
orig, edit = pairs.original_index.values, pairs.edited_index.values
boot_pairs = rng.integers(0, len(pairs), (N_BOOT, len(pairs)))
for name, pred in [("normal_training", pred_all), ("unedited_training", pred_blind)]:
    higher = (pred[orig] > pred[edit]).astype(float)
    save(f"pairs_original_scored_higher_{name}", higher.mean(), [round(float(v), 3) for v in np.percentile(higher[boot_pairs].mean(1), [2.5, 97.5])])
    save(f"pairs_average_score_drop_{name}", (pred[orig] - pred[edit]).mean())
save("pairs_average_score_drop_people", (y[orig] - y[edit]).mean())

# Could 87% be luck? Shuffle the training ratings 5,000 times and redo the pair test.
Xu, yu = train["X"][~train["edited"]], train["rating"][~train["edited"]]
scale = StandardScaler().fit(Xu)
Z, dZ = scale.transform(Xu), scale.transform(test["X"][orig]) - scale.transform(test["X"][edit])
solve = np.linalg.solve(Z.T @ Z + blind_alpha * np.eye(Z.shape[1]), Z.T)
centered = yu - yu.mean()
shuffled = np.array([(dZ @ (solve @ rng.permutation(centered)) > 0).mean() for _ in range(5000)])
results["pairs_with_shuffled_ratings"] = {"average": round(float(shuffled.mean()), 3), "highest of 5000": round(float(shuffled.max()), 3)}
print(f"  with shuffled ratings: average {shuffled.mean():.3f}, highest of 5,000 tries {shuffled.max():.3f}")

# ---------- Test 4: does it hold up on all 3,545 images? ----------
# Ten-fold cross-validation: every image gets scored by a model that never saw its scene.
# This matters because the test set has only 46 unedited not-funny images, and they turn out to be hard ones.
print("\nTEST 4. Repeat on all 3,545 images (10-fold cross-validation)")
X_all = np.vstack([d["X"] for d in (train, val, test)])
y_all, funny_all, edited_all = (np.concatenate([d[k] for d in (train, val, test)]) for k in ("rating", "funny", "edited"))
scene_all = pd.factorize(pd.Series([edit_to_original.get(n, n) for d in (train, val, test) for n in d["names"]]))[0]
prob_all, pred_funny_all = np.zeros(len(y_all)), np.zeros(len(y_all))
for fit, hold in GroupKFold(10, shuffle=True, random_state=0).split(X_all, funny_all, scene_all):
    prob_all[hold] = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000)).fit(X_all[fit], funny_all[fit]).predict_proba(X_all[hold])[:, 1]
    laugh = fit[funny_all[fit]]
    pred_funny_all[hold] = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(X_all[laugh], y_all[laugh]).predict(X_all[hold])
save("all_images_funny_or_not_accuracy", ((prob_all > 0.5) == funny_all).mean())
save("all_images_unedited_only_auc", roc_auc_score(funny_all[~edited_all], prob_all[~edited_all]))
save("all_images_funny_only_r", np.corrcoef(y_all[funny_all], pred_funny_all[funny_all])[0, 1])
save("all_images_funny_only_error_cut", 1 - np.sqrt(np.mean((y_all - pred_funny_all)[funny_all] ** 2)) / y_all[funny_all].std())

results["settings"] = {"logistic C": c, "funny-only ridge alpha": alpha, "unedited-only ridge alpha": blind_alpha, "bootstrap": f"{N_BOOT} resamples of scenes"}
(HERE / "results_split.json").write_text(json.dumps(results, indent=2))
print("\nSaved", HERE / "results_split.json")
