"""Independent check of within_funny.py.

within_funny.py asks how much of the drop in correlation among funny images is expected from the
narrower range of people's ratings alone. This script recomputes its numbers with separate code
and compares them with out/within_funny.json. It imports nothing from within_funny.py.

What is done differently here, so that a shared mistake is unlikely:
  - The data are read from the raw files (the released test file, the six rating files, the pair
    map) and only then compared with the shared loader common.py.
  - Correlations come from numpy's correlation matrix, the step from a direct least-squares fit of
    run ~ 1 + people + label (within_funny.py uses an algebraic shortcut).
  - Scenes are resampled with a different seed, so interval ends should agree only to about 0.01.
  - The shuffle test, the rater-noise simulation and the "noise needed" values are written again
    from the definitions (the last by root finding, not by the closed form).

Terms (as in within_funny.py):
  run       one set of ratings for the 706 test images (six runs, plus people's comparison score).
  scene     an original image together with its edited copy; an unpaired image is its own scene.
  SD        standard deviation.
  expected  the correlation Thorndike's Case 2 formula gives inside a group if one straight line
            with constant scatter described the run over the whole range.
  step      the label's coefficient when the run's rating is regressed on people's rating and the
            funny label (0 or 1).
  straight-line rater   an imaginary rater: a straight line in an image's true funniness plus
            scatter of constant size, scored against people's noisy mean ratings.

Extra checks at the end go beyond the brief. They are marked "EXTRA":
  a. whether the reference from people is really below every model (intervals on the differences);
  b. each run scored against people's comparison score instead of people's mean ratings;
  c. a cap on rater noise from all measures together;
  d. the rater-noise simulation again with noise that shrinks near the ends of the 1 to 10 scale;
  e. how many of the 8 comparison entries are filled per image.

Result on December 10, 2026: 874 numbers compared, all agree within the allowed difference
(values to 0.001; interval ends to 0.012 or 4% of the interval's width; shuffle-test p values and
simulated averages to within their chance error). No error was found in within_funny.py.

Run from anywhere (about half a minute). Prints to the screen and writes no file unless --json is given:
  humor-interim/.venv/bin/python humor-interim/report-analysis/check_within_funny.py
"""
import argparse
import json
import time
from fractions import Fraction

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import optimize, stats

from common import OUT, ROOT, load          # the shared loader is used only to confirm my own loading

parser = argparse.ArgumentParser()
parser.add_argument("--json", default=None, help="optional path for a JSON copy of the comparison (nothing is written without it)")
parser.add_argument("--resamples", type=int, default=10000, help="scene resamples behind my intervals")
args = parser.parse_args()

T0 = time.time()
THEIRS = json.loads((OUT / "within_funny.json").read_text())
N_BOOT, N_SHUFFLE, N_SIM, RATERS = args.resamples, 10000, 2000, 7
SEED_BOOT, SEED_SHUFFLE, SEED_SIM, SEED_FORMULA = 20261210, 771, 772, 773

RUN_FILES = {                                 # report name -> (file, column with the run's rating)
    "CLIP + ridge": ("all-models/predictions/clip_ridge_test.csv", "predicted_rating"),
    "SigLIP 2 + ridge": ("daniel-repo/outputs/predictions/siglip2_ridge_test.csv", "predicted_rating"),
    "GPT-6.1 Terra (no reasoning)": ("daniel-repo/outputs/predictions/openai_gpt-6.1-terra_effort-none_zeroshot_test.csv", "predicted_rating"),
    "GPT-6.1 Terra (medium reasoning)": ("daniel-repo/outputs/predictions/openai_gpt-6.1-terra_effort-medium_zeroshot_test.csv", "predicted_rating"),
    "GPT-6.2 Sol": ("daniel-repo/outputs/predictions/openai_gpt-6.2-sol_effort-medium_zeroshot_test.csv", "predicted_rating"),
    "Claude Opus 5.5": ("all-models/predictions/anthropic_claude-opus-5-5_effort-medium_zeroshot_cli_test.csv", "predicted_rating"),
}
REFERENCE = "People's comparison score"
RIDGE, FRONTIER = [0, 1], [2, 3, 4, 5]

checks = []                                   # every comparison: (what, mine, theirs, allowed difference, ok)


def compare(what, mine, theirs, allowed):
    ok = bool(abs(float(mine) - float(theirs)) <= allowed)
    checks.append({"what": what, "mine": round(float(mine), 4), "theirs": float(theirs), "allowed": allowed, "ok": ok})
    return ok


def their_block(j):
    return THEIRS["people_reference"] if j == 6 else THEIRS["runs"][NAMES[j]]


# ================================================================ 1. the data, read from the raw files
table = pq.read_table(ROOT / "pairs/sources/test.parquet", columns=["image", "range_ratings_mean", "binary_rating", "comparison_ratings"])
files = [image["path"] for image in table["image"].to_pylist()]
x = np.array(table["range_ratings_mean"].to_pylist(), float)                 # people's mean rating, 1 to 10
funny = np.array(table["binary_rating"].to_pylist()) == 1                   # people's funny label (from other raters)
anchors = pd.DataFrame(table["comparison_ratings"].to_pylist())             # +1, 0 or -1 against each of 8 anchor images
score = anchors.to_numpy(float).sum(axis=1)                                 # people's comparison score, -8 to 8
N = len(x)
assert N == 706 and len(set(files)) == 706

NAMES, columns = list(RUN_FILES), []
print("1. DATA")
for name, (path, column) in RUN_FILES.items():
    d = pd.read_csv(ROOT / path)
    assert len(d) == N and d["index"].is_unique and set(d["index"]) == set(range(N)), name
    d = d.set_index("index").loc[np.arange(N)]
    worst = np.abs(d["human_rating"].to_numpy(float) - x).max()            # each file repeats people's rating: it must match row by row
    assert worst < 1e-5 and not d[column].isna().any(), name
    if "filename" in d:
        assert d["filename"].tolist() == files, name
    columns.append(d[column].to_numpy(float))
    print(f"   {name:34s} rows keyed by index; largest gap between its copy of people's rating and the released one {worst:.1e}"
          + ("; file names match" if "filename" in d else ""))
R = np.column_stack(columns + [score])                                      # 706 x 7: six runs, then the reference
LABELS = NAMES + [REFERENCE]

# scenes, straight from the authors' pair map (edited file name, original file name)
position = {name: i for i, name in enumerate(files)}
scene = np.arange(N)
pairs_in_test = 0
for edited_name, original_name in pd.read_csv(ROOT / "pairs/sources/mod2org.csv", header=None).itertuples(index=False):
    if edited_name in position and original_name in position:
        scene[position[edited_name]] = scene[position[original_name]]
        pairs_in_test += 1
scene = np.unique(scene, return_inverse=True)[1]
members = [np.where(scene == k)[0] for k in range(scene.max() + 1)]
edited = np.array([name.startswith(("M", "FM")) for name in files])        # M and FM file names are edited copies

shared = load()
same_as_loader = (np.array_equal(shared["people"], x) and np.array_equal(shared["funny"], funny) and np.array_equal(shared["edited"], edited)
                  and {tuple(m) for m in shared["members"]} == {tuple(m) for m in members}
                  and all(np.array_equal(shared["ratings"][name], R[:, j]) for j, name in enumerate(NAMES)))
print(f"   images {N}: funny {funny.sum()}, not funny {(~funny).sum()}; pairs {pairs_in_test}; scenes {len(members)}; unedited {(~edited).sum()}, edited {edited.sum()}")
print(f"   scenes with two funny images: {sum(funny[m].sum() == 2 for m in members)}; shared loader gives the same arrays and scenes: {same_as_loader}")
assert same_as_loader

sd = lambda v: v.std(ddof=1)
print(f"   SD of people's ratings: all {sd(x):.3f}, funny {sd(x[funny]):.3f}, not funny {sd(x[~funny]):.3f}; "
      f"u = {sd(x[funny]) / sd(x):.4f} (with the other SD convention, dividing by n: {x[funny].std() / x.std():.4f})")
for key, mine in (("all", sd(x)), ("funny", sd(x[funny])), ("not_funny", sd(x[~funny]))):
    compare(f"people SD {key}", mine, THEIRS["people"]["rating_sd"][key]["value"], 0.001)


# ================================================================ 2. steps 1, 2 and 4 on any set of rows
def thorndike(r, u):
    return r * u / np.sqrt(1 - r ** 2 + (r * u) ** 2)


def with_people(a, M):
    """Pearson correlation of the vector a with each column of M, read off the correlation matrix."""
    return np.corrcoef(np.column_stack([a, M]), rowvar=False)[0, 1:]


def fit(design, M):
    return np.linalg.lstsq(np.column_stack(design).astype(float), M, rcond=None)[0]


def numbers(rows):
    xx, ff, ee, M = x[rows], funny[rows], edited[rows], R[rows]
    one = np.ones(len(xx))
    out = {"r_all": with_people(xx, M), "rho_all": with_people(stats.rankdata(xx), stats.rankdata(M, axis=0))}
    for g, keep in (("funny", ff), ("not", ~ff), ("unedited", ~ee), ("edited", ee)):
        r = with_people(xx[keep], M[keep])
        expected = thorndike(out["r_all"], sd(xx[keep]) / sd(xx))
        out |= {f"r_{g}": r, f"expected_{g}": expected, f"gap_{g}": r - expected, f"share_{g}": (out["r_all"] - expected) / (out["r_all"] - r)}
    for g, keep in (("funny", ff), ("not", ~ff)):
        out[f"rho_{g}"] = with_people(stats.rankdata(xx[keep]), stats.rankdata(M[keep], axis=0))
        out[f"slope_{g}"] = fit([one[keep], xx[keep]], M[keep])[1]
    out["slope_all"] = fit([one, xx], M)[1]
    out["step"] = fit([one, xx, ff], M)[2]                                   # run ~ 1 + people + label
    out["step_sd"] = out["step"] / M.std(axis=0, ddof=1)
    out["step_share_of_gap"] = out["step"] / (M[ff].mean(axis=0) - M[~ff].mean(axis=0))
    both = fit([one, xx, ff, ee], M)
    out["step_given_edited"], out["edited_term"] = both[2], both[3]
    c = xx - xx.mean()
    out["step_cubic"] = fit([one, c, c ** 2, c ** 3, ff], M)[4]
    return out


POINT = numbers(np.arange(N))
rng = np.random.default_rng(SEED_BOOT)
resamples = [np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))]) for _ in range(N_BOOT)]
drawn = [numbers(rows) for rows in resamples]
BOOT = {key: np.stack([d[key] for d in drawn]) for key in drawn[0]}
del drawn
ends = lambda values: np.percentile(values, [2.5, 97.5])

MAP = {   # my key -> where the same number sits in within_funny.json (inside one run's block)
    "r_all": ("correlations", "pearson", "all_images"), "r_funny": ("correlations", "pearson", "funny_images"), "r_not": ("correlations", "pearson", "not_funny_images"),
    "rho_all": ("correlations", "spearman", "all_images"), "rho_funny": ("correlations", "spearman", "funny_images"), "rho_not": ("correlations", "spearman", "not_funny_images"),
    "expected_funny": ("range_restriction", "funny_images", "expected_r"), "gap_funny": ("range_restriction", "funny_images", "observed_minus_expected"),
    "share_funny": ("range_restriction", "funny_images", "share_of_drop_expected"),
    "expected_not": ("range_restriction", "not_funny_images", "expected_r"), "gap_not": ("range_restriction", "not_funny_images", "observed_minus_expected"),
    "r_unedited": ("range_restriction", "unedited_images", "observed_r"), "gap_unedited": ("range_restriction", "unedited_images", "observed_minus_expected"),
    "r_edited": ("range_restriction", "edited_images", "observed_r"), "gap_edited": ("range_restriction", "edited_images", "observed_minus_expected"),
    "step": ("step_at_label", "step_in_rating_points"), "step_sd": ("step_at_label", "step_in_run_sds"), "step_share_of_gap": ("step_at_label", "step_as_share_of_gap_between_groups"),
    "slope_all": ("step_at_label", "slope_all_images"), "slope_funny": ("step_at_label", "slope_funny_images"), "slope_not": ("step_at_label", "slope_not_funny_images"),
    "step_given_edited": ("step_at_label", "with_edited_copy_term", "step"), "edited_term": ("step_at_label", "with_edited_copy_term", "edited_copy_term"),
    "step_cubic": ("step_at_label", "step_with_cubic_in_peoples_rating"),
}


def dig(block, path):
    for key in path:
        block = block[key]
    return block


print(f"\n2. STEPS 1, 2 AND 4: {len(MAP)} numbers for each of 7 measures, value and 95% interval ({N_BOOT} scene resamples, my seed)")
worst_value, worst_end = 0.0, 0.0
for j, label in enumerate(LABELS):
    for key, path in MAP.items():
        theirs = dig(their_block(j), path)
        lo, hi = ends(BOOT[key][:, j])
        # Two sets of 10,000 resamples with different seeds agree at an interval end only up to chance.
        # Allow 0.012, or 4% of the interval's width where the interval is wide (steps in rating points).
        width = theirs["interval"][1] - theirs["interval"][0]
        allowed = max(0.012, 0.04 * width)
        compare(f"{label} | {key} value", POINT[key][j], theirs["value"], 0.001)
        worst_value = max(worst_value, abs(POINT[key][j] - theirs["value"]))
        if key != "share_funny":                                             # a ratio whose upper end is unstable; its value is compared, its ends are shown below
            compare(f"{label} | {key} interval low", lo, theirs["interval"][0], allowed)
            compare(f"{label} | {key} interval high", hi, theirs["interval"][1], allowed)
            worst_end = max(worst_end, abs(lo - theirs["interval"][0]) / width, abs(hi - theirs["interval"][1]) / width)
print(f"   largest difference in a value {worst_value:.4f} (their file is rounded to 3 places); largest difference in an interval end {100 * worst_end:.1f}% of the interval's width")
print(f"   {'':16s} r all   r funny  expected  gap among funny (95%)        share of drop (95%)     step, points (95%)       step, run SDs")
for j, label in enumerate(LABELS):
    g, s, st = ends(BOOT["gap_funny"][:, j]), ends(BOOT["share_funny"][:, j]), ends(BOOT["step"][:, j])
    print(f"   {label[:16]:16s} {POINT['r_all'][j]:.3f}   {POINT['r_funny'][j]:.3f}    {POINT['expected_funny'][j]:.3f}    {POINT['gap_funny'][j]:+.3f} ({g[0]:+.3f} to {g[1]:+.3f})   "
          f"{POINT['share_funny'][j]:.2f} ({s[0]:.2f} to {s[1]:.2f})   {POINT['step'][j]:.3f} ({st[0]:.3f} to {st[1]:.3f})   {POINT['step_sd'][j]:.3f}")

print("   frontier average minus ridge average (their Table 8):")
for key, theirs_key in (("gap_funny", "observed_minus_expected_funny"), ("gap_not", "observed_minus_expected_not"), ("gap_unedited", "observed_minus_expected_unedited"),
                        ("gap_edited", "observed_minus_expected_edited"), ("step_sd", "step_in_run_sds"), ("step_share_of_gap", "step_share_of_gap")):
    value = POINT[key][FRONTIER].mean() - POINT[key][RIDGE].mean()
    lo, hi = ends(BOOT[key][:, FRONTIER].mean(axis=1) - BOOT[key][:, RIDGE].mean(axis=1))
    theirs = THEIRS["frontier_average_minus_ridge_average"][theirs_key]
    compare(f"family difference | {key} value", value, theirs["value"], 0.001)
    compare(f"family difference | {key} low", lo, theirs["interval"][0], 0.012)
    compare(f"family difference | {key} high", hi, theirs["interval"][1], 0.012)
    print(f"      {key:18s} mine {value:+.3f} ({lo:+.3f} to {hi:+.3f})   theirs {theirs['value']:+.3f} ({theirs['interval'][0]:+.3f} to {theirs['interval'][1]:+.3f})")


# ================================================================ 3. Thorndike's formula on simulated data
def formula_check():
    rng = np.random.default_rng(SEED_FORMULA)
    n, rows = 600_000, []
    for r in (0.3, 0.5, 0.7):
        for kind in ("cut on the rating itself", "label = rating plus unrelated noise", "the real ratings and real labels"):
            if kind == "the real ratings and real labels":
                i = rng.integers(0, N, n)
                people, keep = (x[i] - x.mean()) / x.std(), funny[i]
            else:
                people = rng.standard_normal(n)
                keep = people > 0.3 if kind == "cut on the rating itself" else people + rng.standard_normal(n) > 0.3
            run = r * people + np.sqrt(1 - r * r) * rng.standard_normal(n)
            r_all = np.corrcoef(people, run)[0, 1]
            rows.append((r, kind, np.corrcoef(people[keep], run[keep])[0, 1], thorndike(r_all, people[keep].std() / people.std())))
    # two ways to break the assumptions
    true = rng.standard_normal(n)
    people = true + np.sqrt(1 / 3) * rng.standard_normal(n)                  # noisy means, 75% of their spread is true
    keep = true + rng.standard_normal(n) > 0                                 # the label comes from other raters
    run = 0.75 * true + np.sqrt(1 - 0.75 ** 2) * rng.standard_normal(n)      # a straight line in TRUE funniness, no step
    broken_noise = (np.corrcoef(people[keep], run[keep])[0, 1], thorndike(np.corrcoef(people, run)[0, 1], people[keep].std() / people.std()))
    people = rng.standard_normal(n)
    keep = people + rng.standard_normal(n) > 0
    run = 0.5 * people + 0.5 * keep + 0.8 * rng.standard_normal(n)           # a real step of 0.5 at the label
    broken_step = (np.corrcoef(people[keep], run[keep])[0, 1], thorndike(np.corrcoef(people, run)[0, 1], people[keep].std() / people.std()))
    return rows, broken_noise, broken_step


rows, broken_noise, broken_step = formula_check()
largest = max(abs(sim - formula) for _, _, sim, formula in rows)
print(f"\n3. THORNDIKE'S FORMULA ON SIMULATED DATA (600,000 images per case)")
print(f"   assumptions met, 9 cases: largest gap between simulation and formula {largest:.4f} (their check: {THEIRS['formula_check']['largest_gap_when_assumptions_hold']})")
print(f"   noisy ratings, label from other raters, no step: simulated {broken_noise[0]:.3f}, formula {broken_noise[1]:.3f} (theirs 0.562 and 0.598)")
print(f"   exact ratings, a real step of 0.5:               simulated {broken_step[0]:.3f}, formula {broken_step[1]:.3f} (theirs 0.458 and 0.539)")
compare("formula check, assumptions met, largest gap", largest, 0.0, 0.004)
compare("formula check, noisy ratings, simulated", broken_noise[0], 0.562, 0.004)
compare("formula check, real step, simulated", broken_step[0], 0.458, 0.004)


# ================================================================ 4. step 3, the shuffle test
def rows_corr(a, b):
    """Pearson correlation between matching rows of two (draws, images) arrays; b may be one vector."""
    b = np.broadcast_to(b, a.shape)
    a, b = a - a.mean(axis=1, keepdims=True), b - b.mean(axis=1, keepdims=True)
    return (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))


def two_sided(null, observed):
    below, above = (1 + np.sum(null <= observed)) / (1 + len(null)), (1 + np.sum(null >= observed)) / (1 + len(null))
    return min(1.0, 2 * min(below, above))


print(f"\n4. STEP 3, SHUFFLE TEST ({N_SHUFFLE} shuffles of the residuals from one straight line; my seed)")
print(f"   {'':16s} funny: observed, mean of shuffles, p mine / theirs | not funny: p mine / theirs | funny, Spearman: p mine / theirs")
rng = np.random.default_rng(SEED_SHUFFLE)
SHUFFLE = []
for j, label in enumerate(LABELS):
    line = stats.linregress(x, R[:, j])
    fitted = line.intercept + line.slope * x
    fake = fitted + rng.permuted(np.tile(R[:, j] - fitted, (N_SHUFFLE, 1)), axis=1)
    null_f, null_n = rows_corr(fake[:, funny], x[funny]), rows_corr(fake[:, ~funny], x[~funny])
    null_rho = rows_corr(stats.rankdata(fake[:, funny], axis=1), stats.rankdata(x[funny]))
    p_f, p_n, p_rho = two_sided(null_f, POINT["r_funny"][j]), two_sided(null_n, POINT["r_not"][j]), two_sided(null_rho, POINT["rho_funny"][j])
    theirs = their_block(j)["shuffle_test"]
    SHUFFLE.append({"p_funny": p_f, "p_not": p_n, "p_funny_spearman": p_rho, "null_mean_funny": float(null_f.mean())})
    compare(f"{label} | shuffle null mean, funny", null_f.mean(), theirs["funny"]["null_mean"], 0.003)
    compare(f"{label} | shuffle null mean equals the formula, funny", null_f.mean(), POINT["expected_funny"][j], 0.003)
    compare(f"{label} | shuffle null mean, not funny", null_n.mean(), theirs["not_funny"]["null_mean"], 0.003)
    for mine, their_p, what in ((p_f, theirs["funny"]["p_two_sided"], "funny"), (p_n, theirs["not_funny"]["p_two_sided"], "not funny"), (p_rho, theirs["funny_spearman"]["p_two_sided"], "funny, Spearman")):
        # two runs of a shuffle test agree only up to chance: allow 4 standard errors of the difference, and never less than 0.001
        allowed = max(0.001, 4 * np.sqrt(2 * max(mine, their_p) / N_SHUFFLE))
        compare(f"{label} | shuffle p, {what}", mine, their_p, allowed)
    print(f"   {label[:16]:16s} {POINT['r_funny'][j]:.3f}  {null_f.mean():.3f}  {p_f:.4f} / {theirs['funny']['p_two_sided']:.4f} | {p_n:.4f} / {theirs['not_funny']['p_two_sided']:.4f} | "
          f"{p_rho:.4f} / {theirs['funny_spearman']['p_two_sided']:.4f}")


# ================================================================ 5. step 5, the straight-line rater scored against noisy ratings
VAR_ALL, VAR_F, VAR_N = x.var(ddof=1), x[funny].var(ddof=1), x[~funny].var(ddof=1)
VAR_WITHIN = ((funny.sum() - 1) * VAR_F + ((~funny).sum() - 1) * VAR_N) / (N - 2)
GAP = x[funny].mean() - x[~funny].mean()


def expected_for_line_rater(j, noise_var):
    """What a straight-line rater matched to run j would show on average, from the algebra.

    rater = a + b x truth + scatter, people's mean = truth + noise, label tied to truth only.
    b and the scatter follow from the run's covariance with people's means and its variance.
    """
    cov, var_run = np.cov(R[:, j], x)[0, 1], R[:, j].var(ddof=1)
    b = cov / (VAR_ALL - noise_var)
    scatter = var_run - b * b * (VAR_ALL - noise_var)
    inside = lambda v: b * (v - noise_var) / np.sqrt(v * (b * b * (v - noise_var) + scatter))
    return {"r_funny": inside(VAR_F), "r_not": inside(VAR_N), "step": b * GAP * noise_var / VAR_WITHIN, "scatter": scatter}


def simulate(j, sd_one, rng, variance_shape=None):
    """N_SIM simulated test sets. variance_shape=None gives every image the same noise.

    Otherwise the noise variance of an image is proportional to variance_shape, scaled so that its
    average among funny images is sd_one squared / RATERS (used in the EXTRA check on unequal noise).
    """
    noise_var = np.full(N, sd_one ** 2 / RATERS) if variance_shape is None else variance_shape / variance_shape[funny].mean() * sd_one ** 2 / RATERS
    truth = np.empty(N)
    for g in (funny, ~funny):                                               # pull each mean toward its group average; the real labels are kept
        truth[g] = x[g].mean() + np.sqrt(1 - noise_var[g].mean() / x[g].var(ddof=1)) * (x[g] - x[g].mean())
    b = np.cov(R[:, j], x)[0, 1] / truth.var(ddof=1)
    scatter = R[:, j].var(ddof=1) - b * b * truth.var(ddof=1)
    assert scatter > 0
    seen = truth + rng.standard_normal((N_SIM, N)) * np.sqrt(noise_var)
    rater = R[:, j].mean() + b * (truth - truth.mean()) + rng.normal(0, np.sqrt(scatter), (N_SIM, N))
    label = funny.astype(float)
    step = np.array([np.linalg.lstsq(np.column_stack([np.ones(N), seen[i], label]), rater[i], rcond=None)[0][2] for i in range(N_SIM)])
    return {"r_all": rows_corr(rater, seen), "r_funny": rows_corr(rater[:, funny], seen[:, funny]), "r_not": rows_corr(rater[:, ~funny], seen[:, ~funny]), "step": step}


print(f"\n5. STEP 5, STRAIGHT-LINE RATER AGAINST NOISY RATINGS ({N_SIM} simulated test sets per cell, {RATERS} ratings per image; my code and seed)")
rng = np.random.default_rng(SEED_SIM)
where = lambda values, observed: "inside" if ends(values)[0] <= observed <= ends(values)[1] else ("below" if observed < ends(values)[0] else "above")
verdict_changes, SIM = [], {}
for sd_one in (0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 3.25):
    line = f"   SD {sd_one:<4g}"
    for j, label in enumerate(LABELS):
        sim, algebra = simulate(j, sd_one, rng), expected_for_line_rater(j, sd_one ** 2 / RATERS)
        theirs = their_block(j)["rater_noise"]["straight_line_rater_by_sd_of_one_rating"][f"{sd_one:g}"]
        scale = R[:, j].std(ddof=1)
        compare(f"{label} | SD {sd_one:g} | r among funny, simulated mean", sim["r_funny"].mean(), theirs["r_among_funny"]["straight_line_rater_simulated_mean"], 0.006)
        compare(f"{label} | SD {sd_one:g} | r among funny, my algebra against their simulation", algebra["r_funny"], theirs["r_among_funny"]["straight_line_rater_simulated_mean"], 0.006)
        compare(f"{label} | SD {sd_one:g} | r among not funny, simulated mean", sim["r_not"].mean(), theirs["r_among_not_funny"]["straight_line_rater_simulated_mean"], 0.006)
        compare(f"{label} | SD {sd_one:g} | step, simulated mean, in run SDs", sim["step"].mean() / scale, theirs["step_at_label"]["straight_line_rater_simulated_mean"] / scale, 0.012)
        compare(f"{label} | SD {sd_one:g} | r over all images stays at the run's value", sim["r_all"].mean(), POINT["r_all"][j], 0.004)
        for key, their_key in (("r_funny", "r_among_funny"), ("r_not", "r_among_not_funny"), ("step", "step_at_label")):
            mine_is, theirs_is = where(sim[key], POINT[key][j]), theirs[their_key]["observed_is"].split()[0]
            if mine_is != theirs_is:
                lo, hi = ends(sim[key])
                verdict_changes.append(f"{label}, SD {sd_one:g}, {key}: observed {POINT[key][j]:.3f}; my middle 95% {lo:.3f} to {hi:.3f} ({mine_is}), theirs {theirs[their_key]['simulated_95_range']} ({theirs_is})")
        SIM[(j, sd_one)] = {key: float(sim[key].mean()) for key in sim} | {"r_funny_is": where(sim["r_funny"], POINT["r_funny"][j])}
        mark = {"inside": " ", "below": "v", "above": "^"}[SIM[(j, sd_one)]["r_funny_is"]]
        line += f"  {sim['r_funny'].mean():.3f}{mark}"
    print(line + "    (average r among funny images; v = the real run is below the simulated middle 95%, ^ = above)")
print(f"   {'observed':10s}" + "".join(f"  {POINT['r_funny'][j]:.3f} " for j in range(7)))
print("   inside/below/above calls that differ from theirs (borderline cases flip with the seed):", verdict_changes if verdict_changes else "none")


def funny_only(j, sd_one, draws=40000):
    """The straight-line rater's r among funny images again, with many more simulated test sets (funny rows only)."""
    rng = np.random.default_rng([SEED_SIM, j, int(100 * sd_one)])
    noise_var = sd_one ** 2 / RATERS
    truth = np.empty(N)
    for g in (funny, ~funny):
        truth[g] = x[g].mean() + np.sqrt(1 - noise_var / x[g].var(ddof=1)) * (x[g] - x[g].mean())
    b = np.cov(R[:, j], x)[0, 1] / truth.var(ddof=1)
    scatter = R[:, j].var(ddof=1) - b * b * truth.var(ddof=1)
    out = []
    for _ in range(draws // 2000):
        seen = truth[funny] + rng.normal(0, np.sqrt(noise_var), (2000, funny.sum()))
        out.append(rows_corr(b * truth[funny] + rng.normal(0, np.sqrt(scatter), (2000, funny.sum())), seen))
    return np.concatenate(out)


print("   the two calls in their Table 5 that sit at the edge, redone with 40,000 simulated test sets:")
for j, sd_one in ((0, 1.0), (5, 3.0)):
    big = funny_only(j, sd_one)
    lo, hi = ends(big)
    print(f"      {NAMES[j]}, SD {sd_one:g}: observed {POINT['r_funny'][j]:.4f}; middle 95% {lo:.4f} to {hi:.4f}; share of simulations at or below the observed value {np.mean(big <= POINT['r_funny'][j]):.3f}")

print("   SD of one rating at which the straight-line rater matches the run exactly (root finding on my algebra):")
needed_boot = {"r": [], "step": []}
for j, label in enumerate(LABELS):
    cov, var_run = np.cov(R[:, j], x)[0, 1], R[:, j].var(ddof=1)
    top = min(VAR_F, VAR_ALL - cov ** 2 / var_run) * (1 - 1e-9)             # beyond this the rater would need negative scatter
    for_r = lambda v: expected_for_line_rater(j, v)["r_funny"] - POINT["r_funny"][j]
    for_step = lambda v: expected_for_line_rater(j, v)["step"] - POINT["step"][j]
    sd_r = np.sqrt(RATERS * optimize.brentq(for_r, 0, top)) if for_r(0) > 0 else 0.0
    sd_step = np.sqrt(RATERS * optimize.brentq(for_step, 0, top))
    theirs = their_block(j)["rater_noise"]["sd_of_one_rating_needed"]
    compare(f"{label} | SD needed to match r among funny", sd_r, theirs["to_match_r_among_funny"]["value"], 0.006)
    compare(f"{label} | SD needed to match the step", sd_step, theirs["to_match_step"]["value"], 0.006)
    print(f"      {label[:32]:32s} to match r among funny {sd_r:.2f} (theirs {theirs['to_match_r_among_funny']['value']:.2f}); to match the step {sd_step:.2f} (theirs {theirs['to_match_step']['value']:.2f})")
print("   share of the observed step that the straight-line rater shows, and share of the observed drop among funny images explained (my algebra):")
for sd_one in (2.5, 3.0):
    shares = [expected_for_line_rater(j, sd_one ** 2 / RATERS)["step"] / POINT["step"][j] for j in range(6)]
    drops = [(POINT["r_all"][j] - expected_for_line_rater(j, sd_one ** 2 / RATERS)["r_funny"]) / (POINT["r_all"][j] - POINT["r_funny"][j]) for j in range(6)]
    for j in range(6):
        theirs = THEIRS["runs"][NAMES[j]]["rater_noise"]["straight_line_rater_by_sd_of_one_rating"][f"{sd_one:g}"]
        compare(f"{NAMES[j]} | SD {sd_one:g} | share of step", shares[j], theirs["step_at_label"]["share_of_observed_step_expected"], 0.011)
        compare(f"{NAMES[j]} | SD {sd_one:g} | share of drop", drops[j], theirs["r_among_funny"]["share_of_observed_drop_expected"], 0.011)
    print(f"      SD {sd_one}: step " + ", ".join(f"{100 * s:.0f}%" for s in shares) + " | drop " + ", ".join(f"{100 * d:.0f}%" for d in drops))


# ================================================================ 6. smaller items
print("\n6. SMALLER ITEMS")
denominator = np.array([Fraction(float(v)).limit_denominator(60).denominator for v in x])
impossible = ~np.isin(denominator, [1, 2, 3, 4, 6, 7, 8])                   # a mean of 6, 7 or 8 whole numbers has one of these denominators
theirs = THEIRS["rater_noise_background"]["ratings_behind_each_mean"]
compare("means that cannot come from 6, 7 or 8 ratings", impossible.sum(), theirs["images_whose_mean_cannot_come_from_6_7_or_8_ratings"], 0)
compare("means with denominator 5", (denominator == 5).sum(), theirs["images_by_denominator"]["5"], 0)
print(f"   released means that cannot come from 6, 7 or 8 whole-number ratings: {impossible.sum()} of {N} ({(denominator == 5).sum()} are fifths); means of exactly 1.0: {(x == 1).sum()}, all not funny: {bool((~funny[x == 1]).all())}")
ceiling = np.sqrt((1 - POINT["r_funny"][:6].max() ** 2) * VAR_F)
compare("largest noise SD of a mean the best run allows", ceiling, THEIRS["rater_noise_background"]["ceiling_from_the_best_run"]["largest_noise_sd_of_a_mean_rating"], 0.006)
rmse = 2.72
print(f"   paper's human RMSE {rmse} read as one rating against the image's mean: SD of one rating {rmse / np.sqrt(1 + 1 / (RATERS - 1)):.2f} (mean without that person) "
      f"to {rmse / np.sqrt(1 - 1 / RATERS):.2f} (mean with that person), {RATERS} raters; theirs 2.52 and 2.94")
print(f"   if the paper's '+/- 0.88' is the spread across people of each person's RMSE, the pooled value is {np.hypot(2.72, 0.88):.2f}, "
      f"which gives {np.hypot(2.72, 0.88) / np.sqrt(1 + 1 / (RATERS - 1)):.2f} to {np.hypot(2.72, 0.88) / np.sqrt(1 - 1 / RATERS):.2f} (my addition; how the row was computed is UNKNOWN)")

# validation split, SigLIP 2 only
split = pq.read_table(ROOT / "data/validation.parquet", columns=["image", "range_ratings_mean", "binary_rating"])
v_files = [image["path"] for image in split["image"].to_pylist()]
vx, vf = np.array(split["range_ratings_mean"].to_pylist(), float), np.array(split["binary_rating"].to_pylist()) == 1
d = pd.read_csv(ROOT / "daniel-repo/outputs/predictions/siglip2_ridge_validation.csv").set_index("index").loc[np.arange(len(vx))]
assert np.abs(d["human_rating"].to_numpy(float) - vx).max() < 1e-5 and not set(v_files) & set(files)
vy = d["predicted_rating"].to_numpy(float)
to_original = dict(pd.read_csv(ROOT / "pairs/sources/mod2org.csv", header=None).values)
v_scene = pd.factorize(pd.Series([to_original.get(name, name) for name in v_files]))[0]
v_members = [np.where(v_scene == k)[0] for k in range(v_scene.max() + 1)]


def validation(rows):
    xx, ff, yy = vx[rows], vf[rows], vy[rows]
    r = np.corrcoef(xx, yy)[0, 1]
    r_f, r_n = np.corrcoef(xx[ff], yy[ff])[0, 1], np.corrcoef(xx[~ff], yy[~ff])[0, 1]
    return [r, r_f, r_f - thorndike(r, sd(xx[ff]) / sd(xx)), r_n, r_n - thorndike(r, sd(xx[~ff]) / sd(xx)), fit([np.ones(len(xx)), xx, ff], yy)[2]]


v_point = validation(np.arange(len(vx)))
rng = np.random.default_rng(SEED_BOOT + 1)
v_boot = np.array([validation(np.concatenate([v_members[k] for k in rng.integers(0, len(v_members), len(v_members))])) for _ in range(min(N_BOOT, 5000))])
V = THEIRS["validation_split_replication"]
for k, key in enumerate(["r_all_images", "r_funny_images", "observed_minus_expected_funny", "r_not_funny_images", "observed_minus_expected_not_funny", "step_in_rating_points"]):
    lo, hi = ends(v_boot[:, k])
    compare(f"validation | {key} value", v_point[k], V[key]["value"], 0.001)
    compare(f"validation | {key} low", lo, V[key]["interval"][0], 0.012)
    compare(f"validation | {key} high", hi, V[key]["interval"][1], 0.012)
print(f"   validation split, SigLIP 2 ({len(vx)} images, {len(v_members)} scenes, none of them in the test set): r all {v_point[0]:.3f}, among funny {v_point[1]:.3f}, "
      f"gap {v_point[2]:+.3f} ({ends(v_boot[:, 2])[0]:+.3f} to {ends(v_boot[:, 2])[1]:+.3f}), step {v_point[5]:.3f}")

# cross-validated gain from the label, with my own folds of whole scenes
rng = np.random.default_rng(SEED_BOOT + 2)
fold = (rng.permutation(len(members)) % 10)[scene]
assert all(len(set(fold[m])) == 1 for m in members)                         # no scene is split across folds
err = {"mean": np.empty_like(R), "line": np.empty_like(R), "step": np.empty_like(R)}
for f in range(10):
    train, held = fold != f, fold == f
    err["mean"][held] = (R[held] - R[train].mean(axis=0)) ** 2
    for key, design in (("line", [np.ones(N), x]), ("step", [np.ones(N), x, funny])):
        D = np.column_stack(design).astype(float)
        err[key][held] = (R[held] - D[held] @ np.linalg.lstsq(D[train], R[train], rcond=None)[0]) ** 2
for j, label in enumerate(LABELS):
    theirs = their_block(j)["step_at_label"]["cross_validated_10_fold_over_scenes"]
    compare(f"{label} | cross-validated R2, line", 1 - err["line"][:, j].mean() / err["mean"][:, j].mean(), theirs["r2_line"]["value"], 0.006)
    compare(f"{label} | cross-validated R2, line plus label", 1 - err["step"][:, j].mean() / err["mean"][:, j].mean(), theirs["r2_line_plus_step"]["value"], 0.006)
print("   cross-validated R2 (my folds of whole scenes), line -> line plus label: "
      + "; ".join(f"{1 - err['line'][:, j].mean() / err['mean'][:, j].mean():.3f} -> {1 - err['step'][:, j].mean() / err['mean'][:, j].mean():.3f}" for j in range(6)))


# ================================================================ 7. EXTRA checks, beyond the brief
print("\n7. EXTRA (not in within_funny.py)")
print("   a. Is the reference from people really below every model? Differences with 95% intervals (same resamples for both):")
for j in range(6):
    gap = ends(BOOT["gap_funny"][:, 6] - BOOT["gap_funny"][:, j])
    r_f = ends(BOOT["r_funny"][:, j] - BOOT["r_funny"][:, 6])
    print(f"      {NAMES[j][:32]:32s} gap among funny, reference minus run: {POINT['gap_funny'][6] - POINT['gap_funny'][j]:+.3f} ({gap[0]:+.3f} to {gap[1]:+.3f})   "
          f"r among funny, run minus reference: {POINT['r_funny'][j] - POINT['r_funny'][6]:+.3f} ({r_f[0]:+.3f} to {r_f[1]:+.3f})")
sol_opus = ends(BOOT["gap_funny"][:, [4, 5]].mean(axis=1) - BOOT["gap_funny"][:, RIDGE].mean(axis=1))
terra = ends(BOOT["gap_funny"][:, [2, 3]].mean(axis=1) - BOOT["gap_funny"][:, RIDGE].mean(axis=1))
print(f"      inside the frontier family: Sol and Opus minus ridge {sol_opus[0]:+.3f} to {sol_opus[1]:+.3f}; the two Terra runs minus ridge {terra[0]:+.3f} to {terra[1]:+.3f}")

print("   b. Score each run against people's comparison score instead of people's mean ratings (the comparison score does not carry the rating noise):")


def against_both(rows, keep_funny=True):
    keep = funny[rows] if keep_funny else np.ones(len(rows), bool)
    xx, cc, M = x[rows][keep], score[rows][keep], R[rows][keep][:, :6]
    r_x, r_c, r_xc = with_people(xx, M), with_people(cc, M), np.corrcoef(xx, cc)[0, 1]
    return np.concatenate([r_x, r_c, r_c - r_x, r_xc * r_x / r_c, [r_xc]])


for group_name, keep_funny in (("funny images", True), ("all images", False)):
    point = against_both(np.arange(N), keep_funny)
    boot = np.array([against_both(rows, keep_funny) for rows in resamples[:4000]])
    print(f"      {group_name}: the two human measures correlate {point[-1]:.3f} ({ends(boot[:, -1])[0]:.3f} to {ends(boot[:, -1])[1]:.3f})")
    for j in range(6):
        d, share = ends(boot[:, 12 + j]), ends(boot[:, 18 + j])
        print(f"         {NAMES[j][:32]:32s} r with mean ratings {point[j]:.3f}, with comparison score {point[6 + j]:.3f}, difference {point[12 + j]:+.3f} ({d[0]:+.3f} to {d[1]:+.3f}); "
              f"three-measure estimate of the shared part of the mean ratings {point[18 + j]:.2f} ({share[0]:.2f} to {share[1]:.2f})")

print("   c. A cap on rater noise from every measure at once (cross-validated over scenes, funny images only):")
rng = np.random.default_rng(SEED_BOOT + 3)


def predicted_share(predictors, repeats=20):
    D, y, s = np.column_stack([np.ones(funny.sum())] + [p[funny] for p in predictors]), x[funny], scene[funny]
    out = []
    for _ in range(repeats):
        fold_of = dict(zip(np.unique(s), rng.permutation(len(np.unique(s))) % 10))
        f = np.array([fold_of[k] for k in s])
        e, e0 = np.empty(len(y)), np.empty(len(y))
        for k in range(10):
            e[f == k] = (y[f == k] - D[f == k] @ np.linalg.lstsq(D[f != k], y[f != k], rcond=None)[0]) ** 2
            e0[f == k] = (y[f == k] - y[f != k].mean()) ** 2
        out.append(1 - e.mean() / e0.mean())
    return float(np.mean(out))


ceiling = THEIRS["rater_noise_background"]["ceiling_from_the_best_run"]
best_j = list(RUN_FILES).index(ceiling["best_run_among_funny"])
best_one, everything = predicted_share([R[:, best_j]]), predicted_share([R[:, j] for j in range(7)])
print(f"      share of the spread of funny images' mean ratings predicted from {NAMES[best_j]} alone {best_one:.3f}; from six runs and the comparison score together {everything:.3f}")
print(f"      so rater noise is at most {100 * (1 - everything):.0f}% of that spread: noise SD of a mean at most {np.sqrt((1 - everything) * VAR_F):.2f}, "
      f"or {np.sqrt(RATERS * (1 - everything) * VAR_F):.2f} per rating with {RATERS} raters (theirs, from the best run's r alone: {ceiling['largest_noise_sd_of_a_mean_rating']} and {ceiling['largest_sd_of_one_rating']})")

print("   d. Unequal noise: ratings bounded at 1 and 10 vary less near the ends. Noise variance proportional to (mean - 1)(10 - mean), same average among funny images:")
shape = (x - 1) * (10 - x)
rng = np.random.default_rng(SEED_SIM + 1)
for sd_one in (2.5, 3.0):
    equal, bounded = [], []
    for j in range(6):
        a, b = simulate(j, sd_one, rng), simulate(j, sd_one, rng, shape)
        equal.append((a["step"].mean() / POINT["step"][j], a["r_funny"].mean(), a["r_not"].mean()))
        bounded.append((b["step"].mean() / POINT["step"][j], b["r_funny"].mean(), b["r_not"].mean()))
    print(f"      SD {sd_one} among funny images (then {np.sqrt(shape[~funny].mean() / shape[funny].mean()) * sd_one:.2f} among not-funny images):")
    print("         share of the observed step shown by the straight-line rater, equal noise:   " + ", ".join(f"{100 * e[0]:.0f}%" for e in equal))
    print("         the same with bounded-scale noise:                                          " + ", ".join(f"{100 * e[0]:.0f}%" for e in bounded))
    print("         its r among funny images, equal noise / bounded-scale noise:                " + ", ".join(f"{e[1]:.3f}/{b[1]:.3f}" for e, b in zip(equal, bounded)))
    print("         its r among not-funny images, equal noise / bounded-scale noise:            " + ", ".join(f"{e[2]:.3f}/{b[2]:.3f}" for e, b in zip(equal, bounded)))

print("   e. The comparison score: entries that are not zero, per image:", dict(zip(*np.unique((anchors.to_numpy() != 0).sum(axis=1), return_counts=True))),
      "(the paper says each image received 4 to 6 comparisons, so how the 8 entries were made is UNKNOWN)")


# ================================================================ summary
failed = [c for c in checks if not c["ok"]]
print(f"\nSUMMARY: {len(checks)} numbers compared with within_funny.json, {len(checks) - len(failed)} agree within the allowed difference, {len(failed)} do not.")
for c in failed:
    print(f"   DIFFERENT: {c['what']}: mine {c['mine']}, theirs {c['theirs']} (allowed {c['allowed']:.4f})")
print(f"done in {time.time() - T0:.0f} seconds")
if args.json:
    with open(args.json, "w") as handle:
        json.dump({"compared": len(checks), "different": failed, "inside_outside_calls_that_differ": verdict_changes, "all": checks}, handle, indent=1)
    print("wrote", args.json)
