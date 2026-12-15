"""How much of the drop in correlation among funny images is expected from the narrower range alone?

Over all 706 test images each run's ratings correlate with people's mean ratings (r = 0.51 to 0.64).
Among the 352 images people labelled funny the correlation is lower (0.28 to 0.43). People's
ratings are closer together among funny images (SD 1.38 against 1.89), so some drop is automatic.
That effect is called restriction of range. This script measures it and asks what is left.

For each of the six runs (and, as a reference, for a second human measure, see "reference" below):

  1. Pearson and Spearman correlations with people's mean ratings over all images, among funny
     images and among not-funny images.
  2. The correlation expected inside each group if ONE straight line with the same scatter
     everywhere described the run's ratings over the whole range (Thorndike's Case 2 formula):
         r_expected = r * u / sqrt(1 - r^2 + r^2 * u^2),
     with r the correlation over all images and u = SD of people's ratings in the group / SD over
     all images. The formula is first checked on simulated data (check_formula).
  3. The same idea without the formula: fit run = a + b * people over all images, shuffle the
     leftovers (residuals) across images 10,000 times, recompute the within-group correlation each
     time, and see where the observed value falls.
  4. A direct test for a step at the label: regress the run's rating on people's rating plus the
     funny label (0 or 1). The label's coefficient is the step: how much higher the run rates a
     funny-labelled image than a not-funny-labelled image with the same people's rating. Also the
     slope inside each group, the same step with a cubic curve in place of the line, with an
     "edited copy" term added, and a 10-fold cross-validated version. Because the funny label and
     edit status nearly coincide, steps 2 and 3 are also run for unedited images and edited copies.
  5. A sensitivity analysis for rater noise. People's mean rating comes from a handful of raters,
     and the funny label comes from other raters. A run that followed TRUE funniness along a
     perfect straight line would then still show a flatter slope inside a group and a positive
     step. We simulate such a straight-line rater for several values of the SD of one person's
     rating (not released) and compare.

Intervals: 10,000 resamples of scenes (an original and its edited copy stay together), 95%
percentile, the same resamples as paper_numbers.py.

Reference: the released data also hold, for every image, the outcome of people's comparisons
against 8 anchor images (+1, 0 or -1 each). Their sum is a funniness score from a third group of
people. It is put through the same steps so that the runs can be compared with people.

Nothing here is tuned. The lines in steps 3 and 4 are fitted on the 706 test images because they
describe those images; step 4 also gives a cross-validated version.

The one run that also has a rating for every validation image (SigLIP 2 + ridge) is put through
steps 1, 2 and 4 on that split too, as a second look on images that are not in the test set.

Run from anywhere (about half a minute):
  humor-interim/.venv/bin/python humor-interim/report-analysis/within_funny.py
Writes out/within_funny.json and the figures out/within_funny.pdf (the six runs),
out/within_funny_people.pdf (the same with the reference added) and out/within_funny_noise.pdf
(step 5), each with a .png copy.
"""
import json
from fractions import Fraction

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import rankdata
from sklearn.model_selection import GroupKFold

from common import BLACK, COLOR, GRAY, OUT, ROOT, RUNS, SHORT, interval, load, scene_bootstrap

N_BOOT = 10000                                   # scene resamples behind every interval
N_PERM = 10000                                   # shuffles of the residuals in step 3
N_SIM = 2000                                     # simulated test sets per noise level in step 5
RATERS = 7                                       # ratings behind one mean rating in step 5 (the paper says 6 to 8)
NOISE_SDS = [0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 3.25] # SD of one person's rating of one image, in rating points (3.25 is about the most the data allow)
PAPER_HUMAN_RMSE = 2.72                          # "Humans" row of Table 3 in the HumorDB paper (test set, 1 to 10 rating task)
SEED_PERM, SEED_SIM, SEED_CHECK = 2401, 2402, 2403
REFERENCE = "People's comparison judgments (reference)"

# ---------------------------------------------------------------- data
D = load()
people, funny, edited, scene, members = D["people"], D["funny"], D["edited"], D["scene"], D["members"]
names = list(D["ratings"])
N = len(people)

# Every file used here must list the same 706 test images in the same order.
table = pq.read_table(ROOT / "pairs/sources/test.parquet", columns=["image", "range_ratings_mean", "binary_rating", "comparison_ratings"])
assert [image["path"] for image in table["image"].to_pylist()] == D["rows"].filename.tolist()
assert np.allclose(table["range_ratings_mean"].to_pylist(), people) and (np.array(table["binary_rating"].to_pylist()) == funny).all()

# The reference: people's comparisons against the 8 anchor images, summed (-8 to 8).
anchors = pd.DataFrame(table["comparison_ratings"].to_pylist())
assert anchors.shape == (N, 8) and set(np.unique(anchors.to_numpy())) <= {-1.0, 0.0, 1.0}
comparison = anchors.to_numpy(float).sum(axis=1)

R = np.column_stack([D["ratings"][name] for name in names] + [comparison])    # one column per run, the reference last
labels = names + [REFERENCE]
K = R.shape[1]
RIDGE = [j for j, name in enumerate(names) if RUNS[name][2] == "ridge"]            # CLIP and SigLIP 2 readouts
FRONTIER = [j for j, name in enumerate(names) if RUNS[name][2] == "frontier"]      # the two Terra runs, Sol and Opus 5.5


# ---------------------------------------------------------------- small tools
def corr_cols(y, m):
    """Pearson correlation of the vector y with every column of m."""
    yc, mc = y - y.mean(), m - m.mean(0)
    return (yc @ mc) / np.sqrt((yc @ yc) * (mc * mc).sum(0))


def rank_corr_cols(y, m):
    """Spearman correlation: the Pearson correlation of the ranks (ties share the average rank)."""
    return corr_cols(rankdata(y), rankdata(m, axis=0))


def corr_rows(a, b):
    """Pearson correlation between matching rows of two (draws, images) arrays. b may be a single vector."""
    b = np.broadcast_to(b, a.shape)
    ac, bc = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    return (ac * bc).sum(1) / np.sqrt((ac * ac).sum(1) * (bc * bc).sum(1))


def step_rows(run, rating, label):
    """The label's coefficient when run is regressed on rating and label, for every row of (draws, images) arrays.

    It equals (gap between the run's group means) - (pooled within-group slope) x (gap between the rating's group means).
    """
    rating = np.broadcast_to(rating, run.shape)
    sxy = sxx = 0.0
    for g in (label, ~label):
        xc = rating[:, g] - rating[:, g].mean(1, keepdims=True)
        sxy = sxy + (xc * (run[:, g] - run[:, g].mean(1, keepdims=True))).sum(1)
        sxx = sxx + (xc * xc).sum(1)
    return (run[:, label].mean(1) - run[:, ~label].mean(1)) - sxy / sxx * (rating[:, label].mean(1) - rating[:, ~label].mean(1))


def expected_r(r, u):
    """Thorndike's Case 2 formula: the correlation expected in a group whose spread of people's ratings is u times the full spread."""
    return r * u / np.sqrt(1 - r ** 2 + r ** 2 * u ** 2)


def expected_r_with_noise(cov, var_run, var_all, var_group, noise_var):
    """Within-group correlation expected for a straight-line rater when people's mean ratings are noisy.

    The rater's rating = a + b x TRUE funniness + scatter of constant size. Each observed mean rating =
    true funniness + independent noise with variance noise_var. The group is defined by other raters,
    so the noise is the same inside and outside the group. b and the scatter are set by the rater's
    covariance with the observed ratings over all images (cov) and its variance (var_run):
        b = cov / (var_all - noise_var),   scatter variance = var_run - b^2 (var_all - noise_var).
    Inside the group, true funniness has variance var_group - noise_var, so
        r_group = b (var_group - noise_var) / sqrt(var_group (b^2 (var_group - noise_var) + scatter variance)).
    Written with q = var_all - noise_var and d = var_all - var_group this is the line below.
    With noise_var = 0 it is exactly Thorndike's formula.
    """
    q, d = var_all - noise_var, var_all - var_group
    return cov * (q - d) / np.sqrt(np.maximum(var_group * (var_run * q ** 2 - cov ** 2 * d), 1e-300))


def noise_needed_for_r(cov, var_run, var_all, var_group, r_group):
    """Noise variance in people's mean ratings at which a straight-line rater would show the observed within-group r.

    Zero if the observed correlation is already at or above Thorndike's value. The expected correlation falls
    as the noise grows, so the answer is found by bisection. The search stops at the largest noise the
    straight-line rater allows (all of the group's variance is noise, or the rater has no scatter left).
    """
    top = np.minimum(var_group, var_all - cov ** 2 / var_run) * (1 - 1e-9)
    lo, hi = np.zeros_like(top), top.copy()
    for _ in range(60):
        mid = (lo + hi) / 2
        above = expected_r_with_noise(cov, var_run, var_all, var_group, mid) > r_group
        lo, hi = np.where(above, mid, lo), np.where(above, hi, mid)
    return (lo + hi) / 2


def number(value, digits=3):
    return round(float(value), digits)


# ---------------------------------------------------------------- step 2, first part: check the formula on simulated data
def check_formula():
    """Compare the formula with within-group correlations in large simulated data sets (one million images each)."""
    rng = np.random.default_rng(SEED_CHECK)
    n, rows = 1_000_000, []

    def record(ratings, group, x, m, keep, holds):
        r_all, u = np.corrcoef(x, m)[0, 1], x[keep].std() / x.std()
        rows.append({"peoples_ratings": ratings, "group": group, "assumptions_hold": holds, "r_all_images": number(r_all), "u": number(u),
                     "r_in_group_simulated": number(np.corrcoef(x[keep], m[keep])[0, 1]), "r_in_group_formula": number(expected_r(r_all, u))})

    for r in (0.3, 0.5, 0.7):
        # (a) bell-shaped ratings, one straight line, constant scatter
        x = rng.normal(size=n)
        m = r * x + np.sqrt(1 - r ** 2) * rng.normal(size=n)
        record("bell-shaped", "upper half of people's ratings", x, m, x > np.median(x), True)
        record("bell-shaped", "noisy label: rating plus unrelated noise above zero", x, m, x + rng.normal(size=n) > 0, True)
        # (b) the real 706 ratings with their real labels, drawn with repeats; the run is still one straight line
        i = rng.integers(0, N, n)
        x = (people[i] - people.mean()) / people.std()
        m = r * x + np.sqrt(1 - r ** 2) * rng.normal(size=n)
        record("the 706 real ratings, drawn with repeats", "real funny label", x, m, funny[i], True)
        record("the 706 real ratings, drawn with repeats", "real not-funny label", x, m, ~funny[i], True)
    # (c) two ways the assumptions can fail, at r near 0.6
    x = rng.normal(size=n)
    label = x + rng.normal(size=n) > 0
    m = 0.5 * x + 0.5 * label + 0.8 * rng.normal(size=n)
    record("bell-shaped", "noisy label; the run adds a step of 0.5 at the label", x, m, label, False)
    true = rng.normal(size=n)
    x = true + rng.normal(scale=np.sqrt(1 / 3), size=n)             # noisy mean rating, reliability 0.75
    label = true + rng.normal(size=n) > 0                            # label from other raters: tied to true funniness, not to x's noise
    m = 0.75 * true + np.sqrt(1 - 0.75 ** 2) * rng.normal(size=n)    # a straight line in TRUE funniness, no step
    record("bell-shaped, measured with noise (reliability 0.75)", "label from other raters; the run is a straight line in true funniness", x, m, label, False)
    gaps = [abs(row["r_in_group_simulated"] - row["r_in_group_formula"]) for row in rows if row["assumptions_hold"]]
    return {"images_per_simulation": n, "largest_gap_when_assumptions_hold": number(max(gaps)), "cases": rows}


FORMULA_CHECK = check_formula()
print(f"formula check: largest gap between formula and simulation when its assumptions hold = {FORMULA_CHECK['largest_gap_when_assumptions_hold']}")
for row in FORMULA_CHECK["cases"]:
    if not row["assumptions_hold"]:
        print(f"   assumption broken ({row['group']}): simulated {row['r_in_group_simulated']}, formula {row['r_in_group_formula']}")


# ---------------------------------------------------------------- step 4, cross-validated part
def out_of_fold_squared_errors():
    """10-fold cross-validation over scenes. Each run's rating of a held-out image is predicted from
    (mean) nothing, (line) people's rating, (step) people's rating plus the funny label, fitted on the other folds."""
    designs = {"mean": np.ones((N, 1)), "line": np.column_stack([np.ones(N), people]), "step": np.column_stack([np.ones(N), people, funny])}
    errors = {key: np.zeros_like(R) for key in designs}
    for fit, hold in GroupKFold(10, shuffle=True, random_state=0).split(people, groups=scene):
        for key, X in designs.items():
            errors[key][hold] = (R[hold] - X[hold] @ np.linalg.lstsq(X[fit], R[fit], rcond=None)[0]) ** 2
    return errors


CV = out_of_fold_squared_errors()


# ---------------------------------------------------------------- steps 1, 2 and 4 on any set of image rows
def basics(rows):
    """Everything that is recomputed on each resample, for all runs at once (one value per run)."""
    y, f, e, m = people[rows], funny[rows], edited[rows], R[rows]
    yf, yn, mf, mn = y[f], y[~f], m[f], m[~f]
    ycf, ycn = yf - yf.mean(), yn - yn.mean()
    within_ss = ycf @ ycf + ycn @ ycn
    centered = y - y.mean()
    both = np.linalg.lstsq(np.column_stack([np.ones(len(y)), y, f, e]), m, rcond=None)[0]
    cubic = np.linalg.lstsq(np.column_stack([np.ones(len(y)), centered, centered ** 2, centered ** 3, f]), m, rcond=None)[0]
    same = np.ones(K)
    by_edit = {}                                            # the same two-way split by edit status, for comparison (Pearson only)
    for g, keep in (("unedited", ~e), ("edited", e)):
        by_edit |= {f"r_{g}": corr_cols(y[keep], m[keep]), f"sd_run_{g}": m[keep].std(0, ddof=1), f"sd_people_{g}": same * y[keep].std(ddof=1)}
    return by_edit | {
        "r_all": corr_cols(y, m), "r_funny": corr_cols(yf, mf), "r_not": corr_cols(yn, mn),
        "rho_all": rank_corr_cols(y, m), "rho_funny": rank_corr_cols(yf, mf), "rho_not": rank_corr_cols(yn, mn),
        "sd_run": m.std(0, ddof=1), "sd_run_funny": mf.std(0, ddof=1), "sd_run_not": mn.std(0, ddof=1),
        "gap_run": mf.mean(0) - mn.mean(0),
        "slope_within": (ycf @ (mf - mf.mean(0)) + ycn @ (mn - mn.mean(0))) / within_ss,       # pooled slope inside the two groups
        "step_with_edited_term": both[2], "edited_term": both[3], "step_with_cubic": cubic[4],
        "cv_mse_mean": CV["mean"][rows].mean(0), "cv_mse_line": CV["line"][rows].mean(0), "cv_mse_step": CV["step"][rows].mean(0),
        "sd_people": same * y.std(ddof=1), "sd_people_funny": same * yf.std(ddof=1), "sd_people_not": same * yn.std(ddof=1),
        "gap_people": same * (yf.mean() - yn.mean()), "var_people_within": same * within_ss / (len(y) - 2),
    }


def derive(b):
    """Everything that follows from the basics by arithmetic. Works on one set of values or on stacked resamples."""
    d = dict(b)
    for g in ("funny", "not", "unedited", "edited"):
        d[f"u_{g}"] = b[f"sd_people_{g}"] / b["sd_people"]
        d[f"expected_{g}"] = expected_r(b["r_all"], d[f"u_{g}"])
        d[f"observed_minus_expected_{g}"] = b[f"r_{g}"] - d[f"expected_{g}"]
        d[f"drop_{g}"] = b["r_all"] - b[f"r_{g}"]
        d[f"drop_expected_{g}"] = b["r_all"] - d[f"expected_{g}"]
        d[f"share_of_drop_expected_{g}"] = d[f"drop_expected_{g}"] / d[f"drop_{g}"]
        d[f"slope_{g}"] = b[f"r_{g}"] * b[f"sd_run_{g}"] / b[f"sd_people_{g}"]
    d["slope_all"] = b["r_all"] * b["sd_run"] / b["sd_people"]
    d["slope_between"] = b["gap_run"] / b["gap_people"]                       # gap between the run's group means per point of people's gap
    d["step"] = b["gap_run"] - b["slope_within"] * b["gap_people"]            # the label's coefficient in run ~ people + label
    d["step_in_run_sds"] = d["step"] / b["sd_run"]
    d["step_share_of_gap"] = d["step"] / b["gap_run"]
    for g in ("funny", "not"):
        d[f"slope_{g}_over_all"] = d[f"slope_{g}"] / d["slope_all"]
        d[f"slope_{g}_over_between"] = d[f"slope_{g}"] / d["slope_between"]
    d["slope_funny_minus_not"] = d["slope_funny"] - d["slope_not"]
    d["cv_r2_line"] = 1 - b["cv_mse_line"] / b["cv_mse_mean"]
    d["cv_r2_step"] = 1 - b["cv_mse_step"] / b["cv_mse_mean"]
    d["cv_r2_gain"] = d["cv_r2_step"] - d["cv_r2_line"]
    # Step 5, by formula: how noisy would a mean rating have to be for a straight-line rater to show what we see?
    cov, var_run, var_all = b["r_all"] * b["sd_run"] * b["sd_people"], b["sd_run"] ** 2, b["sd_people"] ** 2
    d["noise_var_needed_for_r_funny"] = noise_needed_for_r(cov, var_run, var_all, b["sd_people_funny"] ** 2, b["r_funny"])
    # For a straight-line rater the gap between its group means is (true slope) x (people's gap), and its step is
    # (true slope) x (people's gap) x noise variance / (variance of people's ratings inside the groups).
    # So step / gap = noise variance / variance inside the groups, whatever the slope.
    d["noise_var_needed_for_step"] = np.clip(d["step_share_of_gap"], 0, None) * b["var_people_within"]
    for key in ("r_funny", "step"):
        d[f"sd_needed_for_{key}"] = np.sqrt(RATERS * d[f"noise_var_needed_for_{key}"])
    d["sd_needed_step_minus_r_funny"] = d["sd_needed_for_step"] - d["sd_needed_for_r_funny"]
    return d


everyone = np.arange(N)
POINT = derive(basics(everyone))
draws = [basics(rows) for rows in scene_bootstrap(members, N_BOOT)]
BOOT = derive({key: np.stack([d[key] for d in draws]) for key in draws[0]})
del draws


def boxed(key, j, digits=3):
    """Value on the 706 images and its 95% interval from the scene resamples, for run j."""
    return {"value": number(POINT[key][j], digits), "interval": interval(BOOT[key][:, j])}


def compare_with_paper_numbers():
    """The correlations shared with paper_numbers.py should match it exactly (same images, same resamples)."""
    try:
        paper = json.loads((OUT / "paper_numbers.json").read_text())["runs"]
        differ = [f"{name}: {theirs}" for j, name in enumerate(names)
                  for mine, theirs in (("r_all", "pearson_r"), ("rho_all", "spearman_rho"), ("r_funny", "r_among_funny"), ("r_not", "r_among_not_funny"))
                  if boxed(mine, j) != paper[name][theirs]]
    except (OSError, KeyError, ValueError) as problem:
        return f"not checked ({type(problem).__name__}: paper_numbers.json is missing or laid out differently)"
    return "all 24 values and intervals match" if not differ else "DIFFERENT: " + "; ".join(differ)


PAPER_CHECK = compare_with_paper_numbers()
print("comparison with paper_numbers.json:", PAPER_CHECK)


# ---------------------------------------------------------------- step 3: shuffle the residuals
def shuffle_test():
    """Null: one straight line over all images, and scatter that could have landed on any image."""
    rng = np.random.default_rng(SEED_PERM)
    order = rng.permuted(np.tile(np.arange(N), (N_PERM, 1)), axis=1)             # each row is one shuffle of the 706 images
    rank_people = {True: rankdata(people[funny]), False: rankdata(people[~funny])}
    out = []
    for j in range(K):
        slope, intercept = np.polyfit(people, R[:, j], 1)
        line = intercept + slope * people
        fake = line + (R[:, j] - line)[order]                                    # (shuffles, images): the line plus shuffled residuals
        result = {}
        for g, mask, key in (("funny", funny, "r_funny"), ("not_funny", ~funny, "r_not"), ("unedited", ~edited, "r_unedited"), ("edited", edited, "r_edited")):
            null = corr_rows(fake[:, mask], people[mask])
            observed = POINT[key][j]
            low, high = (1 + np.sum(null <= observed)) / (1 + N_PERM), (1 + np.sum(null >= observed)) / (1 + N_PERM)
            result[g] = {"observed": number(observed), "null_mean": number(null.mean()), "null_95_range": interval(null),
                         "share_of_shuffles_at_or_below_observed": number(np.mean(null <= observed), 4), "p_two_sided": number(min(1.0, 2 * min(low, high)), 4)}
        null = corr_rows(rankdata(fake[:, funny], axis=1), rank_people[True])
        observed = POINT["rho_funny"][j]
        low, high = (1 + np.sum(null <= observed)) / (1 + N_PERM), (1 + np.sum(null >= observed)) / (1 + N_PERM)
        result["funny_spearman"] = {"observed": number(observed), "null_mean": number(null.mean()), "null_95_range": interval(null),
                                    "share_of_shuffles_at_or_below_observed": number(np.mean(null <= observed), 4), "p_two_sided": number(min(1.0, 2 * min(low, high)), 4)}
        out.append(result)
    return out


SHUFFLE = shuffle_test()


# ---------------------------------------------------------------- step 5: a straight-line rater scored against noisy ratings
VAR_ALL, VAR_FUNNY, VAR_NOT = people.var(ddof=1), people[funny].var(ddof=1), people[~funny].var(ddof=1)
VAR_WITHIN, GAP_PEOPLE = POINT["var_people_within"][0], POINT["gap_people"][0]


def by_formula(j, noise_var):
    """Expected within-group correlations and step for a straight-line rater matched to run j (see expected_r_with_noise)."""
    cov, var_run = POINT["r_all"][j] * POINT["sd_run"][j] * POINT["sd_people"][j], POINT["sd_run"][j] ** 2
    slope_true = cov / (VAR_ALL - noise_var)
    return {"r_funny": expected_r_with_noise(cov, var_run, VAR_ALL, VAR_FUNNY, noise_var), "r_not": expected_r_with_noise(cov, var_run, VAR_ALL, VAR_NOT, noise_var),
            "step": slope_true * GAP_PEOPLE * noise_var / VAR_WITHIN}


def simulate(j, sd_one_rating):
    """N_SIM simulated test sets in which run j is replaced by a straight-line rater and people's means are noisy.

    1. Noise variance of a mean rating = sd_one_rating^2 / RATERS.
    2. True funniness: each observed mean pulled toward its own group's average by just enough that
       true funniness + noise has the spread the real ratings have in that group. The real labels are kept;
       they come from other raters, so they are tied to true funniness and not to the rating noise.
    3. Observed rating = true funniness + fresh noise.
    4. Straight-line rater = a + b x true funniness + scatter of constant size, with b and the scatter set so
       that its covariance with the observed ratings and its spread equal the real run's.
    """
    rng = np.random.default_rng([SEED_SIM, j, int(round(10 * sd_one_rating))])
    noise_var = sd_one_rating ** 2 / RATERS
    true = people.copy()
    for g in (funny, ~funny):
        true[g] = people[g].mean() + np.sqrt(1 - noise_var / people[g].var(ddof=1)) * (people[g] - people[g].mean())
    slope_true = np.cov(R[:, j], people)[0, 1] / true.var(ddof=1)
    scatter_var = R[:, j].var(ddof=1) - slope_true ** 2 * true.var(ddof=1)
    assert scatter_var > 0, "the run tracks people too closely for this much noise to be possible"
    seen = true + rng.normal(0, np.sqrt(noise_var), (N_SIM, N))
    rater = R[:, j].mean() + slope_true * (true - true.mean()) + rng.normal(0, np.sqrt(scatter_var), (N_SIM, N))
    return {"r_all": corr_rows(rater, seen), "r_funny": corr_rows(rater[:, funny], seen[:, funny]), "r_not": corr_rows(rater[:, ~funny], seen[:, ~funny]),
            "step": step_rows(rater, seen, funny)}


def noise_table(j):
    out = {}
    for sd in NOISE_SDS:
        noise_var = sd ** 2 / RATERS
        sim, formula = simulate(j, sd), by_formula(j, noise_var)
        block = {"noise_sd_of_a_mean_rating": number(np.sqrt(noise_var), 2),
                 "reliability_of_mean_ratings": {"all": number(1 - noise_var / VAR_ALL, 2), "funny": number(1 - noise_var / VAR_FUNNY, 2), "not_funny": number(1 - noise_var / VAR_NOT, 2)}}
        for key, label in (("r_funny", "r_among_funny"), ("r_not", "r_among_not_funny"), ("step", "step_at_label")):
            observed, (low, high) = POINT[key][j], np.percentile(sim[key], [2.5, 97.5])
            block[label] = {"observed": number(observed), "straight_line_rater_formula": number(formula[key]), "straight_line_rater_simulated_mean": number(sim[key].mean()),
                            "simulated_95_range": interval(sim[key]), "share_of_simulations_at_or_below_observed": number(np.mean(sim[key] <= observed), 4),
                            "observed_is": "inside the simulated range" if low <= observed <= high else ("below the simulated range" if observed < low else "above the simulated range")}
        for key, label in (("r_funny", "r_among_funny"), ("r_not", "r_among_not_funny")):
            block[label]["share_of_observed_drop_expected"] = number((POINT["r_all"][j] - formula[key]) / (POINT["r_all"][j] - POINT[key][j]), 2)
        block["step_at_label"]["straight_line_rater_formula_in_run_sds"] = number(formula["step"] / POINT["sd_run"][j])
        block["step_at_label"]["share_of_observed_step_expected"] = number(formula["step"] / POINT["step"][j], 2)
        block["r_all_simulated_mean"] = number(sim["r_all"].mean())
        out[f"{sd:g}"] = block
    return out


NOISE = [noise_table(j) for j in range(K)]
largest_formula_gap = {
    "correlations": max(abs(block[label]["straight_line_rater_formula"] - block[label]["straight_line_rater_simulated_mean"])
                        for run in NOISE for block in run.values() for label in ("r_among_funny", "r_among_not_funny")),
    "step_in_run_sds": max(abs(block["step_at_label"]["straight_line_rater_formula"] - block["step_at_label"]["straight_line_rater_simulated_mean"]) / POINT["sd_run"][j]
                           for j, run in enumerate(NOISE) for block in run.values())}
print(f"step 5: largest gap between the formula and the simulated mean over all runs and noise levels: "
      f"{largest_formula_gap['correlations']:.3f} for correlations, {largest_formula_gap['step_in_run_sds']:.3f} SDs of the run for the step")

# What the paper's human RMSE would mean for the SD of one rating, if it is the root-mean-square gap between
# one person's rating and the image's mean rating (the paper does not say how it was computed).
def reliabilities(sd_one_rating):
    """Share of the spread of people's mean ratings that is true funniness, if one rating has this SD and RATERS people rate each image."""
    noise_var = sd_one_rating ** 2 / RATERS
    return {"noise_sd_of_a_mean_rating": number(np.sqrt(noise_var), 2), "all": number(1 - noise_var / VAR_ALL, 2), "funny": number(1 - noise_var / VAR_FUNNY, 2), "not_funny": number(1 - noise_var / VAR_NOT, 2)}


def sd_from_rmse(raters):
    """SD of one rating if the RMSE is one person against the mean of the others (first value) or against a mean that includes them (second)."""
    return PAPER_HUMAN_RMSE / np.sqrt(1 + 1 / (raters - 1)), PAPER_HUMAN_RMSE / np.sqrt(1 - 1 / raters)


SD_LOW, SD_HIGH = sd_from_rmse(RATERS)
ANCHOR = {"paper_value": PAPER_HUMAN_RMSE, "source": "HumorDB paper, Table 3, row 'Humans', testAllSet RMSE 2.72 +/- 0.88",
          "how_it_was_computed": "UNKNOWN (not described in the paper); the authors' code or a note from them would settle it",
          "reading_used_here": "the root-mean-square gap between one person's rating and the image's mean rating",
          "sd_of_one_rating_if_the_mean_leaves_that_person_out": number(SD_LOW, 2), "sd_of_one_rating_if_the_mean_includes_that_person": number(SD_HIGH, 2), "raters_assumed": RATERS,
          "reliability_of_mean_ratings_at_the_lower_sd": reliabilities(SD_LOW), "reliability_of_mean_ratings_at_the_higher_sd": reliabilities(SD_HIGH),
          "noise_sd_of_a_mean_rating_if_5_ratings_per_image": [number(v / np.sqrt(5), 2) for v in sd_from_rmse(5)]}
# A second pointer in the paper: in-lab and online mean ratings of 400 images correlate 0.72 (appendix, section 12).
# Two sets of means that measure the same thing with equal, independent noise correlate at their common reliability.
IN_LAB = {"paper_value": 0.72, "source": "HumorDB paper, appendix section 12: correlation between in-lab and online mean ratings, 400 images, at least 5 in-lab ratings per image",
          "sd_of_one_rating_if_both_sets_are_equally_reliable": number(np.sqrt(RATERS * (1 - 0.72) * VAR_ALL), 2),
          "assumes": "both sets of means have the same reliability, the 400 images are as spread out as the test images, and all disagreement is rater noise (all UNKNOWN)"}

# How many ratings stand behind a released mean? A mean of n whole-number ratings is a fraction whose
# lowest-terms denominator divides n, so some denominators rule out 6, 7 or 8 ratings.
denominators = np.array([Fraction(float(v)).limit_denominator(60).denominator for v in people])
assert max(abs(float(Fraction(float(v)).limit_denominator(60)) - v) for v in people) < 1e-9
impossible = ~np.isin(denominators, [1, 2, 3, 4, 6, 7, 8])
RATER_COUNT = {"what": "lowest-terms denominator of each released mean rating; a denominator of 5 needs 5, 10, ... ratings",
               "images_by_denominator": {str(k): int(np.sum(denominators == k)) for k in sorted(set(denominators.tolist()))},
               "images_whose_mean_cannot_come_from_6_7_or_8_ratings": int(impossible.sum()), "of_them_funny": int((impossible & funny).sum()),
               "of_them_not_funny": int((impossible & ~funny).sum()), "images_with_denominator_5": {"funny": int(np.sum((denominators == 5) & funny)), "not_funny": int(np.sum((denominators == 5) & ~funny))}}

# The most rater noise the data allow: among funny images the best run explains r^2 of the variance of people's
# ratings, so at most 1 - r^2 of that variance can be noise (if the noise is equally large for every funny image).
best = int(np.argmax(POINT["r_funny"][:len(names)]))
NOISE_CEILING = {"best_run_among_funny": names[best], "its_r_among_funny": number(POINT["r_funny"][best]),
                 "largest_noise_sd_of_a_mean_rating": number(np.sqrt((1 - POINT["r_funny"][best] ** 2) * VAR_FUNNY), 2),
                 "largest_sd_of_one_rating": number(np.sqrt(RATERS * (1 - POINT["r_funny"][best] ** 2) * VAR_FUNNY), 2), "raters_assumed": RATERS}


# ---------------------------------------------------------------- the same comparison on the validation split, where possible
def validation_replication():
    """Only SigLIP 2 + ridge has a rating for every validation image (703 images, none of them in the test set).
    Its ridge penalty was chosen on these images, so this is a second look, not an untouched test."""
    ratings = pd.read_csv(ROOT / "daniel-repo/outputs/predictions/siglip2_ridge_validation.csv").sort_values("index").reset_index(drop=True)
    split = pq.read_table(ROOT / "data/validation.parquet", columns=["image", "range_ratings_mean", "binary_rating"])
    y, f, m = np.array(split["range_ratings_mean"].to_pylist(), float), np.array(split["binary_rating"].to_pylist()) == 1, ratings.predicted_rating.to_numpy(float)
    assert len(ratings) == len(y) and np.allclose(ratings.human_rating.to_numpy(float), y, atol=1e-4)
    to_original = dict(pd.read_csv(ROOT / "pairs/sources/mod2org.csv", header=None).values)       # edited file name -> original file name
    files = [image["path"] for image in split["image"].to_pylist()]
    scene_of = pd.factorize(pd.Series([to_original.get(name, name) for name in files]))[0]
    groups = [np.where(scene_of == k)[0] for k in range(scene_of.max() + 1)]

    def measure(rows):
        yy, ff, mm = y[rows], f[rows], m[rows]
        r = {"all": np.corrcoef(mm, yy)[0, 1], "funny": np.corrcoef(mm[ff], yy[ff])[0, 1], "not": np.corrcoef(mm[~ff], yy[~ff])[0, 1]}
        out = [r["all"]]
        for g, keep in (("funny", ff), ("not", ~ff)):
            expected = expected_r(r["all"], yy[keep].std(ddof=1) / yy.std(ddof=1))
            out += [r[g], expected, r[g] - expected]
        return out + [np.linalg.lstsq(np.column_stack([np.ones(len(yy)), yy, ff]), mm, rcond=None)[0][2]]

    value = measure(np.arange(len(y)))
    boot = np.array([measure(rows) for rows in scene_bootstrap(groups, N_BOOT, seed=241)])
    keys = ["r_all_images", "r_funny_images", "expected_r_funny_images", "observed_minus_expected_funny", "r_not_funny_images", "expected_r_not_funny_images",
            "observed_minus_expected_not_funny", "step_in_rating_points"]
    return {"run": "SigLIP 2 + ridge", "images": {"all": int(len(y)), "funny": int(f.sum()), "not_funny": int((~f).sum()), "scenes": len(groups)},
            "note": "the ridge penalty was chosen on these images; intervals from 10,000 resamples of validation scenes (seed 241)",
            **{key: {"value": number(value[k]), "interval": interval(boot[:, k])} for k, key in enumerate(keys)}}


VALIDATION = validation_replication()
print("validation split, SigLIP 2:", {key: (v["value"], v["interval"]) for key, v in VALIDATION.items() if isinstance(v, dict) and "value" in v})


# ---------------------------------------------------------------- collect the results
def results_for(j):
    out = {
        "correlations": {kind: {"all_images": boxed(f"{key}_all", j), "funny_images": boxed(f"{key}_funny", j), "not_funny_images": boxed(f"{key}_not", j)}
                         for kind, key in (("pearson", "r"), ("spearman", "rho"))},
        "range_restriction": {},
        "shuffle_test": SHUFFLE[j],
        "step_at_label": {
            "step_in_rating_points": boxed("step", j), "step_in_run_sds": boxed("step_in_run_sds", j), "step_as_share_of_gap_between_groups": boxed("step_share_of_gap", j),
            "run_sd": number(POINT["sd_run"][j]), "gap_between_group_means": boxed("gap_run", j),
            "mean_rating": {"funny": number(R[funny, j].mean(), 2), "not_funny": number(R[~funny, j].mean(), 2)},
            "share_rated_2_or_less": {"funny": number(np.mean(R[funny, j] <= 2)), "not_funny": number(np.mean(R[~funny, j] <= 2))},
            "slope_all_images": boxed("slope_all", j), "slope_inside_groups_pooled": boxed("slope_within", j), "slope_funny_images": boxed("slope_funny", j),
            "slope_not_funny_images": boxed("slope_not", j), "slope_funny_minus_not_funny": boxed("slope_funny_minus_not", j),
            "slope_between_groups": boxed("slope_between", j),
            "slope_funny_over_slope_all": boxed("slope_funny_over_all", j), "slope_not_funny_over_slope_all": boxed("slope_not_over_all", j),
            "slope_funny_over_slope_between": boxed("slope_funny_over_between", j), "slope_not_funny_over_slope_between": boxed("slope_not_over_between", j),
            "step_with_cubic_in_peoples_rating": boxed("step_with_cubic", j),
            "with_edited_copy_term": {"step": boxed("step_with_edited_term", j), "edited_copy_term": boxed("edited_term", j)},
            "cross_validated_10_fold_over_scenes": {"r2_line": boxed("cv_r2_line", j), "r2_line_plus_step": boxed("cv_r2_step", j), "r2_gain_from_step": boxed("cv_r2_gain", j)},
        },
        "rater_noise": {
            "straight_line_rater_by_sd_of_one_rating": NOISE[j],
            "sd_of_one_rating_needed": {"to_match_r_among_funny": boxed("sd_needed_for_r_funny", j, 2), "to_match_step": boxed("sd_needed_for_step", j, 2),
                                        "step_minus_r_among_funny": boxed("sd_needed_step_minus_r_funny", j, 2)},
            "noise_sd_of_a_mean_rating_needed": {"to_match_r_among_funny": number(np.sqrt(POINT["noise_var_needed_for_r_funny"][j]), 2), "to_match_step": number(np.sqrt(POINT["noise_var_needed_for_step"][j]), 2)},
        },
    }
    for g, label in (("funny", "funny_images"), ("not", "not_funny_images"), ("unedited", "unedited_images"), ("edited", "edited_images")):
        out["range_restriction"][label] = {"observed_r": boxed(f"r_{g}", j), "expected_r": boxed(f"expected_{g}", j), "observed_minus_expected": boxed(f"observed_minus_expected_{g}", j),
                                           "drop_from_all_images": boxed(f"drop_{g}", j), "drop_expected": boxed(f"drop_expected_{g}", j), "share_of_drop_expected": boxed(f"share_of_drop_expected_{g}", j)}
    return out


def family_gap(key):
    """Average of the four frontier runs minus average of the two ridge runs, with its interval."""
    value = POINT[key][FRONTIER].mean() - POINT[key][RIDGE].mean()
    return {"value": number(value), "interval": interval(BOOT[key][:, FRONTIER].mean(1) - BOOT[key][:, RIDGE].mean(1))}


results = {
    "how_intervals_were_made": f"{N_BOOT} bootstrap resamples of scenes (an original and its edited copy stay together); percentile 95% intervals; same resamples as paper_numbers.py",
    "settings": {"scene_resamples": N_BOOT, "residual_shuffles": N_PERM, "simulated_test_sets_per_noise_level": N_SIM, "raters_per_mean_assumed_in_step_5": RATERS,
                 "sd_of_one_rating_tried": NOISE_SDS, "seeds": {"scene_resamples": 240, "shuffles": SEED_PERM, "simulation": SEED_SIM, "formula_check": SEED_CHECK, "cross_validation_folds": 0}},
    "people": {"images": {"all": N, "funny": int(funny.sum()), "not_funny": int((~funny).sum())},
               "rating_sd": {"all": boxed("sd_people", 0), "funny": boxed("sd_people_funny", 0), "not_funny": boxed("sd_people_not", 0)},
               "u": {"funny": boxed("u_funny", 0), "not_funny": boxed("u_not", 0), "unedited": boxed("u_unedited", 0), "edited": boxed("u_edited", 0)},
               "images_by_edit_status": {"unedited": int((~edited).sum()), "edited": int(edited.sum())},
               "rating_sd_by_edit_status": {"unedited": boxed("sd_people_unedited", 0), "edited": boxed("sd_people_edited", 0)},
               "rating_mean": {"funny": number(people[funny].mean()), "not_funny": number(people[~funny].mean())}, "gap_between_group_means": boxed("gap_people", 0),
               "share_rated_2_or_less": {"funny": number(np.mean(people[funny] <= 2)), "not_funny": number(np.mean(people[~funny] <= 2))},
               "images_with_a_mean_of_exactly_1": {"funny": int(np.sum(people[funny] == 1)), "not_funny": int(np.sum(people[~funny] == 1))},
               "label_by_edit": {"unedited and funny": int((~edited & funny).sum()), "unedited and not funny": int((~edited & ~funny).sum()),
                                 "edited and funny": int((edited & funny).sum()), "edited and not funny": int((edited & ~funny).sum())},
               "rating_variance_inside_groups_pooled": number(VAR_WITHIN),
               "scenes_with_two_funny_images": int(sum(funny[rows].sum() == 2 for rows in members)), "scenes_with_two_not_funny_images": int(sum((~funny[rows]).sum() == 2 for rows in members))},
    "comparison_with_paper_numbers_json": PAPER_CHECK,
    "formula_check": FORMULA_CHECK,
    "formula_vs_shuffle_null_largest_gap": number(max(abs(SHUFFLE[j][g]["null_mean"] - POINT[key][j]) for j in range(K)
                                                      for g, key in (("funny", "expected_funny"), ("not_funny", "expected_not"), ("unedited", "expected_unedited"), ("edited", "expected_edited")))),
    "step_5_formula_vs_simulation_largest_gap": {key: number(value) for key, value in largest_formula_gap.items()},
    "runs": {name: results_for(j) for j, name in enumerate(names)},
    "frontier_average_minus_ridge_average": {key: family_gap(key) for key in ("observed_minus_expected_funny", "observed_minus_expected_not", "observed_minus_expected_unedited",
                                                                              "observed_minus_expected_edited", "step_in_run_sds", "step_share_of_gap",
                                                                              "slope_funny_over_all", "slope_not_over_all", "slope_funny_over_between", "slope_not_over_between")},
    "rater_noise_background": {"paper_human_rmse": ANCHOR, "paper_in_lab_check": IN_LAB, "ratings_behind_each_mean": RATER_COUNT, "ceiling_from_the_best_run": NOISE_CEILING},
    "validation_split_replication": VALIDATION,
    "people_reference": {"what": "sum of the 8 entries of the released comparison_ratings column (each +1, 0 or -1 against one anchor image), -8 to 8",
                         "how_each_entry_was_made": "UNKNOWN (one vote or a majority, and what 0 means, are not described in the paper); the dataset card or the authors' code would settle it",
                         "correlation_of_each_anchor_column_with_peoples_rating": {col: number(np.corrcoef(anchors[col], people)[0, 1]) for col in anchors.columns},
                         "anchors_that_are_test_images": [col for col in anchors.columns if col in set(D["rows"].filename)],
                         "correlation_with_funny_label": number(np.corrcoef(comparison, funny)[0, 1]), "peoples_rating_correlation_with_funny_label": number(np.corrcoef(people, funny)[0, 1]),
                         **results_for(K - 1)},
}
(OUT / "within_funny.json").write_text(json.dumps(results, indent=2))

print(f"\npeople: SD all {POINT['sd_people'][0]:.3f}, funny {POINT['sd_people_funny'][0]:.3f} (u = {POINT['u_funny'][0]:.3f}), not funny {POINT['sd_people_not'][0]:.3f} (u = {POINT['u_not'][0]:.3f})")
for j, label in enumerate(labels):
    s = SHUFFLE[j]
    print(f"{label[:34]:34s} r all {POINT['r_all'][j]:.3f} | funny {POINT['r_funny'][j]:.3f} expected {POINT['expected_funny'][j]:.3f} gap {boxed('observed_minus_expected_funny', j)} "
          f"share of drop expected {POINT['share_of_drop_expected_funny'][j]:.2f} shuffle p {s['funny']['p_two_sided']:.4f} | not funny {POINT['r_not'][j]:.3f} expected {POINT['expected_not'][j]:.3f} p {s['not_funny']['p_two_sided']:.4f} | "
          f"step {POINT['step'][j]:.2f} ({POINT['step_in_run_sds'][j]:.2f} SD) | SD needed: r {POINT['sd_needed_for_r_funny'][j]:.2f}, step {POINT['sd_needed_for_step'][j]:.2f}")


# ---------------------------------------------------------------- figures
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "axes.labelsize": 8.5,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8})
WIDTH = 5.5
TICK = {name: SHORT[name].replace(" (", "\n(") for name in names} | {REFERENCE: "People's\ncomparisons"}


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.pdf")
    fig.savefig(OUT / f"{stem}.png", dpi=300)
    plt.close(fig)
    print("saved", stem)


def bar(ax, x, key, j, **style):
    """One value with its 95% interval."""
    value, (lo, hi) = POINT[key][j], np.percentile(BOOT[key][:, j], [2.5, 97.5])
    ax.errorbar(x, value, yerr=[[value - lo], [hi - value]], markersize=4.8, linewidth=1.1, capsize=2.4, capthick=1.1, markeredgewidth=1.1, **style)


def draw_main(stem, with_people):
    """For each run: correlation over all images, the value expected among funny images from the narrower range alone, and the observed value."""
    shown = list(range(len(names))) + ([K - 1] if with_people else [])
    fig, ax = plt.subplots(figsize=(WIDTH, 3.3))
    for place, j in enumerate(shown):
        color = BLACK if j == K - 1 else COLOR[labels[j]]
        bar(ax, place - 0.25, "r_all", j, fmt="s", color=GRAY, markerfacecolor="white")
        bar(ax, place, "expected_funny", j, fmt="D", color=GRAY, markerfacecolor=GRAY)
        bar(ax, place + 0.25, "r_funny", j, fmt="o", color=color, markerfacecolor=color)
    ax.set_xticks(range(len(shown)), [TICK[labels[j]] for j in shown])
    ax.set_xlim(-0.6, len(shown) - 0.4)
    ax.set_ylim(0, 0.8)
    ax.set_yticks(np.arange(0, 0.81, 0.2))
    ax.set_ylabel("Correlation with people's ratings (Pearson r)")
    ax.yaxis.grid(True, color=GRAY, linewidth=0.4, alpha=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    mark = dict(linestyle="none", markersize=4.8, markeredgewidth=1.1)
    handles = [Line2D([], [], marker="s", color=GRAY, markerfacecolor="white", label="All 706 images", **mark),
               Line2D([], [], marker="D", color=GRAY, markerfacecolor=GRAY, label="Funny images: expected from the narrower range alone", **mark),
               Line2D([], [], marker="o", color=COLOR[names[RIDGE[0]]], label="Funny images: observed, ridge models", **mark),
               Line2D([], [], marker="o", color=COLOR[names[FRONTIER[0]]], label="Funny images: observed, frontier models", **mark)]
    if with_people:
        handles.append(Line2D([], [], marker="o", color=BLACK, label="Funny images: observed, people's comparison judgments", **mark))
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=1, handletextpad=0.3, labelspacing=0.3, borderaxespad=0.0)
    fig.subplots_adjust(left=0.105, right=0.995, bottom=0.115, top=0.80 if not with_people else 0.765)
    save(fig, stem)


def draw_noise():
    """Top row: correlation among funny images. Bottom row: step at the label. Both against the assumed SD of one rating."""
    fig, axes = plt.subplots(2, len(names), figsize=(WIDTH, 3.6), sharex=True, sharey="row")
    grid = np.linspace(0, 3.3, 67)
    for j, name in enumerate(names):
        curve = [by_formula(j, sd ** 2 / RATERS) for sd in grid]
        for row, (key, label, scale) in enumerate((("r_funny", "r_among_funny", 1.0), ("step", "step_at_label", 1 / POINT["sd_run"][j]))):
            ax = axes[row, j]
            ax.axvspan(SD_LOW, SD_HIGH, color=GRAY, alpha=0.25, linewidth=0)
            observed, (lo, hi) = POINT[key][j] * scale, np.percentile(BOOT[key][:, j], [2.5, 97.5]) * scale
            ax.axhspan(lo, hi, color=COLOR[name], alpha=0.22, linewidth=0)
            ax.axhline(observed, color=COLOR[name], linewidth=1.3)
            ax.plot(grid, [c[key] * scale for c in curve], color=GRAY, linewidth=1.0)
            mean = np.array([NOISE[j][f"{sd:g}"][label]["straight_line_rater_simulated_mean"] for sd in NOISE_SDS]) * scale
            low, high = np.array([NOISE[j][f"{sd:g}"][label]["simulated_95_range"] for sd in NOISE_SDS]).T * scale
            ax.errorbar(NOISE_SDS, mean, yerr=[mean - low, high - mean], fmt="o", color=GRAY, markersize=2.6, linewidth=0.9, capsize=1.6, capthick=0.9)
            ax.set_xlim(-0.2, 3.45)
            ax.set_xticks([0, 1, 2, 3])
        axes[0, j].set_title(TICK[name], fontsize=8, pad=3)
    axes[0, 0].set_ylim(0, 0.7)
    axes[0, 0].set_yticks([0, 0.2, 0.4, 0.6])
    axes[1, 0].set_ylim(-0.15, 1.15)
    axes[1, 0].set_yticks([0, 0.5, 1.0])
    axes[0, 0].set_ylabel("Correlation\namong funny\nimages (r)")
    axes[1, 0].set_ylabel("Step at the\nfunny label\n(run SDs)")
    fig.supxlabel(f"Assumed SD of one person's rating of one image (rating points; {RATERS} ratings per image)", fontsize=8.5, x=0.565, y=0.135)
    handles = [Line2D([], [], color=GRAY, marker="o", markersize=2.6, linewidth=1.0, label="Straight-line rater (bars: middle 95%)"),
               Patch(facecolor=GRAY, alpha=0.25, linewidth=0, label="SD implied by the paper's human RMSE"),
               Line2D([], [], color=COLOR[names[RIDGE[0]]], linewidth=1.3, label="Observed, ridge models (band: 95%)"),
               Line2D([], [], color=COLOR[names[FRONTIER[0]]], linewidth=1.3, label="Observed, frontier models (band: 95%)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, handlelength=1.8, columnspacing=1.5, labelspacing=0.3, bbox_to_anchor=(0.565, 0.0))
    fig.subplots_adjust(left=0.15, right=0.985, top=0.915, bottom=0.25, wspace=0.16, hspace=0.18)
    save(fig, "within_funny_noise")


draw_main("within_funny", with_people=False)
draw_main("within_funny_people", with_people=True)
draw_noise()
print("saved", OUT / "within_funny.json")
