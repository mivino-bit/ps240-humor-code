"""The GPT runs side by side: reasoning effort, reasoning tokens, and how much a rerun moves.

Three things, all on the 706 test images:
  1. Reasoning effort. GPT-6.1 Terra at "none" against "medium", and GPT-6.2 Sol at "medium"
     against "high" (all through the API). Paired differences in MAE, RMSE and Pearson r, with
     intervals from resampling scenes.
  2. Reasoning tokens. The API logged how many reasoning tokens each answer used. How many images
     got any, how many tokens, and whether more tokens went with people's rating or with a
     bigger miss.
  3. Two runs of the same setting. Each of Terra (none), Terra (medium) and Sol (medium) was run
     once through the API and once through the Codex command-line tool with the same instruction.
     How closely do the two runs agree image by image?

Intervals: 10,000 resamples of scenes, 95% percentile.

Run from anywhere (about a minute):
  humor-interim/.venv/bin/python humor-interim/report-analysis/gpt_runs.py
Writes report-analysis/out/gpt_runs.json.
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from common import API, OUT, SECOND_RUNS, SOL_HIGH, interval, load, load_file, scene_bootstrap

N_BOOT = 10000
D = load()
people = D["people"]
BOOT = list(scene_bootstrap(D["members"], N_BOOT))
pearson = lambda a, b: float(np.corrcoef(a, b)[0, 1])
spearman = lambda a, b: pearson(rankdata(a), rankdata(b))
rmse = lambda p, r: float(np.sqrt(np.mean((p[r] - people[r]) ** 2)))
mae = lambda p, r: float(np.mean(np.abs(p[r] - people[r])))
corr = lambda p, r: pearson(p[r], people[r])
everyone = np.arange(len(people))


def stat(f):
    return {"value": round(f(everyone), 3), "interval": interval([f(b) for b in BOOT])}


def scores(p):
    return {"mae": round(mae(p, everyone), 3), "rmse": round(rmse(p, everyone), 3), "pearson_r": round(corr(p, everyone), 3),
            "spearman_rho": round(spearman(p, people), 3), "mean_error": round(float(np.mean(p - people)), 3), "sd": round(float(p.std(ddof=1)), 2),
            "distinct_values": int(len(np.unique(np.round(p, 3))))}


def difference(a, b):
    """a minus b on MAE, RMSE and r (same resamples for both)."""
    return {"mae": stat(lambda r: mae(a, r) - mae(b, r)), "rmse": stat(lambda r: rmse(a, r) - rmse(b, r)), "pearson_r": stat(lambda r: corr(a, r) - corr(b, r))}


def tokens(path):
    return pd.read_csv(path).sort_values("index").reasoning_tokens.to_numpy(float)


api = {name: D["ratings"][name] for name in SECOND_RUNS}
api["GPT-6.2 Sol (high reasoning)"] = load_file(SOL_HIGH)
second = {name: load_file(path) for name, path in SECOND_RUNS.items()}
out = {"how_intervals_were_made": f"{N_BOOT} resamples of scenes, 95% percentile", "api_runs": {k: scores(v) for k, v in api.items()},
       "second_runs_through_codex": {k: scores(v) for k, v in second.items()}}

# ---------- 1. reasoning effort ----------
out["reasoning_effort"] = {
    "Terra medium minus Terra none (API)": difference(api["GPT-6.1 Terra (medium reasoning)"], api["GPT-6.1 Terra (no reasoning)"]),
    "Sol high minus Sol medium (API)": difference(api["GPT-6.2 Sol (high reasoning)"], api["GPT-6.2 Sol"]),
    "Terra medium minus Terra none (Codex reruns)": difference(second["GPT-6.1 Terra (medium reasoning)"], second["GPT-6.1 Terra (no reasoning)"]),
}

# ---------- 2. reasoning tokens ----------
out["reasoning_tokens"] = {}
for name, path in {"GPT-6.1 Terra (no reasoning)": API / "openai_gpt-6.1-terra_effort-none_zeroshot_test.csv",
                   "GPT-6.1 Terra (medium reasoning)": API / "openai_gpt-6.1-terra_effort-medium_zeroshot_test.csv",
                   "GPT-6.2 Sol": API / "openai_gpt-6.2-sol_effort-medium_zeroshot_test.csv", "GPT-6.2 Sol (high reasoning)": SOL_HIGH}.items():
    k, p = tokens(path), api[name]
    miss = np.abs(p - people)
    block = {"total": int(k.sum()), "images_with_any": int((k > 0).sum()), "median": float(np.median(k)), "mean": round(float(k.mean()), 1), "max": int(k.max())}
    if (k > 0).sum() >= 20:
        used = k > 0
        block.update({
            "spearman_tokens_vs_peoples_rating": stat(lambda r: spearman(k[r], people[r])),
            "spearman_tokens_vs_size_of_miss": stat(lambda r: spearman(k[r], miss[r])),
            "pearson_tokens_vs_peoples_rating": round(pearson(k, people), 3), "pearson_tokens_vs_size_of_miss": round(pearson(k, miss), 3),
            "mean_miss_images_with_tokens": round(float(miss[used].mean()), 3), "mean_miss_images_without": round(float(miss[~used].mean()), 3) if (~used).any() else None,
            "mean_peoples_rating_images_with_tokens": round(float(people[used].mean()), 2), "mean_peoples_rating_images_without": round(float(people[~used].mean()), 2) if (~used).any() else None,
            "share_edited_copies_with_tokens": round(float(D["edited"][used].mean()), 3), "share_edited_copies_without": round(float(D["edited"][~used].mean()), 3) if (~used).any() else None,
        })
    out["reasoning_tokens"][name] = block
# Did Sol's rating change more on the images where "high" actually reasoned?
kh = tokens(SOL_HIGH) > 0
change = np.abs(api["GPT-6.2 Sol (high reasoning)"] - api["GPT-6.2 Sol"])
miss_m, miss_h = np.abs(api["GPT-6.2 Sol"] - people), np.abs(api["GPT-6.2 Sol (high reasoning)"] - people)
out["sol_high_where_it_reasoned"] = {"images": int(kh.sum()), "mean_change_in_rating_there": round(float(change[kh].mean()), 3), "mean_change_elsewhere": round(float(change[~kh].mean()), 3),
                                     "miss_medium_there": round(float(miss_m[kh].mean()), 3), "miss_high_there": round(float(miss_h[kh].mean()), 3),
                                     "miss_medium_elsewhere": round(float(miss_m[~kh].mean()), 3), "miss_high_elsewhere": round(float(miss_h[~kh].mean()), 3),
                                     "improvement_there": stat(lambda r: float((miss_m[r][kh[r]] - miss_h[r][kh[r]]).mean()) if kh[r].any() else float("nan"))}

# ---------- 3. two runs of the same setting ----------
out["two_runs_of_the_same_setting"] = {}
for name in SECOND_RUNS:
    a, b = api[name], second[name]
    out["two_runs_of_the_same_setting"][name] = {
        "pearson_r_between_the_runs": stat(lambda r: pearson(a[r], b[r])), "mean_absolute_difference": stat(lambda r: float(np.mean(np.abs(a[r] - b[r])))),
        "share_identical": round(float(np.mean(a == b)), 3), "share_within_one_point": round(float(np.mean(np.abs(a - b) <= 1)), 3),
        "mean_difference_codex_minus_api": stat(lambda r: float(np.mean(b[r] - a[r]))),
        "codex_minus_api": difference(b, a)}
a, b = api["GPT-6.2 Sol"], api["GPT-6.2 Sol (high reasoning)"]
out["two_runs_of_the_same_setting"]["Sol medium against Sol high (both API, different effort)"] = {
    "pearson_r_between_the_runs": stat(lambda r: pearson(a[r], b[r])), "mean_absolute_difference": stat(lambda r: float(np.mean(np.abs(a[r] - b[r])))),
    "share_identical": round(float(np.mean(a == b)), 3), "share_within_one_point": round(float(np.mean(np.abs(a - b) <= 1)), 3)}
# For scale: how closely do two different models agree?
out["agreement_between_different_models"] = {"Sol and Opus 5.5": round(pearson(D["ratings"]["GPT-6.2 Sol"], D["ratings"]["Claude Opus 5.5"]), 3),
                                              "Sol and Terra (none)": round(pearson(D["ratings"]["GPT-6.2 Sol"], D["ratings"]["GPT-6.1 Terra (no reasoning)"]), 3),
                                              "SigLIP 2 and CLIP readouts": round(pearson(D["ratings"]["SigLIP 2 + ridge"], D["ratings"]["CLIP + ridge"]), 3),
                                              "Opus 5.5 and SigLIP 2 readout": round(pearson(D["ratings"]["Claude Opus 5.5"], D["ratings"]["SigLIP 2 + ridge"]), 3)}

(OUT / "gpt_runs.json").write_text(json.dumps(out, indent=2))
for k, v in out["api_runs"].items(): print("API  ", k, v)
for k, v in out["second_runs_through_codex"].items(): print("Codex", k, v)
for k, v in out["reasoning_effort"].items(): print(k, {m: (x["value"], x["interval"]) for m, x in v.items()})
for k, v in out["reasoning_tokens"].items(): print("tokens", k, {a: (b if not isinstance(b, dict) else (b["value"], b["interval"])) for a, b in v.items()})
print("Sol high where it reasoned:", out["sol_high_where_it_reasoned"])
for k, v in out["two_runs_of_the_same_setting"].items(): print("two runs", k, {a: (b if not isinstance(b, dict) else (b.get("value"), b.get("interval")) if "value" in b else {m: x["value"] for m, x in b.items()}) for a, b in v.items()})
print(out["agreement_between_different_models"])
