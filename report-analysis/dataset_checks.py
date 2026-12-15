"""Checks on the data and on the second GPT runs that the report's Methods section cites.

  1. Pairs and splits: how many original/edited pairs have both images in the released data,
     per split, and whether any pair is split between two splits.
  2. Near-duplicates across splits: for each test image, the most similar training and
     validation image by cosine similarity of SigLIP 2 embeddings.
  3. The Codex reruns of the GPT models: tokens used per call, and whether the calls that
     used many tokens were unusually accurate.

Run from anywhere (a few seconds):
  humor-interim/.venv/bin/python humor-interim/report-analysis/dataset_checks.py
Writes report-analysis/out/dataset_checks.json.
"""
import collections
import json
import re

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from common import OUT, ROOT

SPLITS = {"train": ROOT / "data/train.parquet", "validation": ROOT / "data/validation.parquet", "test": ROOT / "pairs/sources/test.parquet"}
names = {s: [row.as_py()["path"] for row in pq.read_table(p, columns=["image"])["image"]] for s, p in SPLITS.items()}
where = {n: s for s, ns in names.items() for n in ns}
prefix = lambda n: re.match(r"[A-Za-z]+", n).group()
out = {}

# ---------- 1. pairs and splits ----------
pair_map = pd.read_csv(ROOT / "pairs/sources/mod2org.csv", header=None, names=["edited", "original"])
pair_map["edited_split"] = pair_map.edited.map(where).fillna("not in the release")
pair_map["original_split"] = pair_map.original.map(where).fillna("not in the release")
both = pair_map[(pair_map.edited_split != "not in the release") & (pair_map.original_split != "not in the release")]
edited_names = [n for n in where if prefix(n) in ("M", "FM")]
unmapped = [n for n in edited_names if n not in set(pair_map.edited)]
out["pairs"] = {
    "rows_in_the_authors_map": int(len(pair_map)),
    "pairs_with_both_images_in_the_release": int(len(both)),
    "by_split": {s: int((both.edited_split == s).sum()) for s in SPLITS},
    "pairs_split_between_two_splits": int((both.edited_split != both.original_split).sum()),
    "rows_with_an_image_not_in_the_release": int(len(pair_map) - len(both)),
    "edited_named_images_without_a_row_in_the_map": dict(collections.Counter(where[n] for n in unmapped)),
    "images_by_split_and_filename_prefix": {f"{s} {p}": c for (s, p), c in sorted(collections.Counter((where[n], prefix(n)) for n in where).items())},
}

# ---------- 2. near-duplicates across splits ----------
unit = lambda X: X / np.linalg.norm(X, axis=1, keepdims=True)
F = {s: unit(np.load(ROOT / f"daniel-repo/outputs/features/siglip2_{s}.npz")["X"]) for s in SPLITS}
test_pairs = pd.read_csv(ROOT / "pairs/test_pairs.csv")
within = (F["test"][test_pairs.original_index] * F["test"][test_pairs.edited_index]).sum(1)
out["near_duplicates"] = {"measure": "cosine similarity of SigLIP 2 embeddings",
                          "an_original_and_its_own_edited_copy": {"median": round(float(np.median(within)), 3), "5th_percentile": round(float(np.percentile(within, 5)), 3)}}
for other in ("train", "validation"):
    S = F["test"] @ F[other].T
    best, arg = S.max(1), S.argmax(1)
    top = np.argsort(-best)[:5]
    out["near_duplicates"][f"test_vs_{other}"] = {
        "median_nearest_neighbour": round(float(np.median(best)), 3),
        "test_images_with_a_neighbour_above_0.95": int((best > 0.95).sum()),
        "above_0.90": int((best > 0.90).sum()),
        "closest_five": [[names["test"][i], names[other][arg[i]], round(float(best[i]), 3)] for i in top],
    }

# ---------- 3. the Codex reruns ----------
people = pd.read_csv(ROOT / "pairs/test_rows.csv").sort_values("index").human_rating.to_numpy()
out["codex_reruns"] = {}
for folder in sorted((ROOT / "all-models/codex-work").glob("*_test")):
    log = pd.DataFrame([json.loads(line) for line in (folder / "answers.jsonl").read_text().splitlines()])
    log["i"] = log.name.astype(int)
    log = log.sort_values("i")
    miss = np.abs(log.rating.to_numpy() - people[log.i.to_numpy()])
    big = log.tokens.to_numpy() > 5000
    exact = miss < 0.051
    out["codex_reruns"][folder.name.replace("openai_", "").replace("_zeroshot_codex_test", "")] = {
        "images_rated": int(log.rating.notna().sum()), "of": int(len(people)),
        "tokens_per_call_median": int(np.median(log.tokens)), "tokens_total_millions": round(float(log.tokens.sum() / 1e6), 2),
        "calls_over_5000_tokens": int(big.sum()), "share_of_calls_over_5000_tokens": round(float(big.mean()), 3),
        "average_miss_on_those_calls": round(float(miss[big].mean()), 2), "average_miss_on_the_rest": round(float(miss[~big].mean()), 2),
        "within_0.05_of_people_on_those_calls": round(float(exact[big].mean()), 3), "within_0.05_of_people_on_the_rest": round(float(exact[~big].mean()), 3),
        "distinct_rating_values": int(log.rating.nunique()),
    }

(OUT / "dataset_checks.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))
