"""NO LONGER USED (Dec 14, 2026). This script reads the earlier Opus 5.5 run, the one given 24 rated
examples and asked for a joke description, a yes or no and a rating (claude-ratings/). Opus 5.5 was
rerun on Dec 14 the same way as the GPT models, and that run gives only a number, so nothing here can
be made from it. run_all.sh no longer calls this script, and the report no longer uses its output.
Its last output is kept in out/retired_old_opus_with_examples/claude_descriptions.json.

What Claude said about each image, beyond the number.

In the Claude run every rating came with two more answers: a description of what is meant to be
funny (12 words or fewer, or "nothing") and a yes or no to "would most people call it funny?".
HumorDB also releases, for each image, the words that people in the comparison task wrote most
often about it. This script uses both to look at how the ratings were reached.

  1. How often Claude wrote "nothing", by people's label and by whether the image is an edited copy.
  2. Whether Claude's description names what people named: does any of people's words for the
     image appear in Claude's description? Words are compared after lower-casing and stripping
     common endings (s, es, ed, ing). The chance level comes from pairing each image with another
     image's description at random (1,000 shuffles).
  3. Whether the rating is closer to people's when the description names the same thing.
  4. Within the 301 pairs: how often the original gets a description and the edited copy gets
     "nothing", and how the rating drop differs between those cases.
  5. The largest misses in both directions, with the descriptions, for an error table.
  6. The six fade-in pairs: the description and rating at each step.

Intervals: 10,000 resamples of scenes (pairs for pair statistics), 95% percentile.

Run from anywhere (a few seconds):
  humor-interim/.venv/bin/python humor-interim/report-analysis/claude_descriptions.py
Writes report-analysis/out/claude_descriptions.json.
"""
import json
import re

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from common import OUT, ROOT, interval, load, scene_bootstrap

N_BOOT = 10000
D = load()
people, funny, edited, orig, edit, pairs = D["people"], D["funny"], D["edited"], D["orig"], D["edit"], D["pairs"]
BOOT = list(scene_bootstrap(D["members"], N_BOOT))
PAIR_BOOT = np.random.default_rng(241).integers(0, len(pairs), (N_BOOT, len(pairs)))

claude = pd.read_csv(ROOT / "claude-ratings/claude_test_ratings.csv").sort_values("index").reset_index(drop=True)
assert np.allclose(claude.human_rating, people, atol=1e-3)
rating = claude.claude_rating.to_numpy(float)
said_funny = claude.claude_said_funny.to_numpy().astype(bool)
text = claude.claude_joke.fillna("").astype(str).str.strip()
nothing = text.str.lower().str.replace(r"[^a-z]", "", regex=True).eq("nothing").to_numpy()
words = pq.read_table(ROOT / "pairs/sources/test.parquet", columns=["words"])["words"].to_pylist()
names = D["rows"].filename.tolist()


def stem(word):
    w = re.sub(r"[^a-z]", "", word.lower())
    for ending in ("ing", "ed", "es", "s"):
        if len(w) > len(ending) + 2 and w.endswith(ending):
            return w[: -len(ending)]
    return w


desc_stems = [set(stem(w) for w in re.findall(r"[A-Za-z]+", t)) - {""} for t in text]
people_stems = [set(stem(w) for phrase in (ws or []) for w in re.findall(r"[A-Za-z]+", phrase)) - {""} for ws in words]
has_words = np.array([len(s) > 0 for s in people_stems])
match = np.array([len(a & b) > 0 for a, b in zip(desc_stems, people_stems)])


def share(mask, of):
    return {"count": int((mask & of).sum()), "of": int(of.sum()), "share": round(float((mask & of).sum() / max(of.sum(), 1)), 3)}


def stat(f, keep):
    rows = np.where(keep)[0]
    return {"value": round(f(rows), 3), "interval": interval([f(b[keep[b]]) for b in BOOT])}


out = {"images": int(len(people)), "how_intervals_were_made": f"{N_BOOT} resamples of scenes (pairs for pair statistics), 95% percentile"}

# ---------- 1. "nothing" ----------
out["wrote_nothing"] = {
    "all": share(nothing, np.ones(len(people), bool)),
    "people_said_funny": share(nothing, funny), "people_said_not_funny": share(nothing, ~funny),
    "unedited_funny": share(nothing, ~edited & funny), "unedited_not_funny": share(nothing, ~edited & ~funny),
    "edited_funny": share(nothing, edited & funny), "edited_not_funny": share(nothing, edited & ~funny),
    "mean_claude_rating_when_nothing": round(float(rating[nothing].mean()), 2), "mean_claude_rating_otherwise": round(float(rating[~nothing].mean()), 2),
    "mean_people_rating_when_nothing": round(float(people[nothing].mean()), 2), "mean_people_rating_otherwise": round(float(people[~nothing].mean()), 2),
    "claude_said_funny_when_nothing": share(said_funny, nothing), "claude_said_funny_otherwise": share(said_funny, ~nothing),
    "accuracy_of_nothing_as_a_not_funny_call": round(float(np.mean(nothing == ~funny)), 3),
}
out["yes_or_no"] = {"said_funny": share(said_funny, np.ones(len(people), bool)), "matches_people_label": round(float(np.mean(said_funny == funny)), 3),
                    "mean_rating_when_yes": round(float(rating[said_funny].mean()), 2), "mean_rating_when_no": round(float(rating[~said_funny].mean()), 2),
                    "lowest_rating_with_yes": float(rating[said_funny].min()), "highest_rating_with_no": float(rating[~said_funny].max())}

# ---------- 2. does the description name what people named? ----------
rng = np.random.default_rng(7)
groups = {"funny images with people's words": funny & has_words, "all images with people's words": has_words,
          "unedited funny images": funny & ~edited & has_words, "edited copies": edited & has_words}
out["names_what_people_named"] = {"images_with_peoples_words": int(has_words.sum()),
                                  "median_words_per_image": float(np.median([len(s) for s in people_stems if s])), "groups": {}}
for label, keep in groups.items():
    idx = np.where(keep)[0]
    chance = []
    for _ in range(1000):
        perm = rng.permutation(idx)
        chance.append(np.mean([len(desc_stems[j] & people_stems[i]) > 0 for i, j in zip(idx, perm)]))
    out["names_what_people_named"]["groups"][label] = {
        "images": int(len(idx)), "share_matching": stat(lambda r: float(match[r].mean()), keep),
        "chance_from_shuffled_descriptions": {"mean": round(float(np.mean(chance)), 3), "highest_of_1000": round(float(np.max(chance)), 3)}}

# ---------- 3. is the rating closer when the description matches? ----------
keep = funny & has_words & ~nothing
miss = np.abs(rating - people)
def gap(rows):
    m = match[rows]
    return float(miss[rows][~m].mean() - miss[rows][m].mean()) if m.any() and (~m).any() else float("nan")
out["rating_error_by_match_among_funny"] = {
    "images": int(keep.sum()), "matching": int((keep & match).sum()), "not_matching": int((keep & ~match).sum()),
    "mean_miss_when_matching": round(float(miss[keep & match].mean()), 3), "mean_miss_when_not_matching": round(float(miss[keep & ~match].mean()), 3),
    "difference": stat(gap, keep),
    "mean_claude_rating_matching": round(float(rating[keep & match].mean()), 2), "mean_claude_rating_not_matching": round(float(rating[keep & ~match].mean()), 2),
    "mean_people_rating_matching": round(float(people[keep & match].mean()), 2), "mean_people_rating_not_matching": round(float(people[keep & ~match].mean()), 2)}

# ---------- 4. pairs ----------
o_nothing, e_nothing = nothing[orig], nothing[edit]
drop, people_drop = rating[orig] - rating[edit], people[orig] - people[edit]
cases = {"original described, edited copy 'nothing'": ~o_nothing & e_nothing, "both described": ~o_nothing & ~e_nothing,
         "both 'nothing'": o_nothing & e_nothing, "original 'nothing', edited copy described": o_nothing & ~e_nothing}
out["pairs"] = {"pairs": int(len(pairs)), "cases": {}}
for label, m in cases.items():
    out["pairs"]["cases"][label] = {"pairs": int(m.sum()), "share": round(float(m.mean()), 3),
                                    "mean_claude_drop": round(float(drop[m].mean()), 2) if m.any() else None, "mean_people_drop": round(float(people_drop[m].mean()), 2) if m.any() else None}
same_text = np.array([a == b for a, b in zip(text.to_numpy()[orig], text.to_numpy()[edit])])
out["pairs"]["same_description_for_both"] = int(same_text.sum())
flipped = people_drop < 0
out["pairs"]["where_people_preferred_the_edited_copy"] = {"pairs": int(flipped.sum()), "claude_also_rated_edited_higher": int((drop[flipped] < 0).sum()),
                                                          "claude_wrote_nothing_for_the_edited_copy": int(e_nothing[flipped].sum())}

# ---------- 5. the largest misses ----------
def rows_for(order):
    return [{"image": names[i], "people": round(float(people[i]), 2), "claude": float(rating[i]), "claude_description": text[i], "peoples_words": words[i] or [],
             "edited_copy": bool(edited[i]), "people_said_funny": bool(funny[i])} for i in order]
signed = rating - people
out["largest_misses"] = {"claude_rated_much_higher_than_people": rows_for(np.argsort(-signed)[:8]), "claude_rated_much_lower_than_people": rows_for(np.argsort(signed)[:8])}

# ---------- 6. the fade-in pairs ----------
fade = pd.read_csv(ROOT / "claude-ratings/claude_fade_in.csv")
out["fade_in"] = {}
for original, g in fade.groupby("original", sort=False):
    g = g.sort_values("percent_faded_in")
    r = g.claude_rating.to_numpy(float)
    rise = (r - r[0]) / (r[-1] - r[0]) if r[-1] != r[0] else np.zeros(len(r))
    step = np.diff(rise)
    k = int(np.argmax(step))
    out["fade_in"][original] = {"ratings": r.tolist(), "descriptions": g.claude_joke.fillna("").tolist(),
                                "largest_single_step": {"from_percent": int(g.percent_faded_in.iloc[k]), "to_percent": int(g.percent_faded_in.iloc[k + 1]), "share_of_rise": round(float(step[k]), 2)}}

(OUT / "retired_old_opus_with_examples").mkdir(exist_ok=True)
(OUT / "retired_old_opus_with_examples/claude_descriptions.json").write_text(json.dumps(out, indent=2))
w = out["wrote_nothing"]
print("wrote 'nothing':", w["all"], "| funny", w["people_said_funny"]["share"], "| not funny", w["people_said_not_funny"]["share"], "| unedited not funny", w["unedited_not_funny"], "| edited not funny", w["edited_not_funny"]["share"], "| edited funny", w["edited_funny"])
print("mean Claude rating when nothing", w["mean_claude_rating_when_nothing"], "otherwise", w["mean_claude_rating_otherwise"], "| people:", w["mean_people_rating_when_nothing"], w["mean_people_rating_otherwise"], "| 'nothing' as a not-funny call:", w["accuracy_of_nothing_as_a_not_funny_call"])
print("yes/no:", out["yes_or_no"])
for k, v in out["names_what_people_named"]["groups"].items():
    print(f"names what people named, {k}: {v['share_matching']} of {v['images']} | chance {v['chance_from_shuffled_descriptions']}")
print("rating error by match:", out["rating_error_by_match_among_funny"])
print("pairs:", json.dumps(out["pairs"], indent=0)[:900])
for k in ("claude_rated_much_higher_than_people", "claude_rated_much_lower_than_people"):
    print(k)
    for r in out["largest_misses"][k][:6]:
        print("   ", r["image"], "people", r["people"], "claude", r["claude"], "|", r["claude_description"], "| people's words:", r["peoples_words"], "| edited" if r["edited_copy"] else "")
for k, v in out["fade_in"].items():
    print(k, v["ratings"], v["largest_single_step"])
