"""Write the report's tables as LaTeX from the JSON files in out/.

Run after the analysis scripts (see README.md):
  humor-interim/.venv/bin/python humor-interim/report-analysis/make_paper_tables.py
Writes report-analysis/out/tables/*.tex.

Numbers that are not computed in this folder are typed in below with their source: the HumorDB
paper's Table 3.

Opus 5.5 is the Dec 14 run asked the same way as the GPT models. Three tables that came from the earlier
Opus run with 24 rated examples are no longer made: tab_descriptions (its joke descriptions),
tab_practice (its practice round on 240 validation images) and the description column of tab_misses.
Their last versions are kept in out/tables/retired_old_opus_with_examples/.
"""
import json
import math
import re
from decimal import ROUND_HALF_UP, Decimal

import pandas as pd

from common import OUT, ROOT

J = lambda name: json.loads((OUT / f"{name}.json").read_text())
N, Y, SEP, CAL, GPT, LAY, RC, BLUR, SIM = (J(n) for n in ("paper_numbers", "yardsticks", "label_separation", "calibration", "gpt_runs", "layerwise", "ridge_curve",
                                                           "blur_control", "straight_line_rater"))
T = OUT / "tables"
T.mkdir(exist_ok=True)
runs, data = N["runs"], N["dataset"]
HEAD = "% made by report-analysis/make_paper_tables.py"


def f2(x):
    """Two decimals, without rounding a rounded number.
    The result files keep three decimals. A stored value such as 0.365 could have been 0.3649 or 0.3653,
    so rounding it again to two decimals can be off by 0.01. Such values are printed with all three decimals."""
    thousandths = abs(x) * 1000
    if abs(thousandths - round(thousandths)) < 1e-6 and round(thousandths) % 10 == 5:
        return f"{x:.3f}"
    return f"{x:.2f}"


def ci(d, k=3):
    if k == 2:
        return f"{f2(d['value'])} [{f2(d['interval'][0])}, {f2(d['interval'][1])}]"
    return f"{d['value']:.{k}f} [{d['interval'][0]:.{k}f}, {d['interval'][1]:.{k}f}]"


def pct(d, k=1):
    return f"{100 * d['value']:.{k}f} [{100 * d['interval'][0]:.{k}f}, {100 * d['interval'][1]:.{k}f}]"


def math_signs(line):
    """Print a true minus (or plus) sign before a number instead of a text hyphen."""
    line = re.sub(r"(?<![A-Za-z0-9$\\{}^.])-(?=\d)", "$-$", line)
    return re.sub(r"(?<![A-Za-z0-9$\\{}^.])\+(?=\d)", "$+$", line)


def write(name, lines):
    (T / f"{name}.tex").write_text("\n".join([HEAD, *[math_signs(l) for l in lines], ""]))
    print("wrote", f"{name}.tex")


LABEL = {
    "CLIP + ridge": "CLIP readout",
    "SigLIP 2 + ridge": "SigLIP 2 readout",
    "GPT-6.1 Terra (no reasoning)": "GPT-6.1 Terra, no reasoning",
    "GPT-6.1 Terra (medium reasoning)": "GPT-6.1 Terra, medium reasoning",
    "GPT-6.2 Sol": "GPT-6.2 Sol, medium reasoning",
    "Claude Opus 5.5": "Opus 5.5",
}

SHORT = {
    "CLIP + ridge": "CLIP readout",
    "SigLIP 2 + ridge": "SigLIP 2 readout",
    "GPT-6.1 Terra (no reasoning)": "Terra, no reasoning",
    "GPT-6.1 Terra (medium reasoning)": "Terra, medium reasoning",
    "GPT-6.2 Sol": "Sol, medium reasoning",
    "Claude Opus 5.5": "Opus 5.5",
}


def whole_pct(share):
    """A share (0 to 1) as a whole percent, rounding halves up (0.885 gives 89, not 88)."""
    return int((Decimal(str(share)) * 100).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def z(x, k=2):
    """Format a number without a negative zero."""
    t = f2(x) if k == 2 else f"{x:.{k}f}"
    return t[1:] if t.startswith("-") and float(t) == 0 else t


# ---------------- the dataset ----------------
rows = []
for split, name in (("train", "Train"), ("validation", "Validation"), ("test", "Test")):
    d = data[split]
    pairs = {"train": 752, "validation": 273, "test": data["test_pairs"]["pairs"]}[split]   # pairs with both images in the release (out/dataset_checks.json)
    rows.append(f"{name} & {d['images']:,} & {d['funny']:,} & {d['not_funny']:,} & {d['edited_copies']:,} & {pairs:,} & {f2(d['rating_mean'])} & {f2(d['rating_sd'])} \\\\")
total = lambda k: sum(data[s][k] for s in ("train", "validation", "test"))
write("tab_dataset", ["\\begin{tabular}{lrrrrrrr}", "\\toprule", "Split & Images & Funny & Not funny & Edited copies & Pairs & Mean rating & SD \\\\", "\\midrule", *rows, "\\midrule",
                      f"All & {total('images'):,} & {total('funny'):,} & {total('not_funny'):,} & {total('edited_copies'):,} & {752 + 273 + data['test_pairs']['pairs']:,} & & \\\\",
                      "\\bottomrule", "\\end{tabular}"])
c = data["test"]["label_by_edit"]
write("tab_label_by_edit", ["\\begin{tabular}{lrr}", "\\toprule", " & People said funny & People said not funny \\\\", "\\midrule",
                            f"Unedited image & {c['unedited and funny']} & {c['unedited and not funny']} \\\\", f"Edited copy & {c['edited and funny']} & {c['edited and not funny']} \\\\",
                            "\\bottomrule", "\\end{tabular}"])

# ---------------- main results ----------------
b = N["baseline_training_mean"]
lines = ["\\begin{tabular}{lcccccc}", "\\toprule",
         " & & & RMSE after & & & SD of \\\\", "Method & MAE & RMSE & rescaling & Pearson $r$ & Spearman $\\rho$ & ratings \\\\", "\\midrule",
         "\\multicolumn{7}{l}{\\emph{Yardsticks that never look at the image}} \\\\",
         f"Training-mean baseline & {b['mae']['value']:.3f} & {b['rmse']['value']:.3f} & & n/a & n/a & 0 \\\\"]
for name, o in Y["one_fact_predictors"].items():
    yard_label = {"Edited copy or not": "Edited-or-not yardstick", "Funny label only": "Funny-label yardstick"}.get(name.replace(' (one fact)', ''), name.replace(' (one fact)', ''))
    lines.append(f"{yard_label} & {o['mae']['value']:.3f} & {o['rmse']['value']:.3f} & & {ci(o['pearson_r'])} & {o['spearman_rho']:.3f} & {f2(o['sd'])} \\\\")
lines += ["\\midrule", "\\multicolumn{7}{l}{\\emph{Our runs}} \\\\"]
for name, label in LABEL.items():
    r = runs[name]
    rescaled = CAL["rescaling"]["runs"][name]["cross_validated"]["rmse"]["value"]
    lines.append(f"{label} & {r['mae']['value']:.3f} & {r['rmse']['value']:.3f} & {rescaled:.3f} & {ci(r['pearson_r'])} & {r['spearman_rho']['value']:.3f} & {f2(r['sd'])} \\\\")
pc = Y["peoples_comparison_score"]
lines += ["\\midrule", "\\multicolumn{7}{l}{\\emph{People}} \\\\",
          f"Mean ratings (the target) & & & & & & {f2(N['people']['sd'])} \\\\",
          f"Comparison score, a second measure & & & & {ci(pc['r_with_mean_rating_all'])} & {pc['spearman_with_mean_rating_all']['value']:.3f} & \\\\",
          "\\midrule", "\\multicolumn{7}{l}{\\emph{Reported in the HumorDB paper for the same test split (its Table 3)}} \\\\",
          "LLaVA, fine-tuned with word descriptors & & 1.68 $\\pm$ 0.28 & & & & \\\\", "ViT-G/14, fine-tuned & & 1.76 $\\pm$ 0.08 & & & & \\\\",
          "Gemini 1.5 Flash, zero-shot & & 2.06 & & & & \\\\", "GPT-4o, zero-shot & & 2.61 & & & & \\\\", "``Humans'' row (how computed: not stated) & & 2.72 $\\pm$ 0.88 & & & & \\\\",
          "\\bottomrule", "\\end{tabular}"]
write("tab_main", lines)

# ---------------- the GPT runs: effort, reasoning tokens, and a second run ----------------
tok = GPT["reasoning_tokens"]
two = GPT["two_runs_of_the_same_setting"]
lines = ["\\begin{tabular}{llccccc}", "\\toprule",
         " & & & & & Reasoning tokens & $r$ between \\\\", "Model and reasoning effort & Run & MAE & RMSE & Pearson $r$ & (images with any) & the two runs \\\\", "\\midrule"]
for name in ("GPT-6.1 Terra (no reasoning)", "GPT-6.1 Terra (medium reasoning)", "GPT-6.2 Sol"):
    a, s = GPT["api_runs"][name], GPT["second_runs_through_codex"][name]
    k = tok[name]
    lines.append(f"{LABEL[name]} & API & {a['mae']:.3f} & {a['rmse']:.3f} & {a['pearson_r']:.3f} & {k['total']:,} ({k['images_with_any']}) & \\\\")
    lines.append(f" & Codex & {s['mae']:.3f} & {s['rmse']:.3f} & {s['pearson_r']:.3f} & not logged & {ci(two[name]['pearson_r_between_the_runs'])} \\\\")
a, k = GPT["api_runs"]["GPT-6.2 Sol (high reasoning)"], tok["GPT-6.2 Sol (high reasoning)"]
lines += [f"GPT-6.2 Sol, high reasoning & API & {a['mae']:.3f} & {a['rmse']:.3f} & {a['pearson_r']:.3f} & {k['total']:,} ({k['images_with_any']}) & \\\\", "\\bottomrule", "\\end{tabular}"]
write("tab_gpt_runs", lines)

# ---------------- funny or not, and correlations inside groups ----------------
lines = ["\\begin{tabular}{lcccccc}", "\\toprule",
         " & \\multicolumn{3}{c}{Funny or not} & \\multicolumn{3}{c}{Pearson $r$ with people's mean rating} \\\\", "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
         " & top half & AUC, & AUC, unedited & funny & unedited & edited \\\\", "Ratings & (\\%) & all images & images only & images & images & copies \\\\", "\\midrule"]
p = SEP["ratings"]["People's own mean rating"]
lines.append(f"People's own mean rating & {100 * p['funny_or_not_accuracy_top_half']['value']:.1f} & {ci(p['auc_all_images'])} & {ci(p['auc_unedited_images_only'])} & & & \\\\")
lines.append(f"People's comparison score & & {ci(pc['auc_for_funny_label_all'])} & {ci(pc['auc_for_funny_label_unedited'])} & {f2(pc['r_with_mean_rating_funny']['value'])} & {f2(pc['r_with_mean_rating_unedited']['value'])} & {f2(pc['r_with_mean_rating_edited']['value'])} \\\\")
lines.append("\\midrule")
for name, label in LABEL.items():
    s, r, y = SEP["ratings"][name], runs[name], Y["runs"][name]
    lines.append(f"{SHORT[name]} & {100 * s['funny_or_not_accuracy_top_half']['value']:.1f} & {ci(s['auc_all_images'])} & {ci(s['auc_unedited_images_only'])} & "
                 f"{ci(r['r_among_funny'], 2)} & {ci(y['r_unedited_images'], 2)} & {f2(y['r_edited_copies']['value'])} \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("tab_funny", lines)

# ---------------- the edited pairs ----------------
tp = data["test_pairs"]
lines = ["\\begin{tabular}{lccccc}", "\\toprule",
         " & Mean drop & Drop in the & Original rated & Same direction & Drops vs. people's \\\\", "Ratings & (points) & run's own SDs & higher (\\%) & as people (\\%) & drops (Spearman) \\\\", "\\midrule",
         f"People's mean rating & {ci(tp['people_mean_drop'], 2)} & {f2(Y['people']['mean_drop_in_own_sds'])} & {100 * tp['people_original_rated_higher_share']:.1f} & & \\\\",
         f"People's comparison score & & & {100 * pc['pair_original_higher_share']:.1f} & & {ci(pc['pair_drops_vs_rating_drops_spearman'], 2)} \\\\",
         "Always the original & & & 100 & 85.7 & \\\\", "\\midrule"]
for name, label in LABEL.items():
    r, y = runs[name], Y["runs"][name]
    lines.append(f"{SHORT[name]} & {ci(r['pair_mean_drop'], 2)} & {f2(y['mean_drop_in_own_sds'])} & {100 * r['pair_original_rated_higher_share']['value']:.1f} & "
                 f"{100 * r['pair_direction_agrees_with_people_share']:.1f} & {ci(r['pair_drops_vs_people_spearman'], 2)} \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("tab_pairs", lines)

# ---------------- appendix: the blur control ----------------
lines = ["\\begin{tabular}{llcccc}", "\\toprule", " & Readout & & Rated lower & & Original still \\\\", "Encoder & fitted on & Change & (\\% of pairs) & Mean drop & higher (\\%) \\\\", "\\midrule"]
for enc, blocks in BLUR["encoders"].items():
    for readout, v in blocks.items():
        short = "all training images" if readout.startswith("main") else "unedited images only"
        e = v["real_edit"]
        lines.append(f"{enc.replace(' + ridge', '')} & {short} & joke edited out & {whole_pct(e['share_of_pairs_rated_lower']['value'])} & {ci(e['mean_drop'], 2)} & \\\\")
        for radius, x in v["blur_of_original"].items():
            lines.append(f" & & blur, {radius.replace('radius ', '')} & {whole_pct(x['share_of_pairs_rated_lower']['value'])} & {ci(x['mean_drop'], 2)} & {whole_pct(x['both_blurred_original_still_higher_share']['value'])} \\\\")
    lines.append("\\midrule")
lines = lines[:-1] + ["\\bottomrule", "\\end{tabular}"]
write("tab_blur", lines)

# ---------------- appendix: choosing the ridge penalty ----------------
a = pd.read_csv(ROOT / "daniel-repo/outputs/metrics/siglip2_ridge_alpha_search.csv")
write("tab_alpha", ["\\begin{tabular}{l" + "c" * len(a) + "}", "\\toprule", "$\\alpha$ & " + " & ".join(f"$10^{{{int(round(math.log10(v)))}}}$" for v in a.alpha) + " \\\\", "\\midrule",
                    "Training RMSE & " + " & ".join(f"{v:.3f}" for v in a.train_rmse) + " \\\\", "Validation RMSE & " + " & ".join(f"{v:.3f}" for v in a.val_rmse) + " \\\\",
                    "\\bottomrule", "\\end{tabular}"])

# ---------------- appendix: differences between runs ----------------
short = {"CLIP + ridge": "CLIP", "SigLIP 2 + ridge": "SigLIP 2", "GPT-6.1 Terra (no reasoning)": "Terra (none)", "GPT-6.1 Terra (medium reasoning)": "Terra (medium)", "GPT-6.2 Sol": "Sol", "Claude Opus 5.5": "Opus"}
lines = ["\\begin{tabular}{lcccc}", "\\toprule", "First run minus second run & Pearson $r$ & RMSE & MAE & $r$ survives Holm \\\\", "\\midrule"]
for key, v in CAL["pairwise"]["pairs"].items():
    first, second = key.split(" minus ")
    star = lambda d: ci(d) + ("*" if d["interval_excludes_zero"] else "")
    lines.append(f"{short[first]} minus {short[second]} & {star(v['pearson_r'])} & {star(v['rmse'])} & {star(v['mae'])} & {'yes' if v['pearson_r']['holm_p_45'] < 0.05 else 'no'} \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("tab_pairwise", lines)

# ---------------- appendix: readouts from each layer of SigLIP 2 ----------------
lines = ["\\begin{tabular}{lcccccc}", "\\toprule",
         " & & $r$, edit status & & \\multicolumn{3}{c}{Share of the rise in the steepest fifth} \\\\", "\\cmidrule(lr){5-7}",
         "Layer & Test $r$ & held fixed & Test RMSE & humor readout & shuffled readouts & features, no readout \\\\", "\\midrule"]
for row in LAY["table"]:
    name = row["layer"].replace("layer ", "").replace(" (patch embedding)", " (patches)").replace("final pooled", "pooled")
    name = name.split(" (block")[0] if "(block" in name else name
    hs = f"{f2(row['humor_share'])}" if row["humor_share"] is not None else ""
    ss = f"{f2(row['shuffled_share'])} [{f2(row['shuffled_middle_95pct'][0])}, {f2(row['shuffled_middle_95pct'][1])}]" if row["shuffled_share"] is not None else ""
    lines.append(f"{name} & {z(row['test_r'])} [{z(row['test_r_interval'][0])}, {z(row['test_r_interval'][1])}] & {z(row['test_r_within_edit_status'])} & {f2(row['test_rmse'])} & {hs} & {ss} & {f2(row['path_share'])} \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("tab_layers", lines)

# ---------------- appendix: how much labelled data the readout needs ----------------
lc = RC["learning_curve"]
lines = ["\\begin{tabular}{rcccccc}", "\\toprule", "Training & \\multicolumn{2}{c}{SigLIP 2} & \\multicolumn{2}{c}{CLIP} & \\multicolumn{2}{c}{Both encoders joined} \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}", "images & RMSE & $r$ & RMSE & $r$ & RMSE & $r$ \\\\", "\\midrule"]
for size in ("25", "50", "100", "200", "400", "800", "1600", "2136"):
    cells = []
    for enc in ("SigLIP 2", "CLIP", "SigLIP 2 and CLIP joined"):
        v = lc[enc][size]
        rm, rr = v["test_rmse"], v["test_r"]
        if isinstance(rm, dict) and rm.get("sd") is not None and size != "2136":
            cells += [f"{f2(rm['mean'])} ({f2(rm['sd'])})", f"{f2(rr['mean'])} ({f2(rr['sd'])})"]
        else:
            cells += [f"{(rm['mean'] if isinstance(rm, dict) else rm):.3f}", f"{(rr['mean'] if isinstance(rr, dict) else rr):.3f}"]
    lines.append(f"{int(size):,} & " + " & ".join(cells) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("tab_learning", lines)

# ---------------- appendix: the straight-line rater ----------------
lines = ["\\begin{tabular}{lcccc}", "\\toprule", " & Real $r$ among & \\multicolumn{3}{c}{Straight-line rater, mean [95\\% range], by SD of one person's rating} \\\\", "\\cmidrule(lr){3-5}",
         "Run & funny images & 2.0 & 2.5 & 3.0 \\\\", "\\midrule"]
for name, label in LABEL.items():
    cells = []
    for level in ("2.0", "2.5", "3.0"):
        s = SIM["simulations"][f"one person's rating SD {level}"]["straight_line_rater"].get(name)
        cells.append(f"{f2(s['r_funny']['simulated_mean'])} [{f2(s['r_funny']['simulated_95_range'][0])}, {f2(s['r_funny']['simulated_95_range'][1])}]" if s else "not possible")
    lines.append(f"{SHORT[name]} & {SIM['observed']['runs'][name]['r_funny']:.3f} & " + " & ".join(cells) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("tab_straight_line", lines)

# ---------------- appendix: where Opus 5.5's rating was furthest from people's ----------------
def tex(s):
    for a, b in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("#", "\\#"), ("_", "\\_"), ("$", "\\$")):
        s = s.replace(a, b)
    return s


lines = ["\\begin{tabular}{lllccp{4.0cm}}", "\\toprule", "Image & Version & People's label & People & Opus 5.5 & Words people wrote \\\\", "\\midrule"]
for block, title in (("opus_rated_much_higher_than_people", "Opus 5.5 rated it much higher than people"), ("opus_rated_much_lower_than_people", "Opus 5.5 rated it much lower than people")):
    lines.append(f"\\multicolumn{{6}}{{l}}{{\\emph{{{title}}}}} \\\\")
    for r in N["opus_largest_misses"][block][:5]:
        words = ", ".join(dict.fromkeys(w.lower() for w in r["peoples_words"])) or "(none)"
        lines.append(f"{tex(r['image'].replace('.jpg', ''))} & {'edited copy' if r['edited_copy'] else 'unedited'} & {'funny' if r['people_said_funny'] else 'not funny'} & {r['people']:.1f} & {r['opus']:.1f} & {tex(words)} \\\\")
    lines.append("\\midrule")
lines = lines[:-1] + ["\\bottomrule", "\\end{tabular}"]
write("tab_misses", lines)
