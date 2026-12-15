"""Draw the report's figures that use the main runs (the data figure, the methods diagram,
the scatter plots, the edited-pair figure and the fade-in example).

Every figure is designed at the report's text width (5.5 inches) with 8 pt Arial text, and is
saved as a vector PDF plus a PNG preview in report-analysis/out/.
Colors: blue = the two ridge readouts, orange = the frontier models, black = people,
gray = controls and reference lines.

Run from anywhere, after paper_numbers.py and blur_control.py:
  humor-interim/.venv/bin/python humor-interim/report-analysis/make_paper_figures.py
"""
import io
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from matplotlib.patches import FancyArrowPatch, Rectangle
from PIL import Image

from common import BLACK, BLUE, COLOR, GRAY, OPUS_FADE, ORANGE, OUT, ROOT, SHORT, load

plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
WIDTH = 5.5
D = load()
NUM = json.loads((OUT / "paper_numbers.json").read_text())
people, pairs, rows = D["people"], D["pairs"], D["rows"]
row_of = dict(zip(rows.filename, rows["index"]))
test_images = pq.read_table(ROOT / "pairs/sources/test.parquet", columns=["image"])["image"]
ORDER = list(D["ratings"])          # CLIP, SigLIP 2, Terra (none), Terra (medium), Sol, Opus 5.5


def photo(name):
    return Image.open(io.BytesIO(test_images[int(row_of[name])].as_py()["bytes"])).convert("RGB")


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=220)
    plt.close(fig)
    print("saved", name)


def strip(fig, images, left, right, bottom, height_in, gap=0.06, labels=None, frame=True):
    """Place images in a row with a common height, widths following each image's shape.

    left and right are in inches from the figure's left edge; bottom is in inches from the
    bottom. Returns the x centers (inches) so that labels can be added.
    """
    W, H = fig.get_size_inches()
    shapes = [im.size[0] / im.size[1] for im in images]
    widths = np.array(shapes) * height_in
    scale = min(1.0, (right - left - gap * (len(images) - 1)) / widths.sum())
    widths, h = widths * scale, height_in * scale
    x = left + ((right - left) - (widths.sum() + gap * (len(images) - 1))) / 2
    centers = []
    for k, (im, w) in enumerate(zip(images, widths)):
        ax = fig.add_axes([x / W, bottom / H, w / W, h / H])
        ax.imshow(im)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(frame); s.set_linewidth(0.5)
        if labels:
            fig.text((x + w / 2) / W, (bottom - 0.03) / H, labels[k], ha="center", va="top", fontsize=7.5)
        centers.append(x + w / 2)
        x += w + gap
    return centers, h


# ---------------- Figure: three pairs and one fade ----------------
PAIRS = [("F20.jpg", "FM110.jpg"), ("O1229.jpg", "M379.jpg"), ("F251.jpg", "FM313.jpg")]   # dog in a ghost sheet, goldfish with a shark fin, dog looking through a wall
fig = plt.figure(figsize=(WIDTH, 2.75))
Wd, Hd = fig.get_size_inches()
# Panel a: all six images at one height, the two images of a pair close together.
six = [photo(n) for pair in PAIRS for n in pair]
shape = np.array([im.size[0] / im.size[1] for im in six])
inner, outer, pad = 0.04, 0.24, 0.12
height = (WIDTH - 2 * pad - 3 * inner - 2 * outer) / shape.sum()
x = pad
for k, im in enumerate(six):
    w = shape[k] * height
    ax = fig.add_axes([x / Wd, 1.62 / Hd, w / Wd, height / Hd])
    ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.5)
    name = PAIRS[k // 2][k % 2]
    fig.text((x + w / 2) / Wd, (1.62 - 0.03) / Hd, ("original" if k % 2 == 0 else "joke edited out") + f"\npeople: {people[row_of[name]]:.1f}", ha="center", va="top", fontsize=7.5, linespacing=1.2)
    x += w + (inner if k % 2 == 0 else outer)
fig.text(0.0, 2.72 / Hd, "a", fontsize=10, fontweight="bold", va="top")
fig.text(0.0, 1.22 / Hd, "b", fontsize=10, fontweight="bold", va="top")
edited, original = np.asarray(photo("FM110.jpg"), float), np.asarray(photo("F20.jpg"), float)
steps = [0, 0.25, 0.5, 0.75, 1.0]
frames = [Image.fromarray(((1 - t) * edited + t * original).round().astype(np.uint8)) for t in steps]
strip(fig, frames, 0.45, WIDTH - 0.45, 0.2, 0.86, gap=0.08, labels=[f"{int(t * 100)}% of the original" for t in steps])
save(fig, "fig_data")


# ---------------- Figure: the two approaches ----------------
fig = plt.figure(figsize=(WIDTH, 2.35))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, WIDTH); ax.set_ylim(0, 2.35); ax.axis("off")


def box(x, y, w, h, title, lines, color):
    ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=color, linewidth=1.0))
    ax.text(x + w / 2, y + h - 0.07, title, ha="center", va="top", fontsize=8, fontweight="bold")
    ax.text(x + w / 2, y + h - 0.25, "\n".join(lines), ha="center", va="top", fontsize=7.5, linespacing=1.25)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=7, linewidth=0.8, color=BLACK, shrinkA=0, shrinkB=0))


img = photo("F20.jpg")
side = 0.74
aximg = fig.add_axes([0.02 / WIDTH, (1.175 - side * img.size[1] / img.size[0] / 2) / 2.35, side / WIDTH, side * img.size[1] / img.size[0] / 2.35])
aximg.imshow(img); aximg.set_xticks([]); aximg.set_yticks([])
for s in aximg.spines.values():
    s.set_visible(True); s.set_linewidth(0.5)
ax.text(0.02 + side / 2, 1.175 - side * img.size[1] / img.size[0] / 2 - 0.05, "test image", ha="center", va="top", fontsize=7.5)
top, bot, h = 1.42, 0.12, 0.80
box(1.02, top, 0.98, h, "Frozen encoder", ["SigLIP 2 or CLIP", "weights never", "changed"], BLUE)
box(2.18, top, 0.92, h, "Embedding", ["768 numbers", "(SigLIP 2) or", "512 (CLIP)"], BLUE)
box(3.28, top, 1.12, h, "Ridge readout", ["fitted on 2,136 rated", "training images;", "penalty chosen on", "703 validation images"], BLUE)
box(1.02, bot, 3.38, h, "Frontier model asked for a rating", ["GPT-6.1 Terra, GPT-6.2 Sol and Opus 5.5:",
                                                                "the same instruction and the image,",
                                                                "one image per request, no examples;",
                                                                "the reply is one number."], ORANGE)
box(4.62, 0.72, 0.86, 0.92, "Scored", ["against people's", "mean rating on", "the 706 test", "images"], BLACK)
ymid = 1.175
arrow(0.80, ymid + 0.12, 1.02, top + h / 2); arrow(0.80, ymid - 0.12, 1.02, bot + h / 2)
arrow(2.00, top + h / 2, 2.18, top + h / 2); arrow(3.10, top + h / 2, 3.28, top + h / 2)
arrow(4.40, top + h / 2, 4.62, 1.45); arrow(4.40, bot + h / 2, 4.62, 0.92)
save(fig, "fig_approaches")


# ---------------- Figure: every run against people, image by image ----------------
fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.75), sharex=True, sharey=True)
for ax, name in zip(axes.ravel(), ORDER):
    p = D["ratings"][name]
    ax.plot([1, 10], [1, 10], color=GRAY, linewidth=0.7, zorder=1)
    e = D["edited"]
    ax.scatter(people[e], p[e], s=5, facecolors="none", edgecolors=COLOR[name], linewidths=0.35, alpha=0.6, zorder=2)
    ax.scatter(people[~e], p[~e], s=4, color=COLOR[name], alpha=0.45, linewidths=0, zorder=3)
    n = NUM["runs"][name]
    ax.text(0.04, 0.97, f"{SHORT[name]}\nr = {n['pearson_r']['value']:.2f}, RMSE {n['rmse']['value']:.2f}\nSD of ratings {n['sd']:.2f}", transform=ax.transAxes, va="top", fontsize=7.5, linespacing=1.3)
    ax.set_xlim(0.6, 10.4); ax.set_ylim(0.6, 10.4); ax.set_xticks([2, 4, 6, 8, 10]); ax.set_yticks([2, 4, 6, 8, 10]); ax.set_aspect("equal")
axes[0, 0].text(0.98, 0.03, "filled: unedited image\nopen: edited copy", transform=axes[0, 0].transAxes, ha="right", va="bottom", fontsize=7.5, linespacing=1.2)
for ax in axes[1]:
    ax.set_xlabel("People's mean rating")
for ax in axes[:, 0]:
    ax.set_ylabel("Run's rating")
fig.tight_layout(pad=0.4, w_pad=0.6, h_pad=0.6)
save(fig, "fig_scatter")


# ---------------- Figure: the joke edited out, and the blur control ----------------
BLUR = json.loads((OUT / "blur_control.json").read_text())
YARD = json.loads((OUT / "yardsticks.json").read_text())
fig = plt.figure(figsize=(WIDTH, 2.6))
gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.15], left=0.16, right=0.995, bottom=0.24, top=0.93, wspace=0.42)
names = ORDER[::-1]
ax = fig.add_subplot(gs[0])
y = np.arange(len(names))
for k, name in enumerate(names):
    v = NUM["runs"][name]["pair_mean_drop"]
    ax.barh(k, v["value"], color=COLOR[name], height=0.62)
    ax.plot(v["interval"], [k, k], color=BLACK, linewidth=0.9)
    ax.text(v["interval"][1] + 0.08, k, f"{YARD['runs'][name]['mean_drop_in_own_sds']:.2f} SD", va="center", fontsize=7.5)
pv = NUM["dataset"]["test_pairs"]["people_mean_drop"]
ax.barh(len(names), pv["value"], color=BLACK, height=0.62)
ax.plot(pv["interval"], [len(names)] * 2, color=GRAY, linewidth=0.9)
ax.text(pv["interval"][1] + 0.08, len(names), f"{YARD['people']['mean_drop_in_own_sds']:.2f} SD", va="center", fontsize=7.5)
ax.set_yticks(list(y) + [len(names)]); ax.set_yticklabels([SHORT[n] for n in names] + ["People"])
ax.set_xlabel("Mean drop in rating, points\n(beside each bar: in own SDs)"); ax.set_xlim(0, 4.3)
ax.set_title("a", loc="left", fontsize=10, fontweight="bold", x=-0.62, y=0.97)
ax = fig.add_subplot(gs[1])
for k, name in enumerate(names):
    v = NUM["runs"][name]["pair_drops_vs_people_spearman"]
    ax.barh(k, v["value"], color=COLOR[name], height=0.62)
    ax.plot(v["interval"], [k, k], color=BLACK, linewidth=0.9)
ax.set_yticks(list(y) + [len(names)]); ax.set_yticklabels([""] * (len(names) + 1)); ax.set_ylim(-0.6, len(names) + 0.6)
ax.set_xlabel("Rank correlation of the run's\ndrops with people's drops"); ax.set_xlim(0, 0.62)
ax.set_title("b", loc="left", fontsize=10, fontweight="bold", x=-0.12, y=0.97)
fig.axes[0].set_ylim(-0.6, len(names) + 0.6)
ax = fig.add_subplot(gs[2])
shades = ["#1f77b4", "#D0D0D0", "#A8A8A8", "#7A7A7A"]
labels = ["joke edited out", "blur 0.6 px", "blur 1.2 px", "blur 2 px"]
for g, enc in enumerate(["SigLIP 2 + ridge", "CLIP + ridge"]):
    b = BLUR["encoders"][enc]["main readout (all training images)"]
    items = [b["real_edit"]["mean_drop"]] + [b["blur_of_original"][f"radius {r} px"]["mean_drop"] for r in (0.6, 1.2, 2.0)]
    for j, it in enumerate(items):
        x = g + (j - 1.5) * 0.2
        ax.bar(x, it["value"], width=0.18, color=shades[j], label=labels[j] if g == 0 else None)
        ax.plot([x, x], it["interval"], color=BLACK, linewidth=0.9)
ax.set_xticks([0, 1]); ax.set_xticklabels(["SigLIP 2", "CLIP"]); ax.set_ylabel("Mean drop in rating"); ax.set_ylim(0, 1.85); ax.set_yticks([0, 0.5, 1.0, 1.5])
ax.legend(fontsize=7.5, loc="upper left", handlelength=1.0, borderaxespad=0.1, labelspacing=0.25)
ax.set_title("c", loc="left", fontsize=10, fontweight="bold", x=-0.3, y=0.97)
save(fig, "fig_pairs")


# ---------------- Figure: one joke faded back in, every model ----------------
k_pair = int(np.where(pairs.original_filename.values == "F20.jpg")[0][0])
fig = plt.figure(figsize=(WIDTH, 2.9))
strip(fig, frames, 0.55, 3.75, 2.02, 0.74, gap=0.06, labels=[f"{int(t * 100)}%" for t in steps])
ax = fig.add_axes([0.085, 0.13, 0.60, 0.47])
x21 = np.linspace(0, 100, 21)
sig = np.load(ROOT / "artem-tests/fade_in_curves.npz", allow_pickle=True)
clip = np.load(ROOT / "all-models/fade_clip.npz", allow_pickle=True)
ax.plot(x21, sig["scores"][k_pair, 0], color=BLUE, linewidth=1.4, label="SigLIP 2 readout")
ax.plot(x21, clip["scores"][int(np.where(clip["original"] == "F20.jpg")[0][0]), 0], color=BLUE, linewidth=1.4, linestyle="--", label="CLIP readout")
cl = pd.read_csv(OPUS_FADE)                                   # Opus 5.5 asked like the GPT models, on the same faded image files
cl = cl[cl.original == "F20.jpg"].sort_values("percent_faded_in")
assert len(cl) == 11
ax.plot(cl.percent_faded_in, cl.rating, color=ORANGE, linewidth=1.1, marker="o", markersize=3, label="Opus 5.5")
for f, lab, ls, mk in [("fade_openai_gpt-6.2-sol_effort-medium_zeroshot_codex.csv", "GPT-6.2 Sol", "--", "s"), ("fade_openai_gpt-6.1-terra_effort-medium_zeroshot_codex.csv", "GPT-6.1 Terra (medium)", ":", "^")]:
    g = pd.read_csv(ROOT / "all-models" / f)
    g = g[g.original == "F20.jpg"].sort_values("percent_faded_in")
    ax.plot(g.percent_faded_in, g.rating, color=ORANGE, linewidth=1.1, linestyle=ls, marker=mk, markersize=3, label=lab)
ax.set_xlabel("Share of the original mixed in (%)"); ax.set_ylabel("Rating"); ax.set_xlim(-2, 102); ax.set_ylim(0.6, 8.2); ax.set_xticks([0, 25, 50, 75, 100])
ax.axhline(people[row_of["F20.jpg"]], color=BLACK, linewidth=0.6, linestyle=":"); ax.axhline(people[row_of["FM110.jpg"]], color=BLACK, linewidth=0.6, linestyle=":")
ax.text(101, people[row_of["F20.jpg"]] + 0.1, "people, original", ha="right", va="bottom", fontsize=7.5)
ax.text(101, people[row_of["FM110.jpg"]] + 0.1, "people, edited", ha="right", va="bottom", fontsize=7.5)
ax.legend(fontsize=7.5, loc="center left", bbox_to_anchor=(1.02, 0.5), handlelength=2.2, labelspacing=0.4)
save(fig, "fig_fade_example")


# ---------------- Figure: funny or not, with people's own rating as the yardstick ----------------
SEP = json.loads((OUT / "label_separation.json").read_text())
SIM = json.loads((OUT / "straight_line_rater.json").read_text())
sim = SIM["simulations"]["one person's rating SD 2.5"]["straight_line_rater"]
fig = plt.figure(figsize=(WIDTH, 2.9))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1], left=0.185, right=0.995, bottom=0.22, top=0.93, wspace=0.16)
names = ORDER[::-1]
PC = YARD["peoples_comparison_score"]
people_rows = [("People's own\nrating", SEP["ratings"]["People's own mean rating"]["auc_all_images"], SEP["ratings"]["People's own mean rating"]["auc_unedited_images_only"], None),
               ("People's\ncomparison score", PC["auc_for_funny_label_all"], PC["auc_for_funny_label_unedited"], PC["r_with_mean_rating_funny"])]
n_rows = len(names) + len(people_rows)
ticklabels = [SHORT[n] for n in names] + [r[0] for r in people_rows]
for col, (key, xlabel) in enumerate([("auc_all_images", "Funny or not, all test images\n(area under the ROC curve)"),
                                     ("auc_unedited_images_only", "Funny or not, unedited\nimages only")]):
    ax = fig.add_subplot(gs[col])
    for k, name in enumerate(names):
        v = SEP["ratings"][name][key]
        ax.barh(k, v["value"] - 0.5, left=0.5, color=COLOR[name], height=0.62)
        ax.plot(v["interval"], [k, k], color=BLACK, linewidth=0.9)
    for j, row in enumerate(people_rows):
        v = row[1 + col]
        ax.barh(len(names) + j, v["value"] - 0.5, left=0.5, color=BLACK if j == 0 else "#555555", height=0.62)
        ax.plot(v["interval"], [len(names) + j] * 2, color=GRAY, linewidth=0.9)
    ax.axvline(0.5, color=GRAY, linewidth=0.7)
    ax.set_xlim(0.4, 1.0); ax.set_xticks([0.5, 0.75, 1.0]); ax.set_xticklabels(["0.5\n(chance)", "0.75", "1"])
    ax.set_ylim(-0.6, n_rows - 0.4); ax.set_yticks(range(n_rows))
    ax.set_yticklabels(ticklabels if col == 0 else [""] * n_rows)
    ax.set_xlabel(xlabel)
    ax.set_title("ab"[col], loc="left", fontsize=10, fontweight="bold", x=-0.62 if col == 0 else -0.06, y=0.97)
ax = fig.add_subplot(gs[2])
for k, name in enumerate(names):
    sm = sim[name]["r_funny"]
    ax.plot(sm["simulated_95_range"], [k, k], color="#C8C8C8", linewidth=7, solid_capstyle="butt")
    ax.plot([sm["simulated_mean"]] * 2, [k - 0.3, k + 0.3], color=GRAY, linewidth=1.0)
    v = NUM["runs"][name]["r_among_funny"]
    ax.plot(v["interval"], [k, k], color=BLACK, linewidth=0.9)
    ax.plot(v["value"], k, "o", color=COLOR[name], markersize=4.5, markeredgecolor=BLACK, markeredgewidth=0.4)
v = people_rows[1][3]
ax.plot(v["interval"], [n_rows - 1] * 2, color=GRAY, linewidth=0.9)
ax.plot(v["value"], n_rows - 1, "D", color="#555555", markersize=4.5, markeredgecolor=BLACK, markeredgewidth=0.4)
ax.set_xlim(0.1, 0.65); ax.set_xticks([0.2, 0.4, 0.6]); ax.set_ylim(-0.6, n_rows - 0.4); ax.set_yticks(range(n_rows)); ax.set_yticklabels([""] * n_rows)
ax.set_xlabel("Correlation with people's\nrating, 352 funny images")
ax.set_title("c", loc="left", fontsize=10, fontweight="bold", x=-0.06, y=0.97)
ax.text(0.64, len(names) + 0.05, "gray bars: a simulated\nstraight-line rater", ha="right", va="center", fontsize=7.5, color="#555555", linespacing=1.2)
save(fig, "fig_funny")
