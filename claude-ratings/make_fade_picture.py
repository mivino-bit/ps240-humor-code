"""Draw the fade-in example: a dog's face fading into a blank wall, with Claude's rating at each step."""
import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NAME = "F251.jpg"
GREEN, INK, MUTED, GRID = "#1f5c43", "#22302a", "#6b756f", "#dfe4e1"
plt.rcParams["font.family"] = ["Arial", "Helvetica", "DejaVu Sans"]

pair = pd.read_csv(ROOT / "pairs/test_pairs.csv").set_index("original_filename").loc[NAME]
images = pq.read_table(ROOT / "pairs/sources/test.parquet", columns=["image"])["image"]
load = lambda i: Image.open(io.BytesIO(images[int(i)].as_py()["bytes"])).convert("RGB")
original, edited = load(pair.original_index), load(pair.edited_index)
fade = pd.read_csv(HERE / "claude_fade_in.csv").query("original == @NAME").sort_values("percent_faded_in")

fig = plt.figure(figsize=(13, 6.4), dpi=200)
left, width, shown = 0.075, 0.90, [0, 20, 40, 60, 80, 100]
step = width / len(shown)
w, h = original.size
for k, pct in enumerate(shown):
    ax = fig.add_axes([left + k * step + 0.006, 0.735, step - 0.012, 0.235])
    frame = Image.blend(edited, original, pct / 100).crop((int(w * .10), int(h * .275), int(w * .86), int(h * .685)))
    ax.imshow(frame)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)

# The chart's x axis lines up with the pictures above it.
ax = fig.add_axes([left, 0.115, width, 0.575])
ax.set_xlim(-10, 110); ax.set_ylim(1, 8)
ax.set_yticks([2, 4, 6, 8]); ax.set_xticks(shown); ax.set_xticklabels([f"{p}%" for p in shown])
ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.tick_params(length=0, labelsize=15, colors=MUTED)
ax.plot(fade.percent_faded_in, fade.claude_rating, color=GREEN, lw=3, marker="o", ms=9, mec="white", mew=1.5, clip_on=False, zorder=3)
ax.set_ylabel("Claude's rating (1–10)", fontsize=15, color=MUTED, labelpad=8)
ax.set_xlabel("How much of the dog is faded in", fontsize=15, color=MUTED, labelpad=6)
ax.text(20, 2.3, "What's the joke? “nothing”", fontsize=17, color=INK, ha="center")
ax.text(80, 7.15, "“Dog squeezing face through wall hole”", fontsize=17, color=INK, ha="center")
fig.text(left + width, 0.012, "Image pair: HumorDB (Jain et al., 2025)", fontsize=10, color=MUTED, ha="right")
fig.savefig(HERE / "fade_in_dog.png", facecolor="white")
print(fade[["percent_faded_in", "claude_rating", "claude_joke"]].to_string(index=False))
