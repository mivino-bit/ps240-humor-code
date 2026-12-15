"""Render the O16/M516 example selected before the model was run."""
from pathlib import Path
from io import BytesIO
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
root = Path(__file__).resolve().parent
out = root / "results"
row = pd.read_csv(out / "paired_predictions.csv").query("original_filename == 'O16.jpg' and edited_filename == 'M516.jpg'").iloc[0]
images = pq.read_table(root / "pairs/sources/test.parquet", columns=["image"])["image"]
fig, axes = plt.subplots(1,2, figsize=(8,4),layout="constrained")
for ax, role in zip(axes, ("original","edited")):
    source = images[int(row[f"{role}_index"])].as_py()
    assert Path(source["path"]).name == row[f"{role}_filename"]
    picture = Image.open(BytesIO(source["bytes"])).convert("RGB")
    ax.imshow(picture)
    ax.set_title(f"{role.capitalize()}  ·  {row[f'{role}_filename']}", fontsize=13)
    ax.set_xlabel(f"Human  {row[f'{role}_human']:.2f}     Model  {row[f'{role}_prediction']:.2f}",fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])
    ax.spines[:].set_visible(False)
fig.suptitle("One held-out HumorDB scene", fontsize=16)
fig.text(.5,-.02,"Average ratings and model predictions on the 1–10 funniness scale. Images from HumorDB (Jain et al., 2025).",ha="center",fontsize=9)
for ext in ("pdf","png"):
    fig.savefig(out / f"example_O16_M516.{ext}",dpi=200,bbox_inches="tight",pad_inches=.15)
