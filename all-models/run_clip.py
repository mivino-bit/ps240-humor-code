"""Rerun CLIP + ridge the way Dan's pipeline does, so CLIP can join the follow-up tests.

Dan's CLIP ratings for each image are not on this Mac, only his summary numbers
(MAE 1.355, RMSE 1.659, r 0.507). This script repeats his steps (same checkpoint, same image
processor, StandardScaler + Ridge, penalty picked on validation) and prints the test scores so
we can see they match. It then scores the faded images for the fade-in test.

Run from the PS240 folder (downloads the CLIP weights the first time, about 600 MB):
  humor-interim/.venv/bin/python humor-interim/all-models/run_clip.py
"""
import io
import json
import os
import warnings
from pathlib import Path

os.environ.update(TOKENIZERS_PARALLELISM="false")
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from PIL import Image
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoImageProcessor, AutoModel

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CHECKPOINT = "openai/clip-vit-base-patch32"            # the one in Dan's src/config.py
ALPHAS = [10.0 ** k for k in range(-3, 6)]             # Dan's grid
FADE = np.linspace(0, 1, 21).astype(np.float32)        # 0%, 5%, ... 100% of the original
SPLITS = {"train": ROOT / "data/train.parquet", "validation": ROOT / "data/validation.parquet", "test": ROOT / "pairs/sources/test.parquet"}

device = "mps" if torch.backends.mps.is_available() else "cpu"
processor = AutoImageProcessor.from_pretrained(CHECKPOINT)
model = AutoModel.from_pretrained(CHECKPOINT).to(device).eval()
print("loaded", CHECKPOINT, "on", device, flush=True)


@torch.no_grad()
def embed(pixel_values):
    out = model.get_image_features(pixel_values=pixel_values.to(device))
    return (out if isinstance(out, torch.Tensor) else out.pooler_output).float().cpu().numpy()


def features(split):
    path = HERE / f"features/clip_{split}.npz"
    if path.exists():
        z = np.load(path)
        return z["X"], z["y"]
    table = pq.read_table(SPLITS[split], columns=["image", "range_ratings_mean"])
    images, y = table["image"], np.asarray(table["range_ratings_mean"].to_pylist(), dtype=np.float64)
    X = []
    for start in range(0, len(images), 64):
        batch = [Image.open(io.BytesIO(images[i].as_py()["bytes"])).convert("RGB") for i in range(start, min(start + 64, len(images)))]
        X.append(embed(processor(images=batch, return_tensors="pt")["pixel_values"]))
        if start % 640 == 0:
            print(f"  {split}: {start} of {len(images)}", flush=True)
    X = np.concatenate(X)
    np.savez_compressed(path, X=X, y=y, index=np.arange(len(y)))
    return X, y


Xtr, ytr = features("train")
Xva, yva = features("validation")
Xte, yte = features("test")
rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))
search = [(a, rmse(yva, make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(Xtr, ytr).predict(Xva))) for a in ALPHAS]
alpha = min(search, key=lambda t: t[1])[0]
ridge = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(Xtr, ytr)
pred = ridge.predict(Xte)
check = {"features": int(Xte.shape[1]), "alpha": alpha, "test_mae": round(float(np.mean(np.abs(pred - yte))), 3), "test_rmse": round(rmse(pred, yte), 3),
         "test_r": round(float(pearsonr(pred, yte)[0]), 3), "dan_reported": {"mae": 1.355, "rmse": 1.659, "r": 0.507}}
print(json.dumps(check), flush=True)
pd.DataFrame({"index": np.arange(len(yte)), "human_rating": yte, "predicted_rating": pred}).to_csv(HERE / "predictions/clip_ridge_test.csv", index=False)

# Fade-in: blend each edited image into its original, as is and mirrored.
pairs = pd.read_csv(ROOT / "pairs/test_pairs.csv")
images = pq.read_table(SPLITS["test"], columns=["image"])["image"]
open_image = lambda i: Image.open(io.BytesIO(images[int(i)].as_py()["bytes"])).convert("RGB")
F = np.zeros((len(pairs), 2, len(FADE), Xte.shape[1]), np.float32)
for k, row in pairs.iterrows():
    edited, original = processor(images=[open_image(row.edited_index), open_image(row.original_index)], return_tensors="pt")["pixel_values"].float()
    for mirror in (0, 1):
        a, b = (edited.flip(-1), original.flip(-1)) if mirror else (edited, original)
        F[k, mirror] = embed(torch.stack([(1 - t) * a + t * b for t in FADE]))
    if k % 50 == 0:
        print(f"  fade: {k} of {len(pairs)} pairs", flush=True)
scores = ridge.predict(F.reshape(-1, F.shape[-1])).reshape(F.shape[:3])
np.savez_compressed(HERE / "features/clip_fade.npz", F=F)
np.savez_compressed(HERE / "fade_clip.npz", scores=scores, fade=FADE, original=pairs.original_filename.values.astype(str), edited=pairs.edited_filename.values.astype(str))
(HERE / "clip_check.json").write_text(json.dumps(check, indent=2))
print("done", flush=True)
