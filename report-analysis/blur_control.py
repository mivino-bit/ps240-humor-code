"""Blur control for the edited-pair test.

Question. A ridge readout rates the edited copy of a pair lower than the original. Is that a
reaction to the missing joke, or would almost any change to the picture lower the rating?
Here we blur the original slightly, with the joke still in the picture, and check whether the
rating drops too.

What it does, step by step:
  1. Take the 301 original/edited pairs in the HumorDB test split.
  2. Measure how well each pair is aligned: put both images through the SigLIP 2 image processor
     (224 x 224 pixels, values from -1 to 1) and count the share of pixels whose largest change
     in any color channel is below 0.1. Keep the pairs where at least 80% of pixels are unchanged,
     so the edit is local and the two images otherwise match.
  3. Turn every image into the 224 x 224 picture each encoder's own processor would make
     (SigLIP 2 squashes the image; CLIP keeps the central square), and make blurred copies of
     that picture with a Gaussian blur of radius 0.6, 1.2 and 2 pixels.
  4. Encode the original, the edited copy and the blurred copies with the frozen encoder.
  5. Rate each one with two ridge readouts fitted on the training images: the main readout
     (all training images) and an "edit-blind" readout fitted on unedited training images only.
  6. For each blur level report how often and by how much the rating falls when the original is
     blurred, next to the real edit, with 95% intervals from resampling pairs 5,000 times.

Run from anywhere (about one minute on a laptop):
  humor-interim/.venv/bin/python humor-interim/report-analysis/blur_control.py
Writes report-analysis/out/blur_control.json.
"""
import io
import json
import os
import re
import warnings
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from PIL import Image, ImageFilter
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoImageProcessor, AutoModel

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
ALPHA = 1e4                     # the ridge penalty chosen on validation for both encoders
RADII = [0.6, 1.2, 2.0]         # Gaussian blur radius in pixels, on the 224 x 224 image
ALIGNED = 0.8                   # keep pairs with at least this share of unchanged pixels
N_BOOT = 5000
ENCODERS = {
    "SigLIP 2 + ridge": ("google/siglip2-base-patch16-224", ROOT / "daniel-repo/outputs/features/siglip2_train.npz"),
    "CLIP + ridge": ("openai/clip-vit-base-patch32", ROOT / "all-models/features/clip_train.npz"),
}
device = "mps" if torch.backends.mps.is_available() else "cpu"

pairs = pd.read_csv(ROOT / "pairs/test_pairs.csv")
test_images = pq.read_table(ROOT / "pairs/sources/test.parquet", columns=["image"])["image"]
train_table = pq.read_table(ROOT / "data/train.parquet", columns=["image", "range_ratings_mean"])
train_names = [row.as_py()["path"] for row in train_table["image"]]
train_rating = np.asarray(train_table["range_ratings_mean"].to_pylist(), float)
# Filenames starting with M or FM are edited copies; O and F are originals.
train_edited = np.isin([re.match(r"[A-Za-z]+", n).group() for n in train_names], ["M", "FM"])


def open_image(i):
    return Image.open(io.BytesIO(test_images[int(i)].as_py()["bytes"])).convert("RGB")


def load(checkpoint):
    processor = AutoImageProcessor.from_pretrained(checkpoint)
    model = AutoModel.from_pretrained(checkpoint).to(device).eval()
    return processor, model


@torch.no_grad()
def encode(processor, model, images):
    out = []
    for start in range(0, len(images), 32):
        x = processor(images=images[start:start + 32], return_tensors="pt")["pixel_values"].to(device)
        f = model.get_image_features(pixel_values=x)
        out.append((f if isinstance(f, torch.Tensor) else f.pooler_output).float().cpu().numpy())
    return np.vstack(out)


# ---------- step 2: alignment of each pair, measured on SigLIP 2's processed pixels ----------
siglip_processor, siglip_model = load(ENCODERS["SigLIP 2 + ridge"][0])
unchanged = []
for _, row in pairs.iterrows():
    x = siglip_processor(images=[open_image(row.edited_index), open_image(row.original_index)], return_tensors="pt")["pixel_values"].float()
    unchanged.append(((x[0] - x[1]).abs().amax(0) < 0.1).float().mean().item())
unchanged = np.array(unchanged)
keep = unchanged >= ALIGNED
print(f"pairs: {len(pairs)}, well aligned (at least {ALIGNED:.0%} of pixels unchanged): {keep.sum()}", flush=True)

# ---------- step 3: the images, as each encoder sees them ----------
def view(image, encoder):
    """The 224 x 224 picture an encoder's own processor would make, so blur is applied to what it sees.

    SigLIP 2 squashes the whole image to 224 x 224 (bilinear). CLIP resizes the shorter side to
    224 (bicubic) and keeps the central 224 x 224 square.
    """
    if encoder.startswith("SigLIP"):
        return image.resize((224, 224), Image.BILINEAR)
    w, h = image.size
    scale = 224 / min(w, h)
    image = image.resize((max(224, round(w * scale)), max(224, round(h * scale))), Image.BICUBIC)
    w, h = image.size
    left, top = (w - 224) // 2, (h - 224) // 2
    return image.crop((left, top, left + 224, top + 224))


full_originals = [open_image(i) for i in pairs.original_index[keep]]
full_edited = [open_image(i) for i in pairs.edited_index[keep]]

rng = np.random.default_rng(240)
boot = rng.integers(0, keep.sum(), (N_BOOT, keep.sum()))


def summary(values):
    """Mean of a per-pair quantity with a 95% interval from resampling pairs."""
    values = np.asarray(values, float)
    lo, hi = np.percentile(values[boot].mean(1), [2.5, 97.5])
    return {"value": round(float(values.mean()), 3), "interval": [round(float(lo), 3), round(float(hi), 3)]}


results = {"pairs_in_test_set": int(len(pairs)), "well_aligned_pairs": int(keep.sum()), "alignment_rule": f"at least {ALIGNED:.0%} of 224 x 224 pixels change by less than 0.1 (pixel values from -1 to 1) in every color channel",
           "blur": "PIL ImageFilter.GaussianBlur on the 224 x 224 picture each encoder's processor makes", "bootstrap": f"{N_BOOT} resamples of pairs", "encoders": {}}

for name, (checkpoint, train_file) in ENCODERS.items():
    processor, model = (siglip_processor, siglip_model) if name.startswith("SigLIP") else load(checkpoint)
    train = np.load(train_file)
    assert np.allclose(train["y"], train_rating, atol=1e-4), "training features and labels are out of order"
    readouts = {
        "main readout (all training images)": make_pipeline(StandardScaler(), Ridge(alpha=ALPHA)).fit(train["X"], train["y"]),
        "edit-blind readout (unedited training images only)": make_pipeline(StandardScaler(), Ridge(alpha=ALPHA)).fit(train["X"][~train_edited], train["y"][~train_edited]),
    }
    originals, edited = [view(im, name) for im in full_originals], [view(im, name) for im in full_edited]
    blurred = {r: ([im.filter(ImageFilter.GaussianBlur(r)) for im in originals], [im.filter(ImageFilter.GaussianBlur(r)) for im in edited]) for r in RADII}
    feat_original, feat_edited = encode(processor, model, originals), encode(processor, model, edited)
    feat_blur = {r: (encode(processor, model, blurred[r][0]), encode(processor, model, blurred[r][1])) for r in RADII}
    results["encoders"][name] = {}
    for readout_name, readout in readouts.items():
        o, e = readout.predict(feat_original), readout.predict(feat_edited)
        block = {"real_edit": {"share_of_pairs_rated_lower": summary(e < o), "mean_drop": summary(o - e)}, "blur_of_original": {}}
        for r in RADII:
            ob, eb = readout.predict(feat_blur[r][0]), readout.predict(feat_blur[r][1])
            block["blur_of_original"][f"radius {r} px"] = {
                "share_of_pairs_rated_lower": summary(ob < o),
                "mean_drop": summary(o - ob),
                "drop_as_share_of_real_edit_drop": round(float((o - ob).mean() / (o - e).mean()), 3),
                "both_blurred_original_still_higher_share": summary(ob > eb),
                "both_blurred_mean_gap": summary(ob - eb),
            }
            print(f"{name:17s} {readout_name[:10]:10s} blur {r}: blurred original lower in {(ob < o).mean():.2f} of pairs, mean drop {(o - ob).mean():.2f} | real edit lower in {(e < o).mean():.2f}, drop {(o - e).mean():.2f} | both blurred: original higher in {(ob > eb).mean():.2f}", flush=True)
        results["encoders"][name][readout_name] = block
    if not name.startswith("SigLIP"):
        del model

(OUT / "blur_control.json").write_text(json.dumps(results, indent=2))
print("saved", OUT / "blur_control.json")
