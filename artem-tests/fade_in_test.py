"""Artem's suggestion (Nov 27): fade the joke back in.

For each original/edited test pair, blend from the edited image (0%) to the original (100%) in
5% steps and watch SigLIP 2's predicted funniness. Does it rise smoothly or jump?

Run from the PS240 folder (about 4 minutes):
  humor-interim/.venv/bin/python humor-interim/artem-tests/fade_in_test.py
"""
import glob
import io
import json
import os
import sys
import warnings
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FADE = np.linspace(0, 1, 21).astype(np.float32)   # 0%, 5%, ... 100% of the original
WINDOW = 4                                        # 4 steps of 5% = one fifth of the fade
pairs = pd.read_csv(ROOT / "pairs/test_pairs.csv")


def encode_fades():
    """Features for every pair, as is and mirrored (the mirror image is our noise check)."""
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel
    weights = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--google--siglip2-base-patch16-224/snapshots/*/"))[0]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    processor, model = AutoImageProcessor.from_pretrained(weights), AutoModel.from_pretrained(weights).to(device).eval()
    images = pq.read_table(ROOT / "pairs/sources/test.parquet", columns=["image"])["image"]
    open_image = lambda i: Image.open(io.BytesIO(images[int(i)].as_py()["bytes"])).convert("RGB")
    out = np.zeros((len(pairs), 2, len(FADE), 768), np.float32)
    for k, row in pairs.iterrows():
        edited, original = processor(images=[open_image(row.edited_index), open_image(row.original_index)], return_tensors="pt")["pixel_values"].float()
        for mirror in (0, 1):
            a, b = (edited.flip(-1), original.flip(-1)) if mirror else (edited, original)
            with torch.no_grad():
                f = model.get_image_features(pixel_values=torch.stack([(1 - t) * a + t * b for t in FADE]).to(device))
            out[k, mirror] = (f if isinstance(f, torch.Tensor) else f.pooler_output).float().cpu().numpy()
        if k % 50 == 0:
            print(f"  encoded {k} of {len(pairs)} pairs", flush=True)
    return out


# Optional: pass a saved .npz of features to skip the encoding.
features = np.load(sys.argv[1])["F"] if len(sys.argv) > 1 else encode_fades()
train = np.load(ROOT / "daniel-repo/outputs/features/siglip2_train.npz")
ridge = make_pipeline(StandardScaler(), Ridge(alpha=1e4)).fit(train["X"], train["y"])
scores = ridge.predict(features.reshape(-1, 768)).reshape(features.shape[:3])   # pair x mirror x fade step


def steepest_fifth(scores, keep):
    """Share of the total rise that happens in the steepest fifth of the fade.

    A straight line gives 0.20 and a sudden jump gives 1.00. To avoid rewarding noise, we find
    the steepest stretch in one version of the pair and measure it in the mirror image.
    """
    s = scores[keep]
    curve = (s - s[:, :, [0]]) / (s[:, :, -1] - s[:, :, 0])[:, :, None]
    rise = curve[:, :, WINDOW:] - curve[:, :, :-WINDOW]
    where, n = rise.argmax(2), np.arange(len(s))
    return (rise[n, 1, where[:, 0]] + rise[n, 0, where[:, 1]]) / 2, where, curve


total = scores[:, :, -1] - scores[:, :, 0]
keep = total.min(1) >= 0.5          # pairs where the model's score clearly rises
share, where, curve = steepest_fifth(scores, keep)

# Control: are random readouts (ridge on shuffled ratings) just as jumpy?
scale = StandardScaler().fit(train["X"])
Z, Fz = scale.transform(train["X"]), scale.transform(features.reshape(-1, 768)).reshape(features.shape)
solve = np.linalg.solve(Z.T @ Z + 1e4 * np.eye(768), Z.T)
rng, control = np.random.default_rng(0), []


def wiggle(s):
    """How much a curve's shape differs between an image and its mirror image."""
    bend = s - (s[:, :, [0]] + (s[:, :, -1] - s[:, :, 0])[:, :, None] * FADE)
    return (bend[:, 0] - bend[:, 1]).std() / np.sqrt(2)


clear = 0.5 / wiggle(scores)        # "clear rise" in units of wiggle, so the control uses the same bar
for _ in range(200):
    s = Fz @ (solve @ rng.permutation(train["y"] - train["y"].mean()))
    t = s[:, :, -1] - s[:, :, 0]
    k = (np.sign(t[:, 0]) == np.sign(t[:, 1])) & (np.abs(t).min(1) >= clear * wiggle(s))
    if k.sum() >= 20:
        control.append(np.median(steepest_fifth(s, k)[0]))

results = {
    "pairs_used": int(keep.sum()), "pairs_total": int(len(pairs)),
    "typical_share_of_rise_in_steepest_fifth": round(float(np.median(share)), 3),
    "a_straight_line_would_give": 0.2,
    "jump_lands_within_10pct_in_mirror_image": round(float((np.abs(where[:, 0] - where[:, 1]) <= 2).mean()), 3),
    "average_curve_at_0_10_to_100pct": [round(float(v), 2) for v in curve.mean((0, 1))[::2]],
    "control_random_readouts": {"average": round(float(np.mean(control)), 3), "sd": round(float(np.std(control)), 3), "runs": len(control)},
}
print(json.dumps(results, indent=2))
(HERE / "results_fade_in.json").write_text(json.dumps(results, indent=2))
np.savez_compressed(HERE / "fade_in_curves.npz", scores=scores, fade=FADE, original=pairs.original_filename.values.astype(str), edited=pairs.edited_filename.values.astype(str))
