"""Layer by layer: where in the SigLIP 2 image encoder do funniness, and the abrupt response
to a joke that is faded in, first appear?

Background. The main pipeline reads a funniness rating out of the encoder's final pooled
embedding with a ridge readout. In the fade-in test (FADE_IN.md), an edited image is blended
step by step into its original, and the rating rises abruptly: in the median pair, 59% of the
rise happens inside one fifth of the fade. Readouts trained on shuffled ratings jump just as
much, so the jump comes from the encoder. This script repeats both measurements at every depth
of the encoder.

Layers. The image encoder is a vision transformer: a patch-embedding layer followed by 12
transformer blocks, then a pooling head. We keep 14 sets of 768 features per image:
  layer 0        the output of the patch-embedding layer, averaged over the 196 patches
  layers 1-12    the output of each transformer block, averaged over the 196 patches
  final pooled   the model's own pooled embedding (model.get_image_features), which is what the
                 main pipeline uses

What it does, step by step:
  0. Features. Encode every training, validation and test image, and every faded image
     (301 test pairs x plain and mirror copy x 21 fade steps), and keep the 14 feature sets.
     Check that the final pooled embedding reproduces the main pipeline's saved features.
     Features are saved in out/layerwise_features/ so that later runs skip this step.
  1. Readout per layer. StandardScaler + Ridge fitted on the training images, with the penalty
     alpha chosen from 0.001 to 100,000 by validation error. Report test error, correlation with
     people, funny-or-not accuracy and the mean rating drop over the 301 edited pairs.
  2. Fade-in per layer. Apply each layer's readout to the faded images and measure the share of
     the rise that falls inside the steepest fifth of the fade, exactly as fade_in_test.py does.
     First reproduce that script's numbers (165 pairs, 0.59) for the final pooled embedding.
  3. Control per layer. The same measurement for 1,000 readouts fitted to shuffled training
     ratings, and a pair-by-pair comparison of the humor readout with them.
  4. Anchor. A fixed random linear readout of the raw pixels must give exactly 0.20.
  5. Path length per layer. With no readout at all: how much of the distance the features
     travel along the fade is covered inside the steepest fifth.

Run from anywhere:
  humor-interim/.venv/bin/python humor-interim/report-analysis/layerwise.py
The first run encodes about 16,000 images (about 5 minutes on a laptop with Apple MPS). Later
runs read the saved features and take about one minute.
  --recompute       encode again even if saved features exist
  --features-only   stop after the features are saved
Writes, in report-analysis/out/: layerwise.json, the figures layerwise_r_by_layer,
layerwise_abruptness and layerwise_combined (each as .pdf and .png), layerwise_curves.npz
(the rating curves of every layer) and layerwise_test_predictions.csv.
"""
import argparse
import glob
import io
import json
import os
import time
import warnings

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import BLUE, GRAY, OUT, ROOT, interval, load, scene_bootstrap

CACHE = OUT / "layerwise_features"
SPLITS = {"train": ROOT / "data/train.parquet", "validation": ROOT / "data/validation.parquet", "test": ROOT / "pairs/sources/test.parquet"}
MAIN_FEATURES = {s: ROOT / f"daniel-repo/outputs/features/siglip2_{s}.npz" for s in SPLITS}
LAYERS = ["layer 0 (patch embedding)"] + [f"layer {k} (block {k})" for k in range(1, 13)] + ["final pooled"]
N_LAYERS, POOLED, DIM = len(LAYERS), len(LAYERS) - 1, 768
FADE = np.linspace(0, 1, 21).astype(np.float32)      # 0%, 5%, ... 100% of the original, as in fade_in_test.py
WINDOW = 4                                           # 4 steps of 5% = one fifth of the fade
ALPHAS = [10.0 ** k for k in range(-3, 6)]           # the main pipeline's grid: 0.001 ... 100,000
MAIN_ALPHA = 1e4                                     # the penalty the main pipeline chose
CLEAR_RISE = 0.5                                     # fade_in_test.py: a clear rise is at least 0.5 rating points
MIN_PAIRS = 30                                       # report a layer's median only over at least this many pairs
MIN_PAIRS_SHUFFLED = 20                              # fade_in_test.py's minimum for one shuffled readout
MIN_SHUFFLES_PER_PAIR = 20                           # pair-by-pair comparison: shuffled readouts needed for one pair
N_BOOT = 10000                                       # bootstrap resamples (scenes for images, pairs for pairs)
N_SHUFFLE = 1000                                     # readouts fitted to shuffled ratings, per layer
N_PIXEL_READOUTS = 3                                 # fixed random linear readouts of the pixels
ALIGNED = 0.8                                        # "well aligned" as in blur_control.py
SEED_SHUFFLE, SEED_PIXEL, SEED_FOLDS, SEED_PAIRS = 2401, 2402, 2403, 241


# =====================================================================================
# Step 0. Features
# =====================================================================================
def load_encoder():
    """Load the cached checkpoint exactly as fade_in_test.py does."""
    import torch
    from transformers import AutoImageProcessor, AutoModel
    weights = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--google--siglip2-base-patch16-224/snapshots/*/"))[0]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    processor, model = AutoImageProcessor.from_pretrained(weights), AutoModel.from_pretrained(weights).to(device).eval()
    return processor, model, device, weights


class LayerFeatures:
    """Runs model.get_image_features (the call the main pipeline uses) and also keeps the output
    of the patch-embedding layer and of each transformer block, averaged over the patch tokens.

    In transformers 4.57 the flag output_hidden_states=True has no effect on model.vision_model,
    so the layer outputs are picked up with forward hooks during the same forward pass.
    check_against_library() confirms that they equal the library's own hidden states.
    """

    def __init__(self, model, device):
        self.model, self.device, self.kept = model, device, []
        tower = model.vision_model
        for module in [tower.embeddings, *tower.encoder.layers]:
            module.register_forward_hook(lambda _module, _inputs, output: self.kept.append(output.mean(1)))   # mean over the 196 patches

    def __call__(self, pixel_values):
        import torch
        self.kept.clear()
        with torch.no_grad():
            pooled = self.model.get_image_features(pixel_values=pixel_values.to(self.device))
            pooled = pooled if isinstance(pooled, torch.Tensor) else pooled.pooler_output
            assert len(self.kept) == N_LAYERS - 1 and pooled.shape[-1] == DIM
            return torch.stack(self.kept + [pooled], 1).float().cpu().numpy()        # image x 14 layers x 768

    def check_against_library(self, pixel_values):
        """Largest difference between our hooked layer outputs and the hidden states that
        transformers returns with output_hidden_states=True (embedding output + one per block)."""
        import torch
        from transformers import SiglipVisionModel
        ours = self(pixel_values)
        x = pixel_values.to(self.device)
        with torch.no_grad():
            out = self.model.vision_model(pixel_values=x, output_hidden_states=True)
            if out.hidden_states is None:      # only the SiglipVisionModel wrapper records them; give it the same tower
                wrapper = SiglipVisionModel(self.model.config.vision_config)
                wrapper.vision_model = self.model.vision_model
                out = wrapper.to(self.device).eval()(pixel_values=x, output_hidden_states=True)
        self.kept.clear()
        assert len(out.hidden_states) == N_LAYERS - 1
        library = torch.stack([h.mean(1) for h in out.hidden_states], 1).float().cpu().numpy()
        return float(np.abs(library - ours[:, :POOLED]).max()), float(np.abs(out.pooler_output.float().cpu().numpy() - ours[:, POOLED]).max())


def encode_everything():
    """Encode the three splits and the faded images; save everything under out/layerwise_features/."""
    import torch
    import transformers
    from PIL import Image
    CACHE.mkdir(exist_ok=True)
    (CACHE / ".gitignore").write_text("# Saved features (about 700 MB). Remade by layerwise.py; too big for the code repository.\n*\n!.gitignore\n")
    processor, model, device, weights = load_encoder()
    features = LayerFeatures(model, device)
    meta = {"checkpoint": "google/siglip2-base-patch16-224", "snapshot": os.path.basename(os.path.normpath(weights)), "device": device,
            "torch": torch.__version__, "transformers": transformers.__version__, "image_processor": type(processor).__name__,
            "layers": LAYERS, "fade_steps": [round(float(t), 2) for t in FADE]}

    # --- the images the readouts are fitted and scored on, in the order of each split file, 32 at a time like the main pipeline
    for split, path in SPLITS.items():
        images = pq.read_table(path, columns=["image"])["image"]
        out, start_time = np.zeros((len(images), N_LAYERS, DIM), np.float32), time.time()
        for start in range(0, len(images), 32):
            batch = [Image.open(io.BytesIO(images[i].as_py()["bytes"])).convert("RGB") for i in range(start, min(start + 32, len(images)))]
            pixel_values = processor(images=batch, return_tensors="pt")["pixel_values"]
            if split == "train" and start == 0:
                meta["hooked_layers_vs_library_hidden_states_max_abs_diff"], meta["pooled_vs_library_pooler_output_max_abs_diff"] = features.check_against_library(pixel_values)
            out[start:start + len(batch)] = features(pixel_values)
        np.save(CACHE / f"readout_{split}.npy", out)
        print(f"  encoded {split}: {len(images)} images in {time.time() - start_time:.0f} s", flush=True)
        del images, out

    # --- the faded images, blended exactly as in fade_in_test.py (after the image processor, plain and mirrored)
    pairs = pd.read_csv(ROOT / "pairs/test_pairs.csv")
    images = pq.read_table(SPLITS["test"], columns=["image"])["image"]
    open_image = lambda i: Image.open(io.BytesIO(images[int(i)].as_py()["bytes"])).convert("RGB")
    fade = np.zeros((len(pairs), 2, len(FADE), N_LAYERS, DIM), np.float32)
    # Anchor (step 4): fixed random linear readouts of the processor's pixel tensor, in double precision.
    pixel_weights = np.random.default_rng(SEED_PIXEL).standard_normal((3 * 224 * 224, N_PIXEL_READOUTS))
    pixel_scores = np.zeros((N_PIXEL_READOUTS, len(pairs), 2, len(FADE)))
    pixel_steps = np.zeros((len(pairs), 2, len(FADE) - 1))          # distance moved in pixel space at each fade step
    unchanged = np.zeros(len(pairs))                                # share of pixels the edit leaves alone (blur_control.py's measure)
    start_time = time.time()
    for k, row in pairs.iterrows():
        edited, original = processor(images=[open_image(row.edited_index), open_image(row.original_index)], return_tensors="pt")["pixel_values"].float()
        unchanged[k] = ((edited - original).abs().amax(0) < 0.1).float().mean().item()
        for mirror in (0, 1):
            a, b = (edited.flip(-1), original.flip(-1)) if mirror else (edited, original)
            stack = torch.stack([(1 - t) * a + t * b for t in FADE])
            fade[k, mirror] = features(stack)
            flat = stack.reshape(len(FADE), -1).double().numpy()
            pixel_scores[:, k, mirror] = (flat @ pixel_weights).T
            pixel_steps[k, mirror] = np.linalg.norm(np.diff(flat, axis=0), axis=1)
        if k % 50 == 0:
            print(f"  encoded fades for {k} of {len(pairs)} pairs ({time.time() - start_time:.0f} s)", flush=True)
    np.save(CACHE / "fade.npy", fade)
    np.savez_compressed(CACHE / "extras.npz", pixel_scores=pixel_scores, pixel_steps=pixel_steps, unchanged=unchanged)
    (CACHE / "meta.json").write_text(json.dumps(meta, indent=2))
    del model, features, fade
    if device == "mps":
        torch.mps.empty_cache()
    print(f"  saved features in {CACHE}", flush=True)


def get_features(recompute=False):
    needed = [CACHE / f"readout_{s}.npy" for s in SPLITS] + [CACHE / "fade.npy", CACHE / "extras.npz", CACHE / "meta.json"]
    if recompute or not all(p.exists() for p in needed):
        print("Step 0: encoding images (this is the slow part)", flush=True)
        encode_everything()
    else:
        print(f"Step 0: using the features saved in {CACHE}", flush=True)
    X = {s: np.load(CACHE / f"readout_{s}.npy") for s in SPLITS}
    fade = np.load(CACHE / "fade.npy", mmap_mode="r")
    extras = dict(np.load(CACHE / "extras.npz"))
    meta = json.loads((CACHE / "meta.json").read_text())
    return X, fade, extras, meta


# =====================================================================================
# The abruptness measure, as in fade_in_test.py but written so it also works on many readouts at once
# =====================================================================================
def steepest_fifth(s):
    """Share of the total rise that happens in the steepest fifth of the fade.

    s has shape [..., pair, copy, step] with two copies (plain, mirror). Each curve is rescaled to
    start at 0 and end at 1. A window of 4 steps slides along it. The steepest window is found in
    one copy and the rise is measured at that same place in the other copy, and the other way
    round; the two are averaged. A straight line gives 0.20 and one sudden jump gives 1.00.
    Returns the share per pair, the place of the steepest window per copy, and the rescaled curves.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        curve = (s - s[..., [0]]) / (s[..., [-1]] - s[..., [0]])
    rise = curve[..., WINDOW:] - curve[..., :-WINDOW]
    where = rise.argmax(-1)
    in_mirror = np.take_along_axis(rise[..., 1, :], where[..., 0, None], -1)[..., 0]
    in_plain = np.take_along_axis(rise[..., 0, :], where[..., 1, None], -1)[..., 0]
    return (in_mirror + in_plain) / 2, where, curve


def bend_difference(s):
    """Curve shape (departure from a straight line between the end points) in the plain copy minus the mirror copy."""
    bend = s - (s[..., [0]] + (s[..., [-1]] - s[..., [0]]) * np.linspace(0, 1, s.shape[-1]))
    return bend[..., 0, :] - bend[..., 1, :]


def wiggle(s):
    """fade_in_test.py's noise unit: how much a curve's shape differs between an image and its mirror image."""
    return bend_difference(s).std(axis=(-2, -1)) / np.sqrt(2)


def clear_change(s, bar, rises_only):
    """Pairs whose rating changes clearly along the fade: at least `bar` wiggle units in both copies.

    rises_only=True is the rule for the humor readout (the rating must go up towards the original).
    rises_only=False is the rule fade_in_test.py uses for shuffled readouts, whose sign means
    nothing: the change must have the same sign in both copies.
    """
    total = s[..., -1] - s[..., 0]
    threshold = np.asarray(bar * wiggle(s))[..., None]
    if rises_only:
        return total.min(-1) >= threshold
    return (np.sign(total[..., 0]) == np.sign(total[..., 1])) & (np.abs(total).min(-1) >= threshold)


def steps_in_direction(s):
    """Share of the 20 fade steps that move the rating the same way as the whole fade does (1 = a steady climb)."""
    total = s[..., -1] - s[..., 0]
    return (np.sign(np.diff(s, axis=-1)) == np.sign(total)[..., None]).mean(axis=(-2, -1))


def median_over(values, keep, minimum):
    """Median of values over the kept pairs, for each row; NaN where fewer than `minimum` pairs are kept."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        med = np.nanmedian(np.where(keep, values, np.nan), axis=-1)
    return np.where(keep.sum(-1) >= minimum, med, np.nan)


def reference_curves():
    """What the measure gives for curves of known shape, sampled at the same 21 fade steps."""
    t = np.linspace(0, 1, len(FADE))
    share = lambda curve: round(float(steepest_fifth(np.stack([curve, curve])[None])[0][0]), 3)
    out = {"straight line": share(t), "t squared (slow start, then faster)": share(t ** 2), "square root of t (fast start, then slower)": share(np.sqrt(t)),
           "one sudden step": share((t >= 0.5).astype(float))}
    for width in (1.0, 0.8, 0.67, 0.5, 0.44, 0.33, 0.25):       # S-shaped (logistic) curve centred on the middle of the fade
        out[f"S-curve whose 10%-to-90% rise takes {width:.0%} of the fade"] = share(1 / (1 + np.exp(-2 * np.log(9) / width * (t - 0.5))))
    return out


def rounded(value, digits=3):
    return None if value is None or np.isnan(value) else round(float(value), digits)


def without_negative_zero(item):
    """-0.0 reads badly in a results file; write 0.0."""
    if isinstance(item, dict):
        return {k: without_negative_zero(v) for k, v in item.items()}
    if isinstance(item, list):
        return [without_negative_zero(v) for v in item]
    return 0.0 if isinstance(item, float) and item == 0 else item


# =====================================================================================
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--recompute", action="store_true", help="encode again even if saved features exist")
    parser.add_argument("--features-only", action="store_true", help="stop after the features are saved")
    args = parser.parse_args()
    started = time.time()
    X, fade, extras, meta = get_features(args.recompute)
    if args.features_only:
        return

    D = load()
    people, funny, edited, pairs, orig, edit = D["people"], D["funny"], D["edited"], D["pairs"], D["orig"], D["edit"]
    n_pairs = len(pairs)
    y = {s: np.asarray(pq.read_table(p, columns=["range_ratings_mean"]).column(0).to_pylist(), float) for s, p in SPLITS.items()}
    checks = {"hooked_layers_vs_library_hidden_states_max_abs_diff": meta["hooked_layers_vs_library_hidden_states_max_abs_diff"],
              "pooled_vs_library_pooler_output_max_abs_diff": meta["pooled_vs_library_pooler_output_max_abs_diff"]}

    # ---------------- the rows line up ----------------
    test_names = pq.read_table(SPLITS["test"], columns=["image"])["image"].combine_chunks().field("path").to_pylist()
    assert test_names == list(D["rows"].filename) and np.allclose(y["test"], people, atol=1e-9), "common.py's rows do not line up with the test file"
    assert (fade.shape, X["test"].shape) == ((n_pairs, 2, len(FADE), N_LAYERS, DIM), (706, N_LAYERS, DIM))
    checks["test_rows_line_up_with_common_py"] = True

    # ---------------- the final pooled embedding reproduces the main pipeline's saved features ----------------
    main_train = np.load(MAIN_FEATURES["train"])
    main_readout = make_pipeline(StandardScaler(), Ridge(alpha=MAIN_ALPHA)).fit(main_train["X"], main_train["y"])     # the main pipeline's readout, as in fade_in_test.py
    checks["final_pooled_vs_main_pipeline_features"] = {}
    for s in SPLITS:
        saved = np.load(MAIN_FEATURES[s])
        assert np.allclose(saved["y"], y[s], atol=1e-4), f"{s}: saved features are in a different order"
        diff = np.abs(saved["X"] - X[s][:, POOLED])
        rating_diff = np.abs(main_readout.predict(saved["X"]) - main_readout.predict(X[s][:, POOLED])).max()
        checks["final_pooled_vs_main_pipeline_features"][s] = {"images": int(len(diff)), "max_abs_difference": float(diff.max()), "mean_abs_value_of_a_feature": round(float(np.abs(saved["X"]).mean()), 4),
                                                              "max_difference_in_predicted_rating": float(rating_diff)}
        assert diff.max() < 1e-3 and rating_diff < 1e-3, f"{s}: the final pooled embedding does not reproduce the main pipeline's features"
    saved_test_predictions = pd.read_csv(ROOT / "daniel-repo/outputs/predictions/siglip2_ridge_test.csv").sort_values("index").predicted_rating.to_numpy()
    assert np.allclose(saved_test_predictions, D["ratings"]["SigLIP 2 + ridge"])
    print("  final pooled embedding vs the main pipeline's saved features, largest difference:",
          {s: f"{v['max_abs_difference']:.1e}" for s, v in checks["final_pooled_vs_main_pipeline_features"].items()}, flush=True)

    # =================================================================================
    # Step 1. One readout per layer
    # =================================================================================
    print("Step 1: readouts per layer", flush=True)
    BOOT = list(scene_bootstrap(D["members"], N_BOOT))                                   # image rows; whole scenes resampled (same draws as paper_numbers.py)
    PAIR_BOOT = np.random.default_rng(SEED_PAIRS).integers(0, n_pairs, (N_BOOT, n_pairs))  # each pair is one scene
    pearson = lambda a, b: float(np.corrcoef(a, b)[0, 1])
    rmse = lambda p, t: float(np.sqrt(np.mean((p - t) ** 2)))
    train_mean = float(y["train"].mean())
    baseline_rmse = rmse(np.full(706, train_mean), people)
    SCORES = ["pearson_r", "rmse", "mae", "funny_or_not_top_half", "rmse_lead_over_baseline", "r_among_unedited", "r_among_edited_copies", "r_within_edit_status"]

    def test_scores(p):
        """What we report for one set of test ratings: on all test images, and on every bootstrap resample."""
        def on(rows):
            q, t, e = p[rows], people[rows], edited[rows]
            # correlation after removing, from both, the mean of the image's group (edited copies or unedited images)
            within = pearson(q - np.where(e, q[e].mean(), q[~e].mean()), t - np.where(e, t[e].mean(), t[~e].mean()))
            return [pearson(q, t), rmse(q, t), float(np.mean(np.abs(q - t))), float(np.mean((q > np.median(q)) == funny[rows])),
                    rmse(np.full(len(rows), train_mean), t) - rmse(q, t), pearson(q[~e], t[~e]), pearson(q[e], t[e]), within]
        return np.array(on(np.arange(706))), np.array([on(rows) for rows in BOOT])

    def fit_layer(L, alpha):
        """StandardScaler + ridge in closed form (the solve fade_in_test.py uses). Returns the scaler, the solve and the weights."""
        Xtr = X["train"][:, L].astype(np.float64)
        scaler = StandardScaler().fit(Xtr)
        Z = scaler.transform(Xtr)
        solve = np.linalg.solve(Z.T @ Z + alpha * np.eye(DIM), Z.T)
        return scaler, solve, solve @ (y["train"] - train_mean)

    readouts, fit, fit_fixed, predictions, boot_scores = {}, {}, {}, {}, {}
    for L, name in enumerate(LAYERS):
        Xtr, Xva, Xte = (X[s][:, L].astype(np.float64) for s in SPLITS)
        search = []
        for alpha in ALPHAS:
            model = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(Xtr, y["train"])
            search.append({"alpha": alpha, "train_rmse": round(rmse(model.predict(Xtr), y["train"]), 4), "validation_rmse": round(rmse(model.predict(Xva), y["validation"]), 4)})
        alpha = ALPHAS[int(np.argmin([row["validation_rmse"] for row in search]))]
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(Xtr, y["train"])
        p, p_val = model.predict(Xte), model.predict(Xva)
        fit[L] = fit_layer(L, alpha)
        assert np.abs(fit[L][0].transform(Xte) @ fit[L][2] + train_mean - p).max() < 1e-6, "closed form and scikit-learn disagree"
        predictions[name] = p

        value, draws = test_scores(p)
        boot_scores[L] = draws
        with_interval = lambda key: {"value": round(float(value[SCORES.index(key)]), 3), "interval": interval(draws[:, SCORES.index(key)])}
        drop = p[orig] - p[edit]
        fit_fixed[L] = fit_layer(L, MAIN_ALPHA)        # sensitivity check: the main pipeline's penalty at every layer
        readouts[name] = {
            "alpha_chosen_on_validation": alpha, "alpha_is_at_edge_of_grid": bool(alpha in (ALPHAS[0], ALPHAS[-1])),
            "validation_rmse": min(row["validation_rmse"] for row in search), "alpha_search": search,
            "test_pearson_r": with_interval("pearson_r"), "test_rmse": with_interval("rmse"), "test_mae": with_interval("mae"),
            "rmse_lead_over_training_mean_baseline": with_interval("rmse_lead_over_baseline"),
            "funny_or_not_accuracy_top_half": with_interval("funny_or_not_top_half"),
            "funny_or_not_accuracy_threshold_from_validation": round(float(np.mean((p > np.median(p_val)) == funny)), 3),
            "test_pearson_r_within_edit_status": with_interval("r_within_edit_status"),
            "test_pearson_r_among_unedited_images": with_interval("r_among_unedited"), "test_pearson_r_among_edited_copies": with_interval("r_among_edited_copies"),
            "sd_of_test_ratings": round(float(p.std(ddof=1)), 3),
            "pair_mean_drop": {"value": round(float(drop.mean()), 3), "interval": interval(drop[PAIR_BOOT].mean(1))},
            "pair_mean_drop_in_sd_of_test_ratings": round(float(drop.mean() / p.std(ddof=1)), 3),
            "pair_original_rated_higher_share": {"value": round(float(np.mean(drop > 0)), 3), "interval": interval((drop > 0)[PAIR_BOOT].mean(1))},
            "with_alpha_10000_at_every_layer": {"test_pearson_r": round(pearson(fit_fixed[L][0].transform(Xte) @ fit_fixed[L][2], people), 3)},
        }
        print(f"  {name:26s} alpha {alpha:<8g} val RMSE {readouts[name]['validation_rmse']:.3f} | test RMSE {value[1]:.3f} r {value[0]:.3f} {interval(draws[:, 0])} "
              f"| within edit status {value[7]:.3f} | funny or not {value[3]:.3f} | pair drop {drop.mean():.2f} ({np.mean(drop > 0):.0%} higher) | SD {p.std(ddof=1):.2f}", flush=True)
    for L, name in enumerate(LAYERS):       # each layer against the final pooled embedding, and against the layer before, on the same resamples
        r = readouts[name]["test_pearson_r"]["value"]
        readouts[name]["test_pearson_r_minus_final_pooled"] = {"value": round(r - readouts[LAYERS[POOLED]]["test_pearson_r"]["value"], 3), "interval": interval(boot_scores[L][:, 0] - boot_scores[POOLED][:, 0])}
        if L > 0:
            readouts[name]["test_pearson_r_minus_previous_layer"] = {"value": round(r - readouts[LAYERS[L - 1]]["test_pearson_r"]["value"], 3), "interval": interval(boot_scores[L][:, 0] - boot_scores[L - 1][:, 0])}
    checks["final_pooled_readout_vs_main_pipeline_test_predictions_max_abs_diff"] = float(np.abs(predictions[LAYERS[POOLED]] - saved_test_predictions).max())
    assert checks["final_pooled_readout_vs_main_pipeline_test_predictions_max_abs_diff"] < 1e-3 and readouts[LAYERS[POOLED]]["alpha_chosen_on_validation"] == MAIN_ALPHA
    if (OUT / "paper_numbers.json").exists():       # the final pooled row should repeat the main table's SigLIP 2 row
        main_table = json.loads((OUT / "paper_numbers.json").read_text())["runs"]["SigLIP 2 + ridge"]
        ours = readouts[LAYERS[POOLED]]
        checks["final_pooled_row_equals_paper_numbers_json"] = bool(all(ours[a] == main_table[b] for a, b in (("test_pearson_r", "pearson_r"), ("test_rmse", "rmse"), ("funny_or_not_accuracy_top_half", "funny_or_not_accuracy_top_half"), ("pair_mean_drop", "pair_mean_drop"))))
    pd.DataFrame({"index": np.arange(706), "filename": D["rows"].filename, "human_rating": people, **{name: np.round(p, 4) for name, p in predictions.items()}}).to_csv(OUT / "layerwise_test_predictions.csv", index=False)

    # =================================================================================
    # Step 2. Fade-in per layer.  First: reproduce fade_in_test.py for the final pooled embedding.
    # =================================================================================
    print("Step 2: fade-in per layer", flush=True)
    fade_pooled = np.asarray(fade[:, :, :, POOLED])
    old_scores = main_readout.predict(fade_pooled.reshape(-1, DIM)).reshape(n_pairs, 2, len(FADE))       # float32, as in fade_in_test.py
    saved_curves = np.load(ROOT / "artem-tests/fade_in_curves.npz")["scores"]
    saved_results = json.loads((ROOT / "artem-tests/results_fade_in.json").read_text())
    old_keep = (old_scores[:, :, -1] - old_scores[:, :, 0]).min(1) >= CLEAR_RISE
    old_share, old_where, _ = steepest_fifth(old_scores[old_keep])
    # fade_in_test.py's control, line for line: 200 shuffles, seed 0, alpha 10,000, at least 20 pairs
    scale = StandardScaler().fit(main_train["X"])
    Zm, Fm = scale.transform(main_train["X"]), scale.transform(fade_pooled.reshape(-1, DIM)).reshape(fade_pooled.shape)
    solve_m = np.linalg.solve(Zm.T @ Zm + MAIN_ALPHA * np.eye(DIM), Zm.T)
    rng, old_control, old_clear = np.random.default_rng(0), [], CLEAR_RISE / wiggle(old_scores)
    for _ in range(200):
        s = Fm @ (solve_m @ rng.permutation(main_train["y"] - main_train["y"].mean()))
        k = clear_change(s, old_clear, rises_only=False)
        if k.sum() >= 20:
            old_control.append(np.median(steepest_fifth(s[k])[0]))
    reproduction = {
        "our_fade_ratings_vs_saved_curves_max_abs_diff": float(np.abs(old_scores - saved_curves).max()),
        "pairs_used": int(old_keep.sum()), "median_share_of_rise_in_steepest_fifth": round(float(np.median(old_share)), 3),
        "jump_lands_within_10pct_in_mirror_image": round(float((np.abs(old_where[:, 0] - old_where[:, 1]) <= 2).mean()), 3),
        "control_shuffled_readouts": {"average": round(float(np.mean(old_control)), 3), "sd": round(float(np.std(old_control)), 3), "runs": len(old_control)},
        "saved_by_fade_in_test_py": {"pairs_used": saved_results["pairs_used"], "median_share_of_rise_in_steepest_fifth": saved_results["typical_share_of_rise_in_steepest_fifth"],
                                     "jump_lands_within_10pct_in_mirror_image": saved_results["jump_lands_within_10pct_in_mirror_image"], "control_shuffled_readouts": saved_results["control_random_readouts"]},
    }
    reproduction["reproduced"] = bool(all(reproduction[k] == reproduction["saved_by_fade_in_test_py"][k] for k in reproduction["saved_by_fade_in_test_py"]))
    print("  reproduction of fade_in_test.py:", json.dumps({k: v for k, v in reproduction.items() if k != "saved_by_fade_in_test_py"}), flush=True)
    assert reproduction["reproduced"], "could not reproduce fade_in_test.py; stop before trusting the per-layer numbers"
    checks["reproduction_of_fade_in_test_py"] = reproduction
    del fade_pooled, Fm, Zm

    # Standardized features of the faded images, and the rating curves of every layer's own readout: curves[layer, pair, copy, step]
    Fz, curves = {}, np.zeros((N_LAYERS, n_pairs, 2, len(FADE)))
    for L in range(N_LAYERS):
        scaler, _, weights = fit[L]
        Fz[L] = scaler.transform(np.asarray(fade[:, :, :, L], np.float64).reshape(-1, DIM))
        curves[L] = (Fz[L] @ weights + train_mean).reshape(n_pairs, 2, len(FADE))

    # The bar for "a clear rise", in wiggle units. For the final pooled readout it is exactly 0.5 rating points.
    BAR = CLEAR_RISE / wiggle(curves[POOLED])
    folds = np.random.default_rng(SEED_FOLDS).permutation(n_pairs) % 2          # two halves of the pairs, for the cross-fitted bar
    aligned = extras["unchanged"] >= ALIGNED

    def humor_statistics(s, reference):
        """The fade-in measure for one layer's humor readout, with intervals from resampling pairs.
        reference: the final pooled readout's curves, which fix the bar (needed again for the cross-fitted bar)."""
        share, where, rescaled = steepest_fifth(s)
        total = s[:, :, -1] - s[:, :, 0]
        keep = clear_change(s, BAR, rises_only=True)
        either = clear_change(s, BAR, rises_only=False)
        straight = bool(np.abs(s - (s[..., [0]] + total[..., None] * np.linspace(0, 1, len(FADE)))).max() < 1e-6 * np.abs(total).max())
        out = {"wiggle_in_rating_points": float(f"{wiggle(s):.4g}"), "bar_in_rating_points": float(f"{BAR * wiggle(s):.4g}"),
               "curves_are_straight_lines": straight,
               "median_change_edited_to_original_in_rating_points": round(float(np.median(total)), 4),
               "pairs_with_a_clear_rise": int(keep.sum()), "pairs_with_a_clear_fall": int((either & ~keep).sum())}
        # resample pairs; the wiggle unit, and with it the set of qualifying pairs, is recomputed in every resample
        d = bend_difference(s)
        n = n_pairs * d.shape[1]
        boot_wiggle = np.sqrt((d ** 2).sum(1)[PAIR_BOOT].sum(1) / n - (d.sum(1)[PAIR_BOOT].sum(1) / n) ** 2) / np.sqrt(2)
        boot_keep = total.min(1)[PAIR_BOOT] >= BAR * boot_wiggle[:, None]
        out["pairs_with_a_clear_rise_interval"] = [int(v) for v in np.percentile(boot_keep.sum(1), [2.5, 97.5])]
        if keep.sum() >= MIN_PAIRS:
            draws = median_over(share[PAIR_BOOT], boot_keep, MIN_PAIRS)
            out["median_share_in_steepest_fifth"] = {"value": round(float(np.median(share[keep])), 3), "interval": interval(draws[~np.isnan(draws)]),
                                                     "resamples_with_too_few_pairs": int(np.isnan(draws).sum())}
            out["mean_share_in_steepest_fifth"] = round(float(np.mean(share[keep])), 3)
            out["median_share_of_steps_that_go_up"] = round(float(np.median(steps_in_direction(s)[keep])), 3)
            out["median_rescaled_curve_at_25_50_75pct_of_fade"] = [round(float(v), 2) for v in np.median(rescaled[keep].reshape(-1, len(FADE)), 0)[[5, 10, 15]]]
            if not straight:        # for straight lines every window is the steepest, so its place means nothing
                out["steepest_window_in_same_place_in_mirror_image_within_10pct"] = round(float((np.abs(where[keep, 0] - where[keep, 1]) <= 2).mean()), 3)
                out["median_centre_of_steepest_window_pct_of_fade"] = round(float(np.median((where[keep].mean(1) + WINDOW / 2) * 5)), 1)
        else:
            out["median_share_in_steepest_fifth"] = None
        # sensitivity checks
        sens = {}
        med = lambda k: {"pairs": int(k.sum()), "median_share": round(float(np.median(share[k])), 3) if k.sum() >= MIN_PAIRS else None}
        sens["clear_change_in_either_direction"] = med(either)
        sens["bar_halved"], sens["bar_doubled"] = med(clear_change(s, BAR * 0.5, rises_only=True)), med(clear_change(s, BAR * 2, rises_only=True))
        sens["well_aligned_pairs_only"], sens["other_pairs_only"] = med(keep & aligned), med(keep & ~aligned)
        # cross-fitted bar: the wiggle unit is measured on one half of the pairs and applied to the other half
        k = np.zeros(n_pairs, bool)
        for f in (0, 1):
            k[folds == f] = total[folds == f].min(1) >= CLEAR_RISE / wiggle(reference[folds != f]) * wiggle(s[folds != f])
        sens["cross_fitted_bar"] = med(k)
        out["sensitivity"] = sens
        return out, share, keep

    fade_results, humor_share, humor_keep = {}, {}, {}
    for L, name in enumerate(LAYERS):
        fade_results[name], humor_share[L], humor_keep[L] = humor_statistics(curves[L], curves[POOLED])
    assert fade_results[LAYERS[POOLED]]["pairs_with_a_clear_rise"] == reproduction["pairs_used"]
    assert fade_results[LAYERS[POOLED]]["median_share_in_steepest_fifth"]["value"] == reproduction["median_share_of_rise_in_steepest_fifth"]
    # the same pairs at every depth: pairs with a clear rise at every layer from block 1 to the pooled embedding
    at_every_layer = np.all([humor_keep[L] for L in range(1, N_LAYERS)], axis=0)
    for L, name in enumerate(LAYERS):
        fade_results[name]["sensitivity"]["pairs_with_a_clear_rise_at_every_layer_from_1_up"] = {
            "pairs": int(at_every_layer.sum()), "median_share": round(float(np.median(humor_share[L][at_every_layer])), 3) if at_every_layer.sum() >= MIN_PAIRS else None}

    # =================================================================================
    # Step 3. Control per layer: readouts fitted to shuffled training ratings
    # =================================================================================
    print(f"Step 3: {N_SHUFFLE} shuffled readouts per layer", flush=True)
    rng = np.random.default_rng(SEED_SHUFFLE)
    shuffles = np.stack([rng.permutation(len(y["train"])) for _ in range(N_SHUFFLE)])       # the same shuffles for every layer
    centred = y["train"] - train_mean

    def shuffled_curves(L, solve, n):
        """Rating curves of the first n shuffled readouts of layer L: shuffle x pair x copy x step."""
        return (Fz[L] @ (solve @ centred[shuffles[:n]].T)).reshape(n_pairs, 2, len(FADE), n).transpose(3, 0, 1, 2)

    for L, name in enumerate(LAYERS):
        r = fade_results[name]
        s = shuffled_curves(L, fit[L][1], N_SHUFFLE)
        share, _, _ = steepest_fifth(s)
        keep = clear_change(s, BAR, rises_only=False)
        med = median_over(share, keep, MIN_PAIRS_SHUFFLED)
        ok = ~np.isnan(med)
        med30 = median_over(share, keep, MIN_PAIRS)
        control = {"shuffles": N_SHUFFLE, "shuffles_with_at_least_20_pairs": int(ok.sum()), "median_pairs_with_a_clear_change": int(np.median(keep.sum(1))),
                   "fewest_and_most_pairs_with_a_clear_change": [int(keep.sum(1).min()), int(keep.sum(1).max())],
                   "mean_of_median_share": rounded(med[ok].mean()), "sd": rounded(med[ok].std()), "middle_95pct_of_shuffles": interval(med[ok]),
                   "median_share_of_steps_in_the_direction_of_the_change": rounded(np.median(steps_in_direction(s)[keep])),
                   "if_at_least_30_pairs_are_required": {"shuffles": int((~np.isnan(med30)).sum()), "mean_of_median_share": rounded(np.nanmean(med30))},
                   "all_shuffles_pooled_median_share": rounded(np.median(share[keep])),
                   "changes_at_least_twice_the_bar_pooled_median_share": rounded(np.median(share[clear_change(s, BAR * 2, rises_only=False)]))}
        # A looser "same pairs" variant, used in REVIEW_stats_ml.md: every pair with a clear rise for the humor readout in which the
        # shuffled readout moves the same way in both copies, however little. Dividing by small changes inflates it; kept for comparison.
        total = s[..., -1] - s[..., 0]
        loose = median_over(share, humor_keep[L] & (np.sign(total[..., 0]) == np.sign(total[..., 1])), MIN_PAIRS_SHUFFLED)
        control["on_the_humor_readouts_pairs_with_no_bar_on_the_size_of_the_change"] = {"mean_of_median_share": rounded(np.nanmean(loose)), "middle_95pct_of_shuffles": interval(loose[~np.isnan(loose)])}
        r["shuffled_readouts"] = control
        humor = r["median_share_in_steepest_fifth"]
        if r["curves_are_straight_lines"]:
            r["humor_minus_shuffled"] = {"note": "at this layer every rating curve is a straight line, so every readout gives 0.20 and there is nothing to compare"}
        elif humor is not None:
            h = float(np.median(humor_share[L][humor_keep[L]]))
            r["humor_minus_shuffled"] = {
                "difference": round(h - float(med[ok].mean()), 3),
                "share_of_shuffles_at_least_as_abrupt_as_humor": round(float(np.mean(med[ok] >= h)), 3),
                "two_sided_p_among_shuffles": round(float((1 + np.sum(np.abs(med[ok] - med[ok].mean()) >= abs(h - med[ok].mean()))) / (1 + ok.sum())), 4),
            }
            # Pair by pair, on the same pairs: each pair with a clear rise for the humor readout is compared with
            # the shuffled readouts for which that same pair also changes clearly.
            both = keep & humor_keep[L]
            used = np.where(both.sum(0) >= MIN_SHUFFLES_PER_PAIR)[0]
            if len(used) >= MIN_PAIRS:
                a = humor_share[L][used]
                masked = np.where(both[:, used], share[:, used], np.nan)
                b = np.nanmedian(masked, axis=0)                                      # the typical shuffled readout, for each pair
                rank = np.nansum(masked < a, axis=0) / both[:, used].sum(0)           # where the humor readout falls among them (0.5 = typical)
                resample = np.random.default_rng(SEED_PAIRS + 1).integers(0, len(used), (N_BOOT, len(used)))
                r["humor_minus_shuffled"]["pair_by_pair_on_the_same_pairs"] = {
                    "pairs": int(len(used)), "median_shuffled_readouts_per_pair": int(np.median(both[:, used].sum(0))),
                    "humor_median_share": round(float(np.median(a)), 3), "shuffled_median_share": round(float(np.median(b)), 3),
                    "median_difference": {"value": round(float(np.median(a - b)), 3), "interval": interval(np.median((a - b)[resample], 1))},
                    "share_of_shuffled_readouts_less_abrupt_than_humor": {"value": round(float(rank.mean()), 3), "interval": interval(rank[resample].mean(1))},
                }
        # the same two measurements with the main pipeline's penalty (10,000) at every layer, 200 shuffles
        # (the features are standardized the same way whatever the penalty, so Fz[L] serves again)
        _, solve_fixed, weights_fixed = fit_fixed[L]
        humor_fixed = (Fz[L] @ weights_fixed + train_mean).reshape(n_pairs, 2, len(FADE))
        keep_fixed = clear_change(humor_fixed, BAR, rises_only=True)
        s_fixed = shuffled_curves(L, solve_fixed, 200)
        med_fixed = median_over(steepest_fifth(s_fixed)[0], clear_change(s_fixed, BAR, rises_only=False), MIN_PAIRS_SHUFFLED)
        r["with_alpha_10000_at_every_layer"] = {"pairs_with_a_clear_rise": int(keep_fixed.sum()),
                                                "humor_median_share": rounded(np.median(steepest_fifth(humor_fixed)[0][keep_fixed])) if keep_fixed.sum() >= MIN_PAIRS else None,
                                                "shuffled_mean_of_median_share_200_shuffles": rounded(np.nanmean(med_fixed))}
        del s, share, keep, total, s_fixed

    # =================================================================================
    # Step 4. Anchor: a random linear readout of the pixels rises in a straight line
    # =================================================================================
    pixel_scores = extras["pixel_scores"]                                   # readout x pair x copy x step, every pair counted
    pixel_share = steepest_fifth(pixel_scores)[0]
    pixel_total = np.abs(pixel_scores[..., -1] - pixel_scores[..., 0])
    off_line = np.abs(pixel_scores - (pixel_scores[..., [0]] + (pixel_scores[..., [-1]] - pixel_scores[..., [0]]) * FADE.astype(np.float64))).max(-1)
    pixel_path = np.concatenate([np.zeros((n_pairs, 2, 1)), np.cumsum(extras["pixel_steps"], -1)], -1)
    pixel_path_share = steepest_fifth(pixel_path)[0]
    worst = np.unravel_index(np.abs(pixel_share - 0.2).argmax(), pixel_share.shape)
    anchor = {"random_linear_readouts_of_pixels": N_PIXEL_READOUTS, "pairs": n_pairs,
              "median_share_in_steepest_fifth": [round(float(v), 6) for v in np.median(pixel_share, 1)],
              "share_of_pairs_within_0.0001_of_0.20": round(float(np.mean(np.abs(pixel_share - 0.2) < 1e-4)), 4),
              "largest_departure_from_0.20": float(f"{np.abs(pixel_share - 0.2).max():.2g}"),
              "largest_departure_comes_from": f"a pair whose random readout barely changes from the edited to the original image (change {pixel_total[worst].min():.2f}, against a median of {np.median(pixel_total):.0f}), "
                                              "so the rounding of the blended pixels to single precision shows",
              "largest_distance_from_a_straight_line_in_readout_units": float(f"{off_line.max():.2g}"), "median_change_edited_to_original_in_readout_units": round(float(np.median(pixel_total)), 1),
              "pixel_space_path_length_share_median": round(float(np.median(pixel_path_share)), 6),
              "pixel_space_path_length_largest_departure_from_0.20": float(f"{np.abs(pixel_path_share - 0.2).max():.2g}")}
    assert np.abs(np.median(pixel_share, 1) - 0.2).max() < 1e-6 and np.abs(pixel_share - 0.2).max() < 1e-3 and np.abs(pixel_path_share - 0.2).max() < 1e-5, "the pixel anchor is not 0.20"
    print("Step 4: pixel anchor: median share", anchor["median_share_in_steepest_fifth"], "largest departure from 0.20:", anchor["largest_departure_from_0.20"], flush=True)

    # =================================================================================
    # Step 5. Path length per layer (no readout)
    # =================================================================================
    print("Step 5: path length per layer", flush=True)
    path_results, path_curves = {}, np.zeros((N_LAYERS, n_pairs, 2, len(FADE)))

    def path_statistics(F):
        """F: pair x copy x step x feature. Distance moved at each step, as a running share of the whole path."""
        steps = np.linalg.norm(np.diff(F, axis=2), axis=-1)
        travelled = np.concatenate([np.zeros((n_pairs, 2, 1)), np.cumsum(steps, -1)], -1)
        share, where, curve = steepest_fifth(travelled)
        same_copy = (curve[..., WINDOW:] - curve[..., :-WINDOW]).max(-1).mean(-1)       # steepest window found and measured in the same copy
        straightness = (np.linalg.norm(F[:, :, -1] - F[:, :, 0], axis=-1) / travelled[..., -1]).mean(-1)       # 1 = the features move in a straight line
        # progress along the straight line from the edited image's features to the original's
        chord = F[:, :, -1] - F[:, :, 0]
        progress = np.einsum("pcsf,pcf->pcs", F - F[:, :, [0]], chord) / (chord ** 2).sum(-1)[..., None]
        return share, where, curve, same_copy, straightness, steepest_fifth(progress)[0]

    for L, name in enumerate(LAYERS):
        share, where, curve, same_copy, straightness, progress_share = path_statistics(Fz[L].reshape(n_pairs, 2, len(FADE), DIM))
        raw_share = path_statistics(np.asarray(fade[:, :, :, L], np.float64))[0]
        path_curves[L] = curve
        k = humor_keep[L]
        straight = bool(np.abs(curve - np.linspace(0, 1, len(FADE))).max() < 1e-4)
        path_results[name] = {
            "pairs": n_pairs, "path_is_a_straight_line_at_constant_speed": straight,
            "median_share_of_path_in_steepest_fifth": {"value": round(float(np.median(share)), 3), "interval": interval(np.median(share[PAIR_BOOT], 1))},
            "mean_share_of_path_in_steepest_fifth": round(float(share.mean()), 3),
            "steepest_window_in_same_place_in_mirror_image_within_10pct": None if straight else round(float((np.abs(where[:, 0] - where[:, 1]) <= 2).mean()), 3),
            "median_centre_of_steepest_window_pct_of_fade": None if straight else round(float(np.median((where.mean(1) + WINDOW / 2) * 5)), 1),
            "median_share_on_pairs_with_a_clear_rise": round(float(np.median(share[k])), 3) if k.sum() >= MIN_PAIRS else None,
            "median_share_well_aligned_pairs_only": round(float(np.median(share[aligned])), 3),
            "median_share_window_found_and_measured_in_same_copy": round(float(np.median(same_copy)), 3),
            "median_share_raw_features_not_standardized": round(float(np.median(raw_share)), 3),
            "median_straightness_of_path": round(float(np.median(straightness)), 3),
            "median_share_of_path_covered_at_25_50_75pct_of_fade": [round(float(v), 2) for v in np.median(curve.reshape(-1, len(FADE)), 0)[[5, 10, 15]]],
            "progress_along_straight_line_median_share_in_steepest_fifth": {"value": round(float(np.median(progress_share)), 3), "interval": interval(np.median(progress_share[PAIR_BOOT], 1))},
            "progress_along_straight_line_median_share_on_pairs_with_a_clear_rise": round(float(np.median(progress_share[k])), 3) if k.sum() >= MIN_PAIRS else None,
        }
    del Fz

    # =================================================================================
    # Summary, files, figures
    # =================================================================================
    np.savez_compressed(OUT / "layerwise_curves.npz", layers=np.array(LAYERS), fade=FADE, rating_curves=curves.astype(np.float32), path_curves=path_curves.astype(np.float32),
                        clear_rise=np.stack([humor_keep[L] for L in range(N_LAYERS)]), share=np.stack([humor_share[L] for L in range(N_LAYERS)]).astype(np.float32))
    rows = []
    for L, name in enumerate(LAYERS):
        a, b, c = readouts[name], fade_results[name], path_results[name]
        m, sh, same = b["median_share_in_steepest_fifth"], b["shuffled_readouts"], b.get("humor_minus_shuffled", {}).get("pair_by_pair_on_the_same_pairs")
        rows.append({"layer": name, "alpha": a["alpha_chosen_on_validation"], "test_r": a["test_pearson_r"]["value"], "test_r_interval": a["test_pearson_r"]["interval"],
                     "test_r_within_edit_status": a["test_pearson_r_within_edit_status"]["value"], "test_r_within_edit_status_interval": a["test_pearson_r_within_edit_status"]["interval"],
                     "test_rmse": a["test_rmse"]["value"], "test_rmse_interval": a["test_rmse"]["interval"], "funny_or_not": a["funny_or_not_accuracy_top_half"]["value"],
                     "pair_drop": a["pair_mean_drop"]["value"], "original_rated_higher": a["pair_original_rated_higher_share"]["value"],
                     "pairs_with_clear_rise": b["pairs_with_a_clear_rise"], "humor_share": m["value"] if m else None, "humor_share_interval": m["interval"] if m else None,
                     "shuffled_share": sh["mean_of_median_share"], "shuffled_middle_95pct": sh["middle_95pct_of_shuffles"],
                     "share_of_shuffles_at_least_as_abrupt_as_humor": b.get("humor_minus_shuffled", {}).get("share_of_shuffles_at_least_as_abrupt_as_humor"),
                     "two_sided_p": b.get("humor_minus_shuffled", {}).get("two_sided_p_among_shuffles"),
                     "same_pairs_difference": same["median_difference"]["value"] if same else None, "same_pairs_difference_interval": same["median_difference"]["interval"] if same else None,
                     "path_share": c["median_share_of_path_in_steepest_fifth"]["value"], "path_share_interval": c["median_share_of_path_in_steepest_fifth"]["interval"],
                     "progress_share": c["progress_along_straight_line_median_share_in_steepest_fifth"]["value"]})
    out = {
        "question": "At which depth of the SigLIP 2 image encoder does a linear readout start to predict funniness, and at which depth does the abrupt response to a faded-in joke arise?",
        "setup": {**{k: meta[k] for k in ("checkpoint", "snapshot", "device", "torch", "transformers", "image_processor")}, "layers": LAYERS,
                  "features_per_layer": DIM, "pooling": "layers 0 to 12: mean over the 196 patch tokens; final pooled: model.get_image_features (the main pipeline's embedding)",
                  "images": {s: int(len(v)) for s, v in y.items()}, "test_images_edited_copies": int(edited.sum()), "test_images_unedited": int((~edited).sum()),
                  "fade": {"pairs": n_pairs, "copies": 2, "steps": len(FADE), "images": int(n_pairs * 2 * len(FADE))},
                  "readout": "StandardScaler + Ridge fitted on the training images; alpha chosen from 0.001 to 100,000 (nine values) by validation RMSE",
                  "intervals": f"percentile 95% intervals from {N_BOOT} bootstrap resamples; test-set scores resample scenes (an original and its edited copy stay together), pair scores resample the {n_pairs} pairs",
                  "clear_rise_rule": f"a pair counts when the rating rises by at least {BAR:.3f} wiggle units in both the plain and the mirror copy; one wiggle unit is the readout's own plain-vs-mirror difference in curve shape; "
                                     f"{BAR:.3f} is fixed so that the bar equals {CLEAR_RISE} rating points for the final pooled readout, as in fade_in_test.py",
                  "bar_in_wiggle_units": round(float(BAR), 4), "minimum_pairs_to_report_a_layer": MIN_PAIRS, "minimum_pairs_for_one_shuffled_readout": MIN_PAIRS_SHUFFLED,
                  "shuffled_readouts_per_layer": N_SHUFFLE, "well_aligned_pairs": int(aligned.sum()), "training_mean": round(train_mean, 4), "training_mean_baseline_test_rmse": round(baseline_rmse, 3)},
        "checks": checks, "pixel_anchor": anchor, "reference_curves_share_in_steepest_fifth": reference_curves(),
        "table": rows, "readouts": readouts, "fade_in": fade_results, "path_length": path_results,
    }
    out = without_negative_zero(out)
    (OUT / "layerwise.json").write_text(json.dumps(out, indent=2))
    show = pd.DataFrame(rows)[["layer", "alpha", "test_r", "test_r_within_edit_status", "test_rmse", "funny_or_not", "pair_drop", "original_rated_higher", "pairs_with_clear_rise",
                               "humor_share", "shuffled_share", "share_of_shuffles_at_least_as_abrupt_as_humor", "same_pairs_difference", "path_share", "progress_share"]]
    print(show.rename(columns={"test_r_within_edit_status": "r_within", "original_rated_higher": "orig_higher", "pairs_with_clear_rise": "pairs", "same_pairs_difference": "same_pairs",
                               "share_of_shuffles_at_least_as_abrupt_as_humor": "shuffles_as_abrupt"}).to_string(index=False), flush=True)
    make_figures(out)
    print(f"saved {OUT / 'layerwise.json'} and figures ({time.time() - started:.0f} s)")


# =====================================================================================
# Figures: 5.5 inches wide, 8 pt Arial; blue = the ridge readout of SigLIP 2, gray = controls and reference lines
# =====================================================================================
def make_figures(out):
    plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8})
    WIDTH = 5.5
    x = np.array(list(range(13)) + [14.2])          # the final pooled embedding sits apart from the 13 patch-averaged layers
    names = out["setup"]["layers"]
    dashes = (0, (4, 3))

    def series(ax, entries, color, marker, label, offset=0.0, style="-", hollow=False, size=3.4):
        """One point per layer with its interval. The 13 patch-averaged layers are joined; the pooled embedding stands apart."""
        has = np.array([e is not None for e in entries])
        v = np.array([e["value"] if e else np.nan for e in entries])
        lo, hi = (np.array([e["interval"][i] if e else np.nan for e in entries]) for i in (0, 1))
        joined = has & (np.arange(len(x)) < 13)
        ax.plot(x[joined] + offset, v[joined], ls=style, color=color, lw=0.9, zorder=2)
        ax.errorbar(x[has] + offset, v[has], yerr=[v[has] - lo[has], hi[has] - v[has]], fmt=marker, ms=size, color=color, mfc="white" if hollow else color, mew=0.9,
                    elinewidth=0.8, capsize=1.8, capthick=0.8, zorder=3, label=label)

    def layer_axis(ax, every, label):
        ticks = list(range(0, 13, every))
        ax.set_xticks(ticks + [14.2])
        ax.set_xticklabels([str(t) for t in ticks] + ["final\npooled"])
        ax.set_xlim(-0.7, 15.2)
        ax.set_xlabel(label)

    def save(fig, stem):
        fig.savefig(OUT / f"{stem}.pdf")
        fig.savefig(OUT / f"{stem}.png", dpi=300)
        plt.close(fig)
        print("  saved", stem, flush=True)

    LONG, SHORT = "Layer of the SigLIP 2 image encoder (0 = patch embedding, 1 to 12 = transformer blocks)", "Encoder layer (0 = patch embedding)"
    fade_in = [out["fade_in"][n] for n in names]
    humor = [f["median_share_in_steepest_fifth"] for f in fade_in]
    shuffled = [{"value": f["shuffled_readouts"]["mean_of_median_share"], "interval": f["shuffled_readouts"]["middle_95pct_of_shuffles"]} for f in fade_in]
    path = [out["path_length"][n]["median_share_of_path_in_steepest_fifth"] for n in names]

    def draw_r(ax, every, label, two_line_legend):
        ax.axhline(0, color=GRAY, lw=0.8, ls=dashes)
        series(ax, [out["readouts"][n]["test_pearson_r"] for n in names], BLUE, "o", "All 706 test images", offset=-0.09)
        series(ax, [out["readouts"][n]["test_pearson_r_within_edit_status"] for n in names], BLUE, "o", "Within edited copies and\nwithin unedited images" if two_line_legend else "Within edited copies and within unedited images",
               offset=0.09, style=dashes, hollow=True)
        ax.set_ylabel("Correlation with people's ratings\n(Pearson r, test images)")
        ax.set_ylim(-0.12, 0.8)
        ax.set_yticks(np.arange(0, 0.71, 0.1))
        layer_axis(ax, every, label)
        ax.legend(loc="upper left", handletextpad=0.4, borderaxespad=0.1, labelspacing=0.3)

    def draw_readouts(ax, every, label):
        ax.axhline(0.2, color=GRAY, lw=0.8, ls=dashes)
        series(ax, shuffled, GRAY, "D", "Readouts of shuffled ratings", offset=0.16, size=3.0)
        series(ax, humor, BLUE, "o", "Humor readout", offset=-0.16)
        ax.set_ylabel("Share of the rating rise inside\nthe steepest fifth of the fade")
        ax.set_ylim(0.15, 0.92)
        ax.set_yticks(np.arange(0.2, 0.81, 0.1))
        layer_axis(ax, every, label)
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[::-1], labels[::-1], loc="upper left", handletextpad=0.4, borderaxespad=0.1, labelspacing=0.3)

    def draw_path(ax, every, label):
        ax.axhline(0.2, color=GRAY, lw=0.8, ls=dashes)
        series(ax, path, BLUE, "s", "Features, no readout", hollow=True)
        ax.set_ylabel("Share of the distance the features\nmove inside the steepest fifth")
        ax.set_ylim(0.15, 0.92)
        ax.set_yticks(np.arange(0.2, 0.81, 0.1))
        layer_axis(ax, every, label)

    # (i) correlation with people by layer
    fig, ax = plt.subplots(figsize=(WIDTH, 2.6))
    draw_r(ax, 1, LONG, two_line_legend=False)
    fig.tight_layout(pad=0.4)
    save(fig, "layerwise_r_by_layer")

    # (ii) abruptness by layer: readouts (a) and the features themselves (b)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6))
    draw_readouts(axes[0], 2, SHORT)
    draw_path(axes[1], 2, SHORT)
    axes[0].text(15.1, 0.207, "steady rise", ha="right", va="bottom")
    axes[1].text(15.1, 0.207, "steady movement", ha="right", va="bottom")
    for ax, letter in zip(axes, "ab"):
        ax.text(-0.3, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    fig.tight_layout(pad=0.4, w_pad=1.2)
    save(fig, "layerwise_abruptness")

    # both questions in one figure, for a report that is short of space: (a) correlation, (b) the three abruptness measures
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6))
    draw_r(axes[0], 2, SHORT, two_line_legend=True)
    ax = axes[1]
    ax.axhline(0.2, color=GRAY, lw=0.8, ls=dashes)
    series(ax, shuffled, GRAY, "D", "Readouts of shuffled ratings", offset=0.2, size=3.0)
    series(ax, humor, BLUE, "o", "Humor readout", offset=-0.2)
    series(ax, path, BLUE, "s", "Features, no readout\n(distance moved)", style=dashes, hollow=True)
    ax.set_ylabel("Share of the change inside\nthe steepest fifth of the fade")
    ax.set_ylim(0.15, 0.98)
    ax.set_yticks(np.arange(0.2, 0.81, 0.1))
    layer_axis(ax, 2, SHORT)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend([handles[1], handles[0], handles[2]], [labels[1], labels[0], labels[2]], loc="upper left", handletextpad=0.4, borderaxespad=0.1, labelspacing=0.3)
    ax.text(15.1, 0.207, "steady", ha="right", va="bottom")
    for ax, letter in zip(axes, "ab"):
        ax.text(-0.3, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    fig.tight_layout(pad=0.4, w_pad=1.2)
    save(fig, "layerwise_combined")


if __name__ == "__main__":
    main()
