"""Shared loading code for the report analyses.

Every script in this folder imports from here, so all of them use the same test images in the
same order, the same six runs, and the same way of resampling.

Rows are the 706 images of the HumorDB test split, in the order of the Hugging Face test file
(index 0 to 705), which is also the order of pairs/test_rows.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

BLUE, ORANGE, GRAY, BLACK = "#1f77b4", "#ff7f0e", "#9E9E9E", "#000000"

# name used in the report -> (per-image file, column with the rating, kind)
# The GPT runs are Dan's runs through the OpenAI API (added to the repository on Dec 12, 2026).
API = ROOT / "daniel-repo/outputs/predictions"
RUNS = {
    "CLIP + ridge": (ROOT / "all-models/predictions/clip_ridge_test.csv", "predicted_rating", "ridge"),
    "SigLIP 2 + ridge": (ROOT / "daniel-repo/outputs/predictions/siglip2_ridge_test.csv", "predicted_rating", "ridge"),
    "GPT-6.1 Terra (no reasoning)": (API / "openai_gpt-6.1-terra_effort-none_zeroshot_test.csv", "predicted_rating", "frontier"),
    "GPT-6.1 Terra (medium reasoning)": (API / "openai_gpt-6.1-terra_effort-medium_zeroshot_test.csv", "predicted_rating", "frontier"),
    "GPT-6.2 Sol": (API / "openai_gpt-6.2-sol_effort-medium_zeroshot_test.csv", "predicted_rating", "frontier"),
    "Claude Opus 5.5": (ROOT / "all-models/predictions/anthropic_claude-opus-5-5_effort-medium_zeroshot_cli_test.csv", "predicted_rating", "frontier"),
}
# "Claude Opus 5.5" (called "Opus 5.5" in the paper) is the Dec 14 run asked the same way as the GPT models: the same
# instruction, one image per call, no examples (all-models/run_claude_via_cli.py). The earlier Opus run with 24 rated
# examples (claude-ratings/) is no longer used by any analysis here.
OPUS_FADE = ROOT / "all-models/predictions/anthropic_claude-opus-5-5_effort-medium_zeroshot_cli_fade.csv"
# A second run of the same three GPT settings, made on Dec 7 through the Codex command-line tool.
SECOND_RUNS = {
    "GPT-6.1 Terra (no reasoning)": ROOT / "all-models/predictions/openai_gpt-6.1-terra_effort-none_zeroshot_codex_test.csv",
    "GPT-6.1 Terra (medium reasoning)": ROOT / "all-models/predictions/openai_gpt-6.1-terra_effort-medium_zeroshot_codex_test.csv",
    "GPT-6.2 Sol": ROOT / "all-models/predictions/openai_gpt-6.2-sol_effort-medium_zeroshot_codex_test.csv",
}
# One more API run, used only for the reasoning-effort comparison.
SOL_HIGH = API / "openai_gpt-6.2-sol_effort-high_zeroshot_test.csv"
SHORT = {"CLIP + ridge": "CLIP", "SigLIP 2 + ridge": "SigLIP 2", "GPT-6.1 Terra (no reasoning)": "Terra (none)",
         "GPT-6.1 Terra (medium reasoning)": "Terra (medium)", "GPT-6.2 Sol": "Sol", "Claude Opus 5.5": "Opus 5.5"}
COLOR = {name: (BLUE if kind == "ridge" else ORANGE) for name, (_, _, kind) in RUNS.items()}


def load():
    """Return a dict with people's ratings, the funny label, the pairs, scenes and every run's ratings."""
    rows = pd.read_csv(ROOT / "pairs/test_rows.csv").sort_values("index").reset_index(drop=True)
    assert len(rows) == 706 and (rows["index"].to_numpy() == np.arange(706)).all()
    people = rows.human_rating.to_numpy(float)
    funny = rows.binary_rating.to_numpy() == 1
    pairs = pd.read_csv(ROOT / "pairs/test_pairs.csv")
    orig, edit = pairs.original_index.to_numpy(), pairs.edited_index.to_numpy()

    # A scene is an original together with its edited copy; an unpaired image is its own scene.
    scene = np.arange(706)
    scene[edit] = scene[orig]
    _, scene = np.unique(scene, return_inverse=True)
    members = [np.where(scene == k)[0] for k in range(scene.max() + 1)]

    edited = np.isin(rows.filename.str.extract(r"^([A-Za-z]+)")[0], ["M", "FM"]).astype(bool)   # M and FM are edited copies

    ratings = {}
    for name, (path, column, _) in RUNS.items():
        d = pd.read_csv(path).sort_values("index").reset_index(drop=True)
        assert len(d) == 706 and np.allclose(d.human_rating.to_numpy(float), people, atol=1e-3), f"{path.name} does not line up with the test set"
        ratings[name] = d[column].to_numpy(float)
    return dict(rows=rows, people=people, funny=funny, edited=edited, pairs=pairs, orig=orig, edit=edit,
                scene=scene, members=members, ratings=ratings)


def load_file(path, column="predicted_rating"):
    """Ratings from one per-image file, in test-row order, checked against people's ratings."""
    people = pd.read_csv(ROOT / "pairs/test_rows.csv").sort_values("index").human_rating.to_numpy(float)
    d = pd.read_csv(path).sort_values("index").reset_index(drop=True)
    assert len(d) == 706 and np.allclose(d.human_rating.to_numpy(float), people, atol=1e-3), f"{path.name} does not line up with the test set"
    return d[column].to_numpy(float)


def scene_bootstrap(members, n_boot=10000, seed=240):
    """Yield arrays of image rows; each one resamples whole scenes with replacement."""
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        yield np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])


def interval(values, level=95):
    lo, hi = np.percentile(np.asarray(values, float), [(100 - level) / 2, 100 - (100 - level) / 2])
    return [round(float(lo), 3), round(float(hi), 3)]
