"""Project-wide settings: dataset, encoders, and output locations."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data
DATASET_NAME = "kreimanlab/HumorDB"
TARGET_COLUMN = "range_ratings_mean"
SPLITS = ("train", "validation", "test")
RATING_MIN, RATING_MAX = 1.0, 10.0

# Frozen image encoders. "siglip2" is the primary model; "clip" is the extension.
ENCODERS = {
    "siglip2": "google/siglip2-base-patch16-224",
    "clip": "openai/clip-vit-base-patch32",
}

# Ridge regularization strengths searched on the validation split.
RIDGE_ALPHAS = [10.0**k for k in range(-3, 6)]

SEED = 0

# Outputs
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FEATURES_DIR = OUTPUT_DIR / "features"
MODELS_DIR = OUTPUT_DIR / "models"
PREDICTIONS_DIR = OUTPUT_DIR / "predictions"
METRICS_DIR = OUTPUT_DIR / "metrics"
FIGURES_DIR = OUTPUT_DIR / "figures"

for _d in (FEATURES_DIR, MODELS_DIR, PREDICTIONS_DIR, METRICS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def features_path(encoder: str, split: str) -> Path:
    return FEATURES_DIR / f"{encoder}_{split}.npz"
