"""Loading HumorDB images and human funniness ratings."""

from datasets import Dataset, load_dataset

from src.config import DATASET_NAME, SPLITS, TARGET_COLUMN


def load_split(split: str) -> Dataset:
    """Return one of the dataset's provided splits, keeping only the image and target rating."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    ds = load_dataset(DATASET_NAME, split=split)
    return ds.select_columns(["image", TARGET_COLUMN])
