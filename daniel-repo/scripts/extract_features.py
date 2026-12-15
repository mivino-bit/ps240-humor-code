"""Step 1-3: encode every HumorDB image with a frozen encoder and save feature arrays.

Usage:
    python -m scripts.extract_features --encoder siglip2
    python -m scripts.extract_features --encoder clip
"""

import argparse

import numpy as np
from tqdm import tqdm

from src.config import ENCODERS, SPLITS, TARGET_COLUMN, features_path
from src.data import load_split
from src.encoders import FrozenImageEncoder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", choices=list(ENCODERS), default="siglip2")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    encoder = FrozenImageEncoder(args.encoder)
    print(f"Encoder: {encoder.checkpoint} on {encoder.device}")

    for split in SPLITS:
        out_path = features_path(args.encoder, split)
        if out_path.exists() and not args.overwrite:
            print(f"[{split}] {out_path.name} already exists, skipping (use --overwrite)")
            continue

        ds = load_split(split)
        feats = []
        for start in tqdm(range(0, len(ds), args.batch_size), desc=split):
            batch = ds[start : start + args.batch_size]
            feats.append(encoder.encode(batch["image"]))

        X = np.concatenate(feats).astype(np.float32)
        y = np.asarray(ds[TARGET_COLUMN], dtype=np.float32)
        np.savez_compressed(out_path, X=X, y=y, index=np.arange(len(ds)))
        print(f"[{split}] saved X{X.shape}, y{y.shape} -> {out_path}")


if __name__ == "__main__":
    main()
