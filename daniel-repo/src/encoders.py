"""Frozen pretrained image encoders: picture -> processor -> encoder -> feature vector."""

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

from src.config import ENCODERS


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class FrozenImageEncoder:
    """Wraps a pretrained vision-language model and its matching image processor."""

    def __init__(self, encoder: str, device: torch.device | None = None):
        if encoder not in ENCODERS:
            raise ValueError(f"encoder must be one of {list(ENCODERS)}, got {encoder!r}")
        self.checkpoint = ENCODERS[encoder]
        self.device = device or get_device()
        self.processor = AutoImageProcessor.from_pretrained(self.checkpoint)
        self.model = AutoModel.from_pretrained(self.checkpoint).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def encode(self, images: list[Image.Image]) -> np.ndarray:
        """Return an (n_images, feature_dim) array of image embeddings."""
        images = [img.convert("RGB") for img in images]
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        out = self.model.get_image_features(**inputs)
        # Newer transformers versions return a model-output object instead of a tensor.
        if not isinstance(out, torch.Tensor):
            out = out.pooler_output
        return out.float().cpu().numpy()
