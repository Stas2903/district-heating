"""Patch encoders: images in, a grid of patch embeddings out.

``OpenClipEncoder`` is the real one (frozen OpenCLIP ViT-B/16). It needs the
``vision`` extra (torch + open_clip) and downloads the weights on first use.

``PixelPatchEncoder`` is a tiny deterministic stand-in with the same output
shape. It describes each 16x16 patch by its down-sampled pixels, so it reacts
to line-shape changes the same way in principle, but it is not a learned
representation. It exists so the tests and the offline demo run without
torch or a network connection.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from PIL import Image

GRID = 14  # ViT-B/16 at 224 px -> 14 x 14 patches
IMAGE_SIZE = 224


class PatchEncoder(Protocol):
    name: str

    def encode(self, images: list[np.ndarray]) -> np.ndarray:
        """Return float array of shape (n_images, GRID * GRID, dim)."""
        ...


class PixelPatchEncoder:
    """Deterministic, dependency-free encoder used in tests and offline runs."""

    name = "pixel-patch (offline stand-in)"

    def __init__(self, cell: int = 4):
        if (IMAGE_SIZE // GRID) % cell:
            raise ValueError("cell must divide the patch size")
        self.cell = cell

    def encode(self, images: list[np.ndarray]) -> np.ndarray:
        patch = IMAGE_SIZE // GRID
        out = []
        for img in images:
            gray = np.asarray(
                Image.fromarray(np.asarray(img, dtype=np.uint8)).convert("L").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR),
                dtype=np.float32,
            )
            ink = 1.0 - gray / 255.0  # line pixels -> ~1, background -> 0
            # (GRID, patch, GRID, patch) -> average to cell x cell inside each patch
            p = ink.reshape(GRID, patch, GRID, patch)
            c = self.cell
            pooled = p.reshape(GRID, c, patch // c, GRID, c, patch // c).mean(axis=(2, 5))
            feats = pooled.transpose(0, 2, 1, 3).reshape(GRID * GRID, c * c)
            # A constant offset keeps blank patches comparable under cosine similarity.
            feats = np.concatenate([feats, np.full((GRID * GRID, 1), 0.05, np.float32)], axis=1)
            out.append(feats)
        return np.stack(out).astype(np.float32)


class OpenClipEncoder:
    """Frozen OpenCLIP ViT-B/16 patch tokens (CLS token dropped)."""

    def __init__(self, model_name: str = "ViT-B-16", pretrained: str = "laion400m_e32", batch_size: int = 32):
        try:
            import open_clip
            import torch
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise ImportError(
                "The CLIP encoder needs the 'vision' extra: pip install -e '.[vision]'"
            ) from exc
        self._torch = torch
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.model.eval()
        self.batch_size = batch_size
        self.name = f"OpenCLIP {model_name} ({pretrained})"

    def encode(self, images: list[np.ndarray]) -> np.ndarray:  # pragma: no cover - needs weights
        torch = self._torch
        visual = self.model.visual
        chunks = []
        with torch.no_grad():
            for i in range(0, len(images), self.batch_size):
                batch = torch.stack([self.preprocess(Image.fromarray(im)) for im in images[i : i + self.batch_size]])
                # Patch tokens are taken before pooling. ``_embeds`` is a private
                # open_clip helper (checked against the pinned open_clip_torch 4.2.2).
                tokens = visual.transformer(visual._embeds(batch))
                if hasattr(visual, "ln_post"):
                    tokens = visual.ln_post(tokens)
                if tokens.shape[1] != 1 + GRID * GRID:
                    raise RuntimeError(f"unexpected token count {tokens.shape[1]}")
                chunks.append(tokens[:, 1:, :].float().cpu().numpy())
        return np.concatenate(chunks, axis=0)


def make_encoder(kind: str) -> PatchEncoder:
    if kind == "clip":
        return OpenClipEncoder()
    if kind == "fake":
        return PixelPatchEncoder()
    raise ValueError(f"unknown encoder {kind!r}; use 'clip' or 'fake'")
