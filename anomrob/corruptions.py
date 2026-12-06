"""Photometric image corruptions for robustness tests.

All corruptions are *photometric* (no geometry changes), so the ground-truth
defect masks stay valid. Severity parameters are defined at the model input
resolution (see ``data.build_resized_base``), so that e.g. noise is not
averaged away by a later down-scaling step.
"""
from __future__ import annotations

import io
import zlib

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

# index 0 -> severity 1 (mild), index 2 -> severity 3 (strong)
SEVERITIES: dict[str, list[float]] = {
    "gaussian_noise": [0.02, 0.05, 0.10],  # sigma as a fraction of the 0..255 range
    "gaussian_blur": [0.5, 1.0, 2.0],      # radius in pixels at input resolution
    "brightness": [0.75, 0.50, 0.30],      # multiplicative factor (<1 = darker)
    "contrast": [0.80, 0.60, 0.40],        # factor (<1 = flatter image)
    "jpeg": [50, 25, 10],                  # JPEG quality (lower = stronger artifacts)
}
NAMES = tuple(SEVERITIES)


def apply_corruption(
    img: Image.Image, name: str | None, severity: int, seed: int = 0, key: str = ""
) -> Image.Image:
    """Return a corrupted RGB copy of ``img``.

    ``key`` (e.g. the image's relative path) makes random corruptions
    deterministic per image: same (seed, key) -> same noise.
    """
    img = img.convert("RGB")
    if name in (None, "none"):
        return img.copy()
    if name not in SEVERITIES:
        raise ValueError(f"unknown corruption {name!r}; choose from {NAMES}")
    if severity not in (1, 2, 3):
        raise ValueError("severity must be 1, 2 or 3")
    p = SEVERITIES[name][severity - 1]

    if name == "gaussian_noise":
        rng = np.random.default_rng([seed, zlib.crc32(key.encode("utf-8"))])
        arr = np.asarray(img, dtype=np.float32)
        arr = arr + rng.normal(0.0, p * 255.0, arr.shape).astype(np.float32)
        return Image.fromarray(np.clip(arr, 0, 255).round().astype(np.uint8))
    if name == "gaussian_blur":
        return img.filter(ImageFilter.GaussianBlur(radius=p))
    if name == "brightness":
        return ImageEnhance.Brightness(img).enhance(p)
    if name == "contrast":
        return ImageEnhance.Contrast(img).enhance(p)
    if name == "jpeg":
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=int(p))
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    raise AssertionError("unreachable")
