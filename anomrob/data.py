"""Dataset preparation: download MVTec AD, build resized base, build test/train variants.

Layout produced (Anomalib's MVTec AD layout), one root per variant:

    <root>/<category>/train/good/*.png
    <root>/<category>/test/<defect_type>/*.png
    <root>/<category>/ground_truth/<defect_type>/*_mask.png

Protocols
---------
A. native      - original MVTec AD images (used for the paper-reproduction table).
B. resized-256 - every image (train, test, masks) is resized once with the same
                 function; corruptions are applied to the *test* images of this
                 base only. The "clean" variant of B is the control for all
                 robustness deltas, so train/test preprocessing never differs.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

from PIL import Image

from .corruptions import apply_corruption

HF_REPO = "TheoM55/mvtec_all_objects_split"  # community mirror; check the license of MVTec AD
CATEGORIES = (
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
    "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper",
)
# Chosen before running any experiment: 2 easy objects/textures, 3 harder ones.
ROBUSTNESS_CATEGORIES = ("bottle", "carpet", "screw", "pill", "transistor")


def download_mvtec_hf(category: str, root: str | Path) -> Path:
    """Fetch one MVTec AD category from the HuggingFace mirror into Anomalib's layout."""
    from datasets import load_dataset  # pip install datasets

    out_root = Path(root) / category
    good = out_root / "train" / "good"
    if good.exists() and any(good.iterdir()):
        return out_root

    train_ds = load_dataset(HF_REPO, split=f"{category}.train")
    test_ds = load_dataset(HF_REPO, split=f"{category}.test")

    good.mkdir(parents=True, exist_ok=True)
    for i, sample in enumerate(train_ds):
        sample["image_path"].convert("RGB").save(good / f"{i:03d}.png")

    counts: dict[str, int] = {}
    for sample in test_ds:
        defect = sample["defect"]
        counts[defect] = counts.get(defect, 0) + 1
        idx = counts[defect]
        d = out_root / "test" / defect
        d.mkdir(parents=True, exist_ok=True)
        sample["image_path"].convert("RGB").save(d / f"{idx:03d}.png")
        if sample["label"] == 1 and sample["mask_path"] is not None:
            m = out_root / "ground_truth" / defect
            m.mkdir(parents=True, exist_ok=True)
            sample["mask_path"].convert("L").save(m / f"{idx:03d}_mask.png")
    return out_root


def build_resized_base(
    native_root: str | Path, base_root: str | Path, category: str, size: int = 256
) -> Path:
    """Resize train/test images (Lanczos) and masks (nearest) once, identically for all."""
    src = Path(native_root) / category
    dst = Path(base_root) / category
    if (dst / ".complete").exists():
        return dst
    if not (src / "train").exists():
        raise FileNotFoundError(f"{src}/train not found; download the category first")
    for sub in ("train", "test", "ground_truth"):
        if not (src / sub).exists():
            continue
        for p in sorted((src / sub).rglob("*.png")):
            out = dst / p.relative_to(src)
            out.parent.mkdir(parents=True, exist_ok=True)
            img = Image.open(p)
            if sub == "ground_truth":
                img.convert("L").resize((size, size), Image.Resampling.NEAREST).save(out)
            else:
                img.convert("RGB").resize((size, size), Image.Resampling.LANCZOS).save(out)
    (dst / ".complete").touch()
    return dst


def variant_name(corruption: str | None, severity: int, n_train: int | None, seed: int) -> str:
    c = "clean" if corruption in (None, "none") else f"{corruption}-s{severity}"
    n = "all" if n_train is None else str(n_train)
    return f"{c}_n{n}_d{seed}"


def _link(target: Path, link: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() or link.exists():
        link.unlink()
    os.symlink(target.resolve(), link)


def build_variant(
    base_root: str | Path,
    variants_root: str | Path,
    category: str,
    *,
    corruption: str | None = None,
    severity: int = 0,
    n_train: int | None = None,
    seed: int = 0,
) -> Path:
    """Create one variant root. Train images are symlinks (optionally a seeded random
    subset of size ``n_train``); test images are symlinks (clean) or corrupted copies."""
    base = Path(base_root) / category
    name = variant_name(corruption, severity, n_train, seed)
    root = Path(variants_root) / name
    out = root / category
    if (out / ".complete").exists():
        return root

    train_files = sorted((base / "train" / "good").glob("*.png"))
    if n_train is not None:
        rng = random.Random(seed)
        train_files = sorted(rng.sample(train_files, min(n_train, len(train_files))))
    for p in train_files:
        _link(p, out / "train" / "good" / p.name)

    for p in sorted((base / "test").rglob("*.png")):
        rel = p.relative_to(base)
        if corruption in (None, "none"):
            _link(p, out / rel)
        else:
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            img = Image.open(p).convert("RGB")
            apply_corruption(img, corruption, severity, seed=seed, key=str(rel)).save(out / rel)

    # ground_truth must be a REAL directory with per-file links: Anomalib scans the root with
    # Path.glob("**/*"), which does not descend into a symlinked directory (masks would be missed).
    if (base / "ground_truth").exists():
        for m in sorted((base / "ground_truth").rglob("*.png")):
            _link(m, out / m.relative_to(base))
    (out / ".complete").touch()
    return root
