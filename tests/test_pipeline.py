"""CPU-only tests of the data/corruption/aggregation plumbing (no torch, no Anomalib)."""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from anomrob import aggregate
from anomrob.corruptions import NAMES, SEVERITIES, apply_corruption
from anomrob.data import build_resized_base, build_variant, variant_name


def _img(size=(300, 300), seed=0):
    rng = np.random.default_rng(seed)
    base = rng.integers(60, 200, (size[1], size[0], 3), dtype=np.uint8)
    return Image.fromarray(base)


def _fake_mvtec(root: Path, category="widget", n_train=12):
    for i in range(n_train):
        p = root / category / "train" / "good" / f"{i:03d}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        _img((320, 320), i).save(p)
    for i in range(1, 4):
        for kind in ("good", "crack"):
            p = root / category / "test" / kind / f"{i:03d}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            _img((320, 320), 100 + i).save(p)
    for i in range(1, 4):
        m = root / category / "ground_truth" / "crack" / f"{i:03d}_mask.png"
        m.parent.mkdir(parents=True, exist_ok=True)
        mask = np.zeros((320, 320), np.uint8)
        mask[100:140, 100:140] = 255
        Image.fromarray(mask).save(m)
    return root


def _mse(a, b):
    return float(np.mean((np.asarray(a, np.float32) - np.asarray(b, np.float32)) ** 2))


@pytest.mark.parametrize("name", NAMES)
def test_corruption_shape_and_monotonic_severity(name):
    img = _img((256, 256))
    errs = []
    for s in (1, 2, 3):
        out = apply_corruption(img, name, s, seed=1, key="a.png")
        assert out.size == img.size and out.mode == "RGB"
        errs.append(_mse(img, out))
    assert errs[0] < errs[1] < errs[2], f"{name}: error not increasing with severity: {errs}"


def test_noise_is_deterministic_per_key_and_varies_across_keys():
    img = _img((128, 128))
    a = apply_corruption(img, "gaussian_noise", 2, seed=3, key="x.png")
    b = apply_corruption(img, "gaussian_noise", 2, seed=3, key="x.png")
    c = apply_corruption(img, "gaussian_noise", 2, seed=3, key="y.png")
    assert np.array_equal(np.asarray(a), np.asarray(b))
    assert not np.array_equal(np.asarray(a), np.asarray(c))


def test_invalid_args():
    img = _img()
    with pytest.raises(ValueError):
        apply_corruption(img, "nope", 1)
    with pytest.raises(ValueError):
        apply_corruption(img, "jpeg", 4)
    assert np.array_equal(np.asarray(apply_corruption(img, None, 0)), np.asarray(img))


def test_resized_base_and_variants(tmp_path):
    native = _fake_mvtec(tmp_path / "native")
    base_root = tmp_path / "base"
    build_resized_base(native, base_root, "widget", size=256)

    img = Image.open(base_root / "widget" / "train" / "good" / "000.png")
    assert img.size == (256, 256) and img.mode == "RGB"
    mask = np.asarray(Image.open(base_root / "widget" / "ground_truth" / "crack" / "001_mask.png"))
    assert mask.shape == (256, 256) and set(np.unique(mask)) <= {0, 255}

    v_clean = build_variant(base_root, tmp_path / "v", "widget")
    v_noise = build_variant(base_root, tmp_path / "v", "widget", corruption="gaussian_noise", severity=3)
    t_clean = Image.open(v_clean / "widget" / "test" / "crack" / "001.png")
    t_noise = Image.open(v_noise / "widget" / "test" / "crack" / "001.png")
    assert _mse(t_clean, t_noise) > 50  # visibly corrupted
    # the control is bit-identical to the base, and train data is untouched
    base_test = Image.open(base_root / "widget" / "test" / "crack" / "001.png")
    assert np.array_equal(np.asarray(t_clean), np.asarray(base_test))
    assert len(list((v_noise / "widget" / "train" / "good").glob("*.png"))) == 12
    assert (v_noise / "widget" / "ground_truth" / "crack" / "001_mask.png").exists()
    # regression test: Anomalib scans with Path.glob("**/*"), which skips symlinked directories,
    # so ground_truth must be a real directory and every mask must be found this way
    gt = v_noise / "widget" / "ground_truth"
    assert gt.is_dir() and not gt.is_symlink()
    for root in (v_clean, v_noise):
        pngs = [p for p in root.glob("**/*") if p.suffix == ".png"]
        masks = [p for p in pngs if "ground_truth" in p.parts]
        abnormal_test = [p for p in pngs if "test" in p.parts and "good" not in p.parts]
        assert len(masks) == len(abnormal_test) == 3


def test_few_shot_subset_is_seeded_and_sized(tmp_path):
    native = _fake_mvtec(tmp_path / "native", n_train=20)
    base_root = tmp_path / "base"
    build_resized_base(native, base_root, "widget")
    names = []
    for seed in (0, 0, 1):
        # distinct dirs so the "already built" shortcut does not hide a bug
        root = build_variant(base_root, tmp_path / f"v{len(names)}", "widget", n_train=5, seed=seed)
        files = sorted(p.name for p in (root / "widget" / "train" / "good").glob("*.png"))
        assert len(files) == 5
        names.append(files)
    assert names[0] == names[1] and names[0] != names[2]


def test_variant_names_are_unique():
    names = {
        variant_name(c, s, n, d)
        for c in (None, *NAMES) for s in (1, 2, 3) for n in (None, 5) for d in (0, 1)
        if not (c is None and s != 1)
    }
    assert len(names) == (1 + len(NAMES) * 3) * 2 * 2


def test_aggregate_summary(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for seed, (ia, pa) in enumerate([(0.98, 0.95), (0.96, 0.93), (0.97, 0.94)]):
        rec = {
            "status": "complete", "fit_seconds": 10.0,
            "config": {"model": "patchcore", "category": "bottle", "seed": seed, "coreset_ratio": 0.1},
            "evals": {"clean_nall_d0": {
                "metrics_raw": [{"image_AUROC": ia, "pixel_AUROC": pa}],
                "test_seconds": 2.0, "n_test": 83}},
        }
        (raw / f"r{seed}.json").write_text(json.dumps(rec))
    (raw / "partial.json").write_text(json.dumps({"status": "running", "config": {}, "evals": {}}))
    df = aggregate.load_results(raw)
    assert len(df) == 3  # partial run ignored
    s = aggregate.summarize(df)
    assert s.loc[0, "n_seeds"] == 3
    assert s.loc[0, "image_auroc_mean"] == pytest.approx(0.97)
    assert s.loc[0, "image_auroc_std"] == pytest.approx(0.01)
    assert "image_auroc_mean" in aggregate.to_markdown(s)
