"""Fit one anomaly-detection model, then evaluate it on one or more test sets.

Built for free Colab/Kaggle sessions: one JSON per (model, category, seed, fit-set),
written after every evaluation, skipped when already complete. Because corruptions
only touch the *test* images, a model is fitted once and evaluated on all variants.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

SUPPORTED = ("patchcore", "padim", "efficientad")


def _jsonable(x: Any) -> Any:
    try:
        import torch
    except ImportError:  # unit tests run without torch
        torch = None
    if torch is not None and isinstance(x, torch.Tensor):
        return x.item() if x.numel() == 1 else x.tolist()
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if x is None or isinstance(x, (int, float, str, bool)):
        return x
    try:
        return float(x)
    except (TypeError, ValueError):
        return str(x)


def make_model(cfg: dict):
    name = cfg["model"].lower()
    if name == "patchcore":
        from anomalib.models import Patchcore

        return Patchcore(
            backbone=cfg.get("backbone", "wide_resnet50_2"),
            layers=tuple(cfg.get("layers", ("layer2", "layer3"))),
            pre_trained=True,
            coreset_sampling_ratio=cfg.get("coreset_ratio", 0.1),
            num_neighbors=cfg.get("num_neighbors", 9),
        )
    if name == "padim":
        from anomalib.models import Padim

        return Padim(
            backbone="resnet18", layers=("layer1", "layer2", "layer3"),
            pre_trained=True, n_features=100,
        )
    if name == "efficientad":
        from anomalib.models import EfficientAd

        return EfficientAd(
            teacher_out_channels=384, model_size="small", lr=1e-4,
            weight_decay=1e-5, padding=False, pad_maps=True,
        )
    raise ValueError(f"unsupported model {name!r}; choose from {SUPPORTED}")


def make_datamodule(root: str | Path, category: str, model: str, num_workers: int = 2):
    from anomalib.data import MVTecAD

    bs = 1 if model.lower() == "efficientad" else 32
    return MVTecAD(
        root=str(root), category=category,
        train_batch_size=bs, eval_batch_size=bs, num_workers=num_workers,
    )


def _env() -> dict:
    info: dict[str, Any] = {"python": platform.python_version()}
    try:
        import torch
        from importlib.metadata import version

        info["torch"] = torch.__version__
        info["anomalib"] = version("anomalib")
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception as e:  # noqa: BLE001 - environment info must never break a run
        info["env_error"] = repr(e)
    return info


def _chunked_nearest_neighbors(self, embedding, n_neighbors):
    """Exact k-nearest-neighbour search in chunks (lower peak GPU memory than the stock Anomalib
    implementation). Copied from the version that was applied in Colab while most results were produced;
    the search is exact, so scores are expected to match the stock implementation up to ties."""
    import torch

    query_chunk_size = 128
    bank_chunk_size = 4096
    memory_bank = self.memory_bank

    all_scores = []
    all_locations = []

    for q_start in range(0, embedding.shape[0], query_chunk_size):
        query = embedding[q_start:q_start + query_chunk_size]
        best_dist = None
        best_idx = None

        for b_start in range(0, memory_bank.shape[0], bank_chunk_size):
            bank = memory_bank[b_start:b_start + bank_chunk_size]
            distances = self.euclidean_dist(query, bank)

            k = min(n_neighbors, distances.shape[1])
            local_dist, local_idx = torch.topk(distances, k=k, dim=1, largest=False)
            local_idx = local_idx + b_start

            if best_dist is None:
                best_dist = local_dist
                best_idx = local_idx
            else:
                merged_dist = torch.cat((best_dist, local_dist), dim=1)
                merged_idx = torch.cat((best_idx, local_idx), dim=1)

                keep = min(n_neighbors, merged_dist.shape[1])
                best_dist, positions = torch.topk(merged_dist, k=keep, dim=1, largest=False)
                best_idx = torch.gather(merged_idx, 1, positions)

        all_scores.append(best_dist)
        all_locations.append(best_idx)

    return torch.cat(all_scores, dim=0), torch.cat(all_locations, dim=0)


def run(cfg: dict) -> dict:
    """cfg keys: model, category, seed, fit_root, eval_roots {name: root}, out,
    [backbone, layers, coreset_ratio, num_neighbors, max_epochs, num_workers,
    work_dir, overwrite, chunked_nn (default True)]."""
    out = Path(cfg["out"])
    if out.exists() and not cfg.get("overwrite"):
        state = json.loads(out.read_text())
        if state.get("status") == "complete":
            return state

    import torch
    from anomalib.engine import Engine

    try:
        from lightning.pytorch import seed_everything
    except ImportError:
        from pytorch_lightning import seed_everything

    model_name = cfg["model"].lower()
    if model_name == "patchcore" and cfg.get("chunked_nn", True):
        from anomalib.models.image.patchcore.torch_model import PatchcoreModel

        PatchcoreModel.nearest_neighbors = _chunked_nearest_neighbors
    if model_name == "efficientad" and "max_epochs" not in cfg:
        raise ValueError("efficientad needs an explicit max_epochs (it is not a 1-epoch model)")

    seed_everything(cfg["seed"], workers=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "status": "running", "config": _jsonable(cfg), "env": _env(), "evals": {},
    }

    model = make_model(cfg)
    dm_fit = make_datamodule(cfg["fit_root"], cfg["category"], model_name, cfg.get("num_workers", 2))
    engine = Engine(
        default_root_dir=cfg.get("work_dir", os.environ.get("ANOMROB_WORK_DIR", "/tmp/anomalib_runs")),
        max_epochs=cfg.get("max_epochs", 1),
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    engine.fit(model=model, datamodule=dm_fit)
    record["fit_seconds"] = time.perf_counter() - t0
    record["peak_gpu_mem_mb"] = (
        torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None
    )
    try:
        record["n_train"] = len(dm_fit.train_data)
    except Exception:  # noqa: BLE001
        record["n_train"] = None

    for name, root in cfg["eval_roots"].items():
        dm = make_datamodule(root, cfg["category"], model_name, cfg.get("num_workers", 2))
        t1 = time.perf_counter()
        res = engine.test(model=model, datamodule=dm)
        dt = time.perf_counter() - t1
        try:
            n_test = len(dm.test_data)
        except Exception:  # noqa: BLE001
            n_test = None
        record["evals"][name] = {
            "metrics_raw": _jsonable(res), "test_seconds": dt, "n_test": n_test,
        }
        out.write_text(json.dumps(record, indent=2))  # incremental save

    record["status"] = "complete"
    out.write_text(json.dumps(record, indent=2))
    return record


def _parse_eval(items: list[str]) -> dict[str, str]:
    d = {}
    for it in items:
        k, _, v = it.partition("=")
        if not v:
            raise argparse.ArgumentTypeError("--eval expects NAME=PATH")
        d[k] = v
    return d


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=SUPPORTED)
    ap.add_argument("--category", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fit-root", required=True)
    ap.add_argument("--eval", nargs="+", required=True, help="NAME=PATH test roots")
    ap.add_argument("--out", required=True)
    ap.add_argument("--coreset-ratio", type=float, default=0.1)
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--work-dir", default=None, help="local dir for Anomalib logs (not Google Drive)")
    return ap


def main() -> None:
    a = build_parser().parse_args()
    cfg = {
        "model": a.model, "category": a.category, "seed": a.seed, "fit_root": a.fit_root,
        "eval_roots": _parse_eval(a.eval), "out": a.out, "coreset_ratio": a.coreset_ratio,
    }
    if a.max_epochs is not None:
        cfg["max_epochs"] = a.max_epochs
    if a.work_dir:
        cfg["work_dir"] = a.work_dir
    print(json.dumps(run(cfg)["evals"], indent=2)[:2000])


if __name__ == "__main__":
    main()
