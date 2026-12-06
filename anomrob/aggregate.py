"""Collect per-run JSON files into a flat table and a mean/std summary."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

_VARIANT_RE = re.compile(
    r"^(?:clean|(?P<corr>[a-z_]+)-s(?P<sev>\d))_n(?P<n>all|\d+)_d(?P<d>\d+)$"
)


def parse_variant(name: str) -> dict:
    """Split an evaluation-set name into protocol, corruption, severity and n_train setting.
    The data seed (``_d<k>``) is dropped on purpose so seeds group together in summaries."""
    if name == "native":
        return dict(protocol="native", corruption="none", severity=0, n_setting="all")
    m = _VARIANT_RE.match(name)
    if not m:
        return dict(protocol="unknown", corruption=name, severity=0, n_setting="all")
    return dict(
        protocol="resized256", corruption=m["corr"] or "none",
        severity=int(m["sev"] or 0), n_setting=m["n"],
    )


def _pick(metrics: dict, *needles: str) -> float | None:
    """First metric whose lower-cased key contains all needles (Anomalib key names
    differ slightly between versions, so we match by substring)."""
    for k, v in metrics.items():
        kl = k.lower()
        if all(n in kl for n in needles) and isinstance(v, (int, float)):
            return float(v)
    return None


def load_results(raw_dir: str | Path) -> pd.DataFrame:
    rows = []
    for p in sorted(Path(raw_dir).glob("*.json")):
        rec = json.loads(p.read_text())
        if rec.get("status") != "complete":
            continue
        cfg = rec["config"]
        stage = p.name.split("__")[0] if "__" in p.name else "adhoc"
        for variant, ev in rec["evals"].items():
            m: dict = {}
            for item in ev["metrics_raw"]:
                m.update(item)
            rows.append({
                "stage": stage, "model": cfg["model"], "category": cfg["category"],
                "seed": cfg["seed"], "coreset_ratio": cfg.get("coreset_ratio"),
                "variant": variant, **parse_variant(variant),
                "image_auroc": _pick(m, "image", "auroc"),
                "pixel_auroc": _pick(m, "pixel", "auroc"),
                "fit_seconds": rec.get("fit_seconds"), "test_seconds": ev.get("test_seconds"),
                "n_fit": rec.get("n_train"), "n_test": ev.get("n_test"),
                "peak_gpu_mem_mb": rec.get("peak_gpu_mem_mb"), "file": p.name,
            })
    return pd.DataFrame(rows)


DEFAULT_BY = ("stage", "model", "category", "protocol", "corruption", "severity",
              "n_setting", "coreset_ratio")


def summarize(df: pd.DataFrame, by=DEFAULT_BY) -> pd.DataFrame:
    keys = [k for k in by if k in df.columns]
    return df.groupby(keys, dropna=False).agg(
        n_seeds=("seed", "nunique"),
        image_auroc_mean=("image_auroc", "mean"), image_auroc_std=("image_auroc", "std"),
        pixel_auroc_mean=("pixel_auroc", "mean"), pixel_auroc_std=("pixel_auroc", "std"),
        fit_seconds_mean=("fit_seconds", "mean"), test_seconds_mean=("test_seconds", "mean"),
        peak_gpu_mem_mb_mean=("peak_gpu_mem_mb", "mean"), n_fit=("n_fit", "mean"),
    ).reset_index()


def to_markdown(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, float) and v == v else str(v) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/raw")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    df = load_results(a.raw)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "all_runs.csv", index=False)
    summ = summarize(df)
    summ.to_csv(out / "summary.csv", index=False)
    (out / "summary.md").write_text(to_markdown(summ))
    print(f"{len(df)} rows from {df['file'].nunique() if len(df) else 0} runs")
