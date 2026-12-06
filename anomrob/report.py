"""Tables and figures from the raw per-run JSON files."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .aggregate import load_results, summarize, to_markdown  # noqa: E402

COLORS = {"patchcore": "tab:blue", "padim": "tab:orange"}
METRICS = (("image_auroc", "Image AUROC"), ("pixel_auroc", "Pixel AUROC"))


def repro_table(df: pd.DataFrame, reference_csv: str | Path | None = None) -> pd.DataFrame:
    """Per-category reproduction table. ``reference_csv`` (columns: model, category, image_auroc,
    pixel_auroc) holds the numbers copied by hand from the paper's table; we never type them from memory."""
    d = df[df.stage == "repro"]
    g = d.groupby(["model", "category"]).agg(
        n_seeds=("seed", "nunique"),
        image_mean=("image_auroc", "mean"), image_std=("image_auroc", "std"),
        pixel_mean=("pixel_auroc", "mean"), pixel_std=("pixel_auroc", "std"),
    ).reset_index()
    if reference_csv and Path(reference_csv).exists():
        ref = pd.read_csv(reference_csv).rename(
            columns={"image_auroc": "paper_image", "pixel_auroc": "paper_pixel"})
        g = g.merge(ref, on=["model", "category"], how="left")
        g["delta_image"] = g.image_mean - g.paper_image
        g["delta_pixel"] = g.pixel_mean - g.paper_pixel
    return g


def robustness_figure(df: pd.DataFrame, out: str | Path) -> Path | None:
    d = df[df.stage == "robust"]
    if d.empty:
        return None
    corrs = sorted(c for c in d.corruption.unique() if c != "none")
    fig, axes = plt.subplots(2, len(corrs), figsize=(3.3 * len(corrs), 6.2), sharey="row", squeeze=False)
    clean = d[d.corruption == "none"].assign(severity=0)
    for j, c in enumerate(corrs):
        sub = pd.concat([clean, d[d.corruption == c]])
        for i, (metric, label) in enumerate(METRICS):
            ax = axes[i][j]
            for model, mdf in sub.groupby("model"):
                per_cat = mdf.groupby(["category", "severity"])[metric].mean().reset_index()
                for _, cdf in per_cat.groupby("category"):
                    ax.plot(cdf.severity, cdf[metric], color=COLORS.get(model), alpha=0.2, lw=1)
                avg = per_cat.groupby("severity")[metric].mean()
                ax.plot(avg.index, avg.values, marker="o", color=COLORS.get(model), label=model)
            ax.set_xticks([0, 1, 2, 3])
            if i == 0:
                ax.set_title(c)
            if i == 1:
                ax.set_xlabel("severity (0 = clean)")
            if j == 0:
                ax.set_ylabel(label)
    axes[0][0].legend()
    fig.suptitle("Robustness to photometric corruption (thin: categories, thick: mean)")
    fig.tight_layout()
    out = Path(out)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def fewshot_figure(df: pd.DataFrame, out: str | Path) -> Path | None:
    few = df[df.stage == "fewshot"]
    full = df[(df.stage == "robust") & (df.corruption == "none")]
    d = pd.concat([few, full])
    d = d[d.n_fit.notna()]
    if few.empty:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, (metric, label) in zip(axes, METRICS):
        for model, mdf in d.groupby("model"):
            per = mdf.groupby(["category", "n_fit"])[metric].mean().reset_index()
            for _, cdf in per.groupby("category"):
                ax.plot(cdf.n_fit, cdf[metric], color=COLORS.get(model), alpha=0.2, lw=1)
            avg = per.groupby("n_fit")[metric].mean()
            ax.plot(avg.index, avg.values, marker="o", color=COLORS.get(model), label=model)
        ax.set_xscale("log")
        ax.set_xlabel("normal training images")
        ax.set_ylabel(label)
    axes[0].legend()
    fig.tight_layout()
    out = Path(out)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def coreset_figure(df: pd.DataFrame, out: str | Path) -> Path | None:
    d = df[(df.stage == "coreset") & (df.model == "patchcore")]
    if d.empty:
        return None
    cols = [("image_auroc", "Image AUROC"), ("pixel_auroc", "Pixel AUROC"),
            ("fit_seconds", "fit seconds"), ("test_seconds", "test seconds"),
            ("peak_gpu_mem_mb", "peak GPU MB")]
    fig, axes = plt.subplots(1, len(cols), figsize=(3.2 * len(cols), 3.4))
    for ax, (col, label) in zip(axes, cols):
        per = d.groupby(["category", "coreset_ratio"])[col].mean().reset_index()
        for _, cdf in per.groupby("category"):
            ax.plot(cdf.coreset_ratio * 100, cdf[col], alpha=0.25, color="tab:blue", lw=1)
        avg = per.groupby("coreset_ratio")[col].mean()
        ax.plot(avg.index * 100, avg.values, marker="o", color="tab:blue")
        ax.set_xscale("log")
        ax.set_xlabel("coreset ratio, %")
        ax.set_title(label, fontsize=10)
    fig.tight_layout()
    out = Path(out)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def make_all(raw_dir: str | Path, out_dir: str | Path, reference_csv: str | Path | None = None) -> dict:
    """Write all_runs.csv, summary.csv/md, the reproduction table and every figure that has data."""
    out = Path(out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    df = load_results(raw_dir)
    if df.empty:
        print("no complete runs yet")
        return {}
    df.to_csv(out / "all_runs.csv", index=False)
    summarize(df).to_csv(out / "summary.csv", index=False)
    written = {"runs": len(df)}
    rt = repro_table(df, reference_csv)
    if not rt.empty:
        (out / "repro_table.md").write_text(to_markdown(rt))
        written["repro_table"] = str(out / "repro_table.md")
    for name, fn in (("robustness", robustness_figure), ("fewshot", fewshot_figure),
                     ("coreset", coreset_figure)):
        p = fn(df, out / "figures" / f"{name}.png")
        if p:
            written[name] = str(p)
    return written
