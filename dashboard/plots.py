"""Data selection and plotting for the dashboard tabs (no Gradio, no PyTorch: easy to test).

Every tab draws one line per model (never an average of different models), shows the clean
baseline in the robustness plot, and adds error bars (std over seeds) when a single category
is selected. With "All" categories it shows the mean of per-category means.
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

try:
    from .texts import METRICS, TEXT, format_metric_table, metric_name
except ImportError:  # run as a script from the dashboard folder
    from texts import METRICS, TEXT, format_metric_table, metric_name

TABLE_METRIC_COLS = ["image_AUROC_mean", "image_AUROC_std", "pixel_AUROC_mean", "pixel_AUROC_std",
                     "image_F1Score_mean", "image_F1Score_std", "pixel_F1Score_mean", "pixel_F1Score_std"]


def load_csv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")  # tolerates a UTF-8 BOM


def stage_data(summary: pd.DataFrame, stage: str) -> pd.DataFrame:
    return summary[summary["stage"] == stage].copy()


def _filter(df: pd.DataFrame, category=None, model=None) -> pd.DataFrame:
    if category not in (None, "All"):
        df = df[df["category"] == category]
    if model not in (None, "All"):
        df = df[df["model"] == model]
    return df


def corruption_split(condition) -> tuple[str, int]:
    s = str(condition)
    if s.startswith("clean"):
        return "clean", 0
    m = re.match(r"(.+)-s(\d+)_", s)
    return (m.group(1), int(m.group(2))) if m else (s, 0)


def corruption_names(summary: pd.DataFrame) -> list[str]:
    return sorted({corruption_split(c)[0] for c in stage_data(summary, "robust")["condition"]} - {"clean"})


def _lines(df, x, ycol, scol, group, single_category) -> dict[str, pd.DataFrame]:
    """One DataFrame(x, y, err) per group. err is the seed std, only for a single category."""
    out = {}
    for key, g in df.groupby(group):
        key = key if isinstance(key, tuple) else (key,)
        agg = g.groupby(x).agg(y=(ycol, "mean"), err=(scol, "mean")).reset_index().rename(columns={x: "x"})
        agg = agg.sort_values("x").reset_index(drop=True)
        if not single_category:
            agg["err"] = np.nan
        out["/".join(str(k) for k in key)] = agg
    return out


def _cols(metric: str) -> tuple[str, str]:
    return METRICS[metric] + "_mean", METRICS[metric] + "_std"


def robustness_data(summary, category, model, corruption, metric) -> dict[str, pd.DataFrame]:
    y, s = _cols(metric)
    df = _filter(stage_data(summary, "robust"), category, model)
    if df.empty:
        return {}
    parsed = df["condition"].map(corruption_split)
    # NB: not named "corr": DataFrame.corr is a method and would shadow the column
    df = df.assign(cname=parsed.map(lambda p: p[0]), sev=parsed.map(lambda p: p[1]))
    clean, bad = df[df["cname"] == "clean"], df[df["cname"] != "clean"]
    if corruption != "All":
        bad = bad[bad["cname"] == corruption]
    names = sorted(bad["cname"].unique())
    if not names:
        return {}
    d = pd.concat([pd.concat([clean.assign(cname=n) for n in names]), bad])  # clean = severity 0 baseline
    group = ["model", "cname"] if corruption == "All" else ["model"]
    return _lines(d, "sev", y, s, group, category != "All")


def fewshot_data(summary, category, model, metric) -> dict[str, pd.DataFrame]:
    y, s = _cols(metric)
    df = _filter(stage_data(summary, "fewshot"), category, model)
    if df.empty:
        return {}
    df = df.assign(n=df["n_shot"].astype(int))
    return _lines(df, "n", y, s, ["model"], category != "All")


def coreset_data(summary, category, model, metric) -> dict[str, pd.DataFrame]:
    y, s = _cols(metric)
    df = _filter(stage_data(summary, "coreset"), category, model)
    if df.empty:
        return {}
    return _lines(df, "coreset_ratio", y, s, ["model"], category != "All")


def comparison_data(summary, category, metric) -> pd.DataFrame:
    y, s = _cols(metric)
    df = _filter(stage_data(summary, "repro"), category)
    if df.empty:
        return pd.DataFrame()
    out = df.groupby("model").agg(y=(y, "mean"), err=(s, "mean")).reset_index()
    if category == "All":
        out["err"] = np.nan
    return out


def empty_figure(message: str):
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.text(0.5, 0.5, message, ha="center", va="center")
    ax.axis("off")
    fig.tight_layout()
    return fig


def line_figure(lines, title, xlabel, ylabel, note, ticks=None, ticklabels=None, logx=False):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for label, g in lines.items():
        err = g["err"].to_numpy(float)
        ax.errorbar(g["x"], g["y"], yerr=err if np.isfinite(err).any() else None,
                    marker="o", capsize=3, lw=1.8, label=label)
    if logx:
        ax.set_xscale("log")
    if ticks is not None:
        ax.set_xticks(ticks)
        ax.set_xticklabels(ticklabels)
        ax.minorticks_off()
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2 if len(lines) > 4 else 1)
    fig.text(0.01, 0.01, note, fontsize=8, alpha=0.7)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def bar_figure(df, title, xlabel, ylabel, note):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    err = df["err"].to_numpy(float)
    bars = ax.bar(df["model"], df["y"], yerr=err if np.isfinite(err).any() else None, capsize=4)
    for b, v in zip(bars, df["y"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)
    fig.text(0.01, 0.01, note, fontsize=8, alpha=0.7)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def _table(df, extra_cols, lang):
    cols = ["category", "model"] + extra_cols + TABLE_METRIC_COLS
    return format_metric_table(df[[c for c in cols if c in df.columns]].copy(), lang)


def _note(category, lang, axis=True):
    t = TEXT[lang]
    return t["note_mean"] if category == "All" else t["note_std"]


def comparison_results(summary, category, metric, lang):
    t = TEXT[lang]
    d = comparison_data(summary, category, metric)
    if d.empty:
        return empty_figure(t["no_data"]), pd.DataFrame()
    fig = bar_figure(d, metric_name(metric, lang), t["model"], metric_name(metric, lang), _note(category, lang))
    return fig, _table(_filter(stage_data(summary, "repro"), category), [], lang)


def robustness_results(summary, category, model, corruption, metric, lang):
    t = TEXT[lang]
    lines = robustness_data(summary, category, model, corruption, metric)
    if not lines:
        return empty_figure(t["no_data"]), pd.DataFrame()
    fig = line_figure(lines, metric_name(metric, lang), t["severity"], metric_name(metric, lang),
                      f"{_note(category, lang)} {t['note_axis']}", ticks=[0, 1, 2, 3], ticklabels=["0", "1", "2", "3"])
    df = _filter(stage_data(summary, "robust"), category, model)
    return fig, _table(df, ["condition"], lang)


def fewshot_results(summary, category, model, metric, lang):
    t = TEXT[lang]
    lines = fewshot_data(summary, category, model, metric)
    if not lines:
        return empty_figure(t["no_data"]), pd.DataFrame()
    ns = [5, 10, 25, 50]
    fig = line_figure(lines, metric_name(metric, lang), t["nshot"], metric_name(metric, lang),
                      f"{_note(category, lang)} {t['note_axis']}", ticks=ns, ticklabels=[str(n) for n in ns], logx=True)
    df = _filter(stage_data(summary, "fewshot"), category, model)
    return fig, _table(df, ["condition", "n_shot"], lang)


def coreset_results(summary, category, model, metric, lang):
    t = TEXT[lang]
    lines = coreset_data(summary, category, model, metric)
    if not lines:
        return empty_figure(t["no_data"]), pd.DataFrame()
    rs = [0.01, 0.10, 0.25]
    fig = line_figure(lines, metric_name(metric, lang), t["ratio"], metric_name(metric, lang),
                      f"{_note(category, lang)} {t['note_axis']}", ticks=rs, ticklabels=["1%", "10%", "25%"], logx=True)
    df = _filter(stage_data(summary, "coreset"), category, model)
    return fig, _table(df, ["condition", "coreset_ratio"], lang)
