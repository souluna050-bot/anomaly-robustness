"""Streamlit version of the bilingual anomaly-robustness dashboard.

Run from the repository root:
    streamlit run dashboard/streamlit_app.py

The metric tabs aggregate the validated raw CSV. The Inspection
tab provides image preview; inference is intentionally disabled unless a compatible
demo checkpoint and the optional PyTorch/Anomalib stack are supplied.
"""
from __future__ import annotations

import gzip
import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

try:
    from . import plots
    from .texts import METRICS, TEXT
except ImportError:
    import plots
    from texts import METRICS, TEXT

REPO = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO / "results"


@st.cache_resource(show_spinner=False)
def load_patchcore(checkpoint_bytes: bytes):
    """Load the same lightweight bottle PatchCore model used by the original Gradio app."""
    import torch
    from anomalib.models import Patchcore

    model = Patchcore(
        backbone="resnet18", layers=("layer2", "layer3"), pre_trained=False,
        coreset_sampling_ratio=0.001, num_neighbors=9,
    )
    checkpoint = torch.load(io.BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    return model


@st.cache_data
def load_summary() -> pd.DataFrame:
    # Build the dashboard summary directly from the validated raw CSV. The
    # repository's summary_metrics.csv.gz is currently not a valid gzip stream.
    raw_path = RESULTS_DIR / "raw_metrics.csv"
    if not raw_path.exists():
        raise FileNotFoundError("Could not find results/raw_metrics.csv")
    raw = plots.load_csv(raw_path)
    # Few-shot/robustness replicate conditions carry a data-seed suffix (_d0.._d2).
    # Drop it so the three runs are aggregated into one condition, as in the audit.
    raw["condition"] = raw["condition"].astype(str).str.replace(r"_d\d+$", "", regex=True)
    group_cols = ["stage", "model", "category", "condition", "n_shot", "coreset_ratio"]
    metric_cols = ["image_AUROC", "pixel_AUROC", "image_F1Score", "pixel_F1Score"]
    summary = (
        raw.groupby(group_cols, dropna=False)[metric_cols]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = [
        "_".join(str(part) for part in col if part).rstrip("_")
        if isinstance(col, tuple) else col
        for col in summary.columns
    ]
    return summary



st.set_page_config(
    page_title="Industrial Visual Anomaly Detection",
    page_icon="🔬",
    layout="wide",
)

try:
    summary_df = load_summary()
except Exception as exc:
    st.error(f"Could not load experiment results: {exc}")
    st.stop()

language = st.sidebar.selectbox("Language / Язык", ["English", "Русский"])
t = TEXT[language]
def choices_for(stage: str, column: str) -> list[str]:
    values = summary_df.loc[summary_df["stage"] == stage, column].dropna().unique().tolist()
    return ["All"] + sorted(values)

comparison_categories = choices_for("repro", "category")
robust_categories = choices_for("robust", "category")
robust_models = choices_for("robust", "model")
fewshot_categories = choices_for("fewshot", "category")
fewshot_models = choices_for("fewshot", "model")
coreset_categories = choices_for("coreset", "category")
coreset_models = choices_for("coreset", "model")
corruptions = ["All"] + plots.corruption_names(summary_df)
metrics = list(METRICS)

st.title(t["main_title"])
st.write(t["main_desc"])

tabs = st.tabs([
    "1 · " + t["inspection_title"],
    "2 · " + t["comparison_title"],
    "3 · " + t["robustness_title"],
    "4 · " + t["fewshot_title"],
    "5 · " + t["coreset_title"],
])

# 1. Inspection: safe lightweight preview; the public repo intentionally excludes
# the MVTec dataset and checkpoint, so hosted inference is not assumed to exist.
with tabs[0]:
    st.header(t["inspection_title"])
    st.write(t["inspection_desc"])
    st.info(t["inference_unavailable"])
    uploaded = st.file_uploader(
        t["upload"], type=["png", "jpg", "jpeg", "bmp", "webp", "tif", "tiff"],
        key="inspection_upload"
    )
    checkpoint_file = st.file_uploader(
        t["checkpoint_upload"], type=["ckpt"], key="inspection_checkpoint"
    )
    if uploaded is not None:
        try:
            image = Image.open(uploaded)
            image.load()
            image = image.convert("RGB")
            st.image(image, caption=t["upload"], use_container_width=True)
            if checkpoint_file is None:
                st.warning(t["checkpoint_missing"])
            else:
                if st.button(t["inspect"], type="primary", key="run_inspection"):
                    with st.spinner(t["inference_running"]):
                        model = load_patchcore(checkpoint_file.getvalue())
                        import torch
                        from torchvision.transforms.functional import to_tensor
                        with torch.inference_mode():
                            result = model(to_tensor(image).unsqueeze(0))
                        score = float(result.pred_score[0].detach().cpu())
                        is_anomaly = bool(result.pred_label[0].detach().cpu())
                        amap = result.anomaly_map[0, 0].detach().cpu().numpy()
                        width, height = image.size
                        map_img = Image.fromarray(
                            np.uint8(np.clip(amap, 0, 1) * 255)
                        ).resize((width, height), Image.Resampling.BILINEAR)
                        map_arr = np.asarray(map_img)
                        fig, ax = plt.subplots(figsize=(6, 5))
                        im = ax.imshow(map_arr, cmap="jet", vmin=0, vmax=255)
                        ax.set_title(t["map"])
                        ax.axis("off")
                        fig.colorbar(im, ax=ax, fraction=0.046).set_ticks([0, 128, 255])
                        fig.tight_layout()
                        heat = plt.get_cmap("jet")(map_arr.astype(np.float32) / 255.0)[..., :3] * 255
                        overlay = (0.55 * np.asarray(image).astype(np.float32) + 0.45 * heat).clip(0, 255).astype(np.uint8)
                    st.subheader(t["report"])
                    st.metric(t["score"], f"{score:.6f}")
                    st.write(f"**{t['prediction']}:** {t['anomaly'] if is_anomaly else t['normal']}")
                    st.write(f"**{t['dimensions']}:** {width} × {height}")
                    st.warning(t["warning_category"])
                    st.caption(t["score_note"])
                    left, right = st.columns(2)
                    with left:
                        st.pyplot(fig, use_container_width=True)
                    with right:
                        st.image(overlay, caption=t["overlay"], use_container_width=True)
        except Exception as exc:
            st.error(f"{t['image_error']}: {type(exc).__name__}: {exc}")

# 2. Model comparison
with tabs[1]:
    st.header(t["comparison_title"])
    st.write(t["comparison_desc"])
    c1, c2 = st.columns(2)
    with c1:
        category = st.selectbox(t["category"], comparison_categories, key="comparison_category")
    with c2:
        metric = st.selectbox(t["metric"], metrics, key="comparison_metric")
    fig, table = plots.comparison_results(summary_df, category, metric, language)
    st.pyplot(fig, use_container_width=True)
    st.dataframe(table, use_container_width=True, hide_index=True)

# 3. Robustness
with tabs[2]:
    st.header(t["robustness_title"])
    st.write(t["robustness_desc"])
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        category = st.selectbox(t["category"], robust_categories, key="robustness_category")
    with c2:
        model = st.selectbox(t["model"], robust_models, key="robustness_model")
    with c3:
        corruption = st.selectbox(t["corruption"], corruptions, key="robustness_corruption")
    with c4:
        metric = st.selectbox(t["metric"], metrics, key="robustness_metric")
    fig, table = plots.robustness_results(
        summary_df, category, model, corruption, metric, language
    )
    st.pyplot(fig, use_container_width=True)
    st.dataframe(table, use_container_width=True, hide_index=True)

# 4. Few-shot
with tabs[3]:
    st.header(t["fewshot_title"])
    st.write(t["fewshot_desc"])
    c1, c2, c3 = st.columns(3)
    with c1:
        category = st.selectbox(t["category"], fewshot_categories, key="fewshot_category")
    with c2:
        model = st.selectbox(t["model"], fewshot_models, key="fewshot_model")
    with c3:
        metric = st.selectbox(t["metric"], metrics, key="fewshot_metric")
    fig, table = plots.fewshot_results(summary_df, category, model, metric, language)
    st.pyplot(fig, use_container_width=True)
    st.dataframe(table, use_container_width=True, hide_index=True)

# 5. Coreset
with tabs[4]:
    st.header(t["coreset_title"])
    st.write(t["coreset_desc"])
    c1, c2, c3 = st.columns(3)
    with c1:
        category = st.selectbox(t["category"], coreset_categories, key="coreset_category")
    with c2:
        model = st.selectbox(t["model"], coreset_models, key="coreset_model")
    with c3:
        metric = st.selectbox(t["metric"], metrics, key="coreset_metric")
    fig, table = plots.coreset_results(summary_df, category, model, metric, language)
    st.pyplot(fig, use_container_width=True)
    st.dataframe(table, use_container_width=True, hide_index=True)

st.divider()
st.caption(
    "Results are aggregated research exports; see docs/results_audit.md for validation "
    "and methodological limitations."
)
