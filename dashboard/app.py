"""Gradio dashboard for the anomaly-robustness study (PatchCore / PaDiM on MVTec AD).

Run from the repository root:   python dashboard/app.py
Settings (environment variables, all optional):
    AD_RESULTS_DIR  folder with summary_metrics.csv           (default: <repo>/results)
    AD_CHECKPOINT   demo PatchCore checkpoint for bottle       (default: <repo>/dashboard/checkpoints/patchcore_bottle_demo.ckpt)
    MVTEC_ROOT      folder with MVTec AD categories            (default: <repo>/data/native)
    AD_SHARE=1      create a public Gradio link (off by default)
Only the Inspection tab needs PyTorch and Anomalib; the metric tabs need only the CSV files.
"""
from __future__ import annotations

import os
from pathlib import Path

import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

try:
    from . import plots
    from .texts import METRICS, TEXT
except ImportError:  # started as a script: python dashboard/app.py
    import plots
    from texts import METRICS, TEXT

REPO = Path(__file__).resolve().parents[1]
RESULTS_DIR = Path(os.environ.get("AD_RESULTS_DIR", REPO / "results"))
CHECKPOINT = Path(os.environ.get("AD_CHECKPOINT", REPO / "dashboard" / "checkpoints" / "patchcore_bottle_demo.ckpt"))
MVTEC_ROOT = Path(os.environ.get("MVTEC_ROOT", REPO / "data" / "native"))
CATEGORY_FOR_INFERENCE = "bottle"

summary_df = plots.load_csv(RESULTS_DIR / "summary_metrics.csv")
CATEGORIES = sorted(summary_df["category"].dropna().unique().tolist())
MODELS = sorted(summary_df["model"].dropna().unique().tolist())
CORRUPTIONS = plots.corruption_names(summary_df)


# ---------------------------------------------------------------- image samples
def collect_bottle_samples() -> list[tuple[str, str]]:
    base = MVTEC_ROOT / CATEGORY_FOR_INFERENCE / "test"
    samples = []
    if base.is_dir():
        for folder in sorted(p for p in base.iterdir() if p.is_dir()):
            for f in sorted(folder.iterdir()):
                if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"):
                    samples.append((f"{folder.name} / {f.name}", str(f)))
    return samples


IMAGE_SAMPLES = collect_bottle_samples()


def default_sample() -> str | None:
    """Start on a normal ('good') sample so the first screen is not a defect by default."""
    for label, _ in IMAGE_SAMPLES:
        if label.startswith("good /"):
            return label
    return IMAGE_SAMPLES[0][0] if IMAGE_SAMPLES else None


def load_selected_sample(choice):
    for label, path in IMAGE_SAMPLES:
        if label == choice:
            try:
                return Image.open(path).convert("RGB")
            except Exception:
                return None
    return None


# ---------------------------------------------------------------- PatchCore demo model
_model = None


def load_patchcore():
    """Lazy import: PyTorch and Anomalib are needed only for the Inspection tab."""
    global _model
    if _model is not None:
        return _model
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")
    import torch
    from anomalib.models import Patchcore

    # Must match how the demo checkpoint was trained (it is NOT the experiment configuration).
    model = Patchcore(backbone="resnet18", layers=("layer2", "layer3"), pre_trained=False,
                      coreset_sampling_ratio=0.001, num_neighbors=9)
    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    _model = model
    return _model


def run_inspection(image, lang):
    t = TEXT[lang]
    if image is None:
        return f"⚠️ {t['no_image']}", None, None
    try:
        import torch
        from torchvision.transforms.functional import to_tensor

        model = load_patchcore()
        image = image.convert("RGB") if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image)).convert("RGB")
        width, height = image.size
        with torch.inference_mode():
            result = model(to_tensor(image).unsqueeze(0))
        score = float(result.pred_score[0].detach().cpu())
        is_anomaly = bool(result.pred_label[0].detach().cpu())
        amap = result.anomaly_map[0, 0].detach().cpu().numpy()

        map_img = Image.fromarray(np.uint8(np.clip(amap, 0, 1) * 255)).resize((width, height), Image.Resampling.BILINEAR)
        map_arr = np.asarray(map_img)

        # Fixed colour scale 0..255 (= normalized score 0..1): a normal image must not look "hot"
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(map_arr, cmap="jet", vmin=0, vmax=255)
        ax.set_title(t["map"])
        ax.axis("off")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046)
        cbar.set_ticks([0, 128, 255])
        cbar.set_ticklabels(["0", "0.5", "1"])
        fig.tight_layout()

        heat = plt.get_cmap("jet")(map_arr.astype(np.float32) / 255.0)[..., :3] * 255
        overlay = (0.55 * np.asarray(image).astype(np.float32) + 0.45 * heat).clip(0, 255).astype(np.uint8)

        label = t["anomaly"] if is_anomaly else t["normal"]
        report = f"""
### {t['report']}

| {t['prediction']} | {label} |
|---|---|
| **{t['score']}** | {score:.6f} |
| **{t['dimensions']}** | {width} × {height} |

{t['warning_category']}

*{t['score_note']}*
"""
        return report, fig, overlay
    except Exception as e:  # shown in the UI instead of crashing the app
        return f"**Error:** `{type(e).__name__}: {e}`", None, None


# ---------------------------------------------------------------- UI
def build_demo():
    """Build the Blocks UI. Returns (demo, i18n); i18n lists (component, update_fn) for the language switch.
    Outputs and returned updates are generated from the same list, so they cannot get out of step."""
    i18n: list = []

    def label(comp, key):
        i18n.append((comp, lambda t, k=key: gr.update(label=t[k])))
        return comp

    def button(comp, key):
        i18n.append((comp, lambda t, k=key: gr.update(value=t[k])))
        return comp

    def header(comp, fn):
        i18n.append((comp, lambda t, f=fn: gr.update(value=f(t))))
        return comp

    def title_desc(name, level="##"):
        return lambda t: f"{level} {t[name + '_title']}\n\n{t[name + '_desc']}"

    en = TEXT["English"]
    with gr.Blocks(theme=gr.themes.Soft(), title="Industrial Anomaly Detection Dashboard") as demo:
        language = gr.Radio(choices=["English", "Русский"], value="English", label="Language / Язык", interactive=True)
        header(gr.Markdown(f"# {en['main_title']}\n\n{en['main_desc']}"),
               lambda t: f"# {t['main_title']}\n\n{t['main_desc']}")

        with gr.Tab("1 · Inspection"):
            header(gr.Markdown(f"## {en['inspection_title']}\n\n{en['inspection_desc']}"), title_desc("inspection"))
            with gr.Row():
                with gr.Column():
                    sample_dropdown = label(gr.Dropdown(choices=[l for l, _ in IMAGE_SAMPLES], label=en["sample"],
                                                        value=default_sample()), "sample")
                    load_button = button(gr.Button(en["load_sample"]), "load_sample")
                    input_image = label(gr.Image(type="pil", label=en["upload"]), "upload")
                    inspect_button = button(gr.Button(en["inspect"], variant="primary"), "inspect")
                with gr.Column():
                    report_output = gr.Markdown(en["select_image"] if IMAGE_SAMPLES else en["no_samples"])
            with gr.Row():
                map_output = label(gr.Plot(label=en["map"]), "map")
                overlay_output = label(gr.Image(label=en["overlay"]), "overlay")
            load_button.click(load_selected_sample, inputs=[sample_dropdown], outputs=[input_image])
            sample_dropdown.change(load_selected_sample, inputs=[sample_dropdown], outputs=[input_image])
            inspect_button.click(run_inspection, inputs=[input_image, language],
                                 outputs=[report_output, map_output, overlay_output])

        # ---- Model comparison
        with gr.Tab("2 · Model Comparison"):
            header(gr.Markdown(f"## {en['comparison_title']}\n\n{en['comparison_desc']}"), title_desc("comparison"))
            with gr.Row():
                c_cat = label(gr.Dropdown(choices=["All"] + CATEGORIES, value="All", label=en["category"]), "category")
                c_met = label(gr.Dropdown(choices=list(METRICS), value="Image AUROC", label=en["metric"]), "metric")
            c_plot = gr.Plot()
            c_table = label(gr.Dataframe(label=en["table"], interactive=False, wrap=True), "table")
            c_in = [c_cat, c_met, language]
            fn_c = lambda cat, met, lang: plots.comparison_results(summary_df, cat, met, lang)  # noqa: E731
            for comp in (c_cat, c_met):
                comp.change(fn_c, inputs=c_in, outputs=[c_plot, c_table])

        # ---- Robustness
        with gr.Tab("3 · Robustness"):
            header(gr.Markdown(f"## {en['robustness_title']}\n\n{en['robustness_desc']}"), title_desc("robustness"))
            with gr.Row():
                r_cat = label(gr.Dropdown(choices=["All"] + CATEGORIES, value="All", label=en["category"]), "category")
                r_mod = label(gr.Dropdown(choices=["All"] + MODELS, value="All", label=en["model"]), "model")
                r_cor = label(gr.Dropdown(choices=["All"] + CORRUPTIONS, value="All", label=en["corruption"]), "corruption")
                r_met = label(gr.Dropdown(choices=list(METRICS), value="Image AUROC", label=en["metric"]), "metric")
            r_plot = gr.Plot()
            r_table = label(gr.Dataframe(label=en["table"], interactive=False, wrap=True), "table")
            r_in = [r_cat, r_mod, r_cor, r_met, language]
            fn_r = lambda cat, mod, cor, met, lang: plots.robustness_results(summary_df, cat, mod, cor, met, lang)  # noqa: E731
            for comp in (r_cat, r_mod, r_cor, r_met):
                comp.change(fn_r, inputs=r_in, outputs=[r_plot, r_table])

        # ---- Few-shot
        with gr.Tab("4 · Few-Shot"):
            header(gr.Markdown(f"## {en['fewshot_title']}\n\n{en['fewshot_desc']}"), title_desc("fewshot"))
            with gr.Row():
                f_cat = label(gr.Dropdown(choices=["All"] + CATEGORIES, value="All", label=en["category"]), "category")
                f_mod = label(gr.Dropdown(choices=["All"] + MODELS, value="All", label=en["model"]), "model")
                f_met = label(gr.Dropdown(choices=list(METRICS), value="Image AUROC", label=en["metric"]), "metric")
            f_plot = gr.Plot()
            f_table = label(gr.Dataframe(label=en["table"], interactive=False, wrap=True), "table")
            f_in = [f_cat, f_mod, f_met, language]
            fn_f = lambda cat, mod, met, lang: plots.fewshot_results(summary_df, cat, mod, met, lang)  # noqa: E731
            for comp in (f_cat, f_mod, f_met):
                comp.change(fn_f, inputs=f_in, outputs=[f_plot, f_table])

        # ---- Coreset
        with gr.Tab("5 · Coreset"):
            header(gr.Markdown(f"## {en['coreset_title']}\n\n{en['coreset_desc']}"), title_desc("coreset"))
            with gr.Row():
                s_cat = label(gr.Dropdown(choices=["All"] + CATEGORIES, value="All", label=en["category"]), "category")
                s_mod = label(gr.Dropdown(choices=["All"] + MODELS, value="All", label=en["model"]), "model")
                s_met = label(gr.Dropdown(choices=list(METRICS), value="Image AUROC", label=en["metric"]), "metric")
            s_plot = gr.Plot()
            s_table = label(gr.Dataframe(label=en["table"], interactive=False, wrap=True), "table")
            s_in = [s_cat, s_mod, s_met, language]
            fn_s = lambda cat, mod, met, lang: plots.coreset_results(summary_df, cat, mod, met, lang)  # noqa: E731
            for comp in (s_cat, s_mod, s_met):
                comp.change(fn_s, inputs=s_in, outputs=[s_plot, s_table])

        # ---- language switch: updates come from the same registry as the outputs
        def update_language(lang):
            t = TEXT[lang]
            return [fn(t) for _, fn in i18n]

        language.change(update_language, inputs=[language], outputs=[c for c, _ in i18n])
        for fn, inputs, outputs in ((fn_c, c_in, [c_plot, c_table]), (fn_r, r_in, [r_plot, r_table]),
                                    (fn_f, f_in, [f_plot, f_table]), (fn_s, s_in, [s_plot, s_table])):
            language.change(fn, inputs=inputs, outputs=outputs)
            demo.load(fn, inputs=inputs, outputs=outputs)

    demo.update_language = update_language
    return demo, i18n


if __name__ == "__main__":
    print("Summary metrics:", summary_df.shape, "| categories:", len(CATEGORIES), "| models:", MODELS)
    print("MVTec bottle test images:", len(IMAGE_SAMPLES), "| checkpoint exists:", CHECKPOINT.exists())
    demo, _ = build_demo()
    demo.launch(share=os.environ.get("AD_SHARE", "0") == "1", theme=gr.themes.Soft())
