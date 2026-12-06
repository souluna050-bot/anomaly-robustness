# Anomaly Robustness: PatchCore and PaDiM on MVTec AD

**[Open the live interactive dashboard](https://anomaly-robustness.streamlit.app/)** · **[View the source code](https://github.com/souluna050-bot/anomaly-robustness)**

A reproduction and robustness study of industrial visual anomaly detection using
[Anomalib](https://github.com/open-edge-platform/anomalib). This repository includes
the experiment pipeline, bilingual Gradio and Streamlit dashboards, result exports,
audit material, tests, figures, and a Colab notebook.

The hosted Streamlit dashboard can be opened directly in a browser. No local
installation is required to explore the experiment results.

Research questions and protocol: [\`docs/research_plan.md\`](docs/research_plan.md).

## Try the online dashboard

Open **[anomaly-robustness.streamlit.app](https://anomaly-robustness.streamlit.app/)**.
The dashboard contains five tabs:

1. **Inspection** — upload an image, run the demo PatchCore model, and view the
   anomaly score, prediction, anomaly heatmap, and overlay.
2. **Model comparison** — compare PatchCore and PaDiM results.
3. **Robustness** — explore performance under image corruptions.
4. **Few-shot** — explore results for different training-shot settings.
5. **Coreset** — explore the available coreset experiments.

The four experiment-analysis tabs use the result files committed to this repository
and do not require a model checkpoint.

### Image inspection requirements and limitations

To run image inference in the hosted **Inspection** tab, upload both:
- an image file (png, jpg, jpeg, bmp, webp, tif, or tiff);
- the demo model checkpoint (.ckpt).

The demo checkpoint is **not included** in this public repository. It is excluded by
.gitignore. Until a checkpoint is configured or uploaded, the Inspection tab can
preview an image but cannot run model inference.

The demo checkpoint was trained for the **MVTec AD bottle category only**. It uses
ResNet-18, layers layer2 and layer3, a 0.1% coreset sampling ratio, and 9 nearest
neighbors. Use it only for bottle images. Its scores are not directly comparable to
the experiment tables, which use different PatchCore configurations (including
WideResNet-50 and a default 10% coreset setting).

The MVTec AD dataset is not needed to run inference on a new uploaded bottle image;
the compatible checkpoint is required. The uploaded image is evaluated by the
pre-trained model and is not used to train or update it.

## Repository contents

- anomrob/ — experiment pipeline, data handling, corruptions, aggregation, reports.
- dashboard/ — bilingual Gradio and Streamlit dashboards, plus shared plotting/text modules.
- notebooks/01_experiments_colab.ipynb — Colab experiment notebook.
- results/raw_metrics.csv — per-run metric exports.
- results/summary_metrics.csv.gz — aggregated metrics; decompress before running the dashboard.
- results/run_metadata.csv — run configuration and execution metadata.
- results/validation_report.txt and docs/results_audit.md — validation and audit.
- docs/figures/ — dashboard and analysis screenshots.
- scripts/audit_results.py — reproducible result audit.
- tests/ — CPU-side tests.

To decompress the summary table:

\`\`\`bash
gzip -dk results/summary_metrics.csv.gz
\`\`\`

## Current results

The experiment exports contain 735 raw metric rows, 245 aggregated rows, and 285 run
metadata records across four stages. The reproduction stage covers all 15 MVTec AD
categories; robustness, few-shot, and coreset studies use five categories.

Headline means across categories and seeds:

| Reproduction stage | Image AUROC | Pixel AUROC |
|---|---:|---:|
| PaDiM | 0.8864 | 0.9609 |
| PatchCore | 0.9823 | 0.9801 |

The independent audit matches all 245 aggregated groups to recomputation from raw
results within floating-point rounding error.

**Important limitations:** seed is confounded with the PyTorch build; six runs have no
GPU metadata (CPU fallback); image F1 is degenerate for many corrupted runs; and the
recorded peak-GPU-memory column is not reliable for memory-bank comparisons. Use AUROC
as the main corruption metric and do not make memory claims from that column.

## Run tests

\`\`\`bash
pip install -r requirements.txt
pytest -q
\`\`\`

The included CPU-side suite passed: **33 tests**.

## Run the dashboard locally

First decompress the summary CSV as shown above, then run:

\`\`\`bash
pip install -r dashboard/requirements.txt
streamlit run dashboard/streamlit_app.py
\`\`\`

For free hosting on Streamlit Community Cloud, select repository
souluna050-bot/anomaly-robustness, branch main, and main file path
dashboard/streamlit_app.py.

## Re-run experiments and audit

Open notebooks/01_experiments_colab.ipynb in Google Colab. The audit can be
regenerated with:

\`\`\`bash
python scripts/audit_results.py --results results --out docs/results_audit.md
\`\`\`

## Dataset and licensing

MVTec AD is distributed by MVTec Software GmbH under its own terms. Obtain it from an
authorized source and review the license before use. **The dataset is not redistributed
in this repository.** The helper scripts/download_bottle.py downloads the bottle
category from a Hugging Face mirror; use it only in accordance with the dataset terms.

No code license has been selected yet. Until a license is added, the repository should
be treated as having no additional open-source license grant.
