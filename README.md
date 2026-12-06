# Anomaly Robustness: PatchCore and PaDiM on MVTec AD

A reproduction and robustness study of industrial visual anomaly detection using
[Anomalib](https://github.com/open-edge-platform/anomalib). This repository includes
the experiment pipeline, a bilingual Gradio dashboard, result exports, audit material,
tests, figures, and a Colab notebook.

Research questions and protocol: [`docs/research_plan.md`](docs/research_plan.md).

## Repository contents

- `anomrob/` — experiment pipeline, data handling, corruptions, aggregation, reports.
- `dashboard/` — bilingual Gradio and Streamlit dashboards, plus shared plotting/text modules.
- `notebooks/01_experiments_colab.ipynb` — Colab experiment notebook.
- `results/raw_metrics.csv` — per-run metric exports.
- `results/summary_metrics.csv.gz` — aggregated metrics; decompress before running the dashboard.
- `results/run_metadata.csv` — run configuration and execution metadata.
- `results/validation_report.txt` and `docs/results_audit.md` — validation and audit.
- `docs/figures/` — dashboard and analysis screenshots.
- `scripts/audit_results.py` — reproducible result audit.
- `tests/` — CPU-side tests.

To decompress the summary table:

```bash
gzip -dk results/summary_metrics.csv.gz
```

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

```bash
pip install -r requirements.txt
pytest -q
```

The included CPU-side suite passed: **33 tests**.

## Run the dashboard

First decompress the summary CSV as shown above, then run:

```bash
pip install -r dashboard/requirements.txt
python dashboard/app.py
```

For free hosting on Streamlit Community Cloud, choose branch `main` and main file path `dashboard/streamlit_app.py`. The Streamlit version uses the lightweight dependencies in `dashboard/requirements.txt` and provides the same five tabs for result exploration. Its Inspection tab supports image preview; model inference is not enabled in the hosted version because the dataset and demo checkpoint are not included.

The five tabs cover image inspection, model comparison, robustness, few-shot, and coreset.
The four metric-analysis tabs use the included CSV table.

The Inspection tab additionally requires MVTec AD bottle test images under
`data/native/bottle/test/` and a compatible demo checkpoint at
`dashboard/checkpoints/patchcore_bottle_demo.ckpt`. Neither the dataset nor checkpoint
is included in this public repository. The checkpoint is excluded by `.gitignore`.
The demo checkpoint uses a lighter ResNet-18 configuration and is separate from the
WideResNet-50 PatchCore configuration used for the experiment tables.

To create a public Gradio share link, set `AD_SHARE=1` before launching. Do not use
that option for private images or sensitive data.

## Re-run experiments and audit

Open `notebooks/01_experiments_colab.ipynb` in Google Colab. The audit can be
regenerated with:

```bash
python scripts/audit_results.py --results results --out docs/results_audit.md
```

## Dataset and licensing

MVTec AD is distributed by MVTec Software GmbH under its own terms. Obtain it from an
authorized source and review the license before use. **The dataset is not redistributed
in this repository.** The helper `scripts/download_bottle.py` downloads the bottle
category from a Hugging Face mirror; use it only in accordance with the dataset terms.

No code license has been selected yet. Until a license is added, the repository should
be treated as having no additional open-source license grant.
