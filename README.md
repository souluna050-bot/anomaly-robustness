# Anomaly Robustness: PatchCore and PaDiM on MVTec AD

A reproduction and robustness study of industrial visual anomaly detection using
[Anomalib](https://github.com/open-edge-platform/anomalib). This repository includes
the experiment pipeline, a bilingual Gradio dashboard, result exports, audit material,
tests, and a Colab notebook.

Research questions and protocol: [`docs/research_plan.md`](docs/research_plan.md).

## First: restore the supplementary files

Some larger text/data files are kept together in
[`supplementary_project_files.zip`](supplementary_project_files.zip). Download it and
extract it into the repository root to restore the notebook, tests, audit script,
raw result CSV, run metadata, and validation report:

```bash
unzip -o supplementary_project_files.zip -d .
```

The aggregated dashboard table is stored separately as `results/summary_metrics.csv.gz`.
Before launching the dashboard, decompress it:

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

## Repository layout

```text
anomrob/                 Experiment pipeline, data, corruptions, aggregation, reports
dashboard/               Bilingual Gradio dashboard and plotting/text modules
docs/                    Research plan and audit (audit restored from supplementary ZIP)
results/                 Summary metrics (compressed) and raw exports in supplementary ZIP
scripts/                 MVTec bottle download helper (audit script in supplementary ZIP)
notebooks/               Colab notebook in supplementary ZIP
tests/                   CPU-side tests in supplementary ZIP
```

## Run tests

After extracting the supplementary ZIP:

```bash
pip install -r requirements.txt
pytest -q
```

The included CPU-side suite passed: **33 tests**.

## Run the dashboard

After decompressing the summary CSV:

```bash
pip install -r dashboard/requirements.txt
python dashboard/app.py
```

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

## Re-run experiments

Open `notebooks/01_experiments_colab.ipynb` in Google Colab after extracting the
supplementary ZIP. The audit can be regenerated with:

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
