# Anomaly Robustness: PatchCore and PaDiM on MVTec AD

A reproduction and robustness study of industrial visual anomaly detection using
[Anomalib](https://github.com/open-edge-platform/anomalib). The repository contains
experiment code, notebooks, tests, result tables, an independent results audit, and a
bilingual Gradio dashboard.

Research questions and the pre-registered protocol are described in
[`docs/research_plan.md`](docs/research_plan.md).

## Current results

The archived result tables contain:

- **735 raw metric rows** and **245 aggregated rows** across four experiment stages.
- **285 completed run records** in `results/run_metadata.csv`.
- **15 MVTec AD categories** in the reproduction stage.
- **5 categories** in the robustness, few-shot, and coreset studies.

Headline means across categories and seeds:

| Reproduction stage | Image AUROC | Pixel AUROC |
|---|---:|---:|
| PaDiM | 0.8864 | 0.9609 |
| PatchCore | 0.9823 | 0.9801 |

The full tables and caveats are in [`docs/results_audit.md`](docs/results_audit.md).
The audit recomputes the summary values from the raw CSV and matches all 245 groups
(with differences at floating-point rounding level).

**Important limitations:** seed is confounded with the PyTorch build, six runs have no
GPU metadata (CPU fallback), image F1 becomes degenerate for many corrupted runs, and
the recorded peak-GPU-memory column is not reliable for memory-bank comparisons.
Use AUROC as the main corruption metric and do not make memory claims from that column.
See the audit for details.

## Repository layout

```text
anomrob/                 Experiment pipeline, data, corruptions, aggregation, reports
notebooks/               Colab experiment notebooks (quick workflow and detailed run)
tests/                   CPU-side tests
scripts/                 Result audit and MVTec bottle download helper
results/                 Raw/summary metric CSVs and run metadata
dashboard/               Bilingual Gradio dashboard and plotting/text modules
docs/                    Research plan, audit, and dashboard figures
```

The per-run JSON artifacts are not included in this archive; `results/raw/` is kept
with a `.gitkeep` placeholder. The CSV exports and run metadata are included.

## Run tests

```bash
pip install -r requirements.txt
pytest -q
```

The test suite was run when preparing this repository: **33 tests passed**.

## Run the dashboard

Install the dashboard dependencies and launch from the repository root:

```bash
pip install -r dashboard/requirements.txt
python dashboard/app.py
```

The dashboard has five tabs: image inspection, model comparison, robustness, few-shot,
and coreset. The four metric-analysis tabs use the included CSV files.

The Inspection tab additionally requires:
- the MVTec AD `bottle` test images under `data/native/bottle/test/`;
- the demo checkpoint at
  `dashboard/checkpoints/patchcore_bottle_demo.ckpt`.

Neither the dataset nor the checkpoint is included in this public repository. The
checkpoint is intentionally excluded by `.gitignore`; place your own compatible
checkpoint at the path above. The lightweight demo checkpoint is separate from the
WideResNet-50 PatchCore configuration used for the experiment tables.

To create a public Gradio share link, set `AD_SHARE=1` before launching. Do not use
that option for private images or sensitive data.

## Re-run experiments

Open `notebooks/01_experiments_colab.ipynb` in Google Colab and follow the cells.
The detailed notebook is also included as
[`notebooks/01_experiments_colab_detailed.ipynb`](notebooks/01_experiments_colab_detailed.ipynb).
The pipeline supports resumable runs and the result audit can be regenerated with:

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
