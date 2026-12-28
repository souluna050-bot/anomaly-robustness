# Anomaly Robustness: PatchCore and PaDiM on MVTec AD

**[Open the live Streamlit dashboard](https://anomaly-robustness.streamlit.app/)** · **[View the source code](https://github.com/souluna050-bot/anomaly-robustness)**

A research project on visual anomaly detection in industrial images using PatchCore and PaDiM on the MVTec AD dataset. The repository includes the experimental pipeline, evaluation results, robustness studies, result audits, tests, a Google Colab notebook, and an interactive Streamlit dashboard.

## Live demonstration

Open the [Streamlit application](https://anomaly-robustness.streamlit.app/). No local installation is required to use the hosted demo.

The application contains five tabs:

1. **Inspection** — run the PatchCore demo model on an uploaded image and view its prediction, anomaly score, anomaly map, and overlay.
2. **Model Comparison** — compare PatchCore and PaDiM.
3. **Robustness** — explore model performance under image corruptions.
4. **Few-Shot** — examine performance with different numbers of training images.
5. **Coreset** — explore the effect of coreset size.

### Sample images

Two bottle-category examples are provided for trying the **Inspection** tab:

- [Normal image — 007.png](dashboard/sample_images/normal/007.png)
- [Anomalous image — 010.png](dashboard/sample_images/anomaly/010.png)
- [Sample image documentation](dashboard/sample_images/README.md)

To use an example, open the image link, download the file, select **Inspection** in the hosted application, and upload the downloaded image. Repeat the process for the other example. Images are stored in the repository; the application does not load them automatically.

### Demo model and scope

The Inspection tab uses a dedicated PatchCore checkpoint for the MVTec AD **bottle** category. The model was trained using normal bottle images and is not intended for other categories.

Demo configuration: ResNet-18 backbone, feature layers layer2 and layer3, coreset sampling ratio 0.1%, and 9 nearest neighbors. This configuration differs from the experimental configurations used in the result tables, which include WideResNet-50 and other coreset settings.

The hosted application has its demo checkpoint configured; users do not need to upload a checkpoint. The MVTec AD dataset is not required to inspect an individual uploaded image.

The anomaly score is a model score, not a probability. Predictions depend on the input image and the selected model configuration.

## Repository structure

- `anomrob/` — experimental pipeline, data processing, image corruptions, and aggregation.
- `dashboard/` — Streamlit application, supporting modules, and sample images.
- `notebooks/01_experiments_colab.ipynb` — Google Colab notebook for running experiments.
- `results/raw_metrics.csv` — per-run metrics.
- `results/summary_metrics.csv.gz` — compressed summary metrics.
- `results/run_metadata.csv` — run metadata.
- `results/validation_report.txt`, `docs/results_audit.md` — validation report and results audit.
- `docs/research_plan.md` — research plan.
- `scripts/` — helper scripts, including the results audit.
- `tests/` — automated tests.

## Experimental results

The exported results contain 735 raw metric rows, 245 aggregated rows, and 285 run-metadata records across four stages. The reproduction stage covers all 15 MVTec AD categories; the robustness, few-shot, and coreset studies use five categories.

Mean reproduction-stage metrics across categories and seeds:

| Model | Image AUROC | Pixel AUROC |
|---|---:|---:|
| PaDiM | 0.8864 | 0.9609 |
| PatchCore | 0.9823 | 0.9801 |

The independent audit compares all 245 aggregated groups with values recalculated from the raw results, within floating-point tolerance.

### Interpretation notes and limitations

- Seeds were run across different PyTorch builds, so variation between seeds also reflects environment differences.
- GPU information is missing for six runs; their execution times should not be directly compared with GPU runs.
- Image F1 becomes degenerate for many corrupted images; AUROC is the primary metric for robustness analysis.
- Peak GPU memory values are not suitable for reliable memory comparisons.

See the [results audit](docs/results_audit.md) for details.

## Run the dashboard locally

From the repository root:

```bash
pip install -r dashboard/requirements.txt
streamlit run dashboard/streamlit_app.py
```

The summary tabs use `results/raw_metrics.csv`. The Inspection tab requires a compatible demo checkpoint, configured in the current deployment as `model.ckpt` in the repository root.

## Tests

Install the project dependencies and run:

```bash
pip install -r requirements.txt
pytest -q
```

A previous successful test run included 33 tests. Re-run the test suite to verify the current environment before making changes or releases.

## Re-running experiments and auditing results

Open `notebooks/01_experiments_colab.ipynb` in Google Colab. The results audit can be regenerated with:

```bash
python scripts/audit_results.py --results results --out docs/results_audit.md
```

## Dataset and licensing

MVTec AD is distributed by MVTec Software GmbH under its own terms. Obtain the dataset from an authorized source and comply with its conditions. The full dataset is not included in this repository.

## Project license

This repository is provided under a restrictive, evaluation-only license. You may view, download, and make unmodified copies for personal, non-commercial evaluation, academic review, and educational reference. Modification, derivative works, redistribution, sublicensing, and commercial use are not permitted without prior written permission.

See [LICENSE](LICENSE) for the full terms. This is a custom restrictive license, not an OSI-approved open-source license. Third-party software, datasets, models, and other materials remain subject to their own terms.
