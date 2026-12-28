# Streamlit dashboard

The primary hosted application is **Streamlit**:

https://anomaly-robustness.streamlit.app/

Run locally from the repository root:

```bash
pip install -r dashboard/requirements.txt
streamlit run dashboard/streamlit_app.py
```

## Tabs

- **Inspection** runs the bottle-only PatchCore demo checkpoint and displays the prediction, anomaly score, anomaly map, and overlay.
- **Model Comparison**, **Robustness**, **Few-Shot**, and **Coreset** visualize the experiment metrics.

## Inspection requirements

The current Streamlit app loads the compatible demo checkpoint from the repository root (`model.ckpt`). The hosted app already has the checkpoint configured; users of the hosted app do not need to upload a checkpoint.

The demo checkpoint is trained for the MVTec AD **bottle** category only. Its configuration is ResNet-18, layers 2 and 3, 0.1% coreset sampling ratio, and 9 nearest neighbors. It is not the same configuration as the experiment tables.

The MVTec dataset is not needed to inspect an uploaded image. For the commission's prepared examples, see [sample_images](sample_images/README_RU_EN.md). Download an example image and upload it in the Inspection tab.

## Results data

The Streamlit app builds its summary directly from `results/raw_metrics.csv`. It does not need you to decompress `summary_metrics.csv.gz`.

## Dependencies

The hosted app uses `dashboard/requirements.txt` and the system packages in the repository's `packages.txt`.
