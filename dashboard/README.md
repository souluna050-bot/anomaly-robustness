# Gradio dashboard

Run from the repository root. First decompress the included summary table:

```bash
gzip -dk results/summary_metrics.csv.gz
pip install -r dashboard/requirements.txt
python dashboard/app.py
```

The app reads `results/summary_metrics.csv` by default. You can override the paths:

- `AD_RESULTS_DIR`: directory containing `summary_metrics.csv`
- `AD_CHECKPOINT`: path to the bottle demo PatchCore checkpoint
- `MVTEC_ROOT`: directory containing MVTec AD categories
- `AD_SHARE=1`: enable a public Gradio share link

The Model Comparison, Robustness, Few-Shot, and Coreset tabs only need the result CSV.
The Inspection tab additionally needs the bottle test images and the compatible checkpoint
described in [`checkpoints/README.md`](checkpoints/README.md). These files are not included
in the public repository.
