# Demo checkpoint

`patchcore_bottle_demo.ckpt` (about 11 MB) is the checkpoint used by the **Inspection** tab only.
Copy your file here under this exact name (the file that Anomalib wrote to
`.../Patchcore/MVTecAD/bottle/v1/weights/lightning/model.ckpt`).

It is **not** the configuration used for the experiment tables:

| | Demo checkpoint (Inspection tab) | Experiments (other tabs) |
|---|---|---|
| Backbone | ResNet-18, layers 2 and 3 | WideResNet-50, layers 2 and 3 |
| Coreset ratio | 0.1% | 10% by default (1% and 25% in the coreset stage) |
| Trained on | bottle, on CPU | GPU runs |

The lightweight setup keeps the file small enough for GitHub. Its anomaly scores are
normalized model scores (threshold 0.5), not probabilities, and are not the numbers
reported in the tables.
