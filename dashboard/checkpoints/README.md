# Demo checkpoint

The active Streamlit application uses the compatible bottle demo checkpoint configured as:

`model.ckpt`

The checkpoint is used by the **Inspection** tab. The hosted Streamlit application has it configured, so users of the hosted application do not need to upload a checkpoint.

The demo model is specific to the MVTec AD **bottle** category:

| Setting | Demo checkpoint |
|---|---|
| Backbone | ResNet-18 |
| Feature layers | layer2 and layer3 |
| Coreset sampling ratio | 0.1% |
| Nearest neighbors | 9 |
| Training category | bottle |

This demo checkpoint is separate from the configurations used to produce the experimental result tables, which include WideResNet-50 and different coreset ratios. Its anomaly score is not a probability and should not be compared directly with the experiment-table metrics.

Do not upload or replace the checkpoint unless you have verified that it matches the architecture and configuration in `dashboard/streamlit_app.py`.
