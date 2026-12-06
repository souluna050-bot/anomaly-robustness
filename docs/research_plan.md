# Research plan (frozen before running experiments)

**Working title:** How robust is PatchCore? A reproduction and robustness study of memory-bank
anomaly detection on MVTec AD.

**Status:** plan only. Update the *Deviations* section at the bottom whenever the plan changes,
with the date and the reason. No result in this repository may be reported without the exact
command/config that produced it (see `results/raw/*.json`, each one stores its config and environment).

## 1. Questions

| ID | Question | Why it matters |
|----|----------|----------------|
| Q1 | Can the published PatchCore image/pixel AUROC on MVTec AD be reproduced with the Anomalib implementation? | A result that cannot be reproduced cannot be extended. |
| Q2 | How do image and pixel AUROC degrade under photometric shift (noise, blur, darkening, low contrast, JPEG) at three severities, for PatchCore vs. PaDiM? | Real cameras and lighting differ from benchmark conditions. |
| Q3 | How many normal training images are needed? (n = 5, 10, 25, 50, all) | Normal data is cheap, but not free. |
| Q4 | What does the coreset ratio (1%, 10%, 25%) buy in accuracy, and what does it cost in fit time, test time and GPU memory? | PatchCore's practical bottleneck is the memory bank. |
| Q5 (optional) | Do conclusions change on VisA (smaller defects)? | MVTec AD is close to saturated, so extra data adds discriminative power. Only if compute allows. |

## 2. Hypotheses (to be tested, not assumed)

- H1: Pixel-level AUROC degrades faster than image-level AUROC under noise and blur, because
  localisation relies on fine patch statistics.
- H2: Darkening and contrast loss hurt texture categories (carpet) more than object categories (bottle).
- H3: Accuracy saturates well before the full training set (n = 25-50), with larger variance at n = 5.
- H4: Going from a 10% to a 1% coreset costs little accuracy but saves most of the memory and test time.

Any hypothesis that is not supported is reported as such.

## 3. Protocol

**Models.** PatchCore (WideResNet-50, layers 2+3, Anomalib defaults), PaDiM (ResNet-18). EfficientAd and
Dinomaly are optional extras if the free-tier budget allows; they are not part of the core claims.

**Data.** MVTec AD, all 15 categories for Q1. Q2-Q4 use five categories fixed *in advance*:
bottle, carpet, screw, pill, transistor (a mix of easy/hard, texture/object).

**Two protocols**
- *A (native)*: original images, Anomalib's own preprocessing. Used only for Q1.
- *B (resized-256)*: all images and masks are resized once by the same function; corruptions are
  applied to **test images only**, so model fitting does not change across corruptions
  (fit once, evaluate on all test variants). The clean B variant is the control for every delta.

**Corruptions (severity 1/2/3).** Gaussian noise (sigma 2/5/10% of range), Gaussian blur (radius
0.5/1/2 px), brightness factor 0.75/0.50/0.30, contrast factor 0.8/0.6/0.4, JPEG quality 50/25/10.
Photometric only, so ground-truth masks remain valid.

**Seeds.** 3 seeds for every stochastic model (PatchCore's coreset projection, PaDiM's feature
selection, few-shot subset sampling). Report mean and standard deviation; with 3 seeds we describe
spread rather than claim significance.

**Metrics.** Image AUROC and pixel AUROC (Anomalib). Efficiency: fit seconds, test seconds, peak GPU
memory. PRO score is a possible addition if the library exposes it for this version.

**Reproduction criterion (Q1).** Our mean image AUROC per category within 1 percentage point of the
paper's table, or the gap is explained (preprocessing, backbone, library version). The comparison table
cites the paper's numbers and our numbers side by side, per category.

## 4. Compute budget (free Colab / Kaggle)

- Sessions disconnect: every run writes one JSON and is skipped if complete, so any session can be resumed.
- The robustness suite needs only (models x categories x seeds) *fits* = 2 x 5 x 3 = 30, because
  corrupted test sets reuse the fitted model. Few-shot (Q3) and coreset (Q4) need their own fits.
- Before committing to the full grid, the smoke test measures fit time and memory on one category;
  the grid is trimmed to fit the measured budget, and the trim is logged under *Deviations*.

## 5. Threats to validity (to discuss in the report)

- MVTec AD is near saturation, so differences between methods can be within seed noise.
- Synthetic photometric corruptions are a proxy for real distribution shift.
- Fixed corruption strengths are our choice; a different scale could change rankings.
- Library-version differences from the original implementation can explain small gaps in Q1.
- Five categories are a sample; conclusions are about those categories, not all of MVTec AD.

## 6. Deliverables

1. Public repository: code, tests, configs, raw JSON per run, one-command smoke test.
2. A 3-4 page report: setup, reproduction table, robustness curves, few-shot and coreset trade-offs,
   failure-case analysis (at least 3-4 examples with a hypothesis for each), limitations.
3. A short demo video of the heat maps (optional, last).

## Deviations from this plan

_(none yet)_
