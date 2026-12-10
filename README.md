# dentmetrics

[![tests](https://github.com/Decadentry/dentmetrics/actions/workflows/tests.yml/badge.svg)](https://github.com/Decadentry/dentmetrics/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25073752.svg)](https://doi.org/10.5281/zenodo.25073752)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10-3.12](https://img.shields.io/badge/python-3.10--3.12-blue.svg)](pyproject.toml)

**Task-aware performance metrics for dental AI, with confidence intervals, a consistency checker for
reported metrics, and an open re-analysis of the Ramani et al. survey on metric knowledge.**

> Research and education use only. Not a medical device and not for clinical decisions.

Ramani et al. (Int Dent J 2026) surveyed 100 oral-health researchers and clinicians and found that
fully correct answers to questions on AI performance metrics were rare (mean 17.1%), with confusion of
synonyms (sensitivity/recall), over-use of accuracy and metrics that do not fit the task. They released
their data openly (Zenodo, CC BY 4.0). `dentmetrics` is a small, tested Python library and command-line
tool built in response: it computes the metrics their questions are about, with intervals and
plain-language explanations, and it reproduces their survey results from the open data.

## What it does

| Module | What you get |
|---|---|
| `confusion` | 2x2 metrics (sensitivity/recall, specificity, PPV/precision, NPV, accuracy, balanced accuracy, F1, MCC, Youden J, LR+/LR-) with Wilson / Clopper-Pearson / Jeffreys / Wald CIs, bootstrap CIs for derived metrics, PPV/NPV at a target prevalence, cluster-aware (patient-level) CIs |
| `ranking` | AUROC with DeLong CI, average precision (AUPRC) with bootstrap CI, Brier score, ECE, calibration intercept/slope |
| `overlap` | Dice (DSC), IoU, HD95 for masks; mean-of-cases and pooled summaries |
| `detection` | box IoU (2D and 3D), AP and mAP at one or several IoU thresholds, all-point (VOC) or 101-point (COCO) interpolation |
| `consistency` | GRIM-style check: do reported, rounded metrics fit any integer confusion matrix with the stated n? Which reported value is the odd one out? |
| `guide` | plain-language explanations and pitfalls of each metric, and a metric set per task (classification, rare-outcome risk prediction, detection, segmentation) |
| `survey` | loader and scorer for the open survey data of Ramani et al. |

## Quickstart

```bash
pip install "git+https://github.com/Decadentry/dentmetrics.git"
dentmetrics cm --tp 45 --fp 12 --fn 5 --tn 138 --prevalence 0.05
dentmetrics check --n 200 sensitivity=90.0% specificity=92.0% accuracy=91.5%
dentmetrics explain recall
dentmetrics guide segmentation
```

Scores and masks:

```bash
dentmetrics scores predictions.csv --threshold 0.5     # CSV with columns y,score
dentmetrics overlap --pred case1_pred.npy --ref case1_ref.npy
```

Survey re-analysis (downloads the open data from Zenodo; it is not redistributed here):

```bash
git clone https://github.com/Decadentry/dentmetrics && cd dentmetrics
pip install -e ".[experiments]"
python scripts/download_survey.py            # CC BY 4.0, Ramani et al., doi:10.5281/zenodo.18111904
dentmetrics survey data/survey.xlsx
python experiments/run_survey.py             # results/survey_*.json, docs/figures/survey_items.png
python experiments/run_simulations.py        # results/sim_*.json, two figures (about 1 min on a laptop CPU)
```

Python API:

```python
from dentmetrics import ConfusionMatrix, auroc_delong, check, explain
cm = ConfusionMatrix(tp=45, fp=12, fn=5, tn=138)
cm.report()                      # all metrics with CIs
auroc_delong(y_true, scores)     # estimate, lower, upper
check(200, {"sensitivity": "90.0%", "specificity": "92.0%", "accuracy": "91.5%"})
```

## Results

All numbers below come from `results/*.json` in this repository.

### 1. Survey reproduction (open data, n = 100)

Scoring follows the article: a multiple-answer item is fully correct when exactly the keyed options are
chosen, partial when a non-empty subset of the key and no wrong option is chosen (credit = share of key
chosen), otherwise incorrect.

| | Published | Reproduced |
|---|---|---|
| Fully correct, all 12 items (mean, SD) | 17.1%, 15.2% | 17.1%, 15.2% |
| Theory score with partial credit (of 6) | 1.41 | 1.41 |
| Applied score (of 6) | 1.7 | 1.7 |
| Overall with partial credit (of 12) | 3.1 (25.9%) | 3.11 (25.9%) |
| Items with the same % fully correct | 12 | 11 of 12 directly; T6 with the inferred key (12 of 12) |
| Items with the same correct/partial/incorrect split (within 0.5 points) | | 10 of 12 |

The two item-level differences ([`results/survey_reproduction.json`](results/survey_reproduction.json)):
for the F1 item (T4) the data give partial/incorrect 58%/40% where the article's table shows 54%/44%;
the data value is the one that is consistent with the article's own theory mean of 1.41. For the
balanced-accuracy item (T6) the article's row (6/61/34) adds to 101; the data give 6/61/33. The T6
answer key is our inference: of the keys consistent with the article's description, only the
three-option key reproduces the published 6% fully correct (see
[`docs/IMPLEMENTATION_NOTES.md`](docs/IMPLEMENTATION_NOTES.md)).

Extensions (exploratory; not analyses of the article): bootstrap CIs for the mean scores (fully
correct 17.1%, 95% CI 14.1-20.2%); reliability of the 12-item test (KR-20 0.60); self-rated confidence
correlates with score (Spearman rho 0.33, 95% CI 0.13-0.51); participants with some AI experience scored
higher than those without (29.5% vs 20.5% with partial credit; difference 9.0 points, 95% CI 3.9-14.0;
40 vs 60 people under our definition, the article reports 41 without experience). A sensitivity analysis
of the caries item A3 (accepting specificity as well as precision) is in
[`results/survey_extension.json`](results/survey_extension.json).

![Survey items](docs/figures/survey_items.png)

### 2. Why the metric must match the task (simulations, no patient data)

- **Prevalence** ([`sim_prevalence.json`](results/sim_prevalence.json)): one score model at one threshold
  (sensitivity = specificity = 0.90) applied at prevalences from 50% to 1%. Accuracy stays 0.90 and
  AUROC 0.965, but PPV falls from 0.90 to 0.08, F1 from 0.90 to 0.15 and AUPRC from 0.97 to 0.47.
  Calling everything negative would score 99% accuracy at 1% prevalence.
- **Interval coverage** ([`sim_proportion_ci_coverage.json`](results/sim_proportion_ci_coverage.json)):
  exact binomial coverage of nominal 95% intervals for sensitivity with 10-200 positives: Wald mean 0.78
  (minimum 0.10), Wilson 0.947 (0.904), Jeffreys 0.956 (0.885), Clopper-Pearson 0.976 (0.956).
- **Teeth clustered in patients** ([`sim_cluster_coverage.json`](results/sim_cluster_coverage.json)): when
  detection varies between patients (patient logit SD 2, 100 patients with 12 teeth each),
  a Wilson interval that treats teeth as independent covered 79% of the time; the patient-level cluster
  bootstrap covered 94%. With 30 patients the cluster bootstrap under-covers (0.92-0.94; Monte Carlo SE
  0.007), and with no patient effect the plain Wilson interval is better.
- **Dice vs IoU** ([`sim_dice_iou_ranking.json`](results/sim_dice_iou_ranking.json)): per image the two
  always rank cases the same way, but mean DSC and mean IoU disagreed on which of two methods was better
  in 4.6% of 20,000 simulated comparisons, and in 32% of those where mean DSC differed by less than 0.02
  (an illustration; the rate depends on the simulated scenarios).
- **Detection** ([`sim_detection_threshold.json`](results/sim_detection_threshold.json)): for one simulated
  set of 3D lesion detections, mAP was 0.71 at IoU 0.50, 0.40 at IoU 0.75 and 0.40 for COCO 0.50:0.95;
  VOC vs COCO interpolation changed mAP by less than 0.001. Report the IoU threshold.
- **Consistency checker** ([`sim_consistency.json`](results/sim_consistency.json)): for 1,000 random
  confusion matrices (n 50-1000), reported sensitivity, specificity and accuracy (one decimal, in %)
  pinned down a single matrix in 72% of cases, and 95% when PPV was added; a 0.5-point typo in accuracy
  was flagged as inconsistent in 100% of 500 cases (99.4% for a 0.2-point shift).

![Prevalence](docs/figures/prevalence.png)

## How this compares with the paper

`dentmetrics` reproduces the article's published summary scores and all 12 item-level % correct values
from the open data, documents two small table discrepancies, and adds intervals and exploratory
analyses. It does not re-run or change the survey, and its extensions are not part of the article. The
library and simulations are teaching and checking aids built around the knowledge gaps the article
describes; they are not a validated educational intervention.

## Limitations

- Survey extensions are exploratory, on 100 self-selected respondents; subgroup results are not
  confirmatory.
- The T6 key is inferred from the published rate (documented).
- Simulations use simple generative models chosen for illustration; their numbers depend on the chosen
  scenarios.
- The consistency checker assumes a single 2x2 table; averages over folds, classes or readers, or
  different denominators, will look "inconsistent" for legitimate reasons. Large n needs the number of
  positives (`--n-pos`) for speed.
- HD95 uses the larger of the two directed 95th-percentile distances (MONAI convention); detection
  matching lets a prediction fall back to the next unmatched reference (COCO style). See
  [`docs/IMPLEMENTATION_NOTES.md`](docs/IMPLEMENTATION_NOTES.md).

## Intended use

Research, teaching and checking of reported results in dental and medical AI. Not a medical device;
not for diagnosis or treatment decisions.

## How to cite

Please cite the article, the dataset and this software (see [`CITATION.cff`](CITATION.cff)):

- Ramani R, Jones B, Chaurasia A, Khazaei Y, Schwärzler J, Uribe SE, Schwendicke F, Tichy A. Knowledge and
  awareness of performance metrics in dental image analysis with artificial intelligence: a
  cross-sectional survey of researchers and clinicians. *Int Dent J.* 2026;76(4):109566.
  doi:[10.1016/j.identj.2026.109566](https://doi.org/10.1016/j.identj.2026.109566)
- Ramani R, et al. Survey data (v1.0). Zenodo; 2025. doi:[10.5281/zenodo.18111904](https://doi.org/10.5281/zenodo.18111904) (CC BY 4.0)
- Boustani Hezarani H. dentmetrics (v1.0.0). Decadentry; 2026. https://github.com/Decadentry/dentmetrics. doi:10.5281/zenodo.25073752

Technical note (PDF, CC BY 4.0): [10.5281/zenodo.25073825](https://doi.org/10.5281/zenodo.25073825).

## Acknowledgement

The survey data and its design are the work of Ramani et al. and the ITU/WHO/WIPO Global Initiative on
AI for Health, Topic Group Oral Health. This is an independent implementation (no code from the authors
was used); the authors were not involved and do not endorse it.

## License

MIT © 2026 Hossein Boustani Hezarani / Decadentry. The survey data are downloaded by script under their
own licence (CC BY 4.0) and are not included in this repository.
