# Implementation notes

## Survey scoring (Ramani et al., Int Dent J 2026)

- Data: Zenodo doi:10.5281/zenodo.18111904 (CC BY 4.0), file `P6_metrics_survey_data_records_RR_01.01.26.xlsx`
  (SHA-256 af736dfa40f8c6b1f151246cfd513e79031ef98c06711881d64d9e3395a4e04f), downloaded by
  `scripts/download_survey.py` and never redistributed.
- Scoring rule (from the article's methods): multiple-answer theory items are fully correct when exactly the
  keyed options are chosen; partial when a non-empty strict subset of the key and no wrong option is chosen
  (credit = keyed options chosen / key size); otherwise incorrect. Applied items are single-answer
  (correct/incorrect). Theory and applied totals are out of 6 each; overall out of 12. The "strict" score
  counts fully correct answers only (the article's abstract figure, 17.1%).
- Answer keys follow Tables 3 and 4 of the article.
- **T6 (balanced accuracy) key is inferred.** The article describes the key as "Mean of sensitivity & specificity;
  Adjusts for class imbalance". The two-option keys that carry these ideas give 0% fully correct; only the
  three-option key that also includes the option stating that balanced accuracy matters because accuracy is
  sensitive to class imbalance reproduces the published 6%. We use that key and flag it as inferred.
- **T4 (F1) differs from the printed table**: data 2/58/40 (correct/partial/incorrect) vs printed 2/54/44.
  No other key comes closer, and the article's own theory mean (1.41) requires 58 partial answers.
- **T6 row**: printed 6/61/34 adds to 101 with n = 100; the data give 6/61/33.
- **AI experience** (extension only): "no experience" = selected only "I have no experience or strong familiarity
  with AI" (40 people). One respondent also ticked two experience options; the article counts 41.
- **Chance baselines** in `results/survey_extension.json`: theory items use uniform random choice of a non-empty
  subset of the 5 options (1/31 = 3.2%); applied items use one of 5 options (20%). Most respondents ticked one
  option per theory item, so the subset model is only one possible reference.

## Metric conventions

- Proportion CIs: Wilson score (default), Clopper-Pearson, Jeffreys (equal-tailed, with the Brown-Cai-DasGupta
  boundary modification: lower bound 0 when k = 0, upper bound 1 when k = n), Wald (for comparison only).
- Bootstrap CIs are percentile intervals; replicates where a metric is undefined (e.g. PPV with no positive
  calls) are dropped and the count is stated in the method string.
- AUROC: Mann-Whitney form (ties 1/2); DeLong variance with a logit-transformed CI. With complete separation
  (AUROC 0 or 1) the CI is reported as not estimable.
- AUPRC = average precision as a step sum (identical to scikit-learn's `average_precision_score`).
- ECE: equal-width bins (default 10), weighted by bin size.
- HD95: larger of the two directed 95th-percentile boundary distances (MONAI convention); some tools use the
  95th percentile of pooled distances instead. Undefined when either mask is empty.
- Detection: predictions are matched in descending score order to the unmatched reference of the same class
  with the highest IoU >= threshold (COCO-style fallback; the PASCAL VOC devkit counts a prediction whose best
  reference is taken as a false positive). AP with all-point (VOC 2010+) or 101-point (COCO) interpolation.
- Consistency checker: enumerates all (TP, FP, FN, TN) with the given n (and n_pos if given) whose metrics round
  to the reported values ("round", "truncate" or "either" rounding). For n > 3000 the number of reference
  positives is required (enumeration cost).

## Simulations

`experiments/run_simulations.py` (fixed seeds; about 1 minute on a laptop CPU). The patient-level cluster
bootstrap is vectorised in the simulation; `tests/test_intervals.py` checks it gives the same interval as
`dentmetrics.intervals.cluster_bootstrap_ci` with the same seed. The "sanity" field of the consistency
simulation (true matrix among the solutions) is 100% by construction.
