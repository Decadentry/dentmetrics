# dentmetrics - specification (S1, 6 Dec 2026; written up 7 Dec 2026)

Source: Ramani R, et al. Int Dent J 2026;76(4):109566, doi:10.1016/j.identj.2026.109566 (open access);
open data Zenodo doi:10.5281/zenodo.18111904 (CC BY 4.0).

Problem: the survey shows that oral-health researchers and clinicians rarely answer metric questions fully
correctly (17.1%), confuse synonyms and choose metrics that do not fit the task.

Tool: (1) a tested metrics library with intervals for the metrics the survey asks about (classification,
ranking, calibration, overlap, detection); (2) a checker for whether reported rounded metrics fit any integer
confusion matrix; (3) plain-language explanations and task-wise metric sets; (4) an open reproduction of the
survey from its data; (5) simulations that illustrate the knowledge gaps (prevalence, CI choice, clustering,
Dice vs IoU, IoU thresholds).

Acceptance: all published summary scores and item % correct reproduced or discrepancies explained; metric
functions cross-checked against scikit-learn/statsmodels in tests; CLI handles bad input with clear errors;
CI green on Python 3.10-3.12; every README number from results/*.json.
Repo: Decadentry/dentmetrics. Topics: dental-ai, oral-health, performance-metrics, evaluation, reproducibility.
