# Interaction-aware allocation evaluation plan

Recorded 12 December 2026 before executing `review_interaction_eval.py`. This is a new revision experiment, not a rewrite of G2 or the earlier protocol.

The method searches whole configurations on the first half of the existing selection split and reranks a shortlist on the second half. It minimizes squared event-probability disagreement with recalibrated FP32, estimated using the cross-product of two independent Monte Carlo estimates. Selection uses no test outcomes. Configuration files and their SHA-256 sidecars are frozen before evaluation. The original training and real test datasets have already informed the research direction; real results remain exploratory.

Evaluate all five existing training seeds on eight fresh paths for each synthetic process (simulation seeds 51000--51007 and 52000--52007), and the existing Electricity and ETTh1 test streams. Use every original test origin and 1600 predictive samples, with common random numbers across configurations independent of development seeds. Report both ordinary and fair Brier scores, MASE, coverage deviation, bytes, runtime and probability hashes. Preserve every result.

Comparators: uniform INT3, HAWQ-MSE, Fisher-NLL, TQS-PTQ, CovPres, KL-Pres, HAWQ-NLL, HAWQ-MSE with covariance-head guard, TQS-MCKP, original JERA and JERA-T, all at the unchanged 3-bit byte ceiling. Fit each model's recalibration on the original calibration split. Include FP32 as reference. No test-based allocator selection or post-hoc exclusion of a baseline.

Report paired mean differences and intervals. Synthetic uncertainty resamples independent paths and training seeds as crossed factors, conditional on the one training realization. Real uncertainty uses a paired seed-by-moving-block bootstrap with 48-origin blocks. Use 10,000 bootstrap replicates, directional centered-bootstrap tests, and Holm correction across all 44 dataset-by-baseline comparisons. Report original six-comparison-family results separately if needed, without replacing the stronger family.

Success retains the original goal: beat each of the four required G2 baselines on at least one synthetic and one real stream, with corrected significance; also disclose every stronger comparator. Primary numerical inference uses fair Brier; ordinary Brier must agree in direction. The original G2 result is untouched. Fresh-path support cannot make reused real data into independent confirmation. Point accuracy and marginal coverage checks remain visible even where the original G2 comparison did not explicitly gate on them.

Failed first development execution (a validation-metadata filename mismatch) is retained in `results/review_interaction_first.log`. The corrected development log and all searched candidates are retained. A favorable development objective is not a favorable test result.
