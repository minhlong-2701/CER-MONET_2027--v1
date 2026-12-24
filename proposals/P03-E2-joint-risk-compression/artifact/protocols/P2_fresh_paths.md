# Protocol P2: multi-path confirmatory test of G1, architecture sweep, marginal controls

Status: written 2026-12-12 before any of the analyses below were run. No fresh path
with the seeds listed here has been simulated, and no grid model with seeds 2–4 has been trained.
Its SHA-256 is recorded in `results/RUNLOG.md`, and an RFC 3161 timestamp token for that hash
(`P2_fresh_paths.md.tsr`, from freetsa.org) is stored next to this file.
Nothing in this protocol is changed after the run. Any deviation is logged in RUNLOG as a deviation.

Context: this protocol answers an independent review. The points it addresses are:
- **W1:** the premise effect may depend on the post-freeze architecture.
- **W2:** the marginal controls are weak.
- **W3:** the earlier confirmatory test used a single fresh path.

## 1. Data
- **Processes:** the two synthetic processes of `data.py` (Synth-Gauss, Synth-t4), with unchanged parameters.
- **Fresh paths:** K = 20 per process, each of length T = 15000.
  - Simulation seeds: 20000 + p for Synth-Gauss and 21000 + p for Synth-t4, p = 0..19.
  - These seeds are disjoint from every seed used before (1234, 1235, 1334, 1335).
- **Origins:** evaluation uses the test origin range of the original split (the last 20% of the path).
- **Fitted on the original data, as in deployment:**
  - scaler and event thresholds: original training split;
  - recalibration maps: original calibration half.
- **Truth:** true event probabilities come from 2000 Monte-Carlo draws of the true process, as in `run_job.truth_probs`.

## 2. Models
- **(a) Deployed models.** The cached base models (`cache/models/<ds>_s<seed>.pt`, seeds 0–4) with their stored allocations: FP32, U3, HAWQ-MSE@3, JERA@3.
- **(b) Architecture grid.**
  - All 12 specifications of `tune_base.GRID` (anchor {none, mix, mix_rel} × lookback {48, 168} × width {128, 256}, 40 epochs).
  - Each is trained with seeds 0–4 on the original training split, exactly like the production model (`model.train`).
  - Spec 1 (none / 48 / 256) is the original, pre-freeze architecture.
  - Specs 8 (Synth-Gauss) and 4 (Synth-t4) are the deployed architectures.
  - The grid evaluates FP32 and uniform INT3 only. Allocator-based configs need per-model probes and are not part of the sweep.

## 3. Quantities (all after per-coordinate quantile recalibration, unless stated)
- **R:** realised 31-event Brier difference, config − FP32 (×1e-4).
- **T:** truth-based expected Brier excess, Δ mean (p̂ − p*)² over the 31 joint events (×1e-4).
- **Dependence-only (dep-only):** hybrid with FP32 marginals and the quantised copula (as in `jointeval`). Reported both realised (R_dep) and against the truth (T_dep).
- **Single-channel control events.**
  - Event: Y[h, i] > q_i(level), with q_i the training quantiles at levels 0.90, 0.95, 0.99, for every channel i and horizon h: 216 events, at base rates matched to AGG90/95/99.
  - Reported as realised Brier difference R_m and truth-based excess T_m.
- **Per-coordinate CRPS:** sample estimator E|X − y| − ½E|X − X'| in train-z-space, with X' a rolled copy of the samples. ΔCRPS is reported in %.
- **Other differences:** ΔMASE (%), ΔES (%), and coverage deviation.
- **Normalised excess per event family:** N_f = T_f / mean over events and origins of p*(1 − p*). This is the excess relative to the irreducible Bernoulli variance.
- **Ratio:** ρ = N_joint / N_single. It is computed for INT3 and for HAWQ-MSE@3.
- **Conditional recalibration control.**
  - Per-coordinate quantile maps are fitted separately in tertiles of the observed regime covariate c at the origin. The tertile edges come from the calibration origins.
  - The maps are applied to FP32 and INT3 alike.
  - Reported: R and T for INT3 under conditional recalibration, and the share of the global-recalibration excess that is removed.

## 4. Inference
- **Unit:** a (path, seed) cell value is the mean over test origins of the per-origin difference.
- **Primary:** a crossed bootstrap that resamples the 20 paths and the 5 seeds with replacement, independently, 2000 replications (seed 5). The statistic is the mean over the resampled cells. Intervals are 95% percentile intervals.
- **Secondary:** a t-interval over the 20 path means, each averaged over seeds.
- **Architecture sweep:** every 4th test origin (stride 4) is used to bound compute; the deployed analysis uses all origins.

## 5. Decision rules (fixed now)
- **G1a (multi-path).** U3 realised R has a primary CI above 0, |ΔMASE| ≤ 2%, and coverage deviation ≤ 0.02, on BOTH streams. The thresholds are those of `gates.json`.
- **G1b (multi-path).** R_dep has a CI above 0 and is positive in ≥ 4 of 5 seeds (seed means over paths), for U3 or HAWQ-MSE@3, on BOTH streams.
  - Multiplicity over the two configurations: Bonferroni, i.e. 97.5% CIs.
  - Results for each configuration are reported separately.
- **Architecture claim.** The premise effect "holds" for a grid specification iff the U3 realised R has a primary CI above 0 on BOTH streams.
  - The truth-based T is reported alongside.
  - The paper's conclusion is restricted to the specifications where the effect holds.
  - The count, and the result for the original architecture (spec 1), are reported in the abstract.
- **Marginal-vs-joint framing.**
  - If the primary CI of ρ (U3) lies above 1, joint events are disproportionately affected.
  - Otherwise the premise is reframed as "global per-channel recalibration does not restore conditional calibration after quantisation", and claims that marginal checks would certify the model are removed. Any certification claim must then name the specific weak checks (MASE, average coverage).
- **Conditional recalibration** is descriptive. The removed share is reported with its CI.

All outcomes are reported, whatever they show.
