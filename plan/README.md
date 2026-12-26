# CER review for Long and Huy

**Huy, please comment by noon on 26 December 2026 (Vietnam time).** Check the data history, the validation windows and the six training attempts per method. We aim to finish the full draft on 7 January 2027.

| Document | Review copy | Editable source |
| --- | --- | --- |
| Test design | [One-page PDF](CER-test-design.pdf) | [LaTeX](CER-test-design.tex) |
| Work plan | [Four-page PDF](CER-work-plan.pdf) | [Word checklist](CER-work-plan.docx) and [LaTeX](CER-work-plan.tex) |

[Run and seed list](schedule/planned-runs.csv) · [Validation windows](schedule/planned-origins.csv) · [Schedule checker](check_design.py)

## Test design for review

Long, 25 December 2026. Proposed revision of [the 24 December design](https://github.com/minhlong-2701/CER-MONET_2027--v1/blob/ace94028d9b30809a52c2b581c7e1bf9cafdecc7/plan/CER-test-design.tex). The one-page PDF is the handoff. These notes specify the proposed implementation. No fresh outcomes have been collected here.

## Decisions for 26 December

1. **Huy checks the data history.** Can anyone identify prior tuning or screening involving ETTh2 or the proposed Electricity users? Check project records and ask for confirmation. The absence of ETTh2 in the current loader is insufficient evidence of non-use.
2. **Huy checks the time blocks.** Are the smaller calibration samples acceptable for 201-knot maps? The proposal leaves 354 eligible ETTh2 origins, 369 per simulated history and 537 for Electricity in the last block. Record concerns before fitting. Never choose a split from the new outcomes.
3. **Huy checks the comparison.** Do six target choices against six restarts answer the practical question of what to do with six training attempts? This compares selection procedures. A difference cannot isolate the causal effect of mixing targets.
4. **Long records the decisions.** Freeze the design, cohort, seed list, tie rule, error handling, code revision, machine and budget after review and before new training. Aim for approval on 28 December. Keep changes in a dated record. Obtain agreement to any redesign before running it.

## Changes to the archived code

Paths below start at [the artifact source directory](https://github.com/minhlong-2701/CER-MONET_2027--v1/tree/ace94028d9b30809a52c2b581c7e1bf9cafdecc7/proposals/P03-E2-joint-risk-compression/artifact/src). Keep the archived inputs and replay workflow intact. Implement the new study in a separate runner and output directory.

| Source | Change required for the fresh comparison |
| --- | --- |
| data.py | The old Electricity screen uses all years. Use only training rows for eligibility. Add a distinct ETTh2 loader with a checked source, station, schema, timestamps and file hash. |
| config.py and model.py | Set ETTh2 explicitly to ETTh1’s 48-hour, width-128, two-block, rank-8 model with the mix_rel anchor. An unknown name otherwise falls back to the default width-256 model without an anchor. Use the existing base specs for the other datasets. |
| run_job.py, alloc.py and review_interaction.py | The old calibration rows inform early stopping and allocation. Pass separate windows to these functions and keep the last block unavailable during development. Recompute probes, allocations and comparison baselines for each fresh teacher. |
| review_mixed_refine.py | Keep the six objectives. Add five extra seeded restarts per endpoint. Do not import prior selections, test predictions or archived model states as fresh candidates. |
| review_mixed_refine_eval.py and root handoff.py | The saved-data workflow assumes old controls, seeds and paths. Make a new evaluator with new inputs. Reuse the paired bootstrap logic and construct the new test families explicitly. |

## Data and timing

**Synthetic series.** Keep the original process parameters and 15,000 rows. Preserve the 60/20/20 split. For each process, pair model seed 10 with the first history seed and increment both together through seed 19. Replace only the simulation seed for the trajectory, leaving the original process parameters fixed. Each model sees its own training and development history. Evaluate every run on the same 16 fresh test paths for its process, using the test portion of each path with its own preceding context. Discard the original development history’s test tail. Compute scaler, event thresholds and seasonal MASE denominator from each run’s training data alone. Inference is conditional on this simulator.

**Electricity.** Use the [UCI data](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014) and the archive’s hourly convention. Train in 2012–13. Screen the training rows for missing values, zero variance or runs of at least 24 nonpositive hours. Exclude all previously used client IDs from the sorted eligible list. Draw once with NumPy default_rng(2027), choice without replacement, size 16. Save the sorted IDs, eligible count and source hash privately. Do not assume the draft’s pool count still holds. If there are fewer than 16 eligible clients, a gap prevents valid scoring, or prior use is discovered, flag the dataset as blocked. No replacement draws after inspection.

**ETTh2.** Get the second hourly station from [ETDataset](https://github.com/zhouhaoyi/ETDataset). Keep HUFL, HULL, MUFL, MULL, LUFL, LULL and OT in order. Sum HUFL, MUFL and LUFL for aggregate events. Use consecutive 30-day months with row boundaries 8640, 11520 and 14400, excluding later rows. Neither real series establishes performance in a new calendar period. Ten model seeds share one test window per real dataset.

**Proposed split, subject to review.** Divide the raw validation rows into eight consecutive parts at floor(k × validation length / 8), k = 0 through 8. For a row interval [a,b), origins t run from max(167,a) through b−7 inclusive. Input uses 48 hours ending at t. Targets are t+1 through t+6. This deliberately skips six origins at each boundary. Observed past context can cross a boundary. Target rows cannot be reused between roles. The original 90-case archive stays unchanged.

| Block | Only permitted use |
| --- | --- |
| 1 | Choose the lowest validation NLL epoch of the teacher trained on the training split. Use the original 40-epoch schedule. |
| 2 | Fit provisional maps for allocation probes. |
| 3 | Compute probe sensitivities and search Interaction candidates. Keep the existing probe caps. |
| 4 | Rank the Interaction shortlist. Freeze the byte-feasible, deduplicated allocation pool. |
| 5 | Fit development maps for the teacher and students. Keep the teacher map fixed. |
| 6 | Update student weights. |
| 7 | Score all checkpoints and choose one winner per policy. |
| 8 | After all selections freeze, fit final maps for every method on this block alone. |

Use the original evenly spaced caps of 512, 512 and 256 origins on blocks 5–7. For Interaction use at most 128 uniformly spaced origins in block 3 and 256 in block 4. All allocation-only comparators get the same final map procedure, byte ceiling and evaluation origins. They have different offline costs. Log those costs.

## Search and outcomes

For each run, enumerate allocations in the order U3, HAWQ-MSE, JERA-T, Interaction. Keep the first occurrence of each bit tuple and log aliases. Measure the serialized ceiling with the uniform 3-bit model, including headers and auxiliary weight metadata. Compare the three selection procedures below for each distinct allocation.

| Procedure | Fits | Randomness |
| --- | --- | --- |
| Complete CER | Generic, teacher-only, observed-only, Mix25, Mix50, Mix75 | Each uses slot 0 for matching minibatches. Mixture numbers are the percent weight on observed labels. |
| Observed-only | Six observed fits | Slots 0–5 |
| Teacher-only | Six teacher fits | Slots 0–5 |

The schedule gives separate batch and event seeds in slot order. Slot 0 is shared with the corresponding CER arm. An identical fit may be computed once and referenced twice if inputs, configuration and output hashes match. There are 18 eligible entries per allocation and 16 distinct fits when the two matches are shared. Report both logical cost per method and actual elapsed time. Never count candidates as independent training replicates.

Retain Adam, learning rate 0.0001, batch 64, gradient clipping at 1 and 300 steps. For event arms, keep the coefficient 10, two independent ensembles of 32 draws and student map refits every 50 steps. Keep the teacher map fixed. Evaluate steps 0 through 300 at intervals of 50 with two independent 400-draw ensembles shared across candidates. Use the mean product of the two observed-label probability errors on block 7. Discard candidates over the byte ceiling. Within each policy, rank feasible candidates across all its allocations and checkpoints by score, step, allocation order, arm order as listed and slot. A feasible candidate has validation MASE no greater than 1.02 times FP32 MASE. If none are feasible, use the same ordering over all byte-valid candidates and flag the fallback. Stop if no byte-valid candidate exists or if required scores are nonfinite.

Record selected states, hashes, configurations, input hashes and split indices for all 40 runs before opening block 8. Fit one final map per model, then evaluate without reselection. Pair random draws across methods per case. At each origin average over the same 31 events using 1,600 samples. For predicted frequency q and outcome y, the ordinary score is (q−y)² and the fair score subtracts q(1−q)/1599. Compute each paired difference as CER minus comparator, then average. Lower is better. Also record MASE, mean absolute deviation from 80% marginal coverage, target frequencies, failures and packed bytes.

**Inference.** Follow the [original evaluation rule](https://github.com/minhlong-2701/CER-MONET_2027--v1/blob/ace94028d9b30809a52c2b581c7e1bf9cafdecc7/proposals/P03-E2-joint-risk-compression/manuscript/rewrite/05-evaluation.tex) with bootstrap seed 81231, 10,000 replicates and the new dimensions. For each simulation, average by run and path, then independently resample ten run indices and sixteen path indices with replacement and take their Cartesian product. For each real dataset resample ten runs, average the paired origin differences across those runs and apply one shared moving-block resample of length 48, truncating the last block. Use the 2.5th and 97.5th percentiles for marginal intervals. For observed mean difference D and bootstrap means B, the one-sided centered p-value is (1 + count[B − D ≤ D]) / 10001.

| Holm family | Tests | Claim |
| --- | --- | --- |
| Primary | 4 against observed-only | State exactly where CER passes. A claim spanning both kinds of data requires at least one real and one synthetic success. |
| Secondary | 4 against teacher-only | Separate supporting comparison. This cannot rescue a primary failure. |
| Supporting | 16 against HAWQ-MSE, Fisher-NLL, TQS-PTQ and CovPres | A broad allocation claim requires all four wins within at least one synthetic and one real dataset in this study. |

A win requires both mean differences below zero and a Holm-adjusted one-sided p-value below .05 in its family. Report all 24 comparisons. The original 104 and 12 tests stay separate. Limit findings to the datasets tested. No family-wide decision until every planned cell of that family is complete. Keep incomplete outcomes descriptive and pending.

## Computing plan

- **26–29 December, 24 GB.** After access is confirmed, benchmark one old ETTh1 development case only, with fixed inputs and random draws. Time CPU and GPU end to end including transfers, and record software, actual device, RAM, peak VRAM and wall time. The repository contains CPU-oriented code. Confirm device placement and deterministic operations before trusting a GPU result. Compare per-candidate scores and MASE, selected steps, feasibility flags, allocation and selected arm against the Mac CPU reference. Check repeated runs on the same backend. Require unchanged decisions and an end-to-end time reduction. Document all numerical discrepancies before approval. Otherwise use the CPU for the study. Never mix backends across competing methods.
- **28 December target.** Confirm data history, method, compute budget and review approval. Forecast the full cost using separate estimates for 40 teacher and allocation jobs, refinement fits per distinct allocation and 340 paired evaluation cases. The old 35-hour estimate is unverified. Allow for the 16-path evaluation cost. Aim to issue a progress table on 31 December.
- **30 December–2 January, 24 GB.** Finish approved jobs if feasible. Keep required server data, checkpoints and logs in persistent project storage. Confirm checkpoint recovery before each slot ends. Verify hashes after a handover. Keep sensitive access details, client lists and data out of the public repository.
- **3–6 January, 24 GB.** Check results and retry only failed jobs with the same seeds and recorded reason. Preserve previous attempts. If the machine changes, repeat the pilot check before resuming. If the projected budget is insufficient, report pending results in the 7 January draft. No favorable subset, unplanned seed or opportunistic GPU switch. The proposed study does not depend on the later 48 GB slots.

## Rebuild and check

From the `plan` folder, run the commands below. Use a new directory name for each generated schedule.

```sh
pdflatex -halt-on-error CER-test-design.tex
pdflatex -halt-on-error CER-test-design.tex
pdflatex -halt-on-error CER-work-plan.tex
pdflatex -halt-on-error CER-work-plan.tex
python3.12 check_design.py --write schedule-check
```

The two CSV files in `schedule/` are planned inputs. Each time range is zero-based, and the origin endpoints are inclusive before subsampling. The checker verifies schedule arithmetic and bookkeeping only. Actual data eligibility, previous use, implementation, compute time and scientific performance remain to be checked.
