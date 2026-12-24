# CER — student research handoff

Snapshot: 12 December 2026. Student: unassigned. Supervisor and sole current author: Xuan-Bach Le, HCMUT / VNU-HCM, lexuanbach@hcmut.edu.vn. This is an implemented compression/refinement study and manuscript awaiting substantial revision. No submission or editorial acceptance is recorded in this package.

## Start here

Read the [main paper](proposals/P03-E2-joint-risk-compression/manuscript/main.pdf), [supplement](proposals/P03-E2-joint-risk-compression/manuscript/esm.pdf), and [review.md](review.md). CER asks how to retain useful joint-event probabilities when compressing a probabilistic time-series forecaster. A concrete event is whether an aggregate load exceeds a threshold at a future horizon. Accurate marginal intervals alone do not guarantee accurate probabilities of such joint events.

The method chooses a weight-bit allocation, refines a small forecaster using teacher/observed event-target mixtures, and fits marginal calibration maps. The study distinguishes allocation-only controls, generic reconstruction, teacher-only, observed-only, complete CER selection and mixture-only selection. That distinction is central to the review: CER's extra benefit over observed-only refinement is narrow.

Four simulated reviewers scored **3, 3, 3, 4 out of 5** (mean 3.25). Meta-review: **major revision**. These are Codex-generated perspectives from one workflow, not independent human reviews, new ChatGPT Pro responses or an editorial decision. Use the full acceptance checklist in `review.md` as the revision contract.

## What the evidence says

The retained forecaster is a residual Gaussian MLP with width 128, two residual blocks, covariance rank 8, 48-hour history and six-step horizon. Eight weight matrices receive 2/3/4/6/8-bit allocations. CER evaluates six refinement arms including endpoint and intermediate targets. Calibration maps have 201 knots per channel/horizon. Weights are actually serialized; forward computation remains floating point.

The primary evaluation contains 90 cases: two synthetic processes, eight paths, five training seeds, plus ETTh1 and Electricity at five seeds each. The primary family contains 104 comparisons; the mixture-only family contains 12. Required allocation-baseline comparisons pass jointly on Synth-Gauss, Synth-t4 and ETTh1, but fail on Electricity. Complete CER versus observed-only passes corrected superiority **only on Synth-t4**. Mixture-only is worse than observed-only on ETTh1. Retain those failures and all controls.

The selected weight payload is approximately one tenth of FP32 weight storage. This excludes calibration maps, activations, sampling buffers and transient dequantization; it is not a total-memory or integer-kernel speedup claim. Electricity CER MASE is approximately .9995 versus .9742 for FP32. The paper's original fixed float32 tolerance failed on three origin values; its later arithmetic sensitivity preserved all primary and secondary decisions. Do not rewrite that history as an initially passing check.

Training/development choices evolved after earlier test exposure. Saved-data replay and the separate premise study are not independent confirmation of CER. The large standalone premise-audit bundle is intentionally excluded as requested. The manuscript preserves its reported scope and limitations; reproducing that excluded historical audit is not a supported workflow of this student archive.

## Files and implementation map

The original relative layout is retained. **P** below means `proposals/P03-E2-joint-risk-compression`; **A** means `P/artifact`.

| Location | Purpose |
|---|---|
| `readme.md`, `review.md` | Student instructions and current four reviews, scores, meta-review and checklist |
| `P/manuscript/main.tex`, `esm.tex`, `preamble.tex`, `rewrite/` | Active editable article and appendix; all generated tables and bibliography |
| `P/manuscript/figures/` | Included figure PDFs and editable TikZ overview |
| `A/src/config.py`, `data.py`, `model.py` | Data splits, seeds, architecture, training and Gaussian-head implementation |
| `A/src/quant.py`, `alloc.py` | Real packing, byte accounting and allocation-baseline adaptations |
| `A/src/jointeval.py`, `fresh_paths.py` | Calibration, event definitions, sampling and synthetic path setup |
| `A/src/review_refine.py`, `review_mixed_loss.py`, `review_mixed_refine.py` | Generic/teacher/observed objectives, target mixing and selection |
| `A/src/review_mixed_refine_eval.py`, `review_mixed_refine_stats_v2.py` | Evaluation and original inference specification |
| `A/results/review_mixed_refine/` | Twenty frozen selections, all candidate states and packed weight blobs |
| `A/results/review_mixed_refine_eval/` | Ninety probability archives, per-case metrics, 104 primary and 12 secondary contrasts |
| `A/results/review_*refine*/`, `review_interaction/`, `raw/` | Earlier control states/predictions required to understand the matched comparisons |
| `A/cache/models/`, `grid/`, `truth*` | Retained teachers and synthetic truth inputs; no environment cache |
| `shared/data/` | Original unmodified ETTh1 CSV and Electricity archive |
| `A/protocols/` | Scientific experiment definitions and data-role choices |
| `tools/`, `shared/` | Current table/figure generators, plot style and licensed icon assets |
| `handoff.py`, `checksums.json`, `data-sources.json` | Portable entry point, file hashes and dataset provenance |

`review_mixed_refine` is a scientific experiment directory, not an editorial review folder. Literature PDFs, editorial `review/` and `reviews/`, audit reports/bundles, logs and historical review packets are excluded. The current root `review.md` is the only editorial review file. Bibliography and scientific protocols remain necessary inputs. Review text/scores are unchanged except that excluded owner-record links have been replaced by an archive note.

Historical metadata can contain original machine paths and hashes of excluded checks. They document earlier runs; the supported commands never use them to access the owner's machine. Legacy audit-orchestration scripts are not supported entry points here. In particular, do not run old `make all`, bypass a freeze/hash failure, or treat an excluded audit output as an essential input that must be obtained from the supervisor. The portable statistics command below directly reads the complete retained score arrays and preserves the original statistical procedure.

## Setup and supported commands

Use Python **3.12** and CPU execution. Direct requirements are in `requirements.txt`; the complete recorded environment is `A/requirements-lock.txt`. TeX Live must provide `pdflatex`, `bibtex`, `microtype`, `longtable`, Springer class dependencies, `standalone`, TikZ and Computer Modern. Matplotlib figure generation uses TeX. Package wheels and TeX itself are not bundled. macOS CPU is the original environment; validate Linux before scientific reruns. Windows, GPU determinism and integer inference kernels have not been validated.

Run from the directory containing this README:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python handoff.py verify
.venv/bin/python handoff.py data
.venv/bin/python handoff.py smoke
.venv/bin/python handoff.py statistics
.venv/bin/python handoff.py tables
.venv/bin/python handoff.py figures
.venv/bin/python handoff.py build
```

Run integrity verification before editing or regenerating files. The statistics command writes to `student-output/` without overwriting frozen results. It recomputes the **104 primary and 12 secondary contrasts**, confidence intervals, p-values and Holm decisions from all 90 stored per-origin fair/plugin score archives. It preserves the original 10,000 bootstrap replicates, seed 81231, seed/path resampling on synthetics and seed/moving-block resampling on real series (block length 48). It compares every resulting contrast with the saved output. This replays inference from stored scores; it does not regenerate all probability samples, retrain models, or repeat the excluded numerical audit.

The smoke command exercises each supported bit width on a synthetic layer, checks byte accounting, loads a retained selected CER state, runs finite forward predictions on a small synthetic input, and verifies its packed weight-blob hash. This is an inexpensive executable starting point, not an event-quality evaluation. `tables` and `figures` read the included evidence. `build` recreates the 12-page article and 8-page supplement. The editable overview can be rebuilt with `pdflatex fig1-overview.tex` from `P/manuscript/figures`; all required icon assets are included.

### Archive completeness and external requirements

| Workflow | Included inputs | External requirement | Offline after setup? | Fresh extracted ZIP verification |
|---|---|---|---|---|
| Read paper, supplement and review | PDFs, sources, review | Viewers | Yes | Included and checksummed |
| Build article and supplement | Complete active LaTeX closure, bibliography, generated assets and styles | Python stdlib and TeX Live | Yes | Both rebuilt; page counts and extracted text checked |
| Reproduce primary and secondary inference | Ninety stored score arrays and expected results | Python packages | Yes | All 116 contrasts and decisions compared successfully |
| Regenerate tables and all three figures | Probability arrays, selection records, scripts and assets | Python packages and TeX Live | Yes | Generators and overview compilation exercised |
| Load selected model / inspect packed weights | Retained states, allocations and blobs | PyTorch/NumPy CPU | Yes | Small forward/serialization example exercised |
| New CER efficacy study | Implementation, configurations, original datasets, teachers and controls | Compute resources; separately frozen fresh design | Yes for existing datasets | Full training not rerun for handoff |
| Independently confirm generalization | No new real cohort or new independent training history | New data/design and supervisor-approved budget | Depends on design | Outstanding E2-P1 task |
| Reproduce historical premise/numerical audits | Intentionally excluded | Outside this archive's declared scope | No | Not claimed |

All project data needed by the supported workflows is inside the package. No API key, server account, private repository or owner workstation access is required. Full retraining has a materially larger cost than saved-result replay; benchmark a single development case first. Preserve the snapshot and write new output directories/configurations for extensions. Do not silently substitute later software versions if pinned wheels are unavailable; record a compatible environment and validate its effects.

ETTh1 is the unmodified source CSV from [ETDataset](https://github.com/zhouhaoyi/ETDataset), Zhou et al., AAAI 2021, with [CC BY-ND 4.0 terms](https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/LICENSE). ElectricityLoadDiagrams20112014 is Artur Trindade's UCI dataset, DOI 10.24432/C58C86, [CC BY 4.0](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014). Dataset SHA-256 values, sources and byte sizes appear in `data-sources.json`; ETTh1 licence text is included. Synthetic inputs are generated by `data.py:SynthProcess`. Dataset and icon licences do not establish a code-release licence; that remains an author decision. Retain attribution, do not redistribute an adapted ETTh1 dataset as if its licence permitted derivatives, and use `torch.load(weights_only=True)` for retained model states.

## Revision plan mapped to review.md

For each task, provide the review ID, frozen design, data roles, code/config version, seeds, complete outcomes and the exact manuscript changes. The full acceptance checklist in `review.md` governs closure.

| Review IDs | Start here | Student deliverable |
|---|---|---|
| **E2-P1** | `config.py`, `model.py`, mixed-refinement protocol | Freeze architecture, allocations, search and calibration before generating fresh training/calibration/test histories; independent confirmation with all failures retained |
| **E2-P2** | `review_mixed_refine.py`, selected target records | Complete CER versus observed-only and teacher-only with equal target-search opportunity and refinement budget; report all datasets |
| **E2-P3** | `review_recal_refine.py`, `jointeval.py` | Matched fixed-map/refit-map experiment that isolates the mechanism, or retain explicitly noncausal wording |
| **E2-P4** | Event indicators in saved NPZs, event definitions in `jointeval.py` | Event prevalence, positive counts, threshold/type breakdown and uncertainty for rare events |
| **E2-P5** | `handoff.py:bootstrap`, sampling in evaluation code | Selection-stability Monte Carlo sensitivity and block-length sensitivity, with the frozen primary analysis unchanged |
| **E2-P6** | `alloc.py`, `quant.py`, related work | Baseline adaptation matrix, matched access/compute and justified AdaRound/BRECQ inclusion or exclusion |
| **E2-P7** | Packed blobs, map implementation and sampling | Total resident/transient memory accounting including maps, activations and samples, not only weights |
| **E2-P8** | Recorded development histories and cost fields | Offline search/refinement cost and event-quality/resource curve; device measurements only if claiming device benefits |
| **E2-P9** | This package, selected-state smoke and replay | Extend to an affordable complete new CER example with explicit calibration and target-selection roles |
| **E2-P10** | Low-rank head and Gaussian reconstruction objective | Sensitivity to factor representation if broad invariance/applicability is claimed, otherwise narrow scope |
| **E2-P11** | Title, declarations, bibliography, journal portal | Author-confirmed disclosure/licence statements, correct metadata and review-model confirmation |

First reproduce the packaged outputs and write a one-page explanation of why complete CER and mixture-only have different estimands and correction families. Next prepare a supervisor-reviewed design for E2-P1/P2 before new training. Then perform the budgeted experiments in new directories, report failures and sensitivity analyses, update the paper and provide a response table for every review item. Keep the 104 primary family, 12 secondary family and separate premise study distinct. Student ownership, compute budget and internal dates have not been assigned; agree them with the supervisor. Do not select new seeds or cohorts based on favorable test outcomes.

## Venue and author decisions

Target: Mobile Networks and Applications, [Trustworthy and Efficient Time-Series Intelligence at the Mobile Edge collection](https://link.springer.com/collections/jgdheeicda). On 12 December 2026 the official page listed **31 March 2027** as the submission deadline, without a cutoff timezone. Recheck it before scheduling submission. Article length is currently 12 pages, with a separate supplement. [MONET author instructions](https://link.springer.com/journal/11036/submission-guidelines) and the actual portal govern submission. A named title page is requested, but an explicit single-/double-blind policy was not established by the prior check; verify the portal before changing author visibility. Xuan-Bach Le is the sole current author. Confirm funding, acknowledgements, competing interests and code licence with him; do not invent them. Discuss student authorship based on actual contribution. No remote server continuation or credentials are required by the archive.
