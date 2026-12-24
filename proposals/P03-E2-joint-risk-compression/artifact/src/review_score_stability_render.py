"""Render the development-only numerical diagnosis without a success test."""
import json
import pandas as pd
from review_score_stability import OUT

s=json.loads((OUT/'summary.json').read_text())
r=pd.read_csv(OUT/'ranking_summary.csv');a=pd.read_csv(OUT/'arm_summary.csv')
names={'synth_gauss':'Synth-Gauss','synth_t4':'Synth-$t_4$','electricity':'Electricity','etth1':'ETTh1'}
maps={'development':'Dev.','final_calibration':'Final'}
tex=r'''\section{Development-score stability and map transfer}\label{app:reviewstability}
The observed-event study yields a corrected ETTh1 gain but fails the combined primary criterion.
Before changing another objective, we audit numerical selection stability and the effect of
using the final calibration map. This is a diagnosis on fixed development-validation targets;
no frozen choice, test prediction, comparison family or original gate changes.

All 207 exported candidates and 20 FP32 teachers are retained. These candidates are the stored
best checkpoint per allocation/arm, not every intermediate training checkpoint. Every original
two-400-draw independent-product score and MASE is reproduced before the audit. Three independent
Monte Carlo streams provide nested iid ensembles of 400/1,600/6,400 draws, with common variates
across models and maps. Exact original event indicators and every frozen validation origin are used.
Ordinary and finite-ensemble-corrected fair Brier are archived. Fair Brier and the old product
selector target the same latent-probability score but are different finite-sample estimators.
Their discrepancy is not automatically a model improvement. The joint-only sampler agrees
bit for bit with the prior audited nested sampler on actual examples and both map sources.

For map transfer, fit maps either on the original development-map role or on the original
final-calibration split, and score the same validation targets. The second operation is explicitly
post-selection diagnosis; historical calibration exposure is not undone. No test windows or scores
are read. Diagnostic rankings retain the original feasibility mask, while map-specific MASE
feasibility relative to FP32 is reported separately. This re-ranking never changes a deployment choice.
'''
tex+=f"At 6,400 draws, the mean-score diagnostic winner matches the frozen packed choice in {s['development_frozen_choices_agree_at_6400']}/20 cases with development maps and {s['final_map_frozen_choices_agree_at_6400']}/20 with final-calibration maps.\n"
tex+=f"Map transfer changes the sign of {s['map_transfer_contrast_sign_flips']}/{s['map_transfer_contrasts']} frozen event-versus-control validation contrasts.\n"
lines=[]
for row in r[r.samples==6400].itertuples():
    lines.append(f"{names[row.dataset]} & {maps[row.map]} & {row.frozen_agrees}/5 & {row.unstable_mc_cells}/5 & {row.max_score_gap*1e4:.2f} & {row.frozen_map_accuracy_feasible}/5 "+r'\\')
tex+=r'''\begin{table}[htbp]\centering\small
\caption{Development diagnosis at 6,400 draws. Agreement uses the mean of three streams and
packed-byte identity. Unstable means the three streams choose different packed candidates.
Gap is frozen score minus the diagnostic minimum, times $10^4$; no scientific significance test.}
\begin{tabular}{llrrrr}\toprule
Dataset & Map source & Agreement & Unstable & Max gap & MASE feasible\\\midrule
'''+ '\n'.join(lines)+r'''
\bottomrule\end{tabular}\end{table}
'''
lines=[]
for row in a[a.samples==6400].itertuples():
    control='Generic' if row.control=='Generic' else 'Teacher'
    lines.append(f"{names[row.dataset]} & {maps[row.map]} & {control} & {row.mean_difference*1e4:.2f} & {row.seeds_better}/5 & {row.all_mc_negative_cells}/5 & {row.max_mc_sd*1e4:.2f} "+r'\\')
tex+=r'''\begin{table}[htbp]\centering\small
\caption{Frozen ObservedEvent minus each frozen matched control on validation, at 6,400 draws.
Differences and Monte Carlo standard deviations are times $10^4$; SD is the maximum over five
training seeds. Favorable counts are descriptive, conditional on these targets; three random
streams are not three independent datasets. Dev./Final denote development/final-calibration maps.}
\begin{tabular}{lllrrrr}\toprule
Dataset & Map & Control & Mean diff. & Favorable & All MC better & Max SD\\\midrule
'''+ '\n'.join(lines)+r'''
\bottomrule\end{tabular}\end{table}
\FloatBarrier
The complete 400/1,600/6,400 results, origin-level probabilities, map-specific MASE,
input/source hashes and all adverse cases remain in the artifact. Numerical stability cannot
prove generalization, remove selection bias from historically reused data or establish a new
combined synthetic-plus-real success. A later method requires a separate development protocol
and a frozen evaluation; this diagnosis cannot justify choosing methods by reused test results.
'''
(OUT.parents[2]/'manuscript/generated/review_score_stability.tex').write_text(tex)
print('Rendered complete stability/map-transfer diagnosis with full-budget tables')
