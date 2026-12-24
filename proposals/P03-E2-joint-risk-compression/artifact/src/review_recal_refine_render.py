"""Render every planned recalibration-refinement comparison and failed arm."""
import json
from pathlib import Path
import pandas as pd
from review_recal_refine_eval import OUT,DEVELOP
s=json.loads((OUT/'summary.json').read_text());assert s['completed_evaluations']==90
c=pd.read_csv(OUT/'comparisons.csv');m=pd.read_csv(OUT/'metric_summary.csv');a=pd.read_csv(OUT/'mechanism_comparisons.csv')
names={'synth_gauss':'Synth-Gauss','synth_t4':'Synth-$t_4$','electricity':'Electricity','etth1':'ETTh1'}
labels={'CalRefined@3':'Selected','CalGeneric@3':'New generic','CalFixed@3':'Fixed event','CalRefit@3':'Refitted event',
 'Refined@3':'Prior selected','Generic@3':'Prior generic','Event@3':'Prior event'}
label=lambda x:labels.get(x,x.replace('@3',''))
pf=lambda p:'$<0.001$' if p<.001 else (f'{p:.4f}' if .045<=p<=.055 else f'{p:.3f}')
frozen=[json.loads(f.read_text()) for f in DEVELOP.glob('*_selection.json')]
count=sum(len(v['candidates']) for v in frozen)
tex=r'''\section{Separating development recalibration from final calibration}\label{app:reviewrecalrefine}
The preceding refinement holds the student map fixed as weights change and selects checkpoints
using Gaussian reconstruction. This follow-up tests both mismatches without changing the original
byte ceiling, datasets, retained training seeds or required controls. Neither uncertainty-aware
quantization nor teacher distillation is novel by itself: BayesQ, for example, combines posterior-loss
quantization with optional predictive distillation~\cite{lamaakal2025bayesq}. Here the specific question
is preservation of the original joint-event probabilities after marginal recalibration.

For each of the original four allocation starts, deduplicated, compare Gaussian reconstruction
(Generic), reconstruction plus the previous weight-ten event objective with an initial fixed
development map (FixedEvent), and that objective with the student map refitted every 50 steps
(RefitEvent). The teacher map stays fixed; refitting is a stop-gradient operation. All arms use the
same initialization, minibatches, 300 Adam steps at $10^{-4}$, batch 64, clipping at one and actual
packed-code forward computation. The two event arms share event draws independently of minibatch
randomness and are checked to match exactly through their first 50-step checkpoint.

The first selection quarter supplies at most 512 development-map origins, the second quarter at
most 1,024 gradient origins and the last half at most 256 scoring origins. A full forecast-horizon
gap precedes each boundary; independent target-index checks establish disjoint roles. At steps
0/50/100/150/200/250/300, refit a scoring map on the development-map origins for every arm. Rank
checkpoints and allocations by exact-indicator teacher-event discrepancy, estimated by two
independent 400-draw ensembles with common variates within each teacher/student difference.
Prefer MASE no more than 2\% worse than the development-calibrated teacher; infeasible fallbacks
remain flagged. Thus all arms receive the same event-based selection criterion.

The development command constructs no original-calibration or test-role windows. Historical inputs
remain available, and prior allocation/model choices already used development information.
After all 20 weight selections freeze, fit final maps on the original calibration split without
changing any selection. That split was used by previous studies, so it is not untouched overall.
This separation applies to the present procedure; it cannot undo earlier adaptive use of the data.
'''
tex+=f'All {count} packed candidates pass independent serialization and bit-exact decoded-forward checks.\n'
tex+=r'''Evaluation retains the preceding 90 seed--path cases and all original test origins, with 1,600
predictive draws. Hash-verified historical probabilities retain identical outcomes and random numbers.
All 20 selections, prior training checkpoints and byte ceilings are verified before evaluation.
This is exploratory reuse, not independent real-stream confirmation. Calibration state, sampling
buffers and offline optimization remain additional costs beyond serialized weights.

Primary tests compare Selected with 15 historical controls plus new Generic and FixedEvent: 68
comparisons, jointly Holm-corrected. Secondary tests compare RefitEvent with Generic and FixedEvent
over four datasets, separately Holm-corrected over eight. The 10,000-draw bootstrap resamples
training seeds and complete synthetic paths, or training seeds and 48-origin real moving blocks.
Intervals are unadjusted; finite evaluation randomness is fixed. Fair-Brier superiority must agree
with ordinary Brier in direction. Original gates and every prior failed trial remain unchanged.
'''
for ds,title in names.items():
 rows=[]
 for r in c[c.dataset==ds].itertuples():rows.append(f'{label(r.baseline)} & {r.diff_fair*1e4:.2f} [{r.lo*1e4:.2f}, {r.hi*1e4:.2f}] & {pf(r.p_holm_68)} & {r.diff_plugin*1e4:.2f} \\\\')
 tex+=r'''\begin{table}[htbp]\centering\small
\caption{'''+title+r''': new selected refinement minus every comparator, Brier differences times $10^4$.
Negative favors the new selection; all 17 controls remain.}
\begin{tabular}{lrrr}\toprule
Control & Fair difference [95\% CI] & Holm $p$ & Ordinary difference\\\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule\end{tabular}\end{table}
'''
rows=[]
for r in a.itertuples():rows.append(f'{names[r.dataset]} & {label(r.baseline)} & {r.diff_fair*1e4:.2f} [{r.lo*1e4:.2f}, {r.hi*1e4:.2f}] & {pf(r.p_holm_8)} \\\\')
tex+=r'''\begin{table}[htbp]\centering\small
\caption{Mechanism ablations: Refitted event minus each new control, fair Brier times $10^4$.
Both comparisons per dataset share the eight-test correction.}
\begin{tabular}{llrr}\toprule
Dataset & Control & Difference [95\% CI] & Holm $p$\\\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule\end{tabular}\end{table}
'''
rows=[]
for ds,title in names.items():
 for name in ['FP32','CalRefined@3','CalGeneric@3','CalFixed@3','CalRefit@3']:
  r=m[(m.dataset==ds)&(m.config==name)].iloc[0]
  rows.append(f'{title} & {label(name)} & {r.mase:.4f} & {r.coverage_deviation:.4f} & {r.bytes:.0f} \\\\')
tex+=r'''\begin{table}[htbp]\centering\small
\caption{Point accuracy and marginal coverage deviation after final calibration; actual weight bytes.
The final map cannot alter the frozen weight choice.}
\begin{tabular}{llrrr}\toprule
Dataset & Arm & MASE & Coverage deviation & Bytes\\\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule\end{tabular}\end{table}
'''
rows=[]
for ds,title in names.items():
 z=[v for v in frozen if v['dataset']==ds]
 vals=[sum(v['feasible_point_accuracy'] for v in z)]+[sum(v['arm_choices'][arm]['feasible'] for v in z) for arm in ['Generic','FixedEvent','RefitEvent']]
 rows.append(title+' & '+' & '.join(f'{n}/5' for n in vals)+r' \\')
tex+=r'''\begin{table}[htbp]\centering\small
\caption{Development-validation accuracy feasibility, before final calibration. All failures remain.}
\begin{tabular}{lrrrr}\toprule
Dataset & Selected & Generic & Fixed event & Refitted event\\\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule\end{tabular}\end{table}
'''
win=[names[k] for k,v in s['required_baselines_pass_by_dataset'].items() if v]
tex+='The required four-baseline comparison passes on '+(', '.join(win) if win else 'no dataset')+'.\n'
tex+=('The synthetic-plus-real comparison is supported on these reused tests, pending independent confirmation.' if s['original_goal_supported_in_followup'] else 'The original synthetic-plus-real improvement criterion remains unmet.')+'\n'
for control in ['CalGeneric@3','CalFixed@3']:
 win=[names[r.dataset] for r in a.itertuples() if r.baseline==control and r.success]
 tex+='Refitted event improves over '+label(control)+' on '+(', '.join(win) if win else 'no dataset')+' after the secondary correction.\n'
diag=pd.read_csv(DEVELOP/'validation_diagnostic_summary.csv');assert len(diag)==20
neg=int((diag.teacher_discrepancy_vs_observed_brier_spearman<0).sum())
tex+=f'\nA post-selection validation diagnosis finds negative Spearman association between candidate teacher discrepancy and observed-event fair Brier in {neg}/20 dataset--seed cases. '
tex+='Both scores use the same development maps, scoring origins and recorded ensembles. Agreement with the teacher is therefore not an interchangeable objective with observed-event accuracy on these samples. This descriptive diagnosis changes no frozen choice, supplies no new confirmatory test and does not establish that a supervised alternative will generalize.\n'
tex+=r'''For teacher probability $p$, compressed probability $q$ and binary outcome $y$, the elementary identity
\[
 (q-y)^2-(p-y)^2=(q-p)^2+2(q-p)(p-y)
\]
shows the distinction: probability matching controls the first term, while correlation with the
teacher's residual determines the second. This is an explanation of objective mismatch, not a new
scoring rule or a guarantee that direct observed-event training improves held-out risk.
'''
(OUT.parents[2]/'manuscript/generated/review_recal_refine.tex').write_text(tex)
print('Rendered 68 primary comparisons, eight mechanism comparisons and all feasibility/quality rows')
