"""Render every planned observed-event refinement comparison and failed arm."""
import json
from pathlib import Path
import pandas as pd
from review_observed_refine_eval import OUT,DEVELOP
s=json.loads((OUT/'summary.json').read_text());assert s['completed_evaluations']==90
c=pd.read_csv(OUT/'comparisons.csv');m=pd.read_csv(OUT/'metric_summary.csv');a=pd.read_csv(OUT/'mechanism_comparisons.csv')
names={'synth_gauss':'Synth-Gauss','synth_t4':'Synth-$t_4$','electricity':'Electricity','etth1':'ETTh1'}
labels={'ObsSelected@3':'Selected','ObsGeneric@3':'New generic','ObsTeacher@3':'New teacher','ObsEvent@3':'Observed event',
 'CalRefined@3':'Cal-selected','CalGeneric@3':'Cal-generic','CalFixed@3':'Cal-fixed','CalRefit@3':'Cal-refit',
 'Refined@3':'Prior selected','Generic@3':'Prior generic','Event@3':'Prior event'}
label=lambda x:labels.get(x,x.replace('@3',''))
pf=lambda p:'$<0.001$' if p<.001 else (f'{p:.4f}' if .045<=p<=.055 else f'{p:.3f}')
frozen=[json.loads(f.read_text()) for f in DEVELOP.glob('*_selection.json')]
count=sum(len(v['candidates']) for v in frozen)
tex=r'''\section{Observed-event proper-score refinement}\label{app:reviewobserved}
The preceding study separates calibration roles but still optimizes agreement with a possibly
miscalibrated teacher. We now change the event target while preserving the byte ceiling, original
allocations, architecture, four datasets and all five retained teacher-training seeds. This is
supervised proper-score refinement with quantized weights, using established Brier scoring
and minimum-score estimation~\cite{brier1950verification,gneiting2007strictly}.

Compare three matched arms: generic Gaussian reconstruction, reconstruction plus teacher-event
matching (TeacherEvent), and reconstruction plus observed-event risk (ObservedEvent). Both event
terms have weight ten. For the observed arm, let $y$ be the exact binary indicator of the gradient
example's target, and $p_1,p_2$ be soft-event probabilities from two independent 32-draw ensembles.
The training term is $(p_1-y)(p_2-y)$. Conditional on the maps, its expectation is the Brier score
of the smoothed predicted probability; smoothing still differs from the exact event indicator.
The teacher arm retains common variates inside each independent teacher/student difference.
Both event arms refit the student development map every 50 steps, with a fixed teacher map and
stop-gradient map fitting. All arms use 300 Adam steps at $10^{-4}$, batch 64, gradient clipping
at one and identical initialization. Separate minibatch and event generators retain matched
minibatch hashes and identical final event-generator states across the event arms.

Development-map, gradient and scoring origins use the same three chronologically separated
selection-split roles and forecast-horizon gaps as Supplementary Sect.~\ref{app:reviewrecalrefine}.
All arms now share the same observed-event checkpoint criterion. At steps
0/50/100/150/200/250/300, refit scoring maps and use exact event indicators with two independent
400-draw ensembles. Minimize independent-product Brier among candidates with validation MASE
no more than 2\% worse than development-calibrated FP32; preserve infeasible fallbacks.
Teacher discrepancy remains a diagnostic only. Thus the new objective is not given a different
selector from its generic and teacher controls. The generic and teacher training curves reproduce
the preceding study at every checkpoint; their selected checkpoints can change under the new score.

All 20 selections freeze before any final calibration or test construction. The final original-split
maps cannot change weight selection. Historical model, allocation, calibration and test reuse remains
explicit; the separation in this procedure does not undo earlier adaptive use of these data.
'''
tex+=f'All {count} packed candidates pass bit-exact decoded-forward checks; every target-role boundary and input/selection hash is verified.\n'
choices={arm:sum(v['selected']['arm']==arm for v in frozen) for arm in ['Generic','TeacherEvent','ObservedEvent']}
tex+=f"The frozen overall selector chooses generic reconstruction in {choices['Generic']}/20 cases, teacher matching in {choices['TeacherEvent']}/20 and observed-event training in {choices['ObservedEvent']}/20. These development choices are not test-success counts.\n"
tex+=r'''An exact enumeration of independent binomial sample means checks the product-score expectation
for ten probability/outcome pairs. This numerical check does not remove optimization or smoothing error.
All 90 previous seed--path cases are evaluated with 1,600 predictive draws and hash-verified historical
controls, observations and common random numbers. Serialized weight bytes exclude calibration maps,
sampling buffers and offline refinement state.

Primary comparisons retain 19 historical controls plus the new Generic and TeacherEvent arms:
84 comparisons jointly Holm-corrected. Secondary comparisons test ObservedEvent against each new
control over four datasets, separately Holm-corrected over eight. The same 10,000-draw crossed
seed/path and seed/48-origin moving-block bootstrap is used; unadjusted percentile intervals retain
fixed finite evaluation randomness. Fair-Brier superiority must agree with ordinary Brier in direction.
The original four-baseline synthetic-plus-real target and every failed prior result remain unchanged.
Table labels Cal-selected/generic/fixed/refit denote the preceding recalibration study; Prior
selected/generic/event denote its earlier weight-refinement study.
'''
for ds,title in names.items():
 rows=[]
 for r in c[c.dataset==ds].itertuples():rows.append(f'{label(r.baseline)} & {r.diff_fair*1e4:.2f} [{r.lo*1e4:.2f}, {r.hi*1e4:.2f}] & {pf(r.p_holm_84)} & {r.diff_plugin*1e4:.2f} \\\\')
 tex+=r'''\begin{table}[htbp]\centering\small
\caption{'''+title+r''': new selected refinement minus every comparator, Brier differences times $10^4$.
Negative favors the new selection; all 21 controls remain.}
\begin{tabular}{lrrr}\toprule
Control & Fair difference [95\% CI] & Holm $p$ & Ordinary difference\\\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule\end{tabular}\end{table}
'''
rows=[]
for r in a.itertuples():rows.append(f'{names[r.dataset]} & {label(r.baseline)} & {r.diff_fair*1e4:.2f} [{r.lo*1e4:.2f}, {r.hi*1e4:.2f}] & {pf(r.p_holm_8)} \\\\')
tex+=r'''\begin{table}[htbp]\centering\small
\caption{Mechanism ablations: Observed event minus each new control, fair Brier times $10^4$.
Both comparisons per dataset share the eight-test correction.}
\begin{tabular}{llrr}\toprule
Dataset & Control & Difference [95\% CI] & Holm $p$\\\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule\end{tabular}\end{table}
'''
rows=[]
for ds,title in names.items():
 for name in ['FP32','ObsSelected@3','ObsGeneric@3','ObsTeacher@3','ObsEvent@3']:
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
 vals=[sum(v['feasible_point_accuracy'] for v in z)]+[sum(v['arm_choices'][arm]['feasible'] for v in z) for arm in ['Generic','TeacherEvent','ObservedEvent']]
 rows.append(title+' & '+' & '.join(f'{n}/5' for n in vals)+r' \\')
tex+=r'''\begin{table}[htbp]\centering\small
\caption{Development-validation accuracy feasibility, before final calibration. All failures remain.}
\begin{tabular}{lrrrr}\toprule
Dataset & Selected & Generic & Teacher event & Observed event\\\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule\end{tabular}\end{table}
'''
tex+='\\FloatBarrier\n'
win=[names[k] for k,v in s['required_baselines_pass_by_dataset'].items() if v]
tex+='The required four-baseline comparison passes on '+(', '.join(win) if win else 'no dataset')+'.\n'
tex+=('The synthetic-plus-real comparison is supported on these reused tests, pending independent confirmation.' if s['original_goal_supported_in_followup'] else 'The synthetic-plus-real improvement criterion remains unmet under the planned primary correction.')+'\n'
required=['HAWQ-MSE@3','Fisher-NLL@3','TQS-PTQ@3','CovPres@3']
sixwin=[]
for ds in names:
 subset=c[(c.dataset==ds)&c.baseline.isin(required)]
 if ((subset.diff_fair<0)&(subset.diff_plugin<0)&(subset.p_holm_original_six<.05)).all():sixwin.append(names[ds])
tex+='For sensitivity, applying the original six-control correction separately within each dataset yields required-baseline passes on '+(', '.join(sixwin) if sixwin else 'no dataset')+'. This narrower family does not replace the 84-comparison primary analysis recorded before this follow-up, and does not revise the original JERA gate.\n'
for control in ['ObsGeneric@3','ObsTeacher@3']:
 win=[names[r.dataset] for r in a.itertuples() if r.baseline==control and r.success]
 tex+='Observed event improves over '+label(control)+' on '+(', '.join(win) if win else 'no dataset')+' after the secondary correction.\n'
(OUT.parents[2]/'manuscript/generated/review_observed_refine.tex').write_text(tex)
print('Rendered 84 primary comparisons, eight mechanism comparisons and all feasibility/quality rows')
