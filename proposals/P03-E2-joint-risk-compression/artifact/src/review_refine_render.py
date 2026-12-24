"""Render all refinement comparisons and objective ablations without selecting favorable tests."""
from pathlib import Path
import json
import pandas as pd
from review_refine_eval import OUT,DEVELOP
s=json.loads((OUT/'summary.json').read_text());assert s['completed_evaluations']==90
c=pd.read_csv(OUT/'comparisons.csv');m=pd.read_csv(OUT/'metric_summary.csv');a=pd.read_csv(OUT/'event_vs_generic.csv')
names={'synth_gauss':'Synth-Gauss','synth_t4':'Synth-$t_4$','electricity':'Electricity','etth1':'ETTh1'}
pf=lambda p:'$<0.001$' if p<.001 else f'{p:.3f}'
tex=r'''\section{Weight refinement at the unchanged byte ceiling}\label{app:reviewrefine}
The allocation-only attempt's accuracy failures motivate changing quantized weights within the same
architecture and byte ceiling. This uses established reconstruction and rounding ideas
\cite{nagel2020adaround,li2021brecq}; weight refinement itself is not claimed as a new method.
Start from U3, HAWQ-MSE, JERA-T and the interaction allocator, deduplicating identical allocations.
For each, compare generic Gaussian reconstruction with the same loss plus an event term of weight ten.
The reconstruction loss couples teacher and student means, low-rank factors and square-root diagonal
scales, normalized by teacher marginal variance. It is not an exact KL or Wasserstein distance.
The event term uses smoothed original event indicators and a cross-product of two independently
sampled teacher--student probability differences (32 samples each), with common random numbers within
each difference. Student recalibration is fixed during training and refitted before final evaluation.

The first selection half supplies up to 1,024 spaced training origins. Both objectives receive the same
minibatches, 300 Adam steps at $10^{-4}$, batch size 64 and gradient clipping at one. Quantization uses
straight-through gradients, with exact symmetric packed codes and FP16 scales, biases and anchors in
the forward computation. Checkpoints every 50 steps, including zero, are selected by Gaussian
reconstruction on 256 later selection origins. Final candidates are ranked by independent-product
teacher event error (400 samples per ensemble), constrained to validation MASE within 2\% of FP32.
The calibration split fits the teacher and initial student maps used during training, and fits each
refined candidate's map before selection scoring. Thus calibration information indirectly enters weight
development; it is not an untouched calibration audit. Gradient examples and selection-score targets
come from the two selection halves; test examples remain excluded. The initial development implementation
consumed minibatch randomness differently for the two objectives; it was retained, then corrected by
separating minibatch and event generators before this complete study and before refinement testing.

All 20 dataset--seed selections are validation-feasible, including Electricity's five seeds. Generic
reconstruction supplies 16 of the 20 selected candidates. Every candidate's deployment blob is saved;
138 packed candidates independently reproduce the corresponding quantized forward computation exactly.
The differentiable recalibration map is checked against the NumPy implementation, including tails;
its maximum observed absolute difference is $4.0\times10^{-5}$ and gradients are finite and monotone.
Latent training weights are not included in deployment storage. Offline refinement cost is additional.

Evaluation executes the packed blobs on the preceding eight synthetic paths per process and two real
streams, five training seeds, all original test origins and 1,600 predictive samples. These paths are
now reused: this is diagnostic follow-up, not independent confirmation. Hash-verified prior baseline
probabilities supply identical origins, observations and common random numbers. Each compressed model
gets its own original-split calibration. The selected refinement, best feasible generic candidate and
best feasible event candidate are all evaluated; subgroup infeasibility remains flagged. On Electricity, generic and event-only groups have feasible
candidates for four and three of five seeds, respectively; each other dataset has five for both.
Their infeasible fallbacks are diagnostic, not accuracy-certified controls.

There are 10,000 paired bootstrap replicates: crossed training-seed/path resampling for synthetic data
and seed/48-origin moving-block resampling for real data. Primary one-sided centered-bootstrap tests
use Holm over all 52 selected-refinement comparisons (13 baselines by four datasets). Secondary
event-versus-generic tests use a separate four-comparison correction. Percentile intervals are
unadjusted, finite evaluation randomness is fixed, and favorable fair-Brier differences must agree
with ordinary Brier in direction. The original gates and all prior failures remain separate.
'''
for ds,label in names.items():
    body=[]
    for r in c[c.dataset==ds].itertuples():
        body.append(f'{r.baseline.replace("@3","")} & {r.diff_fair*1e4:.2f} [{r.lo*1e4:.2f}, {r.hi*1e4:.2f}] & {pf(r.p_holm_52)} & {r.diff_plugin*1e4:.2f} \\\\')
    tex+=r'''\begin{table}[htbp]\centering\small
\caption{'''+label+r''': selected refinement minus each comparator, Brier differences times $10^4$.
Negative favors refinement; all 13 comparators are retained.}
\begin{tabular}{lrrr}\toprule
Baseline & Fair difference [95\% CI] & Holm $p$ & Ordinary difference\\\midrule
'''+ '\n'.join(body)+r'''
\bottomrule\end{tabular}\end{table}
'''
body=[]
for r in a.itertuples():
    body.append(f'{names[r.dataset]} & {r.diff_fair*1e4:.2f} [{r.lo*1e4:.2f}, {r.hi*1e4:.2f}] & {pf(r.p_holm_4)} \\\\')
tex+=r'''\begin{table}[htbp]\centering\small
\caption{Secondary ablation: event-aware minus generic refinement, fair Brier times $10^4$.}
\begin{tabular}{lrr}\toprule
Dataset & Difference [95\% CI] & Holm $p$\\\midrule
'''+ '\n'.join(body)+r'''
\bottomrule\end{tabular}\end{table}
'''
body=[]
for ds,label in names.items():
    for config in ['FP32','Refined@3','Generic@3','Event@3']:
        r=m[(m.dataset==ds)&(m.config==config)].iloc[0]
        body.append(f'{label} & {config.replace("@3","")} & {r.mase:.4f} & {r.coverage_deviation:.4f} & {r.bytes:.0f} \\\\')
tex+=r'''\begin{table}[htbp]\centering\small
\caption{Refinement point accuracy, marginal coverage deviation and actual serialized weight bytes.
Calibration state and sampling buffers remain additional memory.}
\begin{tabular}{llrrr}\toprule
Dataset & Configuration & MASE & Coverage deviation & Bytes\\\midrule
'''+ '\n'.join(body)+r'''
\bottomrule\end{tabular}\end{table}
'''
passed=s['required_baselines_pass_by_dataset'];win=[names[k] for k,v in passed.items() if v]
tex+='The required four-baseline criterion passes on '+(', '.join(win) if win else 'no dataset')+'.\n'
tex+=('The synthetic-plus-real comparison criterion is supported on these reused benchmarks, pending independent confirmation.' if s['original_goal_supported_in_followup'] else 'The original synthetic-plus-real comparison criterion remains unmet.')+'\n'
win=[names[r.dataset] for r in a.itertuples() if r.success]
tex+='The secondary event objective beats matched generic reconstruction on '+(', '.join(win) if win else 'no dataset')+' after its separate correction.\n'
tex+='Benefits of the selected refinement therefore cannot automatically be attributed to the event-specific objective.\n'
(OUT.parents[2]/'manuscript/generated/review_refine.tex').write_text(tex)
print('Rendered 52 primary comparisons, four ablations and 16 quality/storage rows')
