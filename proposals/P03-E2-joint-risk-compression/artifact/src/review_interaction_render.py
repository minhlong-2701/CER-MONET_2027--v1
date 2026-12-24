"""Render the complete interaction-aware follow-up, including every comparator."""
from pathlib import Path
import json
import pandas as pd
from config import RESULTS

out=Path(RESULTS)/'review_interaction'
summary=json.loads((out/'summary.json').read_text());assert summary['completed_evaluations']==90
df=pd.read_csv(out/'comparisons.csv');metrics=pd.read_csv(out/'metric_summary.csv')
names={'synth_gauss':'Synth-Gauss','synth_t4':'Synth-$t_4$','electricity':'Electricity','etth1':'ETTh1'}
pf=lambda p:'$<0.001$' if p<.001 else f'{p:.3f}'
tex=r'''\section{Whole-configuration allocation after review}\label{app:reviewinteraction}
The additive probe's interaction failure motivates searching whole configurations at the unchanged
INT3 byte ceiling. The first chronological half of the selection split supplies 128 search origins;
the second supplies 256 reranking origins. The objective is squared event-probability disagreement
with recalibrated FP32, estimated by the cross-product of two independently sampled differences.
Common random numbers pair each candidate with its teacher within each ensemble. The independent
product avoids the positive squared-estimation-noise bias in expectation, but is noisy and can be negative.

Search starts from existing three-bit allocations and exact-byte DP alternatives, considers single-tier
changes and paired tier exchanges for four iterations, and reranks a shortlist on the separate selection
half. Search uses 256 predictive samples per ensemble; reranking uses 800. Validation MASE must be within
2\% of FP32; infeasibility flags are retained. Quantization tiers, packing, calibration and the byte ceiling
are unchanged. Every chosen configuration and checksum precedes this experiment's test construction.
The method is an exploratory whole-configuration refinement, not a new claim that teacher distillation
or configuration search is novel by itself.

Evaluation uses all five training seeds and eight new paths per synthetic process, plus both reused real
test streams, all original test origins, 1,600 predictive samples and a development-independent evaluation
random seed. Ordinary and fair Brier scores are both retained; fair Brier subtracts
$\hat p(1-\hat p)/(S-1)$ from squared probability error. Every compressed model receives its own
calibration fit on the original calibration split. Fresh paths do not provide new training realizations,
and the real streams remain exploratory. The finite evaluation ensemble is fixed in the inferential analysis.

Synthetic intervals resample training seeds and independent paths as crossed factors. Real intervals use
paired seed resampling and 48-origin moving blocks. There are 10,000 bootstrap replicates, unadjusted
percentile intervals and one-sided centered-bootstrap tests with Holm correction over all 44
dataset--baseline comparisons. The original six-comparator corrections are retained separately in the
CSV and do not replace this family. A favorable difference and corrected significance must also agree
with ordinary Brier in direction.
'''
for ds in names:
    g=df[df.dataset==ds];body=[]
    for r in g.itertuples():
        label=r.baseline.replace('@3','').replace('_',r'\_')
        body.append(f'{label} & {r.diff_fair*1e4:.2f} [{r.lo*1e4:.2f}, {r.hi*1e4:.2f}] & {pf(r.p_holm_44)} & {r.diff_plugin*1e4:.2f} \\\\')
    tex+=r'''\begin{table}[htbp]\centering\small
\caption{'''+names[ds]+r''': interaction-aware allocator minus each baseline, Brier differences
times $10^4$. Negative means better. All eleven compressed comparators are retained.}
\begin{tabular}{lrrr}\toprule
Baseline & Fair difference [95\% CI] & Holm $p$ & Ordinary difference\\\midrule
'''+ '\n'.join(body)+r'''
\bottomrule\end{tabular}\end{table}
'''
body=[]
for ds in names:
    for config in ['FP32','U3','Interaction@3']:
        r=metrics[(metrics.dataset==ds)&(metrics.config==config)].iloc[0]
        body.append(f'{names[ds]} & {config.replace("@3","")} & {r.mase:.4f} & {r.coverage_deviation:.4f} & {r.bytes:.0f} \\\\')
tex+=r'''\begin{table}[htbp]\centering\small
\caption{Point accuracy, mean absolute marginal-coverage deviation and serialized weight bytes.
Calibration state and sampling buffers remain additional memory.}
\begin{tabular}{llrrr}\toprule
Dataset & Configuration & MASE & Coverage deviation & Bytes\\\midrule
'''+ '\n'.join(body)+r'''
\bottomrule\end{tabular}\end{table}
'''
passes=summary['required_baselines_pass_by_dataset']
tex+='The required four-baseline criterion passes on '+', '.join(names[k] for k,v in passes.items() if v)+'.\n' if any(passes.values()) else 'No dataset passes the required four-baseline criterion.\n'
tex+=('The follow-up supports the original synthetic-plus-real comparison criterion, with reused-real and fixed-training limitations.' if summary['original_goal_supported_in_followup'] else 'The follow-up does not meet the original requirement of a corrected advantage over all four required baselines on at least one synthetic and one real stream.')+'\n'
tex+='The original JERA gate and all failed development/evaluation attempts remain unchanged.\n'
validation=pd.DataFrame(summary['validation_point_accuracy'])
tex+='Validation point-accuracy feasibility (within 2\\% of FP32) holds for '+', '.join(
    f'{int(g.feasible.sum())}/5 seeds on {names[ds]}' for ds,g in validation.groupby('dataset'))+'.\n'
tex+='Infeasible fallbacks are shown for diagnosis and are not certified as accuracy-constrained allocations.\n'
(out.parents[2]/'manuscript/generated/review_interaction.tex').write_text(tex)
print('Rendered 44 comparisons and 12 quality/storage rows')
