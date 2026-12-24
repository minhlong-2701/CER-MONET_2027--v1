"""Render the complete frozen blend study, including every failed comparison."""
from pathlib import Path
import json
import pandas as pd
from review_mixed_refine_eval import OUT,DEVELOP

def render():
    s=json.loads((OUT/'summary.json').read_text());assert s['completed_evaluations']==90 and s['comparisons']==104 and s['secondary_comparisons']==12
    checks=json.loads((DEVELOP/'independent_checks.json').read_text())
    c=pd.read_csv(OUT/'comparisons.csv');a=pd.read_csv(OUT/'mechanism_comparisons.csv');metrics=pd.read_csv(OUT/'metric_summary.csv')
    frozen=[json.loads(p.read_text()) for p in sorted(DEVELOP.glob('*_selection.json'))];assert len(frozen)==20
    names={'synth_gauss':'Synth-Gauss','synth_t4':r'Synth-$t_4$','electricity':'Electricity','etth1':'ETTh1'}
    labels={'BlendSelected@3':'Overall choice','BlendOnly@3':'Mixture choice','BlendGeneric@3':'Generic','BlendTeacher@3':'Teacher only','BlendObserved@3':'Observed only','Blend25@3':r'$\alpha=.25$','Blend50@3':r'$\alpha=.50$','Blend75@3':r'$\alpha=.75$',
        'ObsSelected@3':'Prior observed choice','ObsGeneric@3':'Prior obs. generic','ObsTeacher@3':'Prior obs. teacher','ObsEvent@3':'Prior observed arm','CalRefined@3':'Prior cal. choice','CalGeneric@3':'Prior cal. generic','CalFixed@3':'Prior cal. fixed','CalRefit@3':'Prior cal. refit','Refined@3':'Prior refinement','Generic@3':'Prior generic','Event@3':'Prior event'}
    label=lambda x:labels.get(x,x.replace('@3',''))
    pvalue=lambda p:('$<0.001$' if p<.001 else f'{p:.4f}' if .045<=p<=.055 else f'{p:.3f}')
    text=r'''\section{Blended event targets}\label{app:reviewmixed}
The development-score diagnosis motivates testing intermediate targets between teacher matching
and observed-event training. Soft/observed target mixtures and their bias--variance tradeoff
are established distillation ideas~\cite{hinton2015distilling,menon2021distillation,zhou2021softlabels}.
We test this approach within the existing recalibrated joint-event quantization pipeline;
the blend itself is not a novelty claim or a replication of those classification methods.

Retain the preceding four datasets, five training seeds, allocations, architecture, byte ceiling,
three development roles, horizon gaps and optimization settings. For $\alpha\in\{.25,.50,.75\}$,
train on $d_1d_2$, where $d_j=q_j-[(1-\alpha)t_j+\alpha y]$, $q_j,t_j$ are student/teacher
soft-event probabilities with common variates, and $y$ is the exact observed indicator.
The two ensembles are independent, with 32 draws each. Teacher values are stop-gradient.
The conditional expectation is $(\bar q-[(1-\alpha)\bar t+\alpha y])^2$; its student gradient
equals the corresponding weighted teacher/observed loss gradient. Intermediate weights
introduce teacher bias and are not an unbiased observed-outcome Brier objective. Event
smoothing and map-fitting limitations remain. Only one packed student is deployed.

Generic, teacher-only and observed-only arms are rerun, with exact archived training-curve
and selected-blob replay required. All six arms use 300 Adam steps, learning rate $10^{-4}$,
batch 64, clipping at one, matched minibatches and event RNGs. Student event maps refit every
50 steps; teacher maps stay fixed. Each arm, the overall choice and the mixture-only choice
use the same seven-checkpoint observed-event Brier selector with the unchanged 2\% MASE
guard. The mixture family has three weights versus one per endpoint, so its search budget
is larger. Infeasible fallbacks and all candidates remain in the artifact.

Fifty exact expectation checks include correlated teacher/student draws within each ensemble;
fifty independent gradient checks verify the weighted-loss identity and endpoint arithmetic.
All twenty selections and independent representation/role/source checks freeze before final
calibration or test construction. Historical data reuse is not undone by this separation.
'''
    text+=f'All {checks["packed_candidates"]} candidate blobs pass bit-exact decoded-forward checks. '
    choices={arm:sum(x['selected']['arm']==arm for x in frozen) for arm in ['Generic','TeacherEvent','ObservedEvent','Mix25','Mix50','Mix75']}
    text+='Overall development choices are '+', '.join(f'{arm}: {n}/20' for arm,n in choices.items())+'. These are selection counts, not test successes.\n'
    text+=r'''
Evaluate all 90 retained cases with the preceding 1,600-draw streams, final calibration and
all historical controls. New endpoint test arrays must reproduce their archived counterparts
exactly. Primary comparisons retain 23 historical controls plus the three rerun controls:
104 jointly Holm-corrected tests. Mixture-only selection versus each rerun control has a
separate 12-test correction. All fixed-weight metrics are descriptive. The unchanged
10,000-draw crossed seed/path and seed/48-origin bootstrap gives conditional percentile
intervals; superiority requires ordinary and fair Brier agreement in direction. No successes
from different studies or smaller correction families establish the original objective.
'''
    for ds,title in names.items():
        text+=r'\begin{table}[htbp]\centering\small'+'\n'+r'\caption{'+title+r': overall blend-study choice minus every control; Brier differences $\times10^4$, with the 104-test correction.}'+'\n'
        text+=r'\begin{tabular}{lrrr}\toprule Control & Fair [95\% CI] & Holm $p$ & Ordinary\\\midrule'+'\n'
        for r in c[c.dataset==ds].itertuples():
            text+=f'{label(r.baseline)} & {r.diff_fair*1e4:.2f} [{r.lo*1e4:.2f}, {r.hi*1e4:.2f}] & {pvalue(r.p_holm_104)} & {r.diff_plugin*1e4:.2f} '+r'\\'+'\n'
        text+=r'\bottomrule\end{tabular}\end{table}'+'\n'
    text+=r'''\begin{table}[htbp]\centering\small
\caption{Mixture-only choice minus each endpoint/control: fair Brier differences $\times10^4$ and the separate 12-test correction.}
\begin{tabular}{llrr}\toprule Dataset & Control & Difference [95\% CI] & Holm $p$\\\midrule
'''
    for r in a.itertuples():text+=f'{names[r.dataset]} & {label(r.baseline)} & {r.diff_fair*1e4:.2f} [{r.lo*1e4:.2f}, {r.hi*1e4:.2f}] & {pvalue(r.p_holm_12)} '+r'\\'+'\n'
    text+=r'\bottomrule\end{tabular}\end{table}'+'\n'
    for group in [['synth_gauss','synth_t4'],['electricity','etth1']]:
        text+=r'''\begin{table}[htbp]\centering\small
\caption{All blend arms after final calibration: mean fair Brier, MASE, marginal coverage deviation and serialized weight bytes.}
\begin{tabular}{llrrrr}\toprule Dataset & Arm & Fair Brier & MASE & Cov. dev. & Bytes\\\midrule
'''
        for ds in group:
            for name in ['FP32','BlendSelected@3','BlendOnly@3','BlendGeneric@3','BlendTeacher@3','BlendObserved@3','Blend25@3','Blend50@3','Blend75@3']:
                r=metrics[(metrics.dataset==ds)&(metrics.config==name)].iloc[0]
                text+=f'{names[ds]} & {label(name)} & {r.fair:.5f} & {r.mase:.4f} & {r.coverage_deviation:.4f} & {r.bytes:.0f} '+r'\\'+'\n'
        text+=r'\bottomrule\end{tabular}\end{table}'+'\n'
    text+=r'''\begin{table}[htbp]\centering\small
\caption{Development-MASE feasibility: frozen choices with at most 2\% degradation, out of five seeds per dataset.}
\begin{tabular}{lrrrrrrrr}\toprule
Dataset & All & Mix & Gen. & Teach. & Obs. & .25 & .50 & .75\\\midrule
'''
    for ds,title in names.items():
        g=[x for x in frozen if x['dataset']==ds]
        values=[sum(x['feasible_point_accuracy'] for x in g),sum(x['mixed_choice']['feasible'] for x in g)]+[sum(x['arm_choices'][arm]['feasible'] for x in g) for arm in ['Generic','TeacherEvent','ObservedEvent','Mix25','Mix50','Mix75']]
        text+=title+' & '+' & '.join(str(x) for x in values)+r'\\'+'\n'
    text+=r'\bottomrule\end{tabular}\end{table}\FloatBarrier'+'\n'
    wins=[names[k] for k,v in s['required_baselines_pass_by_dataset'].items() if v]
    text+='The required four-baseline comparison passes on '+(', '.join(wins) if wins else 'no dataset')+'. '
    text+=('The original synthetic-plus-real criterion is supported within this exploratory study; independent confirmation remains necessary.' if s['original_goal_supported_in_followup'] else 'The original synthetic-plus-real criterion remains unmet in this study.')+'\n'
    arithmetic=json.loads((OUT.parent/'review_mixed_arithmetic/summary.json').read_text())
    precision=json.loads((OUT/'precision_sensitivity.json').read_text())
    assert arithmetic['passed'] and arithmetic['score_arrays']==5760 and arithmetic['all_float32_replays_bit_exact']
    assert precision['same_required_baseline_decisions'] and precision['same_original_goal_decision']
    assert all(r['changed_successes']==0 and r['maximum_adjusted_p_change']==0 for r in precision['records'].values())
    text+=f'The prespecified $2\\times10^{{-7}}$ arithmetic check failed for one of the {s["independent_score_reductions"]} new-configuration score arrays (maximum discrepancy {s["independent_score_max_error"]:.3g}); the failure and original analysis source are retained. '
    text+=f'A separately recorded numerical validation then checks all {arithmetic["score_arrays"]:,} score arrays, including historical controls: every float32 reduction replays bit for bit, and {arithmetic["scalar_fsum_checks"]:,} independent scalar reductions agree within {arithmetic["maximum_scalar_error"]:.2g}. '
    text+=f'Across the complete scope, {arithmetic["original_tolerance_failing_origins"]} origin scores exceed the original tolerance; the largest discrepancy is {arithmetic["maximum_float64_discrepancy"]:.3g}. '
    text+=r'They satisfy a conservative IEEE rounding bound derived from the operation count, not fitted to the observed discrepancy. Primary endpoints remain the archived float32 values. Repeating every planned comparison using independent float64 reductions changes no effect direction, adjusted $p$-value or pass decision. This arithmetic sensitivity does not change models, selection, comparison families or scientific thresholds, and does not remove Monte Carlo uncertainty. '
    text+='Bytes exclude calibration state and sampling buffers; no device speed or energy benefit is measured.\n'
    (OUT.parents[2]/'manuscript/generated/review_mixed_refine.tex').write_text(text)
    print('Rendered complete blend study')

if __name__=='__main__':render()
