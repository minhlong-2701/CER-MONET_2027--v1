"""Render complete P2 estimator evidence; never infer full coverage from partial jobs."""
from pathlib import Path
import json
import pandas as pd
import review_p2_ensemble_stats as S
def render():
    d=json.loads((S.OUT/'summary.json').read_text());assert d['completed_cases']==200 and d['variant_records']==8800 and d['source_sha256']==S.sha(S.__file__)
    f=pd.read_csv(S.OUT/'comparisons.csv');ranges=pd.read_csv(S.OUT/'numerical_stream_ranges.csv');den=pd.read_csv(S.OUT/'ratio_denominators.csv')
    def row(view,ds,block,name,quantity):return f[(f.view==view)&(f.dataset==ds)&(f.block==block)&(f.config==name)&(f.quantity==quantity)].iloc[0]
    def ci(r):return f'{r["mean"]:.3f} [{r.lo:.3f}, {r.hi:.3f}]'
    def yes(x):return 'yes' if x else 'no'
    text=r'''\section{Full P2 ensemble audit}\label{app:reviewp2ensemble}
The preceding larger-ensemble audit covers representative subsets. A separate audit now covers
every original P2 probability comparison: both processes, all 20 paths and five training seeds,
all deployed origins, and every fourth origin for each of the 12 architecture specifications.
The 200 path/seed jobs contain 8,800 model variants, including deployed FP32/U3/HAWQ/JERA,
conditional recalibration, dependence-only hybrids and the architecture grid. Models, fitted maps,
allocations, truth caches and original decision rules remain fixed. This is a post-hoc numerical
audit on reused data, not another independent confirmation or an allocator-improvement study.

The primary sensitivity applies the established iid finite-ensemble correction to the original
400-draw stream~\cite{ferro2014fair}. Two additional independent model-randomness streams each
use 400 draws over the same full scope. Random numbers remain shared within each stream across
models, paths and training seeds; those cells are not independent numerical replicates.
Three streams provide a limited range/standard-deviation diagnostic, not a precise Monte Carlo
confidence interval. Full-scope 1,600/6,400-draw coverage is not claimed.

The model generator uses independent Gaussian ensemble members, with no antithetic or
quasi-Monte-Carlo construction. Exact binomial enumeration validates 96 finite-score identities,
including fixed nonbinary targets. Independently constructed joint/single indicators agree for
every sampled block. Integer event counts, exact marginal probabilities and all input/source
hashes are retained. An independent factorial-moment implementation recomputes each score.
Marginal probabilities also use analytic inversion of every strictly increasing quantile map,
including conditional maps and dependence-only hybrids. Positive slopes and knot consistency
are checked; scalar bisection verifies the inverse in preflight. These probabilities eliminate
model Monte Carlo error from the marginal control, not model or calibration error.
'''
    text+=f'The largest original plug-in replay discrepancy is {d["original_plugin_max_replay_error"]:.2g}; the independent score discrepancy is {d["independent_score_max_error"]:.2g}. '
    text+=f'Independent resampling checks cover {d["independent_additive_bootstrap_checks"]} additive and {d["independent_ratio_bootstrap_checks"]} ratio summaries. '
    text+=r'''The archived aggregate is reproduced exactly. Corrected views reuse the original crossed
20-path/five-seed bootstrap, its 2,000 replications, original confidence levels and unchanged
accuracy/coverage constraints. The dependence comparison retains its 97.5\% interval.

\paragraph{Truth and ratio limits.}
Both sides of each truth-error contrast use the same original truth estimate, generated
independently of model draws. Its additive sampling-variance term cancels in the expectation
of the paired difference; it does not disappear from realized numerical uncertainty. The
audit does not resample all truth ensembles. Normalizers and conditional removed-share
definitions remain unchanged. Ratio tables flag denominator intervals crossing zero; a
finite-corrected component does not make a ratio unbiased or stable.

\begin{table}[htbp]\centering\small\setlength{\tabcolsep}{4pt}
\caption{Original P2 decisions under each estimator: premise gates, qualifying architecture count and disproportionate INT3 joint degradation.}\label{tab:reviewp2decisions}
\begin{tabular}{lccrcc}\toprule
Estimator & G1a & G1b & Grid & $\rho_G>1$ & $\rho_{t_4}>1$\\\midrule
'''
    labels={'archived':'Archived plug-in','replay_plugin':'Replayed plug-in','fair_mc':'Fair joint/marginal','fair_exact_0':'Fair joint, exact marginal','fair_exact_9001':'Additional stream 1','fair_exact_9002':'Additional stream 2'}
    for view,label in labels.items():
        x=d['decisions'][view];text+=f'{label} & {yes(x["G1a_multipath"]["passed"])} & {yes(x["G1b_multipath"]["passed"])} & {x["architecture_holds_count"]}/12 & {yes(x["rho_U3_above_1"]["synth_gauss"])} & {yes(x["rho_U3_above_1"]["synth_t4"])} '+r'\\'+'\n'
    text+=r'''\bottomrule\end{tabular}\end{table}
The additional streams use fair joint scores and exact marginal probabilities. G1a/G1b concern
the original quantization premise, not the unresolved synthetic-plus-real allocator objective.
All outcomes remain conditional on the retained trained models and original truth simulation.

\begin{table}[htbp]\centering\small\setlength{\tabcolsep}{4pt}
\caption{Full-scope deployed Brier excess ($10^{-4}$): original mean, fair mean with crossed 95\% interval, and three-stream fair-mean range.}\label{tab:reviewp2deployed}
\begin{tabular}{llrrr}\toprule
Process & Allocation & Original & Fair [95\% CI] & Numerical range\\\midrule
'''
    for ds,label in [('synth_gauss','Gauss'),('synth_t4',r'$t_4$')]:
        for name,short in [('U3','INT3'),('HAWQ-MSE@3','HAWQ'),('JERA@3','JERA')]:
            old=row('archived',ds,'deployed',name,'R_x1e4');fair=row('fair_mc',ds,'deployed',name,'R_x1e4');rr=ranges[(ranges.dataset==ds)&(ranges.block=='deployed')&(ranges.config==name)&(ranges.quantity=='R_x1e4')].iloc[0]
            text+=f'{label} & {short} & {old["mean"]:.3f} & {ci(fair)} & [{rr["min"]:.3f}, {rr["max"]:.3f}] '+r'\\'+'\n'
    text+=r'''\bottomrule\end{tabular}\end{table}
\begin{table}[htbp]\centering\small\setlength{\tabcolsep}{4pt}
\caption{All 12 architectures: original INT3 Brier excess and corrected excess with crossed 95\% intervals ($10^{-4}$).}\label{tab:reviewp2grid}
\begin{tabular}{rrrrr}\toprule
Spec. & Gauss original & Gauss fair [CI] & $t_4$ original & $t_4$ fair [CI]\\\midrule
'''
    for k in range(12):
        cells=[]
        for ds in ['synth_gauss','synth_t4']:
            old=row('archived',ds,'grid',f'k{k}','R_x1e4');fair=row('fair_mc',ds,'grid',f'k{k}','R_x1e4');cells.extend([f'{old["mean"]:.3f}',ci(fair)])
        text+=f'{k} & '+' & '.join(cells)+chr(92)*2+'\n'
    text+=r'''\bottomrule\end{tabular}\end{table}
'''
    count=int(den.crosses_zero.sum());text+=f'The artifact flags {count} denominator intervals crossing zero across the six archived/corrected views and retains their raw ratios. '
    text+=r'''Complete realized/truth, conditional, dependence, exact-marginal and numerical-stream
contrasts are archived. Neither numerical correction nor additional model random draws selects
a new model, shrinks a comparison family or combines positive outcomes from different studies.
\FloatBarrier
'''
    (Path(__file__).parents[2]/'manuscript/generated/review_p2_ensemble.tex').write_text(text);print('Rendered full P2 ensemble audit',flush=True)
if __name__=='__main__':render()
