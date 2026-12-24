"""Generate CER main and essential appendix tables from completed inference.

Layout follows shared/VISUAL_STYLE.md: booktabs, \\footnotesize, tight \\tabcolsep, dataset group rows,
pifont pass/fail marks (\\cmark/\\xmark, defined in manuscript/preamble.tex) and a light green tint
(\\wintint) on rows that pass the recorded corrected decision rule. Every number keeps its printed
value and string format; the 'difference [interval] & Holm p' cell order is unchanged.
"""
from pathlib import Path
import hashlib,json
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];P=ROOT/'proposals/P03-E2-joint-risk-compression';S=P/'artifact/results/review_mixed_refine_eval';OUT=P/'manuscript/rewrite'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
c=pd.read_csv(S/'comparisons.csv');m=pd.read_csv(S/'mechanism_comparisons.csv');v=pd.read_csv(S/'metric_summary.csv')
assert len(c)==104 and len(m)==12
names={'synth_gauss':'Synth-Gauss','synth_t4':r'Synth-$t_4$','etth1':'ETTh1','electricity':'Electricity'}
labels={'BlendGeneric@3':'Generic','BlendTeacher@3':'Teacher only','BlendObserved@3':'Observed only','BlendSelected@3':'CER','BlendOnly@3':'Mixture choice','ObsSelected@3':'Prior obs. choice','ObsGeneric@3':'Prior obs. generic','ObsTeacher@3':'Prior obs. teacher','ObsEvent@3':'Prior observed','CalRefined@3':'Prior cal. choice','CalGeneric@3':'Prior cal. generic','CalFixed@3':'Prior cal. fixed','CalRefit@3':'Prior cal. refit','Refined@3':'Prior refinement','Generic@3':'Prior generic','Event@3':'Prior event'}
lab=lambda k:labels.get(k,k.replace('@3',''))
ci=lambda r:f'{r.diff_fair*1e4:+.2f} [{r.lo*1e4:+.2f}, {r.hi*1e4:+.2f}]'
mark=lambda ok:r'\cmark' if ok else r'\xmark'
tint=lambda ok:r'\wintint ' if ok else ''
hd=lambda *lines:r'\begin{tabular}[b]{@{}c@{}}'+r'\\'.join(lines)+r'\end{tabular}'  # stacked header
group=lambda title,n:r'\multicolumn{'+str(n)+r'}{@{}l}{\textit{'+title+'}}'
legend=r'\footnotetext{Shaded \cmark: corrected pass; \xmark: not passed.}'
def table(file,caption,label,spec,head,rows,env='table',place='!t',sep='3pt',width=None,note='',multipage=False):
 # width=r'\columnwidth' widens the first (label) column via tabularx so a narrow single-column table, and hence
 # its caption (sn-jnl sets table captions in a threeparttable of the table's width), spans the column; unlike
 # tabular* with \extracolsep, this keeps \rowcolor tints continuous.
 body='\n'.join(row if row.startswith(r'\addlinespace') else row+r'\\' for row in rows)
 tab,spec=('tabularx','{'+width+'}{@{}>{\\raggedright\\arraybackslash}X'+spec[4:]+'}') if width else ('tabular','{'+spec+'}')
 text=(r'\begin{'+env+'}['+place+r']\centering\footnotesize\setlength{\tabcolsep}{'+sep+'}\n'
       +r'\caption{'+caption+r'}\label{'+label+'}\n'
       +r'\begin{'+tab+'}'+spec+r'\toprule'+'\n'+head+r'\\\midrule'+'\n'+body+'\n'
       +r'\bottomrule\end{'+tab+'}'+('\n'+note if note else '')+r'\end{'+env+'}\n')
 if multipage:
  # Let the complete appendix comparisons flow across pages instead of making
  # a sequence of half-empty float pages. Keep the existing table font size.
  legend_text=note.removeprefix(r'\footnotetext{').removesuffix('}')
  text=(r'\begingroup\footnotesize\setlength{\tabcolsep}{'+sep+'}\n'
        +r'\setlength{\LTcapwidth}{.8\linewidth}'+'\n'
        +r'\begin{longtable}{'+spec+r'}'+'\n'
        +r'\caption{'+caption+r'}\label{'+label+r'}\\'+'\n'
        +r'\toprule '+head+r'\\\midrule\endfirsthead'+'\n'
        +r'\caption[]{'+caption+r' (continued).}\\'+'\n'
        +r'\toprule '+head+r'\\\midrule\endhead'+'\n'
        +r'\midrule\multicolumn{4}{r}{\textit{Continued on next page}}\\\endfoot'+'\n'
        +r'\bottomrule\multicolumn{4}{@{}l@{}}{\tablefootnotefont '+legend_text+r'}\\\endlastfoot'+'\n'
        +body+'\n'+r'\end{longtable}\endgroup'+'\n')
 (OUT/file).write_text(text)
# Main Table 1: four required baselines per dataset, single column, dataset group rows.
required=['HAWQ-MSE@3','Fisher-NLL@3','TQS-PTQ@3','CovPres@3'];rows=[]
for i,(ds,title) in enumerate(names.items()):
 if i:rows.append(r'\addlinespace[2pt]')
 rows.append(group(title,4))
 for key in required:
  r=c[(c.dataset==ds)&(c.baseline==key)].iloc[0];rows.append(f'{tint(r.success)}{lab(key)} & {ci(r)} & {r.p_holm_104:.4f} & {mark(r.success)}')
table('table-primary.tex',r'CER minus each required baseline: fair Brier $\times10^4$ with 95\% intervals and 104-family Holm $p$. Negative favors CER.','tab:primary','@{}lrrc@{}',r'Control & Difference [95\% CI] & Holm $p$ & Win',rows,width=r'\columnwidth',note=legend)
# Main Table 2: mixture-only against the matched target arms.
rows=[]
for i,(ds,title) in enumerate(names.items()):
 if i:rows.append(r'\addlinespace[2pt]')
 rows.append(group(title,4))
 for key in ['BlendGeneric@3','BlendTeacher@3','BlendObserved@3']:
  r=m[(m.dataset==ds)&(m.baseline==key)].iloc[0];rows.append(f'{tint(r.success)}{lab(key)} & {ci(r)} & {r.p_holm_12:.4f} & {mark(r.success)}')
table('table-mechanisms.tex',r'Mixture-only minus matched controls: fair Brier $\times10^4$, 95\% intervals and separate 12-family Holm $p$.','tab:mechanisms','@{}lrrc@{}',r'Control & Difference [95\% CI] & Holm $p$ & Win',rows,width=r'\columnwidth',note=legend)
# Main Table 3: FP32 reference and the deployed CER student (bold) per dataset.
rows=[]
for i,(ds,title) in enumerate(names.items()):
 if i:rows.append(r'\addlinespace[2pt]')
 for key in ['FP32','BlendSelected@3']:
  r=v[(v.dataset==ds)&(v.config==key)].iloc[0];cells=[lab(key),f'{r.fair:.5f}',f'{r.mase:.4f}',f'{r.coverage_deviation:.4f}',f'{r.bytes:,.0f}']
  if key!='FP32':cells[0]=r'\textbf{'+cells[0]+'}'
  rows.append((title if key=='FP32' else '')+' & '+' & '.join(cells))
table('table-resources.tex',r'Final quality and mean serialized weight bytes. Coverage deviation is absolute distance from .80. Maps and buffers are excluded.','tab:resources','@{}llrrrr@{}',r'Dataset & Model & '+hd('Fair','Brier')+' & MASE & '+hd('Cov.','dev.')+' & '+hd('Weight','bytes'),rows)
# Same primary family: complete CER versus the matched observed-only control.
rows=[]
for ds,title in names.items():
 r=c[(c.dataset==ds)&(c.baseline=='BlendObserved@3')].iloc[0]
 rows.append(f'{tint(r.success)}{title} & {ci(r)} & {r.p_holm_104:.4f} & {mark(r.success)}')
table('table-observed.tex',r'CER minus matched observed-only refinement: fair Brier $\times10^4$, marginal 95\% intervals, 104-family Holm $p$.','tab:observed','@{}lrrc@{}',r'Dataset & Difference [95\% CI] & Holm $p$ & Win',rows,width=r'\columnwidth',note=legend)
# All 104 original-family outcomes retained in four compact appendix tables.
for ds,title in names.items():
 rows=[];d=c[c.dataset==ds]
 for j,r in enumerate(d.itertuples()):
  if j and (lab(r.baseline).startswith('Prior')!=lab(d.baseline.iloc[j-1]).startswith('Prior')):rows.append(r'\addlinespace[2pt]')
  rows.append(f'{tint(r.success)}{lab(r.baseline)} & {ci(r)} & {r.p_holm_104:.4f} & {mark(r.success)}')
 assert sum(not x.startswith(r'\addlinespace') for x in rows)==26
 table(f'table-all-{ds}.tex',title+r': every primary comparison, fair difference $\times10^4$, 95\% interval and full-family correction.',f'tab:all{ds}','@{}lrrc@{}',r'Control & Difference [95\% CI] & Holm $p$ & Pass',rows,place='!htbp',sep='4pt',note=legend,multipage=True)
rows=[]
for i,(ds,title) in enumerate(names.items()):
 if i:rows.append(r'\addlinespace[2pt]')
 for j,key in enumerate(['Blend25@3','Blend50@3','Blend75@3']):
  r=v[(v.dataset==ds)&(v.config==key)].iloc[0];rows.append(f'{title if j==0 else ""} & {key[5:7]} & {r.fair:.5f} & {r.mase:.4f} & {r.coverage_deviation:.4f} & {r.bytes:,.0f}')
table('table-fixed.tex',r'Fixed intermediate weights: descriptive final metrics, without additional superiority tests. Weight is the observed-target percentage.','tab:fixed','@{}lrrrrr@{}',r'Dataset & Weight (\%) & Fair Brier & MASE & Cov. dev. & Bytes',rows,place='!htbp',sep='4pt')
inputs=[S/f for f in ['comparisons.csv','mechanism_comparisons.csv','metric_summary.csv','summary.json']]
(OUT/'table-provenance.json').write_text(json.dumps(dict(inputs={str(p.relative_to(ROOT)):sha(p) for p in inputs},generated={p.name:sha(p) for p in OUT.glob('table-*.tex')},source_sha256=sha(__file__),primary_comparisons=104,secondary_comparisons=12,main_tables=4),indent=2)+'\n')
print('Rendered 4 main tables, all 104 appendix contrasts and fixed-weight descriptors')
