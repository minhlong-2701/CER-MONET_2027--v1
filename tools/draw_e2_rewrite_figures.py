"""Render the prerecord-selected CER trace and complete descriptive mechanism plots.

Style: shared/paperstyle.py (usetex Computer Modern, drawn at final printed width, Okabe-Ito colours).
Same entity = same colour in both figures: FP32 gray, CER blue, Observed-only green, events vermilion.
"""
from pathlib import Path
import hashlib,json,re,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];P=ROOT/'proposals/P03-E2-joint-risk-compression';A=P/'artifact';OUT=P/'manuscript/figures';S=A/'results/review_mixed_refine_eval';D=A/'results/review_mixed_refine'
sys.path.insert(0,str(ROOT/'shared'))
from paperstyle import apply,COL,TEXT,C,panel_label,finish
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
apply()
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(fig,name):
 fig.savefig(OUT/f'{name}.png',dpi=400,bbox_inches='tight',pad_inches=0.01)
 finish(fig,OUT/f'{name}.pdf')
archive=S/'etth1_s0_test_p-1.npz';meta=json.loads(archive.with_suffix('.json').read_text())
assert sha(archive)==meta['probability_archive_sha256']
with np.load(archive) as z:
 idx=6;truth=z['observations'][:,idx];positive=np.flatnonzero(truth);event=int(positive[0]) if len(positive) else None
 start=max(0,event-84) if event is not None else 0;stop=min(len(truth),start+168)
 fig,ax=plt.subplots(figsize=(COL,1.85),layout='constrained')
 plotted={};x=np.arange(start,stop)
 assert np.array_equal(z['BlendSelected@3|probs'], z['BlendObserved@3|probs'])
 for key,label,color,ls,lw in [('FP32','FP32',C['gray'],'-',.8),('BlendSelected@3','CER = observed-only',C['blue'],'-',1.1)]:
  values=z[key+'|probs'][start:stop,idx];plotted[label]=values.tolist();ax.plot(x,values,color=color,ls=ls,lw=lw)
 plotted['CER']=z['BlendSelected@3|probs'][start:stop,idx].tolist()
 plotted['Observed-only']=z['BlendObserved@3|probs'][start:stop,idx].tolist()
 events=np.flatnonzero(truth[start:stop])+start
 ax.axvline(event,color=C['gray'],ls='--',lw=.6,zorder=0)
 ax.plot(events,np.full(len(events),1.06),ls='none',marker='|',ms=5,mew=1,color=C['vermil'],clip_on=False)
 ax.text(events[0]-3,1.06,'observed events (dashed: first)',ha='right',va='center',fontsize=7,color=C['vermil'])
 ax.legend([h for h in ax.lines[:2]],['FP32','CER = observed-only'],loc='upper left',bbox_to_anchor=(0,.86),handlelength=1.5,handletextpad=.5,borderaxespad=.2,labelspacing=.2)
 ax.set(xlabel='Retained test-origin index',ylabel='Event probability',ylim=(-.03,1.12),xlim=(start,stop-1),yticks=[0,.5,1])
 ax.spines['left'].set_bounds(0,1)
 save(fig,'rewrite-qualitative')
 qualitative=dict(dataset='etth1',seed=0,event='AGG95_h1',event_index=idx,first_positive_index=event,start=start,stop=stop,events=events.tolist(),probabilities=plotted,selection='Earliest observed positive; at most 84 origins before and 168 total; outcome/chronology only')
selections=sorted(D.glob('*_selection.json'));assert len(selections)==20
rows=[json.loads(p.read_text()) for p in selections]
choices=pd.DataFrame([dict(dataset=r['dataset'],seed=r['seed'],arm=r['selected']['arm']) for r in rows])
files=sorted(S.glob('*_test_p*.csv'));assert len(files)==90
values=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
means=values[values.config.isin(['BlendOnly@3','BlendObserved@3'])].groupby(['dataset','seed','config']).fair.mean().unstack('config')
means['difference']=means['BlendOnly@3']-means['BlendObserved@3'];assert len(means)==20
fig,(ax,bx)=plt.subplots(1,2,figsize=(TEXT,1.75),layout='constrained',gridspec_kw=dict(width_ratios=[1.25,1]))
arms=['Generic','TeacherEvent','ObservedEvent','Mix25','Mix50','Mix75'];labels=['Generic','Teacher','Observed','Mix .25','Mix .50','Mix .75']
armcolors=['#D9D9D9',C['purple'],C['green'],'#F5D08A',C['orange'],'#A87400'];datasets=['synth_gauss','synth_t4','etth1','electricity'];names=['Synth-Gauss',r'Synth-$t_4$','ETTh1','Electricity'];left=np.zeros(4)
luminance=lambda c:np.dot(to_rgb(c),[.299,.587,.114])
for arm,label,color in zip(arms,labels,armcolors):
 counts=np.array([((choices.dataset==ds)&(choices.arm==arm)).sum() for ds in datasets])
 ax.barh(np.arange(4),counts,left=left,color=color,height=.68,edgecolor='white',linewidth=.8)
 for i,n in enumerate(counts):
  if n:ax.text(left[i]+n/2,i,label,ha='center',va='center',fontsize=7,color='white' if luminance(color)<.5 else 'black')
 left+=counts
assert np.all(left==5)
ax.set(yticks=range(4),yticklabels=names,xticks=range(6),xlim=(0,5),xlabel='Selected fits (five per dataset)')
ax.invert_yaxis();ax.grid(axis='y',visible=False);ax.tick_params(axis='y',length=0);ax.spines['left'].set_visible(False)
panel_label(ax,'a',x=-.02,y=1.0);ax.set_title('Deployed target choice',loc='left',pad=4)
for i,ds in enumerate(datasets):
 y=means.loc[ds].sort_index()['difference'].to_numpy()*1e4
 bx.scatter(i+np.linspace(-.14,.14,5),y,color=C['blue'],s=11,zorder=3,linewidths=0)
 bx.plot([i-.24,i+.24],[y.mean()]*2,color=C['black'],lw=1.1,zorder=2)
bx.axhline(0,color=C['gray'],ls='--',lw=.6,zorder=1)
bx.text(3.45,-9.3,r'below 0: favors mixture',ha='right',va='bottom',fontsize=7,color=C['gray'])
bx.text(-.45,4.6,r'bar: mean over seeds',ha='left',va='center',fontsize=7)
bx.set(xticks=range(4),xticklabels=names,xlim=(-.5,3.5),ylabel=r'Difference ($\times10^{4}$)')
bx.grid(axis='x',visible=False)
panel_label(bx,'b',x=-.02,y=1.0);bx.set_title(r'Mixture $-$ observed fair Brier, per seed',loc='left',pad=4)
save(fig,'rewrite-mechanisms')
choices.to_csv(OUT/'rewrite-target-choices.csv',index=False);means.reset_index().to_csv(OUT/'rewrite-mechanism-points.csv',index=False)
inputs=[archive,archive.with_suffix('.json'),P/'manuscript/rewrite/figure-specification.txt',*selections,*files]
record=dict(qualitative=qualitative,mechanism_panels=2,selection_fits=20,per_seed_comparisons=20,inputs={str(p.relative_to(ROOT)):sha(p) for p in inputs},source_sha256=sha(__file__),scope='Descriptive existing records, no new experiments or inferential tests')
(OUT/'rewrite-plot-provenance.json').write_text(json.dumps(record,indent=2)+'\n');print({k:v for k,v in qualitative.items() if k!='probabilities'});print(choices.groupby(['dataset','arm']).size().to_string())
