"""Post-selection validation diagnosis; never changes a frozen weight choice."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import config as C
import data as D
import model as M
import jointeval as J
import fresh_paths as P
from review_interaction import probabilities
from review_recal_refine import OUT,sha
from review_recal_refine_eval import load_blob
from review_mc import fair_brier

def run(dataset,seed):
 torch.set_num_threads(1);M.set_determinism(seed)
 selection=OUT/f'{dataset}_s{seed}_selection.json';s=json.loads(selection.read_text());assert sha(selection)==selection.with_suffix('.sha256').read_text().strip()
 ds,mean,std,ev,_=P._setup(dataset);L=M.spec(dataset)['lookback']
 xm,ym=D.windows(ds,np.array(s['roles']['map']),mean,std,L);x,y=D.windows(ds,np.array(s['roles']['validation']),mean,std,L)
 checkpoint=Path(C.CACHE)/'models'/f'{dataset}_s{seed}.pt';assert sha(checkpoint)==s['checkpoint_sha256']
 teacher=M.build(dataset,x.shape[1],y.shape[1],ds['Y'].shape[1]);teacher.load_state_dict(torch.load(checkpoint,weights_only=True));teacher.eval()
 obs=ev.indicators(ev.to_raw(y));rows=[]
 for r in [dict(name='FP32',arm='Teacher',blob_file=None,teacher_error=0.)]+s['candidates']:
  if r['blob_file']:
   path=OUT/r['blob_file'];assert sha(path)==r['blob_sha256'];m=load_blob(teacher,path.read_bytes())
  else:m=teacher
  rec=J.fit_recal(*M.predict(m,xm),ym);pred=M.predict(m,x)
  probs=[probabilities(pred,rec,y,ev,400,rng) for rng in [715,716]]
  score=float(np.mean([fair_brier(p,obs,400).mean() for p in probs]))
  rows.append(dict(dataset=dataset,seed=seed,name=r['name'],arm=r['arm'],teacher_error=r['teacher_error'],fair_brier=score,
   frozen_selected=r['name']==s['selected']['name']))
  if not r['blob_file']:tp=probs
  else:assert abs(float(((probs[0]-tp[0])*(probs[1]-tp[1])).mean())-r['teacher_error'])<1e-6
 pd.DataFrame(rows).to_csv(OUT/f'{dataset}_s{seed}_validation_diagnostic.csv',index=False)
 print(dataset,seed,'validation diagnosis complete',flush=True)

def aggregate():
 from scipy.stats import spearmanr
 files=sorted(OUT.glob('*_validation_diagnostic.csv'));assert len(files)==20
 df=pd.concat([pd.read_csv(f) for f in files]);df.to_csv(OUT/'validation_diagnostic.csv',index=False)
 rows=[]
 for (dataset,seed),g in df.groupby(['dataset','seed']):
  teacher=float(g[g.arm=='Teacher'].fair_brier.iloc[0]);q=g[g.arm!='Teacher']
  selected=float(q[q.frozen_selected].fair_brier.iloc[0])
  rows.append(dict(dataset=dataset,seed=seed,teacher_fair_brier=teacher,
   selected_minus_teacher=selected-teacher,candidates_better_than_teacher=int((q.fair_brier<teacher).sum()),
   candidate_count=len(q),teacher_discrepancy_vs_observed_brier_spearman=float(spearmanr(q.teacher_error,q.fair_brier).statistic)))
 d=pd.DataFrame(rows);d.to_csv(OUT/'validation_diagnostic_summary.csv',index=False)
 (OUT/'validation_diagnostic_provenance.json').write_text(json.dumps(dict(source_sha256=sha(__file__),
  input_sha256={f.name:sha(f) for f in files},scope='Post-selection reused-validation diagnosis; no selection changes and no inferential success claim'),indent=2)+'\n')
 print(d.to_string(index=False))

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('seed',type=int,nargs='?');a=p.parse_args()
 if a.dataset=='aggregate':aggregate()
 else:assert a.seed is not None;run(a.dataset,a.seed)
