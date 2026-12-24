#!/usr/bin/env python3
"""Portable student entry point. Uses only the extracted project and installed software.

Statistics preserve the paper's estimands, seeds and bootstrap procedures. This is
a new handoff wrapper, not the original historical hash-frozen orchestration.
"""
from pathlib import Path
import argparse, hashlib, json, subprocess, sys, os
ROOT=Path(__file__).resolve().parent
META=json.loads((ROOT/'project.json').read_text())
PROJECT=ROOT/'proposals'/META['project']; ART=PROJECT/'artifact'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def holm(p):
 import numpy as np
 p=np.asarray(p);i=np.argsort(p);out=np.empty(len(p));out[i]=np.minimum(1,np.maximum.accumulate(p[i]*(len(p)-np.arange(len(p)))))
 return out
def bootstrap(X,synthetic):
 import numpy as np
 rng=np.random.default_rng(81231);R=10000
 if synthetic:
  s,p=X.shape;si=rng.integers(s,size=(R,s));pi=rng.integers(p,size=(R,p))
  return X[si[:,:,None],pi[:,None,:]].mean((1,2))
 s,n=X.shape;L=min(48,n);nb=int(np.ceil(n/L));length=np.full(nb,L);length[-1]=n-(nb-1)*L;result=[]
 for start in range(0,R,64):
  k=min(64,R-start);si=rng.integers(s,size=(k,s));bi=rng.integers(0,n-L+1,size=(k,nb))
  means=X[si].mean(1);prefix=np.pad(np.cumsum(means,axis=1),((0,0),(1,0)));row=np.arange(k)[:,None]
  result.append((prefix[row,bi+length]-prefix[row,bi]).sum(1)/n)
 return np.concatenate(result)
def statistics():
 import numpy as np
 import pandas as pd
 out=ROOT/'student-output';out.mkdir(exist_ok=True)
 if META['short']=='h2':
  s=ART/'results/review_schedule';df=pd.read_csv(s/'subjects.csv');df['nmse']=df.sse/df.sst
  rng=np.random.default_rng(723196);R=10000;rows=[]
  for enc,g in df.groupby('encoder'):
   q=g.pivot(index=['fold','subject','repeat','seed'],columns='pattern',values='nmse').reset_index()
   for control,threshold in [('aligned',.9),('previous',1.)]:
    q['effect']=np.log(q.selected/q[control]);boots=[];points=[]
    for fold,x in q.groupby('fold'):
     z=x.pivot(index='subject',columns=['repeat','seed'],values='effect').sort_index(axis=1).values.reshape(-1,3,2)
     n,v,k=z.shape;ii=rng.integers(n,size=(R,n));jj=rng.integers(v,size=(R,v));kk=rng.integers(k,size=(R,k))
     boots.append(z[ii[:,:,None,None],jj[:,None,:,None],kk[:,None,None,:]].mean((1,2,3)));points.append(z.mean())
    b=np.mean(boots,axis=0);point=np.mean(points)
    rows.append(dict(encoder=enc,control=control,ratio=np.exp(point),lo=np.exp(np.quantile(b,.025)),hi=np.exp(np.quantile(b,.975)),p_primary=(1+((b-point)<=point-np.log(threshold)).sum())/(R+1)))
  got=pd.DataFrame(rows);got['p_holm_eight']=holm(got.p_primary);want=pd.read_csv(s/'summary.csv')
  keys=['encoder','control'];cols=['ratio','lo','hi','p_primary','p_holm_eight']
  np.testing.assert_allclose(got.set_index(keys)[cols].sort_index(),want.set_index(keys)[cols].sort_index(),rtol=1e-10,atol=1e-12)
  got.to_csv(out/'source-statistics.csv',index=False)
  e=ART/'results/review_external_ppgdalia/evaluation'
  for file,raw,adj,n in [('primary_comparisons.csv','p_raw','p_holm_32',32),('manual_secondary_comparisons.csv','p_raw','p_holm_16',16)]:
   d=pd.read_csv(e/file);assert len(d)==n;np.testing.assert_allclose(holm(d[raw]),d[adj],atol=1e-12)
  print('PASS: eight source bootstrap comparisons reproduced; 32 primary and 16 secondary external Holm adjustments verified. External confidence intervals are retained, not recomputed by this command.')
 else:
  s=ART/'results/review_mixed_refine_eval';primary=pd.read_csv(s/'comparisons.csv');secondary=pd.read_csv(s/'mechanism_comparisons.csv');rows=[];sec=[];count=0
  for ds in ['synth_gauss','synth_t4','electricity','etth1']:
   paths=range(8) if ds.startswith('synth') else [-1];arrays={}
   for seed in range(5):
    for path in paths:
     file=s/f'{ds}_s{seed}_test_p{path}.npz'
     with np.load(file,allow_pickle=False) as z:
      arrays[seed,path]={k:z[k].astype(float) for k in z.files if k.endswith('|fair') or k.endswith('|plugin')}
     count+=1
   for frame,results in [(primary,rows),(secondary,sec)]:
    for r in frame[frame.dataset==ds].itertuples():
     key=r.target+'|fair';base=r.baseline+'|fair'
     X=np.array([[np.mean(arrays[seed,path][key]-arrays[seed,path][base]) for path in paths] for seed in range(5)]) if ds.startswith('synth') else np.stack([arrays[seed,-1][key]-arrays[seed,-1][base] for seed in range(5)])
     point=float(X.mean());b=bootstrap(X,ds.startswith('synth'))
     plugin=float(np.mean([np.mean(z[r.target+'|plugin']-z[r.baseline+'|plugin']) for z in arrays.values()]))
     results.append(dict(dataset=ds,target=r.target,baseline=r.baseline,diff_fair=point,lo=np.quantile(b,.025),hi=np.quantile(b,.975),p=(1+np.sum(b-point<=point))/10001,diff_plugin=plugin))
   print('Computed',ds,flush=True)
  assert count==90
  for rows,want,n,label in [(rows,primary,104,'primary'),(sec,secondary,12,'secondary')]:
   got=pd.DataFrame(rows);adj=f'p_holm_{n}';got[adj]=holm(got.p);got['success']=(got.diff_fair<0)&(got.diff_plugin<0)&(got[adj]<.05)
   keys=['dataset','target','baseline'];cols=['diff_fair','lo','hi','p','diff_plugin',adj]
   np.testing.assert_allclose(got.set_index(keys)[cols].sort_index(),want.set_index(keys)[cols].sort_index(),rtol=1e-9,atol=1e-12)
   assert got.set_index(keys).success.sort_index().equals(want.set_index(keys).success.sort_index())
   got.to_csv(out/f'{label}-statistics.csv',index=False)
  print('PASS: 90 saved cases, 104 primary and 12 secondary bootstrap comparisons and decisions reproduced. No retraining or independent-cohort claim.')
def smoke():
 import numpy as np
 sys.path.insert(0,str(ART/'src'))
 if META['short']=='h2':
  import review_schedule as s
  for enc,n in [('comp',30),('stride',30),('blur',30),('d16',46)]:
   plans=s.plans(enc);assert len(plans)==n
   for p in plans:
    assert p['observed_values']==64 and p['canonical_bytes']==72
    assert len(set(np.array(p['positions'])//p['D']))==len(p['positions'])
  print('PASS: all four schedule families satisfy the documented geometry and message constraints.')
 else:
  import quant as q
  rng=np.random.default_rng(12);W=rng.normal(size=(8,17)).astype(np.float32);b=rng.normal(size=8).astype(np.float32)
  for bits in [2,3,4,6,8,32]:
   blob=q.pack_layer(W,b,bits);ww,bb=q.unpack_layer(blob);assert ww.shape==W.shape and bb.shape==(1,8)
   assert len(blob)+4==q.layer_bytes(W.shape,bits)
  import torch, model as m
  d=ART/'results/review_mixed_refine';sel=json.loads((d/'synth_gauss_s0_selection.json').read_text())['selected']
  state=torch.load(d/'synth_gauss_s0_states.pt',weights_only=True)[sel['name']]
  net=m.build('synth_gauss',state['inp.weight'].shape[1],state['head_mu.weight'].shape[0],12)
  net.load_state_dict(state);net.eval()
  x=rng.normal(size=(3,state['inp.weight'].shape[1])).astype(np.float32)
  pred=m.predict(net,x);assert all(np.isfinite(z).all() for z in pred)
  assert sha(d/sel['blob_file'])==sel['blob_sha256']
  print('PASS: six bit widths round-trip with exact byte counts; a retained CER selected state runs finite forward predictions; its packed blob hash matches.')
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['verify','data','statistics','smoke','tables','figures','build']);a=p.parse_args()
 if a.command=='verify':
  entries=json.loads((ROOT/'checksums.json').read_text())
  for name,digest in entries.items():assert sha(ROOT/name)==digest,name
  print('PASS:',len(entries),'packaged files match SHA-256.')
 elif a.command=='data':
  entries=json.loads((ROOT/'data-sources.json').read_text())
  for r in entries:
   f=ROOT/r['file'];assert f.stat().st_size==r['bytes'] and sha(f)==r['sha256'],r['file']
  print('PASS: all',len(entries),'original dataset files match recorded bytes.')
 elif a.command=='statistics':statistics()
 elif a.command=='smoke':smoke()
 elif a.command in ['tables','figures']:
  tool=('render_' if a.command=='tables' else 'draw_')+META['short']+'_rewrite_'+('tables' if a.command=='tables' else 'figures')+'.py'
  subprocess.run([sys.executable,str(ROOT/'tools'/tool)],cwd=ROOT,check=True)
 elif a.command=='build':subprocess.run([sys.executable,'BUILD.py'],cwd=PROJECT/'manuscript',check=True)
if __name__=='__main__':main()
