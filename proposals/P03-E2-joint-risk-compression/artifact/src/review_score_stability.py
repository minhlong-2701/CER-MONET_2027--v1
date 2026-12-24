"""Audit frozen development rankings and calibration-map transfer, without selection."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS']:
    os.environ.setdefault(key,'1')
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import config as C
import data as D
import model as M
import jointeval as J
import fresh_paths as P
from review_mc import fair_brier, nested_probs
from review_interaction import probabilities
from review_observed_refine_eval import load_blob, DEVELOP

OUT=Path(C.RESULTS)/'review_score_stability'
PLAN=Path(C.ROOT)/'protocols/review_score_stability.md'
SIZES=[400,1600,6400]
RNGS=[83001,83002,83003]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def joint_nested(pred,rec,ev,sizes,mc_seed,chunk=16,block=400):
    mu,f,diag=pred;n,d=mu.shape;rank=f.shape[2];sd=J.marg_sd(f,diag)
    assert all(s%block==0 for s in sizes)
    out={s:np.empty((n,len(ev.names)),dtype=np.float64) for s in sizes}
    for c0 in range(0,n,chunk):
        ix=slice(c0,min(c0+chunk,n));w=len(mu[ix]);count=np.zeros((w,len(ev.names)))
        for b in range(max(sizes)//block):
            rng=np.random.default_rng([mc_seed,817,c0,b])
            e1=rng.standard_normal((w,block,rank));e2=rng.standard_normal((w,block,d))
            z=(np.einsum('wdr,wsr->wsd',f[ix],e1)+np.sqrt(diag[ix])[:,None]*e2)/sd[ix,None]
            x=mu[ix,None]+sd[ix,None]*rec.map(z)
            count+=ev.indicators(ev.to_raw(x)).sum(1)
            size=(b+1)*block
            if size in out:out[size][ix]=count/size
    return out

def inputs(dataset,seed):
    path=DEVELOP/f'{dataset}_s{seed}_selection.json'
    assert sha(path)==path.with_suffix('.sha256').read_text().strip()
    s=json.loads(path.read_text());ds,mean,std,ev,qs=P._setup(dataset);L=M.spec(dataset)['lookback']
    roles={k:np.array(v) for k,v in s['roles'].items()}
    for k in ['map','validation']:
        assert not np.intersect1d(roles[k],ds['splits']['test']).size
    x,y=D.windows(ds,roles['validation'],mean,std,L)
    xm,ym=D.windows(ds,roles['map'],mean,std,L)
    xc,yc=D.windows(ds,ds['splits']['cal'],mean,std,L)
    checkpoint=Path(C.CACHE)/'models'/f'{dataset}_s{seed}.pt';assert sha(checkpoint)==s['checkpoint_sha256']
    teacher=M.build(dataset,x.shape[1],y.shape[1],ds['Y'].shape[1])
    teacher.load_state_dict(torch.load(checkpoint,weights_only=True));teacher.eval()
    return path,s,ds,ev,qs,teacher,(x,y),{'development':(xm,ym),'final_calibration':(xc,yc)}

def check():
    torch.set_num_threads(1);OUT.mkdir(exist_ok=True);rows=[]
    for dataset in C.DATASETS:
        path,s,ds,ev,qs,teacher,(x,y),maps=inputs(dataset,0)
        pred=M.predict(teacher,x[:4])
        for name,(xm,ym) in maps.items():
            rec=J.fit_recal(*M.predict(teacher,xm),ym)
            a=joint_nested(pred,rec,ev,[400,800],RNGS[0],chunk=2)
            b=nested_probs(pred,rec,ev,qs,[400,800],RNGS[0],chunk=2)
            for size in a:assert np.array_equal(a[size],b[size][0])
            rows.append(dict(dataset=dataset,map=name,bit_exact_joint_counts=True))
    record=dict(source_sha256=sha(__file__),protocol_sha256=sha(PLAN),checks=rows,
                scope='Joint-only sampler agrees with prior audited nested sampler on actual models and both map sources')
    (OUT/'checks.json').write_text(json.dumps(record,indent=2)+'\n');print(record,flush=True)

def run(dataset,seed):
    start=time.time();torch.set_num_threads(1);M.set_determinism(seed);OUT.mkdir(exist_ok=True)
    dest=OUT/f'{dataset}_s{seed}';checkfile=OUT/'checks.json';checks=json.loads(checkfile.read_text())
    assert checks['source_sha256']==sha(__file__) and checks['protocol_sha256']==sha(PLAN)
    if dest.with_suffix('.json').exists():
        old=json.loads(dest.with_suffix('.json').read_text())
        assert old['source_sha256']==sha(__file__) and old['protocol_sha256']==sha(PLAN)
        for file,digest in old['output_sha256'].items():assert sha(OUT/file)==digest
        print('Preserving',dest,flush=True);return
    path,s,ds,ev,qs,teacher,(x,y),maps=inputs(dataset,seed)
    frozen={p.name:sha(p) for p in DEVELOP.glob('*_selection.json')};assert len(frozen)==20
    obs=ev.indicators(ev.to_raw(y));arrays={'origins':np.array(s['roles']['validation']),'observations':obs}
    rows=[];cache={};fp_mase={};replay=[]
    records=[dict(name='FP32',arm='FP32',blob_file=None,blob_sha256=s['checkpoint_sha256'],bytes=None)]+s['candidates']
    for record in records:
        name=record['name'];blob=record['blob_sha256']
        if record['blob_file']:
            f=DEVELOP/record['blob_file'];assert sha(f)==blob;m=load_blob(teacher,f.read_bytes())
        else:m=teacher
        pred=M.predict(m,x);sd=J.marg_sd(pred[1],pred[2])
        for mapname,(xm,ym) in maps.items():
            key=(blob,mapname)
            if key not in cache:
                rec=J.fit_recal(*M.predict(m,xm),ym)
                median=pred[0]+sd*rec.med
                mase=(np.abs(ev.to_raw(median)-ev.to_raw(y))/ev.scale).mean((1,2))
                if name=='FP32':fp_mase[mapname]=float(mase.mean())
                original=None
                if mapname=='development' and name!='FP32':
                    p0,p1=[probabilities(pred,rec,y,ev,400,r) for r in [715,716]]
                    original=float(((p0-obs)*(p1-obs)).mean())
                draws={r:joint_nested(pred,rec,ev,SIZES,r) for r in RNGS}
                cache[key]=dict(mase=mase,draws=draws,original=original)
            z=cache[key];mase=float(z['mase'].mean())
            if name!='FP32' and mapname=='development':
                delta=abs(z['original']-record['observed_brier']);mdelta=abs(mase-record['mase'])
                assert delta<1e-6 and mdelta<1e-6,(name,delta,mdelta)
                replay.append(dict(name=name,score_error=delta,mase_error=mdelta))
            for r in RNGS:
                for size,p in z['draws'][r].items():
                    tag=f'{name}|{mapname}|{r}|{size}'
                    arrays[tag]=p.astype(np.float32)
                    rows.append(dict(dataset=dataset,seed=seed,name=name,arm=record['arm'],map=mapname,
                        mc_seed=r,samples=size,blob_sha256=blob,
                        frozen_selected=name==s['selected']['name'],
                        frozen_arm_selected=(name!='FP32' and name==s['arm_choices'][record['arm']]['selected']['name']),
                        original_feasible=(name=='FP32' or record['dmase_pct']<=2.),
                        map_specific_dmase_pct=100*(mase/fp_mase[mapname]-1),mase=mase,
                        fair=float(fair_brier(p,obs,size).mean()),plugin=float(((p-obs)**2).mean())))
            arrays[f'{name}|{mapname}|mase']=z['mase']
        print(dataset,seed,name,'seconds',round(time.time()-start,1),flush=True)
    for file,digest in frozen.items():assert sha(DEVELOP/file)==digest
    pd.DataFrame(rows).to_csv(dest.with_suffix('.csv'),index=False)
    np.savez_compressed(dest.with_suffix('.npz'),**arrays)
    meta=dict(dataset=dataset,seed=seed,candidates=len(s['candidates']),seconds=time.time()-start,
        source_sha256=sha(__file__),protocol_sha256=sha(PLAN),selection_sha256=sha(path),
        checkpoint_sha256=s['checkpoint_sha256'],all_selection_hashes=frozen,reproduction_checks=replay,
        input_sha256={str(p):sha(p) for p in [Path(__file__).with_name('review_mc.py'),Path(__file__).with_name('review_observed_refine_eval.py'),Path(__file__).with_name('jointeval.py'),checkfile]},
        accessed_roles=dict(validation=s['roles']['validation'],development_map=s['roles']['map'],final_calibration=ds['splits']['cal'].tolist()),
        output_sha256={dest.with_suffix(ext).name:sha(dest.with_suffix(ext)) for ext in ['.csv','.npz']},
        scope='Fixed validation targets only; no new model choice or test evaluation; all historical reuse retained')
    dest.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n');print('DONE',dataset,seed,round(time.time()-start,1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('seed',type=int,nargs='?');a=p.parse_args()
    if a.dataset=='check':check()
    else:assert a.dataset in C.DATASETS and a.seed in C.SEEDS;run(a.dataset,a.seed)
