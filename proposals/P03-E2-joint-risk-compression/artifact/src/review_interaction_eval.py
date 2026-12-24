"""Evaluate frozen interaction-aware allocations; never select on test results.

Fresh synthetic paths use seeds 51000--51007 / 52000--52007. Real streams
remain reused, hence exploratory. The original gates/results are immutable.
"""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(v,'1')
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import config as C
import data as D
import model as M
import quant as Q
import jointeval as J
import fresh_paths as P
from review_mc import fair_brier
from review_interaction import probabilities

OUT=Path(C.RESULTS)/'review_interaction'
BASELINES=['U3','HAWQ-MSE@3','Fisher-NLL@3','TQS-PTQ@3','CovPres@3','KL-Pres@3',
           'HAWQ-NLL@3','HAWQ-MSE+G@3','TQS-MCKP@3','JERA@3','JERA-T@3']
SAMPLES=1600

def run(a):
    start=time.time();torch.set_num_threads(1);M.set_determinism(a.seed)
    src=OUT/f'{a.dataset}_s{a.seed}_selection.json'
    digest=hashlib.sha256(src.read_bytes()).hexdigest()
    assert digest==src.with_suffix('.sha256').read_text().strip()
    selected=json.loads(src.read_text())
    stem=OUT/f'{a.dataset}_s{a.seed}_test_p{a.path}'
    if stem.with_suffix('.json').exists():
        print('Preserving completed evaluation',stem,flush=True);return
    ds,mean,std,ev,_=P._setup(a.dataset);sp=ds['splits']
    if a.dataset.startswith('synth'):
        assert 0<=a.path<8
        sim_seed=(51000 if a.dataset=='synth_gauss' else 52000)+a.path
        fd=P.fresh_ds(ds,sim_seed)
    else:
        assert a.path==-1
        sim_seed=None;fd=ds
    origins=sp['test'];L=M.spec(a.dataset)['lookback']
    xc,yc=D.windows(ds,sp['cal'],mean,std,L);x,y=D.windows(fd,origins,mean,std,L)
    ckpt=Path(C.CACHE)/'models'/f'{a.dataset}_s{a.seed}.pt'
    assert hashlib.sha256(ckpt.read_bytes()).hexdigest()==selected['checkpoint_sha256']
    model=M.build(a.dataset,xc.shape[1],yc.shape[1],ds['Y'].shape[1])
    model.load_state_dict(torch.load(ckpt,weights_only=True));model.eval()
    raw=Path(C.RESULTS)/'raw'
    meta=json.loads((raw/f'{a.dataset}_s{a.seed}_sel_light.json').read_text())
    extra=json.loads((raw/f'{a.dataset}_s{a.seed}_extra.json').read_text())
    configs={**meta['configs'],**extra['configs'],'Interaction@3':selected['selected']['bits']}
    shapes=Q.layer_shapes(model);arrays={'origins':origins};rows=[];cache={}
    obs=ev.indicators(ev.to_raw(y));arrays['observations']=obs
    # One independent evaluation ensemble; common variates across configurations.
    # Fixed seed independent of the development ensembles; path-specific streams.
    mc_seed=61000+max(a.path,0)
    for name in ['FP32',*BASELINES,'Interaction@3']:
        bits=tuple(configs[name]);actual=Q.model_bytes(shapes,bits)
        if name!='FP32':assert actual<=selected['budget']
        if bits not in cache:
            qm=Q.quantised_model(model,bits);pred=M.predict(qm,x)
            rec=J.fit_recal(*M.predict(qm,xc),yc)
            p=probabilities(pred,rec,y,ev,SAMPLES,mc_seed)
            sd=J.marg_sd(pred[1],pred[2]);median=pred[0]+sd*rec.med
            cover=(y>=pred[0]+sd*rec.lo)&(y<=pred[0]+sd*rec.hi)
            cache[bits]=dict(probs=p,plugin=((p-obs)**2).mean(1),
                fair=fair_brier(p,obs,SAMPLES).mean(1),
                mase=(np.abs(ev.to_raw(median)-ev.to_raw(y))/ev.scale).mean((1,2)),
                coverage_deviation=float(np.abs(cover.mean(0)-(1-C.ALPHA)).mean()))
        z=cache[bits]
        for key in ['probs','plugin','fair','mase']:arrays[f'{name}|{key}']=z[key]
        rows.append(dict(dataset=a.dataset,seed=a.seed,path=a.path,config=name,bytes=actual,
            plugin=float(z['plugin'].mean()),fair=float(z['fair'].mean()),
            mase=float(z['mase'].mean()),coverage_deviation=z['coverage_deviation']))
    np.savez_compressed(str(stem)+'.npz',**arrays)
    pd.DataFrame(rows).to_csv(stem.with_suffix('.csv'),index=False)
    stem.with_suffix('.json').write_text(json.dumps(dict(args=vars(a),sim_seed=sim_seed,
        samples=SAMPLES,mc_seed=mc_seed,n_origins=len(origins),selection_sha256=digest,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        probability_archive_sha256=hashlib.sha256(Path(str(stem)+'.npz').read_bytes()).hexdigest(),
        configs={k:configs[k] for k in ['FP32',*BASELINES,'Interaction@3']},
        seconds=time.time()-start,scope='fresh simulation paths conditional on existing training fits; reused real test streams'),indent=2)+'\n')
    print(a.dataset,a.seed,a.path,'complete',round(time.time()-start,1),'seconds',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('seed',type=int);p.add_argument('path',type=int)
    run(p.parse_args())
