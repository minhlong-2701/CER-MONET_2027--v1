"""Evaluate frozen refinements by executing their actual packed weight blobs."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS']:
    os.environ.setdefault(key,'1')
import argparse
import copy
import hashlib
import json
from pathlib import Path
import struct
import time
import numpy as np
import pandas as pd
import torch
import config as C
import data as D
import model as M
import quant as Q
import jointeval as J
import fresh_paths as P
from review_interaction import probabilities
from review_mc import fair_brier

DEVELOP=Path(C.RESULTS)/'review_refine_v2'
PRIOR=Path(C.RESULTS)/'review_interaction'
OUT=Path(C.RESULTS)/'review_refine_eval'

def load_blob(teacher,blob):
    m=copy.deepcopy(teacher);position=0
    with torch.no_grad():
        for name,layer in m.quant_layers():
            n=struct.unpack('<I',blob[position:position+4])[0]
            w,v=Q.unpack_layer(blob[position+4:position+4+n]);position+=4+n
            layer.weight.copy_(torch.tensor(w,dtype=torch.float32));layer.bias.copy_(torch.tensor(v[0],dtype=torch.float32))
            if name=='head_mu' and getattr(m,'anchor',None) is not None:
                m.a_p.copy_(torch.tensor(v[1],dtype=torch.float32));m.a_s.copy_(torch.tensor(v[2],dtype=torch.float32))
    assert position==len(blob);m.eval();return m

def choose(rows):
    feasible=[r for r in rows if r['dmase_pct']<=2.]
    return min(feasible or rows,key=lambda r:(r['teacher_error'],r['name'])),bool(feasible)

def run(a):
    start=time.time();M.set_determinism(a.seed);torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True);stem=OUT/f'{a.dataset}_s{a.seed}_test_p{a.path}'
    if stem.with_suffix('.json').exists():print('Preserving',stem,flush=True);return
    selection=DEVELOP/f'{a.dataset}_s{a.seed}_selection.json'
    digest=hashlib.sha256(selection.read_bytes()).hexdigest()
    assert digest==selection.with_suffix('.sha256').read_text().strip();sel=json.loads(selection.read_text())
    choices={'Refined@3':(sel['selected'],sel['feasible_point_accuracy'])}
    choices['Generic@3']=choose([r for r in sel['candidates'] if r['event_weight']==0])
    choices['Event@3']=choose([r for r in sel['candidates'] if r['event_weight']==10])
    previous=PRIOR/f'{a.dataset}_s{a.seed}_test_p{a.path}';old=json.loads(previous.with_suffix('.json').read_text())
    archive=previous.with_suffix('.npz');assert hashlib.sha256(archive.read_bytes()).hexdigest()==old['probability_archive_sha256']
    ds,mean,std,ev,_=P._setup(a.dataset);L=M.spec(a.dataset)['lookback'];sp=ds['splits']
    fd=P.fresh_ds(ds,old['sim_seed']) if a.dataset.startswith('synth') else ds
    xc,yc=D.windows(ds,sp['cal'],mean,std,L);x,y=D.windows(fd,sp['test'],mean,std,L)
    checkpoint=Path(C.CACHE)/'models'/f'{a.dataset}_s{a.seed}.pt'
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==sel['checkpoint_sha256']
    teacher=M.build(a.dataset,xc.shape[1],yc.shape[1],ds['Y'].shape[1]);teacher.load_state_dict(torch.load(checkpoint,weights_only=True));teacher.eval()
    obs=ev.indicators(ev.to_raw(y))
    with np.load(archive) as z:
        assert np.array_equal(z['origins'],sp['test']) and np.array_equal(z['observations'],obs)
        arrays={k:z[k] for k in z.files}
    rows=pd.read_csv(previous.with_suffix('.csv')).to_dict('records');cache={};provenance={}
    for name,(record,feasible) in choices.items():
        path=DEVELOP/record['blob_file'];blob=path.read_bytes();sha=hashlib.sha256(blob).hexdigest()
        assert sha==record['blob_sha256'];assert len(blob)==record['bytes']<=sel['budget']
        if sha not in cache:
            m=load_blob(teacher,blob);pred=M.predict(m,x);rec=J.fit_recal(*M.predict(m,xc),yc)
            p=probabilities(pred,rec,y,ev,1600,old['mc_seed']);sd=J.marg_sd(pred[1],pred[2])
            median=pred[0]+sd*rec.med;cover=(y>=pred[0]+sd*rec.lo)&(y<=pred[0]+sd*rec.hi)
            cache[sha]=dict(probs=p,plugin=((p-obs)**2).mean(1),fair=fair_brier(p,obs,1600).mean(1),
                mase=(np.abs(ev.to_raw(median)-ev.to_raw(y))/ev.scale).mean((1,2)),
                coverage_deviation=float(np.abs(cover.mean(0)-(1-C.ALPHA)).mean()))
        z=cache[sha]
        for key in ['probs','plugin','fair','mase']:arrays[name+'|'+key]=z[key]
        rows.append(dict(dataset=a.dataset,seed=a.seed,path=a.path,config=name,bytes=len(blob),
            plugin=float(z['plugin'].mean()),fair=float(z['fair'].mean()),mase=float(z['mase'].mean()),
            coverage_deviation=z['coverage_deviation'],validation_feasible=feasible))
        provenance[name]=dict(blob_sha256=sha,choice=record['name'],validation_feasible=feasible)
    np.savez_compressed(stem.with_suffix('.npz'),**arrays);pd.DataFrame(rows).to_csv(stem.with_suffix('.csv'),index=False)
    result=dict(args=vars(a),seconds=time.time()-start,selection_sha256=digest,
        prior_probability_sha256=old['probability_archive_sha256'],models=provenance,
        probability_archive_sha256=hashlib.sha256(stem.with_suffix('.npz').read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='Reused synthetic paths and real streams; frozen choices, actual packed execution; not independent confirmation')
    stem.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
    print(a.dataset,a.seed,a.path,'complete',round(time.time()-start,1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('seed',type=int);p.add_argument('path',type=int);run(p.parse_args())
