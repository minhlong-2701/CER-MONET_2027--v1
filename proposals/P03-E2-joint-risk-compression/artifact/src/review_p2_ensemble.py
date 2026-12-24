"""Full original-P2 finite-ensemble audit, separate from immutable P2 outputs."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import argparse,datetime,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from scipy.special import ndtr
from scipy.stats import binom
import config as C
import data as D
import model as M
import quant as Q
import jointeval as J
import fresh_paths as P
import review_mc as MC
import tune_base as T
ROOT=Path(C.ROOT);OUT=ROOT/'results/review_p2_ensemble';PLAN=ROOT/'protocols/review_p2_ensemble.md';FREEZE=OUT/'inputs_frozen.json'
STREAMS=[0,9001,9002];SAMPLES=400;CHUNK=256
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def independent_events(raw,ev):
    agg=np.sum(raw*ev.w,axis=-1);out=[]
    for cap in ev.caps:
        for h in range(C.HORIZON):out.append(agg[...,h]>cap)
    for k in ev.ks:
        for h in range(C.HORIZON):out.append(np.count_nonzero(raw[...,h,:]>ev.tau,axis=-1)>=k)
    out.append(np.max(agg,axis=-1)>ev.caps[1]);return np.stack(out,axis=-1)
def independent_single(raw,qs):return np.concatenate([(raw>q).reshape(*raw.shape[:-2],-1) for q in qs],axis=-1)
def exact(pred,rec,ev,qs,bins=None):
    if isinstance(rec,P.CondRecal):
        out=np.empty((len(pred[0]),3*pred[0].shape[1]))
        for b,r in enumerate(rec.r):
            use=bins==b
            if use.any():out[use]=MC.exact_single_probs(tuple(x[use] for x in pred),r,ev,qs)
        return out
    return MC.exact_single_probs(pred,rec,ev,qs)
def map_checks(rec):
    result=[]
    for r in rec.r if isinstance(rec,P.CondRecal) else [rec]:
        inc=float(np.diff(r.q,axis=1).min());assert inc>0 and r.slo.min()>0 and r.shi.min()>0
        zz=np.broadcast_to(r.g[:,None],(len(r.g),len(r.q)));err=float(np.max(np.abs(r.map(zz)-r.q.T)));assert err<1e-9
        result.append(dict(min_increment=inc,knot_inverse_error=err,q_sha256=digest(r.q),level_sha256=digest(r.lev),lower_slope_sha256=digest(r.slo),upper_slope_sha256=digest(r.shi)))
    return result
def score_arrays(joint,single,exact_single,oj,om,pj,ps):
    rows=[]
    for stream,cj in joint.items():
        p=cj.astype(np.float64)/SAMPLES;bias=p*(1-p)/(SAMPLES-1)
        row=dict(stream=stream,brier=float(((p-oj)**2).mean()),brier_fair=float((((p-oj)**2)-bias).mean()),sq=float(((p-pj)**2).mean()),sq_fair=float((((p-pj)**2)-bias).mean()),joint_bias=float(bias.mean()))
        if stream==0:
            pm=single.astype(np.float64)/SAMPLES;mb=pm*(1-pm)/(SAMPLES-1)
            row.update(brier_m=float(((pm-om)**2).mean()),brier_m_fair=float((((pm-om)**2)-mb).mean()),sq_m=float(((pm-ps)**2).mean()),sq_m_fair=float((((pm-ps)**2)-mb).mean()),single_bias=float(mb.mean()),brier_m_exact=float(((exact_single-om)**2).mean()),sq_m_exact=float(((exact_single-ps)**2).mean()))
            # Reproduce the original float32 scoring arithmetic, separately from the corrected float64 score.
            p32=cj.astype(np.float32)/SAMPLES;m32=single.astype(np.float32)/SAMPLES
            row['legacy_float32']=dict(brier=float(((p32-oj.astype(np.float32))**2).mean()),sq=float(((p32-pj)**2).mean()),brier_m=float(((m32-om.astype(np.float32))**2).mean()),sq_m=float(((m32-ps)**2).mean()))
        rows.append(row)
    return rows
def evaluate_variant(pred,rec,y,ev,qs,pj,ps,bins=None,cop_from=None):
    mu,F,diag=pred;cop=pred if cop_from is None else cop_from;sd=J.marg_sd(F,diag);W=len(mu)
    joint={s:np.empty((W,len(ev.names)),dtype=np.uint16) for s in STREAMS};single=np.empty((W,3*mu.shape[1]),dtype=np.uint16)
    for lo in range(0,W,CHUNK):
        hi=min(lo+CHUNK,W);sl=slice(lo,hi);fc,dc=cop[1][sl],cop[2][sl]
        for stream in STREAMS:
            if stream==0:z=J.model_scores(fc,dc,lo//CHUNK,SAMPLES)
            else:
                rng=np.random.default_rng([C.CRN_SEED,stream,lo//CHUNK]);e1=rng.standard_normal((hi-lo,SAMPLES,fc.shape[2]));e2=rng.standard_normal((hi-lo,SAMPLES,fc.shape[1]))
                z=(np.einsum('wdr,wsr->wsd',fc,e1)+np.sqrt(dc)[:,None,:]*e2)/J.marg_sd(fc,dc)[:,None,:]
            mapped=P._map(rec,z,None if bins is None else bins[sl]);raw=ev.to_raw(mu[sl,None,:]+sd[sl,None,:]*mapped)
            events=ev.indicators(raw);alternate=independent_events(raw,ev);assert np.array_equal(events,alternate)
            joint[stream][sl]=np.sum(events,axis=1)
            if stream==0:
                events=P.single_ind(raw,qs);assert np.array_equal(events,independent_single(raw,qs));single[sl]=np.sum(events,axis=1)
    yr=ev.to_raw(y);oj=ev.indicators(yr);om=P.single_ind(yr,qs)
    assert np.array_equal(oj,independent_events(yr,ev)) and np.array_equal(om,independent_single(yr,qs))
    exact_single=exact(pred,rec,ev,qs,bins);assert np.isfinite(exact_single).all() and exact_single.min()>=0 and exact_single.max()<=1
    return dict(joint=joint,single=single,exact=exact_single,oj=oj,om=om,rows=score_arrays(joint,single,exact_single,oj,om,pj,ps),map_checks=map_checks(rec),prediction_sha256=[digest(x) for x in pred],copula_sha256=[digest(x) for x in cop[1:]])
def preflight():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(1);checks=0;maxerr=0.
    for n in [2,3,10,400]:
        for prob in [0.,.01,.2,.5,.97,1.]:
            k=np.arange(n+1);mass=binom.pmf(k,n,prob);ph=k/n
            for target in [0.,.13,.7,1.]:
                observed=float(np.sum(mass*((ph-target)**2-ph*(1-ph)/(n-1))));err=abs(observed-(prob-target)**2);assert err<1e-12;maxerr=max(err,maxerr);checks+=1
    rng=np.random.default_rng(41817);ds,mean,std,ev,qs=P._setup('synth_gauss');dim=C.HORIZON*len(mean);w=7
    pred=(rng.normal(size=(w,dim)).astype(np.float32),rng.normal(size=(w,dim,3)).astype(np.float32),np.exp(rng.normal(size=(w,dim))).astype(np.float32))
    rec=J.Recal(rng.normal(size=(700,dim)));y=rng.normal(size=(w,dim)).astype(np.float32);pj=np.full((w,len(ev.names)),.13,np.float32);ps=np.full((w,3*dim),.17,np.float32)
    o=evaluate_variant(pred,rec,y,ev,qs,pj,ps);legacy=P.ev_all(pred,rec,y,ev,qs,pj,ps,full=False)
    assert all(o['rows'][0]['legacy_float32'][k]==legacy[k] for k in legacy)
    # Scalar bisection of the forward map independently verifies inverse probabilities at actual thresholds.
    thresholds=np.tile((qs-ev.mean)/ev.std,(1,C.HORIZON));sd=J.marg_sd(pred[1],pred[2]);targets=(thresholds[None]-pred[0][:,None,:])/sd[:,None,:]
    lo=np.full_like(targets,-60.);hi=np.full_like(targets,60.)
    for _ in range(70):
        mid=(lo+hi)/2;below=rec.map(mid)<targets;lo=np.where(below,mid,lo);hi=np.where(below,hi,mid)
    inverse=(1-ndtr((lo+hi)/2)).reshape(w,-1);inverse_error=float(np.max(np.abs(inverse-o['exact'])));assert inverse_error<1e-10
    # Conditional map and dependence-only routes use the same independent construction.
    pc=(rng.normal(size=(90,dim)).astype(np.float32),rng.normal(size=(90,dim,3)).astype(np.float32),np.ones((90,dim),np.float32));yc=rng.normal(size=(90,dim)).astype(np.float32);cond=P.CondRecal(pc,yc,np.arange(90)%3);bins=np.arange(w)%3
    oc=evaluate_variant(pred,cond,y,ev,qs,pj,ps,bins);lc=P.ev_all(pred,cond,y,ev,qs,pj,ps,bins=bins,full=False);assert all(oc['rows'][0]['legacy_float32'][k]==lc[k] for k in lc)
    cop=(pred[0],pred[1]*.8,pred[2]*1.1);od=evaluate_variant(pred,rec,y,ev,qs,pj,ps,cop_from=cop);ld=P.ev_all(pred,rec,y,ev,qs,pj,ps,cop_from=cop,full=False);assert all(od['rows'][0]['legacy_float32'][k]==ld[k] for k in ld)
    write(OUT/'preflight.json',dict(passed=True,source_sha256=sha(__file__),protocol_sha256=sha(PLAN),binomial_cases=checks,max_fair_score_error=maxerr,max_inverse_error=inverse_error,legacy_plugin_bit_exact=True,independent_event_constructions=True,conditional_and_dependence_checked=True))
    print('PREFLIGHT',checks,'binomial cases; inverse error',inverse_error,flush=True)
def freeze():
    pre=json.loads((OUT/'preflight.json').read_text());assert pre['passed'] and pre['source_sha256']==sha(__file__) and pre['protocol_sha256']==sha(PLAN)
    files={Path(__file__),PLAN,OUT/'preflight.json',ROOT/'gates.json',ROOT/'protocols/P2_fresh_paths.md'}
    files.update(Path(m.__file__) for m in [C,D,M,Q,J,P,MC,T])
    for ds in P.SIM_BASE:
        for seed in C.SEEDS:
            files.add(Path(C.CACHE)/'models'/f'{ds}_s{seed}.pt');files.add(Path(P.RAW)/f'{ds}_s{seed}_test.json')
            for k in range(12):files.add(Path(P.GDIR)/f'{ds}_k{k}_s{seed}.pt')
        for path in range(20):files.add(Path(P.RAW)/f'p2_{ds}_p{path}.json');files.add(Path(C.CACHE)/f'truthP2_{ds}_p{path}.npz')
    hashes={str(p):sha(p) for p in sorted(files)}
    if FREEZE.exists():assert json.loads(FREEZE.read_text())['inputs']==hashes;print('Preserving input freeze');return
    write(FREEZE,dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),inputs=hashes,scope='All original P2 models, truth caches, outputs, protocols and audit sources before full audit execution'));print('FROZEN',len(hashes),'files',flush=True)
def run(a):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);start=time.time();stem=OUT/f'{a.dataset}_p{a.path}_s{a.seed}'
    if stem.with_suffix('.json').exists():print('Preserving',stem,flush=True);return
    frozen=json.loads(FREEZE.read_text());assert frozen['inputs'][str(Path(__file__))]==sha(__file__) and frozen['inputs'][str(PLAN)]==sha(PLAN)
    used={};record_input=lambda p:used.update({str(p):sha(p)})
    for m in [C,D,M,Q,J,P,MC,T]:record_input(m.__file__)
    oldpath=Path(P.RAW)/f'p2_{a.dataset}_p{a.path}.json';metapath=Path(P.RAW)/f'{a.dataset}_s{a.seed}_test.json';truthpath=Path(C.CACHE)/f'truthP2_{a.dataset}_p{a.path}.npz'
    for p in [oldpath,metapath,truthpath]:record_input(p)
    original=json.loads(oldpath.read_text());meta=json.loads(metapath.read_text());ds,mean,std,ev,qs=P._setup(a.dataset);sp=ds['splits'];fd=P.fresh_ds(ds,P.SIM_BASE[a.dataset]+a.path);orig=sp['test'];truth=np.load(truthpath);pj,ps=truth['pj'],truth['ps'];assert len(orig)==original['n_origins']==len(pj)
    windows={L:(D.windows(ds,sp['cal'],mean,std,L),D.windows(fd,orig,mean,std,L)) for L in [48,168]};edges=np.quantile(ds['c'][sp['cal']],[1/3,2/3]);bcal=np.digitize(ds['c'][sp['cal']],edges);bte=np.digitize(fd['c'][orig],edges)
    arrays={'deployed|origins':orig,'grid|origins':orig[::4],'deployed|truth_joint':pj,'deployed|truth_single':ps,'grid|truth_joint':pj[::4],'grid|truth_single':ps[::4]};records=[];max_replay=0.
    def save(block,name,pred,rec,y,indices,old,bins=None,cop=None):
        nonlocal max_replay
        out=evaluate_variant(pred,rec,y,ev,qs,pj[indices],ps[indices],bins,cop);tag=block+'|'+name
        replay={k:abs(out['rows'][0]['legacy_float32'][k]-old[k]) for k in ['brier','sq','brier_m','sq_m']};maximum=max(replay.values());max_replay=max(max_replay,maximum);assert maximum<=2e-7,(tag,replay)
        for stream,count in out['joint'].items():arrays[tag+f'|joint_{stream}']=count
        arrays[tag+'|single_0']=out['single'];arrays[tag+'|single_exact']=out['exact']
        prefix='deployed' if block=='deployed' else 'grid';arrays[prefix+'|observed_joint']=out['oj'];arrays[prefix+'|observed_single']=out['om']
        records.append(dict(block=block,config=name,windows=len(y),scores=out['rows'],map_checks=out['map_checks'],prediction_sha256=out['prediction_sha256'],copula_sha256=out['copula_sha256'],legacy_replay_errors=replay))
        print(a.dataset,a.path,a.seed,tag,round(time.time()-start,1),flush=True)
    with torch.inference_mode():
        L=M.spec(a.dataset)['lookback'];(xc,yc),(xt,yt)=windows[L];checkpoint=Path(C.CACHE)/'models'/f'{a.dataset}_s{a.seed}.pt';record_input(checkpoint)
        model=M.build(a.dataset,xc.shape[1],yc.shape[1],len(mean));model.load_state_dict(torch.load(checkpoint,weights_only=True));model.eval();preds={};old=original['deployed'][str(a.seed)]
        for name in P.DEPLOYED:
            qm=Q.quantised_model(model,meta['configs'][name]);preds[name]=M.predict(qm,xt);pc=M.predict(qm,xc);rec=J.fit_recal(*pc,yc)
            save('deployed',name,preds[name],rec,yt,slice(None),old[name])
            if name in ['FP32','U3']:save('deployed',name+'|cond',preds[name],P.CondRecal(pc,yc,bcal),yt,slice(None),old[name+'|cond'],bins=bte)
            if name=='FP32':fp_rec=rec
        for name in P.DEP_CFGS:save('deployed',name+'|dep',preds['FP32'],fp_rec,yt,slice(None),old[name+'|dep'],cop=preds[name])
        ix=np.arange(0,len(orig),4)
        for k,spec in enumerate(T.GRID):
            (xc,yc),(xt,yt)=windows[spec['lookback']];checkpoint=Path(P.GDIR)/f'{a.dataset}_k{k}_s{a.seed}.pt';record_input(checkpoint);model=P.load_grid(a.dataset,k,a.seed,xc.shape[1],yc.shape[1],len(mean));preds={};old=original['grid'][f'k{k}_s{a.seed}'];block=f'grid{k}'
            for name,al in [('FP32',None),('U3',[3]*len(model.quant_layers()))]:
                qm=model if al is None else Q.quantised_model(model,al);preds[name]=M.predict(qm,xt[ix]);rec=J.fit_recal(*M.predict(qm,xc),yc);save(block,name,preds[name],rec,yt[ix],ix,old[name])
                if name=='FP32':fp_rec=rec
            save(block,'U3|dep',preds['FP32'],fp_rec,yt[ix],ix,old['U3|dep'],cop=preds['U3'])
    assert len(records)==44
    for p,h in used.items():assert frozen['inputs'][p]==h,(p,'changed input')
    np.savez_compressed(stem.with_suffix('.npz'),**arrays)
    write(stem.with_suffix('.json'),dict(args=vars(a),records=records,source_sha256=sha(__file__),protocol_sha256=sha(PLAN),freeze_sha256=sha(FREEZE),inputs=used,output_sha256=sha(stem.with_suffix('.npz')),maximum_legacy_replay_error=max_replay,seconds=time.time()-start,scope='Full-scope post-hoc finite-ensemble audit; no fitted model or original gate changed'))
    print('COMPLETE',stem.name,'seconds',round(time.time()-start,1),'max replay error',max_replay,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['check','freeze','run']);p.add_argument('dataset',nargs='?');p.add_argument('path',type=int,nargs='?');p.add_argument('--seed',type=int,default=0);a=p.parse_args()
    preflight() if a.command=='check' else freeze() if a.command=='freeze' else run(a)
