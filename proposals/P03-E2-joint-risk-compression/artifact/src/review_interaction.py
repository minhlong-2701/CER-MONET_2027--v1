"""Interaction-aware event allocation, developed only on validation data.

Whole-configuration search replaces additive single-layer predictions. Two
independent ensemble estimates give an unbiased squared teacher-probability
difference (common random numbers only within each pair). Chronologically later
validation data rerank the shortlist with larger ensembles and new RNG seeds.
No test arrays are constructed by the development command.
"""
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS"):
    os.environ.setdefault(v,"1")
import argparse
from pathlib import Path
import hashlib
import json
import time
import numpy as np
import torch
import alloc as A
import config as C
import data as D
import model as M
import quant as Q
import jointeval as J
import fresh_paths as P

OUT=Path(C.RESULTS)/"review_interaction"


def probabilities(pred,rec,y,ev,samples,seed):
    old=C.CRN_SEED
    try:
        C.CRN_SEED=seed
        return J.evaluate(pred,rec,"marg",y,ev,S=samples,full=False,chunk=64)["probs"]
    finally:C.CRN_SEED=old


def neighbors(bits,shapes,budget):
    idx=[C.TIERS.index(b) for b in bits];candidates=set()
    for i in range(len(bits)):
        for sign in (-1,1):
            ni=idx[i]+sign
            if 0<=ni<len(C.TIERS):
                b=list(bits);b[i]=C.TIERS[ni]
                if Q.model_bytes(shapes,b)<=budget:candidates.add(tuple(b))
    for i in range(len(bits)):
        if idx[i]==0:continue
        for j in range(len(bits)):
            if j==i or idx[j]==len(C.TIERS)-1:continue
            b=list(bits);b[i]=C.TIERS[idx[i]-1];b[j]=C.TIERS[idx[j]+1]
            if Q.model_bytes(shapes,b)<=budget:candidates.add(tuple(b))
    return sorted(candidates)


def develop(args):
    t0=time.time();torch.set_num_threads(1);M.set_determinism(args.seed)
    OUT.mkdir(parents=True,exist_ok=True);dest=OUT/f"{args.dataset}_s{args.seed}_selection.json"
    if dest.exists():
        print(f"Preserving existing frozen development selection {dest}");return
    ds,mean,std,ev,_=P._setup(args.dataset);sp=ds["splits"];L=M.spec(args.dataset)["lookback"]
    Xcal,Ycal=D.windows(ds,sp["cal"],mean,std,L)
    sel=sp["sel"];middle=len(sel)//2
    # Fixed origin subsamples, taken before model evaluation.
    oa=sel[:middle][np.linspace(0,middle-1,min(128,middle),dtype=int)]
    nb=len(sel)-middle;ob=sel[middle:][np.linspace(0,nb-1,min(256,nb),dtype=int)]
    X0,Y0=D.windows(ds,oa,mean,std,L);X1,Y1=D.windows(ds,ob,mean,std,L)
    checkpoint=Path(C.CACHE)/"models"/f"{args.dataset}_s{args.seed}.pt"
    model=M.build(args.dataset,Xcal.shape[1],Ycal.shape[1],ds["Y"].shape[1])
    model.load_state_dict(torch.load(checkpoint,weights_only=True));model.eval()
    # Metadata contains validation-derived sensitivities/configurations. No test
    # scores or test predictions are read by this algorithm.
    metadata_path=Path(C.RESULTS)/"raw"/f"{args.dataset}_s{args.seed}_sel_light.json"
    metadata=json.loads(metadata_path.read_text())
    shapes=Q.layer_shapes(model);budget=int(metadata["budgets"]["3"])
    fp_rec=J.fit_recal(*M.predict(model,Xcal),Ycal)
    fps=[M.predict(model,x) for x in (X0,X1)]
    settings=[(X0,Y0,256,(401,402)),(X1,Y1,800,(403,404))]
    teachers=[]
    for pred,(_,y,n,seeds) in zip(fps,settings):
        teachers.append([probabilities(pred,fp_rec,y,ev,n,s) for s in seeds])
    fp_mase=[]
    for pred,(_,y,_,_) in zip(fps,settings):
        median=pred[0]+J.marg_sd(pred[1],pred[2])*fp_rec.med
        fp_mase.append(float((np.abs(ev.to_raw(median)-ev.to_raw(y))/ev.scale).mean()))
    cache={};rec_cache={};allrows=[]
    def score(bits,part):
        key=(tuple(bits),part)
        if key in cache:return cache[key]
        qm=Q.quantised_model(model,bits)
        if tuple(bits) not in rec_cache:
            rec_cache[tuple(bits)]=J.fit_recal(*M.predict(qm,Xcal),Ycal)
        rec=rec_cache[tuple(bits)];x,y,n,seeds=settings[part];pred=M.predict(qm,x)
        ps=[probabilities(pred,rec,y,ev,n,s) for s in seeds]
        delta=[p-f for p,f in zip(ps,teachers[part])]
        teacher=float((delta[0]*delta[1]).mean())
        median=pred[0]+J.marg_sd(pred[1],pred[2])*rec.med
        mase=float((np.abs(ev.to_raw(median)-ev.to_raw(y))/ev.scale).mean())
        cov=float(np.abs(((y>=pred[0]+J.marg_sd(pred[1],pred[2])*rec.lo)&
                          (y<=pred[0]+J.marg_sd(pred[1],pred[2])*rec.hi)).mean(0)-(1-C.ALPHA)).mean())
        row=dict(bits=list(bits),part=part,teacher_error=teacher,mase=mase,coverage_deviation=cov,
                 bytes=Q.model_bytes(shapes,bits),dmase_pct=100*(mase/fp_mase[part]-1))
        cache[key]=row;allrows.append(row);return row
    starts={tuple([3]*len(shapes))}
    for name,bits in metadata["configs"].items():
        if name.endswith("@3") and Q.model_bytes(shapes,bits)<=budget:starts.add(tuple(bits))
    costs=np.array([[Q.layer_bytes(s,b) for b in C.TIERS] for s in shapes])
    for method in ("JERA-T","JERA","KL-Pres"):
        indices=A.mckp(np.array(metadata["tables"][method]),costs,budget,unit=1)
        starts.add(tuple(C.TIERS[k] for k in indices))
    for b in sorted(starts):score(b,0)
    best=min(starts,key=lambda b:(score(b,0)["teacher_error"],b));trace=[]
    for step in range(4):
        candidates=neighbors(best,shapes,budget)
        for b in candidates:score(b,0)
        winner=min([best]+candidates,key=lambda b:(score(b,0)["teacher_error"],b))
        trace.append(dict(step=step,before=list(best),after=list(winner),score=score(winner,0)["teacher_error"]))
        print(args.dataset,args.seed,"step",step,"configs",len(cache),"score",score(winner,0)["teacher_error"],flush=True)
        if winner==best:break
        best=winner
    ranked=sorted([b for b,p in cache if p==0],key=lambda b:(score(b,0)["teacher_error"],b))
    shortlist=sorted(set(ranked[:8])|starts)
    validation=[score(b,1) for b in shortlist]
    feasible=[r for r in validation if r["dmase_pct"]<=2.]
    chosen=min(feasible or validation,key=lambda r:(r["teacher_error"],r["bits"]))
    assert Q.verify_roundtrip(model,chosen["bits"])<=budget
    result=dict(dataset=args.dataset,seed=args.seed,budget=budget,selected=chosen,
        feasible_point_accuracy=bool(feasible),shortlist=validation,search_trace=trace,all_candidates=allrows,
        search_origins=oa.tolist(),validation_origins=ob.tolist(),seconds=time.time()-t0,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        validation_metadata_sha256=hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
        status="validation-only selection frozen before this method's test evaluation",
        limitations="Existing training/real test streams were used in prior research; new method confirmation still required")
    dest.write_text(json.dumps(result,indent=2)+"\n")
    dest.with_suffix(".sha256").write_text(hashlib.sha256(dest.read_bytes()).hexdigest()+"\n")
    print(args.dataset,args.seed,"selected",chosen,"seconds",time.time()-t0,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("dataset");p.add_argument("seed",type=int);develop(p.parse_args())
