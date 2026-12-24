"""Analyze the planned observed-event comparisons and two mechanism ablations."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from review_interaction_eval import BASELINES as ORIGINAL_BASELINES
from review_observed_refine_eval import OUT, DEVELOP
BASELINES=ORIGINAL_BASELINES+["Interaction@3","Refined@3","Generic@3","Event@3","CalRefined@3","CalGeneric@3","CalFixed@3","CalRefit@3","ObsGeneric@3","ObsTeacher@3"]

REPS=10000

def bootstrap(X,synthetic):
    rng=np.random.default_rng(81231)
    if synthetic:
        # X: training seeds x independent paths; means over each complete path.
        s,p=X.shape;si=rng.integers(s,size=(REPS,s));pi=rng.integers(p,size=(REPS,p))
        return X[si[:,:,None],pi[:,None,:]].mean((1,2))
    s,n=X.shape;L=min(48,n);nb=int(np.ceil(n/L));length=np.full(nb,L);length[-1]=n-(nb-1)*L
    result=[]
    for start in range(0,REPS,64):
        k=min(64,REPS-start);si=rng.integers(s,size=(k,s));bi=rng.integers(0,n-L+1,size=(k,nb))
        means=X[si].mean(1);prefix=np.pad(np.cumsum(means,axis=1),((0,0),(1,0)))
        row=np.arange(k)[:,None]
        result.append((prefix[row,bi+length]-prefix[row,bi]).sum(1)/n)
    return np.concatenate(result)

def holm(p):
    p=np.asarray(p);order=np.argsort(p);adj=np.empty(len(p))
    adj[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    return adj

def main():
    rows=[];secondary=[];raw=[];sources={};validation={}
    for ds in ['synth_gauss','synth_t4','electricity','etth1']:
        paths=range(8) if ds.startswith('synth') else [-1];arrays={}
        for seed in range(5):
            for path in paths:
                stem=OUT/f'{ds}_s{seed}_test_p{path}'
                meta=json.loads(stem.with_suffix('.json').read_text())
                archive=stem.with_suffix('.npz')
                assert hashlib.sha256(archive.read_bytes()).hexdigest()==meta['probability_archive_sha256']
                sel=DEVELOP/f'{ds}_s{seed}_selection.json'
                assert hashlib.sha256(sel.read_bytes()).hexdigest()==meta['selection_sha256']
                prior=OUT.parent/'review_recal_refine_eval'/stem.with_suffix('.npz').name
                assert hashlib.sha256(prior.read_bytes()).hexdigest()==meta['prior_probability_sha256']
                for name,digest in meta['all_selection_hashes'].items():assert hashlib.sha256((DEVELOP/name).read_bytes()).hexdigest()==digest
                frozen=json.loads(sel.read_text())
                validation[f'{ds}_s{seed}']=dict(dataset=ds,seed=seed,
                    feasible=bool(frozen['feasible_point_accuracy']),
                    dmase_pct=frozen['selected']['dmase_pct'])
                with np.load(archive) as z:
                    arrays[seed,path]={k:z[k].astype(float) for k in z.files if k.endswith('|fair') or k.endswith('|plugin')}
                raw.append(pd.read_csv(stem.with_suffix('.csv')))
                sources[str(stem.name)]=meta['probability_archive_sha256']
        synthetic=ds.startswith('synth')
        for target,baseline in [('ObsSelected@3',b) for b in BASELINES]+[('ObsEvent@3','ObsGeneric@3'),('ObsEvent@3','ObsTeacher@3')]:
            if synthetic:
                X=np.array([[np.mean(arrays[s,k][target+'|fair']-arrays[s,k][baseline+'|fair']) for k in paths] for s in range(5)])
            else:X=np.stack([arrays[s,-1][target+'|fair']-arrays[s,-1][baseline+'|fair'] for s in range(5)])
            point=float(X.mean());boots=bootstrap(X,synthetic)
            p=float((1+np.sum(boots-point<=point))/(REPS+1))
            ordinary=float(np.mean([np.mean(z[target+'|plugin']-z[baseline+'|plugin']) for z in arrays.values()]))
            (rows if target=='ObsSelected@3' else secondary).append(dict(dataset=ds,target=target,baseline=baseline,diff_fair=point,
                lo=float(np.quantile(boots,.025)),hi=float(np.quantile(boots,.975)),p=p,
                diff_plugin=ordinary,seeds_better=int((X.mean(1)<0).sum())))
    df=pd.DataFrame(rows);assert len(df)==84
    df['p_holm_84']=holm(df.p);df['success']=(df.diff_fair<0)&(df.diff_plugin<0)&(df.p_holm_84<.05)
    # The original gate's six-comparison family is also reported, never substituted for the primary family.
    for ds in df.dataset.unique():
        mask=(df.dataset==ds)&df.baseline.isin(BASELINES[:6])
        df.loc[mask,'p_holm_original_six']=holm(df.loc[mask,'p'])
    df.to_csv(OUT/'comparisons.csv',index=False)
    sec=pd.DataFrame(secondary);assert len(sec)==8
    sec['p_holm_8']=holm(sec.p)
    sec['success']=(sec.diff_fair<0)&(sec.diff_plugin<0)&(sec.p_holm_8<.05)
    sec.to_csv(OUT/'mechanism_comparisons.csv',index=False)
    metrics=pd.concat(raw);metrics.to_csv(OUT/'all_test_metrics.csv',index=False)
    means=metrics.groupby(['dataset','config'])[['fair','plugin','mase','coverage_deviation','bytes']].mean().reset_index()
    means.to_csv(OUT/'metric_summary.csv',index=False)
    required=['HAWQ-MSE@3','Fisher-NLL@3','TQS-PTQ@3','CovPres@3']
    passed={ds:bool(g[g.baseline.isin(required)].success.all()) for ds,g in df.groupby('dataset')}
    success=any(passed[x] for x in ['synth_gauss','synth_t4']) and any(passed[x] for x in ['electricity','etth1'])
    assert len(sources)==90
    summary=dict(comparisons=84,secondary_comparisons=8,completed_evaluations=len(sources),required_baselines_pass_by_dataset=passed,
        original_goal_supported_in_followup=success,original_gate_unchanged=True,
        validation_point_accuracy=list(validation.values()),
        all_validation_point_accuracy_feasible=all(v['feasible'] for v in validation.values()),
        scope='Reused paths and real tests; development maps separate from final calibration in this study; historical split exposure retained; not independent confirmation',
        probability_hashes=sources,bootstrap_replicates=REPS,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(df.to_string(index=False));print(sec.to_string(index=False));print(json.dumps({k:v for k,v in summary.items() if k!='probability_hashes'},indent=2))

if __name__=='__main__':main()
