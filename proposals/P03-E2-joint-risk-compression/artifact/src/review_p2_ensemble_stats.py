"""Full P2 estimator sensitivity through the original, unchanged inference rules."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import contextlib,copy,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
import config as C
import fresh_paths as P
ROOT=Path(C.ROOT);AUDIT=ROOT/'results/review_p2_ensemble';OUT=ROOT/'results/review_p2_ensemble_stats'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def bootstrap_indices():
    rng=np.random.default_rng(5);ip=[];iseed=[]
    for _ in range(2000):ip.append(rng.integers(0,20,20));iseed.append(rng.integers(0,5,5))
    return np.asarray(ip),np.asarray(iseed)
def bootstrap_means(V):
    ip,iseed=bootstrap_indices();return V[ip[:,:,None],iseed[:,None,:]].mean(axis=(1,2))
def alternate_boot(V,level=.95):
    values=bootstrap_means(V)
    return np.quantile(values,[(1-level)/2,1-(1-level)/2])
def aggregate():
    OUT.mkdir(exist_ok=True);inputs={};records={};maximum=0.;max_score=0.;original={};array_bytes=0
    def collect(p):inputs[str(p)]=sha(p)
    freeze=AUDIT/'inputs_frozen.json';collect(freeze);f=json.loads(freeze.read_text())
    for p,digest in f['inputs'].items():assert sha(p)==digest
    for ds in P.SIM_BASE:
        for path in range(20):
            op=ROOT/'results/raw'/f'p2_{ds}_p{path}.json';original[(ds,path)]=json.loads(op.read_text());collect(op)
            for seed in range(5):
                stem=f'{ds}_p{path}_s{seed}';p=AUDIT/(stem+'.json');vp=AUDIT/'verification'/(stem+'.json');z=AUDIT/(stem+'.npz')
                d=json.loads(p.read_text());v=json.loads(vp.read_text());assert v['passed'] and v['record_sha256']==sha(p) and d['output_sha256']==v['array_sha256']==sha(z)
                assert v['source_sha256']==sha(ROOT/'src/review_p2_ensemble_verify.py') and d['source_sha256']==sha(ROOT/'src/review_p2_ensemble.py') and d['freeze_sha256']==sha(freeze)
                assert len(d['records'])==44 and v['variant_records']==44
                records[(ds,path,seed)]={(r['block'],r['config']):r for r in d['records']};maximum=max(maximum,d['maximum_legacy_replay_error']);max_score=max(max_score,v['maximum_score_error']);array_bytes+=z.stat().st_size
                for q in [p,vp,z]:collect(q)
    # Every audit view is written to a separate tree; the original raw/result files are read-only.
    views=[('archived',None,None),('replay_plugin',0,'plugin'),('fair_mc',0,'mc'),('fair_exact_0',0,'exact'),('fair_exact_9001',9001,'exact'),('fair_exact_9002',9002,'exact')]
    decisions={};frames=[];max_boot_error=0.;boot_checks=0;ratio_checks=0;ratio_max_relative_error=0.
    for label,stream,mode in views:
        target=OUT/label;raw=target/'raw';raw.mkdir(parents=True,exist_ok=True)
        for (ds,path),old in original.items():
            new=copy.deepcopy(old)
            if mode is not None:
                for seed in range(5):
                    for (block,name),r in records[(ds,path,seed)].items():
                        destination=new['deployed'][str(seed)][name] if block=='deployed' else new['grid'][f"k{block.removeprefix('grid')}_s{seed}"][name]
                        s=next(x for x in r['scores'] if x['stream']==stream);legacy=r['scores'][0];assert legacy['stream']==0
                        if mode=='plugin':destination.update(s['legacy_float32'])
                        else:
                            destination['brier']=s['brier_fair'];destination['sq']=s['sq_fair']
                            suffix='fair' if mode=='mc' else 'exact'
                            destination['brier_m']=legacy['brier_m_'+suffix];destination['sq_m']=legacy['sq_m_'+suffix]
            (raw/f'p2_{ds}_p{path}.json').write_text(json.dumps(new,indent=1)+'\n')
        before_results,before_raw=C.RESULTS,P.RAW
        assert target.resolve()!=Path(before_results).resolve() and raw.resolve()!=Path(before_raw).resolve()
        try:
            C.RESULTS=str(target);P.RAW=str(raw)
            with (target/'aggregation.log').open('w') as log,contextlib.redirect_stdout(log):P.aggregate()
        finally:C.RESULTS=before_results;P.RAW=before_raw
        summary=json.loads((target/'fresh_paths.json').read_text());decisions[label]=summary['decisions'];frame=pd.read_csv(target/'fresh_paths.csv');frame['view']=label;frames.append(frame)
        # Independent vectorized resampling checks every additive Brier/squared-error contrast,
        # including the original 97.5% dependence contrast. Ratios are audited separately below.
        for ds in P.SIM_BASE:
            objs=[json.loads((raw/f'p2_{ds}_p{path}.json').read_text()) for path in range(20)]
            def matrix(block,name,key):
                return np.array([[o['deployed'][str(s)][name][key] if block=='deployed' else o['grid'][f'k{block}_s{s}'][name][key] for s in range(5)] for o in objs])
            checks=[]
            for name in P.DEPLOYED[1:]:
                for quantity,key in [('R_x1e4','brier'),('T_x1e4','sq'),('Rsingle_x1e4','brier_m'),('Tsingle_x1e4','sq_m')]:checks.append(('deployed',name,quantity,matrix('deployed',name,key)-matrix('deployed','FP32',key),.95))
            for name in P.DEP_CFGS:
                for quantity,key,level in [('Rdep_x1e4','brier',.95),('Rdep_bonf_x1e4','brier',.975),('Tdep_x1e4','sq',.95)]:checks.append(('deployed',name,quantity,matrix('deployed',name+'|dep',key)-matrix('deployed','FP32',key),level))
            for key in ['brier','sq','brier_m','sq_m']:checks.append(('cond','U3',key+'_cond_x1e4',matrix('deployed','U3|cond',key)-matrix('deployed','FP32|cond',key),.95))
            for quantity,key in [('fp_cond_minus_glob_brier_x1e4','brier'),('fp_cond_minus_glob_sq_x1e4','sq')]:checks.append(('cond','FP32',quantity,matrix('deployed','FP32|cond',key)-matrix('deployed','FP32',key),.95))
            for k in range(12):
                for quantity,name,key in [('R_x1e4','U3','brier'),('T_x1e4','U3','sq'),('Tsingle_x1e4','U3','sq_m'),('Rdep_x1e4','U3|dep','brier'),('Tdep_x1e4','U3|dep','sq')]:checks.append(('grid',f'k{k}',quantity,matrix(k,name,key)-matrix(k,'FP32',key),.95))
            for block,name,quantity,V,level in checks:
                row=frame[(frame.dataset==ds)&(frame.block==block)&(frame.config==name)&(frame.quantity==quantity)].iloc[0];band=alternate_boot(V*1e4,level)
                error=max(abs(V.mean()*1e4-row['mean']),abs(band[0]-row.lo),abs(band[1]-row.hi));assert error<1e-10,(label,ds,name,quantity,error)
                max_boot_error=max(max_boot_error,error);boot_checks+=1
            ip,_=bootstrap_indices();pqj=np.array([o['pq_joint'] for o in objs]);pqs=np.array([o['pq_single'] for o in objs])
            def check_ratio(block,name,quantity,point,values):
                nonlocal ratio_checks,ratio_max_relative_error
                row=frame[(frame.dataset==ds)&(frame.block==block)&(frame.config==name)&(frame.quantity==quantity)].iloc[0]
                actual=np.array([point,*np.quantile(values,[.025,.975])]);reported=np.array([row['mean'],row.lo,row.hi])
                assert np.allclose(actual,reported,rtol=1e-8,atol=1e-10,equal_nan=True),(label,ds,quantity,actual,reported)
                if np.isfinite(actual).all():ratio_max_relative_error=max(ratio_max_relative_error,float(np.max(np.abs(actual-reported)/(1+np.abs(reported)))))
                ratio_checks+=1
            for name in P.DEPLOYED[1:]:
                joint=matrix('deployed',name,'sq')-matrix('deployed','FP32','sq');single=matrix('deployed',name,'sq_m')-matrix('deployed','FP32','sq_m')
                values=(bootstrap_means(joint)/pqj[ip].mean(1))/(bootstrap_means(single)/pqs[ip].mean(1))
                point=(joint.mean()/pqj.mean())/(single.mean()/pqs.mean());check_ratio('deployed',name,'rho',point,values)
            for key in ['brier','sq','brier_m','sq_m']:
                global_delta=matrix('deployed','U3',key)-matrix('deployed','FP32',key);conditional_delta=matrix('deployed','U3|cond',key)-matrix('deployed','FP32|cond',key)
                check_ratio('cond','U3',key+'_removed_share',1-conditional_delta.mean()/global_delta.mean(),1-bootstrap_means(conditional_delta)/bootstrap_means(global_delta))
        print('AGGREGATED',label,decisions[label],flush=True)
    allrows=pd.concat(frames,ignore_index=True);allrows.to_csv(OUT/'comparisons.csv',index=False)
    baseline_path=ROOT/'results/fresh_paths.json';collect(baseline_path)
    baseline=json.loads(baseline_path.read_text());archived=json.loads((OUT/'archived/fresh_paths.json').read_text());assert baseline==archived
    numerical=allrows[allrows.view.isin(['fair_exact_0','fair_exact_9001','fair_exact_9002'])].groupby(['dataset','block','config','quantity'])['mean'].agg(['mean','min','max','std']).reset_index();numerical['range']=numerical['max']-numerical['min'];numerical.to_csv(OUT/'numerical_stream_ranges.csv',index=False)
    # Denominator diagnostics preserve ratios even when the component excess crosses zero.
    denominators=[]
    for label,_,_ in views:
        raw=OUT/label/'raw'
        for ds in P.SIM_BASE:
            objs=[json.loads((raw/f'p2_{ds}_p{path}.json').read_text()) for path in range(20)]
            for name in P.DEPLOYED[1:]:
                V=np.array([[o['deployed'][str(s)][name]['sq_m']-o['deployed'][str(s)]['FP32']['sq_m'] for s in range(5)] for o in objs]);band=alternate_boot(V)
                denominators.append(dict(view=label,dataset=ds,config=name,component='rho_single_excess',mean=V.mean(),lo=band[0],hi=band[1],crosses_zero=bool(band[0]<=0<=band[1])))
            for key in ['brier','sq','brier_m','sq_m']:
                V=np.array([[o['deployed'][str(s)]['U3'][key]-o['deployed'][str(s)]['FP32'][key] for s in range(5)] for o in objs]);band=alternate_boot(V)
                denominators.append(dict(view=label,dataset=ds,config='U3',component='conditional_removed_'+key,mean=V.mean(),lo=band[0],hi=band[1],crosses_zero=bool(band[0]<=0<=band[1])))
    pd.DataFrame(denominators).to_csv(OUT/'ratio_denominators.csv',index=False)
    summary=dict(completed_cases=200,variant_records=8800,model_ensembles=3,samples_per_ensemble=400,deployed_path_seed_cases=200,grid_path_seed_cases=2400,original_plugin_max_replay_error=maximum,independent_score_max_error=max_score,independent_additive_bootstrap_checks=boot_checks,independent_bootstrap_max_error=max_boot_error,independent_ratio_bootstrap_checks=ratio_checks,independent_ratio_max_relative_error=ratio_max_relative_error,archived_aggregate_exact=True,decisions=decisions,array_bytes=array_bytes,
        source_sha256=sha(__file__),inputs=inputs,scope='Full original-P2 model probability audit with iid finite-ensemble correction and two additional model MC streams. Paired truth-error differences share the original independent truth cache; truth-ensemble uncertainty is not fully audited. Three model streams give limited numerical sensitivity, not a numerical confidence interval. No original model, threshold, comparison family or empirical improvement goal changes.')
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print('Full P2 audit aggregated',flush=True)
if __name__=='__main__':aggregate()
