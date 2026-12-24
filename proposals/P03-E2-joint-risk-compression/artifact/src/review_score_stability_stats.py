"""Descriptive numerical diagnosis; does not change a frozen selection."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from review_score_stability import OUT,DEVELOP,PLAN,SIZES,RNGS,sha

def main():
    files=sorted(OUT.glob('*_s*.json'));assert len(files)==20
    frames=[];frozen={};sources={};candidates=0;max_replay=0.
    for file in files:
        meta=json.loads(file.read_text());ds,seed=meta['dataset'],meta['seed']
        assert meta['source_sha256']==sha(Path(__file__).with_name('review_score_stability.py'))
        assert meta['protocol_sha256']==sha(PLAN)
        for name,digest in meta['all_selection_hashes'].items():assert sha(DEVELOP/name)==digest
        for name,digest in meta['input_sha256'].items():assert sha(name)==digest
        for name,digest in meta['output_sha256'].items():assert sha(OUT/name)==digest
        selected=DEVELOP/f'{ds}_s{seed}_selection.json';assert sha(selected)==meta['selection_sha256']
        frozen[ds,seed]=json.loads(selected.read_text());candidates+=meta['candidates']
        max_replay=max(max_replay,max(r['score_error'] for r in meta['reproduction_checks']))
        df=pd.read_csv(file.with_suffix('.csv'));frames.append(df)
        assert len(df)==(meta['candidates']+1)*2*len(SIZES)*len(RNGS)
        # Verify persisted probabilities and origin-level accuracy independently of CSV aggregation.
        from review_mc import fair_brier
        with np.load(file.with_suffix('.npz')) as z:
            assert np.array_equal(z['origins'],meta['accessed_roles']['validation'])
            for row in df.itertuples():
                p=z[f'{row.name}|{row.map}|{row.mc_seed}|{row.samples}'];obs=z['observations']
                assert abs(float(fair_brier(p,obs,row.samples).mean())-row.fair)<2e-8
                assert abs(float(((p-obs)**2).mean())-row.plugin)<2e-8
                assert abs(float(z[f'{row.name}|{row.map}|mase'].mean())-row.mase)<1e-10
        sources[file.name]=sha(file)
    df=pd.concat(frames,ignore_index=True);assert candidates==207
    df.to_csv(OUT/'all_scores.csv',index=False)
    rank=[];contrasts=[]
    for (ds,seed,mapname,size),g in df.groupby(['dataset','seed','map','samples']):
        s=frozen[ds,seed];q=g[(g.arm!='FP32')&g.original_feasible]
        avg=q.groupby(['name','blob_sha256','arm']).fair.mean().reset_index()
        ordered=avg.sort_values(['fair','name']);winner=ordered.iloc[0]
        frozen_name=s['selected']['name'];frozen_blob=s['selected']['blob_sha256']
        selected_mean=float(avg[avg.name==frozen_name].fair.iloc[0])
        rng_winners=[]
        for rng,part in q.groupby('mc_seed'):
            best=part.sort_values(['fair','name']).iloc[0];rng_winners.append(best.blob_sha256)
        rank.append(dict(dataset=ds,seed=seed,map=mapname,samples=size,
            frozen_choice=frozen_name,diagnostic_winner=winner['name'],diagnostic_arm=winner.arm,
            frozen_choice_agrees=winner.blob_sha256==frozen_blob,
            frozen_minus_diagnostic_min=selected_mean-winner.fair,
            mc_streams_agree_frozen=sum(b==frozen_blob for b in rng_winners),
            distinct_mc_winner_blobs=len(set(rng_winners)),
            frozen_map_accuracy_feasible=bool((g[g.name==frozen_name].map_specific_dmase_pct<=2.).all())))
        for control in ['Generic','TeacherEvent']:
            event_name=s['arm_choices']['ObservedEvent']['selected']['name']
            control_name=s['arm_choices'][control]['selected']['name']
            left=g[g.name==event_name].set_index('mc_seed').sort_index()
            right=g[g.name==control_name].set_index('mc_seed').sort_index()
            diff=left.fair-right.fair;ordinary=left.plugin-right.plugin
            contrasts.append(dict(dataset=ds,seed=seed,map=mapname,samples=size,control=control,
                difference=float(diff.mean()),mc_min=float(diff.min()),mc_max=float(diff.max()),
                mc_sd=float(diff.std(ddof=1)),negative_mc_streams=int((diff<0).sum()),
                ordinary_difference=float(ordinary.mean())))
    ranks=pd.DataFrame(rank);cs=pd.DataFrame(contrasts)
    assert len(ranks)==120 and len(cs)==240
    ranks.to_csv(OUT/'rankings.csv',index=False);cs.to_csv(OUT/'arm_contrasts.csv',index=False)
    table=ranks.groupby(['dataset','map','samples']).agg(frozen_agrees=('frozen_choice_agrees','sum'),
        max_score_gap=('frozen_minus_diagnostic_min','max'),mean_score_gap=('frozen_minus_diagnostic_min','mean'),
        unstable_mc_cells=('distinct_mc_winner_blobs',lambda x:int((x>1).sum())),
        frozen_map_accuracy_feasible=('frozen_map_accuracy_feasible','sum')).reset_index()
    table.to_csv(OUT/'ranking_summary.csv',index=False)
    arm=cs.groupby(['dataset','map','samples','control']).agg(mean_difference=('difference','mean'),
        seeds_better=('difference',lambda x:int((x<0).sum())),
        all_mc_negative_cells=('negative_mc_streams',lambda x:int((x==3).sum())),
        max_mc_sd=('mc_sd','max')).reset_index();arm.to_csv(OUT/'arm_summary.csv',index=False)
    hi=cs[cs.samples==6400];transfer=hi.pivot(index=['dataset','seed','control'],columns='map',values='difference').reset_index()
    transfer['sign_flip']=(transfer.development*transfer.final_calibration<0)
    transfer['map_shift']=transfer.final_calibration-transfer.development
    transfer.to_csv(OUT/'map_transfer.csv',index=False)
    result=dict(model_cells=20,packed_candidates=candidates,maps=2,mc_streams=RNGS,sample_sizes=SIZES,
        ranking_rows=len(ranks),contrast_rows=len(cs),original_score_max_replay_error=max_replay,
        development_frozen_choices_agree_at_6400=int(ranks[(ranks['map']=='development')&(ranks.samples==6400)].frozen_choice_agrees.sum()),
        final_map_frozen_choices_agree_at_6400=int(ranks[(ranks['map']=='final_calibration')&(ranks.samples==6400)].frozen_choice_agrees.sum()),
        map_transfer_contrast_sign_flips=int(transfer.sign_flip.sum()),map_transfer_contrasts=len(transfer),
        source_sha256=sha(__file__),input_sha256=sources,
        scope='Numerical and map-transfer diagnosis on fixed validation targets, no new selections or hypothesis tests; retained checkpoints only, not all training checkpoints')
    (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2));print(table[table.samples==6400].to_string(index=False));print(arm[arm.samples==6400].to_string(index=False))

if __name__=='__main__':main()
