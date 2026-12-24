"""Reproduce the target-blending motivation from archived development scores only."""
from pathlib import Path
import hashlib,json
import pandas as pd
import config as C
ROOT=Path(C.ROOT);SOURCE=ROOT/'results/review_score_stability';OUT=ROOT/'results/review_mixed_diagnosis'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
files=sorted(SOURCE.glob('*_s[0-4].csv'));assert len(files)==20
rows=[];inputs={}
for p in files:
    meta=json.loads(p.with_suffix('.json').read_text())
    assert meta['output_sha256'][p.name]==sha(p)
    inputs[str(p)]=sha(p);inputs[str(p.with_suffix('.json'))]=sha(p.with_suffix('.json'))
    x=pd.read_csv(p)
    x=x[(x['map']=='development')&(x.samples==6400)&x.frozen_arm_selected]
    assert len(x)==9 and set(x.arm)=={'Generic','TeacherEvent','ObservedEvent'}
    rows.append(x.groupby(['dataset','seed','arm']).fair.mean().unstack('arm').reset_index())
f=pd.concat(rows,ignore_index=True);assert len(f)==20
f['observed_minus_teacher']=f.ObservedEvent-f.TeacherEvent
f['observed_minus_generic']=f.ObservedEvent-f.Generic
OUT.mkdir(exist_ok=True);f.to_csv(OUT/'development_contrasts.csv',index=False)
summary=f.groupby('dataset')[['observed_minus_teacher','observed_minus_generic']].mean().reset_index()
summary['observed_better_than_generic_seeds']=summary.dataset.map(f.assign(better=f.observed_minus_generic<0).groupby('dataset').better.sum())
summary.to_csv(OUT/'dataset_summary.csv',index=False)
(OUT/'provenance.json').write_text(json.dumps(dict(input_sha256=inputs,source_sha256=sha(__file__),model_cells=20,
    scope='Archived development-map validation scores only; no final-map or test rows, model choice, causal variance attribution or inferential success claim.'),indent=2)+'\n')
print(summary.to_string(index=False))
