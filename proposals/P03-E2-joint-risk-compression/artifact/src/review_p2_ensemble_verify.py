"""Independent factorial-moment scoring and inventory checks for the full P2 audit."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import config as C
ROOT=Path(C.ROOT);OUT=ROOT/'results/review_p2_ensemble'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify(a):
    stem=OUT/f'{a.dataset}_p{a.path}_s{a.seed}';p=stem.with_suffix('.json');d=json.loads(p.read_text());z=np.load(stem.with_suffix('.npz'));freeze=OUT/'inputs_frozen.json';f=json.loads(freeze.read_text())
    assert d['freeze_sha256']==sha(freeze) and d['output_sha256']==sha(stem.with_suffix('.npz'))
    assert d['source_sha256']==sha(ROOT/'src/review_p2_ensemble.py') and d['protocol_sha256']==sha(ROOT/'protocols/review_p2_ensemble.md')
    for name,h in d['inputs'].items():assert sha(name)==h==f['inputs'][name]
    expected={('deployed',n) for n in ['FP32','FP32|cond','U3','U3|cond','HAWQ-MSE@3','JERA@3','U3|dep','HAWQ-MSE@3|dep']}
    expected|={(f'grid{k}',n) for k in range(12) for n in ['FP32','U3','U3|dep']}
    assert {(r['block'],r['config']) for r in d['records']}==expected and len(d['records'])==44
    assert np.array_equal(z['grid|origins'],z['deployed|origins'][::4]) and len(z['deployed|origins'])==2995
    original=json.loads((ROOT/'results/raw'/f'p2_{a.dataset}_p{a.path}.json').read_text())
    max_error=0.;checks=0
    def compare(value,expected):
        nonlocal max_error,checks
        delta=abs(float(value)-expected);max_error=max(max_error,delta);checks+=1;assert delta<2e-12,(delta,value,expected)
    for r in d['records']:
        tag=r['block']+'|'+r['config'];prefix='deployed' if r['block']=='deployed' else 'grid';n=len(z[prefix+'|origins']);assert n==r['windows']
        assert len(r['scores'])==3 and {s['stream'] for s in r['scores']}=={0,9001,9002}
        for s in r['scores']:
            count=z[tag+f'|joint_{s["stream"]}'];assert count.dtype==np.uint16 and count.min()>=0 and count.max()<=400 and count.shape==(n,31)
            k=count.astype(np.float64);prob=k/400;factorial=k*(k-1)/(400*399)
            for metric,target in [('brier',z[prefix+'|observed_joint']),('sq',z[prefix+'|truth_joint'])]:
                target=np.asarray(target,dtype=np.float64)
                compare(np.mean((prob-target)**2),s[metric]);compare(np.mean(factorial-2*target*prob+target**2),s[metric+'_fair'])
            compare(np.mean(k*(400-k)/(400**2*399)),s['joint_bias'])
            if s['stream']==0:
                count=z[tag+'|single_0'];assert count.dtype==np.uint16 and count.max()<=400 and count.shape==(n,216)
                k=count.astype(np.float64);prob=k/400;factorial=k*(k-1)/(400*399);exact=z[tag+'|single_exact'];assert exact.shape==(n,216) and np.isfinite(exact).all() and exact.min()>=0 and exact.max()<=1
                for metric,target in [('brier_m',z[prefix+'|observed_single']),('sq_m',z[prefix+'|truth_single'])]:
                    target=np.asarray(target,dtype=np.float64)
                    compare(np.mean((prob-target)**2),s[metric]);compare(np.mean(factorial-2*target*prob+target**2),s[metric+'_fair']);compare(np.mean((exact-target)**2),s[metric+'_exact'])
                compare(np.mean(k*(400-k)/(400**2*399)),s['single_bias'])
                old=original['deployed'][str(a.seed)][r['config']] if r['block']=='deployed' else original['grid'][f"k{r['block'].removeprefix('grid')}_s{a.seed}"][r['config']]
                for key,kind,target in [('brier','joint',z[prefix+'|observed_joint']),('sq','joint',z[prefix+'|truth_joint']),('brier_m','single',z[prefix+'|observed_single']),('sq_m','single',z[prefix+'|truth_single'])]:
                    probabilities=z[tag+'|'+kind+'_0'].astype(np.float32)/400
                    value=float(np.mean((probabilities-target.astype(np.float32))**2));assert value==s['legacy_float32'][key]
                    assert abs(value-old[key])==r['legacy_replay_errors'][key]<=2e-7
        assert all(m['min_increment']>0 and m['knot_inverse_error']<1e-9 for m in r['map_checks'])
    vp=OUT/'verification'/p.name;vp.parent.mkdir(exist_ok=True);vp.write_text(json.dumps(dict(passed=True,args=vars(a),variant_records=44,scalar_checks=checks,maximum_score_error=max_error,source_sha256=sha(__file__),record_sha256=sha(p),array_sha256=sha(stem.with_suffix('.npz')),scope='Independent factorial-moment score identities, integer-count reductions, exact-marginal score reductions, complete method/origin inventory and input provenance; model sampling itself was independently indicator-checked in the producer'),indent=2)+'\n')
    print('VERIFIED',stem.name,checks,max_error,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('path',type=int);p.add_argument('--seed',type=int,default=0);verify(p.parse_args())
