"""Independent exact checks of finite-ensemble scoring and byte allocation."""
import json
from pathlib import Path
from itertools import product
import numpy as np
from scipy.stats import binom
import torch
from review_mc import fair_brier
import alloc,quant,config,model,data,fresh_paths

def main():
    checks=0
    for n in [2,4,20,400]:
        k=np.arange(n+1)
        for p in [.001,.1,.5,.9,.999]:
            for y in [0.,1.]:
                value=np.dot(binom.pmf(k,n,p),fair_brier(k/n,y,n))
                assert abs(value-(p-y)**2)<1e-12
                checks+=1
    raw=Path(config.RESULTS)/'raw/synth_gauss_s0_sel_light.json'
    meta=json.loads(raw.read_text())
    ds,mu,sd,ev,_=fresh_paths._setup('synth_gauss');sp=ds['splits']
    x,y=data.windows(ds,sp['cal'],mu,sd,model.spec('synth_gauss')['lookback'])
    m=model.build('synth_gauss',x.shape[1],y.shape[1],ds['Y'].shape[1])
    m.load_state_dict(torch.load(Path(config.CACHE)/'models/synth_gauss_s0.pt',weights_only=True))
    shapes=quant.layer_shapes(m)
    cost=np.array([[quant.layer_bytes(z,b) for b in config.TIERS] for z in shapes])
    sens=np.array(meta['tables']['JERA-T'])
    choices=np.array(list(product(range(len(config.TIERS)),repeat=len(shapes))),dtype=np.int8)
    bytes_=cost[np.arange(len(shapes)),choices].sum(1)
    score=sens[np.arange(len(shapes)),choices].sum(1);budget=meta['budgets']['3']
    sol=alloc.mckp(sens,cost,budget,unit=1)
    actual=float(sens[np.arange(len(shapes)),sol].sum());best=float(score[bytes_<=budget].min())
    assert abs(actual-best)<1e-10 and cost[np.arange(len(shapes)),sol].sum()<=budget
    out=Path(config.RESULTS)/'review_numerics';out.mkdir(exist_ok=True)
    (out/'checks.json').write_text(json.dumps(dict(fair_score_exact_expectation_cases=checks,
        exact_byte_enumerated_allocations=len(choices),dp_objective=actual,
        enumeration_objective=best,budget=budget),indent=2)+'\n')
    print('Passed',checks,'exact fair-score cases and',len(choices),'enumerated allocations')

if __name__=='__main__':main()
