"""Exact-byte versus rounded-knapsack audit on stored validation sensitivities.

Does not modify the frozen allocations or their results. Exhaustive byte units
make the DP exact for the additive objective, not for actual whole-model loss.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import alloc as A
import config as C
import quant as Q


def main():
    rows=[]
    for ds in C.DATASETS:
        for seed in C.SEEDS:
            meta=json.loads((Path(C.RESULTS)/"raw"/f"{ds}_s{seed}_test.json").read_text())
            shapes=meta["shapes"]
            costs=np.array([[Q.layer_bytes(s,b) for b in C.TIERS] for s in shapes],dtype=int)
            for budget_name,budget in meta["budgets"].items():
                for method,tab in meta["tables"].items():
                    omega=np.asarray(tab)
                    if omega.ndim!=2: continue
                    old=A.mckp(omega,costs,budget,unit=16)
                    exact=A.mckp(omega,costs,budget,unit=1)
                    idx=np.arange(len(shapes))
                    oldloss=float(omega[idx,old].sum()); exactloss=float(omega[idx,exact].sum())
                    assert exactloss<=oldloss+1e-12,(ds,seed,method,budget_name)
                    oldbytes=int(costs[idx,old].sum()); exactbytes=int(costs[idx,exact].sum())
                    assert max(oldbytes,exactbytes)<=budget
                    rows.append(dict(dataset=ds,seed=seed,budget=budget_name,method=method,
                        limit_bytes=budget,rounded_bytes=oldbytes,exact_bytes=exactbytes,
                        rounded_objective=oldloss,exact_objective=exactloss,objective_improvement=oldloss-exactloss,
                        allocation_changed=old!=exact,rounded_bits=json.dumps([C.TIERS[k] for k in old]),
                        exact_bits=json.dumps([C.TIERS[k] for k in exact]),
                        rounding_overhead_bytes=int((np.ceil(costs[idx,old]/16)*16).sum()-oldbytes)))
    out=Path(C.RESULTS)/"review_bytes";out.mkdir(exist_ok=True)
    df=pd.DataFrame(rows);df.to_csv(out/"exact_vs_rounded.csv",index=False)
    summary=dict(comparisons=len(df),changed=int(df.allocation_changed.sum()),
        max_additive_objective_improvement=float(df.objective_improvement.max()),
        max_rounding_overhead_bytes=int(df.rounding_overhead_bytes.max()),
        interpretation="Exact only for stored additive sensitivities; no new test-score claim")
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":main()
