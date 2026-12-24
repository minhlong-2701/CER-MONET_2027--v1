"""Confirmatory re-test of the premise gate G1 on FRESH synthetic test streams (post hoc, review round 6).

The base model was changed after the gates were frozen and after the original test split had been used
once, so G1 on that split is no longer a clean held-out test. The synthetic generator lets us draw a new,
never-used test stream: same process parameters, a new simulation seed (SYNTH data_seed + 100 / + 101),
evaluated on the same origin range with the already trained models, the already chosen allocations and the
recalibration fitted on the ORIGINAL calibration split (exactly the deployed pipeline). Scaler and event
thresholds come from the original training data. The G1a/G1b criteria of gates.json are applied unchanged,
with both the frozen (origin-only) and the hierarchical bootstrap. Protocol fixed before running (RUNLOG).

usage: python fresh_synth.py run <dataset> <seed>  |  python fresh_synth.py aggregate
"""
import os as _os
for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "2")

import csv
import json
import os
import sys

import numpy as np
import torch

import aggregate as AG
import config as C
import data as Dm
import jointeval as J
import model as M
import quant as Q
from run_job import truth_probs

CONFIGS = ["FP32", "U3", "HAWQ-MSE@3", "JERA@3"]
SEED_OFFSET = {"synth_gauss": 100, "synth_t4": 101}
RAW = os.path.join(C.RESULTS, "raw")


def fresh_ds(ds):
    proc = ds["proc"]
    x, z, c = proc.simulate(C.SYNTH["T"], seed=C.SYNTH["data_seed"] + SEED_OFFSET[ds["name"]])
    hours = np.arange(len(x)) % 24
    cov = np.concatenate([Dm._calendar(hours), c[:, None].astype(np.float32)], 1)
    return dict(name=ds["name"] + "_fresh", Y=x, cov=cov, splits=ds["splits"], agg_w=ds["agg_w"],
                proc=proc, z=z, c=c)


def run(dsname, seed):
    ds = Dm.load(dsname)
    sp = ds["splits"]
    mean, std = (lambda R: (R.mean(0), R.std(0)))(ds["Y"][: sp["train"][-1] + C.HORIZON + 1])
    ev = J.Events(ds, mean, std)                              # thresholds from the ORIGINAL training data
    L = M.spec(dsname)["lookback"]
    Xcal, Ycal = Dm.windows(ds, sp["cal"], mean, std, L)
    fd = fresh_ds(ds)
    origins = sp["test"]
    Xte, Yte = Dm.windows(fd, origins, mean, std, L)
    ptrue = truth_probs(fd, origins, ev)
    meta = json.load(open(os.path.join(RAW, f"{dsname}_s{seed}_test.json")))
    model = M.build(dsname, Xcal.shape[1], Ycal.shape[1], ds["Y"].shape[1])
    model.load_state_dict(torch.load(os.path.join(C.CACHE, "models", f"{dsname}_s{seed}.pt")))
    model.eval()
    arrays, scal, preds, recs = {}, {}, {}, {}
    for name in CONFIGS:
        qm = Q.quantised_model(model, meta["configs"][name])
        preds[name] = M.predict(qm, Xte)
        recs[name] = J.fit_recal(*M.predict(qm, Xcal), Ycal)
        r = J.evaluate(preds[name], recs[name], "marg", Yte, ev, full=True)
        for k in ("brier", "mase", "cov"):
            arrays[f"{name}|marg|{k}"] = r[k].astype(np.float32)
        arrays[f"{name}|marg|abserr"] = np.abs(r["probs"] - ptrue).mean(1).astype(np.float32)
        arrays[f"{name}|marg|sqerr"] = ((r["probs"] - ptrue) ** 2).mean(1).astype(np.float32)
        covj = r["cov_coord"].mean(0).reshape(C.HORIZON, -1)
        scal[f"{name}|marg|covdev"] = float(np.abs(covj - (1 - C.ALPHA)).mean())
        if name != "FP32":
            rd = J.evaluate(preds["FP32"], recs["FP32"], "marg", Yte, ev, full=False, cop_from=preds[name])
            arrays[f"{name}|deponly|brier"] = rd["brier"].astype(np.float32)
            arrays[f"{name}|deponly|abserr"] = np.abs(rd["probs"] - ptrue).mean(1).astype(np.float32)
    stem = os.path.join(RAW, f"fresh_{dsname}_s{seed}")
    np.savez_compressed(stem + ".npz", **arrays)
    with open(stem + ".json", "w") as f:
        json.dump(dict(dataset=dsname, seed=seed, scalars=scal, sim_seed=C.SYNTH["data_seed"] + SEED_OFFSET[dsname],
                       n_windows=int(len(origins))), f, indent=1)
    print(f"[fresh {dsname} s{seed}] done", flush=True)


def aggregate():
    gates = json.load(open(os.path.join(C.ROOT, "gates.json")))["G1_premise"]
    rows, summ = [], {}
    for d in SEED_OFFSET:
        runs = [(dict(np.load(os.path.join(RAW, f"fresh_{d}_s{s}.npz"))),
                 json.load(open(os.path.join(RAW, f"fresh_{d}_s{s}.json")))) for s in C.SEEDS]
        fpb, fpm = AG.seedavg(runs, "FP32|marg|brier"), AG.seedavg(runs, "FP32|marg|mase")
        for cfg in CONFIGS[1:]:
            b = AG.seedavg(runs, f"{cfg}|marg|brier")
            m, lo_o, hi_o, _ = AG.boot(1e4 * (b - fpb))
            _, lo, hi, _ = AG.hboot(1e4 * (AG.st(runs, f"{cfg}|marg|brier") - AG.st(runs, "FP32|marg|brier")))
            dep = AG.seedavg(runs, f"{cfg}|deponly|brier")
            dm, dlo_o, dhi_o, _ = AG.boot(1e4 * (dep - fpb))
            _, dlo, dhi, _ = AG.hboot(1e4 * (AG.st(runs, f"{cfg}|deponly|brier") - AG.st(runs, "FP32|marg|brier")))
            fpS = AG.st(runs, "FP32|marg|abserr")
            am, alo, ahi, _ = AG.hboot(1e3 * (AG.st(runs, f"{cfg}|marg|abserr") - fpS))
            pm, plo, phi, _ = AG.hboot(1e3 * (AG.st(runs, f"{cfg}|deponly|abserr") - fpS))
            em, elo, ehi, _ = AG.hboot(1e4 * (AG.st(runs, f"{cfg}|marg|sqerr") - AG.st(runs, "FP32|marg|sqerr")))
            rows.append(dict(dataset=d, config=cfg, fp_brier=float(fpb.mean()), fp_mase=float(fpm.mean()),
                             dmase_pct=100 * (AG.seedavg(runs, f"{cfg}|marg|mase").mean() / fpm.mean() - 1),
                             cov=float(AG.seedavg(runs, f"{cfg}|marg|cov").mean()),
                             covdev=float(np.mean([r[1]["scalars"][f"{cfg}|marg|covdev"] for r in runs])),
                             dbrier_x1e4=m, dbrier_lo=lo, dbrier_hi=hi, dbrier_lo_o=lo_o, dbrier_hi_o=hi_o,
                             dep_x1e4=dm, dep_lo=dlo, dep_hi=dhi, dep_lo_o=dlo_o, dep_hi_o=dhi_o,
                             dep_seeds_pos=int(sum(r[0][f"{cfg}|deponly|brier"].mean() > r[0]["FP32|marg|brier"].mean()
                                                   for r in runs)),
                             dabserr_x1e3=am, dabserr_lo=alo, dabserr_hi=ahi,
                             dep_dabserr_x1e3=pm, dep_dabserr_lo=plo, dep_dabserr_hi=phi,
                             dexpbrier_x1e4=em, dexpbrier_lo=elo, dexpbrier_hi=ehi))
    for suffix, tag in (("_o", "frozen"), ("", "hierarchical")):
        res = {}
        for d in SEED_OFFSET:
            P = {r["config"]: r for r in rows if r["dataset"] == d}
            u = P[gates["config"]]
            surv = u["dbrier_lo" + suffix] > 0 and abs(u["dmase_pct"]) <= gates["max_abs_dmase_pct"] and \
                u["covdev"] <= gates["max_covdev"]
            dep = {c: bool(P[c]["dep_lo" + suffix] > 0 and P[c]["dep_seeds_pos"] >= gates["min_seeds"])
                   for c in gates["dependence_configs"]}
            res[d] = dict(survives=bool(surv), dependence=bool(any(dep.values())), dependence_by_config=dep)
        summ[tag] = dict(per_dataset=res, G1a_survival_passed=all(v["survives"] for v in res.values()),
                         G1b_dependence_passed=all(v["dependence"] for v in res.values()))
    with open(os.path.join(C.RESULTS, "fresh_synth.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(C.RESULTS, "fresh_synth.json"), "w") as f:
        json.dump(summ, f, indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], int(sys.argv[3]))
    else:
        aggregate()
