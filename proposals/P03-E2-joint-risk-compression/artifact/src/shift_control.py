"""Post-hoc shift control (added after the test stage; NOT part of the frozen gates).

Question: on the real streams JERA@3 beats FP32 itself. Is that because JERA's realised-outcome probe on
the *selection* half (the validation period closest to test) adapts the model to a level/scale shift,
rather than because it preserves joint risk? Control: give FP32 (and a few allocations) the same
selection-half outcomes in the cheapest possible way, by fitting the per-channel recalibration on the
selection half instead of the calibration half. If FP32 recalibrated on the later half matches JERA, the
real-data "gain" is temporal adaptation, available without any compression.

usage: python shift_control.py [datasets...]   (default: both real datasets, all seeds; needs results/raw/*_test.json)
Writes results/shift_control.csv and results/shift_control.json.
"""
import os as _os
for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "2")

import csv
import json
import os

import numpy as np
import torch

import aggregate as AG
import config as C
import data as Dm
import jointeval as J
import model as M
import quant as Q

CONFIGS = ["FP32", "U3", "JERA@3", "JERA-T@3", "KL-Pres@3"]
REAL = ["etth1", "electricity"]


def run_one(dsname, seed):
    meta = json.load(open(os.path.join(C.RESULTS, "raw", f"{dsname}_s{seed}_test.json")))
    ds = Dm.load(dsname)
    sp = ds["splits"]
    Ytr_rows = ds["Y"][: sp["train"][-1] + C.HORIZON + 1]
    mean, std = Ytr_rows.mean(0), Ytr_rows.std(0)
    ev = J.Events(ds, mean, std)
    Xtr, Ytr = Dm.windows(ds, sp["train"], mean, std)
    Xcal, Ycal = Dm.windows(ds, sp["cal"], mean, std)
    Xsel, Ysel = Dm.windows(ds, sp["sel"], mean, std)
    Xte, Yte = Dm.windows(ds, sp["test"], mean, std)
    M.set_determinism(seed)
    model = M.build(dsname, Xtr.shape[1], Ytr.shape[1], ds["Y"].shape[1])
    model.load_state_dict(torch.load(os.path.join(C.CACHE, "models", f"{dsname}_s{seed}.pt")))
    model.eval()
    out = {}
    for name in CONFIGS:
        qm = Q.quantised_model(model, meta["configs"][name])
        pte = M.predict(qm, Xte)
        for tag, (Xr, Yr) in (("cal", (Xcal, Ycal)), ("sel", (Xsel, Ysel))):
            rec = J.fit_recal(*M.predict(qm, Xr), Yr)
            r = J.evaluate(pte, rec, "marg", Yte, ev, full=True)
            out[f"{name}|{tag}|brier"] = r["brier"]
            out[f"{name}|{tag}|mase"] = r["mase"]
    return out


def main(datasets=REAL):
    rows, summ = [], {}
    for ds in datasets:
        runs = [run_one(ds, s) for s in C.SEEDS]
        avg = {k: np.mean([r[k] for r in runs], 0) for k in runs[0]}
        ref = avg["FP32|cal|brier"]
        for name in CONFIGS:
            for tag in ("cal", "sel"):
                m, lo, hi, _ = AG.boot(avg[f"{name}|{tag}|brier"] - ref)
                mase = float(np.mean(avg[f"{name}|{tag}|mase"]))
                rows.append(dict(dataset=ds, config=name, recal_on=tag, dbrier_x1e4=1e4 * m,
                                 lo=1e4 * lo, hi=1e4 * hi, mase=mase,
                                 seeds_better_than_fp32cal=int(sum(
                                     np.mean(r[f"{name}|{tag}|brier"]) < np.mean(r["FP32|cal|brier"]) for r in runs))))
        # the key contrast: JERA@3 (cal recal) vs FP32 recalibrated on the selection half
        m, lo, hi, bm = AG.boot(avg["JERA@3|cal|brier"] - avg["FP32|sel|brier"])
        summ[ds] = dict(jera_minus_fp32sel_x1e4=1e4 * m, lo=1e4 * lo, hi=1e4 * hi, p=AG.pval(bm))
    keys = list(rows[0].keys())
    with open(os.path.join(C.RESULTS, "shift_control.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    json.dump(summ, open(os.path.join(C.RESULTS, "shift_control.json"), "w"), indent=1)
    for r in rows:
        print(r)
    print(summ)


if __name__ == "__main__":
    import sys
    main(sys.argv[1:] or REAL)
