"""Validation-only tuning of the base forecaster (post-freeze base-model fix, see RUNLOG.md).

usage: python tune_base.py run <dataset> <spec_id> <seed>   -> results/tune/<dataset>_<spec_id>_s<seed>.json
       python tune_base.py collect                          -> results/tune_base.csv (+ chosen spec per dataset)

Each candidate is trained exactly like the production model (Adam on the joint NLL, best epoch on the
calibration half) and scored on the SELECTION half of the validation period only; the test split is
never loaded here. Selection rule (fixed before the grid was run): lowest mean selection-half joint NLL
per coordinate over seeds 0 and 1. MASE and the 31-event Brier score after marginal recalibration are
reported alongside, together with seasonal-naive and persistence on the same windows.
"""
import os as _os
for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "2")

import csv
import itertools
import json
import os
import sys
import time

import numpy as np
import torch

import config as C
import data as Dm
import jointeval as J
import model as M

GRID = [dict(anchor=a, lookback=L, hidden=h, epochs=40)
        for a, L, h in itertools.product(["none", "mix", "mix_rel"], [48, 168], [128, 256])]
TUNE_SEEDS = [0, 1]
OUT = os.path.join(C.RESULTS, "tune")


def run(dsname, sid, seed):
    sp = GRID[sid]
    t0 = time.time()
    ds = Dm.load(dsname)
    s = ds["splits"]
    mean, std = (lambda R: (R.mean(0), R.std(0)))(ds["Y"][: s["train"][-1] + C.HORIZON + 1])
    ev = J.Events(ds, mean, std)
    L = sp["lookback"]
    Xtr, Ytr = Dm.windows(ds, s["train"], mean, std, L)
    Xcal, Ycal = Dm.windows(ds, s["cal"], mean, std, L)
    Xsel, Ysel = Dm.windows(ds, s["sel"], mean, std, L)
    N = ds["Y"].shape[1]
    hist = []
    model = M.train(Xtr, Ytr, Xcal, Ycal, seed, log=hist, dsname=dsname, n_chan=N, sp=sp)
    with torch.no_grad():
        nll_sel = M.nll(model, torch.from_numpy(Xsel), torch.from_numpy(Ysel)).item()
    pred = M.predict(model, Xsel)
    rec = J.fit_recal(*M.predict(model, Xcal), Ycal)
    r = J.evaluate(pred, rec, "marg", Ysel, ev, full=True)
    yr = ev.to_raw(Ysel.astype(np.float64))
    mase_mean = float((np.abs(ev.to_raw(pred[0]) - yr) / ev.scale).mean())
    Y = ds["Y"]
    se = np.asarray(s["sel"])
    H = C.HORIZON
    sn = np.stack([Y[t + 1 - C.SEASON: t + H + 1 - C.SEASON] for t in se])
    pe = np.repeat(Y[se][:, None, :], H, 1)
    out = dict(dataset=dsname, spec=sid, seed=seed, **sp, nll_sel=nll_sel,
               best_epoch=int(np.argmin([h[2] for h in hist])), nll_cal=float(min(h[2] for h in hist)),
               mase_sel=float(r["mase"].mean()), mase_mean_sel=mase_mean,
               mase_snaive_sel=float((np.abs(sn - yr) / ev.scale).mean()),
               mase_persist_sel=float((np.abs(pe - yr) / ev.scale).mean()),
               brier_sel=float(r["brier"].mean()),
               brier_main_sel=float(((r["probs"][:, ev.main] - r["obs"][:, ev.main]) ** 2).mean()),
               es_sel=float(r["es"].mean()), params=int(sum(p.numel() for p in model.parameters())),
               seconds=time.time() - t0)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{dsname}_{sid}_s{seed}.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(out, flush=True)


def collect():
    rows = []
    for fn in sorted(os.listdir(OUT)):
        if fn.endswith(".json"):
            rows.append(json.load(open(os.path.join(OUT, fn))))
    rows.sort(key=lambda r: (C.DATASETS.index(r["dataset"]), r["spec"], r["seed"]))
    keys = ["dataset", "spec", "anchor", "lookback", "hidden", "epochs", "seed", "nll_cal", "nll_sel",
            "best_epoch", "mase_sel", "mase_mean_sel", "mase_snaive_sel", "mase_persist_sel", "brier_sel",
            "brier_main_sel", "es_sel", "params", "seconds"]
    with open(os.path.join(C.RESULTS, "tune_base.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    for d in C.DATASETS:
        agg = {}
        for r in rows:
            if r["dataset"] == d:
                agg.setdefault(r["spec"], []).append(r)
        if not agg:
            continue
        print(f"== {d}")
        best = min(agg, key=lambda k: np.mean([r["nll_sel"] for r in agg[k]]))
        for k, rs in agg.items():
            m = lambda key: np.mean([r[key] for r in rs])
            print(f"{'*' if k == best else ' '} {k:2d} {GRID[k]} n={len(rs)} nll={m('nll_sel'):.4f} "
                  f"mase={m('mase_sel'):.3f} (mean {m('mase_mean_sel'):.3f}; snaive {m('mase_snaive_sel'):.3f} "
                  f"persist {m('mase_persist_sel'):.3f}) brier={m('brier_sel'):.4f} main={m('brier_main_sel'):.4f}")
        print("chosen:", GRID[best])


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        collect()
