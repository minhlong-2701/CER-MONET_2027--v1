"""One (dataset, seed) job: train -> validation-only sensitivities -> allocations at matched bytes
-> evaluation of every configuration under raw / marginal-recal / static-copula modes.

usage: python run_job.py <dataset> <seed> <split: sel|test|both>
  sel  = development evaluation on the selection half of validation (in-sample for allocators)
  test = held-out evaluation (run only after artifact/gates.json was frozen)
  both = probes once, light sel evaluation + full test evaluation (used by `make all`)
Writes results/raw/<dataset>_s<seed>_<split>.npz and .json.
"""
import os as _os
for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "2")

import json
import os
import sys
import time

import numpy as np
import torch

import alloc as A
import config as C
import data as Dm
import jointeval as J
import model as M
import quant as Q

MODES = ["raw", "marg", "copula"]
UNIFORM = [2, 3, 4, 6, 8]
METHODS = ["HAWQ-MSE", "Fisher-NLL", "TQS-PTQ", "CovPres", "KL-Pres", "JERA", "JERA-T", "JERA-raw"]
PER_WINDOW = ["brier", "brier_AGG", "brier_KOFN", "brier_PEAK", "es", "vs", "pin95", "pin99",
              "exc95", "exc99", "cov", "mase"]


def truth_probs(ds, origins, ev):
    cache = os.path.join(C.CACHE, f"truth_{ds['name']}_{origins[0]}_{len(origins)}.npy")
    if os.path.exists(cache):
        return np.load(cache)
    proc = ds["proc"]
    out = np.empty((len(origins), len(ev.names)), np.float32)
    for c0 in range(0, len(origins), 100):
        o = origins[c0: c0 + 100]
        paths = proc.truth_samples(ds["z"][o], ds["c"][o], o, C.TRUTH_SAMPLES, seed=[C.CRN_SEED, 7, c0])
        out[c0: c0 + len(o)] = ev.indicators(paths).mean(1)
    os.makedirs(C.CACHE, exist_ok=True)
    tmp = cache + f".tmp{os.getpid()}.npy"
    np.save(tmp, out)
    os.replace(tmp, cache)          # atomic: parallel jobs never read a partial file
    return out


def main(dsname, seed, split):
    t0 = time.time()
    ds = Dm.load(dsname)
    sp = ds["splits"]
    Ytr_rows = ds["Y"][: sp["train"][-1] + C.HORIZON + 1]
    mean, std = Ytr_rows.mean(0), Ytr_rows.std(0)
    ev = J.Events(ds, mean, std)
    Xtr, Ytr = Dm.windows(ds, sp["train"], mean, std)
    Xcal, Ycal = Dm.windows(ds, sp["cal"], mean, std)
    Xsel, Ysel = Dm.windows(ds, sp["sel"], mean, std)

    mpath = os.path.join(C.CACHE, "models", f"{dsname}_s{seed}.pt")
    os.makedirs(os.path.dirname(mpath), exist_ok=True)
    hist = []
    if os.path.exists(mpath):
        M.set_determinism(seed)
        model = M.build(dsname, Xtr.shape[1], Ytr.shape[1], ds["Y"].shape[1])
        model.load_state_dict(torch.load(mpath))
        model.eval()
    else:
        model = M.train(Xtr, Ytr, Xcal, Ycal, seed, log=hist, dsname=dsname, n_chan=ds["Y"].shape[1])
        torch.save(model.state_dict(), mpath)
    t_train = time.time() - t0

    # ---------------- validation-only sensitivities and allocations
    ctx = A.ProbeContext(model, Xcal, Ycal, Xsel, Ysel, ev)
    ptab, ptab_raw = A.probe_tables(ctx)
    gtab, gdiag = A.gradient_tables(ctx)
    tables = {**gtab, **ptab}
    shapes = Q.layer_shapes(model)
    L = len(shapes)
    configs = {"FP32": [32] * L}
    for b in UNIFORM:
        configs[f"U{b}"] = [b] * L
    budgets = {}
    for bb in C.BUDGET_BITS:
        lo, hi = int(np.floor(bb)), int(np.ceil(bb))
        blo, bhi = Q.model_bytes(shapes, [lo] * L), Q.model_bytes(shapes, [hi] * L)
        budgets[bb] = int(blo + (bb - lo) * (bhi - blo))     # fractional budgets interpolate bytes
        for name, al in A.allocate_all(tables, shapes, budgets[bb]).items():
            configs[f"{name}@{bb}"] = al
    nbytes = {k: Q.verify_roundtrip(model, v) for k, v in configs.items()}
    for k, v in configs.items():
        assert nbytes[k] == Q.model_bytes(shapes, v), k
        for bb in C.BUDGET_BITS:
            if k.endswith(f"@{bb}"):
                assert nbytes[k] <= budgets[bb], (k, nbytes[k], budgets[bb])
    # additivity diagnostic: predicted (sum of single-layer JERA deltas) vs measured, on sel
    t_sens = time.time() - t0 - t_train

    # ---------------- evaluation
    common = dict(n_train=int(len(sp["train"])), n_cal=int(len(sp["cal"])), n_sel=int(len(sp["sel"])),
                  n_test=int(len(sp["test"])), N=int(ds["Y"].shape[1]), d=int(Ytr.shape[1]),
                  layers=[n for n, _ in model.quant_layers()], shapes=shapes,
                  params=int(sum(s[0] * s[1] + s[0] * (1 + s[2]) for s in shapes)),
                  configs=configs, bytes=nbytes, budgets={str(k): v for k, v in budgets.items()},
                  tables={k: v.tolist() for k, v in tables.items()},
                  probe_raw={k: v.tolist() for k, v in ptab_raw.items()},
                  diag={k: v.tolist() for k, v in gdiag.items()},
                  events=ev.names, caps=ev.caps.tolist(), ks=ev.ks, train_hist=hist, meta=ds["meta"])
    splits = ["sel", "test"] if split == "both" else [split]
    for sname in splits:
        if sname == "sel":
            Xev, Yev, origins = Xsel, Ysel, sp["sel"]
        else:
            Xev, Yev, origins = Dm.windows(ds, sp["test"], mean, std) + (sp["test"],)
        # in "both" mode the selection split only gets a light evaluation (events after recalibration),
        # which is all the additivity diagnostic needs
        light = split == "both" and sname == "sel"
        arrays, scal = evaluate_split(ds, dsname, configs, model, Xev, Yev, origins, Xcal, Ycal, ev, light)
        out = os.path.join(C.RESULTS, "raw")
        os.makedirs(out, exist_ok=True)
        stem = os.path.join(out, f"{dsname}_s{seed}_{sname}" + ("_light" if light else ""))
        np.savez_compressed(stem + ".npz", **arrays)
        meta = dict(dataset=dsname, seed=seed, split=sname, light=light, n_windows=int(len(origins)),
                    scalars=scal, time=dict(train=t_train, sens=t_sens, total=time.time() - t0), **common)
        with open(stem + ".json", "w") as f:
            json.dump(meta, f, indent=1, default=float)
    print(f"[{dsname} s{seed} {split}] done in {time.time()-t0:.0f}s", flush=True)


def evaluate_split(ds, dsname, configs, model, Xev, Yev, origins, Xcal, Ycal, ev, light):
    ptrue = truth_probs(ds, origins, ev) if dsname.startswith("synth") else None
    arrays, scal = {}, {}
    preds, recs = {}, {}
    for name, al in configs.items():
        qm = Q.quantised_model(model, al)
        preds[name] = M.predict(qm, Xev)
        recs[name] = J.fit_recal(*M.predict(qm, Xcal), Ycal)
        for mode in (["marg"] if light else MODES):
            # full scoring (ES/VS/VaR/coverage/MASE) for every config after marginal recalibration;
            # raw mode fully only for FP32/uniform; static-copula control scores events only
            full = (not light) and (mode == "marg" or (mode == "raw" and "@" not in name))
            r = J.evaluate(preds[name], recs[name], mode, Yev, ev, full=full)
            key = f"{name}|{mode}"
            for k in PER_WINDOW:
                if k in r:
                    arrays[f"{key}|{k}"] = r[k].astype(np.float32)
            if ptrue is not None:
                arrays[f"{key}|abserr"] = np.abs(r["probs"] - ptrue).mean(1).astype(np.float32)
                arrays[f"{key}|sqerr"] = ((r["probs"] - ptrue) ** 2).mean(1).astype(np.float32)
            if full:
                covj = r["cov_coord"].mean(0).reshape(C.HORIZON, -1)
                scal[f"{key}|covdev"] = float(np.abs(covj - (1 - C.ALPHA)).mean())
            if mode == "marg":
                arrays[f"{key}|p_main"] = r["probs"][:, ev.main].astype(np.float32)
                if name == "FP32":
                    arrays["obs_main"] = r["obs"][:, ev.main].astype(np.float32)
                    if ptrue is not None:
                        arrays["ptrue_main"] = ptrue[:, ev.main]
    scal["base_rate_main"] = float(arrays["obs_main"].mean())
    if light:
        return arrays, scal
    # dependence-only decomposition: FP32 marginals (and FP32 recalibration) + model-q copula,
    # and marginal-only: model-q marginals + FP32 copula
    for name in configs:
        if name == "FP32":
            continue
        for tag, kw in (("deponly", dict(pred=preds["FP32"], rec=recs["FP32"], cop_from=preds[name])),
                        ("margonly", dict(pred=preds[name], rec=recs[name], cop_from=preds["FP32"]))):
            r = J.evaluate(kw["pred"], kw["rec"], "marg", Yev, ev, full=False, cop_from=kw["cop_from"])
            arrays[f"{name}|{tag}|brier"] = r["brier"].astype(np.float32)
            if ptrue is not None:
                arrays[f"{name}|{tag}|abserr"] = np.abs(r["probs"] - ptrue).mean(1).astype(np.float32)
        Rq = J.correlation(preds[name][1][:512], preds[name][2][:512])
        Rf = J.correlation(preds["FP32"][1][:512], preds["FP32"][2][:512])
        iu = np.triu_indices(Rq.shape[1], 1)
        scal[f"{name}|corr_mad"] = float(np.abs(Rq - Rf)[:, iu[0], iu[1]].mean())
    return arrays, scal


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
