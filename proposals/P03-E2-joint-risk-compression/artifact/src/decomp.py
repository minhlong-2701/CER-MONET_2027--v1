"""Post-hoc analysis added after protocol P2 (not part of the timestamped protocol):
(a) CORP reliability/resolution (Murphy) decomposition of the joint (31-event) and single-channel Brier scores for
    recalibrated FP32, INT3 and HAWQ-MSE@3 on the P2 fresh paths, plus a truth-based version
    (isotonic projection of the true event probability on the forecast);
(b) marginal controls (per-coordinate CRPS, single-channel event Brier, relative-change ratio rho_rel) and the
    same decomposition on the fixed test split of every stream, including Electricity and ETTh1 (descriptive).

CORP (Dimitriadis, Gneiting & Jordan 2021): for each event, the in-sample isotonic (PAV) recalibration f_iso of the
forecast f; BS = MCB - DSC + UNC with MCB = BS(f) - BS(f_iso), DSC = UNC - BS(f_iso), UNC = obar(1 - obar).
Scores are averaged over the events of a family.

usage: python decomp.py synth <dataset> <p>   -> results/raw/dc_<dataset>_p<p>.json
       python decomp.py real <dataset> <seed> -> results/raw/dc_<dataset>_s<seed>.npz
       python decomp.py aggregate             -> results/decomp.csv, results/decomp.json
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
from scipy.optimize import isotonic_regression

import config as C
import data as Dm
import fresh_paths as FP
import jointeval as J
import model as M
import quant as Q

CFGS = ["FP32", "U3", "HAWQ-MSE@3"]
RAW = os.path.join(C.RESULTS, "raw")


def probs(pred, rec, y, ev, qs, chunk=256, S=C.N_SAMPLES):
    """Recalibrated joint and single-channel event probabilities, outcomes and per-window CRPS
    (same samples and common random numbers as fresh_paths.ev_all)."""
    mu, F, D = pred
    W = len(y)
    sd = J.marg_sd(F, D)
    pj = np.empty((W, len(ev.names)), np.float32)
    ps = np.empty((W, 3 * C.HORIZON * ev.N), np.float32)
    crps = np.empty(W)
    for c0 in range(0, W, chunk):
        idx = np.arange(c0, min(W, c0 + chunk))
        z = rec.map(J.model_scores(F[idx], D[idx], c0 // chunk, S))
        X = mu[idx][:, None, :] + sd[idx][:, None, :] * z
        xr = ev.to_raw(X)
        pj[idx] = ev.indicators(xr).mean(1)
        ps[idx] = FP.single_ind(xr, qs).mean(1)
        crps[idx] = (np.abs(X - y[idx][:, None, :]).mean(1) - 0.5 * np.abs(X - np.roll(X, 1, axis=1)).mean(1)).mean(1)
    yr = ev.to_raw(y)
    return pj, ps, ev.indicators(yr).astype(np.float32), FP.single_ind(yr, qs).astype(np.float32), crps


def iso_fit(f, target):
    """PAV fit of `target` on forecast f (ties pooled), per column. Returns fitted values, same shape."""
    out = np.empty(f.shape, np.float64)
    for e in range(f.shape[1]):
        u, inv = np.unique(f[:, e], return_inverse=True)
        cnt = np.bincount(inv).astype(np.float64)
        s = np.bincount(inv, target[:, e].astype(np.float64))
        out[:, e] = isotonic_regression(s / cnt, weights=cnt).x[inv]
    return out


def corp(f, o, ptrue=None):
    """Family-averaged CORP components (window means) and per-window contributions."""
    f = f.astype(np.float64)
    o = o.astype(np.float64)
    g = iso_fit(f, o)
    ob = o.mean(0, keepdims=True)
    w = dict(bs=((f - o) ** 2).mean(1), mcb=((f - o) ** 2 - (g - o) ** 2).mean(1),
             dsc=((ob - o) ** 2 - (g - o) ** 2).mean(1), unc=((ob - o) ** 2).mean(1))
    if ptrue is not None:
        p = ptrue.astype(np.float64)
        h = iso_fit(f, p)
        w.update(t=((f - p) ** 2).mean(1), t_mcb=((f - p) ** 2 - (h - p) ** 2).mean(1), t_li=((h - p) ** 2).mean(1))
    return {k: float(v.mean()) for k, v in w.items()}, w


# ------------------------------------------------------------------ (a) P2 fresh paths
def synth(dsname, p):
    ds, mean, std, ev, qs = FP._setup(dsname)
    sp = ds["splits"]
    N = ds["Y"].shape[1]
    fd = FP.fresh_ds(ds, FP.SIM_BASE[dsname] + p)
    origins = sp["test"]
    tj, ts = FP.truth(fd, origins, ev, qs, f"{dsname}_p{p}")       # cached by `make p2`
    L0 = M.spec(dsname)["lookback"]
    Xcal, Ycal = Dm.windows(ds, sp["cal"], mean, std, L0)
    Xte, Yte = Dm.windows(fd, origins, mean, std, L0)
    res = dict(dataset=dsname, path=p, seeds={})
    for seed in C.SEEDS:
        meta = json.load(open(os.path.join(RAW, f"{dsname}_s{seed}_test.json")))
        model = M.build(dsname, Xcal.shape[1], Ycal.shape[1], N)
        model.load_state_dict(torch.load(os.path.join(C.CACHE, "models", f"{dsname}_s{seed}.pt")))
        model.eval()
        out = {}
        for name in CFGS:
            qm = Q.quantised_model(model, meta["configs"][name])
            rec = J.fit_recal(*M.predict(qm, Xcal), Ycal)
            pj, ps, oj, osg, crps = probs(M.predict(qm, Xte), rec, Yte, ev, qs)
            out[name] = dict(joint=corp(pj, oj, tj)[0], single=corp(ps, osg, ts)[0], crps=float(crps.mean()))
        res["seeds"][str(seed)] = out
    os.makedirs(RAW, exist_ok=True)
    with open(os.path.join(RAW, f"dc_{dsname}_p{p}.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(f"[decomp {dsname} p{p}] done", flush=True)


# ------------------------------------------------------------------ (b) fixed test split, every stream
def real(dsname, seed):
    ds, mean, std, ev, qs = FP._setup(dsname)
    sp = ds["splits"]
    N = ds["Y"].shape[1]
    L0 = M.spec(dsname)["lookback"]
    Xcal, Ycal = Dm.windows(ds, sp["cal"], mean, std, L0)
    Xte, Yte = Dm.windows(ds, sp["test"], mean, std, L0)
    meta = json.load(open(os.path.join(RAW, f"{dsname}_s{seed}_test.json")))
    model = M.build(dsname, Xcal.shape[1], Ycal.shape[1], N)
    model.load_state_dict(torch.load(os.path.join(C.CACHE, "models", f"{dsname}_s{seed}.pt")))
    model.eval()
    arr = {}
    for name in CFGS:
        qm = Q.quantised_model(model, meta["configs"][name])
        rec = J.fit_recal(*M.predict(qm, Xcal), Ycal)
        pj, ps, oj, osg, crps = probs(M.predict(qm, Xte), rec, Yte, ev, qs)
        for fam, (f, o) in (("joint", (pj, oj)), ("single", (ps, osg))):
            for k, v in corp(f, o)[1].items():
                arr[f"{name}|{fam}|{k}"] = v.astype(np.float64)
        arr[f"{name}|crps"] = crps
    os.makedirs(RAW, exist_ok=True)
    np.savez_compressed(os.path.join(RAW, f"dc_{dsname}_s{seed}.npz"), **arr)
    print(f"[decomp {dsname} s{seed}] done", flush=True)


# ------------------------------------------------------------------ aggregation
def _ratio_xboot(numj, denj, nums, dens):
    """Crossed path x seed bootstrap of (mean numj / mean denj) / (mean nums / mean dens)."""
    rng = np.random.default_rng(C.BOOT_SEED)
    P, S = numj.shape
    st = np.empty(C.BOOT_REPS)
    for b in range(C.BOOT_REPS):
        ip, is_ = rng.integers(0, P, P), rng.integers(0, S, S)
        sel = np.ix_(ip, is_)
        st[b] = (numj[sel].mean() / denj[sel].mean()) / (nums[sel].mean() / dens[sel].mean())
    return float(np.quantile(st, 0.025)), float(np.quantile(st, 0.975))


def aggregate():
    import aggregate as AG
    rows, summ = [], dict(synth={}, real={})

    def row(ds, block, cfg, qty, mean, lo, hi, **kw):
        r = dict(dataset=ds, block=block, config=cfg, quantity=qty, mean=float(mean), lo=float(lo), hi=float(hi))
        r.update(kw)
        rows.append(r)
        return r

    # (a) P2 paths: crossed bootstrap over paths x seeds
    for d in FP.SIM_BASE:
        runs = [json.load(open(os.path.join(RAW, f"dc_{d}_p{p}.json"))) for p in range(FP.K_PATHS)]
        S = [str(s) for s in C.SEEDS]
        v = lambda cfg, fam, k: np.array([[r["seeds"][s][cfg][fam][k] for s in S] for r in runs])
        out = {}
        for fam in ("joint", "single"):
            fp = {k: v("FP32", fam, k) for k in ("bs", "mcb", "dsc", "unc", "t", "t_mcb", "t_li")}
            out[fam] = {"FP32": {k: float(x.mean()) for k, x in fp.items()}}
            for cfg in CFGS[1:]:
                o = {}
                for k in ("bs", "mcb", "dsc", "t", "t_mcb", "t_li"):
                    V = 1e4 * (v(cfg, fam, k) - fp[k])
                    lo, hi = FP.xboot(V)
                    o[k] = row(d, "p2_" + fam, cfg, "d" + k + "_x1e4", V.mean(), lo, hi,
                               paths_pos=int((V.mean(1) > 0).sum()), seeds_pos=int((V.mean(0) > 0).sum()))
                # share of the realised excess that is lost discrimination (-dDSC / dBS)
                dB = v(cfg, fam, "bs") - fp["bs"]
                dD = v(cfg, fam, "dsc") - fp["dsc"]
                rng = np.random.default_rng(C.BOOT_SEED)
                st = []
                for _ in range(C.BOOT_REPS):
                    sel = np.ix_(rng.integers(0, FP.K_PATHS, FP.K_PATHS), rng.integers(0, len(S), len(S)))
                    st.append(-dD[sel].mean() / dB[sel].mean())
                o["dsc_share"] = row(d, "p2_" + fam, cfg, "dsc_share", -dD.mean() / dB.mean(),
                                     np.quantile(st, 0.025), np.quantile(st, 0.975))
                Tt = v(cfg, fam, "t") - fp["t"]
                Tl = v(cfg, fam, "t_li") - fp["t_li"]
                rng = np.random.default_rng(C.BOOT_SEED)
                st = []
                for _ in range(C.BOOT_REPS):
                    sel = np.ix_(rng.integers(0, FP.K_PATHS, FP.K_PATHS), rng.integers(0, len(S), len(S)))
                    st.append(Tl[sel].mean() / Tt[sel].mean())
                o["li_share"] = row(d, "p2_" + fam, cfg, "truth_li_share", Tl.mean() / Tt.mean(),
                                    np.quantile(st, 0.025), np.quantile(st, 0.975))
                out[fam][cfg] = o
        for cfg in CFGS[1:]:
            nj, ns = v(cfg, "joint", "bs") - v("FP32", "joint", "bs"), v(cfg, "single", "bs") - v("FP32", "single", "bs")
            m = (nj.mean() / v("FP32", "joint", "bs").mean()) / (ns.mean() / v("FP32", "single", "bs").mean())
            lo, hi = _ratio_xboot(nj, v("FP32", "joint", "bs"), ns, v("FP32", "single", "bs"))
            out.setdefault("rho_rel", {})[cfg] = row(d, "p2", cfg, "rho_rel", m, lo, hi)
        summ["synth"][d] = out

    # (b) fixed test split, every stream: hierarchical seed x block bootstrap (aggregate.hboot)
    for d in C.DATASETS:
        A = [dict(np.load(os.path.join(RAW, f"dc_{d}_s{s}.npz"))) for s in C.SEEDS]
        X = lambda key: np.stack([a[key] for a in A])                       # (S, n)
        out = {}
        for cfg in CFGS[1:]:
            o = {}
            for fam in ("joint", "single"):
                for k in ("bs", "mcb", "dsc"):
                    m, lo, hi, _ = AG.hboot(1e4 * (X(f"{cfg}|{fam}|{k}") - X(f"FP32|{fam}|{k}")))
                    o[f"{fam}_d{k}"] = row(d, "fixed_" + fam, cfg, "d" + k + "_x1e4", m, lo, hi)
                fpm = X(f"FP32|{fam}|bs").mean()
                m, lo, hi, _ = AG.hboot(100 * (X(f"{cfg}|{fam}|bs") - X(f"FP32|{fam}|bs")) / fpm)
                o[f"{fam}_rel"] = row(d, "fixed_" + fam, cfg, "dbs_rel_pct", m, lo, hi)
            fpc = X("FP32|crps").mean()
            m, lo, hi, _ = AG.hboot(100 * (X(f"{cfg}|crps") - X("FP32|crps")) / fpc)
            o["crps"] = row(d, "fixed", cfg, "dCRPS_pct", m, lo, hi)
            # rho_rel: same resamples for all four means (hboot caches indices by shape)
            _, _, _, bj = AG.hboot(X(f"{cfg}|joint|bs") - X("FP32|joint|bs"))
            _, _, _, fj = AG.hboot(X("FP32|joint|bs"))
            _, _, _, bs_ = AG.hboot(X(f"{cfg}|single|bs") - X("FP32|single|bs"))
            _, _, _, fs = AG.hboot(X("FP32|single|bs"))
            rb = (bj / fj) / (bs_ / fs)
            m = ((X(f"{cfg}|joint|bs") - X("FP32|joint|bs")).mean() / X("FP32|joint|bs").mean()) / \
                ((X(f"{cfg}|single|bs") - X("FP32|single|bs")).mean() / X("FP32|single|bs").mean())
            o["rho_rel"] = row(d, "fixed", cfg, "rho_rel", m, np.quantile(rb, 0.025), np.quantile(rb, 0.975))
            out[cfg] = o
        out["FP32"] = {f"{fam}_{k}": float(X(f"FP32|{fam}|{k}").mean()) for fam in ("joint", "single")
                       for k in ("bs", "mcb", "dsc", "unc")}
        summ["real"][d] = out

    # across-architecture association of the INT3 Brier excess with the CRPS change (P2 grid, descriptive)
    fr = list(csv.DictReader(open(os.path.join(C.RESULTS, "fresh_paths.csv"))))
    pick = lambda q: {(r["dataset"], r["config"]): float(r["mean"]) for r in fr if r["block"] == "grid" and r["quantity"] == q}
    R, Cr = pick("R_x1e4"), pick("dCRPS_pct")
    keys = sorted(R)
    from scipy.stats import pearsonr, spearmanr
    a, b = np.array([R[k] for k in keys]), np.array([Cr[k] for k in keys])
    summ["arch_assoc"] = dict(n=len(keys), pearson=float(pearsonr(a, b)[0]), spearman=float(spearmanr(a, b)[0]))
    with open(os.path.join(C.RESULTS, "decomp.csv"), "w", newline="") as f:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("dataset", "block", "config", "quantity"), k))
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(C.RESULTS, "decomp.json"), "w") as f:
        json.dump(summ, f, indent=1, default=float)


if __name__ == "__main__":
    if sys.argv[1] == "synth":
        synth(sys.argv[2], int(sys.argv[3]))
    elif sys.argv[1] == "real":
        real(sys.argv[2], int(sys.argv[3]))
    else:
        aggregate()
