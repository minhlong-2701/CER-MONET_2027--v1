"""Protocol P2 (protocols/P2_fresh_paths.md, fixed and timestamped before running): multi-path confirmatory
test of G1, architecture sweep over the 12 base-model grid specifications, marginal controls and a
regime-conditional recalibration control, on K=20 fresh synthetic paths per process.

usage: python fresh_paths.py train <dataset> <spec> <seed>   -> cache/grid/<dataset>_k<spec>_s<seed>.pt
       python fresh_paths.py path <dataset> <p>              -> results/raw/p2_<dataset>_p<p>.json
       python fresh_paths.py aggregate                       -> results/fresh_paths.{csv,json}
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

import config as C
import data as Dm
import jointeval as J
import model as M
import quant as Q
from tune_base import GRID

K_PATHS = 20
SIM_BASE = {"synth_gauss": 20000, "synth_t4": 21000}
DEPLOYED = ["FP32", "U3", "HAWQ-MSE@3", "JERA@3"]
DEP_CFGS = ["U3", "HAWQ-MSE@3"]
STRIDE_GRID = 4
LEVELS = [0.90, 0.95, 0.99]
RAW = os.path.join(C.RESULTS, "raw")
GDIR = os.path.join(C.CACHE, "grid")


def _setup(dsname):
    ds = Dm.load(dsname)
    sp = ds["splits"]
    R = ds["Y"][: sp["train"][-1] + C.HORIZON + 1]
    mean, std = R.mean(0), R.std(0)
    ev = J.Events(ds, mean, std)
    qs = np.quantile(R, LEVELS, axis=0)                                  # (3, N) single-channel thresholds
    return ds, mean, std, ev, qs


def single_ind(xraw, qs):
    """xraw (..., H, N) -> bool (..., 3*H*N) single-channel exceedances."""
    o = xraw[..., None, :, :] > qs[:, None, :]
    return o.reshape(o.shape[:-3] + (-1,))


# ------------------------------------------------------------------ training (grid)
def train(dsname, k, seed):
    ds, mean, std, ev, qs = _setup(dsname)
    sp, s = GRID[k], ds["splits"]
    Xtr, Ytr = Dm.windows(ds, s["train"], mean, std, sp["lookback"])
    Xcal, Ycal = Dm.windows(ds, s["cal"], mean, std, sp["lookback"])
    model = M.train(Xtr, Ytr, Xcal, Ycal, seed, dsname=dsname, n_chan=ds["Y"].shape[1], sp=sp)
    os.makedirs(GDIR, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(GDIR, f"{dsname}_k{k}_s{seed}.pt"))
    print(f"[grid {dsname} k{k} s{seed}] trained", flush=True)


def load_grid(dsname, k, seed, d_in, d_out, n):
    m = M.build(dsname, d_in, d_out, n, GRID[k])
    m.load_state_dict(torch.load(os.path.join(GDIR, f"{dsname}_k{k}_s{seed}.pt")))
    m.eval()
    return m


# ------------------------------------------------------------------ evaluation
class CondRecal:
    """Per-coordinate quantile recalibration fitted separately within regime tertiles."""

    def __init__(self, pred, y, bins):
        self.r = [J.fit_recal(*(p[bins == b] for p in pred), y[bins == b]) for b in range(3)]


def _map(rec, z, bins):
    if isinstance(rec, CondRecal):
        out = np.empty_like(z)
        for b in range(3):
            m = bins == b
            if m.any():
                out[m] = rec.r[b].map(z[m])
        return out
    return rec.map(z)


def ev_all(pred, rec, y, ev, qs, pj, ps, bins=None, cop_from=None, full=True, S=C.N_SAMPLES, chunk=256):
    """Window-mean scalars for one configuration. pj/ps: true joint / single-channel probabilities."""
    mu, F, D = pred
    W = len(y)
    sd = J.marg_sd(F, D)
    Fc, Dc = (F, D) if cop_from is None else (cop_from[1], cop_from[2])
    pjh = np.empty((W, pj.shape[1]), np.float32)
    psh = np.empty((W, ps.shape[1]), np.float32)
    crps, es = np.empty(W), np.empty(W)
    for c0 in range(0, W, chunk):
        idx = np.arange(c0, min(W, c0 + chunk))
        z = J.model_scores(Fc[idx], Dc[idx], c0 // chunk, S)
        z = _map(rec, z, None if bins is None else bins[idx])
        X = mu[idx][:, None, :] + sd[idx][:, None, :] * z
        xr = ev.to_raw(X)
        pjh[idx] = ev.indicators(xr).mean(1)
        psh[idx] = single_ind(xr, qs).mean(1)
        if full:
            crps[idx] = (np.abs(X - y[idx][:, None, :]).mean(1) - 0.5 * np.abs(X - np.roll(X, 1, axis=1)).mean(1)).mean(1)
            es[idx] = J.energy_score(X, y[idx])
    yr = ev.to_raw(y)
    oj = ev.indicators(yr).astype(np.float32)
    osg = single_ind(yr, qs).astype(np.float32)
    out = dict(brier=float(((pjh - oj) ** 2).mean()), sq=float(((pjh - pj) ** 2).mean()),
               brier_m=float(((psh - osg) ** 2).mean()), sq_m=float(((psh - ps) ** 2).mean()))
    if full:
        out.update(crps=float(crps.mean()), es=float(es.mean()))
        if not isinstance(rec, CondRecal):
            lo, hi, med = mu + sd * rec.lo, mu + sd * rec.hi, mu + sd * rec.med
            cov = ((y >= lo) & (y <= hi)).astype(np.float64)
            out["cov"] = float(cov.mean())
            out["covdev"] = float(np.abs(cov.mean(0).reshape(C.HORIZON, -1) - (1 - C.ALPHA)).mean())
            out["mase"] = float((np.abs(ev.to_raw(med) - yr) / ev.scale).mean())
    return out


def truth(fd, origins, ev, qs, tag):
    cache = os.path.join(C.CACHE, f"truthP2_{tag}.npz")
    if os.path.exists(cache):
        a = np.load(cache)
        return a["pj"], a["ps"]
    proc = fd["proc"]
    pj = np.empty((len(origins), len(ev.names)), np.float32)
    ps = np.empty((len(origins), 3 * C.HORIZON * fd["Y"].shape[1]), np.float32)
    for c0 in range(0, len(origins), 100):
        o = origins[c0: c0 + 100]
        paths = proc.truth_samples(fd["z"][o], fd["c"][o], o, C.TRUTH_SAMPLES, seed=[C.CRN_SEED, 8, c0])
        pj[c0: c0 + len(o)] = ev.indicators(paths).mean(1)
        ps[c0: c0 + len(o)] = single_ind(paths, qs).mean(1)
    os.makedirs(C.CACHE, exist_ok=True)
    tmp = cache + f".tmp{os.getpid()}.npz"
    np.savez_compressed(tmp, pj=pj, ps=ps)
    os.replace(tmp, cache)
    return pj, ps


def fresh_ds(ds, sim_seed):
    x, z, c = ds["proc"].simulate(C.SYNTH["T"], seed=sim_seed)
    hours = np.arange(len(x)) % 24
    cov = np.concatenate([Dm._calendar(hours), c[:, None].astype(np.float32)], 1)
    return dict(name=ds["name"] + "_p2", Y=x, cov=cov, proc=ds["proc"], z=z, c=c)


def path(dsname, p):
    ds, mean, std, ev, qs = _setup(dsname)
    sp = ds["splits"]
    N = ds["Y"].shape[1]
    sim_seed = SIM_BASE[dsname] + p
    fd = fresh_ds(ds, sim_seed)
    origins = sp["test"]
    pj, ps = truth(fd, origins, ev, qs, f"{dsname}_p{p}")
    # regime tertiles (observed covariate c at the origin), edges from the calibration origins
    edges = np.quantile(ds["c"][sp["cal"]], [1 / 3, 2 / 3])
    bcal = np.digitize(ds["c"][sp["cal"]], edges)
    bte = np.digitize(fd["c"][origins], edges)
    W = {}
    for L in (48, 168):
        W[L] = (Dm.windows(ds, sp["cal"], mean, std, L), Dm.windows(fd, origins, mean, std, L))
    Yte = W[48][1][1]
    res = dict(dataset=dsname, path=p, sim_seed=sim_seed, n_origins=int(len(origins)),
               pq_joint=float((pj * (1 - pj)).mean()), pq_single=float((ps * (1 - ps)).mean()), deployed={}, grid={})
    sl = np.arange(0, len(origins), STRIDE_GRID)
    res["pq_joint_grid"] = float((pj[sl] * (1 - pj[sl])).mean())
    res["pq_single_grid"] = float((ps[sl] * (1 - ps[sl])).mean())
    # ---------------- (a) deployed models
    L0 = M.spec(dsname)["lookback"]
    (Xcal, Ycal), (Xte, _) = W[L0]
    for seed in C.SEEDS:
        meta = json.load(open(os.path.join(RAW, f"{dsname}_s{seed}_test.json")))
        model = M.build(dsname, Xcal.shape[1], Ycal.shape[1], N)
        model.load_state_dict(torch.load(os.path.join(C.CACHE, "models", f"{dsname}_s{seed}.pt")))
        model.eval()
        preds, out = {}, {}
        for name in DEPLOYED:
            qm = Q.quantised_model(model, meta["configs"][name])
            preds[name] = M.predict(qm, Xte)
            pc = M.predict(qm, Xcal)
            rec = J.fit_recal(*pc, Ycal)
            out[name] = ev_all(preds[name], rec, Yte, ev, qs, pj, ps)
            if name in ("FP32", "U3"):
                out[name + "|cond"] = ev_all(preds[name], CondRecal(pc, Ycal, bcal), Yte, ev, qs, pj, ps,
                                             bins=bte, full=False)
            if name == "FP32":
                rec_fp = rec
        for name in DEP_CFGS:
            out[name + "|dep"] = ev_all(preds["FP32"], rec_fp, Yte, ev, qs, pj, ps, cop_from=preds[name], full=False)
        res["deployed"][seed] = out
    # ---------------- (b) architecture grid, FP32 and uniform INT3 only, every STRIDE_GRID-th origin
    for k, g in enumerate(GRID):
        (Xcal, Ycal), (Xte, Yt) = W[g["lookback"]]
        Xs, Ys = Xte[sl], Yt[sl]
        for seed in C.SEEDS:
            model = load_grid(dsname, k, seed, Xcal.shape[1], Ycal.shape[1], N)
            nl = len(model.quant_layers())
            out, preds = {}, {}
            for name, al in (("FP32", None), ("U3", [3] * nl)):
                qm = model if al is None else Q.quantised_model(model, al)
                preds[name] = M.predict(qm, Xs)
                rec = J.fit_recal(*M.predict(qm, Xcal), Ycal)
                o = ev_all(preds[name], rec, Ys, ev, qs, pj[sl], ps[sl])
                out[name] = {kk: o[kk] for kk in ("brier", "sq", "brier_m", "sq_m", "mase", "covdev", "crps")}
                if name == "FP32":
                    rec_fp = rec
            out["U3|dep"] = ev_all(preds["FP32"], rec_fp, Ys, ev, qs, pj[sl], ps[sl], cop_from=preds["U3"], full=False)
            res["grid"][f"k{k}_s{seed}"] = out
    os.makedirs(RAW, exist_ok=True)
    with open(os.path.join(RAW, f"p2_{dsname}_p{p}.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(f"[p2 {dsname} p{p}] done", flush=True)


# ------------------------------------------------------------------ aggregation
def xboot(V, reps=C.BOOT_REPS, level=0.95, num=None, den=None):
    """Crossed bootstrap over paths (rows) and seeds (cols). If num/den are given, the statistic is
    mean(num)/mean(den) over the resampled cells (den may be per path, shape (P,))."""
    rng = np.random.default_rng(C.BOOT_SEED)
    P, S = (V if V is not None else num).shape
    stats = np.empty(reps)
    for b in range(reps):
        ip, is_ = rng.integers(0, P, P), rng.integers(0, S, S)
        if V is not None:
            stats[b] = V[np.ix_(ip, is_)].mean()
        else:
            dd = den[ip].mean() if den.ndim == 1 else den[np.ix_(ip, is_)].mean()
            stats[b] = num[np.ix_(ip, is_)].mean() / dd
    a = (1 - level) / 2
    return float(np.quantile(stats, a)), float(np.quantile(stats, 1 - a))


def path_t(V):
    from scipy.stats import t as tdist
    m = V.mean(1)
    h = tdist.ppf(0.975, len(m) - 1) * m.std(ddof=1) / np.sqrt(len(m))
    return float(m.mean() - h), float(m.mean() + h)


def aggregate():
    gates = json.load(open(os.path.join(C.ROOT, "gates.json")))["G1_premise"]
    rows, summ = [], dict(deployed={}, grid={}, decisions={})

    def add(ds, block, cfg, qty, V, scale, level=0.95, extra=None):
        lo, hi = xboot(scale * V, level=level)
        tlo, thi = path_t(scale * V)
        r = dict(dataset=ds, block=block, config=cfg, quantity=qty, mean=float(scale * V.mean()), lo=lo, hi=hi,
                 t_lo=tlo, t_hi=thi, seeds_pos=int((V.mean(0) > 0).sum()), paths_pos=int((V.mean(1) > 0).sum()),
                 level=level)
        if extra:
            r.update(extra)
        rows.append(r)
        return r

    for d in SIM_BASE:
        runs = [json.load(open(os.path.join(RAW, f"p2_{d}_p{p}.json"))) for p in range(K_PATHS)]
        S = [str(s) for s in C.SEEDS]
        dep = lambda cfg, key: np.array([[r["deployed"][s][cfg][key] for s in S] for r in runs])
        pqj = np.array([r["pq_joint"] for r in runs])
        pqs = np.array([r["pq_single"] for r in runs])
        fp = {k: dep("FP32", k) for k in ("brier", "sq", "brier_m", "sq_m", "crps", "es", "mase")}
        D = {}
        for cfg in DEPLOYED[1:]:
            D[cfg] = dict(
                R=add(d, "deployed", cfg, "R_x1e4", dep(cfg, "brier") - fp["brier"], 1e4),
                T=add(d, "deployed", cfg, "T_x1e4", dep(cfg, "sq") - fp["sq"], 1e4),
                Rm=add(d, "deployed", cfg, "Rsingle_x1e4", dep(cfg, "brier_m") - fp["brier_m"], 1e4),
                Tm=add(d, "deployed", cfg, "Tsingle_x1e4", dep(cfg, "sq_m") - fp["sq_m"], 1e4),
                Rrel=add(d, "deployed", cfg, "Rrel_pct", (dep(cfg, "brier") - fp["brier"]) / fp["brier"].mean(), 100),
                Rmrel=add(d, "deployed", cfg, "Rsinglerel_pct", (dep(cfg, "brier_m") - fp["brier_m"]) / fp["brier_m"].mean(), 100),
                crps=add(d, "deployed", cfg, "dCRPS_pct", (dep(cfg, "crps") - fp["crps"]) / fp["crps"].mean(), 100),
                es=add(d, "deployed", cfg, "dES_pct", (dep(cfg, "es") - fp["es"]) / fp["es"].mean(), 100),
                mase=add(d, "deployed", cfg, "dMASE_pct", (dep(cfg, "mase") - fp["mase"]) / fp["mase"].mean(), 100),
                covdev=float(dep(cfg, "covdev").mean()), cov=float(dep(cfg, "cov").mean()))
            # normalised excess ratio rho = (T_joint/pq_joint) / (T_single/pq_single)
            Tj, Ts = dep(cfg, "sq") - fp["sq"], dep(cfg, "sq_m") - fp["sq_m"]
            Nj, Ns = Tj.mean() / pqj.mean(), Ts.mean() / pqs.mean()
            rng = np.random.default_rng(C.BOOT_SEED)
            st = []
            for _ in range(C.BOOT_REPS):
                ip, is_ = rng.integers(0, K_PATHS, K_PATHS), rng.integers(0, len(S), len(S))
                st.append((Tj[np.ix_(ip, is_)].mean() / pqj[ip].mean()) / (Ts[np.ix_(ip, is_)].mean() / pqs[ip].mean()))
            D[cfg]["rho"] = dict(mean=float(Nj / Ns), lo=float(np.quantile(st, 0.025)), hi=float(np.quantile(st, 0.975)),
                                 Nj_pct=float(100 * Nj), Ns_pct=float(100 * Ns))
            rows.append(dict(dataset=d, block="deployed", config=cfg, quantity="rho", mean=Nj / Ns,
                             lo=D[cfg]["rho"]["lo"], hi=D[cfg]["rho"]["hi"]))
        for cfg in DEP_CFGS:
            D[cfg]["Rdep"] = add(d, "deployed", cfg, "Rdep_x1e4", dep(cfg + "|dep", "brier") - fp["brier"], 1e4)
            D[cfg]["Rdep_bonf"] = add(d, "deployed", cfg, "Rdep_bonf_x1e4", dep(cfg + "|dep", "brier") - fp["brier"],
                                      1e4, level=0.975)
            D[cfg]["Tdep"] = add(d, "deployed", cfg, "Tdep_x1e4", dep(cfg + "|dep", "sq") - fp["sq"], 1e4)
        # conditional recalibration control
        for q in ("brier", "sq", "brier_m", "sq_m"):
            Vg = dep("U3", q) - fp[q]
            Vc = dep("U3|cond", q) - dep("FP32|cond", q)
            add(d, "cond", "U3", q + "_cond_x1e4", Vc, 1e4)
            rng = np.random.default_rng(C.BOOT_SEED)
            st = []
            for _ in range(C.BOOT_REPS):
                ip, is_ = rng.integers(0, K_PATHS, K_PATHS), rng.integers(0, len(S), len(S))
                st.append(1 - Vc[np.ix_(ip, is_)].mean() / Vg[np.ix_(ip, is_)].mean())
            rows.append(dict(dataset=d, block="cond", config="U3", quantity=q + "_removed_share",
                             mean=float(1 - Vc.mean() / Vg.mean()), lo=float(np.quantile(st, 0.025)),
                             hi=float(np.quantile(st, 0.975))))
        add(d, "cond", "FP32", "fp_cond_minus_glob_brier_x1e4", dep("FP32|cond", "brier") - fp["brier"], 1e4)
        add(d, "cond", "FP32", "fp_cond_minus_glob_sq_x1e4", dep("FP32|cond", "sq") - fp["sq"], 1e4)
        summ["deployed"][d] = dict(fp_brier=float(fp["brier"].mean()), fp_mase=float(fp["mase"].mean()),
                                   fp_brier_path_min=float(fp["brier"].mean(1).min()),
                                   fp_brier_path_max=float(fp["brier"].mean(1).max()),
                                   D={c: {k: v for k, v in D[c].items()} for c in D})
        # ---------------- architecture grid
        G = {}
        for k, g in enumerate(GRID):
            gv = lambda cfg, key: np.array([[r["grid"][f"k{k}_s{s}"][cfg][key] for s in S] for r in runs])
            fpb = gv("FP32", "brier")
            G[k] = dict(spec=g,
                        R=add(d, "grid", f"k{k}", "R_x1e4", gv("U3", "brier") - fpb, 1e4, extra=dict(**g)),
                        T=add(d, "grid", f"k{k}", "T_x1e4", gv("U3", "sq") - gv("FP32", "sq"), 1e4, extra=dict(**g)),
                        Tm=add(d, "grid", f"k{k}", "Tsingle_x1e4", gv("U3", "sq_m") - gv("FP32", "sq_m"), 1e4, extra=dict(**g)),
                        Rdep=add(d, "grid", f"k{k}", "Rdep_x1e4", gv("U3|dep", "brier") - fpb, 1e4, extra=dict(**g)),
                        Tdep=add(d, "grid", f"k{k}", "Tdep_x1e4", gv("U3|dep", "sq") - gv("FP32", "sq"), 1e4, extra=dict(**g)),
                        mase=add(d, "grid", f"k{k}", "dMASE_pct", (gv("U3", "mase") - gv("FP32", "mase")) / gv("FP32", "mase").mean(), 100, extra=dict(**g)),
                        fp_mase=float(gv("FP32", "mase").mean()), fp_brier=float(fpb.mean()),
                        crps=add(d, "grid", f"k{k}", "dCRPS_pct", (gv("U3", "crps") - gv("FP32", "crps")) / gv("FP32", "crps").mean(), 100, extra=dict(**g)))
        summ["grid"][d] = {str(k): dict(spec=v["spec"], R=[v["R"]["mean"], v["R"]["lo"], v["R"]["hi"]],
                                        fp_mase=v["fp_mase"]) for k, v in G.items()}
        summ.setdefault("_G", {})[d] = G
        summ.setdefault("_D", {})[d] = D
    # ---------------- decisions (protocol section 5)
    DD, GG = summ.pop("_D"), summ.pop("_G")
    dec = summ["decisions"]
    g1a = {d: bool(DD[d]["U3"]["R"]["lo"] > 0 and abs(DD[d]["U3"]["mase"]["mean"]) <= gates["max_abs_dmase_pct"]
                   and DD[d]["U3"]["covdev"] <= gates["max_covdev"]) for d in SIM_BASE}
    g1b = {d: {c: bool(DD[d][c]["Rdep_bonf"]["lo"] > 0 and DD[d][c]["Rdep_bonf"]["seeds_pos"] >= gates["min_seeds"])
               for c in DEP_CFGS} for d in SIM_BASE}
    dec["G1a_multipath"] = dict(per_dataset=g1a, passed=all(g1a.values()))
    dec["G1b_multipath"] = dict(per_dataset=g1b, passed=all(any(v.values()) for v in g1b.values()))
    holds = {str(k): bool(all(GG[d][k]["R"]["lo"] > 0 for d in SIM_BASE)) for k in range(len(GRID))}
    dec["architecture_holds"] = holds
    dec["architecture_holds_count"] = int(sum(holds.values()))
    dec["rho_U3_above_1"] = {d: bool(DD[d]["U3"]["rho"]["lo"] > 1) for d in SIM_BASE}
    dec["reframe_as_conditional_calibration"] = not all(dec["rho_U3_above_1"].values())
    with open(os.path.join(C.RESULTS, "fresh_paths.csv"), "w", newline="") as f:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("dataset", "block", "config", "quantity"), k))
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(C.RESULTS, "fresh_paths.json"), "w") as f:
        json.dump(summ, f, indent=1, default=float)
    print(json.dumps(summ["decisions"], indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif sys.argv[1] == "path":
        path(sys.argv[2], int(sys.argv[3]))
    else:
        aggregate()
