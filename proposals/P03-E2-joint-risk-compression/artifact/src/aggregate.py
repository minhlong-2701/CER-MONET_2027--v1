"""Aggregate per-job outputs: seed-averaged metrics, moving-block bootstrap CIs, paired tests with
Holm correction, the frozen decision gates, and every CSV used by render.py.

usage: python aggregate.py <split: sel|test>
"""
import os as _os
for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "2")

import csv
import glob
import json
import os
import sys

import numpy as np

import config as C

BASELINES = ["HAWQ-MSE", "Fisher-NLL", "TQS-PTQ", "CovPres", "KL-Pres"]
ALLOCATORS = BASELINES + ["JERA"]
ABLATIONS = ["JERA", "JERA-T", "JERA-raw"]
UNIFORM = ["U8", "U6", "U4", "U3", "U2"]
DSETS = C.DATASETS


def load(split):
    out = {}
    for d in DSETS:
        runs = []
        for s in C.SEEDS:
            p = os.path.join(C.RESULTS, "raw", f"{d}_s{s}_{split}")
            if os.path.exists(p + ".npz"):
                runs.append((dict(np.load(p + ".npz")), json.load(open(p + ".json"))))
        if runs:
            out[d] = runs
    return out


def seedavg(runs, key):
    return np.mean([r[0][key].astype(np.float64) for r in runs], 0)


def block_index(n, reps, L, rng):
    nb = int(np.ceil(n / L))
    starts = rng.integers(0, n - L + 1, size=(reps, nb))
    idx = (starts[:, :, None] + np.arange(L)).reshape(reps, -1)[:, :n]
    return idx


_IDX = {}


def boot(x, reps=C.BOOT_REPS):
    """Moving-block bootstrap of the mean of a per-origin series (same resamples for equal n)."""
    n = len(x)
    if n not in _IDX:
        _IDX[n] = block_index(n, reps, C.BLOCK_LEN, np.random.default_rng(C.BOOT_SEED))
    bm = x[_IDX[n]].mean(1)
    return float(x.mean()), float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975)), bm


def st(runs, key):
    """Per-seed per-origin values, shape (S, n)."""
    return np.stack([r[0][key].astype(np.float64) for r in runs])


_HIDX = {}


def hboot(X, reps=C.BOOT_REPS):
    """Hierarchical bootstrap of the grand mean of X (S seeds x n origins): resample seeds with
    replacement, then moving blocks of origins (same block scheme as `boot`). Captures training-seed
    variance as well as serial dependence. Returns mean, 2.5%, 97.5%, replicate means."""
    S, n = X.shape
    key = (S, n)
    if key not in _HIDX:
        rng = np.random.default_rng(C.BOOT_SEED + 1)
        _HIDX[key] = (rng.integers(0, S, size=(reps, S)), block_index(n, reps, C.BLOCK_LEN, rng))
    sd, idx = _HIDX[key]
    bm = np.empty(reps)
    for c0 in range(0, reps, 100):
        sl = slice(c0, min(reps, c0 + 100))
        bm[sl] = X[sd[sl][:, :, None], idx[sl][:, None, :]].mean((1, 2))
    return float(X.mean()), float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975)), bm


def pval(bm):
    """Two-sided bootstrap p-value for mean difference = 0 (percentile method)."""
    reps = len(bm)
    p = 2 * min((bm <= 0).mean(), (bm >= 0).mean())
    return float(max(p, 1.0 / reps))


def holm(ps):
    m = len(ps)
    order = np.argsort(ps)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def write_csv(name, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    for r in rows[1:]:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(C.RESULTS, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def seed_scalar(runs, key):
    return float(np.mean([r[1]["scalars"][key] for r in runs]))


def main(split):
    data = load(split)
    suf = "" if split == "test" else "_" + split
    summ = {"split": split, "note": "seed-averaged over model seeds; 95% moving-block bootstrap CIs"}
    premise, dose, allocs, stats, abl, rel, bytes_rows, pchan = [], [], [], [], [], [], [], []
    tstats = []   # secondary, post-hoc (not gated): truth-based comparisons on synthetic streams
    for d, runs in data.items():
        meta = runs[0][1]
        synth = d.startswith("synth")
        fp = {k: seedavg(runs, f"FP32|marg|{k}") for k in ["brier", "mase", "cov"]}
        fp_raw = seedavg(runs, "FP32|raw|brier")
        summ[f"{d}_n_seeds"] = len(runs)
        summ[f"{d}_n_windows"] = meta["n_windows"]
        summ[f"{d}_fp_brier"] = float(fp["brier"].mean())
        summ[f"{d}_base_rate"] = float(np.mean([r[1]["scalars"]["base_rate_main"] for r in runs]))
        summ[f"{d}_fp_bytes"] = meta["bytes"]["FP32"]
        summ[f"{d}_params"] = meta["params"]
        # ---------------- premise / dose-response (uniform precision)
        for cfg in ["FP32"] + UNIFORM + [f"{m}@{C.PRIMARY_BUDGET}" for m in ["HAWQ-MSE", "JERA"]]:
            row = dict(dataset=d, config=cfg, kbytes=np.mean([r[1]["bytes"][cfg] for r in runs]) / 1024)
            b = seedavg(runs, f"{cfg}|marg|brier")
            br = seedavg(runs, f"{cfg}|raw|brier")
            mase = seedavg(runs, f"{cfg}|marg|mase")
            row["mase"] = float(mase.mean())
            row["dmase_pct"] = 100 * (mase.mean() / fp["mase"].mean() - 1)
            row["cov"] = float(seedavg(runs, f"{cfg}|marg|cov").mean())
            row["es"] = float(seedavg(runs, f"{cfg}|marg|es").mean())
            row["vs"] = float(seedavg(runs, f"{cfg}|marg|vs").mean())
            row["covdev"] = seed_scalar(runs, f"{cfg}|marg|covdev")
            if f"{cfg}|raw|cov" in runs[0][0]:
                row["cov_raw"] = float(seedavg(runs, f"{cfg}|raw|cov").mean())
                row["covdev_raw"] = seed_scalar(runs, f"{cfg}|raw|covdev")
            row["brier_raw_x1e4"] = 1e4 * (br.mean() - fp_raw.mean())
            m, lo_o, hi_o, _ = boot(1e4 * (b - fp["brier"]))          # frozen-gate procedure
            _, lo, hi, _ = hboot(1e4 * (st(runs, f"{cfg}|marg|brier") - st(runs, "FP32|marg|brier")))
            row.update(dbrier_x1e4=m, dbrier_lo=lo, dbrier_hi=hi, dbrier_lo_o=lo_o, dbrier_hi_o=hi_o,
                       dbrier_pct=100 * (b.mean() / fp["brier"].mean() - 1))
            if cfg != "FP32":
                dep = seedavg(runs, f"{cfg}|deponly|brier")
                mo = seedavg(runs, f"{cfg}|margonly|brier")
                m, lo_o, hi_o, bm_o = boot(1e4 * (dep - fp["brier"]))
                _, lo, hi, bm = hboot(1e4 * (st(runs, f"{cfg}|deponly|brier") - st(runs, "FP32|marg|brier")))
                row.update(dep_x1e4=m, dep_lo=lo, dep_hi=hi, dep_p=pval(bm), dep_lo_o=lo_o, dep_hi_o=hi_o,
                           dep_p_o=pval(bm_o),
                           dep_seeds_pos=int(sum((r[0][f"{cfg}|deponly|brier"].mean() >
                                                  r[0]["FP32|marg|brier"].mean()) for r in runs)))
                row["margonly_x1e4"] = 1e4 * (mo.mean() - fp["brier"].mean())
                row["corr_mad"] = seed_scalar(runs, f"{cfg}|corr_mad")
                if synth:
                    ae = seedavg(runs, f"{cfg}|marg|abserr")
                    ae_fp = seedavg(runs, "FP32|marg|abserr")
                    fpS = st(runs, "FP32|marg|abserr")
                    m, lo, hi, bm = hboot(1e3 * (st(runs, f"{cfg}|marg|abserr") - fpS))
                    row.update(abserr=float(ae.mean()), dabserr_x1e3=m, dabserr_lo=lo, dabserr_hi=hi)
                    dae = seedavg(runs, f"{cfg}|deponly|abserr")
                    m, lo, hi, _ = hboot(1e3 * (st(runs, f"{cfg}|deponly|abserr") - fpS))
                    row.update(dep_dabserr_x1e3=m, dep_dabserr_lo=lo, dep_dabserr_hi=hi)
                    m, lo, hi, _ = hboot(1e3 * (st(runs, f"{cfg}|margonly|abserr") - fpS))
                    row.update(marg_dabserr_x1e3=m, marg_dabserr_lo=lo, marg_dabserr_hi=hi)
                    # squared error against the truth: its difference IS the expected Brier excess
                    sqS = st(runs, "FP32|marg|sqerr")
                    m, lo, hi, _ = hboot(1e4 * (st(runs, f"{cfg}|marg|sqerr") - sqS))
                    row.update(dexpbrier_x1e4=m, dexpbrier_lo=lo, dexpbrier_hi=hi)
            else:
                row.update(dep_x1e4=0.0, corr_mad=0.0)
                if synth:
                    row["abserr"] = float(seedavg(runs, "FP32|marg|abserr").mean())
            premise.append(row)
            if cfg in UNIFORM or cfg == "FP32":
                drow = dict(dataset=d, bits=32 if cfg == "FP32" else int(cfg[1:]),
                            raw=row["brier_raw_x1e4"], marg=row["dbrier_x1e4"], marg_pct=row["dbrier_pct"],
                            dep=row.get("dep_x1e4", 0.0), margonly=row.get("margonly_x1e4", 0.0),
                            dmase=row["dmase_pct"], corr=row.get("corr_mad", 0.0))
                if synth:
                    base = seedavg(runs, "FP32|marg|abserr").mean()
                    base_raw = seedavg(runs, "FP32|raw|abserr").mean()
                    drow["raw_abserr_x1e3"] = 1e3 * (seedavg(runs, f"{cfg}|raw|abserr").mean() - base_raw)
                    drow["marg_abserr_x1e3"] = 1e3 * (seedavg(runs, f"{cfg}|marg|abserr").mean() - base)
                    drow["dep_abserr_x1e3"] = (1e3 * (seedavg(runs, f"{cfg}|deponly|abserr").mean() - base)
                                               if cfg != "FP32" else 0.0)
                dose.append(drow)
        # ---------------- allocators at matched bytes
        for bb in C.BUDGET_BITS:
            tag = f"@{bb}" if bb != int(bb) else f"@{int(bb)}"
            jera = seedavg(runs, f"JERA{tag}|marg|brier")
            comps, ps = [], []
            ref_uniform = f"U{int(np.floor(bb))}"
            for m_ in ALLOCATORS + ABLATIONS[1:] + [ref_uniform]:
                cfg = m_ if m_.startswith("U") else f"{m_}{tag}"
                b = seedavg(runs, f"{cfg}|marg|brier")
                row = dict(dataset=d, budget=bb, method=m_, kbytes=np.mean([r[1]["bytes"][cfg] for r in runs]) / 1024,
                           budget_kbytes=np.mean([r[1]["budgets"][str(bb)] for r in runs]) / 1024)
                m, lo, hi, _ = hboot(1e4 * (st(runs, f"{cfg}|marg|brier") - st(runs, "FP32|marg|brier")))
                row.update(dbrier_x1e4=m, dbrier_lo=lo, dbrier_hi=hi,
                           dbrier_pct=100 * (b.mean() / fp["brier"].mean() - 1))
                for k in ["es", "vs", "pin95", "pin99", "exc95", "exc99", "mase", "cov",
                          "brier_AGG", "brier_KOFN", "brier_PEAK"]:
                    row[k] = float(seedavg(runs, f"{cfg}|marg|{k}").mean())
                row["covdev"] = seed_scalar(runs, f"{cfg}|marg|covdev")
                row["corr_mad"] = seed_scalar(runs, f"{cfg}|corr_mad")
                dep = seedavg(runs, f"{cfg}|deponly|brier")
                row["dep_x1e4"] = 1e4 * (dep.mean() - fp["brier"].mean())
                row["copula_x1e4"] = 1e4 * (seedavg(runs, f"{cfg}|copula|brier").mean() - fp["brier"].mean())
                row["raw_x1e4"] = 1e4 * (seedavg(runs, f"{cfg}|raw|brier").mean() - fp_raw.mean())
                if synth:
                    row["abserr_x1e3"] = 1e3 * float(seedavg(runs, f"{cfg}|marg|abserr").mean())
                row["alloc_seed0"] = "-".join(str(x) for x in runs[0][1]["configs"][cfg])
                if m_ != "JERA" and m_ not in ABLATIONS:
                    diff = 1e4 * (jera - b)
                    _, _, _, bm_o = boot(diff)                                  # frozen-gate procedure
                    mm, lo, hi, bm = hboot(1e4 * (st(runs, f"JERA{tag}|marg|brier") - st(runs, f"{cfg}|marg|brier")))
                    wins = int(sum(r[0][f"JERA{tag}|marg|brier"].mean() < r[0][f"{cfg}|marg|brier"].mean()
                                   for r in runs))
                    comps.append(dict(dataset=d, budget=bb, baseline=m_, diff_x1e4=mm, lo=lo, hi=hi,
                                      p=pval(bm), p_o=pval(bm_o), seeds_jera_better=wins, n_seeds=len(runs)))
                    ps.append(comps[-1]["p"])
                allocs.append(row)
            adj = holm(np.array(ps))
            adj_o = holm(np.array([c["p_o"] for c in comps]))
            for c, a, ao in zip(comps, adj, adj_o):
                c["p_holm"] = float(a)
                c["p_holm_o"] = float(ao)
            stats.extend(comps)
            if synth:   # same comparisons on |p_hat - p*| (error against the true event probabilities)
                tj = seedavg(runs, f"JERA{tag}|marg|abserr")
                tc, tp = [], []
                for m_ in ALLOCATORS + [ref_uniform]:
                    if m_ == "JERA":
                        continue
                    cfg = m_ if m_.startswith("U") else f"{m_}{tag}"
                    mm, lo, hi, bm = hboot(1e3 * (st(runs, f"JERA{tag}|marg|abserr") - st(runs, f"{cfg}|marg|abserr")))
                    tc.append(dict(dataset=d, budget=bb, baseline=m_, diff_x1e3=mm, lo=lo, hi=hi, p=pval(bm),
                                   seeds_jera_better=int(sum(r[0][f"JERA{tag}|marg|abserr"].mean() <
                                                             r[0][f"{cfg}|marg|abserr"].mean() for r in runs))))
                    tp.append(tc[-1]["p"])
                for c, a in zip(tc, holm(np.array(tp))):
                    c["p_holm"] = float(a)
                tstats.extend(tc)
            # static-copula control and ablations at this budget
            for cfg in ["FP32", ref_uniform, f"JERA{tag}", f"KL-Pres{tag}", f"HAWQ-MSE{tag}"]:
                abl.append(dict(dataset=d, budget=bb, config=cfg,
                                marg_x1e4=1e4 * (seedavg(runs, f"{cfg}|marg|brier").mean() - fp["brier"].mean()),
                                copula_x1e4=1e4 * (seedavg(runs, f"{cfg}|copula|brier").mean() - fp["brier"].mean()),
                                raw_x1e4=1e4 * (seedavg(runs, f"{cfg}|raw|brier").mean() - fp_raw.mean())))
        # ---------------- reliability of the main event (AGG95 at h=1)
        obs = runs[0][0]["obs_main"]
        for cfg in ["FP32", "U2", f"HAWQ-MSE@{C.PRIMARY_BUDGET}", f"JERA@{C.PRIMARY_BUDGET}"]:
            p = seedavg(runs, f"{cfg}|marg|p_main")
            bins = np.linspace(0, 1, 11)
            k = np.clip(np.digitize(p, bins) - 1, 0, 9)
            ece = 0.0
            for j in range(10):
                sel = k == j
                if sel.sum() >= 10:
                    rel.append(dict(dataset=d, config=cfg, bin=j, p_mean=float(p[sel].mean()),
                                    o_mean=float(obs[sel].mean()), n=int(sel.sum())))
                if sel.any():
                    ece += sel.mean() * abs(p[sel].mean() - obs[sel].mean())
            summ[f"{d}_{cfg}_ece_main"] = float(ece)
        # ---------------- bytes table
        for cfg in ["FP32", "U8", "U4", "U3", "U2"]:
            bytes_rows.append(dict(dataset=d, config=cfg, bytes=meta["bytes"][cfg],
                                   ratio=meta["bytes"]["FP32"] / meta["bytes"][cfg]))
    write_csv(f"premise{suf}.csv", premise)
    write_csv(f"dose{suf}.csv", dose)
    write_csv(f"allocators{suf}.csv", allocs)
    write_csv(f"stats{suf}.csv", stats)
    write_csv(f"stats_truth{suf}.csv", tstats)
    write_csv(f"ablation{suf}.csv", abl)
    write_csv(f"reliability{suf}.csv", rel)
    write_csv(f"bytes{suf}.csv", bytes_rows)

    write_csv(f"selection{suf}.csv", selection_split())

    # ---------------- additivity of JERA's single-layer probes (validation selection split)
    add = additivity()
    write_csv(f"additivity{suf}.csv", add)
    if add:
        pr = np.array([r["pred_x1e4"] for r in add]); me = np.array([r["meas_x1e4"] for r in add])
        summ["additivity_corr"] = float(np.corrcoef(pr, me)[0, 1])
        summ["additivity_n"] = len(add)
        lowb = [r for r in add if r["config"] == "U2"]
        summ["additivity_ratio_U2"] = float(np.mean([r["meas_x1e4"] for r in lowb]) / np.mean([r["pred_x1e4"] for r in lowb]))
        mid = [r for r in add if r["config"] in ("U3", "U4")]
        summ["additivity_ratio_U34"] = float(np.mean([r["meas_x1e4"] for r in mid]) / np.mean([r["pred_x1e4"] for r in mid]))

    # ---------------- gates (definitions frozen in artifact/gates.json)
    gates = json.load(open(os.path.join(C.ROOT, "gates.json")))
    g = evaluate_gates(gates, premise, stats)
    summ["gates"] = g
    summ["gates_hierarchical"] = evaluate_gates(gates, premise, stats, suffix="")
    for r in premise:
        for k, v in r.items():
            if isinstance(v, (int, float)):
                summ[f"premise|{r['dataset']}|{r['config']}|{k}"] = v
    for r in allocs:
        for k in ["dbrier_x1e4", "dbrier_lo", "dbrier_hi", "dbrier_pct", "kbytes", "es", "vs", "mase",
                  "covdev", "exc95", "pin95", "dep_x1e4", "corr_mad"]:
            summ[f"alloc|{r['dataset']}|{r['budget']}|{r['method']}|{k}"] = r[k]
    for r in stats:
        for k in ["diff_x1e4", "lo", "hi", "p", "p_holm", "seeds_jera_better"]:
            summ[f"stat|{r['dataset']}|{r['budget']}|{r['baseline']}|{k}"] = r[k]
    with open(os.path.join(C.RESULTS, f"summary{suf}.json"), "w") as f:
        json.dump(summ, f, indent=1, sort_keys=True)
    print(json.dumps(g, indent=1))


def additivity():
    """Predicted (sum of single-layer JERA probe deltas) vs measured event-Brier increase of whole
    configurations on the validation selection split (recalibrated), per dataset and seed."""
    rows = []
    for d in DSETS:
        for s in C.SEEDS:
            for suffix in ("_sel_light",):  # new-model selection files only; old-model _sel files live in prefreeze_oldmodel/
                p = os.path.join(C.RESULTS, "raw", f"{d}_s{s}{suffix}")
                if os.path.exists(p + ".npz"):
                    break
            else:
                continue
            a, m = np.load(p + ".npz"), json.load(open(p + ".json"))
            tab = np.array(m["tables"]["JERA"])
            fp = a["FP32|marg|brier"].mean()
            for cfg, al in m["configs"].items():
                if cfg == "FP32":
                    continue
                pred = sum(tab[l, C.TIERS.index(b)] for l, b in enumerate(al))
                rows.append(dict(dataset=d, seed=s, config=cfg, pred_x1e4=1e4 * pred,
                                 meas_x1e4=1e4 * (a[f"{cfg}|marg|brier"].mean() - fp)))
    return rows


def selection_split():
    """In-sample (selection-split) event-Brier change vs FP32 of every configuration after
    recalibration, from the full or light selection-split evaluation. Used to check whether an
    allocator's validation gain transfers to the test split."""
    rows = []
    for d in DSETS:
        acc = {}
        for s in C.SEEDS:
            for suffix in ("_sel_light",):  # new-model selection files only; old-model _sel files live in prefreeze_oldmodel/
                p = os.path.join(C.RESULTS, "raw", f"{d}_s{s}{suffix}.npz")
                if os.path.exists(p):
                    break
            else:
                continue
            a = np.load(p)
            fp = a["FP32|marg|brier"].mean()
            for k in a.files:
                if k.endswith("|marg|brier") and not k.startswith("FP32"):
                    acc.setdefault(k.split("|")[0], []).append(1e4 * (a[k].mean() - fp))
        for cfg, v in acc.items():
            rows.append(dict(dataset=d, config=cfg, sel_dbrier_x1e4=float(np.mean(v)), n_seeds=len(v)))
    return rows


def evaluate_gates(gates, premise, stats, suffix="_o"):
    """suffix "_o": the frozen procedure (origin-level bootstrap of seed-averaged differences);
    suffix "": hierarchical seed x block bootstrap (informational, added in revision)."""
    out = {}
    P = {(r["dataset"], r["config"]): r for r in premise}
    g1 = gates["G1_premise"]
    res = {}
    for d in g1["datasets"]:
        r = P.get((d, g1["config"]))
        if r is None:
            continue
        surv = (r["dbrier_lo" + suffix] > 0) and abs(r["dmase_pct"]) <= g1["max_abs_dmase_pct"] and \
            r["covdev"] <= g1["max_covdev"]
        dep = {}
        for cfg in g1["dependence_configs"]:
            q = P.get((d, cfg))
            if q is not None:
                dep[cfg] = bool(q["dep_lo" + suffix] > 0 and q["dep_seeds_pos"] >= g1["min_seeds"])
        res[d] = dict(survives=bool(surv), dependence=bool(any(dep.values())), dependence_by_config=dep,
                      dbrier_x1e4=r["dbrier_x1e4"], dbrier_ci=[r["dbrier_lo" + suffix], r["dbrier_hi" + suffix]],
                      dep_x1e4=r["dep_x1e4"], dep_ci=[r["dep_lo" + suffix], r["dep_hi" + suffix]],
                      dmase_pct=r["dmase_pct"], covdev=r["covdev"])
    req = [d for d in g1["require_all"] if d in res]
    out["G1"] = dict(per_dataset=res,
                     G1a_survival_passed=bool(req and all(res[d]["survives"] for d in req)),
                     G1b_dependence_passed=bool(req and all(res[d]["dependence"] for d in req)))
    out["G1"]["passed"] = out["G1"]["G1a_survival_passed"]
    g2 = gates["G2_allocator"]
    res2 = {}
    for d in C.DATASETS:
        cs = [s for s in stats if s["dataset"] == d and s["budget"] == g2["budget"]
              and s["baseline"] in g2["baselines"]]
        if not cs:
            continue
        ok = all(c["diff_x1e4"] < 0 and c["p_holm" + suffix] < g2["alpha"] for c in cs)
        res2[d] = dict(passed=bool(ok), comps={c["baseline"]: [c["diff_x1e4"], c["p_holm" + suffix]] for c in cs})
    synth_ok = any(res2.get(d, {}).get("passed", False) for d in g2["synthetic"])
    real_ok = any(res2.get(d, {}).get("passed", False) for d in g2["real"])
    out["G2"] = dict(per_dataset=res2, synthetic_passed=synth_ok, real_passed=real_ok,
                     passed=bool(synth_ok and real_ok))
    return out


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "test")
