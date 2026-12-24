"""POST HOC (review round 2): robustness of headline comparisons to the bootstrap block length and to the
five-seed design. For each comparison: hierarchical bootstrap CI with block length L in {12, 48, 168},
Holm-adjusted p-values within the frozen G2 family (L-specific), and a seed-level t-interval
(per-seed mean differences, t with S-1 df). Writes results/robustness.csv.
"""
import os

import numpy as np
from scipy import stats

import aggregate as AG
import config as C

LS = [12, 48, 168]


def runs_of(d):
    rs = []
    for s in C.SEEDS:
        p = os.path.join(C.RESULTS, "raw", f"{d}_s{s}_test.npz")
        rs.append((dict(np.load(p)), {}))
    return rs


def hb(X, L, reps=C.BOOT_REPS):
    rng = np.random.default_rng(C.BOOT_SEED + 1)
    S, n = X.shape
    sd, idx = rng.integers(0, S, size=(reps, S)), AG.block_index(n, reps, L, rng)
    bm = np.empty(reps)
    for c0 in range(0, reps, 100):
        sl = slice(c0, min(reps, c0 + 100))
        bm[sl] = X[sd[sl][:, :, None], idx[sl][:, None, :]].mean((1, 2))
    return float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975)), AG.pval(bm)


def seed_t(X):
    m = X.mean(1)
    S = len(m)
    h = stats.t.ppf(0.975, S - 1) * m.std(ddof=1) / np.sqrt(S)
    return float(m.mean() - h), float(m.mean() + h)


def main():
    rows = []
    # (dataset, label, key_a, key_b, family) ; difference a - b in 1e-4 Brier units
    comps = []
    for b in ["U3", "HAWQ-MSE@3", "Fisher-NLL@3", "TQS-PTQ@3", "CovPres@3", "KL-Pres@3"]:
        for d in ["etth1", "electricity"]:
            comps.append((d, f"JERA@3 - {b}", "JERA@3|marg|brier", f"{b}|marg|brier", f"G2-{d}"))
    for d in C.DATASETS:
        comps.append((d, "JERA@3 - FP32", "JERA@3|marg|brier", "FP32|marg|brier", None))
        comps.append((d, "U3 - FP32", "U3|marg|brier", "FP32|marg|brier", None))
        comps.append((d, "U3 dep-only - FP32", "U3|deponly|brier", "FP32|marg|brier", None))
        comps.append((d, "HAWQ-MSE@3 dep-only - FP32", "HAWQ-MSE@3|deponly|brier", "FP32|marg|brier", None))
        for m in ["Fisher-NLL@3", "TQS-PTQ@3", "CovPres@3", "KL-Pres@3", "JERA@3"]:
            comps.append((d, f"{m} dep-only - FP32", f"{m}|deponly|brier", "FP32|marg|brier", None))
    cache = {}
    for d, lab, ka, kb, fam in comps:
        if d not in cache:
            cache[d] = runs_of(d)
        X = 1e4 * (AG.st(cache[d], ka) - AG.st(cache[d], kb))
        r = dict(dataset=d, comparison=lab, family=fam or "", mean_x1e4=float(X.mean()),
                 seed_t_lo=seed_t(X)[0], seed_t_hi=seed_t(X)[1],
                 seeds_negative=int((X.mean(1) < 0).sum()))
        for L in LS:
            lo, hi, p = hb(X, L)
            r[f"lo_L{L}"], r[f"hi_L{L}"], r[f"p_L{L}"] = lo, hi, p
        rows.append(r)
    for fam in sorted({r["family"] for r in rows if r["family"]}):
        rs = [r for r in rows if r["family"] == fam]
        for L in LS:
            adj = AG.holm(np.array([r[f"p_L{L}"] for r in rs]))
            for r, a in zip(rs, adj):
                r[f"p_holm_L{L}"] = float(a)
    for r in rows:
        for L in LS:
            r.setdefault(f"p_holm_L{L}", "")
    AG.write_csv("robustness.csv", rows)
    for r in rows:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
