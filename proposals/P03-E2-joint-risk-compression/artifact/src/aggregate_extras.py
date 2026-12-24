"""Aggregate the revision-round controls (revision_extras.py). POST HOC, not part of the frozen gates.
All CIs: hierarchical seed x moving-block bootstrap (aggregate.hboot).
Writes results/extras.csv, results/isotonic.csv, results/random_null.csv, results/summary_extras.json."""
import json
import os

import numpy as np

import aggregate as AG
import config as C

CONFIGS = ["U3", "HAWQ-MSE@3", "HAWQ-NLL@3", "TQS-MCKP@3", "HAWQ-MSE+G@3", "CovPres@3", "JERA@3", "JERA-clip@3"]


def load(d):
    runs = []
    for s in C.SEEDS:
        p = os.path.join(C.RESULTS, "raw", f"{d}_s{s}_extra")
        if os.path.exists(p + ".npz"):
            meta = json.load(open(p + ".json"))
            meta.setdefault("seed", s)
            runs.append((dict(np.load(p + ".npz")), meta))
    return runs


def main():
    ext, iso, rnull, summ, pst = [], [], [], {}, []
    for d in C.DATASETS:
        runs = load(d)
        if not runs:
            continue
        synth = d.startswith("synth")
        st = lambda k: AG.st(runs, k)
        fpB, fpM = st("FP32|brier"), st("FP32|mase").mean()
        # sanity: identical to the main pipeline's FP32 (same common random numbers)
        main = np.load(os.path.join(C.RESULTS, "raw", f"{d}_s{C.SEEDS[0]}_test.npz"))
        summ[f"{d}_fp32_matches_main"] = bool(np.allclose(main["FP32|marg|brier"], runs[0][0]["FP32|brier"]))
        for cfg in CONFIGS:
            m, lo, hi, _ = AG.hboot(1e4 * (st(f"{cfg}|brier") - fpB))
            md, dlo, dhi, _ = AG.hboot(1e4 * (st(f"{cfg}|deponly|brier") - fpB))
            row = dict(dataset=d, config=cfg, dbrier_x1e4=m, lo=lo, hi=hi, dep_x1e4=md, dep_lo=dlo, dep_hi=dhi,
                       dmase_pct=100 * (st(f"{cfg}|mase").mean() / fpM - 1), es=float(st(f"{cfg}|es").mean()),
                       es_fp=float(st("FP32|es").mean()),
                       bias_z=float(np.mean([r[1][f"{cfg}|bias_z"] for r in runs])),
                       width_z=float(np.mean([r[1][f"{cfg}|width_z"] for r in runs])),
                       bias_fp=float(np.mean([r[1]["FP32|bias_z"] for r in runs])),
                       width_fp=float(np.mean([r[1]["FP32|width_z"] for r in runs])),
                       kib=float(np.mean([r[1]["bytes"][cfg] for r in runs])) / 1024,
                       alloc_seed0="-".join(str(b) for b in runs[0][1]["configs"][cfg]),
                       heads_lt4_seeds=int(sum(min(r[1]["configs"][cfg][6:8]) < 4 for r in runs)))
            if synth:
                fa = st("FP32|abserr")
                m, lo, hi, _ = AG.hboot(1e3 * (st(f"{cfg}|abserr") - fa))
                row.update(dabserr_x1e3=m, dabserr_lo=lo, dabserr_hi=hi)
                m, lo, hi, _ = AG.hboot(1e3 * (st(f"{cfg}|deponly|abserr") - fa))
                row.update(dep_dabserr_x1e3=m, dep_dabserr_lo=lo, dep_dabserr_hi=hi)
                m, lo, hi, _ = AG.hboot(1e4 * (st(f"{cfg}|sqerr") - st("FP32|sqerr")))
                row.update(dexpbrier_x1e4=m, dexpbrier_lo=lo, dexpbrier_hi=hi)
            ext.append(row)
        # paired tests (review round 2): JERA vs the post-hoc allocators, Holm over these three
        fam = []
        for b in ["HAWQ-NLL@3", "HAWQ-MSE+G@3", "TQS-MCKP@3"]:
            X = 1e4 * (st("JERA@3|brier") - st(f"{b}|brier"))
            m, lo, hi, bm = AG.hboot(X)
            fam.append(dict(dataset=d, comparison=f"JERA@3 - {b}", diff_x1e4=m, lo=lo, hi=hi, p=AG.pval(bm),
                            seeds_jera_better=int((X.mean(1) < 0).sum())))
        for r, a in zip(fam, AG.holm(np.array([r["p"] for r in fam]))):
            r["p_holm"] = float(a)
        # head guard vs HAWQ-MSE: dependence-only error (truth on synthetic, realised Brier on real)
        if synth:
            X = 1e3 * (st("HAWQ-MSE+G@3|deponly|abserr") - st("HAWQ-MSE@3|deponly|abserr"))
            unit = "abserr_x1e3"
        else:
            X = 1e4 * (st("HAWQ-MSE+G@3|deponly|brier") - st("HAWQ-MSE@3|deponly|brier"))
            unit = "brier_x1e4"
        m, lo, hi, bm = AG.hboot(X)
        fam.append(dict(dataset=d, comparison=f"guard - HAWQ-MSE@3 dep-only ({unit})", diff_x1e4=m, lo=lo, hi=hi,
                        p=AG.pval(bm), seeds_jera_better=int((X.mean(1) < 0).sum()), p_holm=""))
        pst.extend(fam)
        # event-level isotonic recalibration (fitted on the calibration half)
        fpI = st("FP32|iso|brier")
        m, lo, hi, _ = AG.hboot(1e4 * (fpI - fpB))
        iso.append(dict(dataset=d, config="FP32", vs="FP32 per-channel", d_x1e4=m, lo=lo, hi=hi))
        for cfg in ["U3", "HAWQ-MSE@3", "JERA@3"]:
            m, lo, hi, _ = AG.hboot(1e4 * (st(f"{cfg}|iso|brier") - fpI))
            row = dict(dataset=d, config=cfg, vs="FP32 isotonic", d_x1e4=m, lo=lo, hi=hi)
            if synth:
                m2, lo2, hi2, _ = AG.hboot(1e3 * (st(f"{cfg}|iso|abserr") - st("FP32|iso|abserr")))
                row.update(dabserr_x1e3=m2, dabserr_lo=lo2, dabserr_hi=hi2)
            iso.append(row)
        if synth:
            m, lo, hi, _ = AG.hboot(1e3 * (st("FP32|iso|abserr") - st("FP32|abserr")))
            iso[-4].update(dabserr_x1e3=m, dabserr_lo=lo, dabserr_hi=hi)
        # random-allocation null
        if "random" in runs[0][1]:
            fr, best, jera = [], [], []
            for r in runs:
                fpt = float(r[0]["FP32|brier"].mean())
                rs = r[1]["random"]
                fr.append(np.mean([x["test_brier"] < fpt for x in rs]))
                b = min(rs, key=lambda x: x["sel_brier"])
                best.append(1e4 * (b["test_brier"] - fpt))
                jera.append(1e4 * (float(r[0]["JERA@3|brier"].mean()) - fpt))
                for x in rs:
                    rnull.append(dict(dataset=d, seed=r[1]["seed"], d_test_x1e4=1e4 * (x["test_brier"] - fpt),
                                      sel_brier=x["sel_brier"], test_mase=x["test_mase"],
                                      alloc="-".join(map(str, x["alloc"]))))
            summ[f"{d}_random_frac_beat_fp32"] = float(np.mean(fr))
            summ[f"{d}_random_best_of_k_x1e4"] = float(np.mean(best))
            summ[f"{d}_random_best_of_k_seeds"] = [float(x) for x in best]
            summ[f"{d}_random_jera_x1e4"] = float(np.mean(jera))
            summ[f"{d}_random_jera_seeds"] = [float(x) for x in jera]
            alld = [x["d_test_x1e4"] for x in rnull if x["dataset"] == d]
            summ[f"{d}_random_median_x1e4"] = float(np.median(alld))
            summ[f"{d}_random_q10_x1e4"] = float(np.quantile(alld, 0.1))
            summ[f"{d}_random_k"] = len(runs[0][1]["random"])
            summ[f"{d}_random_jera_beats_bestk_seeds"] = int(sum(j < b for j, b in zip(jera, best)))
    AG.write_csv("extras.csv", ext)
    AG.write_csv("isotonic.csv", iso)
    AG.write_csv("extras_stats.csv", pst)
    if rnull:
        AG.write_csv("random_null.csv", rnull)
    json.dump(summ, open(os.path.join(C.RESULTS, "summary_extras.json"), "w"), indent=1, sort_keys=True)
    for r in ext:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    for r in iso:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
