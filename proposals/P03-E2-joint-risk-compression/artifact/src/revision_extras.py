"""Additional baselines and controls requested in review round 1 (POST HOC; not part of the frozen gates).

Per (dataset, seed), on the held-out test split, at the primary 3-bit budget:
  * HAWQ-NLL     : Hutchinson trace of the Hessian of the *training* loss (joint NLL) -- HAWQ-V2 proper
  * TQS-MCKP     : TQS trajectory sensitivity in the shared MCKP, omega = exp(H*gamma) * ||Q_b(W)-W||^2
  * JERA-clip    : JERA with the probe table clipped at 0 (pure preservation, no reward for beating FP32)
  * HAWQ-MSE+G   : HAWQ-MSE with the covariance heads (head_F, head_D) forced to >= 4 bits (the guard rule)
  * event-level isotonic recalibration (per event, fitted on the calibration half) for FP32, INT3,
    HAWQ-MSE@3, JERA@3 -- a non-coordinatewise recalibration that Proposition 1 does not cover
  * mean bias / interval width of the recalibrated marginals (mechanism of the real-data gains)
  * ETTh1 only: K random feasible 3-bit allocations (light evaluation on selection and test split),
    a null for "selection among rounding perturbations"

usage: python revision_extras.py <dataset> <seed>   -> results/raw/<dataset>_s<seed>_extra.{npz,json}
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
from sklearn.isotonic import IsotonicRegression

import alloc as A
import config as C
import data as Dm
import jointeval as J
import model as M
import quant as Q
from run_job import truth_probs

K_RANDOM = 20
BB = float(C.PRIMARY_BUDGET)


def random_alloc(rng, shapes, budget, tiers=C.TIERS):
    while True:
        al = [int(rng.choice(tiers)) for _ in shapes]
        while Q.model_bytes(shapes, al) > budget:
            cand = [l for l, b in enumerate(al) if b > tiers[0]]
            l = int(rng.choice(cand))
            al[l] = tiers[tiers.index(al[l]) - 1]
        if Q.model_bytes(shapes, al) >= 0.9 * budget:     # avoid trivially small allocations
            return al


def main(dsname, seed):
    t0 = time.time()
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
    shapes = Q.layer_shapes(model)
    tiers = C.TIERS
    budget = meta["budgets"][str(C.PRIMARY_BUDGET)]
    costs = np.array([[Q.layer_bytes(s, b) for b in tiers] for s in shapes], float)
    tab = {k: np.array(v) for k, v in meta["tables"].items()}
    E = A.quant_err_norm2(model, tiers)
    n = np.array([lin.weight.numel() for _, lin in model.quant_layers()])

    # ---- new allocations
    X = torch.from_numpy(Xsel[: C.SENS_WINDOWS]); Y = torch.from_numpy(Ysel[: C.SENS_WINDOWS])
    tr_nll = A.hutchinson_trace(model, lambda m: M.nll(m, X, Y))
    new = {}
    new["HAWQ-NLL"] = [tiers[k] for k in A.mckp((tr_nll / n)[:, None] * E, costs, budget)]
    gam = np.array(meta["diag"]["tqs_gamma"])
    om = np.exp(np.clip(C.HORIZON * gam, -700, 50))[:, None] * E
    new["TQS-MCKP"] = [tiers[k] for k in A.mckp(om, costs, budget)]
    new["JERA-clip"] = [tiers[k] for k in A.mckp(np.maximum(tab["JERA"], 0.0), costs, budget)]
    names = [nm for nm, _ in model.quant_layers()]
    hg = tab["HAWQ-MSE"].copy()
    for l, nm in enumerate(names):
        if nm in ("head_F", "head_D"):
            hg[l, [k for k, b in enumerate(tiers) if b < 4]] = 1e30
    new["HAWQ-MSE+G"] = [tiers[k] for k in A.mckp(hg, costs, budget)]
    for k, al in new.items():
        assert Q.model_bytes(shapes, al) <= budget, (k, al)

    configs = {"FP32": meta["configs"]["FP32"], "U3": meta["configs"]["U3"],
               "HAWQ-MSE@3": meta["configs"][f"HAWQ-MSE@{C.PRIMARY_BUDGET}"], "JERA@3": meta["configs"][f"JERA@{C.PRIMARY_BUDGET}"],
               "CovPres@3": meta["configs"][f"CovPres@{C.PRIMARY_BUDGET}"]}
    configs.update({f"{k}@3": v for k, v in new.items()})
    ptrue = truth_probs(ds, sp["test"], ev) if dsname.startswith("synth") else None
    arrays, scal = {}, {"configs": configs, "tr_nll": tr_nll.tolist(),
                        "bytes": {k: int(Q.model_bytes(shapes, v)) for k, v in configs.items()},
                        "budget": int(budget)}
    preds, recs = {}, {}
    for name, al in configs.items():
        qm = Q.quantised_model(model, al)
        preds[name] = M.predict(qm, Xte)
        pc = M.predict(qm, Xcal)
        recs[name] = J.fit_recal(*pc, Ycal)
        r = J.evaluate(preds[name], recs[name], "marg", Yte, ev, full=True)
        for k in ("brier", "es", "mase", "cov", "brier_AGG", "brier_KOFN", "brier_PEAK"):
            arrays[f"{name}|{k}"] = r[k].astype(np.float32)
        mu, F, D = preds[name]
        sd = J.marg_sd(F, D)
        rc = recs[name]
        scal[f"{name}|bias_z"] = float(np.mean(mu + sd * rc.med - Yte))          # signed median error
        scal[f"{name}|width_z"] = float(np.mean(sd * (rc.hi - rc.lo)))         # 80% interval width
        if ptrue is not None:
            arrays[f"{name}|abserr"] = np.abs(r["probs"] - ptrue).mean(1).astype(np.float32)
            arrays[f"{name}|sqerr"] = ((r["probs"] - ptrue) ** 2).mean(1).astype(np.float32)
        if name != "FP32":
            rd = J.evaluate(preds["FP32"], recs["FP32"], "marg", Yte, ev, full=False, cop_from=preds[name])
            arrays[f"{name}|deponly|brier"] = rd["brier"].astype(np.float32)
            if ptrue is not None:
                arrays[f"{name}|deponly|abserr"] = np.abs(rd["probs"] - ptrue).mean(1).astype(np.float32)
        if name in ("FP32", "U3", "HAWQ-MSE@3", "JERA@3"):
            # event-level isotonic recalibration fitted on the calibration half (in-sample probs there)
            rcal = J.evaluate(pc, recs[name], "marg", Ycal, ev, full=False)
            pt = np.empty_like(r["probs"])
            for e in range(len(ev.names)):
                iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
                iso.fit(rcal["probs"][:, e], rcal["obs"][:, e])
                pt[:, e] = iso.predict(r["probs"][:, e])
            arrays[f"{name}|iso|brier"] = ((pt - r["obs"]) ** 2).mean(1).astype(np.float32)
            if ptrue is not None:
                arrays[f"{name}|iso|abserr"] = np.abs(pt - ptrue).mean(1).astype(np.float32)
    if ptrue is not None:
        arrays["FP32|sqerr_check"] = arrays["FP32|sqerr"]
    # ---- random-allocation null (ETTh1 only; light evaluation)
    if dsname == "etth1":
        rng = np.random.default_rng(1000 + seed)
        rnd = []
        for i in range(K_RANDOM):
            al = random_alloc(rng, shapes, budget)
            qm = Q.quantised_model(model, al)
            rec = J.fit_recal(*M.predict(qm, Xcal), Ycal)
            bs = J.evaluate(M.predict(qm, Xsel), rec, "marg", Ysel, ev, full=False)["brier"].mean()
            rt = J.evaluate(M.predict(qm, Xte), rec, "marg", Yte, ev, full=True)
            rnd.append(dict(alloc=al, sel_brier=float(bs), test_brier=float(rt["brier"].mean()),
                            test_mase=float(rt["mase"].mean())))
        rfp = J.fit_recal(*M.predict(model, Xcal), Ycal)
        scal["fp32_sel_brier"] = float(J.evaluate(M.predict(model, Xsel), rfp, "marg", Ysel, ev, full=False)["brier"].mean())
        scal["random"] = rnd
    scal["time"] = time.time() - t0
    out = os.path.join(C.RESULTS, "raw", f"{dsname}_s{seed}_extra")
    np.savez_compressed(out + ".npz", **arrays)
    json.dump(scal, open(out + ".json", "w"), indent=1, default=float)
    print(f"[{dsname} s{seed} extra] done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
