"""Review-driven estimator audit, kept separate from the frozen P2 results.

Nested iid ensembles, fair Brier scores, and analytically inverted marginal maps.
Usage: review_mc.py run DATASET SEED PATH [--samples 400 1600 6400]
       review_mc.py aggregate
PATH=-1 uses the existing real/used test stream; other paths use P2 synthetic paths.
This audits numerical estimation, not fresh confirmation of model selection.
"""
import os
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.special import ndtr
import config as C
import data as D
import model as M
import quant as Q
import jointeval as J
import fresh_paths as P

OUT = Path(C.RESULTS) / "review_mc"


def fair_brier(p, y, samples):
    """Unbiased for the Brier score of the latent probability for iid draws."""
    if samples < 2:
        raise ValueError("At least two independent samples are required")
    return (p - y) ** 2 - p * (1 - p) / (samples - 1)


def exact_single_probs(pred, rec, ev, qs):
    """Invert the actual piecewise interpolation; avoid marginal MC entirely.

    Strictly increasing quantile knots are required. Tails use the implemented
    positive slopes, so the inverse is defined on the full real line.
    """
    mu, F, diag = pred
    if not np.all(np.diff(rec.q, axis=1) > 0):
        raise ValueError("Tied quantiles require a generalized inverse")
    sd = J.marg_sd(F, diag)
    # Shape W,3,H*N, then flatten in the same order as P.single_ind.
    thresholds = np.tile((qs - ev.mean) / ev.std, (1, C.HORIZON))
    z = (thresholds[None] - mu[:, None]) / sd[:, None]
    cdf = np.empty_like(z, dtype=np.float64)
    for j in range(mu.shape[1]):
        v = z[..., j]
        u = np.interp(v, rec.q[j], rec.lev)
        u = np.where(v < rec.q[j, 0], ndtr(rec.g[0] + (v-rec.q[j, 0])/rec.slo[j]), u)
        u = np.where(v > rec.q[j, -1], ndtr(rec.g[-1] + (v-rec.q[j, -1])/rec.shi[j]), u)
        cdf[..., j] = u
    return (1-cdf).reshape(len(mu), -1)


def nested_probs(pred, rec, ev, qs, sizes, mc_seed, chunk=16, block=400):
    """Prefix ensembles share draws across sample sizes and model variants.

    Independent blocks and model-shared normal variates reduce paired noise.
    Nothing here removes MC uncertainty; seed replicates measure its effect.
    """
    mu, F, diag = pred
    if any(s % block for s in sizes):
        raise ValueError("Sample counts must be multiples of block")
    n, d = mu.shape
    rank = F.shape[2]
    sd = J.marg_sd(F, diag)
    out = {s: (np.empty((n, len(ev.names))), np.empty((n, 3*d))) for s in sizes}
    for c0 in range(0, n, chunk):
        ix = slice(c0, min(c0+chunk, n))
        w = len(mu[ix])
        joint, single = np.zeros((w, len(ev.names))), np.zeros((w, 3*d))
        for b in range(max(sizes)//block):
            rng = np.random.default_rng([mc_seed, 817, c0, b])
            e1 = rng.standard_normal((w, block, rank))
            e2 = rng.standard_normal((w, block, d))
            z = (np.einsum("wdr,wsr->wsd", F[ix], e1) + np.sqrt(diag[ix])[:, None]*e2)/sd[ix, None]
            x = mu[ix, None] + sd[ix, None]*rec.map(z)
            raw = ev.to_raw(x)
            joint += ev.indicators(raw).sum(1)
            single += P.single_ind(raw, qs).sum(1)
            s = (b+1)*block
            if s in out:
                out[s][0][ix] = joint/s
                out[s][1][ix] = single/s
    return out


def run(args):
    start = time.time()
    M.set_determinism(args.seed)
    torch.set_num_threads(1)
    ds, mean, std, ev, qs = P._setup(args.dataset)
    sp = ds["splits"]
    data = ds if args.path < 0 else P.fresh_ds(ds, P.SIM_BASE[args.dataset]+args.path)
    # Fixed, evenly spaced origin subset, independent of forecast outcomes.
    take = np.unique(np.linspace(0, len(sp["test"])-1, min(args.windows, len(sp["test"])), dtype=int))
    origins = sp["test"][take]
    L = M.spec(args.dataset)["lookback"]
    Xcal, Ycal = D.windows(ds, sp["cal"], mean, std, L)
    X, y = D.windows(data, origins, mean, std, L)
    m = M.build(args.dataset, Xcal.shape[1], y.shape[1], ds["Y"].shape[1])
    checkpoint = Path(C.CACHE)/"models"/f"{args.dataset}_s{args.seed}.pt"
    m.load_state_dict(torch.load(checkpoint, weights_only=True)); m.eval()
    meta = json.loads((Path(C.RESULTS)/"raw"/f"{args.dataset}_s{args.seed}_test.json").read_text())
    yraw = ev.to_raw(y)
    oj, osingle = ev.indicators(yraw), P.single_ind(yraw, qs)
    rows, arrays, monotonic = [], {"origins":origins, "obs_joint":oj, "obs_single":osingle}, {}
    for name in args.configs:
        qm = Q.quantised_model(m, meta["configs"][name])
        pred = M.predict(qm, X)
        rec = J.fit_recal(*M.predict(qm, Xcal), Ycal)
        dif = np.diff(rec.q, axis=1)
        monotonic[name] = dict(min_knot_increment=float(dif.min()), tied_knots=int((dif<=0).sum()),
                               min_tail_slope=float(min(rec.slo.min(), rec.shi.min())))
        exact = exact_single_probs(pred, rec, ev, qs)
        arrays[f"{name}|single_exact"] = exact
        for mc_seed in args.mc_seeds:
            pp = nested_probs(pred, rec, ev, qs, args.samples, mc_seed)
            for samples, (pj, pm) in pp.items():
                key=f"{name}|{mc_seed}|{samples}"
                arrays[key+"|joint"] = pj.astype(np.float32)
                arrays[key+"|single"] = pm.astype(np.float32)
                rows.append(dict(dataset=args.dataset,seed=args.seed,path=args.path,config=name,
                    mc_seed=mc_seed,samples=samples,windows=len(y),
                    joint_plugin=float(((pj-oj)**2).mean()),joint_fair=float(fair_brier(pj,oj,samples).mean()),
                    single_plugin=float(((pm-osingle)**2).mean()),single_fair=float(fair_brier(pm,osingle,samples).mean()),
                    single_exact=float(((exact-osingle)**2).mean()),single_prob_rmse=float(np.sqrt(((pm-exact)**2).mean()))))
        print(f"{args.dataset} seed={args.seed} path={args.path} {name}: {time.time()-start:.1f}s",flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    stem=OUT/f"{args.dataset}_s{args.seed}_p{args.path}"
    pd.DataFrame(rows).to_csv(stem.with_suffix(".csv"),index=False)
    np.savez_compressed(str(stem)+".npz",**arrays)
    evidence=dict(args=vars(args),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),monotonic=monotonic,
        seconds=time.time()-start,scope="post-hoc estimator audit; not fresh model-selection confirmation")
    stem.with_suffix(".json").write_text(json.dumps(evidence,indent=2)+"\n")


def aggregate():
    paths=list(OUT.glob("*_s*_p*.csv"))
    if not paths: raise FileNotFoundError("No completed audit jobs")
    df=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
    keys=["dataset","seed","path","mc_seed","samples"]
    metrics=["joint_plugin","joint_fair","single_plugin","single_fair","single_exact"]
    base=df[df.config=="FP32"][keys+metrics]
    paired=df.merge(base,on=keys,suffixes=("","_fp"),validate="many_to_one")
    for metric in metrics: paired["delta_"+metric]=paired[metric]-paired[metric+"_fp"]
    paired.to_csv(OUT/"paired.csv",index=False)
    cols=["delta_"+x for x in metrics]
    summary=paired.groupby(["dataset","config","samples"])[cols].agg(["mean","min","max"])
    summary.to_csv(OUT/"summary.csv")
    print(summary.to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest="command",required=True)
    q=sub.add_parser("run"); q.add_argument("dataset"); q.add_argument("seed",type=int); q.add_argument("path",type=int)
    q.add_argument("--samples",nargs="+",type=int,default=[400,1600,6400]); q.add_argument("--windows",type=int,default=256)
    q.add_argument("--mc-seeds",nargs="+",type=int,default=[301,302,303]); q.add_argument("--configs",nargs="+",default=["FP32","U3"])
    sub.add_parser("aggregate"); a=p.parse_args()
    run(a) if a.command=="run" else aggregate()
