"""Reference forecasters on the test split (added in revision after review round 1).

Point: seasonal-naive (value 24 h before each target hour) and persistence (last value), scored by the
same MASE as the models (training-period 24-h seasonal MAE per channel, raw units, horizons 1..H).
Events: climatology (training-period frequency of each of the 31 events) and persistence (0/1: the
event condition evaluated on the last observation repeated over the horizon), scored by the same
31-event Brier score. Writes results/naive.csv.
"""
import csv
import os

import numpy as np

import config as C
import data as Dm
import jointeval as J


def main():
    rows = []
    for name in C.DATASETS:
        ds = Dm.load(name)
        sp = ds["splits"]
        Y = ds["Y"]
        Ytr_rows = Y[: sp["train"][-1] + C.HORIZON + 1]
        mean, std = Ytr_rows.mean(0), Ytr_rows.std(0)
        ev = J.Events(ds, mean, std)
        H = C.HORIZON
        te = np.asarray(sp["test"])
        tgt = np.stack([Y[t + 1: t + H + 1] for t in te])                            # (W, H, N)
        snaive = np.stack([Y[t + 1 - C.SEASON: t + H + 1 - C.SEASON] for t in te])
        persist = np.repeat(Y[te][:, None, :], H, 1)
        mase = lambda f: float((np.abs(f - tgt) / ev.scale).mean())
        obs = ev.indicators(tgt).astype(float)                                       # (W, E)
        tr = np.asarray(sp["train"])
        tr_obs = ev.indicators(np.stack([Y[t + 1: t + H + 1] for t in tr])).astype(float)
        clim = tr_obs.mean(0)
        b_clim = float(((clim[None] - obs) ** 2).mean())
        b_pers = float(((ev.indicators(persist).astype(float) - obs) ** 2).mean())
        m = ev.main
        se = np.asarray(sp["sel"])
        sel_obs = ev.indicators(np.stack([Y[t + 1: t + H + 1] for t in se])).astype(float)
        # recalibrated FP32 on the main event (AGG95, h=1), mean over seeds, from the test outputs
        bm = []
        for sd in C.SEEDS:
            pz = os.path.join(C.RESULTS, "raw", f"{name}_s{sd}_test.npz")
            if os.path.exists(pz):
                z = np.load(pz)
                assert np.array_equal(z["obs_main"].astype(float), obs[:, m])
                bm.append(float(((z["FP32|marg|p_main"] - z["obs_main"]) ** 2).mean()))
        rows.append(dict(dataset=name, mase_snaive=mase(snaive), mase_persist=mase(persist),
                         brier_main_fp32=float(np.mean(bm)) if bm else float("nan"),
                         brier_clim=b_clim, brier_persist=b_pers,
                         brier_main_clim=float(((clim[m] - obs[:, m]) ** 2).mean()),
                         brier_main_persist=float(((ev.indicators(persist)[:, m] - obs[:, m]) ** 2).mean()),
                         base_rate_main_test=float(obs[:, m].mean()),
                         base_rate_main_sel=float(sel_obs[:, m].mean()),
                         base_rate_main_train=float(clim[m]),
                         agg_negative_frac=float(((Y @ ds["agg_w"]) < 0).mean())))
        print(rows[-1], flush=True)
    with open(os.path.join(C.RESULTS, "naive.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
