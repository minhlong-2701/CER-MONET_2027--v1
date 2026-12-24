"""Measured CPU latency: FP32 eager vs torch dynamic INT8 (qnnpack) for the trained forecaster.

Only INT8 has a real integer kernel here (torch.ao dynamic quantisation, qnnpack engine); sub-8-bit
and mixed-precision models are fake-quantised, so no latency is reported for them.
Machine: the authors' development laptop CPU (Apple M5 Max), NOT an edge device.
"""
import os as _os
for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "2")

import json
import os
import platform
import sys
import time
import warnings

import numpy as np
import torch
import torch.nn as nn

import config as C
import data as Dm
import model as M

warnings.filterwarnings("ignore")


def bench(fn, x, reps, warm=50):
    for _ in range(warm):
        fn(x)
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn(x)
        ts.append(time.perf_counter() - t)
    return float(np.median(ts) * 1e6), float(np.percentile(ts, 90) * 1e6)


def main():
    torch.set_num_threads(1)
    rows = []
    for dsname in ["electricity", "etth1", "synth_gauss"]:
        ds = Dm.load(dsname)
        sp = ds["splits"]
        Ytr_rows = ds["Y"][: sp["train"][-1] + C.HORIZON + 1]
        mean, std = Ytr_rows.mean(0), Ytr_rows.std(0)
        X, _ = Dm.windows(ds, sp["test"][:256], mean, std)
        m = M.build(dsname, X.shape[1], C.HORIZON * ds["Y"].shape[1], ds["Y"].shape[1])
        m.load_state_dict(torch.load(os.path.join(C.CACHE, "models", f"{dsname}_s0.pt")))
        m.eval()
        torch.backends.quantized.engine = "qnnpack"
        from torch.ao.quantization import quantize_dynamic
        q = quantize_dynamic(m, {nn.Linear}, dtype=torch.qint8)
        xt = torch.from_numpy(X)
        with torch.no_grad():
            for bs in (1, 64):
                xb = xt[:bs]
                f32 = bench(lambda z: m(z), xb, 2000 if bs == 1 else 500)
                i8 = bench(lambda z: q(z), xb, 2000 if bs == 1 else 500)
                d = (m(xb)[0] - q(xb)[0]).abs().max().item()
                rows.append(dict(dataset=dsname, batch=bs, fp32_us=f32[0], fp32_p90_us=f32[1],
                                 int8dyn_us=i8[0], int8dyn_p90_us=i8[1], speedup=f32[0] / i8[0],
                                 max_abs_mu_diff=d))
                print(rows[-1], flush=True)
    import csv
    with open(os.path.join(C.RESULTS, "latency.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(C.RESULTS, "latency_env.json"), "w") as f:
        json.dump(dict(machine=platform.machine(), processor=platform.processor(),
                       platform=platform.platform(), torch=torch.__version__, threads=1,
                       engine="qnnpack", python=sys.version.split()[0],
                       load_average_1_5_15=list(os.getloadavg()),
                       note="machine shared with other jobs; load average recorded at the end of the run"), f, indent=1)


if __name__ == "__main__":
    main()
