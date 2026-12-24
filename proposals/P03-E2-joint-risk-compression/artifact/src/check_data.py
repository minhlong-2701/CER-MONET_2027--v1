"""Checks that the public datasets are present in the shared cache, records provenance and split
sizes in results/datasets.csv. Downloads are documented in artifact/README.md (not automatic)."""
import os as _os
for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "2")

import csv
import os

import numpy as np

import config as C
import data as Dm


def main():
    rows = []
    for d in C.DATASETS:
        ds = Dm.load(d)
        sp = ds["splits"]
        Ytr = ds["Y"][: sp["train"][-1] + C.HORIZON + 1]
        agg = Ytr @ ds["agg_w"]
        Z = (Ytr - Ytr.mean(0)) / Ytr.std(0)
        R = np.corrcoef(Z.T)
        iu = np.triu_indices(R.shape[0], 1)
        rows.append(dict(dataset=d, N=ds["Y"].shape[1], d=ds["Y"].shape[1] * C.HORIZON, T=len(ds["Y"]),
                         n_train=len(sp["train"]), n_cal=len(sp["cal"]), n_sel=len(sp["sel"]),
                         n_test=len(sp["test"]), mean_corr=float(R[iu].mean()),
                         agg_channels=int((ds["agg_w"] > 0).sum()),
                         source=ds["meta"]["source"],
                         sha256=ds["meta"].get("zip_sha256", ds["meta"].get("csv_sha256", "generated")),
                         period=ds["meta"].get("period", "synthetic"),
                         clients=ds["meta"].get("clients", "")))
        if d in C.EXPECTED_SHA256:
            assert rows[-1]["sha256"] == C.EXPECTED_SHA256[d], f"{d}: SHA-256 mismatch, data differ from the paper's"
        print(rows[-1])
    os.makedirs(C.RESULTS, exist_ok=True)
    with open(os.path.join(C.RESULTS, "datasets.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
