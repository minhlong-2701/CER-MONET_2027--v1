"""Datasets: a correlated synthetic process with known conditional law, UCI Electricity, ETTh1.

All loaders return a dict with
  Y      (T, N) float64 observations in original units
  cov    (T, C) float32 covariates known at the forecast origin
  splits {'train','cal','sel','test'} -> int arrays of forecast origins t (history Y[t-L+1..t],
         target Y[t+1..t+H]); targets of different splits never overlap
  agg_w  (N,) weights defining the aggregate load S = sum_i w_i Y_i
  meta   provenance strings
"""
import hashlib
import os
import zipfile

import numpy as np
import pandas as pd

import config as C


def _origins(lo, hi):
    """Origins whose history fits (t >= L-1) and whose target rows lie in [lo, hi)."""
    lo_t = max(lo - 1, C.MAX_LOOKBACK - 1)
    hi_t = hi - C.HORIZON - 1
    return np.arange(lo_t, hi_t + 1)


def _split_val(val):
    half = len(val) // 2
    cal = val[: half - C.HORIZON]          # gap so cal targets do not overlap sel targets
    sel = val[half:]
    return cal, sel


def _calendar(hours, dow=None):
    f = [np.sin(2 * np.pi * hours / 24), np.cos(2 * np.pi * hours / 24)]
    if dow is not None:
        f += [np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)]
    return np.stack(f, 1).astype(np.float32)


# ------------------------------------------------------------------ synthetic
class SynthProcess:
    """x_t = level + season_t + z_t,   z_t = a z_{t-1} + eps_t,
    eps_t = sqrt(W_t) (B0 g(c_t) f_t + s u_t),  f_t ~ N(0, I_k), u_t ~ N(0, I_N),
    W_t = 1 (Gaussian) or (nu-2)/chi2_nu (shared scale mixing => t-type tail dependence),
    c_t = phi c_{t-1} + sd eta_t (observed regime covariate), g(c) = 0.4 + 1.2 sigmoid(2c).
    The loading multiplier g(c_t) makes the cross-channel correlation state dependent."""

    def __init__(self, nu):
        p = C.SYNTH
        rng = np.random.default_rng(p["data_seed"])
        self.N, self.k = p["N"], p["k_factors"]
        self.nu = nu
        b1 = rng.uniform(0.5, 0.9, self.N)
        b2 = rng.uniform(0.3, 0.6, self.N) * np.where(np.arange(self.N) < self.N // 2, 1.0, -1.0)
        self.B0 = np.stack([b1, b2], 1)
        self.level = 10.0 + rng.uniform(0, 2, self.N)
        self.phase = rng.uniform(0, 2 * np.pi, self.N)
        self.samp = p["season_amp"] * rng.uniform(0.5, 1.0, self.N)
        self.a, self.phi, self.csd, self.s = p["ar"], p["c_ar"], p["c_sd"], p["diag_sd"]

    @staticmethod
    def g(c):
        return 0.4 + 1.2 / (1 + np.exp(-2 * c))

    def season(self, t):
        t = np.asarray(t, dtype=np.float64)
        return self.samp * np.sin(2 * np.pi * t[..., None] / 24 + self.phase)

    def _W(self, rng, shape):
        if self.nu is None:
            return np.ones(shape)
        return (self.nu - 2) / rng.chisquare(self.nu, shape)

    def eps(self, rng, c):
        """c: array (...,) -> eps (..., N)."""
        f = rng.standard_normal(c.shape + (self.k,))
        u = rng.standard_normal(c.shape + (self.N,))
        W = self._W(rng, c.shape)
        common = np.einsum("nk,...k->...n", self.B0, f) * self.g(c)[..., None]
        return np.sqrt(W)[..., None] * (common + self.s * u)

    def simulate(self, T, seed):
        rng = np.random.default_rng(seed)
        c = np.zeros(T)
        z = np.zeros((T, self.N))
        for t in range(1, T):
            c[t] = self.phi * c[t - 1] + self.csd * rng.standard_normal()
        e = self.eps(rng, c)
        for t in range(1, T):
            z[t] = self.a * z[t - 1] + e[t]
        x = self.level + self.season(np.arange(T)) + z
        return x, z, c

    def truth_samples(self, z0, c0, t0, M, seed):
        """Future paths given state (z_t, c_t) at origins t0. z0 (W,N), c0 (W,) -> (W, M, H, N)."""
        rng = np.random.default_rng(seed)
        W = z0.shape[0]
        z = np.repeat(z0[:, None, :], M, 1)
        c = np.repeat(c0[:, None], M, 1)
        out = np.empty((W, M, C.HORIZON, self.N))
        for h in range(C.HORIZON):
            c = self.phi * c + self.csd * rng.standard_normal(c.shape)
            z = self.a * z + self.eps(rng, c)
            out[:, :, h, :] = self.level + self.season(t0 + h + 1)[:, None, :] + z
        return out


def load_synth(name):
    nu = None if name == "synth_gauss" else 4.0
    proc = SynthProcess(nu)
    T = C.SYNTH["T"]
    x, z, c = proc.simulate(T, seed=C.SYNTH["data_seed"] + (0 if nu is None else 1))
    hours = np.arange(T) % 24
    cov = np.concatenate([_calendar(hours), c[:, None].astype(np.float32)], 1)
    n_tr, n_va = int(0.6 * T), int(0.2 * T)
    train = _origins(0, n_tr)
    val = _origins(n_tr, n_tr + n_va)
    test = _origins(n_tr + n_va, T)
    cal, sel = _split_val(val)
    return dict(name=name, Y=x, cov=cov, splits=dict(train=train, cal=cal, sel=sel, test=test),
                agg_w=np.ones(proc.N), chan=[f"s{i}" for i in range(proc.N)],
                proc=proc, z=z, c=c,
                meta=dict(source="synthetic factor process (src/data.py:SynthProcess)",
                          nu="inf" if nu is None else str(nu)))


# ------------------------------------------------------------------ electricity
ELEC_ZIP = os.path.join(C.DATA_ROOT, "electricity", "electricityloaddiagrams20112014.zip")


def _elec_hourly():
    cache = os.path.join(C.CACHE, "electricity_hourly.pkl")
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    with zipfile.ZipFile(ELEC_ZIP) as zf:
        name = [n for n in zf.namelist() if n.endswith("LD2011_2014.txt")][0]
        with zf.open(name) as fh:
            df = pd.read_csv(fh, sep=";", decimal=",", index_col=0, parse_dates=True)
    df = df.astype(np.float64)
    hourly = df.resample("1h", label="right", closed="right").mean()   # mean kW over the hour
    os.makedirs(C.CACHE, exist_ok=True)
    hourly.to_pickle(cache)
    return hourly


def load_electricity():
    h = _elec_hourly()
    h = h.loc["2012-01-01 01:00":"2015-01-01 00:00"]
    vals = h.values
    ok = []
    for j, col in enumerate(h.columns):
        v = vals[:, j]
        if np.isnan(v).any() or v.std() <= 0:
            continue
        zero = (v <= 0).astype(int)
        # longest run of zero readings
        runs = np.diff(np.flatnonzero(np.diff(np.r_[0, zero, 0])))[::2] if zero.any() else [0]
        if max(runs) >= 24:
            continue
        ok.append(col)
    ok = sorted(ok)
    rng = np.random.default_rng(C.ELEC_SUBSET_SEED)
    pick = sorted(rng.choice(len(ok), C.ELEC_N_CLIENTS, replace=False))
    cols = [ok[i] for i in pick]
    Y = h[cols].values
    idx = h.index
    cov = _calendar(idx.hour.values, idx.dayofweek.values)
    t_val = int(np.searchsorted(idx, pd.Timestamp("2014-01-01 01:00")))
    t_test = int(np.searchsorted(idx, pd.Timestamp("2014-07-01 01:00")))
    train = _origins(0, t_val)
    val = _origins(t_val, t_test)
    test = _origins(t_test, len(idx))
    cal, sel = _split_val(val)
    sha = hashlib.sha256(open(ELEC_ZIP, "rb").read()).hexdigest()
    return dict(name="electricity", Y=Y, cov=cov, splits=dict(train=train, cal=cal, sel=sel, test=test),
                agg_w=np.ones(len(cols)), chan=cols,
                meta=dict(source="UCI ElectricityLoadDiagrams20112014 (id 321), 15-min kW -> hourly mean",
                          zip_sha256=sha, eligible_clients=str(len(ok)), clients=" ".join(cols),
                          period=f"{idx[0]} .. {idx[-1]}"))


# ------------------------------------------------------------------ ETTh1
ETT_CSV = os.path.join(C.DATA_ROOT, "ETTh1", "ETTh1.csv")


def load_etth1():
    df = pd.read_csv(ETT_CSV, parse_dates=["date"])
    chan = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
    Y = df[chan].values.astype(np.float64)
    idx = pd.DatetimeIndex(df["date"])
    cov = _calendar(idx.hour.values, idx.dayofweek.values)
    # standard ETT split: 12 / 4 / 4 months
    b1, b2, b3 = 12 * 30 * 24, 16 * 30 * 24, 20 * 30 * 24
    train = _origins(0, b1)
    val = _origins(b1, b2)
    test = _origins(b2, b3)
    cal, sel = _split_val(val)
    # aggregate = total useful load across the three voltage levels
    agg_w = np.array([1, 0, 1, 0, 1, 0, 0], dtype=np.float64)
    sha = hashlib.sha256(open(ETT_CSV, "rb").read()).hexdigest()
    return dict(name="etth1", Y=Y, cov=cov, splits=dict(train=train, cal=cal, sel=sel, test=test),
                agg_w=agg_w, chan=chan,
                meta=dict(source="ETDataset ETTh1.csv (github.com/zhouhaoyi/ETDataset, ETT-small)",
                          csv_sha256=sha, period=f"{idx[0]} .. {idx[b3-1]}"))


def load(name):
    if name.startswith("synth"):
        return load_synth(name)
    if name == "electricity":
        return load_electricity()
    if name == "etth1":
        return load_etth1()
    raise ValueError(name)


def windows(ds, origins, mean, std, L=None):
    """Model inputs/targets for origins (z-scored with train statistics)."""
    Y = (ds["Y"] - mean) / std
    L, H = (C.BASE.get(ds["name"], C.BASE_DEFAULT)["lookback"] if L is None else L), C.HORIZON
    hist = np.stack([Y[t - L + 1: t + 1] for t in origins])            # (W, L, N)
    tgt = np.stack([Y[t + 1: t + H + 1] for t in origins])             # (W, H, N)
    X = np.concatenate([hist.reshape(len(origins), -1), ds["cov"][origins]], 1).astype(np.float32)
    return X, tgt.reshape(len(origins), -1).astype(np.float32)
