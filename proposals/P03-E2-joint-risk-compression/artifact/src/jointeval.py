"""Joint predictive sampling, marginal recalibration, joint decision events and scores.

Coordinates: the model works in train-z-scored space; a joint target has d = H*N coordinates
(index h*N + i). Raw units are recovered per channel (x_raw = x_z * std_i + mean_i) before the
aggregate S_h = sum_i w_i x_raw[h, i] is formed.

Recalibration modes (every compressed model and the FP32 model get exactly the same treatment,
fitted on the same calibration split):
  raw     model samples as issued.
  marg    per-coordinate quantile recalibration (Kuleshov et al. 2018): each coordinate's model
          score z_j = (x_j - mu_j)/sigma_j is passed through T_j(z) = Qhat_j(Phi(z)), Qhat_j the
          empirical quantile function of calibration scores. T_j is increasing, so the copula of the
          joint samples is unchanged (Proposition 1).
  copula  marginal recalibration + a static Gaussian copula re-estimated on calibration normal
          scores (shrunk toward identity); discards the model's conditional dependence.
"""
import numpy as np
from scipy.special import ndtr, ndtri

import config as C


# ------------------------------------------------------------------ predictive objects
def marg_sd(F, D):
    return np.sqrt((F ** 2).sum(-1) + D)


def correlation(F, D):
    S = np.einsum("wdr,wer->wde", F, F)
    idx = np.arange(F.shape[1])
    S[:, idx, idx] += D
    s = np.sqrt(S[:, idx, idx])
    return S / (s[:, :, None] * s[:, None, :])


def gauss_kl(mu0, F0, D0, mu1, F1, D1):
    """KL(N0 || N1) for low-rank-plus-diagonal Gaussians, computed densely (d <= 96)."""
    d = mu0.shape[1]
    idx = np.arange(d)
    S0 = np.einsum("wdr,wer->wde", F0, F0); S0[:, idx, idx] += D0
    S1 = np.einsum("wdr,wer->wde", F1, F1); S1[:, idx, idx] += D1
    L1 = np.linalg.cholesky(S1)
    L0 = np.linalg.cholesky(S0)
    A = np.linalg.solve(L1, L0)
    tr = (A ** 2).sum((1, 2))
    dm = np.linalg.solve(L1, (mu1 - mu0)[..., None])[..., 0]
    logdet = 2 * (np.log(np.diagonal(L1, axis1=1, axis2=2)).sum(1) - np.log(np.diagonal(L0, axis1=1, axis2=2)).sum(1))
    return 0.5 * (tr + (dm ** 2).sum(1) - d + logdet)


# ------------------------------------------------------------------ recalibration
class Recal:
    """Per-coordinate quantile recalibration fitted on calibration scores z (W, d)."""

    def __init__(self, z, G=C.RECAL_GRID):
        n, d = z.shape
        lev = np.linspace(0.5 / n, 1 - 0.5 / n, G)
        self.lev = lev
        self.g = ndtri(lev)                                   # model-score grid (common)
        self.q = np.quantile(z, lev, axis=0).T                # (d, G) recalibrated scores
        k = 10
        gl, gh = self.g[:k], self.g[-k:]
        self.slo = np.array([np.polyfit(gl, self.q[j, :k], 1)[0] for j in range(d)]).clip(0.2, 5)
        self.shi = np.array([np.polyfit(gh, self.q[j, -k:], 1)[0] for j in range(d)]).clip(0.2, 5)
        # conformal-style interval and median levels
        a = C.ALPHA
        lo_l = np.floor((n + 1) * a / 2) / n
        hi_l = min(1.0, np.ceil((n + 1) * (1 - a / 2)) / n)
        self.lo = np.quantile(z, lo_l, axis=0)
        self.hi = np.quantile(z, hi_l, axis=0)
        self.med = np.quantile(z, 0.5, axis=0)
        # static copula (normal scores of calibration PITs)
        ranks = z.argsort(0).argsort(0) + 1
        ns = ndtri(ranks / (n + 1))
        R = np.corrcoef(ns.T)
        self.R = (1 - C.COPULA_SHRINK) * R + C.COPULA_SHRINK * np.eye(d)
        self.Rchol = np.linalg.cholesky(self.R)

    def map(self, z):
        """z (..., d) model scores -> recalibrated scores, monotone per coordinate.
        Inside the grid: linear interpolation of Qhat_j in probability level u = Phi(z) (the level
        grid is uniform, so the bracketing index is computed in closed form). Outside: linear
        extrapolation in z with the fitted tail slopes."""
        g, q, lev = self.g, self.q, self.lev
        G = len(g)
        pos = (ndtr(z) - lev[0]) / (lev[1] - lev[0])
        k = np.clip(np.floor(pos).astype(np.int64), 0, G - 2)
        t = np.clip(pos - k, 0.0, 1.0)
        flat = k + (np.arange(z.shape[-1]) * G)
        qf = q.ravel()
        out = qf[flat] + t * (qf[flat + 1] - qf[flat])
        out = np.where(z < g[0], q[:, 0] + self.slo * (z - g[0]), out)
        out = np.where(z > g[-1], q[:, -1] + self.shi * (z - g[-1]), out)
        return out


def fit_recal(mu, F, D, y):
    return Recal((y - mu) / marg_sd(F, D))


# ------------------------------------------------------------------ events
class Events:
    """Joint decision events with thresholds from the training split only."""

    def __init__(self, ds, mean, std):
        Ytr = ds["Y"][: ds["splits"]["train"][-1] + C.HORIZON + 1]
        self.mean, self.std, self.w = mean, std, ds["agg_w"]
        agg = Ytr @ self.w
        self.caps = np.quantile(agg, [0.9, 0.95, 0.99])
        self.tau = np.quantile(Ytr, 0.9, axis=0)
        N = Ytr.shape[1]
        self.ks = sorted(set([int(np.ceil(N / 4)), int(np.ceil(N / 2))]))
        self.N = N
        H = C.HORIZON
        self.names = [f"AGG{q}_h{h+1}" for q in (90, 95, 99) for h in range(H)] + \
                     [f"K{k}of{N}_h{h+1}" for k in self.ks for h in range(H)] + ["PEAK95"]
        self.family = np.array(["AGG"] * (3 * H) + ["KOFN"] * (len(self.ks) * H) + ["PEAK"])
        self.main = self.names.index("AGG95_h1")
        self.scale = np.mean(np.abs(Ytr[C.SEASON:] - Ytr[:-C.SEASON]), 0)    # MASE scale (raw units)

    def to_raw(self, xz):
        """xz (..., d) z-space -> (..., H, N) raw units."""
        x = xz.reshape(xz.shape[:-1] + (C.HORIZON, self.N))
        return x * self.std + self.mean

    def indicators(self, xraw):
        """xraw (..., H, N) -> bool (..., E)."""
        agg = xraw @ self.w                                       # (..., H)
        out = [agg[..., None, :] > self.caps[:, None]]            # (..., 3, H)
        cnt = (xraw > self.tau).sum(-1)                           # (..., H)
        out.append(cnt[..., None, :] >= np.array(self.ks)[:, None])
        flat = [o.reshape(o.shape[:-2] + (-1,)) for o in out]
        flat.append((agg.max(-1) > self.caps[1])[..., None])
        return np.concatenate(flat, -1)


# ------------------------------------------------------------------ sampling
def _crn(chunk_id, Wc, S, r, d, stream):
    rng = np.random.default_rng([C.CRN_SEED, stream, chunk_id])
    return rng.standard_normal((Wc, S, r)), rng.standard_normal((Wc, S, d))


def model_scores(F, D, chunk_id, S):
    """Standardised joint model samples z (Wc, S, d) ~ N(0, R(x)) using common random numbers."""
    e1, e2 = _crn(chunk_id, F.shape[0], S, F.shape[2], F.shape[1], 0)
    x = np.einsum("wdr,wsr->wsd", F, e1) + np.sqrt(D)[:, None, :] * e2
    return x / marg_sd(F, D)[:, None, :]


def copula_scores(rec, Wc, d, chunk_id, S):
    _, e = _crn(chunk_id, Wc, S, 1, d, 1)
    return e @ rec.Rchol.T


def joint_samples(pred, rec, mode, chunk, chunk_id, S, cop_from=None):
    """Samples in z-space for windows `chunk`. pred=(mu,F,D) and rec give the marginals;
    cop_from (optional (mu,F,D) of another model) supplies the copula instead of pred
    (used for the dependence-only / marginal-only decomposition)."""
    mu, F, D = (p[chunk] for p in pred)
    if mode == "copula":
        z = copula_scores(rec, len(chunk), mu.shape[1], chunk_id, S)
    elif cop_from is None:
        z = model_scores(F, D, chunk_id, S)
    else:
        z = model_scores(cop_from[1][chunk], cop_from[2][chunk], chunk_id, S)
    if mode in ("marg", "copula"):
        z = rec.map(z)
    return mu[:, None, :] + marg_sd(F, D)[:, None, :] * z


# ------------------------------------------------------------------ scores
def energy_score(X, y):
    t1 = np.linalg.norm(X - y[:, None, :], axis=-1).mean(1)
    t2 = np.linalg.norm(X - np.roll(X, 1, axis=1), axis=-1).mean(1)
    return t1 - 0.5 * t2


def variogram_score(X, y, N):
    W, S, d = X.shape
    H = d // N
    Xh = X[:, : C.N_SAMPLES_VS].reshape(W, -1, H, N)
    yh = y.reshape(W, H, N)
    iu = np.triu_indices(N, 1)
    ey = np.abs(yh[:, :, :, None] - yh[:, :, None, :])[:, :, iu[0], iu[1]] ** 0.5
    ex = (np.abs(Xh[..., :, None] - Xh[..., None, :])[..., iu[0], iu[1]] ** 0.5).mean(1)
    return ((ey - ex) ** 2).sum(-1).mean(-1)


def pinball(y, q, tau):
    u = y - q
    return np.maximum(tau * u, (tau - 1) * u)


def evaluate(pred, rec, mode, y, ev, S=C.N_SAMPLES, full=True, cop_from=None, chunk=256):
    """Per-window metrics. y: (W, d) z-space targets. Returns dict of per-window arrays + probs."""
    W, d = y.shape
    probs = np.empty((W, len(ev.names)), np.float32)
    res = {k: np.empty(W) for k in (["es", "vs", "pin95", "pin99", "exc95", "exc99"] if full else [])}
    for c0 in range(0, W, chunk):
        idx = np.arange(c0, min(W, c0 + chunk))
        X = joint_samples(pred, rec, mode, idx, c0 // chunk, S, cop_from)
        xr = ev.to_raw(X)
        probs[idx] = ev.indicators(xr).mean(1)
        if full:
            res["es"][idx] = energy_score(X, y[idx])
            res["vs"][idx] = variogram_score(X, y[idx], ev.N)
            agg = xr @ ev.w                                     # (Wc, S, H)
            yagg = ev.to_raw(y[idx]) @ ev.w                     # (Wc, H)
            q95, q99 = np.quantile(agg, 0.95, axis=1), np.quantile(agg, 0.99, axis=1)
            res["pin95"][idx] = pinball(yagg, q95, 0.95).mean(1) / ev.caps[1] * 100
            res["pin99"][idx] = pinball(yagg, q99, 0.99).mean(1) / ev.caps[1] * 100
            res["exc95"][idx] = (yagg > q95).mean(1)
            res["exc99"][idx] = (yagg > q99).mean(1)
    obs = ev.indicators(ev.to_raw(y)).astype(np.float32)
    sq = (probs - obs) ** 2
    res["brier"] = sq.mean(1)
    for fam in ("AGG", "KOFN", "PEAK"):
        res["brier_" + fam] = sq[:, ev.family == fam].mean(1)
    res["probs"] = probs
    res["obs"] = obs
    if full:
        mu, F, D = pred
        r = rec
        sd = marg_sd(F, D)
        if mode == "raw":
            lo, hi, med = mu - 1.2815515655 * sd, mu + 1.2815515655 * sd, mu
        else:
            lo, hi, med = mu + sd * r.lo, mu + sd * r.hi, mu + sd * r.med
        cov = ((y >= lo) & (y <= hi)).astype(np.float64)                  # (W, d)
        res["cov"] = cov.mean(1)
        res["cov_coord"] = cov                                             # for per-channel calibration
        mr, yr = ev.to_raw(med), ev.to_raw(y)
        res["mase"] = (np.abs(mr - yr) / ev.scale).mean((1, 2))
    return res
