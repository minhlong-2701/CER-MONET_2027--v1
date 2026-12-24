"""Per-layer sensitivity estimates and the shared multiple-choice-knapsack (MCKP) allocator.

Each allocator produces layer sensitivity scores. Except for TQS greedy promotion,
allocation uses the same conservative rounded MCKP under the same actual byte budget.
The DP is exact for rounded costs, not necessarily for the original byte constraint. All signals use validation data only (cal and sel splits).

  HAWQ-MSE    Omega = Tr(H_l)/n_l * ||Q_b(W_l)-W_l||^2, H = Hessian of the point-forecast MSE
              (Hutchinson trace; HAWQ-V2 style).
  Fisher-NLL  same with the empirical Fisher of the joint NLL (the training loss).
  TQS-PTQ     re-implementation of Pavlova et al. (2026): gamma_l = (1/T) ln(mean_s ||dY_s||^2 /
              ||dtheta_l||_F^2) with a 6-bit per-tensor probe on the mean trajectory (T = H);
              allocation by their greedy-promotion variant (see tqs_greedy).
  CovPres     measured mean ||R_q(x) - R(x)||_F^2 of predicted correlation matrices.
  KL-Pres     measured mean KL(N_fp(x) || N_q(x)) of the full predictive Gaussians.
  JERA        (proposed) measured increase of the joint-event Brier loss after the deployed marginal
              recalibration (refit on cal), on the sel split, made monotone in b.
  JERA-T      ablation: label-free version, mean (p_q - p_fp)^2 of event probabilities.
  JERA-raw    ablation: event Brier without recalibration inside the probe.
"""
import numpy as np
import torch

import config as C
import jointeval as J
import model as M
import quant as Q


# ------------------------------------------------------------------ gradient-based traces
def _layer_params(model):
    return [lin.weight for _, lin in model.quant_layers()]


def hutchinson_trace(model, loss_fn, n_iter=C.HUTCHINSON_ITERS, seed=0):
    params = _layer_params(model)
    loss = loss_fn(model)
    grads = torch.autograd.grad(loss, params, create_graph=True, allow_unused=True)
    # parameters the loss does not depend on (e.g. covariance heads under the point MSE) have an
    # identically zero Hessian block
    used = [i for i, gr in enumerate(grads) if gr is not None]
    g = torch.Generator().manual_seed(seed)
    tr = np.zeros(len(params))
    for _ in range(n_iter):
        vs = [(torch.randint(0, 2, p.shape, generator=g) * 2 - 1).float() for p in params]
        Hv = torch.autograd.grad([grads[i] for i in used], [params[i] for i in used],
                                 grad_outputs=[vs[i] for i in used], retain_graph=True, allow_unused=True)
        for i, h in zip(used, Hv):
            if h is not None:
                tr[i] += (h * vs[i]).sum().item() / n_iter
    return np.maximum(tr, 0.0)


def empirical_fisher_trace(model, X, Y):
    params = _layer_params(model)
    tr = np.zeros(len(params))
    for i in range(len(X)):
        loss = M.nll(model, X[i: i + 1], Y[i: i + 1]) * Y.shape[1]
        gs = torch.autograd.grad(loss, params)
        for j, gg in enumerate(gs):
            tr[j] += (gg ** 2).sum().item() / len(X)
    return tr


def quant_err_norm2(model, bits):
    return np.array([[((Q.fake_quant(lin.weight.detach().double().numpy(), b) -
                        lin.weight.detach().double().numpy()) ** 2).sum() for b in bits]
                     for _, lin in model.quant_layers()])


# ------------------------------------------------------------------ TQS
@torch.no_grad()
def tqs_gamma(model, X):
    mu0, _, _ = M.predict(model, X)
    gam = []
    for li, (_, lin) in enumerate(model.quant_layers()):
        W = lin.weight.detach().double().numpy()
        dW = Q.fake_quant(W, C.TQS_PROBE_BITS, per_row=False) - W
        mp = Q.perturb_one(model, li, C.TQS_PROBE_BITS, per_row=False)
        mu1, _, _ = M.predict(mp, X)
        num = ((mu1 - mu0) ** 2).sum(1).mean()
        gam.append(np.log(num / ((dW ** 2).sum() + 1e-12) + 1e-300) / C.HORIZON)
    return np.array(gam)


# ------------------------------------------------------------------ MCKP
def mckp(omega, costs, budget, unit=16):
    """Exact DP for the conservatively rounded multiple-choice knapsack.
    costs rounded UP to `unit` bytes, so the returned allocation is always feasible."""
    L, K = omega.shape
    cu = np.ceil(costs / unit).astype(int)
    B = int(budget // unit)
    INF = np.inf
    dp = np.full(B + 1, INF)
    dp[0] = 0.0
    choice = np.zeros((L, B + 1), int)
    for l in range(L):
        new = np.full(B + 1, INF)
        for k in range(K):
            c = cu[l, k]
            if c > B:
                continue
            cand = np.full(B + 1, INF)
            cand[c:] = dp[: B + 1 - c] + omega[l, k]
            better = cand < new - 1e-15
            new[better] = cand[better]
            choice[l, better] = k
        dp = new
    b = int(np.argmin(dp))
    if not np.isfinite(dp[b]):
        raise ValueError("infeasible budget")
    alloc = [0] * L
    for l in range(L - 1, -1, -1):
        k = choice[l, b]
        alloc[l] = k
        b -= cu[l, k]
    return alloc


# ------------------------------------------------------------------ probes on validation
class ProbeContext:
    """Validation data and FP32 reference quantities shared by all measured-probe allocators."""

    def __init__(self, model, Xcal, Ycal, Xsel, Ysel, ev):
        self.model, self.ev = model, ev
        self.Xcal, self.Ycal, self.Xsel, self.Ysel = Xcal, Ycal, Xsel, Ysel
        self.pred_cal = M.predict(model, Xcal)
        self.pred = M.predict(model, Xsel)
        self.rec = J.fit_recal(*self.pred_cal, Ycal)
        S = C.N_SAMPLES_PROBE
        self.fp_marg = J.evaluate(self.pred, self.rec, "marg", Ysel, ev, S=S, full=False)
        self.fp_raw = J.evaluate(self.pred, self.rec, "raw", Ysel, ev, S=S, full=False)
        self.R = J.correlation(self.pred[1], self.pred[2])


def probe_tables(ctx, tiers=C.TIERS):
    """Measured Omega tables for CovPres, KL-Pres, JERA, JERA-T, JERA-raw (layer x tier)."""
    L = len(ctx.model.quant_layers())
    names = ["CovPres", "KL-Pres", "JERA", "JERA-T", "JERA-raw"]
    tab = {n: np.zeros((L, len(tiers))) for n in names}
    S = C.N_SAMPLES_PROBE
    for li in range(L):
        for ki, b in enumerate(tiers):
            mq = Q.perturb_one(ctx.model, li, b)
            pq = M.predict(mq, ctx.Xsel)
            rec_q = J.fit_recal(*M.predict(mq, ctx.Xcal), ctx.Ycal)
            rm = J.evaluate(pq, rec_q, "marg", ctx.Ysel, ctx.ev, S=S, full=False)
            rr = J.evaluate(pq, rec_q, "raw", ctx.Ysel, ctx.ev, S=S, full=False)
            tab["JERA"][li, ki] = rm["brier"].mean() - ctx.fp_marg["brier"].mean()
            tab["JERA-raw"][li, ki] = rr["brier"].mean() - ctx.fp_raw["brier"].mean()
            tab["JERA-T"][li, ki] = ((rm["probs"] - ctx.fp_marg["probs"]) ** 2).mean()
            Rq = J.correlation(pq[1], pq[2])
            tab["CovPres"][li, ki] = ((Rq - ctx.R) ** 2).sum((1, 2)).mean()
            tab["KL-Pres"][li, ki] = J.gauss_kl(*ctx.pred, *pq).mean()
    raw = {k: v.copy() for k, v in tab.items()}
    for n in names:   # monotone in bit-width: fewer bits never predicted to be better than more bits
        t = tab[n]
        for ki in range(len(tiers) - 2, -1, -1):
            t[:, ki] = np.maximum(t[:, ki], t[:, ki + 1])
    return tab, raw


def gradient_tables(ctx, tiers=C.TIERS):
    X = torch.from_numpy(ctx.Xsel[: C.SENS_WINDOWS])
    Y = torch.from_numpy(ctx.Ysel[: C.SENS_WINDOWS])
    m = ctx.model

    def mse(model):
        mu, _, _ = model(X)
        return ((mu - Y) ** 2).mean()

    tr_mse = hutchinson_trace(m, mse)
    tr_fis = empirical_fisher_trace(m, X[:256], Y[:256])
    n = np.array([lin.weight.numel() for _, lin in m.quant_layers()])
    E = quant_err_norm2(m, tiers)
    gam = tqs_gamma(m, ctx.Xsel[: C.SENS_WINDOWS])
    return {"HAWQ-MSE": (tr_mse / n)[:, None] * E,
            "Fisher-NLL": (tr_fis / n)[:, None] * E,
            "TQS-PTQ": gam}, dict(tr_mse=tr_mse, tr_fisher=tr_fis, tqs_gamma=gam)


TQS_INACTIVE = -50.0   # gamma below this: numerically zero trajectory divergence ("inactive" layer)


def tqs_greedy(gamma, shapes, budget, tiers=C.TIERS):
    """TQS-PTQ allocation step, greedy-promotion form (Pavlova et al. 2026 report it to be
    near-identical to their MCKP form). All layers start at the bottom tier; active layers are visited
    in decreasing gamma and promoted to the highest tier that still fits the byte budget. Inactive
    layers stay at the bottom tier. (Their MCKP objective gamma * 2^-b is degenerate here because
    every gamma is negative on our normalised outputs, which would send every layer to 2 bits.)"""
    alloc = [tiers[0]] * len(shapes)
    used = sum(Q.layer_bytes(s, tiers[0]) for s in shapes)
    for l in np.argsort(-gamma, kind="stable"):
        if gamma[l] <= TQS_INACTIVE:
            continue
        for b in sorted(tiers, reverse=True):
            extra = Q.layer_bytes(shapes[l], b) - Q.layer_bytes(shapes[l], alloc[l])
            if used + extra <= budget:
                used += extra
                alloc[l] = b
                break
    return alloc


def allocate_all(tables, shapes, budget, tiers=C.TIERS):
    costs = np.array([[Q.layer_bytes(s, b) for b in tiers] for s in shapes], float)
    out = {}
    for name, om in tables.items():
        if name == "TQS-PTQ":
            out[name] = tqs_greedy(om, shapes, budget, tiers)
            continue
        ks = mckp(om, costs, budget)
        out[name] = [tiers[k] for k in ks]
    return out
