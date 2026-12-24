"""Compact channel-mixing forecaster with a low-rank-plus-diagonal Gaussian head.

Given a flattened multichannel history (and covariates) it emits, for the joint target vector
y in R^d (d = N * H, index h*N + i), a conditional Gaussian N(mu(x), F(x)F(x)^T + diag(D(x))).
It is trained by the exact multivariate negative log-likelihood (GPVar-style low-rank head), so its
samples are coherent joint samples, not independent marginal draws.
"""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from torch.distributions import LowRankMultivariateNormal

import config as C


class JointMLP(nn.Module):
    """anchor: None, or dict(N=channels, L=lookback, rel=bool). With an anchor the mean is
    mu(x) = a_p * persistence + a_s * seasonal-naive + head_mu(h): a residual (skip) forecaster whose
    per-coordinate mixing weights a_p, a_s (2d scalars, stored fp16 in every quantised model, never
    allocated bits) are learned jointly. rel=True feeds the trunk the history minus the last value."""

    def __init__(self, d_in, d_out, hidden=C.HIDDEN, n_blocks=C.N_BLOCKS, rank=C.RANK, anchor=None):
        super().__init__()
        self.d, self.r = d_out, rank
        self.anchor = anchor
        if anchor is not None:
            N, L = anchor["N"], anchor["L"]
            H = d_out // N
            h0 = np.repeat(np.arange(H), N)
            ch = np.tile(np.arange(N), H)
            self.register_buffer("idx_p", torch.from_numpy((L - 1) * N + ch).long())
            self.register_buffer("idx_s", torch.from_numpy((L - C.SEASON + h0) * N + ch).long())
            self.a_p = nn.Parameter(torch.full((d_out,), 0.5))
            self.a_s = nn.Parameter(torch.full((d_out,), 0.5))
        self.inp = nn.Linear(d_in, hidden)
        self.blocks = nn.ModuleList()
        for _ in range(n_blocks):
            self.blocks.append(nn.ModuleList([nn.Linear(hidden, hidden), nn.Linear(hidden, hidden)]))
        self.head_mu = nn.Linear(hidden, d_out)
        self.head_F = nn.Linear(hidden, d_out * rank)
        self.head_D = nn.Linear(hidden, d_out)

    def trunk(self, x):
        if self.anchor is not None and self.anchor.get("rel"):
            N, L = self.anchor["N"], self.anchor["L"]
            hist = x[:, : L * N].view(-1, L, N)
            x = torch.cat([(hist - hist[:, -1:, :]).reshape(len(x), -1), x[:, L * N:]], 1)
        h = Fn.gelu(self.inp(x))
        for l1, l2 in self.blocks:
            h = h + l2(Fn.gelu(l1(h)))
        return h

    def forward(self, x):
        h = self.trunk(x)
        mu = self.head_mu(h)
        if self.anchor is not None:
            mu = mu + self.a_p * x[:, self.idx_p] + self.a_s * x[:, self.idx_s]
        Fm = self.head_F(h).view(-1, self.d, self.r) / np.sqrt(self.r)
        D = Fn.softplus(self.head_D(h)) + 1e-3
        return mu, Fm, D

    def quant_layers(self):
        """Ordered (name, nn.Linear) pairs that the allocators assign bit-widths to."""
        out = [("inp", self.inp)]
        for b, (l1, l2) in enumerate(self.blocks):
            out += [(f"blk{b}.fc1", l1), (f"blk{b}.fc2", l2)]
        out += [("head_mu", self.head_mu), ("head_F", self.head_F), ("head_D", self.head_D)]
        return out


def spec(dsname):
    """Base-model hyper-parameters of a dataset (config.BASE; see RUNLOG for the validation tuning)."""
    return C.BASE.get(dsname, C.BASE_DEFAULT)


def build(dsname, d_in, d_out, n_chan, sp=None):
    sp = spec(dsname) if sp is None else sp
    anchor = None if sp["anchor"] == "none" else dict(N=n_chan, L=sp["lookback"], rel=sp["anchor"] == "mix_rel")
    return JointMLP(d_in, d_out, hidden=sp["hidden"], anchor=anchor)


def anchor_params(model):
    return [model.a_p, model.a_s] if model.anchor is not None else []


def nll(model, x, y):
    mu, Fm, D = model(x)
    return -LowRankMultivariateNormal(mu, Fm, D).log_prob(y).mean() / y.shape[1]


def set_determinism(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(C.TORCH_THREADS)
    torch.use_deterministic_algorithms(True)


def train(Xtr, Ytr, Xva, Yva, seed, log=None, dsname=None, n_chan=None, sp=None):
    """Adam on the joint NLL; keeps the epoch with the best NLL on the calibration split."""
    set_determinism(seed)
    sp = spec(dsname) if sp is None else sp
    model = build(dsname, Xtr.shape[1], Ytr.shape[1], n_chan, sp)
    opt = torch.optim.Adam(model.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
    epochs = sp["epochs"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Xtr_t, Ytr_t = torch.from_numpy(Xtr), torch.from_numpy(Ytr)
    Xva_t, Yva_t = torch.from_numpy(Xva), torch.from_numpy(Yva)
    g = torch.Generator().manual_seed(seed)
    best, best_state, hist = np.inf, None, []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr_t), generator=g)
        tot = 0.0
        for i in range(0, len(perm), C.BATCH):
            idx = perm[i: i + C.BATCH]
            loss = nll(model, Xtr_t[idx], Ytr_t[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        model.eval()
        with torch.no_grad():
            v = nll(model, Xva_t, Yva_t).item()
        hist.append((ep, tot / len(perm), v))
        if v < best:
            best, best_state = v, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    if log is not None:
        log.extend(hist)
    return model


@torch.no_grad()
def predict(model, X, bs=2048):
    mus, Fs, Ds = [], [], []
    for i in range(0, len(X), bs):
        mu, Fm, D = model(torch.from_numpy(X[i: i + bs]))
        mus.append(mu.numpy()); Fs.append(Fm.numpy()); Ds.append(D.numpy())
    return np.concatenate(mus).astype(np.float64), np.concatenate(Fs).astype(np.float64), \
        np.concatenate(Ds).astype(np.float64)
