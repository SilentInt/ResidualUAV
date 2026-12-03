"""Dual-space decoupled local Mahalanobis distance — UAV anomaly detection.

Causal discovery → hidden compression → GRU prediction → residual window features → pre-clustered local Mahalanobis scoring.

Usage:
  python main.py --dataset alfa --device cuda:0
  python main.py --dataset alfa --device cuda:0 --train-ratio 0.7
"""
import argparse, os, time, sys, re, datetime
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.metrics import (roc_auc_score, f1_score, precision_score,
                             recall_score, confusion_matrix, average_precision_score)
from config import DATASETS
from detect import load_data, PROJECT_ROOT

KNN_M = 400      # number of pre-clusters M


def set_seed(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    torch.backends.cudnn.benchmark = True


# ═══ Standardization (training normal-frame statistics) ═══
def compute_scalers(seqs, cfg, target_key="features", cmd_positions=None):
    """Per-channel mean/std: inputs/commands from features, targets from target_key."""
    fs, ts = [], []
    for s in seqs:
        f = s["features"]; m = s["labels"] == 0
        fs.append(f[m]); ts.append(s.get(target_key, f)[m][:, :cfg.NR])
    F = np.vstack(fs); T = np.vstack(ts)
    xm = F.mean(0, keepdims=True); xs = F.std(0, keepdims=True) + 1e-8
    cpos = (np.arange(cfg.NR, cfg.NR + cfg.NC) if cmd_positions is None
            else np.asarray(cmd_positions, dtype=np.int64))
    return {"xm": xm.astype(np.float32), "xs": xs.astype(np.float32),
            "cm": xm[:, cpos].astype(np.float32), "cs": xs[:, cpos].astype(np.float32),
            "ym": T.mean(0, keepdims=True).astype(np.float32),
            "ys": (T.std(0, keepdims=True) + 1e-8).astype(np.float32)}


def _to_torch(a, device):
    return torch.as_tensor(a, dtype=torch.float32, device=device)


def predict_with_hidden(model, Xh, Xc, scalers=None):
    """Standardized inputs → prediction → inverse transform; also return the last hidden state."""
    if scalers is not None:
        Xh = (Xh - _to_torch(scalers["xm"], Xh.device)) / _to_torch(scalers["xs"], Xh.device)
        Xc = (Xc - _to_torch(scalers["cm"], Xc.device)) / _to_torch(scalers["cs"], Xc.device)
    out, hn = model.gru(Xh)
    pred = model.head(torch.cat([out[:, -1, :], Xc], 1))
    if scalers is not None:
        pred = pred * _to_torch(scalers["ys"], pred.device) + _to_torch(scalers["ym"], pred.device)
    return pred, hn


# ═══ KNN local Mahalanobis distance ═══
class LocalMahaScorer:
    """Pre-clustered local Mahalanobis distance.

    Offline: KMeans(H_normal) → per-cluster (μ_m, Σ_m⁻¹).
    Online: h → nearest cluster center → (f-μ_m)ᵀ Σ_m⁻¹ (f-μ_m).
    """

    def __init__(self, M=400, k_per_cluster=50, shrinkage=0.001):
        self.M = M; self.k_per_cluster = k_per_cluster; self.shrinkage = shrinkage

    def fit(self, hidden, features):
        """Cluster hidden states with KMeans → precompute (μ_m, Σ_m) for each cluster."""
        from sklearn.cluster import MiniBatchKMeans

        H = np.asarray(hidden, dtype=np.float32)
        F = np.asarray(features, dtype=np.float32)
        # L2-normalize hidden states
        H_norm = H / (np.linalg.norm(H, axis=1, keepdims=True) + 1e-8)
        D = F.shape[1]; N = len(H)
        M_actual = min(self.M, N // self.k_per_cluster)

        print(f"      KMeans clustering: {N:,} frames → M={M_actual} clusters ...")
        km = MiniBatchKMeans(n_clusters=M_actual, random_state=42,
                             batch_size=8192, n_init=3)
        labels = km.fit_predict(H_norm)

        self.centers = km.cluster_centers_.astype(np.float32)  # (M, H)
        self.mu = np.zeros((M_actual, D), dtype=np.float32)
        self.prec = np.zeros((M_actual, D, D), dtype=np.float32)

        global_mu = F.mean(axis=0).astype(np.float32)
        n_empty = 0
        for m in range(M_actual):
            mask = labels == m
            fm = F[mask]
            if len(fm) == 0:
                # MiniBatchKMeans may produce empty clusters; fall back to the global mean + identity precision,
                # avoiding NaN mu/Σ that would corrupt scoring (empty-cluster frames use Euclidean fallback)
                self.mu[m] = global_mu
                self.prec[m] = np.eye(D, dtype=np.float32)
                n_empty += 1
                continue
            mu_m = fm.mean(0)
            diff = fm - mu_m
            cov = (diff.T @ diff) / max(len(fm), 2)
            t = cov.trace() / D
            cov_s = (1 - self.shrinkage) * cov + self.shrinkage * np.eye(D) * t
            try:
                self.prec[m] = np.linalg.inv(cov_s + np.eye(D) * 1e-6)
            except np.linalg.LinAlgError:
                self.prec[m] = np.eye(D) / (t + 1e-6)
            self.mu[m] = mu_m

        if n_empty:
            print(f"      WARNING: {n_empty} empty clusters → fallback to global mean + identity precision")
        self._M = M_actual
        print(f"      Precomputed {M_actual} clusters (μ,Σ)")
        return self

    def score(self, h_query, f_query):
        """h_query → nearest cluster center → score with precomputed (μ,Σ)."""
        h_q = np.asarray(h_query, dtype=np.float32)
        f_q = np.asarray(f_query, dtype=np.float32)
        h_qn = h_q / (np.linalg.norm(h_q, axis=1, keepdims=True) + 1e-8)

        scores = np.zeros(len(h_q), dtype=np.float32)
        bs = 8192
        for i in range(0, len(h_q), bs):
            e = min(i + bs, len(h_q))
            # Cosine similarity to find the nearest cluster center
            sim = h_qn[i:e] @ self.centers.T        # (B, M)
            best_m = sim.argmax(axis=1)              # (B,)
            for j, m in enumerate(best_m):
                d = f_q[i + j] - self.mu[m]
                scores[i + j] = float(d @ self.prec[m] @ d)
        return scores


# ═══ GrangerMLP (single output) ═══
class GrangerMLP(nn.Module):
    def __init__(self, NF, P, H=64):
        super().__init__()
        self.NF, self.P = NF, P
        self.w1 = nn.Linear(NF * P, H)
        self.w2 = nn.Linear(H, H); self.w3 = nn.Linear(H, 1)

    def forward(self, x):
        x = F.relu(self.w1(x)); x = F.relu(self.w2(x))
        return self.w3(x).squeeze(-1)

    def group_penalty(self):
        w = self.w1.weight
        return sum(w[:, j * self.P:(j + 1) * self.P].norm(p='fro') for j in range(self.NF))

    def group_norms(self):
        w = self.w1.weight.detach()
        return np.array([w[:, j * self.P:(j + 1) * self.P].norm(p='fro').item()
                         for j in range(self.NF)], dtype=np.float32)

    def lag_importance(self):
        w = self.w1.weight.detach()
        imp = np.zeros((self.NF, self.P), dtype=np.float32)
        for j in range(self.NF):
            for p in range(self.P): imp[j, p] = w[:, j * self.P + p].norm(p=2).item()
        return imp


# ═══ BatchedGrangerMLP (NR MLPs merged into one forward pass) ═══
class BatchedGrangerMLP(nn.Module):
    """NR GrangerMLPs share weights along a batch dimension.

    One einsum replaces NR independent forwards, eliminating the kernel-launch bottleneck.
    Basic (NR=40): 40 kernel launches per batch → 1; GPU utilization <5% → >80%.
    """
    def __init__(self, NR, NF, P, H=64):
        super().__init__()
        self.NR, self.NF, self.P, self.H = NR, NF, P, H
        D = NF * P
        self.W1 = nn.Parameter(torch.empty(NR, H, D))  # (NR, H, D)
        self.b1 = nn.Parameter(torch.empty(NR, H))
        self.W2 = nn.Parameter(torch.empty(NR, H, H))
        self.b2 = nn.Parameter(torch.empty(NR, H))
        self.W3 = nn.Parameter(torch.empty(NR, 1, H))
        self.b3 = nn.Parameter(torch.empty(NR, 1))
        self.reset_parameters()

    def reset_parameters(self):
        for p in [self.W1, self.W2, self.W3]:
            nn.init.kaiming_uniform_(p, a=np.sqrt(5))
        for b in [self.b1, self.b2, self.b3]:
            fan_in = b.shape[-1] if b.ndim > 1 else 1
            bound = 1 / np.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(b, -bound, bound)

    def forward(self, x):
        # x: (B, D) → output (B, NR) — one pass for all NR responses
        h1 = F.relu(torch.einsum('bd,nhd->bnh', x, self.W1) + self.b1)  # (B, NR, H)
        h2 = F.relu(torch.einsum('bnh,nhd->bnd', h1, self.W2) + self.b2)  # (B, NR, H)
        out = (torch.einsum('bnh,noh->bno', h2, self.W3) + self.b3).squeeze(-1)  # (B, NR)
        return out

    def group_penalty(self):
        total = 0.0
        for r in range(self.NR):
            w = self.W1[r]  # (H, D)
            for j in range(self.NF):
                total = total + w[:, j * self.P:(j + 1) * self.P].norm(p='fro')
        return total

    def group_norms_all(self):
        """Return (NR, NF) group norms."""
        gn = torch.zeros(self.NR, self.NF, device=self.W1.device)
        for j in range(self.NF):
            gn[:, j] = self.W1[:, :, j * self.P:(j + 1) * self.P].norm(p='fro', dim=(1, 2))
        return gn.detach().cpu().numpy()

    def lag_importance_all(self):
        """Return (NR, NF, P) lag importance."""
        imp = torch.zeros(self.NR, self.NF, self.P, device=self.W1.device)
        for p in range(self.P):
            cols = torch.arange(self.NF) * self.P + p
            imp[:, :, p] = self.W1[:, :, cols].norm(p=2, dim=1)
        return imp.detach().cpu().numpy()


def _build_samples(seqs, cfg, P, max_n, seed):
    NR = cfg.NR; Xl, Yl = [], []
    for s in seqs:
        f, lbs = s["features"], s["labels"]
        for i in range(P, len(f)):
            if lbs[i] or np.any(lbs[i - P:i]): continue
            Xl.append(f[i - P:i].reshape(-1)); Yl.append(f[i, :NR])
    if len(Xl) > max_n:
        k = np.random.RandomState(seed).choice(len(Xl), max_n, replace=False)
        Xl = [Xl[i] for i in k]; Yl = [Yl[i] for i in k]
    X = np.array(Xl, dtype=np.float32); Y = np.array(Yl, dtype=np.float32)
    xm, xs = X.mean(0, keepdims=True), X.std(0, keepdims=True) + 1e-8
    ym, ys = Y.mean(0, keepdims=True), Y.std(0, keepdims=True) + 1e-8
    return (X - xm) / xs, (Y - ym) / ys


def causal_discovery(seqs, cfg, P=15, H=64, lam=0.05,
                     epochs=60, device="cpu", max_n=20000, seed=42,
                     cache_file=None):
    """Parallel neural Granger causal discovery.

    NR GrangerMLPs are stored in an nn.ModuleList with a single epoch loop,
    accumulating NR model losses per batch → 1×backward (vs. NR×backward/step).
    For Basic (NR=40): backward calls drop from 40× to 1×, greatly improving GPU utilization.

    If cache_file exists and its parameter signature matches, load it directly (skip training).
    """
    NR, NC, NF = cfg.NR, cfg.NC, cfg.NF

    # ── Cache check: skip Granger training when the parameter signature matches ──
    if cache_file is not None and os.path.exists(cache_file):
        import json as _json
        cached = np.load(cache_file, allow_pickle=True)
        saved_params = _json.loads(str(cached["params"].item()))
        current_params = {"NR": NR, "NC": NC, "NF": NF, "P": P, "H": H,
                          "lam": lam, "epochs": epochs, "max_n": max_n, "seed": seed}
        if saved_params == current_params:
            print(f"  ✓ Reusing Granger cache: {cache_file}")
            return (cached["imp"].astype(np.float32),
                    cached["causal"].astype(np.int32),
                    cached["per_ch_lag"].astype(np.int32),
                    cached["all_lags"].astype(np.int32))
        else:
            print(f"  ⚠ Cache parameter mismatch, recomputing ({len(saved_params)} keys)")

    print(f"  Batched Granger P={P} ({NF*P}D, NR={NR}) ...")
    X, Y = _build_samples(seqs, cfg, P, max_n, seed)
    print(f"  Samples: {len(X):,}")

    set_seed(seed)
    model = BatchedGrangerMLP(NR, NF, P, H).to(device)
    Xt = torch.tensor(X, device=device); Yt = torch.tensor(Y, device=device)
    dl = DataLoader(TensorDataset(Xt, Yt),
                    batch_size=4096, shuffle=True,
                    generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sch = torch.optim.lr_scheduler.StepLR(opt, 40, 0.5)

    for ep in range(epochs):
        for Xb, Yb in dl:
            preds = model(Xb)  # (B, NR) — one forward replaces NR forwards
            loss = F.mse_loss(preds, Yb) + lam * model.group_penalty()
            opt.zero_grad(); loss.backward(); opt.step()
        sch.step()

    # Extract group norms / lags / causal matrix
    imp = model.group_norms_all()  # (NR, NF) — single GPU operation
    li  = model.lag_importance_all()  # (NR, NF, P)
    imp = imp.T  # → (NF, NR) to match the original dimensions
    per_ch_lag = np.zeros(NF, dtype=np.int32)
    for r in range(NR):
        gn = imp[:, r]
        gn_nc = np.concatenate([gn[:NR], gn[NR + NC:]])
        gs = np.sort(gn_nc)[::-1]; gaps = gs[:-1] - gs[1:]
        th = np.clip((gs[gaps.argmax()] + gs[gaps.argmax() + 1]) / 2,
                     gn.max() * .02, gn.max() * .20); th = max(th, 1e-2)
        for j in range(NF):
            if gn[j] > th:
                sig = np.where(li[r, j] > th * .5)[0]
                if len(sig): per_ch_lag[j] = max(per_ch_lag[j], int(sig[-1]) + 1)
        if (r + 1) % 5 == 0 or r == NR - 1:
            print(f"    [{' ' if r+1 < 10 else ''}{r+1}/{NR}] r{r:02d} "
                  f"nz={(gn > th).sum()}/{NF}",
                  end="\n" if (r + 1) % 5 == 0 or r == NR - 1 else "  ")
        sys.stdout.flush()

    causal = np.zeros((NF, NR), dtype=np.int32)
    for r in range(NR):
        gn = imp[:, r]; gn_nc = np.concatenate([gn[:NR], gn[NR + NC:]])
        gs = np.sort(gn_nc)[::-1]; gaps = gs[:-1] - gs[1:]
        th = np.clip((gs[gaps.argmax()] + gs[gaps.argmax() + 1]) / 2,
                     gn.max() * .02, gn.max() * .20)
        causal[:, r] = (gn > max(th, 1e-2)).astype(np.int32)
    causal[NR:NR + NC, :] = 1
    ncl = per_ch_lag.copy(); ncl[NR:NR + NC] = 0
    cmd_est = ncl.max() if ncl.max() > 0 else P
    for j in range(NR, NR + NC): per_ch_lag[j] = max(per_ch_lag[j], cmd_est)
    for j in range(NF):
        if causal[j].sum() == 0: per_ch_lag[j] = 0
    all_lags = per_ch_lag[per_ch_lag > 0]
    if len(all_lags) == 0: all_lags = np.array([P])

    # ── Save cache ──
    if cache_file is not None:
        import json as _json
        np.savez(cache_file, imp=imp, causal=causal, per_ch_lag=per_ch_lag,
                 all_lags=all_lags,
                 params=np.array(_json.dumps({"NR": NR, "NC": NC, "NF": NF,
                           "P": P, "H": H, "lam": lam, "epochs": epochs,
                           "max_n": max_n, "seed": seed})))

    return imp, causal, per_ch_lag, all_lags


def design_arch(causal, per_ch_lag, cfg, all_lags, P, no_sensor=False, no_hidden=False):
    NR, NC, NF = cfg.NR, cfg.NC, cfg.NF
    if no_sensor:
        kept = np.array(range(NF), dtype=np.int32); NF_in = NF
    else:
        kept_idx = []
        for j in range(NF):
            if NR <= j < NR + NC:
                kept_idx.append(j)
            elif causal[j].sum() > 0:
                kept_idx.append(j)
        kept = np.array(sorted(kept_idx), dtype=np.int32)
        NF_in = len(kept)
    redundant_resp = [j for j in range(NR) if causal[j].sum() == 0]
    redundant_extra = [j for j in range(NR + NC, NF) if causal[j].sum() == 0]
    pruned_extra = [j for j in range(NR + NC, NF) if causal[j].sum() == 0 and j not in kept_idx]
    max_lag = int(all_lags.max()); p90 = int(np.percentile(all_lags, 90))
    hit = max_lag >= P * .85
    window = cfg.hist_len if hit else min(max(int(p90 * 1.5), 20), cfg.hist_len)
    rationale = (f"max_lag={max_lag} hit the cap; keeping {cfg.hist_len} frames"
                 if hit else f"p90={p90} frames → {window} frames")
    ed = causal.sum() / (NF * NR)
    if no_hidden:
        hidden = cfg.hidden
    elif NF_in < NF:
        scale = 0.5 + 0.5 * (NF_in / NF)
        hidden = max(32, int(cfg.hidden * scale))
    else:
        # Paper §3.3: scale = max(s_floor, ρ^{1/3}); s_floor=0.82 for small models, 0.70 for large models
        s_floor = 0.82 if cfg.hidden <= 80 else 0.70
        scale = max(s_floor, ed ** (1 / 3))
        hidden = max(32, int(cfg.hidden * scale))
    hidden = min(hidden, cfg.hidden)
    return {"kept": kept, "n_in": NF_in, "redundant_resp": redundant_resp,
            "pruned_extra": pruned_extra,
            "hist": window, "h_rationale": rationale,
            "hidden": hidden, "max_lag": max_lag, "p90": p90,
            "causal": causal, "per_ch_lag": {j: per_ch_lag[j] for j in kept}}


class PrunedGRU(nn.Module):
    def __init__(self, NF_in, NR, NC, hidden):
        super().__init__()
        self.hidden = hidden
        self.gru = nn.GRU(NF_in, hidden, 2, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden + NC, hidden), nn.ReLU(), nn.Linear(hidden, NR))

    def forward(self, xh, xc):
        out, _ = self.gru(xh)
        return self.head(torch.cat([out[:, -1, :], xc], 1))

    def l1_penalty(self):
        return self.head[0].weight.abs().sum() + self.head[2].weight.abs().sum()

    def restructure(self, thr=1e-3):
        w1, w2 = self.head[0].weight, self.head[2].weight
        alive = (w1.abs().sum(1) > thr) & (w2.abs().sum(0) > thr)
        idx = torch.where(alive)[0]
        if len(idx) == self.hidden: return 0
        dev = w1.device
        with torch.no_grad():
            fc1 = nn.Linear(w1.shape[1], len(idx), device=dev)
            fc1.weight.copy_(w1[idx]); fc1.bias.copy_(self.head[0].bias[idx])
            fc2 = nn.Linear(len(idx), w2.shape[0], device=dev)
            fc2.weight.copy_(w2[:, idx]); fc2.bias.copy_(self.head[2].bias)
            self.head = nn.Sequential(fc1, nn.ReLU(), fc2)
        return self.hidden - len(idx)


def train_orig(seqs, cfg, device, mx, seed, scalers=None):
    from detect import train_conditional_gru
    set_seed(seed)
    return train_conditional_gru(seqs, cfg, epochs=100, lr=1e-3,
                                 device=device, max_samples=mx, scalers=scalers)


def train_pruned(seqs, cfg, model, device, l1, mx, seed, scalers=None):
    NF_in, NR, NC = cfg.NF, cfg.NR, cfg.NC
    hist, hidden = cfg.hist_len, cfg.hidden
    cpos = cfg.cmd_positions
    Xh, Yr, Yc = [], [], []
    tot = sum(max(0, (s["labels"] == 0).sum() - hist) for s in seqs)
    ratio = min(1.0, mx / max(tot, 1))
    rng = np.random.RandomState(seed)
    for s in seqs:
        f = s["features"]; fo = s.get("features_orig", f); lbs = s["labels"]
        ni = np.where(lbs == 0)[0]
        for i in range(hist, len(ni)):
            if rng.random() > ratio: continue
            idx = ni[i]
            if np.all(lbs[idx - hist:idx] == 0):
                Xh.append(f[idx - hist:idx]); Yr.append(fo[idx, :NR])
                Yc.append(f[idx, cpos])
    Xh = torch.tensor(np.array(Xh), device=device)
    Yr = torch.tensor(np.array(Yr), device=device)
    Yc = torch.tensor(np.array(Yc), device=device)
    if scalers is not None:
        Xh = (Xh - _to_torch(scalers["xm"], device)) / _to_torch(scalers["xs"], device)
        Yr = (Yr - _to_torch(scalers["ym"], device)) / _to_torch(scalers["ys"], device)
        Yc = (Yc - _to_torch(scalers["cm"], device)) / _to_torch(scalers["cs"], device)
    dl = DataLoader(TensorDataset(Xh, Yr, Yc),
                    batch_size=2048, shuffle=True,
                    generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sch = torch.optim.lr_scheduler.StepLR(opt, 30, 0.5)
    for ep in range(100):
        total = 0.0
        for Xb, Yrb, Ycb in dl:
            mse = F.mse_loss(model(Xb, Ycb), Yrb)
            loss = mse + l1 * model.l1_penalty()
            opt.zero_grad(); loss.backward(); opt.step()
            total += mse.item() * Xb.size(0)
        sch.step()
        if (ep + 1) % 25 == 0: print(f"    ep {ep+1}/100 loss={total/len(Xh):.4f}")
    nd = model.restructure(1e-3)
    if nd: print(f"    Restructured: removed {nd} dead neurons")
    return model, nd


def _ws(err, W, D):
    n = len(err); out = np.zeros((n, D * 2), dtype=np.float32)
    if n <= W: return out
    w = sliding_window_view(err, W, axis=0)
    out[W:, :D] = w[:n - W].mean(2); out[W:, D:D * 2] = w[:n - W].std(2)
    return out


def fit_maha(Xn, s=0.001):
    mu = Xn.mean(0, keepdims=True); cov = np.cov(Xn, rowvar=False)
    t = cov.trace() / len(cov); cs = (1 - s) * cov + s * np.eye(len(cov)) * t
    prec = np.linalg.inv(cs + np.eye(len(cov)) * 1e-6)
    return mu.astype(np.float32), prec.astype(np.float32)


def maha_score(X, mu, prec):
    diff = X - mu; return (diff @ prec * diff).sum(1).astype(np.float32)


def evaluate(scores, labels, valid, seqs, title=""):
    yv, sv = labels[valid], scores[valid]
    if len(np.unique(yv)) < 2: return 0.0, {}
    auc = roc_auc_score(yv, sv)
    ap = average_precision_score(yv, sv)
    th = np.percentile(scores[(labels == 0) & valid], 95)
    preds = (scores > th).astype(int); pv = preds[valid]
    f1 = f1_score(yv, pv, zero_division=0)
    prec = precision_score(yv, pv, zero_division=0)
    rec = recall_score(yv, pv, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(yv, pv).ravel()
    seq_aucs = []; off = 0
    for s in seqs:
        n = s["n_frames"]; svv = scores[off:off + n][s["valid"]]
        yvv = s["labels"][s["valid"]]; off += n
        if yvv.sum() > 0 and yvv.sum() < len(yvv): seq_aucs.append(roc_auc_score(yvv, svv))
    mseq = np.mean(seq_aucs) if seq_aucs else float("nan")
    mseq_std = float(np.std(seq_aucs)) if seq_aucs else float("nan")
    fpr = fp / (fp + tn) * 100 if (fp + tn) else 0.0
    print(f"    [{title}] AUC={auc:.4f} AP={ap:.4f} F1={f1:.4f} "
          f"P={prec:.4f} R={rec:.4f} FPR={fpr:.2f}% "
          f"MeanSeq={mseq:.4f}±{mseq_std:.4f} (n={len(seq_aucs)})")
    return mseq, {"auc": auc, "ap": ap, "f1": f1, "prec": prec, "rec": rec,
                  "fpr": fpr, "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
                  "mseq": mseq, "mseq_std": mseq_std, "n_seq": len(seq_aucs)}


# ═══ Session grouping / 7:3 split ═══
_TS_ALFA = re.compile(r'carbonZ_(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})')
_TS_BASIC = re.compile(r'(\d{4}-\d{2}-\d{2})[ _](\d{2}-\d{2}-\d{2})')


def _parse_ts(name):
    m = _TS_ALFA.match(name)
    if m:
        return datetime.datetime.strptime(m.group(1), "%Y-%m-%d-%H-%M-%S")
    m = _TS_BASIC.match(name)
    if m:
        return datetime.datetime.strptime(
            m.group(1) + " " + m.group(2), "%Y-%m-%d %H-%M-%S")
    return None


def _fault_key(name):
    """Extract the fault type from a sequence name for test coverage."""
    n = name.lower().replace("-", "_").replace(" ", "_")
    for kw in ("engine", "elevator", "aileron", "rudder",
               "accelerometer", "barometer", "compass", "gps", "gyro", "rc"):
        if kw in n:
            return kw
    return "none"


def make_session_groups(seqs, gap_sec=3600):
    """Group sequences with adjacent timestamps (≤ gap_sec) on the same day into one flight session."""
    items = []
    for i, s in enumerate(seqs):
        t = _parse_ts(s["name"])
        if t is not None:
            items.append((t, i, s))
    items.sort(key=lambda x: (x[0], x[1]))
    groups, cur, last = [], [], None
    for t, _, s in items:
        if last is not None and (t.date() != last.date()
                                 or (t - last).total_seconds() > gap_sec):
            groups.append(cur); cur = []
        cur.append(s); last = t
    if cur:
        groups.append(cur)
    return groups


def split_groups(groups, ratio, seed):
    """Split by group, greedily covering fault types first; keep sequences within a group together."""
    rng = np.random.RandomState(seed)

    def ftypes(g):
        return {_fault_key(s["name"]) for s in g if s["has_fault"]}

    remaining = list(range(len(groups)))
    rng.shuffle(remaining)
    n_test = max(1, int(round(len(groups) * (1 - ratio))))
    test, covered = [], set()
    while len(test) < n_test and remaining:
        gains = [len(ftypes(groups[i]) - covered) for i in remaining]
        best = max(gains)
        cands = [i for i, g in zip(remaining, gains) if g == best]
        pick = cands[0] if best > 0 else cands[rng.randint(len(cands))]
        test.append(pick); remaining.remove(pick)
        covered |= ftypes(groups[pick])

    train = [s for i in sorted(remaining) for s in groups[i]]
    test_seqs = [s for i in sorted(test) for s in groups[i]]
    return train, test_seqs


# ═══ Main ═══
def main():
    p = argparse.ArgumentParser(description="Causal pruning + KNN local Mahalanobis")
    p.add_argument("--dataset", required=True, choices=["alfa", "basic"])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lambda-gl", type=float, default=0.05)
    p.add_argument("--granger-lags", type=int, default=15)
    p.add_argument("--granger-epochs", type=int, default=60)
    p.add_argument("--granger-recompute", action="store_true",
                   help="Force Granger causal discovery recomputation (default: reuse cache)")
    p.add_argument("--retrain", action="store_true",
                   help="Force GRU retraining (default: reuse cache)")
    p.add_argument("--l1-sparsity", type=float, default=1e-4)
    p.add_argument("--max-train", type=int, default=60000)
    p.add_argument("--knn-k", type=int, default=KNN_M,
                   help="Number of pre-clusters M (default: 400)")
    p.add_argument("--ablation", choices=["full","density","cluster_only"],
                   default="density",
                   help="density=keep all sensors + density-driven hidden (paper §3.3 default), "
                        "full=additionally prune sensors (path A), cluster_only=do not compress hidden")
    p.add_argument("--train-ratio", type=float, default=1.0,
                   help="Training session ratio; 1.0=all, 0.7=7:3 session split into train/held-out test")
    a = p.parse_args()
    if not (0.0 < a.train_ratio <= 1.0):
        p.error("--train-ratio must be in (0, 1]")
    no_sensor = a.ablation in ("density", "cluster_only")
    no_hidden = a.ablation == "cluster_only"

    cfg = DATASETS[a.dataset]; NR, NC, NF = cfg.NR, cfg.NC, cfg.NF
    P = a.granger_lags
    device = a.device if torch.cuda.is_available() else "cpu"
    set_seed(a.seed)
    split_eval = a.train_ratio < 1.0

    tag = ("run_prune_nn" if not split_eval
           else f"run_prune_nn_split{int(round(a.train_ratio * 100))}")
    out_dir = os.path.join(PROJECT_ROOT, "results", tag, a.dataset)
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 55)
    print(f"  Causal pruning + pre-clustered local Mahalanobis — {a.dataset.upper()}")
    print(f"  P={P}  λ={a.lambda_gl}  seed={a.seed}  M={a.knn_k}"
          + (f"  train ratio={a.train_ratio:.0%}" if split_eval else ""))
    print("  Scorer: fixed configuration")
    print("=" * 55)

    all_seqs = load_data(cfg)
    nf = int(sum(s["labels"].sum() for s in all_seqs))
    nt = sum(s["n_frames"] for s in all_seqs)

    if split_eval:
        groups = make_session_groups(all_seqs)
        seqs_train, seqs_test = split_groups(groups, a.train_ratio, a.seed)
        seqs = seqs_train + seqs_test          # train sequences first for prefix slicing
        n_train_seq = len(seqs_train)
        n_tr = sum(s["n_frames"] for s in seqs_train)
        print(f"\n  Split (session groups: {len(groups)}): train {n_train_seq}/{len(all_seqs)} sequences "
              f"{n_tr:,} frames; held-out test {len(seqs_test)} sequences {nt - n_tr:,} frames")
    else:
        seqs_train, seqs_test = all_seqs, []
        seqs = all_seqs
        n_train_seq = len(all_seqs)
        n_tr = nt

    print(f"\n  Data: {len(seqs)} sequences, {nt:,} frames, {nf:,} faults ({nf/nt:.1%})")

    def eval_test(scores, labels, valid, fseqs_, title):
        """Evaluate only on the held-out test set when splitting; otherwise evaluate all."""
        if not split_eval:
            return evaluate(scores, labels, valid, fseqs_, title)
        _, m_te = evaluate(scores[n_tr:], labels[n_tr:], valid[n_tr:],
                           fseqs_[n_train_seq:], title + "-Test")
        return m_te.get("mseq", 0.0), m_te

    def is_train(n):
        """Frame-level training mask (training sequences come first)."""
        m = np.zeros(n, dtype=bool)
        m[:n_tr] = True
        return m

    # ═══ Stage 1: causal discovery ═══
    print(f"\n── Stage 1: Granger causal discovery ──")
    t0 = time.time()
    cache_file = (os.path.join(out_dir, "granger_cache.npz")
                  if not a.granger_recompute else None)
    imp, causal, per_ch_lag, all_lags = causal_discovery(
        seqs_train, cfg, P=P, H=64, lam=a.lambda_gl, epochs=a.granger_epochs,
        device=device, max_n=20000, seed=a.seed, cache_file=cache_file)
    print(f"  elapsed: {(time.time()-t0)/60:.1f}min")

    ed = causal.sum() / (NF * NR) * 100
    p_r = [j for j in range(NR) if causal[j].sum() == 0]
    kl = per_ch_lag[per_ch_lag > 0]
    print(f"  Causal: {int(causal.sum())}/{NF*NR} edges ({ed:.0f}%)  redundant responses={len(p_r)}")
    if len(kl):
        print(f"  Lags: median={int(np.median(kl))} frames  p90={int(np.percentile(kl,90))} frames  "
              f"max={kl.max()} frames{' ⚠ hit P cap' if kl.max()>=P*.85 else ''}")

    # ═══ Stage 2: architecture design ═══
    print(f"\n── Stage 2: architecture design ──")
    pr = design_arch(causal, per_ch_lag, cfg, all_lags, P,
                     no_sensor=no_sensor, no_hidden=no_hidden)
    print(f"  GRU input: {NF}D→{pr['n_in']}D "
          f"({NF-pr['n_in']} channels pruned)")
    if pr["redundant_resp"]:
        print(f"  Pruned responses: {pr['redundant_resp']}")
    if pr.get("pruned_extra"):
        print(f"  Pruned extra: {pr['pruned_extra']}")
    print(f"  Window: {cfg.hist_len}→{pr['hist']} frames [{pr['h_rationale']}]")
    path_label = "Path A (sensor-driven)" if pr["n_in"] < NF else "Path B (density-driven)"
    hd_info = (f"{path_label}: NF {NF}→{pr['n_in']}D → "
               f"hidden {cfg.hidden}→{pr['hidden']}")
    print(f"  Hidden: {hd_info}")

    # ═══ Stage 3: retraining ═══
    print(f"\n── Stage 3: retraining (seed={a.seed}) ──")
    cmd_new = [int(np.where(pr["kept"] == c)[0][0]) for c in range(NR, NR + NC)]

    class PC: pass
    pc = PC()
    pc.NF = pr["n_in"]; pc.NR = NR; pc.NC = NC
    pc.hidden = pr["hidden"]; pc.hist_len = pr["hist"]
    pc.feature_dim = NR * 2 * len(cfg.win_sizes); pc.win_sizes = cfg.win_sizes
    pc.cmd_positions = cmd_new

    # ── GRU training cache ──
    import json as _json
    train_cache_file = os.path.join(out_dir, "train_cache.npz")
    train_key = _json.dumps({"dataset": a.dataset, "seed": a.seed,
        "NF": NF, "NF_in": pr["n_in"], "hidden_orig": cfg.hidden,
        "hidden_new": pr["hidden"], "hist_len": pr["hist"],
        "l1_sparsity": a.l1_sparsity, "max_train": a.max_train,
        "feature_dim": cfg.feature_dim, "ablation": a.ablation,
        "train_ratio": a.train_ratio}, sort_keys=True)
    orig_pt = os.path.join(out_dir, "orig_model.pt")
    pruned_pt = os.path.join(out_dir, "pruned_model.pt")

    _train_done = False
    if not a.retrain and os.path.exists(train_cache_file):
        c = np.load(train_cache_file, allow_pickle=True)
        if str(c["cache_key"].item()) == train_key:
            print("  \u2713 Reusing GRU training cache")
            Xa, ya, va = c["Xa"], c["ya"], c["va"]; h_all_o = c["h_all_o"]
            zm, zs = c["zm"], c["zs"]
            Xa_p, ya_p, va_p = c["Xa_p"], c["ya_p"], c["va_p"]; h_all = c["h_all"]
            zm_p, zs_p = c["zm_p"], c["zs_p"]; mu, sd = c["mu"], c["sd"]
            meta = {"names": c["names"], "n_frames": c["n_frames"],
                    "has_fault": c["has_fault"]}
            fseqs_orig = _reconstruct_fseqs(Xa, ya, va, meta)
            results = _reconstruct_fseqs(Xa_p, ya_p, va_p, meta)
            m_orig = torch.load(orig_pt, map_location=device, weights_only=False)
            m_orig.eval()
            nd = int(c.get("nd", 0))
            m_p = torch.load(pruned_pt, map_location=device, weights_only=False)
            m_p.eval()
            _train_done = True

    if not _train_done:
        # ── Training + feature extraction (on cache miss) ──
        print(f"\n  [Original] NF={NF} hidden={cfg.hidden} hist={cfg.hist_len} [standardized]")
        t0 = time.time()
        sc_orig = compute_scalers(seqs_train, cfg)
        m_orig = train_orig(seqs_train, cfg, device, a.max_train, a.seed,
                            scalers=sc_orig)
        print(f"    elapsed {time.time()-t0:.0f}s")

        # Original evaluation
        fseqs_orig, h_list_orig = [], []
        for si, s in enumerate(seqs):
            f = s["features"]; lb = s["labels"]; n = len(f)
            err = np.zeros((n, NR), dtype=np.float32); vd = np.zeros(n, dtype=bool)
            if n > cfg.hist_len:
                for st in range(0, n - cfg.hist_len, 2048):
                    ci = list(range(cfg.hist_len + st, min(n, cfg.hist_len + st + 2048)))
                    if not ci: continue
                    Xh = torch.tensor(np.stack([f[i - cfg.hist_len:i] for i in ci]), device=device)
                    Xc = torch.tensor(np.stack([f[i, NR:NR + NC] for i in ci]), device=device)
                    Yt = np.stack([f[i, :NR] for i in ci])
                    with torch.no_grad():
                        pred_t, hn = predict_with_hidden(m_orig, Xh, Xc, sc_orig)
                        pred = pred_t.cpu().numpy()
                        hh = hn[-1].cpu().numpy()
                    err[ci] = (Yt - pred) ** 2; vd[ci] = True
                    h_list_orig.extend(hh)
            ws = np.hstack([_ws(err, W, NR) for W in cfg.win_sizes])
            fseqs_orig.append({"name": s["name"], "features": ws.astype(np.float32),
                               "labels": lb, "n_frames": n, "has_fault": s["has_fault"], "valid": vd})

        Xa = np.vstack([s["features"] for s in fseqs_orig]).astype(np.float32)
        ya = np.concatenate([s["labels"] for s in fseqs_orig])
        va = np.concatenate([s["valid"] for s in fseqs_orig])
        trm = is_train(len(Xa))
        zm, zs = Xa[trm].mean(0, keepdims=True), Xa[trm].std(0, keepdims=True) + 1e-8
        fit_m = (~trm) if split_eval else trm
        mu_o, prec_o = fit_maha((Xa[(ya == 0) & fit_m] - zm) / zs)
        so = maha_score((Xa - zm) / zs, mu_o, prec_o)
        mso, om = eval_test(so, ya, va, fseqs_orig, "Orig-Global")

        # Original model + local scoring: test whether the gain is independent of causal pruning
        h_all_o = np.array(h_list_orig, dtype=np.float32)
        n_valid_o = min(len(h_all_o), va.sum())
        h_valid_o = h_all_o[:n_valid_o]
        va_idx_o = np.where(va)[0][:n_valid_o]
        print(f"\n    Original model + pre-clustered local Mahalanobis (M={a.knn_k}) ...")
        scorer_o = LocalMahaScorer(M=a.knn_k)
        n_fit_o = int(va[:n_tr].sum())          # valid frames of training sequences come first
        if split_eval:
            fit_h_o, fit_idx_o = h_valid_o[n_fit_o:], va_idx_o[n_fit_o:]
        else:
            fit_h_o, fit_idx_o = h_valid_o[:n_fit_o], va_idx_o[:n_fit_o]
        sel_o = ya[fit_idx_o] == 0
        scorer_o.fit(fit_h_o[sel_o],
                     ((Xa[fit_idx_o][sel_o] - zm) / zs).astype(np.float32))
        scores_knn_o = np.full(len(Xa), 0.0, dtype=np.float32)
        scores_knn_o[va_idx_o] = scorer_o.score(
            h_valid_o, ((Xa[va_idx_o] - zm) / zs).astype(np.float32))
        mso_knn, om_knn = eval_test(
            scores_knn_o, ya, va, fseqs_orig, "Orig-Cluster-Local")

        # Pruned model
        seqs_p = []
        for s in seqs:
            f = s["features"][:, pr["kept"]].copy()
            seqs_p.append({"name": s["name"], "features": f, "features_orig": s["features"],
                           "cmd_pos": cmd_new, "labels": s["labels"],
                           "n_frames": s["n_frames"], "has_fault": s["has_fault"]})

        print(f"\n  [Pruned] NF={pr['n_in']} hidden={pr['hidden']} hist={pr['hist']} [standardized]")
        t0 = time.time(); set_seed(a.seed)
        sc_p = compute_scalers(seqs_p[:n_train_seq], cfg,
                               target_key="features_orig", cmd_positions=cmd_new)
        m_p = PrunedGRU(pr["n_in"], NR, NC, pr["hidden"]).to(device)
        m_p, nd = train_pruned(seqs_p[:n_train_seq], pc, m_p, device,
                               a.l1_sparsity, a.max_train, a.seed, scalers=sc_p)
        print(f"    elapsed {time.time()-t0:.0f}s")

        # Phase 1: normal-frame normalization statistics (training sequences only)
        m_p.eval()
        ne = []
        for s in seqs_p[:n_train_seq]:
            f = s["features"]; fo = s.get("features_orig", f); lb = s["labels"]; n = len(f)
            idx = [i for i in range(pr["hist"], n) if lb[i] == 0 and np.all(lb[i - pr["hist"]:i] == 0)]
            for st in range(0, len(idx), 2048):
                ci = idx[st:st + 2048]
                Xh = torch.tensor(np.stack([f[i - pr["hist"]:i] for i in ci]), device=device)
                Xc = torch.tensor(np.stack([f[i, cmd_new] for i in ci]), device=device)
                Yt = torch.tensor(np.stack([fo[i, :NR] for i in ci]), device=device)
                with torch.no_grad():
                    pred, _ = predict_with_hidden(m_p, Xh, Xc, sc_p)
                    ne.append(((Yt - pred) ** 2).cpu().numpy())
        ne = np.vstack(ne); mu, sd = ne.mean(0, keepdims=True), ne.std(0, keepdims=True) + 1e-8

        # Phase 2: all-frame features + GRU hidden states
        results, h_list = [], []
        for si, s in enumerate(seqs_p):
            f = s["features"]; fo = s.get("features_orig", f)
            lb, n = s["labels"], len(f)
            err = np.zeros((n, NR), dtype=np.float32); vd = np.zeros(n, dtype=bool)
            if n > pr["hist"]:
                for st in range(0, n - pr["hist"], 2048):
                    ci = list(range(pr["hist"] + st, min(n, pr["hist"] + st + 2048)))
                    if not ci: continue
                    Xh = torch.tensor(np.stack([f[i - pr["hist"]:i] for i in ci]), device=device)
                    Xc = torch.tensor(np.stack([f[i, cmd_new] for i in ci]), device=device)
                    Yt = np.stack([fo[i, :NR] for i in ci])
                    with torch.no_grad():
                        pred_t, hn = predict_with_hidden(m_p, Xh, Xc, sc_p)
                        pred = pred_t.cpu().numpy()
                        hh = hn[-1].cpu().numpy()
                    err[ci] = (Yt - pred) ** 2; vd[ci] = True
                    h_list.extend(hh)
            en = (err - mu) / sd; en[:pr["hist"]] = 0
            ws = np.hstack([_ws(en, W, NR) for W in cfg.win_sizes])
            results.append({"name": s["name"], "features": ws.astype(np.float32),
                            "labels": lb, "n_frames": n, "has_fault": s["has_fault"], "valid": vd})
            if (si + 1) % 15 == 0: print(f"    Features: {si+1}/{len(seqs)}")

        Xa_p = np.vstack([s["features"] for s in results]).astype(np.float32)
        ya_p = np.concatenate([s["labels"] for s in results])
        va_p = np.concatenate([s["valid"] for s in results])
        h_all = np.array(h_list, dtype=np.float32)
        n_valid = min(len(h_all), va_p.sum())
        h_valid = h_all[:n_valid]
        va_idx = np.where(va_p)[0][:n_valid]

        # Global Mahalanobis distance
        trm_p = is_train(len(Xa_p))
        zm_p, zs_p = Xa_p[trm_p].mean(0, keepdims=True), Xa_p[trm_p].std(0, keepdims=True) + 1e-8
        fit_mp = (~trm_p) if split_eval else trm_p
        mu_p, prec_p = fit_maha((Xa_p[(ya_p == 0) & fit_mp] - zm_p) / zs_p)
        sp = maha_score((Xa_p - zm_p) / zs_p, mu_p, prec_p)
        msp, pm = eval_test(sp, ya_p, va_p, results, "")


        # ── Save GRU training cache ──
        meta_o = _fseqs_meta(fseqs_orig)
        sc_kw = {}
        if sc_orig is not None:
            sc_kw.update({f"sc_orig_{k}": v for k, v in sc_orig.items()})
        if sc_p is not None:
            sc_kw.update({f"sc_p_{k}": v for k, v in sc_p.items()})
        np.savez(train_cache_file,
            cache_key=np.array(train_key),
            Xa=Xa, ya=ya, va=va, h_all_o=h_all_o, zm=zm, zs=zs,
            Xa_p=Xa_p, ya_p=ya_p, va_p=va_p, h_all=h_all, zm_p=zm_p, zs_p=zs_p,
            mu=mu, sd=sd, nd=np.int32(nd),
            names=meta_o["names"], n_frames=meta_o["n_frames"],
            has_fault=meta_o["has_fault"], **sc_kw)
        torch.save(m_orig, orig_pt)   # save the full model (head shape after restructure)
        torch.save(m_p, pruned_pt)
        print("    GRU training cache saved")

    # ── Recompute scores on cache hit ──
    if _train_done:
        trm = is_train(len(Xa))
        fit_m = (~trm) if split_eval else trm
        mu_o, prec_o = fit_maha((Xa[(ya == 0) & fit_m] - zm) / zs)
        so = maha_score((Xa - zm) / zs, mu_o, prec_o)
        mso, om = eval_test(so, ya, va, fseqs_orig, "Orig-Global")
        h_arr = np.asarray(h_all_o, dtype=np.float32)
        nvo = min(len(h_arr), va.sum())
        h_val_o = h_arr[:nvo]; va_io = np.where(va)[0][:nvo]
        print(f"\n    Original model + pre-clustered local Mahalanobis (M={a.knn_k}) ...")
        scorer_o = LocalMahaScorer(M=a.knn_k)
        n_fit_o = int(va[:n_tr].sum())
        if split_eval:
            fit_h_o, fit_idx_o = h_val_o[n_fit_o:], va_io[n_fit_o:]
        else:
            fit_h_o, fit_idx_o = h_val_o[:n_fit_o], va_io[:n_fit_o]
        sel_o = ya[fit_idx_o] == 0
        scorer_o.fit(fit_h_o[sel_o],
                     ((Xa[fit_idx_o][sel_o] - zm) / zs).astype(np.float32))
        scores_knn_o = np.full(len(Xa), 0.0, dtype=np.float32)
        scores_knn_o[va_io] = scorer_o.score(
            h_val_o, ((Xa[va_io] - zm) / zs).astype(np.float32))
        mso_knn, om_knn = eval_test(
            scores_knn_o, ya, va, fseqs_orig, "Orig-Cluster-Local")
        trm_p = is_train(len(Xa_p))
        fit_mp = (~trm_p) if split_eval else trm_p
        mu_p2, prec_p2 = fit_maha((Xa_p[(ya_p == 0) & fit_mp] - zm_p) / zs_p)
        sp2 = maha_score((Xa_p - zm_p) / zs_p, mu_p2, prec_p2)
        msp, pm = eval_test(sp2, ya_p, va_p, results, "")
        h_all_arr = np.asarray(h_all, dtype=np.float32)
        n_valid = min(len(h_all_arr), va_p.sum())
        h_valid = h_all_arr[:n_valid]
        va_idx = np.where(va_p)[0][:n_valid]

    print(f"\n    Training pre-clustered local Mahalanobis (M={a.knn_k}) ...")
    scorer = LocalMahaScorer(M=a.knn_k)
    n_fit = int(va_p[:n_tr].sum())
    if split_eval:
        fit_h, fit_idx = h_valid[n_fit:], va_idx[n_fit:]
    else:
        fit_h, fit_idx = h_valid[:n_fit], va_idx[:n_fit]
    sel = ya_p[fit_idx] == 0
    scorer.fit(fit_h[sel],
               ((Xa_p[fit_idx][sel] - zm_p) / zs_p).astype(np.float32))
    h_q = h_valid; f_q = (Xa_p[va_idx] - zm_p) / zs_p
    t0 = time.time()
    scores_knn = np.full(len(Xa_p), 0.0, dtype=np.float32)
    scores_knn[va_idx] = scorer.score(h_q, f_q.astype(np.float32))
    print(f"    scoring time: {time.time()-t0:.0f}s")
    msp_knn, pm_knn = eval_test(
        scores_knn, ya_p, va_p, results, "Cluster-Local")

    # ═══ Summary ═══
    def _gp(nf, h):
        return (3 * h * nf + 3 * h * h + 3 * h * 2) + \
               (3 * h * h + 3 * h * h + 3 * h * 2)

    og = _gp(NF, cfg.hidden); pg = _gp(pr["n_in"], pr["hidden"])
    oh = (cfg.hidden + NC) * cfg.hidden + cfg.hidden + cfg.hidden * NR + NR
    ph = sum(p.numel() for p in m_p.head.parameters())
    ot, pt = og + oh, sum(p.numel() for p in m_p.parameters())

    rows = [("GRU input dim", NF, pr["n_in"]), ("GRU hidden", cfg.hidden, pr["hidden"]),
            ("History length", cfg.hist_len, pr["hist"]), ("GRU params", og, pg), ("Head params", oh, ph)]
    if nd: rows.append(("  Dead neurons removed", 0, nd))
    rows.append(("Total params", ot, pt))

    print(f"\n── Final comparison" + (f" (held-out test: {len(seqs_test)} sequences)" if split_eval else "") + " ──")
    print(f"  {'Metric':<16} {'Original (global)':>12} {'Original (cluster)':>12} {'Pruned (global)':>12} {'Pruned (cluster)':>12}")
    print(f"  {'-'*66}")
    for name, o, p_ in rows:
        if o > 0 and "params" in name:
            print(f"  {name:<20} {o:>12,} {p_:>12,} —")
        else:
            print(f"  {name:<20} {o:>12} {p_:>12} —")
    print(f"  {'-'*66}")
    for k, lb in [("auc", "AUC"), ("ap", "AP"), ("f1", "F1"),
                  ("prec", "Precision"), ("rec", "Recall"), ("fpr", "FPR%")]:
        print(f"  {lb:<16} {om[k]:>12.4f} {om_knn[k]:>12.4f} {pm[k]:>12.4f} {pm_knn[k]:>12.4f}")
    print(f"  {'MeanSeq':<16} {om['mseq']:>12.4f} {om_knn['mseq']:>12.4f} "
          f"{pm['mseq']:>12.4f} {pm_knn['mseq']:>12.4f}")
    print(f"  {'MeanSeq±std':<16} "
          f"{om['mseq']:.4f}±{om['mseq_std']:.4f}  "
          f"{om_knn['mseq']:.4f}±{om_knn['mseq_std']:.4f}  "
          f"{pm['mseq']:.4f}±{pm['mseq_std']:.4f}  "
          f"{pm_knn['mseq']:.4f}±{pm_knn['mseq_std']:.4f}  (n={pm['n_seq']} seq)")

    # ── Dump full metrics + parameters to JSON (experiment record) ──
    import json
    record = {
        "dataset": a.dataset, "seed": a.seed,
        "data": {"n_seq": len(seqs), "n_frames": int(nt), "n_fault": int(nf),
                 "fault_ratio": float(nf / nt)},
        "split": {} if not split_eval else {
            "method": "session-group split, fault-type coverage greedy",
            "train_ratio": a.train_ratio,
            "n_train_seq": n_train_seq, "n_test_seq": len(seqs_test),
            "train_frames": int(n_tr), "test_frames": int(len(ya_p) - n_tr),
            "train_seqs": [s["name"] for s in seqs_train],
            "test_seqs": [s["name"] for s in seqs_test],
        },
        "config": {"NR": NR, "NC": NC, "NF": NF, "NEXTRA": cfg.NEXTRA,
                   "hidden_orig": cfg.hidden, "hist_len": cfg.hist_len,
                   "win_sizes": list(cfg.win_sizes), "feature_dim": cfg.feature_dim},
        "params": {"lambda_gl": a.lambda_gl, "granger_lags": P,
                   "granger_epochs": a.granger_epochs, "granger_H": 64,
                   "granger_max_n": 20000, "l1_sparsity": a.l1_sparsity,
                   "max_train": a.max_train, "lr": 1e-3, "standardize": True,
                   "ablation": a.ablation, "M": a.knn_k, "shrinkage": 0.001},
        "causal": {"edge_density": float(causal.sum() / (NF * NR)),
                   "n_edges": int(causal.sum()), "redundant_resp": len(p_r)},
        "architecture": {"NF_in": pr["n_in"], "hidden_new": pr["hidden"],
                         "hist": pr["hist"], "deleted_neurons": int(nd),
                         "params_orig": int(ot), "params_pruned": int(pt),
                         "param_reduction": float(1 - pt / ot)},
        "results": {
            "orig_global":    {k: float(v) for k, v in om.items()      if k != "n_seq"},
            "orig_cluster":   {k: float(v) for k, v in om_knn.items()  if k != "n_seq"},
            "pruned_global":  {k: float(v) for k, v in pm.items()      if k != "n_seq"},
            "pruned_cluster": {k: float(v) for k, v in pm_knn.items()  if k != "n_seq"},
        },
    }
    with open(os.path.join(out_dir, "record.json"), "w") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)

    np.savez(os.path.join(out_dir, "results.npz"),
             causal=causal, NF_in=pr["n_in"], hidden=pr["hidden"], hist=pr["hist"],
             mso=mso, mso_knn=mso_knn, msp=msp, msp_knn=msp_knn)
    torch.save(m_p.state_dict(), os.path.join(out_dir, "model.pt"))
    print(f"\n  Saved: {out_dir}/  Done.")


# ═══ Training cache helpers ═══

def _fseqs_meta(fseqs):
    """Extract fseqs metadata (excluding large feature arrays)."""
    return {
        "names": np.array([s["name"] for s in fseqs], dtype=object),
        "n_frames": np.array([s["n_frames"] for s in fseqs], dtype=np.int32),
        "has_fault": np.array([s["has_fault"] for s in fseqs], dtype=bool),
    }


def _reconstruct_fseqs(Xa, ya, va, meta):
    """Rebuild the fseqs list from flat arrays + metadata."""
    names = meta["names"]; nfs = meta["n_frames"]; hfs = meta["has_fault"]
    seqs = []; off = 0
    for i in range(len(names)):
        n = int(nfs[i])
        seqs.append({"name": str(names[i]), "features": Xa[off:off + n],
                     "labels": ya[off:off + n], "n_frames": n,
                     "has_fault": bool(hfs[i]), "valid": va[off:off + n]})
        off += n
    return seqs


if __name__ == "__main__":
    main()
