"""UAV time-series anomaly detection — ConditionalGRU + window statistics + Mahalanobis distance.

Load preprocessed .npz sequences, train ConditionalGRU, extract residual window features, and score with Mahalanobis distance.

Usage:
  python detect.py --dataset basic --device cuda:0
  python detect.py --dataset alfa --device cuda:0
  python detect.py --dataset basic --device cuda:0 --max-seqs 14
"""

import argparse, os, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    precision_score, recall_score, confusion_matrix,
)

from config import DATASETS, DatasetConfig

# ─── Project paths ──────────────────────────────────────────────

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_PROCESSED = os.path.join(PROJECT_ROOT, "data", "processed")


# ═══════════════════════════════════════════════════════════════
# Data loading
# ═══════════════════════════════════════════════════════════════

def load_data(cfg: DatasetConfig, max_seqs=None):
    """Load preprocessed .npz sequences and validate configuration metadata."""
    data_dir = os.path.join(DATA_PROCESSED, cfg.name)
    if not os.path.isdir(data_dir):
        print(f"ERROR: preprocessed data directory does not exist: {data_dir}")
        print(f"Run first: python preprocess.py "
              f"--dataset {cfg.name}")
        sys.exit(1)

    names = sorted(os.listdir(data_dir))
    if max_seqs:
        names = names[:max_seqs]

    seqs = []
    for fn in names:
        if not fn.endswith(".npz"):
            continue
        d = np.load(os.path.join(data_dir, fn), allow_pickle=True)

        # Validate metadata consistency
        saved_cfg = d.get("config")
        if saved_cfg is not None:
            saved = saved_cfg.item()
            if (saved["NR"] != cfg.NR or saved["NC"] != cfg.NC or
                saved["NF"] != cfg.NF):
                print(f"WARNING: {fn} configuration mismatch (preprocessed NR={saved['NR']} "
                      f"vs current NR={cfg.NR}); rerun preprocess.py")

        seqs.append({
            "name": fn.replace(".npz", ""),
            "features": d["features"].astype(np.float32),
            "labels": d["labels"].astype(np.int32),
            "n_frames": len(d["labels"]),
            "has_fault": d["labels"].sum() > 0,
        })

    if not seqs:
        print(f"ERROR: no .npz files in {data_dir}/")
        sys.exit(1)

    return seqs


# ═══════════════════════════════════════════════════════════════
# ConditionalGRU: causal predictor
# ═══════════════════════════════════════════════════════════════

class ConditionalGRU(nn.Module):
    """predict(response_t | history_{H}, command_t)"""

    def __init__(self, NF, NR, NC, hidden=128):
        super().__init__()
        self.gru = nn.GRU(NF, hidden, 2, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden + NC, hidden),
            nn.ReLU(),
            nn.Linear(hidden, NR),
        )

    def forward(self, x_hist, x_cmd):
        out, _ = self.gru(x_hist)
        return self.head(torch.cat([out[:, -1, :], x_cmd], 1))


def train_conditional_gru(sequences, cfg, epochs=100, lr=1e-3,
                           device="cpu", max_samples=200000, scalers=None):
    model = ConditionalGRU(cfg.NF, cfg.NR, cfg.NC, hidden=cfg.hidden).to(device)

    all_Xh, all_Yr, all_Yc = [], [], []
    total_available = sum(
        max(0, (s["labels"] == 0).sum() - cfg.hist_len) for s in sequences)
    sample_ratio = min(1.0, max_samples / max(total_available, 1))
    rng = np.random.RandomState(42)

    for s in sequences:
        f, lbs = s["features"], s["labels"]
        ni = np.where(lbs == 0)[0]
        for i in range(cfg.hist_len, len(ni)):
            if rng.random() > sample_ratio: continue
            idx = ni[i]
            if np.all(lbs[idx - cfg.hist_len:idx] == 0):
                all_Xh.append(f[idx - cfg.hist_len:idx])
                all_Yr.append(f[idx, :cfg.NR])
                all_Yc.append(f[idx, cfg.NR:cfg.NR+cfg.NC])

    n_train = len(all_Xh)
    X = np.array(all_Xh, dtype=np.float32)
    Y = np.array(all_Yr, dtype=np.float32)
    C = np.array(all_Yc, dtype=np.float32)
    if scalers is not None:
        X = (X - scalers["xm"]) / scalers["xs"]
        Y = (Y - scalers["ym"]) / scalers["ys"]
        C = (C - scalers["cm"]) / scalers["cs"]

    loader = DataLoader(
        TensorDataset(
            torch.tensor(X, dtype=torch.float32, device=device),
            torch.tensor(Y, dtype=torch.float32, device=device),
            torch.tensor(C, dtype=torch.float32, device=device),
        ), batch_size=2048, shuffle=True)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=30, gamma=0.5)

    for ep in range(epochs):
        total = 0.0
        for Xb, Yrb, Ycb in loader:
            loss = F.mse_loss(model(Xb, Ycb), Yrb)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * Xb.size(0)
        scheduler.step()
        if (ep + 1) % 25 == 0 or ep == 0:
            print(f"  [GRU] ep {ep+1}/{epochs} loss={total/n_train:.4f}")

    print(f"  Training samples: {n_train:,} (sampling ratio {sample_ratio:.1%})")
    return model


# ═══════════════════════════════════════════════════════════════
# Feature extraction: residual → z-score → multi-scale window statistics
# ═══════════════════════════════════════════════════════════════

def _window_stats(err_norm, W, feat_dim):
    n = len(err_norm)
    out = np.zeros((n, feat_dim * 2), dtype=np.float32)
    if n <= W: return out
    from numpy.lib.stride_tricks import sliding_window_view
    w = sliding_window_view(err_norm, W, axis=0)
    out[W:, :feat_dim] = w[:n - W].mean(axis=2)
    out[W:, feat_dim:feat_dim * 2] = w[:n - W].std(axis=2)
    return out


def compute_features(sequences, model, cfg, device="cpu"):
    model.eval()

    # Phase 1: normal-frame residuals → normalization statistics
    normal_errors = []
    for s in sequences:
        f, lbs = s["features"], s["labels"]
        n = len(f)
        if n <= cfg.hist_len: continue
        idx = [i for i in range(cfg.hist_len, n)
               if lbs[i] == 0 and np.all(lbs[i - cfg.hist_len:i] == 0)]
        for start in range(0, len(idx), 2048):
            ci = idx[start:start + 2048]
            Xh = torch.tensor(np.stack([f[i - cfg.hist_len:i] for i in ci]),
                              dtype=torch.float32, device=device)
            Xc = torch.tensor(np.stack([f[i, cfg.NR:cfg.NR+cfg.NC] for i in ci]),
                              dtype=torch.float32, device=device)
            Yt = torch.tensor(np.stack([f[i, :cfg.NR] for i in ci]),
                              dtype=torch.float32, device=device)
            with torch.no_grad(): pred = model(Xh, Xc)
            normal_errors.append(((Yt - pred).detach() ** 2).cpu().numpy())

    normal_errors = np.vstack(normal_errors)
    mu = np.mean(normal_errors, 0, keepdims=True)
    sd = np.std(normal_errors, 0, keepdims=True) + 1e-8

    # Phase 2: all-frame residuals + window statistics
    results = []
    for si, s in enumerate(sequences):
        f, lbs = s["features"], s["labels"]
        n = len(f)
        err = np.zeros((n, cfg.NR), dtype=np.float32)
        vd = np.zeros(n, dtype=bool)

        if n > cfg.hist_len:
            idx = list(range(cfg.hist_len, n))
            for start in range(0, len(idx), 2048):
                ci = idx[start:start + 2048]
                Xh = torch.tensor(np.stack([f[i - cfg.hist_len:i] for i in ci]),
                                  dtype=torch.float32, device=device)
                Xc = torch.tensor(np.stack([f[i, cfg.NR:cfg.NR+cfg.NC] for i in ci]),
                                  dtype=torch.float32, device=device)
                Yt = np.stack([f[i, :cfg.NR] for i in ci])
                with torch.no_grad(): pred = model(Xh, Xc).cpu().numpy()
                for j, i in enumerate(ci):
                    err[i] = (Yt[j] - pred[j]) ** 2; vd[i] = True

        en = (err - mu) / sd
        en[:cfg.hist_len] = 0
        ws_parts = [_window_stats(en, W, cfg.NR) for W in cfg.win_sizes]
        results.append({
            "name": s["name"], "features": np.hstack(ws_parts).astype(np.float32),
            "labels": lbs, "n_frames": n,
            "has_fault": s["has_fault"], "valid": vd,
        })
        if (si + 1) % 10 == 0:
            print(f"  Features: {si+1}/{len(sequences)} done")
    return results


# ═══════════════════════════════════════════════════════════════
# Mahalanobis distance: fit + score
# ═══════════════════════════════════════════════════════════════

def fit_mahalanobis(X_normal, shrinkage=0.01):
    mu = X_normal.mean(0, keepdims=True)
    cov = np.cov(X_normal, rowvar=False)
    t = cov.trace() / len(cov)
    cov_shrunk = (1 - shrinkage) * cov + shrinkage * np.eye(len(cov)) * t
    prec = np.linalg.inv(cov_shrunk + np.eye(len(cov)) * 1e-6)
    return mu.astype(np.float32), prec.astype(np.float32)


def score_mahalanobis(X, mu, prec):
    diff = X - mu
    return (diff @ prec * diff).sum(1).astype(np.float32)


# ═══════════════════════════════════════════════════════════════
# Evaluation
# ═══════════════════════════════════════════════════════════════

def evaluate(scores, y_all, valid_all, seqs, title=""):
    yv, sv = y_all[valid_all], scores[valid_all]
    if len(np.unique(yv)) < 2:
        return 0.0

    auc = roc_auc_score(yv, sv)
    ap = average_precision_score(yv, sv)

    th = np.percentile(scores[(y_all == 0) & valid_all], 95)
    preds = (scores > th).astype(int); pv = preds[valid_all]
    prec = precision_score(yv, pv, zero_division=0)
    rec = recall_score(yv, pv, zero_division=0)
    f1 = f1_score(yv, pv, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(yv, pv).ravel()

    if title: print(f"  [{title}]")
    print(f"  AUC={auc:.4f}  AP={ap:.4f}  Prec={prec:.4f}  Rec={rec:.4f}  F1={f1:.4f}")
    print(f"  TN={tn:,}  FP={fp:,}  FN={fn:,}  TP={tp:,}  "
          f"FPR={fp/(fp+tn)*100:.2f}%  TPR={tp/(tp+fn)*100:.2f}%")

    off = 0; sa = []
    for s in seqs:
        n = s["n_frames"]; svv = scores[off:off+n][s["valid"]]
        yvv = s["labels"][s["valid"]]; off += n
        if yvv.sum() > 0 and yvv.sum() < len(yvv):
            sa.append(roc_auc_score(yvv, svv))
    mseq = np.mean(sa) if sa else float("nan")
    print(f"  MeanSeq={mseq:.3f}")
    return mseq


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(
        description="UAV time-series anomaly detection: ConditionalGRU + window statistics + Mahalanobis distance")
    p.add_argument("--dataset", required=True, choices=["alfa", "basic"])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-train-samples", type=int, default=200000)
    p.add_argument("--max-seqs", type=int, default=0)
    a = p.parse_args()

    cfg = DATASETS[a.dataset]
    device = a.device if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True

    print("=" * 60)
    print(f"{a.dataset.upper()} anomaly detection")
    print(f"  ConditionalGRU({cfg.NF}D→{cfg.hidden}→{cfg.NR}D, "
          f"hist={cfg.hist_len}={cfg.hist_sec}s@{cfg.target_hz}Hz)")
    print(f"  → window statistics W=({cfg.win_sizes[0]}, {cfg.win_sizes[1]}) "
          f"→ {cfg.feature_dim}D → Mahalanobis")
    print("=" * 60)

    # [0] Load
    print("\n[0] Loading preprocessed data...")
    t0 = time.time()
    max_s = a.max_seqs if a.max_seqs > 0 else None
    seqs = load_data(cfg, max_seqs=max_s)
    n_fault = int(sum(s["labels"].sum() for s in seqs))
    n_total = sum(s["n_frames"] for s in seqs)
    print(f"  {len(seqs)} sequences, {n_total:,} frames, "
          f"{n_fault:,} faults ({n_fault/n_total:.1%}), "
          f"loaded in {time.time()-t0:.1f}s")

    # [1] Train
    print(f"\n[1/3] Training ConditionalGRU ({cfg.NF}D→{cfg.NR}D)...")
    t1 = time.time()
    model = train_conditional_gru(
        seqs, cfg, epochs=100, device=device,
        max_samples=a.max_train_samples)
    print(f"  elapsed {time.time()-t1:.0f}s")

    # [2] Features
    print(f"\n[2/3] Extracting features (→ {cfg.feature_dim}D)...")
    t2 = time.time()
    fseqs = compute_features(seqs, model, cfg, device=device)
    fdim = fseqs[0]["features"].shape[1]
    print(f"  feature dimension: {fdim} (expected {cfg.feature_dim}), "
          f"elapsed {time.time()-t2:.0f}s")

    # [3] Mahalanobis
    print(f"\n[3/3] Mahalanobis detection...")
    X_n = np.vstack([s["features"][(s["labels"] == 0) & s["valid"]]
                     for s in fseqs]).astype(np.float32)
    X_a = np.vstack([s["features"] for s in fseqs]).astype(np.float32)
    y_a = np.concatenate([s["labels"] for s in fseqs])
    va = np.concatenate([s["valid"] for s in fseqs])
    zm, zs = X_n.mean(0, keepdims=True), X_n.std(0, keepdims=True) + 1e-8
    X_nz, X_az = (X_n - zm) / zs, (X_a - zm) / zs

    mu, prec = fit_mahalanobis(X_nz)
    scores = score_mahalanobis(X_az, mu, prec)
    evaluate(scores, y_a, va, fseqs, "Mahalanobis")

    # Per-fault-type summary
    fault_types = {
        "RC Failure": [], "GPS Failure": [], "Accelerometer Failure": [],
        "Gyro Failure": [], "Compass Failure": [], "Barometer Failure": [],
        "engine": [], "elevator": [], "aileron": [], "rudder": [],
    }
    off = 0
    for s in fseqs:
        n = s["n_frames"]; svv = scores[off:off+n][s["valid"]]
        yvv = s["labels"][s["valid"]]; off += n
        if yvv.sum() <= 0 or yvv.sum() >= len(yvv): continue
        auc = roc_auc_score(yvv, svv)
        matched = False
        for ft in fault_types:
            if ft.lower() in s["name"].lower():
                fault_types[ft].append(auc); matched = True; break
        if not matched:
            fault_types.setdefault("other", []).append(auc)

    populated = {k: v for k, v in fault_types.items() if v}
    if populated:
        print(f"\n{'='*50}\n  By fault type\n{'='*50}")
        for ft, aucs in sorted(populated.items()):
            print(f"  {ft:<25}: {len(aucs):>2} seq  "
                  f"[{min(aucs):.3f} ... {max(aucs):.3f}]  "
                  f"mean={np.mean(aucs):.3f}")

    all_fault = [a for aucs in populated.values() for a in aucs]
    if all_fault:
        print(f"\n  Total: {len(all_fault)} seq  MeanSeq AUC = "
              f"{np.mean(all_fault):.3f}")
    print("Done.")


if __name__ == "__main__":
    main()
