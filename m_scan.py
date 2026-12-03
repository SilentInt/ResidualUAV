"""M scan over the number of clusters — 7:3 session split.

Run first:
  python main.py --dataset alfa --device cuda:0 --train-ratio 0.7

For each M, fit KMeans and local covariances on normal frames of the held-out
sessions, then evaluate Mean-Sequence AUC on those sessions.
"""
import argparse, json, os, sys
import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DATASETS
from detect import PROJECT_ROOT
from main import LocalMahaScorer, _reconstruct_fseqs

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results", "run_prune_nn_split70")
DEFAULT_M_RANGE = [25, 50, 100, 200, 400, 800]


def meanseq(scores, labels, fseqs):
    """Arithmetic mean of per-sequence AUC."""
    off, aucs = 0, []
    for s in fseqs:
        n = s["n_frames"]
        sv = scores[off:off + n][s["valid"]]
        yv = labels[off:off + n][s["valid"]]
        off += n
        if 0 < yv.sum() < len(yv):
            aucs.append(roc_auc_score(yv, sv))
    return (float(np.mean(aucs)) if aucs else float("nan")), len(aucs)


def load_split(dataset):
    """Load the 7:3 session-split results from main.py; return fit/evaluation data."""
    base = os.path.join(RESULTS_DIR, dataset)
    cache = os.path.join(base, "train_cache.npz")
    rec = os.path.join(base, "record.json")
    if not (os.path.exists(cache) and os.path.exists(rec)):
        sys.exit(f"Missing {base}/train_cache.npz or record.json; "
                 f"run main.py --dataset {dataset} --train-ratio 0.7 first")

    c = np.load(cache, allow_pickle=True)
    with open(rec) as f:
        meta = json.load(f)
    Xa, ya, va = c["Xa_p"], c["ya_p"], c["va_p"]
    zm, zs = c["zm_p"], c["zs_p"]
    H = np.asarray(c["h_all"], dtype=np.float32)
    seq_meta = {"names": c["names"], "n_frames": c["n_frames"],
                "has_fault": c["has_fault"]}
    n_tr = int(meta["split"]["train_frames"])
    n_train_seq = len(meta["split"]["train_seqs"])
    test_fseqs = _reconstruct_fseqs(Xa, ya, va, seq_meta)[n_train_seq:]

    xte, yte, vte = Xa[n_tr:], ya[n_tr:], va[n_tr:]
    valid = np.where(vte)[0]
    Xq = ((xte[valid] - zm) / zs).astype(np.float32)
    Hq = H[int(va[:n_tr].sum()):int(va.sum())]
    normal = yte[valid] == 0
    return {"Hf": Hq[normal], "Xf": Xq[normal], "Hq": Hq, "Xq": Xq,
            "valid": valid, "y": yte, "fseqs": test_fseqs}


def scan_one_dataset(dataset, M_range):
    d = load_split(dataset)
    print(f"\n== {dataset.upper()} | fitting normal frames={len(d['Hf']):,}")
    print(f"{'M':>4}{'M_act':>6}{'MeanSeq':>10}")
    rows = []
    for M in M_range:
        scorer = LocalMahaScorer(M=M)
        scorer.fit(d["Hf"], d["Xf"])
        scores = np.zeros(len(d["y"]), dtype=np.float32)
        scores[d["valid"]] = scorer.score(d["Hq"], d["Xq"])
        ms, _ = meanseq(scores, d["y"], d["fseqs"])
        rows.append({"M": M, "M_actual": int(scorer._M), "meanseq": round(ms, 4)})
        print(f"{M:4d}{scorer._M:6d}{ms:10.4f}")

    out = os.path.join(RESULTS_DIR, dataset, "m_scan.json")
    with open(out, "w") as f:
        json.dump({"dataset": dataset,
                   "protocol": "7:3 session split",
                   "m_scan": rows}, f, indent=2, ensure_ascii=False)
    print(f"  saved: {out}")
    return rows


def main():
    p = argparse.ArgumentParser(description="M scan (Mean-Sequence AUC)")
    p.add_argument("--dataset", required=True, choices=["alfa", "basic"])
    p.add_argument("--M-range", type=int, nargs="+", default=DEFAULT_M_RANGE)
    a = p.parse_args()
    scan_one_dataset(a.dataset, a.M_range)


if __name__ == "__main__":
    main()
