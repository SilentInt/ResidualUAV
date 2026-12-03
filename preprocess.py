"""Dataset preprocessing: raw CSV → 10 Hz uniform sampling → .npz

Convert multi-sensor CSVs in the raw data directory into aligned 10 Hz time-series features.
Each sequence produces one .npz with features / labels / config arrays.
config.py keeps preprocess and detect parameters consistent.

Usage:
  python preprocess.py --dataset alfa
  python preprocess.py --dataset basic
  python preprocess.py --dataset basic --data-dir /custom/raw/path
"""

import argparse, os, time
import numpy as np
import pandas as pd

from config import DATASETS

# ─── Project paths ──────────────────────────────────────────────

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_RAW = os.path.join(PROJECT_ROOT, "data", "raw")
DATA_PROCESSED = os.path.join(PROJECT_ROOT, "data", "processed")


# ═══════════════════════════════════════════════════════════════
# General utilities
# ═══════════════════════════════════════════════════════════════

def _yaw_diff(des, actual):
    d = np.asarray(des, dtype=np.float64) - np.asarray(actual, dtype=np.float64)
    return (d + 180.0) % 360.0 - 180.0


def _resample(ts_src, vals_src, t_grid):
    """Linearly interpolate onto the target grid."""
    if len(ts_src) < 2:
        return np.full(len(t_grid), vals_src[0] if len(ts_src) else 0, dtype=np.float32)
    return np.interp(t_grid, ts_src, vals_src).astype(np.float32)


def _load_csv_numeric(path):
    """Read a ROS CSV, automatically skipping non-numeric columns."""
    df = pd.read_csv(path, nrows=1)
    num_cols = [c for c in df.columns if _is_numeric(df[c].iloc[0])]
    return pd.read_csv(path, usecols=num_cols)


def _is_numeric(v):
    try: float(v); return True
    except (ValueError, TypeError): return False


# ═══════════════════════════════════════════════════════════════
# ALFA preprocessing (fixed-wing, separate topic CSVs)
# ═══════════════════════════════════════════════════════════════

# ALFA raw data consists of multiple independent ROS topic CSVs that must be read and aligned separately

ALFA_RESP_RAW = [
    "field.angular_velocity.x", "field.angular_velocity.y",
    "field.angular_velocity.z", "field.linear_acceleration.x",
    "field.linear_acceleration.y", "field.linear_acceleration.z",
]
ALFA_CMD_MEAS_SOURCES = [
    ("nav_info-roll",     "field.commanded", "field.measured"),
    ("nav_info-pitch",    "field.commanded", "field.measured"),
    ("nav_info-yaw",      "field.commanded", "field.measured"),
    ("nav_info-airspeed", "field.commanded", "field.measured"),
]
ALFA_RESP_RAW_EXTRA = ["field.alt_error", "field.aspd_error", "field.xtrack_error"]
ALFA_CMD_RAW = [
    "field.channels1", "field.channels2", "field.channels3",
    "field.channels4", "field.channels5",
]
ALFA_RESP_RAW_EXTRA2 = ["field.throttle", "field.altitude", "field.climb"]


def preprocess_alfa(seq_dir, cfg):
    """Preprocess a single ALFA sequence."""
    files = os.listdir(seq_dir)

    # IMU — time base
    imu_f = [f for f in files if "imu-data_raw" in f]
    if not imu_f: return None, None
    imu = _load_csv_numeric(os.path.join(seq_dir, imu_f[0]))
    imu_ts = imu["%time"].values.astype(np.float64) / 1e9

    dt = 1.0 / cfg.target_hz
    n_new = max(int((imu_ts[-1] - imu_ts[0]) / dt) + 1, 100)
    t_grid = np.linspace(imu_ts[0], imu_ts[-1], n_new)

    feats = {}

    # IMU 6 channels
    imu_vals = imu[ALFA_RESP_RAW].values.astype(np.float32)
    for j in range(len(ALFA_RESP_RAW)):
        feats[("resp", j)] = _resample(imu_ts, imu_vals[:, j], t_grid)

    # Nav info cmd-meas 4 channels
    for j, (topic, cc, mc) in enumerate(ALFA_CMD_MEAS_SOURCES):
        nav_f = [f for f in files if topic in f]
        if nav_f:
            nav = _load_csv_numeric(os.path.join(seq_dir, nav_f[0]))
            nav_ts = nav["%time"].values.astype(np.float64) / 1e9
            feats[("cmd_meas", j)] = (
                _resample(nav_ts, nav[cc].values.astype(np.float32), t_grid) -
                _resample(nav_ts, nav[mc].values.astype(np.float32), t_grid)
            )
        else:
            feats[("cmd_meas", j)] = np.zeros(n_new, dtype=np.float32)

    # Nav errors 3 channels
    err_f = [f for f in files if "nav_info-errors" in f]
    if err_f:
        err = _load_csv_numeric(os.path.join(seq_dir, err_f[0]))
        err_ts = err["%time"].values.astype(np.float64) / 1e9
        err_vals = err[ALFA_RESP_RAW_EXTRA].values.astype(np.float32)
        for j in range(len(ALFA_RESP_RAW_EXTRA)):
            feats[("resp", 6 + j)] = _resample(err_ts, err_vals[:, j], t_grid)

    # RC-out 5 channels (command)
    rc_f = [f for f in files if "rc-out" in f]
    if rc_f:
        rc = _load_csv_numeric(os.path.join(seq_dir, rc_f[0]))
        rc_ts = rc["%time"].values.astype(np.float64) / 1e9
        rc_vals = rc[ALFA_CMD_RAW].values.astype(np.float32)
        for j in range(len(ALFA_CMD_RAW)):
            feats[("cmd", j)] = _resample(rc_ts, rc_vals[:, j], t_grid)
    else:
        for j in range(len(ALFA_CMD_RAW)):
            feats[("cmd", j)] = np.zeros(n_new, dtype=np.float32)

    # VFR HUD 3 channels
    vfr_f = [f for f in files if "vfr_hud" in f]
    if vfr_f:
        vfr = _load_csv_numeric(os.path.join(seq_dir, vfr_f[0]))
        vfr_ts = vfr["%time"].values.astype(np.float64) / 1e9
        vfr_vals = vfr[ALFA_RESP_RAW_EXTRA2].values.astype(np.float32)
        for j in range(len(ALFA_RESP_RAW_EXTRA2)):
            feats[("resp", 9 + j)] = _resample(vfr_ts, vfr_vals[:, j], t_grid)

    # Fault labels (failure_status CSV)
    labels = np.zeros(n_new, dtype=np.int32)
    failure_files = [f for f in files if "failure_status" in f]
    for ff in failure_files:
        fs = _load_csv_numeric(os.path.join(seq_dir, ff))
        fs_ts = fs["%time"].values.astype(np.float64) / 1e9
        intervals = []
        if len(fs_ts) > 0:
            s = p = fs_ts[0]
            for t in fs_ts[1:]:
                if t - p > 1.0: intervals.append((s, p)); s = t
                p = t
            intervals.append((s, p))
        for s, e in intervals:
            labels[(t_grid >= s) & (t_grid <= e)] = 1

    # Assemble: RESP(6) + CMD_MEAS(4) + RESP_EXTRA(3) + CMD(5) + EXTRA(3) = 21D
    # indices 18-20: vfr_hud (extra input, NOT predicted)
    features = np.zeros((n_new, cfg.NF), dtype=np.float32)
    # RESP_RAW (6) at 0-5
    for j in range(len(ALFA_RESP_RAW)):
        features[:, j] = feats.get(("resp", j), np.zeros(n_new))
    # CMD_MEAS (4) at 6-9
    for j in range(len(ALFA_CMD_MEAS_SOURCES)):
        features[:, 6 + j] = feats.get(("cmd_meas", j), np.zeros(n_new))
    # RESP_EXTRA (3) at 10-12
    for j in range(len(ALFA_RESP_RAW_EXTRA)):
        features[:, 10 + j] = feats.get(("resp", 6 + j), np.zeros(n_new))
    # CMD (5) at 13-17
    for j in range(len(ALFA_CMD_RAW)):
        features[:, 13 + j] = feats.get(("cmd", j), np.zeros(n_new))
    # EXTRA (3) vfr_hud at 18-20
    for j in range(len(ALFA_RESP_RAW_EXTRA2)):
        features[:, 18 + j] = feats.get(("resp", 9 + j), np.zeros(n_new))

    return features.astype(np.float32), labels.astype(np.int32)


# ═══════════════════════════════════════════════════════════════
# Basic preprocessing (quadrotor, single main CSV)
# ═══════════════════════════════════════════════════════════════

# Each Basic sequence is a single merged CSV; deduplicate timestamps before extraction

BASIC_RESP_RAW = [
    "IMU_GyrX","IMU_GyrY","IMU_GyrZ","IMU_AccX","IMU_AccY","IMU_AccZ",
    "ATT_Roll","ATT_Pitch","ATT_Yaw","RATE_R","RATE_P","RATE_Y","RATE_A",
    "XKF1_VN","XKF1_VE","XKF1_VD","BARO_Alt","VIBE_VibeZ","XKF4_SV",
    "GPS_Alt","GPS_Spd","GPS_VZ","MAG_MagX","MAG_MagY","MAG_MagZ",
    "XKF3_IVN","XKF3_IVE","XKF3_IVD","XKF3_IPN","XKF3_IPE","XKF3_IPD",
    "XKF3_IMX","XKF4_SM",
]
BASIC_CMD_RAW = [
    "ATT_DesRoll","ATT_DesPitch","ATT_DesYaw",
    "RATE_RDes","RATE_PDes","RATE_YDes","RATE_ADes",
]
BASIC_CMD_MEAS_PAIRS = [
    ("ATT_DesRoll","ATT_Roll"),("ATT_DesPitch","ATT_Pitch"),
    ("ATT_DesYaw","ATT_Yaw"),
    ("RATE_RDes","RATE_R"),("RATE_PDes","RATE_P"),
    ("RATE_YDes","RATE_Y"),("RATE_ADes","RATE_A"),
]


def preprocess_basic(seq_dir, cfg):
    """Preprocess a single Basic sequence."""
    sn = os.path.basename(seq_dir)
    main_csv = os.path.join(seq_dir, f"{sn}.csv")
    if not os.path.exists(main_csv):
        return None, None

    usecols = ["Time"] + BASIC_RESP_RAW + BASIC_CMD_RAW + ["Status"]
    df = pd.read_csv(main_csv, usecols=usecols)
    df = df.groupby("Time", as_index=False, sort=True).last()
    if len(df) < 100:
        return None, None

    ts = df["Time"].values.astype(np.float64)
    n = len(df)
    data = np.zeros((n, cfg.NF), dtype=np.float32)

    for j, col in enumerate(BASIC_RESP_RAW):
        if col in df.columns:
            data[:, j] = df[col].fillna(0).values.astype(np.float32)

    for j, col in enumerate(BASIC_CMD_RAW):
        if col in df.columns:
            data[:, cfg.NR + j] = df[col].fillna(0).values.astype(np.float32)

    for j, (cc, rc) in enumerate(BASIC_CMD_MEAS_PAIRS):
        cv = df[cc].fillna(0).values.astype(np.float32) if cc in df.columns else np.zeros(n)
        rv = df[rc].fillna(0).values.astype(np.float32) if rc in df.columns else np.zeros(n)
        data[:, len(BASIC_RESP_RAW) + j] = (
            _yaw_diff(cv, rv) if "Yaw" in cc else cv - rv
        )

    # Yaw unwrap
    yaw_a = BASIC_RESP_RAW.index("ATT_Yaw")
    yaw_d = cfg.NR + BASIC_CMD_RAW.index("ATT_DesYaw")
    data[:, yaw_a] = np.unwrap(data[:, yaw_a], period=360.0)
    data[:, yaw_d] = np.unwrap(data[:, yaw_d], period=360.0)

    # 10 Hz uniform sampling
    t0, t_end = ts[0], ts[-1]
    dt = 1.0 / cfg.target_hz * 1e6
    n_new = max(int((t_end - t0) / dt) + 1, 100)
    t_grid = np.linspace(t0, t_end, n_new)
    features = np.zeros((n_new, cfg.NF), dtype=np.float32)
    for d in range(cfg.NF):
        features[:, d] = np.interp(t_grid, ts, data[:, d])

    # Labels: nearest neighbor
    label_vals = (df["Status"].fillna(0).values > 0).astype(np.int32)
    labels = np.zeros(n_new, dtype=np.int32)
    for i, tn in enumerate(t_grid):
        j = np.searchsorted(ts, tn)
        if j >= len(label_vals): j = len(label_vals) - 1
        elif j > 0 and tn - ts[j - 1] < ts[j] - tn: j -= 1
        labels[i] = label_vals[j]

    return np.nan_to_num(features, nan=0., posinf=0., neginf=0.).astype(np.float32), labels.astype(np.int32)


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

PREPROCESS_FN = {"alfa": preprocess_alfa, "basic": preprocess_basic}

def main():
    p = argparse.ArgumentParser(
        description="Preprocess raw flight data → aligned 10 Hz .npz sequences")
    p.add_argument("--dataset", required=True, choices=["alfa", "basic"])
    p.add_argument("--data-dir", default=None,
                   help="Raw data directory (default: data/raw/{dataset})")
    p.add_argument("--max-seqs", type=int, default=0)
    a = p.parse_args()

    cfg = DATASETS[a.dataset]

    raw_dir = a.data_dir if a.data_dir else os.path.join(DATA_RAW, a.dataset)
    out_dir = os.path.join(DATA_PROCESSED, a.dataset)
    preprocess_fn = PREPROCESS_FN[a.dataset]

    if not os.path.isdir(raw_dir):
        print(f"ERROR: raw data directory does not exist: {raw_dir}")
        print(f"Place {a.dataset.upper()} data under {os.path.join(DATA_RAW, a.dataset)}/")
        print(f"or pass --data-dir")
        return

    os.makedirs(out_dir, exist_ok=True)

    names = sorted(os.listdir(raw_dir))
    names = [n for n in names if os.path.isdir(os.path.join(raw_dir, n))]
    if a.max_seqs > 0:
        names = names[:a.max_seqs]
    if not names:
        print(f"ERROR: no sequence directories under {raw_dir}/")
        return

    cfg_dict = cfg.to_dict()
    total_frames, total_fault = 0, 0
    t0 = time.time()

    print(f"Dataset: {a.dataset.upper()}")
    print(f"Config: NR={cfg.NR} NC={cfg.NC} NF={cfg.NF} "
          f"target_hz={cfg.target_hz} hist_sec={cfg.hist_sec}")
    print(f"Raw data: {raw_dir}/")
    print(f"Output directory: {out_dir}/\n")

    for i, sn in enumerate(names):
        out_path = os.path.join(out_dir, f"{sn}.npz")
        print(f"[{i+1}/{len(names)}] {sn[:55]}...", end=" ", flush=True)
        t_seq = time.time()
        features, labels = preprocess_fn(os.path.join(raw_dir, sn), cfg)
        if features is None:
            print("SKIP"); continue
        np.savez_compressed(
            out_path, features=features, labels=labels, config=cfg_dict)
        nf, nfl = len(features), int(labels.sum())
        total_frames += nf; total_fault += nfl
        print(f"{nf} fr, {nfl} fault ({nfl/max(nf,1)*100:.1f}%), "
              f"{os.path.getsize(out_path)/1024:.0f}KB [{time.time()-t_seq:.1f}s]")

    print(f"\nDone: {len(names)} sequences, {total_frames:,} frames ({total_fault/total_frames:.1%} faults)")
    print(f"Elapsed: {time.time()-t0:.0f}s")
    print(f"Output: {out_dir}/")


if __name__ == "__main__":
    main()
