# Dual-space decoupled local Mahalanobis distance for UAV anomaly detection.

## Layout

```
ResidualUAV/
├── main.py             ★ Main experiment
├── detect.py           ConditionalGRU and data loading
├── config.py           Dataset configuration
├── m_scan.py           M scan (Mean-Sequence AUC)
├── preprocess.py       Raw CSV → .npz (optional)
├── data/processed/     alfa (46 sequences) / basic (70 sequences)
├── supplement/         M-scan note, figure, and reference results
├── setup_env.sh        venv + GPU dependencies
├── run_main.sh         Run both datasets
└── requirements.txt
```

## Environment (GPU, pip + venv)

PyTorch wheels bundle the CUDA runtime; no system CUDA Toolkit is required.

```bash
./setup_env.sh
source .venv/bin/activate
```

Equivalent manual steps:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install --index-url https://download.pytorch.org/whl/cu130 "torch>=2.11.0,<2.12"  # cu126 for CUDA 12.x
pip install -r requirements.txt
```

Verify:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Scripts default to `--device cuda:0` and fall back to CPU when CUDA is unavailable.

## Reproduce the main experiment

Only the 70% training flight sessions are used for training.

```bash
./run_main.sh
# Or run individually
python main.py --dataset alfa  --device cuda:0 --train-ratio 0.7
python main.py --dataset basic --device cuda:0 --train-ratio 0.7
```

## M scan

Reports the variation of the main metric, Mean-Sequence AUC, across different values of M.

```bash
python main.py --dataset alfa --device cuda:0 --train-ratio 0.7
python m_scan.py --dataset alfa
# Reference results: supplement/alfa_m_scan.json
# Figure: supplement/m_scan.png
```

See `supplement/M-scan.md` for the M-Scan note (setup, results, and reproduction).

## Data and reproducibility

- `data/processed/*.npz` contains 10 Hz sequences (`features[T,NF]`, `labels[T]`, `config`).
  The raw data (~30 GB) is not distributed.
- `cudnn.benchmark` and the initialization/floating-point order of `MiniBatchKMeans` introduce run-to-run variation.
- All figures in the paper were hand-drawn in PowerPoint; the editable source file is `supplement/figure.pptx`.
- The headline `0.993 / 0.979` comes from the old 6·NR-dimensional features; this code uses the corrected setting.
