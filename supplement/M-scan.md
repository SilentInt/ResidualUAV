# Supplementary Note: M-scan

**Setup.** With a fixed data split and model configuration, only the KMeans cluster count $M \in \{25,50,100,200,400,800\}$ varies; all other hyperparameters and the pipeline remain unchanged. For each $M$, the local scorer is refitted and Mean-Sequence AUC is reported. The implementation caps $M$ at $N/50$, applies covariance shrinkage ($\alpha=0.001$), and falls back to the global mean and identity precision for empty clusters.

![M-scan](m_scan.png)

**Table 1.** Mean-Sequence AUC versus the number of clusters $M$.

| $M$ | ALFA | Basic |
|---:|---:|---:|
| 25 | 0.9830 | 0.8952 |
| 50 | 0.9901 | 0.9286 |
| 100 | 0.9950 | 0.9431 |
| 200 | 0.9958 | 0.9590 |
| 400 | 0.9958\* | 0.9736 |
| 800 | 0.9958\* | 0.9869 |

\* For ALFA, requested $M=400$ or $M=800$ is capped at $M_{\text{actual}}=199$ due to the minimum per-cluster sample constraint.

**Results.** Performance varies smoothly with $M$, with no cliff around $M=400$. ALFA saturates after $M \approx 100$ (0.9950–0.9958). Basic improves monotonically from 0.8952 ($M=25$) to 0.9736 ($M=400$) and 0.9869 ($M=800$). Thus $M=400$ is a trade-off between accuracy and cost: ALFA gains little from a larger $M$, whereas Basic still benefits from finer clusters at the cost of more clusters and higher fitting overhead. Covariance shrinkage and the empty-cluster fallback keep the local covariance well-defined even when clusters are small.

**Reproduction.** Configure the environment and activate `.venv` as described in the README, then run:

```bash
python main.py --dataset alfa  --device cuda:0 --train-ratio 0.7
python main.py --dataset basic --device cuda:0 --train-ratio 0.7
python m_scan.py --dataset alfa
python m_scan.py --dataset basic
```

Results are written to `m_scan.json` in the output directory of `main.py` and can be compared with the reference results in `supplement/`; each point in the figure corresponds to `M` and `meanseq` in the JSON.

The above results are a sensitivity analysis to $M$ under a fixed split (seed 42).
