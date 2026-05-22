# FedBIG

**FedBIG** (Federated Bounded-Influence Geometric aggregation) is a robust aggregation defense for federated learning that detects and suppresses malicious client updates via sketch-space geometric analysis.

## Method Overview

FedBIG operates through the following pipeline:

1. **Centering** — Subtract the mean update to work with deviations.
2. **Random Projection (SRHT)** — Project high-dimensional updates to a low-dimensional sketch space (dimension `r`), reducing computational cost from O(d²) to O(r²).
3. **Robust Covariance Estimation** — Estimate covariance with MAD-based down-weighting of outliers, then apply Ledoit-Wolf shrinkage toward a scaled identity target.
4. **Whitening** — Compute `W = (C + λI)^{-1/2}` via eigendecomposition to decorrelate and normalize the sketch-space representation.
5. **Mahalanobis Distance** — Measure anomaly via squared norm in whitened space.
6. **Tukey Biweight** — Apply bounded-influence reweighting with a chi-squared threshold, suppressing clients with large Mahalanobis distances.
7. **EMA Smoothing** — Optionally maintain exponential moving averages of sketch-space statistics across rounds.

## Project Structure

```
FedBIG/
├── experiment_config.yaml          # Default hyperparameters
├── experiments/
│   └── run_all.sh                  # Multi-GPU experiment launcher
├── scripts/
│   └── run_experiment.py           # Experiment runner
└── src/
    ├── attacks/
    │   ├── adaptive_attack.py      # Subspace-Camouflaged Backdoor (SCB)
    │   └── enhanced_adaptive_attack.py  # Variance-Weighted Dispersal (VWD)
    └── defenses/
        ├── defense_factory.py      # Factory for instantiation
        ├── fedbig.py               # Core FedBIG implementation
        └── fedbig_ablation.py      # Component ablation variants
```

## Requirements

- Python >= 3.8
- PyTorch >= 1.12
- NumPy
- SciPy

## Usage

```python
from src.defenses import create_fedbig

defense = create_fedbig({
    'sketch_dim': 15,
    'shrinkage_alpha': 0.6,
    'lambda_reg': 0.01,
    'tukey_c_quantile': 0.75,
    'w_min': 1e-5,
    'use_ema': True,
    'reuse_projection': True,
    'seed': 42
})

aggregated, stats = defense.aggregate(client_updates, global_model_params)
```

## Ablation Variants

Use `FedBIG_ABL_<mode>` to disable individual components:

| Mode | Description |
|------|-------------|
| `full` | Complete FedBIG |
| `no_center` | Skip centering |
| `no_rank_cap` | Remove rank constraint on sketch dim |
| `no_mad_scatter` | Use naive sample covariance |
| `no_shrinkage` | Disable shrinkage (α=0) |
| `no_whitening` | Replace whitening with identity |
| `no_tukey` | Use uniform weights |
| `no_floor` | Remove minimum weight floor |

## Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `sketch_dim` | 15 | Sketch dimension r (must be < n-1) |
| `shrinkage_alpha` | 0.6 | Shrinkage toward scaled identity |
| `lambda_reg` | 0.01 | Whitening regularization |
| `tukey_c_quantile` | 0.75 | Chi-squared quantile for Tukey threshold |
| `ema_beta` | 0.9 | EMA smoothing coefficient |
| `w_min` | 1e-5 | Minimum aggregation weight |

## Running Experiments

```bash
bash experiments/run_all.sh
```

This launches all paper experiments across available GPUs with automatic job scheduling.
