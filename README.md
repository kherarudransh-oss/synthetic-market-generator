# Synthetic Market Generator: TimeGAN on BTC/USDT Minute-Level Data

A Time-series Generative Adversarial Network (TimeGAN) trained on 1.05 million minutes of Bitcoin market data from Binance, generating statistically validated synthetic financial time series. Includes a 2x2 ablation study crossing adversarial loss type (BCE vs. Wasserstein-GP) with a proposed quantile-weighted moment matching loss, identifying a novel fidelity-utility trade-off in heavy-tailed financial data. Built in PyTorch with rigorous quantitative validation and cross-asset generalization on ETH/USDT.

## Key Results

### Baseline TimeGAN

| Metric | Value |
|--------|-------|
| Predictive Utility Score | 0.981 (synthetic data retains 98.1% of real data's predictive value) |
| Training Data | 1,051,140 minutes of BTC/USDT (Mar 2024 to Feb 2026) |
| Synthetic Output | 10,000 sequences x 24 timesteps = 240,000 simulated minutes |
| GAN Convergence | Nash equilibrium achieved (D-Accuracy ~50% for 90+ epochs) |

### Ablation Study: The Fidelity-Utility Trade-off

| Variant | Avg Std Ratio | Mean KS | Utility | Key Finding |
|---------|:---:|:---:|:---:|---|
| Baseline (BCE-MV) | 0.17 | 0.45 | 0.989 | Strong utility, severe variance compression |
| Exp1: Quantile-Weighted (BCE-QW) | 0.86 | 0.15 | 0.731 | 5x fidelity improvement, utility drops |
| Exp2: WGAN-GP (WGP-MV) | 0.17 | 0.39 | 0.998 | Best utility, no fidelity gain |
| Exp3: Combined (WGP-QW) | 0.59 | 0.37 | 0.248 | Both modifications interfere, utility collapses |
| GARCH(1,1) Baseline | 0.83* | 0.69* | N/A | Best kurtosis (39.85 vs. real 86.00) |

The quantile-weighted loss dramatically improves distributional fidelity (KS reduction of 60 to 81%, std ratios from 0.17 to 0.86) but significantly degrades predictive utility. This trade-off is not resolved by combining modifications, revealing a fundamental tension in the GAN training landscape for heavy-tailed data.

## Architecture

This project implements the TimeGAN framework (Yoon, Jarrett & van der Schaar, 2019) with five cooperating GRU-based networks:

```
Z (noise) → Generator → Supervisor → Recovery → X_synthetic
                              ↕
X_real   → Embedder  →   Latent Space   ← Discriminator
```

| Network | Role | Parameters |
|---------|------|-----------|
| Embedder | Maps features → latent space | 10,032 |
| Recovery | Reconstructs features from latent space | 10,925 |
| Generator | Maps random noise → latent space | 10,032 |
| Supervisor | Enforces temporal dynamics in latent space | 11,400 |
| Discriminator | Classifies real vs synthetic latent sequences | 10,825 |
| **Total** | | **53,214** |

All networks use 3-layer GRUs with hidden dimension 24.

## Data Pipeline

**Source:** Binance BTC/USDT 1-minute OHLCV klines (24 monthly CSV exports)

**Features engineered (5 stationary representations):**
- **Log Returns:** ln(P_t / P_{t-1}), the standard stationary transformation
- **Volume:** raw trading volume per minute
- **Realized Volatility (15-min):** rolling standard deviation capturing short-horizon microstructure
- **Realized Volatility (60-min):** rolling standard deviation capturing regime-level volatility shifts
- **Momentum Ratio:** SMA_15 / SMA_60 minus 1, capturing local trend regimes

Raw prices are deliberately excluded as inputs (non-stationary / unit root).

**Sequence Construction:** Stride-based windowing (stride=12, 50% overlap) produces 87,593 non-redundant 24-minute training sequences, eliminating the autocorrelation bias of sliding-by-1 approaches.

## Training

Three-phase training protocol on Apple M3 MPS:

| Phase | Objective | Epochs | Time | Final Loss |
|-------|-----------|--------|------|------------|
| 1. Autoencoder | Reconstruction | 50 | 38 min | 1.05e-4 |
| 2. Supervisor | Temporal dynamics | 50 | 24 min | 1.00e-4 |
| 3. Adversarial | Joint: L_adv + 10 L_sup + 10 L_moment | 100 | 6.75 hrs | G: 0.695, D: 1.384 |

**Phase 3 stabilization:** Gradient clipping (max_norm=1.0), 2:1 Generator-to-Discriminator update ratio, cosine annealing LR schedule (1e-3 to 1e-5).

## Proposed Modification: Quantile-Weighted Moment Matching

The baseline moment matching loss computes MSE between the mean and variance of real and synthetic batches. We replace this with a quantile-weighted distributional matching loss across nine quantile levels (1st through 99th percentile), with elevated weights on tail quantiles (5x on 1st/99th, 3x on 5th/95th). This provides explicit gradient signal for tail reproduction, which standard mean-variance matching ignores.

## Cross-Asset Validation (ETH/USDT)

The quantile-weighted modification generalizes to ETH/USDT data over the same period, confirming that the fidelity-utility trade-off is asset-general rather than BTC-specific.

## Honest Assessment and Limitations

**What the approach captures well:** Central tendency across all features, enough latent structure for 98.1% predictive utility, qualitative stylized facts (fat tails, volatility clustering, volatility term structure), stable adversarial training at Nash equilibrium.

**Where it falls short:** Variance compression in the baseline (8 to 25% of real standard deviations), tail underrepresentation (real kurtosis 86, best synthetic 5.58), correlation structure distortion, and the inability to simultaneously maximize fidelity and utility.

**Why:** GAN loss functions penalize distributional mismatch uniformly across the support, providing no explicit gradient for tail reproduction. For distributions with kurtosis ~60, the tails contain less than 1% of observations but carry disproportionate financial significance.

## Repository Structure

```
├── Synthetic_Market_Generator.ipynb   # Complete notebook
├── README.md
├── requirements.txt
├── data/
│   └── *.csv                          # 24 Binance monthly kline files
└── artifacts/
    ├── feature_scaler.pkl             # Fitted MinMaxScaler
    ├── embedder_weights.pth           # Phase 1 trained weights
    ├── recovery_weights.pth           # Phase 1 trained weights
    ├── supervisor_final.pth           # Phase 3 trained weights
    ├── generator_final.pth            # Phase 3 trained weights
    ├── discriminator_final.pth        # Phase 3 trained weights
    ├── synthetic_btc_data.csv         # 240K synthetic observations
    ├── synthetic_sequences_3d.npy     # 10K sequences (24x5)
    ├── fig1_return_distributions.png
    ├── fig2_autocorrelation_analysis.png
    ├── fig3_correlation_structure.png
    ├── fig4_training_convergence.png
    └── fig5_sample_sequences.png
```

## Setup and Reproduction

```bash
git clone https://github.com/kherarudransh-oss/synthetic-market-generator.git
cd synthetic-market-generator

conda create -n timegan python=3.10
conda activate timegan
pip install -r requirements.txt

jupyter notebook Synthetic_Market_Generator.ipynb
```

**Hardware:** Trained on Apple M3 with MPS acceleration. CUDA-compatible GPUs supported via automatic device detection. Full training takes ~8 hours; generation and validation take ~15 minutes.

## References

- Yoon, J., Jarrett, D., & van der Schaar, M. (2019). *Time-series Generative Adversarial Networks.* NeurIPS 2019.
- Cont, R. (2001). *Empirical properties of asset returns: stylized facts and statistical issues.* Quantitative Finance, 1(2), 223-236.
- Gulrajani, I., Ahmed, F., Arjovsky, M., Dumoulin, V., & Courville, A. (2017). *Improved Training of Wasserstein GANs.* NeurIPS 2017.

## Author

**Rudransh Khera**, Master of Quantitative Economics, UCLA
- [GitHub](https://github.com/kherarudransh-oss)
- [LinkedIn](https://www.linkedin.com/in/rudransh-khera/)
