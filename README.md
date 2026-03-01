# Trading Research

Solo operator, learning-focused. Two parallel tracks:

1. **`research/`** — Equity momentum PoC (LightGBM, S&P 500 universe) — **complete**
2. **`research_drl/`** — DRL agent on LINKUSDT 15s LOB data — **active**

---

## Strategy: DRL on Crypto Limit Order Book

### Core Idea

Train a PPO agent to trade LINKUSDT perpetual futures using true order book imbalance (OBI) features derived from Binance bookTicker data at 15-second resolution. The agent must learn to be a *selective position taker*, not a noise chaser.

OBI has IC ≈ 0.05–0.12 at 15s vs IC ≈ 0.01–0.02 from OHLCV proxies. The signal decays within minutes — by 60m resolution it is arbitraged away. 15s resolution catches it before that happens.

### Why This Is Hard

At 15s bars, a typical bar return is ±0.005%. The round-trip fee is 0.11%. **The fee is 22× larger than the expected edge per bar.** The agent must hold for 45–90 minutes per trade to break even. This makes reward shaping critical — the wrong reward function produces a churning agent that bleeds fees.

### V2 Architecture

| Component | Spec |
|---|---|
| Symbol | LINKUSDT USDM perpetual (Binance) |
| Bar resolution | 15 seconds |
| Features | 9 LOB + 6 macro/tech = 15 total |
| Observation | 20-bar lookback × 15 features + 2 context = **302 dims** |
| Actions | `Discrete(3)`: 0=Short, 1=Flat, 2=Long |
| Algorithm | PPO (SB3 v2), 8× `SubprocVecEnv` |
| Go/No-Go gate | Profit Factor > 1.1, Trade Duration > 40 bars, Max DD < 30% |

### Features

**LOB microstructure** (from `lob_pull.py` / Binance bookTicker):

| Feature | Description |
|---|---|
| `obi_1` | Order book imbalance `(bid_qty − ask_qty) / (bid_qty + ask_qty)` — best predictor |
| `obi_1_std` | Within-bar OBI volatility — unstable book / regime signal |
| `micro_mid` | Micro-price minus mid — volume-weighted directional pressure |
| `spread_bps` | Bid-ask spread in basis points — cost / liquidity signal |
| `ofi_delta` | Change in OBI between ticks — order flow momentum |
| `ofi_delta_std` | Within-bar OFI volatility — flow regime signal |
| `log_ret` | Bar log return |
| `vol_20` | 20-bar rolling volatility (~5 min) |
| `n_ticks` | Tick count per bar — market activity proxy |

**Macro context** (from `enrich_lob.py` / Binance klines):

| Feature | Description |
|---|---|
| `btc_1m_ret` | BTC 1-minute log return — broad market direction |
| `btc_5m_ret` | BTC 5-minute log return — short-horizon macro momentum |
| `rsi_14` | RSI-14 on LINK 15s close |
| `dist_vwap` | `(close − VWAP) / VWAP` — daily mean-reversion anchor |
| `sin_hour` | `sin(2π × hour / 24)` — time-of-day encoding |
| `cos_hour` | `cos(2π × hour / 24)` |

### Execution Model

**Maker-bias** — new positions only fill if the market comes to you:
- Long: fill if `low[t+1] ≤ close[t]` (our posted bid touched)
- Short: fill if `high[t+1] ≥ close[t]` (our posted ask touched)
- Fills at `close[t]` (no adverse slippage). Fee: **0.02%/leg** (maker)
- Closes and reversals: always fill. Fee: **0.055%/leg** (taker)
- **4-bar cooldown** (1 minute) after any fill — blocks noise chasing

### Reward Function

```
R_t = (ΔPnL − 0.11% − 0.005%) × 1000  −  λ · r_t²
```

| Term | Value | Purpose |
|---|---|---|
| `ΔPnL` | position × bar_return | Mark-to-market this step |
| `0.11%` | ROUND_TRIP_COST | Real fee penalty (not inflated) |
| `0.005%` | STEP_CHANGE_PENALTY | Penalise the *decision* to trade |
| `× 1000` | REWARD_SCALE | Scale raw returns to PPO-learnable range |
| `λ · r_t²` | λ=0.1, r=bar_return | Variance dampener |

### PPO Configuration

```python
n_steps       = 4096    # large buffer for stable gradients at 15s noise level
batch_size    = 256     # smooth out micro-noise
learning_rate = 3e-5    # slow and steady
clip_range    = 0.1     # tight clipping
gamma         = 0.999   # value long-term trade survival
ent_coef      = 0.01 → 0.001  # linear decay over training
```

---

## Quick Start

### 1. Environment Setup

```bash
# macOS / Linux
conda create -n trading python=3.12
conda activate trading
pip install -r requirements.txt

# Windows (GPU training machine)
conda create -n trading python=3.12
conda activate trading
pip install torch --index-url https://download.pytorch.org/whl/cu121  # CUDA 12.1
pip install -r requirements.txt
```

### 2. Data Pipeline

```bash
# Step 1: Download LINKUSDT 15s bookTicker LOB data
#   (320 days, 1.84M bars, ~142 MB — takes ~20 min)
python research_drl/lob_pull.py --symbol LINKUSDT --start 2023-05-16 --end 2024-03-30 --bar-secs 15

# Step 2: Enrich with BTC macro features
#   (downloads BTC 1m OHLCV, adds 6 new columns — takes ~5 min)
python research_drl/enrich_lob.py

# Output: data/lob_LINKUSDT_15s_enriched.parquet
```

### 3. Walk-Forward Training

```bash
# CPU (Mac/Linux) — uses 8 parallel envs
python research_drl/train.py --lob --timesteps 5000000

# GPU (Windows) — same command, auto-detects CUDA
python research_drl/train.py --lob --timesteps 5000000 --device cuda

# Faster debug run (1 env, 100k steps)
python research_drl/train.py --lob --timesteps 100000 --n-envs 1
```

---

## Walk-Forward Folds

Data constrained by Binance bookTicker availability (LINKUSDT: May 2023 – Mar 2024):

| Fold | Training | Validation | Train bars | Val bars |
|---|---|---|---|---|
| 1 | May–Sep 2023 | Oct–Dec 2023 | ~781k | ~524k |
| 2 | May–Dec 2023 | Jan–Mar 2024 | ~1.3M | ~518k |

---

## Current Results

All runs: LINKUSDT only, 500k steps, 15s bars, LOB folds.

| Run | cost_mult | Mean Return | Sharpe | Win Rate | Verdict |
|---|---|---|---|---|---|
| ent=0.05, mult=1 | 1× | -32% | -733 | 0% | Catastrophic churn |
| ent=0.01, mult=1 | 1× | -14% | -306 | 1% | Churn reduced |
| ent=0.01, mult=8 | 8× | -14% | -306 | 1% | Similar |
| ent=0.01, mult=20 | 20× | -7% | -151 | 13% | Less churn, still negative |
| **60m_lob** | 1× | **-0.7%** | -2.4 | 36% | Fold 1 was +7.6%! |

Root cause: **regime mismatch**. Training on May–Sep 2023 (LINK bearish, $5–8). Validation is Oct–Dec 2023 (LINK rallied +170% to $15). Agent learns wrong directional bias.

V2 training (above config) not yet run — queued for GPU machine.

---

## Backlog / Work Items

Items are roughly prioritised top-to-bottom.

### High Priority

- [ ] **Run V2 training on GPU** — 5M steps, 8 envs, enriched LOB features, `--device cuda`
- [ ] **Measure IC decay curve** — correlate `obi_1` with forward returns at 15s, 30s, 1m, 5m, 15m. If IC < 0.01 at all horizons on the val period, the signal is dead and no RL will help.
- [ ] **Extend bookTicker date range** — Check if Binance Data Vision now has LINKUSDT bookTicker for 2024 Q2–Q4. If yes, re-run `lob_pull.py --end 2025-01-01` and rebuild enriched file. This fixes the regime mismatch by including bull-market training data.

### Medium Priority

- [ ] **Add regime feature to observation** — BTC 24h return bucket {bear/neutral/bull} as an integer context variable. Lets agent condition directional bias on macro regime rather than learning one fixed bias.
- [ ] **Test 60s bar resolution** — Rerun `lob_pull.py --bar-secs 60` and train on 60s bars. Fee/signal ratio improves 4× vs 15s. Sweet spot may be between 15s and 60s.
- [ ] **Measure maker fill rate** — After V2 training, log what fraction of attempted maker orders actually fill. If < 50%, the maker condition is too restrictive. Adjust by adding a small tolerance (e.g., fill if `low ≤ close × 1.0002`).
- [ ] **Try SAC instead of PPO** — Soft Actor-Critic is off-policy (more sample efficient) and has an entropy bonus built in. SB3 doesn't support discrete actions natively for SAC but `sb3-contrib` has `MaskablePPO` and `TQC` options. Worth testing.
- [ ] **Optuna hyperparameter sweep** — Build `tune.py` using Optuna to sweep `lr`, `gamma`, `n_steps`, `lambda_var`, `cooldown_steps`. Run 50 trials on Fold 1 only; validate winner on Fold 2.

### Lower Priority

- [ ] **BTCUSDT as second symbol** — Add BTC training data (bookTicker available earlier, more history). MultiSymbolEnv already supports this. Helps agent learn from both large-cap and mid-cap microstructure.
- [ ] **Funding rate in reward** — Bybit perpetual funding is paid/received every 8h. For multi-hour holds, this matters. Download funding rate history and include in reward calculation.
- [ ] **Paper trading connector** — Wire trained model to Bybit testnet API. Execute MOO-equivalent limit orders, track fills, reconcile with env simulation. Gate: 30 days of paper trading with fill rate > 60% and live Sharpe tracking model's OOS Sharpe within 50%.
- [ ] **Equity PoC next step** — Add EDGAR fundamentals + macro features to `research/`. Target: ICIR > 0.5, backtest Sharpe > 1.0 net of 15 bps before building execution layer.

---

## File Structure

```
Trading/
├── requirements.txt
├── research/                          # Equity momentum PoC (complete)
│   ├── data_pull.py                   # yfinance batch download (384 S&P 500 tickers)
│   ├── features.py                    # Polars momentum features (0.09s for 385K rows)
│   ├── model.py                       # LightGBM + walk-forward validation
│   └── backtest.py                    # vectorbt backtest runner
└── research_drl/                      # DRL crypto LOB (active)
    ├── lob_pull.py                    # Binance bookTicker download + LOB feature computation
    ├── enrich_lob.py                  # BTC macro, RSI, VWAP, temporal enrichment
    ├── env.py                         # CryptoTradingEnv (Gymnasium)
    ├── train.py                       # PPO walk-forward training (SubprocVecEnv)
    ├── features.py                    # OHLCV feature fallback
    ├── SYSTEM_SUMMARY.md              # Full technical spec
    └── data/                          # gitignored — parquet + models
        ├── lob_LINKUSDT_15s.parquet
        ├── lob_LINKUSDT_15s_enriched.parquet
        └── models/
```

---

## Key Technical References

- Cont, Kukanov & Stoikov (2014) — *The Price Impact of Order Book Events* — OFI theory
- Jegadeesh & Titman (1993) — *Returns to Buying Winners* — momentum factor
- Schulman et al. (2017) — *Proximal Policy Optimization* — PPO algorithm
- Bybit fee schedule: VIP 0 maker **0.02%** / taker **0.055%** (USDM perpetuals)
- Binance Data Vision: `data.binance.vision` — free, no auth, daily bookTicker ZIPs
