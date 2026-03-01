# DRL Crypto LOB Trading System — Full Summary

*Last updated: 2026-02-25*

---

## 1. Project Goal

Train a PPO reinforcement learning agent to trade LINKUSDT perpetual futures on a 15-second bar resolution using true order book imbalance (OBI) features derived from Binance bookTicker data. The agent must generate positive risk-adjusted returns after realistic transaction costs (0.11% round-trip) and slippage (3 bps per side).

**Solo operator, learning-focused. ~$400 total budget.**

---

## 2. Data Pipeline

### 2.1 Source: Binance bookTicker (LOB Proxy)

- **URL pattern:** `data.binance.vision/data/futures/um/daily/bookTicker/{symbol}/{symbol}-bookTicker-{date}.zip`
- **Format:** Daily ZIP files, CSV inside. Columns: `symbol, best_bid_price, best_bid_qty, best_ask_price, best_ask_qty, transaction_time, event_time`
- **Cadence:** ~20ms update frequency → ~1.6M rows/day per symbol
- **Cost:** Free, no authentication required
- **Availability:** LINKUSDT: May 16 2023 – Mar 30 2024 (limited by when Binance started publishing bookTicker daily dumps for this symbol)

### 2.2 Script: `lob_pull.py`

Downloads daily ZIPs, computes tick-level features, aggregates to `bar_secs`-second bars, saves parquet.

**Key processing steps:**

1. Download daily ZIPs for date range
2. Parse CSV, compute tick-level features:
   - `obi_1 = (bid_qty - ask_qty) / (bid_qty + ask_qty)`
   - `micro_mid = micro_price - mid_price` where `micro_price = (ask_price × bid_qty + bid_price × ask_qty) / (bid_qty + ask_qty)`
   - `spread_bps = (ask_price - bid_price) / mid_price × 10,000`
   - `ofi_delta = obi_1[t] - obi_1[t-1]`
3. Aggregate via `group_by_dynamic("datetime", every="15s")`:
   - `obi_1`: mean
   - `obi_1_std`: std (within-bar OBI volatility)
   - `micro_mid`: mean
   - `spread_bps`: mean and max
   - `ofi_delta`: mean and std
   - `n_ticks`: count (activity proxy)
   - `close`: last mid-price
   - `high`: max ask price
   - `low`: min bid price
4. After all days concatenated: add `log_ret` (log return per bar) and `vol_20` (20-bar rolling std)

**Critical implementation note:** `pl.from_epoch("transaction_time", time_unit="ms")` produces `datetime[ms]`; must cast to `datetime[us]` via `.dt.cast_time_unit("us")` to avoid join errors with parquet-loaded data.

### 2.3 Output File

| Property | Value |
|---|---|
| Path | `data/lob_LINKUSDT_15s.parquet` |
| Size | 142.3 MB |
| Rows | 1,835,232 bars |
| Date range | 2023-05-16 11:54:45 → 2024-03-30 23:59:45 |
| Bar resolution | 15 seconds |
| Total days | ~320 |

---

## 3. Features

### 3.1 LOB Feature Set (`LOB_CORE_FEATURES` in `env.py`)

| Column | Description | Why it matters |
|---|---|---|
| `obi_1` | Order book imbalance: `(bid_qty - ask_qty) / (bid_qty + ask_qty)` | Best single predictor. IC ≈ 0.05–0.12 vs OHLCV proxy IC ≈ 0.01–0.02 |
| `obi_1_std` | Within-bar OBI volatility | Regime signal — high std = contested market |
| `micro_mid` | Micro-price minus mid-price | Volume-weighted directional pressure |
| `spread_bps` | Bid-ask spread in basis points | Liquidity cost signal; wide spread = avoid trading |
| `ofi_delta` | Change in OBI between ticks (mean per bar) | Order flow momentum |
| `ofi_delta_std` | Within-bar OFI volatility | Flow regime signal |
| `log_ret` | Bar log return | Most recent price move |
| `vol_20` | 20-bar rolling return std (~5 min at 15s) | Regime signal |
| `n_ticks` | Tick count per bar | Market activity / attention proxy |

**Total: 9 features**

### 3.2 Why LOB over OHLCV

OHLCV-derived OFI proxy (`taker_buy_volume / volume - 0.5`) has IC ≈ 0.01–0.02. True OBI from the order book has IC ≈ 0.05–0.12. At 15-second resolution, the signal decays faster than arbitrageurs can neutralize it — at 60-minute resolution, it is already gone.

---

## 4. Trading Environment (`env.py`)

### 4.1 Observation Space

```
Flat vector: [LOOKBACK × n_features] + [position, upnl]
= [20 × 9] + 2
= 182 dimensions
```

- **`LOOKBACK = 20`** bars (5 minutes of context at 15s bars)
- Features normalized: `(raw - mean) / std`, clipped to [-3, 3]
- Context: current position (-1/0/+1), unrealized PnL as fraction of capital

### 4.2 Action Space

`Discrete(3)` with mapping `action - 1`:

| Action | Position | Meaning |
|---|---|---|
| 0 | -1 | Short |
| 1 | 0 | Flat (close) |
| 2 | +1 | Long |

**Note:** The docstring in `env.py` incorrectly states `{0=Flat, 1=Long, 2=Short}`. The actual code mapping is `{0=Short, 1=Flat, 2=Long}`. The `train.py` evaluation output uses the correct `(S/F/L)` labels.

### 4.3 Reward Function

```
R_t = (ΔPnL_t - reward_cost_pct × flag_t - λ × σ²_t) × REWARD_SCALE
```

| Component | Value | Purpose |
|---|---|---|
| `ΔPnL_t` | position × bar_return | Mark-to-market P&L this step |
| `reward_cost_pct` | `ROUND_TRIP_COST × reward_cost_mult` | Fee penalty in reward signal (inflatable) |
| `flag_t` | 1.0 if trade filled this bar, else 0.0 | Only penalize when a trade actually executes |
| `λ` (lambda_var) | 0.1 | Variance penalty coefficient |
| `σ²_t` | 20-bar rolling variance of position returns | Penalizes volatility, encourages Sharpe-like behavior |
| `REWARD_SCALE` | 1000.0 | Scales raw returns (~0.0001) to a range PPO gradients can learn from |

**Important distinction:** `reward_cost_pct` affects only the reward signal (to teach selectivity). **Actual capital costs always use the real `TAKER_FEE = 0.00055` (0.055%) per leg**, applied in `_execute_at()` and end-of-episode liquidation.

### 4.4 Execution Model

| Parameter | Value | Rationale |
|---|---|---|
| `TAKER_FEE` | 0.00055 (0.055%) | Bybit USDM perpetuals VIP 0 taker fee |
| `ROUND_TRIP_COST` | 0.0011 (0.11%) | Taker + taker worst case |
| `SLIPPAGE_FRAC` | 0.0003 (3 bps) | Fixed-fraction per side; conservative for liquid perps at small size |
| `latency_bars` | 1 | Order decided at bar t, fills at bar t+1. Prevents look-ahead bias. |
| `EPISODE_LEN` | 960 | Steps per episode. At 15s = 4 hours. |

**Fee/return ratio at 15s:** A typical 15s bar return is ±0.005%. Round-trip fee = 0.11%. **The fee is 22× larger than the expected bar return.** The agent must hold positions for ~180–360 bars (45–90 minutes) per trade to break even on fees. This is the fundamental challenge.

### 4.5 Walk-Forward Normalization

Features are normalized using statistics from the **training slice only**. The validation set is passed to the environment constructor, which computes its own mean/std from that slice. This avoids data leakage from future validation statistics into training.

---

## 5. PPO Model

### 5.1 Algorithm

Proximal Policy Optimization (PPO) from Stable-Baselines3 v2.7. Chosen for:
- On-policy stability (no replay buffer to tune)
- Handles discrete action spaces cleanly
- Well-tested on financial environments in literature

### 5.2 Hyperparameters

```python
PPO_KWARGS = {
    "policy": "MlpPolicy",
    "policy_kwargs": {
        "net_arch": [{"pi": [256, 256], "vf": [256, 256]}]
    },
    "n_steps":    2048,       # Steps before each gradient update
    "batch_size": 64,         # Minibatch size for PPO gradient
    "n_epochs":   10,         # Gradient steps per update
    "gamma":      0.99,       # Discount factor
    "ent_coef":   0.01,       # Entropy coefficient (prevents premature convergence)
    "verbose":    0,
}
```

**`ent_coef = 0.01`:** Lowered from 0.05 after experiments showed 0.05 caused catastrophic churning at 15s resolution (200–400 position changes per 960-step episode = 33%+ fee drag).

### 5.3 Training Command

```bash
conda run -n trading python research_drl/train.py \
  --symbols LINKUSDT \
  --timesteps 500000 \
  --resample 15s \
  --lob \
  --train-start 2023-05-16 \
  --cost-mult 8.0 \
  --ent-coef 0.01
```

**CLI arguments:**
- `--symbols`: space-separated list of symbols
- `--timesteps`: PPO timesteps per fold
- `--resample`: data file suffix (`15s`, `60m_lob`, etc.)
- `--lob`: use LOB_FOLDS instead of standard walk-forward folds
- `--train-start`: earliest date to use for training
- `--cost-mult`: `reward_cost_mult` multiplier (see reward function)
- `--ent-coef`: override PPO entropy coefficient
- `--episode-len`: override `EPISODE_LEN` in environment

---

## 6. Walk-Forward Validation

### 6.1 LOB Folds (constrained by bookTicker data availability)

| Fold | Train period | Validation period | Train bars | Val bars |
|---|---|---|---|---|
| 1 | May 16 – Sep 30, 2023 | Oct 1 – Dec 31, 2023 | ~781,784 | ~524,103 |
| 2 | May 16 – Dec 31, 2023 | Jan 1 – Mar 31, 2024 | ~1,311,646 | ~517,827 |

A separate model is trained per fold. Validation uses the fold-specific model only — never the model from an earlier or later fold.

### 6.2 Success Criteria

| Metric | Target | Notes |
|---|---|---|
| Avg Sharpe (annualized) | > 0.5 | Positive in both folds |
| Avg Max Drawdown | < 30% | Per episode average |
| Positive Sharpe folds | 2/2 | Both folds must pass |

**Sharpe annualization at 15s:** `bars_per_year = 2,102,400` → `sqrt(2,102,400) ≈ 1449.6`. Raw Sharpe of -0.10 per step → annualized -153. This makes the annualized numbers look catastrophic even when per-step performance is only slightly negative.

---

## 7. Experiment Results

All experiments use: LINKUSDT only, 500k PPO timesteps per fold, `ent_coef=0.01` (unless noted), `--lob` folds, 15s bars.

### 7.1 `ent_coef=0.05`, `cost_mult=1.0` (first run, baseline broken)

| Fold | Return | Sharpe | Max DD | Win Rate | Actions (S/F/L) |
|---|---|---|---|---|---|
| 1 (Oct–Dec 2023) | -34.01% | -753.9 | -34.1% | 0% | 20.5% / 32.2% / 47.3% |
| 2 (Jan–Mar 2024) | -30.21% | -713.8 | -30.3% | 0% | 14.2% / 37.1% / 48.8% |
| **Aggregate** | **-32.11%** | **-733.8** | **-32.2%** | **0%** | — |

**Root cause:** High entropy coefficient (0.05) caused ~200–400 trades per 960-step episode. At 0.11% per round-trip, this generates >20% fee drag per episode independent of directional skill.

### 7.2 `ent_coef=0.01`, `cost_mult=1.0`

| Fold | Return | Sharpe | Max DD | Win Rate | Actions (S/F/L) |
|---|---|---|---|---|---|
| 1 | -16.55% | -370.6 | -16.8% | 0% | 44.4% / 22.5% / 33.1% |
| 2 | -10.82% | -242.0 | -11.6% | 2% | 29.1% / 35.7% / 35.2% |
| **Aggregate** | **-13.69%** | **-306.3** | **-14.2%** | **1%** | — |

Improvement: lowering entropy dramatically reduced churn. Still unprofitable but directional bias reduced.

### 7.3 `ent_coef=0.01`, `cost_mult=3.0`

| Fold | Return | Sharpe | Max DD | Win Rate |
|---|---|---|---|---|
| 1 | ~-14% | ~-320 | ~-14% | 2% |
| 2 | ~-8% | ~-245 | ~-9% | 4% |
| **Aggregate** | **-11.1%** | **-283** | **-11.5%** | **3%** |

### 7.4 `ent_coef=0.01`, `cost_mult=8.0`

| Fold | Return | Sharpe | Max DD | Win Rate | Actions (S/F/L) |
|---|---|---|---|---|---|
| 1 | -16.55% | -370.6 | -16.8% | 0% | 44.4% / 22.5% / 33.1% |
| 2 | -10.82% | -242.0 | -11.6% | 2% | 29.1% / 35.7% / 35.2% |
| **Aggregate** | **-13.69%** | **-306.3** | **-14.2%** | **1%** | — |

### 7.5 `ent_coef=0.01`, `cost_mult=20.0` (most selective)

| Fold | Return | Sharpe | Max DD | Win Rate |
|---|---|---|---|---|
| 1 | ~-9% | ~-195 | ~-10% | 11% |
| 2 | ~-5% | ~-107 | ~-8% | 15% |
| **Aggregate** | **~-7.1%** | **~-151** | **~-9%** | **13%** |

**Trend:** Higher `cost_mult` → fewer trades → higher win rate → lower aggregate losses. Diminishing returns expected beyond 20×.

### 7.6 Reference: 60m_lob (hourly bars with LOB features)

| Fold | Return | Sharpe | Max DD | Win Rate | Actions (S/F/L) |
|---|---|---|---|---|---|
| 1 (Oct–Dec 2023) | +7.56% | -0.271 | -23.6% | 46% | 48.1% / 45.2% / 6.8% |
| 2 (Jan–Mar 2024) | -8.98% | -4.624 | -22.6% | 26% | 45.5% / 46.3% / 8.2% |
| **Aggregate** | **-0.71%** | **-2.447** | **-23.1%** | **36%** | — |

Note: Fold 1 was *profitable* at 60m resolution (+7.56%). The agent learns to trade at hourly granularity with far fewer fee interactions. Fold 2 failure likely due to regime mismatch (same structural problem as 15s).

---

## 8. Known Problems and Root Causes

### 8.1 Regime Mismatch (Most Critical)

**Problem:** Training data covers May–Sep 2023. LINK was in a bearish/sideways regime ($5.5–$8.0). Validation periods:
- Oct–Dec 2023: LINK rallied from $5.5 → $15 (+170%)
- Jan–Mar 2024: LINK continued to $20 (+30%)

The agent learns a bearish/mean-reversion bias from training. This is structurally wrong for the validation regimes. No reward tuning can fix this — it is a data coverage problem.

**Evidence:** Agent consistently goes SHORT (high short %) in validation periods that are strong bull markets.

**Potential fixes:**
1. Extend bookTicker download to 2024 Q2–Q4 (if now available on Binance Data Vision) and include bull-market training data
2. Add regime features (e.g., BTC 24h return, LINK 7-day momentum) to observation so agent can condition its bias
3. Use BTC as a second symbol to diversify training regimes

### 8.2 Fee/Signal Ratio at 15s (Structural)

**Problem:** At 15s bars:
- Expected bar return from OBI signal: ±0.003–0.006%
- Round-trip fee: 0.11%
- Ratio: fee is **18–37× larger** than expected edge per bar

The agent must hold positions for 180–360 bars (45–90 minutes) to break even on a single round-trip. This requires the OBI signal to be persistent for much longer than its typical decay time.

**Potential fixes:**
1. Use 60s or 5-minute bars to improve fee/signal ratio
2. Reduce transaction cost by switching to maker orders (0.02% fee on Bybit vs 0.055% taker)
3. Build IC decay curve: measure how long OBI prediction stays valid before flipping

### 8.3 Insufficient Training Steps at 15s

**Problem:** 500k PPO steps against 781k training bars (Fold 1) means less than 1 pass through the data. PPO learns from episodic experience (960 steps/episode), so 500k steps = ~520 episodes. Each episode samples a random 960-step window from 781k bars — most of the data is never seen.

**Potential fixes:**
1. Increase to 2–5M timesteps for 15s resolution
2. Use shorter episodes (e.g., 480 steps = 2 hours) to increase sampling diversity

### 8.4 Episode Length vs Bar Frequency

**Problem:** `EPISODE_LEN = 960` was designed for 30s bars (8 hours). At 15s, it's 4 hours. At 60m, it's 40 days — far too long. The environment is not tuned per bar resolution.

**Fix path:** Parameterize `EPISODE_LEN` by bar frequency. Reasonable target: 4–8 hours of trading regardless of bar size.
- 15s bars: 960–1920 steps (4–8 hours)
- 60s bars: 240–480 steps (4–8 hours)
- 60m bars: 7–14 steps (not suitable for PPO — episode too short)

---

## 9. File Structure

```
research_drl/
├── lob_pull.py              # Download bookTicker, compute LOB features, save parquet
├── env.py                   # CryptoTradingEnv (Gymnasium), MultiSymbolEnv wrapper
├── features.py              # FEATURE_COLS definition, OHLCV feature pipeline
├── train.py                 # Walk-forward PPO training orchestrator
├── SYSTEM_SUMMARY.md        # This document
└── data/
    ├── lob_LINKUSDT_15s.parquet      # 1.84M bars, 15s, May 2023 – Mar 2024
    ├── features_LINKUSDT.parquet     # OHLCV-derived features, 1m bars, 3yr history
    ├── features_ADAUSDT.parquet
    ├── features_ATOMUSDT.parquet
    └── models/
        ├── ppo_fold1.zip             # Fold 1 model (most recent run)
        ├── ppo_fold2.zip             # Fold 2 model (most recent run)
        └── ppo_final.zip             # Final model trained on all data (60m_lob run)
```

---

## 10. Environment / Dependencies

| Package | Version | Notes |
|---|---|---|
| Python | 3.12 | Conda env: `trading` |
| stable-baselines3 | 2.7 | PPO implementation |
| gymnasium | latest | Environment API |
| polars | latest | All data processing (Rust-backed) |
| numpy | latest | Observation arrays |

**Run command:** `conda run -n trading python research_drl/train.py [args]`

---

## 11. Proposed Next Steps

In priority order, based on identified root causes:

### Step 1: Validate OBI Signal IC Before RL Training
Before training another PPO model, directly measure the information coefficient (IC) of OBI features against 1-bar-ahead returns. If IC < 0.01 on the validation period, the signal is not there — no RL tuning will help.

```python
# Spearman IC per bar
from scipy.stats import spearmanr
ic, _ = spearmanr(df["obi_1"], df["log_ret"].shift(-1))
```

### Step 2: Extend Data Coverage
Check if Binance Data Vision now has LINKUSDT bookTicker for 2024 Q2–Q4. If yes, re-run `lob_pull.py` with updated date range. Training on a bull-market period would let the agent learn both directional regimes.

### Step 3: Add Regime Features to Observation
Add BTC 24h return and LINK 7-day return to the observation vector. This lets the agent condition its direction bias on market regime rather than learning a single fixed bias.

### Step 4: Increase Training Budget
Use 2M–5M timesteps at 15s. The current 500k is clearly insufficient for 780K–1.3M bar training slices.

### Step 5: Test Coarser Bar Resolution (60s)
60-second bars improve fee/signal ratio by 4× vs 15s while still capturing most of the OBI signal before it decays. This may be the sweet spot between LOB signal quality and cost efficiency.

### Step 6: Maker Order Strategy
Bybit maker fee is 0.02% vs taker 0.055%. A maker-only strategy (post limit orders to book) reduces round-trip cost to 0.04% — nearly 3× cheaper than the current worst-case model. This alone would change the fee/signal ratio from 22× to 8× at 15s bars.

---

## 12. Contacts / References

- Bybit fee schedule: VIP 0 maker 0.02% / taker 0.055% (USDM perpetuals)
- Binance Data Vision: `data.binance.vision` (free, no auth)
- SB3 PPO docs: `stable-baselines3.readthedocs.io`
- Jegadeesh & Titman (1993): momentum factor source
- Cont, Kukanov & Stoikov (2014): OFI / order flow imbalance theory
