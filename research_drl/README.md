# DRL on Crypto Futures — PoC

Deep Reinforcement Learning agent trading mid-cap crypto perpetual futures on 1-minute bars.

## Quick Start

```bash
# 1. Download 3 years of 1-minute OHLCV from Binance Data Vision (free)
conda run -n trading python research_drl/data_pull.py

# 2. Compute microstructure + technical features
conda run -n trading python research_drl/features.py

# 3. Walk-forward train + validate (3 folds, 200k steps each)
conda run -n trading python research_drl/train.py

# 4. Honest sequential backtest on held-out data
conda run -n trading python research_drl/backtest.py
```

## Target Pairs

| Symbol    | Market Cap | Why |
|-----------|-----------|-----|
| LINKUSDT  | ~$5B      | High liquidity, trending microstructure |
| ADAUSDT   | ~$20B     | Active retail flow, mean-reverting |
| ATOMUSDT  | ~$3B      | Lower MC, more volatility for DRL exploration |

## Go/No-Go Criteria

| Metric | Target |
|--------|--------|
| OOS Sharpe (annualized, 1m bars) | > 0.5 in ≥ 2 of 3 folds |
| Max drawdown | < 30% in all folds |

## Architecture

### State Space
Flat vector of shape `(lookback × n_features + 2,)` = `(60 × 24 + 2,)` = **1442 features**

Feature groups:
- **Microstructure**: `order_flow_proxy` (OFI from taker volume), `tfi`, `spread_proxy`, `vol_imbalance_5m/30m`
- **Returns**: log returns at 1m, 5m, 15m, 30m, 60m horizons
- **Momentum**: 10m, 30m, 60m, 240m
- **Volatility**: realized vol at 10m/30m/60m, vol_ratio, ATR-14
- **Volume**: ratio vs 30m and 60m avg
- **Technical**: RSI-14, Bollinger Band position, distance from 200-bar MA
- **Context** (appended): current position {-1, 0, 1}, unrealized PnL

### Action Space
`Discrete(3)`: `0=Flat`, `1=Long`, `2=Short`

### Reward Function

```
R_t = ΔPnL_t  −  c · |ΔPos_t|  −  λ · σ_t²
```

| Term | Description |
|------|-------------|
| `ΔPnL_t` | Mark-to-market return this bar × position |
| `c · |ΔPos_t|` | Fee penalty on trade (stops churning). `c = 0.11%` round-trip |
| `λ · σ_t²` | Variance of last 20 returns (forces Sharpe-like steady gains) |

### Execution Realism

**Slippage simulation** (proxy for order book walk):
```
Long fill  = close + 0.5 × (high − low)   # Paid the ask
Short fill = close − 0.5 × (high − low)   # Hit the bid
```

**Latency**: Orders fill 1 bar after the decision (1 minute delay). The agent cannot exploit its own decision bar — it sees the state at T, submits at T, fills at T+1.

## Files

```
research_drl/
├── data_pull.py    Download Binance futures OHLCV klines (free, no auth)
├── features.py     Compute 24 features from 1m OHLCV
├── env.py          Gymnasium CryptoTradingEnv + MultiSymbolEnv
├── train.py        PPO walk-forward training (SB3)
├── backtest.py     Sequential OOS backtest of trained agent
└── data/
    ├── ohlcv_{symbol}.parquet
    ├── features_{symbol}.parquet
    ├── models/
    │   ├── ppo_fold1.zip ... ppo_fold3.zip
    │   └── ppo_final.zip
    ├── equity_{symbol}.parquet
    └── backtest_report_drl.txt
```

## Upgrading to Real LOB Data

The current implementation uses taker volume as an OFI proxy. To use real L2 order book data:

**Free option — Bybit historical snapshots:**
Download from `bybit.com/derivatives/en/history-data` (10ms snapshots, select "Order Book").

**Paid option — Tardis.dev:**
- ~$50/mo for 1 symbol of historical L2 data
- Python client: `pip install tardis-dev`
- Provides `orderBookChange` and `trade` message streams

**To plug in LOB data**, replace `FEATURE_COLS` in `features.py` with:

```python
# From top-10 bid/ask levels:
LOB_COLS = [
    "obi_10",        # Order Book Imbalance: (bid_vol - ask_vol) / (bid_vol + ask_vol)
    "micro_price",   # (ask_size×bid + bid_size×ask) / (bid_size + ask_size)
    "spread_bps",    # (best_ask - best_bid) / mid × 10000
    "depth_bid_5",   # Total bid volume in top 5 levels
    "depth_ask_5",   # Total ask volume in top 5 levels
    "wap_bid_5",     # Volume-weighted avg bid price (top 5 levels)
    "wap_ask_5",     # Volume-weighted avg ask price
    # ... add more levels
]
```

The `env.py` and `train.py` are data-agnostic — only `features.py` and `FEATURE_COLS` need to change.

## Hyperparameter Tuning

To run Optuna sweep:
```bash
conda run -n trading python research_drl/tune.py --n-trials 50
```
(tune.py: coming next)

## Known Limitations of the PoC

1. **Proxy microstructure**: taker volume ≈ OFI, but real LOB imbalance is richer
2. **Fixed position size**: agent holds 100% long/short, no fractional sizing
3. **Single-symbol episodes**: agent doesn't transfer positions across episode boundaries
4. **No funding rate**: perpetual futures charge/pay funding every 8h — relevant for multi-day holds
