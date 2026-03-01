# Trading System PoC

Proof of concept for a systematic US equities momentum strategy.
Validates signal quality before building production infrastructure.

## Quick Start

```bash
# 1. Install dependencies (from repo root)
pip install -e ".[dev]"

# 2. Download 5 years of data for 50 S&P 500 stocks
python research/data_pull.py

# 3. Compute momentum features
python research/features.py

# 4. Run walk-forward validation — check if IC > 0.02
python research/model.py

# 5. Train final model and run backtest — check if Sharpe > 0.8
python research/model.py --train-final
python research/backtest.py
```

## PoC Go/No-Go Criteria

| Metric | Target | Source |
|--------|--------|--------|
| Mean IC | > 0.02 | `model.py` walk-forward |
| ICIR | > 0.3 | `model.py` walk-forward |
| IC > 0 in N-1 folds | ≥ 3 of 4 folds | `model.py` |
| Sharpe ratio | > 0.8 | `backtest.py` |
| Max drawdown | < 25% | `backtest.py` |

If all criteria pass → proceed to full system build.
If not → investigate features before adding more infrastructure.

## Files

```
research/
├── data_pull.py     — Download OHLCV via yfinance, save to data/prices.parquet
├── features.py      — Compute momentum features, save to data/features.parquet
├── model.py         — LightGBM walk-forward validation + final model training
├── backtest.py      — Simulate top-N portfolio, compute Sharpe/drawdown
└── data/            — Auto-created, gitignored
    ├── prices.parquet
    ├── features.parquet
    ├── model_final.pkl
    ├── equity_curve.parquet
    └── backtest_report.txt
```

## Key Design Notes

**Why Polars?** All feature computation runs in Polars (Rust-backed). Computing 19 features across 50 tickers × 5 years takes < 1 second. Python is fast enough for daily/swing trading — the bottleneck is always API rate limits or market hours, not compute.

**Why walk-forward validation?** Never use random train/test splits on time series — data leaks from the future. The walk-forward scheme trains only on data strictly before each validation window, with a 21-day embargo to prevent leakage from overlapping 5-day forward return labels.

**Why IC as the primary metric?** IC (Spearman rank correlation of predictions vs actual returns) measures signal quality independent of portfolio construction choices. An IC of 0.02-0.05 is considered good in professional quant research. If IC is positive and consistent across folds, the signal is real.
