"""
features.py — Compute momentum and technical features for the PoC universe.

All computation is done in Polars (Rust-backed). Operations use .over("ticker")
for per-ticker rolling windows — no Python loops over tickers.

Input:  data/prices.parquet (output of data_pull.py)
Output: data/features.parquet — wide Polars DataFrame with columns:
    date, ticker, close, [feature_1..N], ret_5d_fwd (target)

Features computed:
    Momentum:      ret_1d, ret_5d, ret_21d, ret_63d, ret_126d, ret_252d
    Skip-month:    mom_12_1 (252d return minus most recent 21d — Jegadeesh-Titman)
    Volatility:    vol_21d, vol_63d, vol_ratio (short/long vol)
    Price level:   dist_52w_high, dist_200d_ma
    Mean reversion: rsi_14, bb_pos (Bollinger Band position)
    Volume:        vol_ratio_vs_avg (today's volume / 21d avg)
    Cross-section: rank_ret_21d, rank_ret_63d, rank_vol_21d (percentile within universe per date)

Target:
    ret_5d_fwd — 5-day forward return (for model training)
    target_rank — cross-sectional rank of ret_5d_fwd within universe on each date (0-1)
"""

from pathlib import Path

import polars as pl

DATA_DIR = Path(__file__).parent / "data"
PRICES_PATH = DATA_DIR / "prices.parquet"
FEATURES_PATH = DATA_DIR / "features.parquet"

# Minimum trading days needed before a row has valid features
MIN_LOOKBACK = 260  # ~1 trading year


def compute_returns(df: pl.DataFrame) -> pl.DataFrame:
    """Compute return over N trading days for each ticker."""
    windows = [1, 5, 21, 63, 126, 252]
    exprs = []
    for w in windows:
        exprs.append(
            (pl.col("close") / pl.col("close").shift(w).over("ticker") - 1)
            .alias(f"ret_{w}d")
        )
    return df.with_columns(exprs)


def compute_momentum_factor(df: pl.DataFrame) -> pl.DataFrame:
    """
    Skip-month momentum (Jegadeesh-Titman):
    12-month return minus the most recent month = ret_252d - ret_21d.
    This avoids the 1-month reversal effect.
    """
    return df.with_columns(
        (pl.col("ret_252d") - pl.col("ret_21d")).alias("mom_12_1")
    )


def compute_volatility(df: pl.DataFrame) -> pl.DataFrame:
    """Realized volatility: rolling std of daily returns, annualized."""
    # Daily return column needed
    df = df.with_columns(
        pl.col("ret_1d").alias("daily_ret")
    )
    df = df.with_columns([
        (pl.col("daily_ret").rolling_std(21).over("ticker") * (252 ** 0.5)).alias("vol_21d"),
        (pl.col("daily_ret").rolling_std(63).over("ticker") * (252 ** 0.5)).alias("vol_63d"),
    ])
    df = df.with_columns(
        (pl.col("vol_21d") / pl.col("vol_63d")).alias("vol_ratio")
    )
    return df


def compute_rsi(df: pl.DataFrame, period: int = 14) -> pl.DataFrame:
    """RSI using Wilder's smoothing (approximated with EWM alpha = 1/period)."""
    alpha = 1.0 / period
    df = df.with_columns([
        pl.when(pl.col("daily_ret") > 0)
          .then(pl.col("daily_ret"))
          .otherwise(0.0)
          .alias("gain"),
        pl.when(pl.col("daily_ret") < 0)
          .then(-pl.col("daily_ret"))
          .otherwise(0.0)
          .alias("loss"),
    ])
    df = df.with_columns([
        pl.col("gain").ewm_mean(alpha=alpha, adjust=False).over("ticker").alias("avg_gain"),
        pl.col("loss").ewm_mean(alpha=alpha, adjust=False).over("ticker").alias("avg_loss"),
    ])
    df = df.with_columns(
        (100 - 100 / (1 + pl.col("avg_gain") / (pl.col("avg_loss") + 1e-10))).alias(f"rsi_{period}")
    )
    return df.drop(["gain", "loss", "avg_gain", "avg_loss"])


def compute_bollinger_position(df: pl.DataFrame, period: int = 20) -> pl.DataFrame:
    """
    Bollinger Band position: (close - 20d MA) / (2 * 20d std).
    Range is approximately -1 (lower band) to +1 (upper band).
    """
    df = df.with_columns([
        pl.col("close").rolling_mean(period).over("ticker").alias("ma_20d"),
        pl.col("close").rolling_std(period).over("ticker").alias("std_20d"),
    ])
    df = df.with_columns(
        ((pl.col("close") - pl.col("ma_20d")) / (2 * pl.col("std_20d") + 1e-10)).alias("bb_pos")
    )
    return df.drop(["ma_20d", "std_20d"])


def compute_price_levels(df: pl.DataFrame) -> pl.DataFrame:
    """Distance from 52-week high and 200-day MA."""
    df = df.with_columns([
        pl.col("close").rolling_max(252).over("ticker").alias("high_52w"),
        pl.col("close").rolling_mean(200).over("ticker").alias("ma_200d"),
    ])
    df = df.with_columns([
        ((pl.col("close") - pl.col("high_52w")) / pl.col("high_52w")).alias("dist_52w_high"),
        ((pl.col("close") / pl.col("ma_200d")) - 1).alias("dist_200d_ma"),
    ])
    return df.drop(["high_52w", "ma_200d"])


def compute_volume_features(df: pl.DataFrame) -> pl.DataFrame:
    """Volume ratio: today's volume vs 21-day average."""
    df = df.with_columns(
        pl.col("volume").rolling_mean(21).over("ticker").alias("vol_avg_21d")
    )
    df = df.with_columns(
        (pl.col("volume") / (pl.col("vol_avg_21d") + 1)).alias("vol_ratio_vs_avg")
    )
    return df.drop("vol_avg_21d")


def compute_cross_sectional_ranks(df: pl.DataFrame) -> pl.DataFrame:
    """
    Compute within-universe percentile ranks on each date.
    rank(...).over("date") ranks across all tickers for a given date.
    """
    rank_cols = ["ret_21d", "ret_63d", "vol_21d", "mom_12_1"]
    exprs = []
    for col in rank_cols:
        exprs.append(
            (
                pl.col(col).rank("average").over("date")
                / pl.col(col).count().over("date")
            ).alias(f"rank_{col}")
        )
    return df.with_columns(exprs)


def compute_target(df: pl.DataFrame, target_days: int = 5) -> pl.DataFrame:
    """
    Forward N-day return and its cross-sectional rank (target for ML model).
    Default is 5 days. Use target_days=21 for a less noisy monthly target.
    """
    fwd_col = f"ret_{target_days}d_fwd"
    df = df.with_columns(
        (pl.col("close").shift(-target_days).over("ticker") / pl.col("close") - 1).alias(fwd_col)
    )
    # Always keep the 5-day forward return for quintile analysis
    if target_days != 5:
        df = df.with_columns(
            (pl.col("close").shift(-5).over("ticker") / pl.col("close") - 1).alias("ret_5d_fwd")
        )
    else:
        df = df.rename({fwd_col: "ret_5d_fwd"})
        fwd_col = "ret_5d_fwd"

    # Cross-sectional rank of the chosen forward return (0 = worst, 1 = best)
    rank_col = "target_rank" if target_days == 5 else f"target_rank_{target_days}d"
    df = df.with_columns(
        (
            pl.col(fwd_col).rank("average").over("date")
            / pl.col(fwd_col).count().over("date")
        ).alias(rank_col)
    )
    return df


def build_feature_matrix(prices_path: Path = PRICES_PATH, target_days: int = 5) -> pl.DataFrame:
    """Load prices and compute all features. Returns the full feature DataFrame."""
    print(f"Loading prices from {prices_path}...")
    df = pl.read_parquet(prices_path).sort(["ticker", "date"])
    print(f"  {len(df):,} rows, {df['ticker'].n_unique()} tickers")

    print("Computing returns...")
    df = compute_returns(df)

    print("Computing momentum factor...")
    df = compute_momentum_factor(df)

    print("Computing volatility...")
    df = compute_volatility(df)

    print("Computing RSI...")
    df = compute_rsi(df)

    print("Computing Bollinger Band position...")
    df = compute_bollinger_position(df)

    print("Computing price level features...")
    df = compute_price_levels(df)

    print("Computing volume features...")
    df = compute_volume_features(df)

    print("Computing cross-sectional ranks...")
    df = compute_cross_sectional_ranks(df)

    print(f"Computing forward return target ({target_days}d)...")
    df = compute_target(df, target_days=target_days)

    # Drop the raw daily_ret helper column
    if "daily_ret" in df.columns:
        df = df.drop("daily_ret")

    # Drop rows that don't have enough lookback history
    # (first ~260 rows per ticker will have NaN features)
    initial_len = len(df)
    df = df.filter(pl.col("ret_252d").is_not_null())
    dropped = initial_len - len(df)
    print(f"\nDropped {dropped:,} rows with insufficient lookback (kept {len(df):,})")

    return df


def main():
    import argparse
    import time

    parser = argparse.ArgumentParser()
    parser.add_argument("--target-days", type=int, default=5,
                        help="Forward return horizon for target variable (default: 5)")
    args = parser.parse_args()

    DATA_DIR.mkdir(exist_ok=True)

    t0 = time.time()
    df = build_feature_matrix(target_days=args.target_days)
    elapsed = time.time() - t0

    print(f"\nFeature computation complete in {elapsed:.2f}s")
    print(f"Shape: {df.shape}")
    print(f"Columns: {df.columns}")
    print(f"\nFeature stats (non-null counts):")
    print(df.select([
        pl.col(c).is_not_null().sum().alias(c)
        for c in df.columns if c not in ("date", "ticker")
    ]))

    df.write_parquet(FEATURES_PATH, compression="snappy")
    print(f"\nSaved features to {FEATURES_PATH}")


if __name__ == "__main__":
    main()
