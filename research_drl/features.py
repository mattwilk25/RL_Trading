"""
features.py — Compute microstructure and technical features from 1-minute OHLCV.

All computation in Polars (Rust-backed). No Python loops over rows.

Input:  data/ohlcv_{symbol}.parquet (from data_pull.py)
Output: data/features_{symbol}.parquet

Feature groups:
    Microstructure (derived from OHLCV — proxy for LOB signals):
        order_flow_proxy    OFI proxy: taker_buy_volume / total_volume - 0.5
        tfi                 Trade flow imbalance: (buy_vol - sell_vol) / total_vol
        spread_proxy        (high - low) / close  — proxy for bid-ask spread
        vol_imbalance_5m    5-min rolling OFI imbalance
        vol_imbalance_30m   30-min rolling OFI imbalance

    Returns (log returns at multiple horizons):
        log_ret_1m, log_ret_5m, log_ret_15m, log_ret_30m, log_ret_60m

    Momentum (for trend detection):
        mom_10m, mom_30m, mom_60m, mom_240m

    Volatility (realized vol):
        vol_10m, vol_30m, vol_60m       Rolling std of 1m log returns
        vol_ratio                        vol_10m / vol_60m (vol regime signal)
        atr_14                          Average True Range over 14 bars

    Volume (activity signals):
        vol_ratio_vs_avg_30m            Current volume / 30m avg volume
        vol_ratio_vs_avg_60m            Current volume / 60m avg volume

    Technical (standard indicators):
        rsi_14                          RSI on 1m close
        bb_pos                          Bollinger Band position (20m window)
        dist_200m_ma                    Distance from 200-bar moving average

    Target:
        log_ret_fwd_5m      5-minute forward log return (training target)
        log_ret_fwd_15m     15-minute forward log return (for eval)
        target_direction    {1=up, 0=flat, -1=down} based on fwd_5m threshold

Usage:
    python features.py                  # Compute for all symbols
    python features.py --symbol LINKUSDT
    python features.py --target-mins 15  # Use 15m forward return as target
"""

import argparse
from pathlib import Path

import numpy as np
import polars as pl

DATA_DIR = Path(__file__).parent / "data"
SYMBOLS = [
    "LINKUSDT", "ADAUSDT", "ATOMUSDT",
    "SOLUSDT", "AVAXUSDT", "DOTUSDT", "NEARUSDT", "INJUSDT",
]

# Feature columns fed into the RL observation space
FEATURE_COLS = [
    # Microstructure
    "order_flow_proxy", "tfi", "spread_proxy",
    "vol_imbalance_5m", "vol_imbalance_30m",
    # Returns
    "log_ret_1m", "log_ret_5m", "log_ret_15m", "log_ret_30m", "log_ret_60m",
    # Momentum
    "mom_10m", "mom_30m", "mom_60m", "mom_240m",
    # Volatility
    "vol_10m", "vol_30m", "vol_60m", "vol_ratio", "atr_14",
    # Volume
    "vol_ratio_vs_avg_30m", "vol_ratio_vs_avg_60m",
    # Technical
    "rsi_14", "bb_pos", "dist_200m_ma",
]


def compute_microstructure(df: pl.DataFrame) -> pl.DataFrame:
    """
    Derive microstructure features from OHLCV taker volume.

    taker_buy_volume / volume gives fraction of volume that was market buys
    — a proxy for Order Flow Imbalance (OFI). Values > 0.5 indicate buying pressure.
    """
    df = df.with_columns([
        # OFI proxy: centered at 0 (positive = buy pressure, negative = sell pressure)
        (pl.col("taker_buy_volume") / (pl.col("volume") + 1e-10) - 0.5).alias("order_flow_proxy"),
        # Trade Flow Imbalance: signed volume
        (
            (2 * pl.col("taker_buy_volume") - pl.col("volume"))
            / (pl.col("volume") + 1e-10)
        ).alias("tfi"),
        # Spread proxy from high-low range
        ((pl.col("high") - pl.col("low")) / (pl.col("close") + 1e-10)).alias("spread_proxy"),
    ])

    # Rolling OFI imbalance (smoothed over 5m and 30m)
    df = df.with_columns([
        pl.col("order_flow_proxy").rolling_mean(5).alias("vol_imbalance_5m"),
        pl.col("order_flow_proxy").rolling_mean(30).alias("vol_imbalance_30m"),
    ])
    return df


def compute_log_returns(df: pl.DataFrame) -> pl.DataFrame:
    """Log returns at multiple horizons."""
    horizons = [1, 5, 15, 30, 60]
    exprs = []
    for h in horizons:
        exprs.append(
            (pl.col("close") / pl.col("close").shift(h)).log().alias(f"log_ret_{h}m")
        )
    return df.with_columns(exprs)


def compute_momentum(df: pl.DataFrame) -> pl.DataFrame:
    """Price momentum (log-return) over multiple lookbacks."""
    windows = [10, 30, 60, 240]
    exprs = [
        (pl.col("close") / pl.col("close").shift(w)).log().alias(f"mom_{w}m")
        for w in windows
    ]
    return df.with_columns(exprs)


def compute_volatility(df: pl.DataFrame) -> pl.DataFrame:
    """Realized volatility from 1m log returns. ATR for range-based vol."""
    df = df.with_columns([
        pl.col("log_ret_1m").rolling_std(10).alias("vol_10m"),
        pl.col("log_ret_1m").rolling_std(30).alias("vol_30m"),
        pl.col("log_ret_1m").rolling_std(60).alias("vol_60m"),
    ])
    df = df.with_columns(
        (pl.col("vol_10m") / (pl.col("vol_60m") + 1e-10)).alias("vol_ratio")
    )

    # ATR (14-bar)
    df = df.with_columns([
        (pl.col("high") - pl.col("low")).alias("hl"),
        (pl.col("high") - pl.col("close").shift(1)).abs().alias("hpc"),
        (pl.col("low") - pl.col("close").shift(1)).abs().alias("lpc"),
    ])
    df = df.with_columns(
        pl.max_horizontal("hl", "hpc", "lpc").alias("true_range")
    )
    df = df.with_columns(
        pl.col("true_range").rolling_mean(14).alias("atr_14")
    )
    return df.drop(["hl", "hpc", "lpc", "true_range"])


def compute_volume_features(df: pl.DataFrame) -> pl.DataFrame:
    """Volume ratio vs rolling average."""
    df = df.with_columns([
        pl.col("volume").rolling_mean(30).alias("vol_avg_30m"),
        pl.col("volume").rolling_mean(60).alias("vol_avg_60m"),
    ])
    df = df.with_columns([
        (pl.col("volume") / (pl.col("vol_avg_30m") + 1)).alias("vol_ratio_vs_avg_30m"),
        (pl.col("volume") / (pl.col("vol_avg_60m") + 1)).alias("vol_ratio_vs_avg_60m"),
    ])
    return df.drop(["vol_avg_30m", "vol_avg_60m"])


def compute_rsi(df: pl.DataFrame, period: int = 14) -> pl.DataFrame:
    """RSI using Wilder's EWM smoothing (alpha = 1/period)."""
    alpha = 1.0 / period
    df = df.with_columns([
        pl.when(pl.col("log_ret_1m") > 0).then(pl.col("log_ret_1m")).otherwise(0.0).alias("gain"),
        pl.when(pl.col("log_ret_1m") < 0).then(-pl.col("log_ret_1m")).otherwise(0.0).alias("loss"),
    ])
    df = df.with_columns([
        pl.col("gain").ewm_mean(alpha=alpha, adjust=False).alias("avg_gain"),
        pl.col("loss").ewm_mean(alpha=alpha, adjust=False).alias("avg_loss"),
    ])
    df = df.with_columns(
        (100 - 100 / (1 + pl.col("avg_gain") / (pl.col("avg_loss") + 1e-10))).alias("rsi_14")
    )
    return df.drop(["gain", "loss", "avg_gain", "avg_loss"])


def compute_bollinger_position(df: pl.DataFrame, period: int = 20) -> pl.DataFrame:
    """Bollinger Band position: (close - MA) / (2 * std). Range ~ [-1, 1]."""
    df = df.with_columns([
        pl.col("close").rolling_mean(period).alias("ma_20m"),
        pl.col("close").rolling_std(period).alias("std_20m"),
    ])
    df = df.with_columns(
        ((pl.col("close") - pl.col("ma_20m")) / (2 * pl.col("std_20m") + 1e-10)).alias("bb_pos")
    )
    return df.drop(["ma_20m", "std_20m"])


def compute_price_levels(df: pl.DataFrame) -> pl.DataFrame:
    """Distance from 200-bar moving average."""
    df = df.with_columns(
        pl.col("close").rolling_mean(200).alias("ma_200m")
    )
    df = df.with_columns(
        (pl.col("close") / (pl.col("ma_200m") + 1e-10) - 1).alias("dist_200m_ma")
    )
    return df.drop("ma_200m")


def compute_target(df: pl.DataFrame, target_mins: int = 5) -> pl.DataFrame:
    """
    Forward log return as the primary target.
    Also compute a discrete direction target for classification diagnostics.

    direction = +1 if fwd return > +fee, -1 if < -fee, 0 otherwise.
    Fee threshold: 0.075% round-trip (Bybit perp worst-case taker).
    """
    fee_threshold = 0.00075  # 0.075% round-trip

    fwd_col = f"log_ret_fwd_{target_mins}m"
    df = df.with_columns(
        (pl.col("close").shift(-target_mins) / pl.col("close")).log().alias(fwd_col)
    )

    # Always keep 5m and 15m targets
    if target_mins != 5:
        df = df.with_columns(
            (pl.col("close").shift(-5) / pl.col("close")).log().alias("log_ret_fwd_5m")
        )
    if target_mins != 15:
        df = df.with_columns(
            (pl.col("close").shift(-15) / pl.col("close")).log().alias("log_ret_fwd_15m")
        )

    # Discrete direction (profitable after fees)
    df = df.with_columns(
        pl.when(pl.col("log_ret_fwd_5m") > fee_threshold).then(1)
        .when(pl.col("log_ret_fwd_5m") < -fee_threshold).then(-1)
        .otherwise(0)
        .alias("target_direction")
    )
    return df


def resample_to_Nm(df: pl.DataFrame, n: int = 5) -> pl.DataFrame:
    """
    Resample 1-minute OHLCV to N-minute bars using Polars group_by_dynamic.

    For N=5:  1.54M rows → 308K rows — 5× less noise, fees matter less
    For N=15: 1.54M rows → 103K rows — much cleaner signal, still intraday

    volume: sum (all volume in the window)
    taker_buy_volume: sum (preserves OFI accuracy)
    quote_volume: sum
    n_trades: sum
    open: first, high: max, low: min, close: last
    """
    if n == 1:
        return df  # No resampling needed

    return (
        df.sort("datetime")
        .group_by_dynamic("datetime", every=f"{n}m")
        .agg([
            pl.col("open").first(),
            pl.col("high").max(),
            pl.col("low").min(),
            pl.col("close").last(),
            pl.col("volume").sum(),
            pl.col("quote_volume").sum(),
            pl.col("n_trades").sum(),
            pl.col("taker_buy_volume").sum(),
            pl.col("taker_buy_quote_volume").sum(),
        ])
        .sort("datetime")
    )


def build_features(symbol: str, target_mins: int = 5, resample_mins: int = 1) -> pl.DataFrame:
    """Load OHLCV and compute all features. Returns the feature DataFrame."""
    in_path = DATA_DIR / f"ohlcv_{symbol}.parquet"
    if not in_path.exists():
        raise FileNotFoundError(f"OHLCV not found: {in_path}. Run data_pull.py first.")

    print(f"  Loading {in_path}...")
    df = pl.read_parquet(in_path).sort("datetime")
    print(f"    {len(df):,} rows | {df['datetime'].min()} → {df['datetime'].max()}")

    if resample_mins > 1:
        print(f"  Resampling 1m → {resample_mins}m bars...")
        df = resample_to_Nm(df, n=resample_mins)
        print(f"    {len(df):,} rows after resampling")

    print("  Computing log returns...")
    df = compute_log_returns(df)

    print("  Computing microstructure features...")
    df = compute_microstructure(df)

    print("  Computing momentum...")
    df = compute_momentum(df)

    print("  Computing volatility...")
    df = compute_volatility(df)

    print("  Computing volume features...")
    df = compute_volume_features(df)

    print("  Computing RSI...")
    df = compute_rsi(df)

    print("  Computing Bollinger Band position...")
    df = compute_bollinger_position(df)

    print("  Computing price levels...")
    df = compute_price_levels(df)

    print(f"  Computing {target_mins}m forward return target...")
    df = compute_target(df, target_mins=target_mins)

    # Drop rows with insufficient lookback (first ~240 bars per segment)
    initial_len = len(df)
    df = df.filter(pl.col("mom_240m").is_not_null())
    dropped = initial_len - len(df)
    print(f"  Dropped {dropped:,} rows with insufficient lookback (kept {len(df):,})")

    return df


def main():
    parser = argparse.ArgumentParser(description="Compute DRL features from 1-minute OHLCV")
    parser.add_argument("--symbol", type=str, default=None,
                        help="Single symbol (e.g. LINKUSDT). Default: all SYMBOLS")
    parser.add_argument("--target-mins", type=int, default=5,
                        help="Forward return horizon in minutes for primary target (default: 5)")
    parser.add_argument("--resample", type=int, default=1,
                        help="Resample 1m data to N-minute bars before computing features (default: 1 = no resample)")
    args = parser.parse_args()

    DATA_DIR.mkdir(exist_ok=True)
    symbols = [args.symbol] if args.symbol else SYMBOLS

    for symbol in symbols:
        print(f"\n{'='*50}")
        print(f"Computing features for {symbol}...")
        df = build_features(symbol, target_mins=args.target_mins, resample_mins=args.resample)

        suffix = f"_{args.resample}m" if args.resample > 1 else ""
        out_path = DATA_DIR / f"features_{symbol}{suffix}.parquet"
        df.write_parquet(out_path, compression="snappy")
        print(f"  Saved to {out_path}")
        print(f"  Shape: {df.shape}")
        print(f"  Columns: {df.columns}")

        # Feature null counts
        feature_nulls = df.select([
            pl.col(c).is_null().sum().alias(c)
            for c in FEATURE_COLS if c in df.columns
        ])
        print(f"  Feature null counts:\n{feature_nulls}")


if __name__ == "__main__":
    main()
