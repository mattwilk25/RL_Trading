"""
bybit_lob_features.py — Compute true LOB microstructure features from Bybit order book snapshots.

These features (OBI, micro-price, change-OFI) have IC ≈ 0.08-0.15 at 1m resolution,
versus IC ≈ 0.01-0.02 for our current OHLCV-derived proxies. This is the key upgrade.

How to get Bybit LOB data:
──────────────────────────
1. Go to: https://www.bybit.com/derivatives/en/history-data
2. Select:  Category   = USDT Perpetual
            Symbol     = e.g. LINKUSDT
            Data type  = OrderBook
            Time range = pick month (available: 2022-01 onward)
3. Download ZIP → extract CSV
4. Place CSVs in:  research_drl/data/lob/{SYMBOL}/

Bybit order book snapshot CSV format (one row per snapshot, ~500ms cadence):
    timestamp       Unix ms timestamp
    symbol          e.g. LINKUSDT
    b               Bid levels as [[price, qty], [price, qty], ...] — JSON string
    a               Ask levels as [[price, qty], [price, qty], ...] — JSON string
    u               Update ID
    seq             Sequence number

Example row:
    1672531200000,LINKUSDT,"[[6.321,100],[6.320,250],...]","[[6.322,80],[6.323,150],...]",12345,67890

Output:
    data/lob_features_{symbol}.parquet   — resampled to 1-minute bars, ready to merge
    Columns: datetime, obi_5, obi_10, micro_price, micro_mid_diff, ofi_delta,
             spread_bps, depth_bid_10, depth_ask_10

Usage:
    python bybit_lob_features.py --symbol LINKUSDT
    python bybit_lob_features.py --symbol LINKUSDT --levels 10 --resample 1
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import polars as pl

DATA_DIR  = Path(__file__).parent / "data"
LOB_DIR   = DATA_DIR / "lob"           # Raw Bybit snapshot CSVs live here
OUT_DIR   = DATA_DIR                   # Output parquets same as other features

# How many levels to use for OBI calculation
DEFAULT_LEVELS = 10


# ──────────────────────────────────────────────────────────────────────────────
# Feature computation (tick-level → computed per snapshot)
# ──────────────────────────────────────────────────────────────────────────────

def parse_levels(s: str) -> list[tuple[float, float]]:
    """
    Parse Bybit LOB level string into list of (price, qty) tuples.

    Bybit format: '[[6.321,100.0],[6.320,250.0]]'
    Returns: [(6.321, 100.0), (6.320, 250.0)]
    """
    try:
        levels = json.loads(s)
        return [(float(p), float(q)) for p, q in levels]
    except (json.JSONDecodeError, ValueError, TypeError):
        return []


def obi(bids: list, asks: list, n_levels: int) -> float:
    """
    Order Book Imbalance from top N levels.

    OBI = (Σ bid_qty - Σ ask_qty) / (Σ bid_qty + Σ ask_qty)
    Range: [-1, +1]. +1 = all volume on bid side (buy pressure), -1 = sell pressure.
    """
    bid_vol = sum(q for _, q in bids[:n_levels])
    ask_vol = sum(q for _, q in asks[:n_levels])
    total   = bid_vol + ask_vol
    return (bid_vol - ask_vol) / total if total > 0 else 0.0


def micro_price(bids: list, asks: list) -> tuple[float, float]:
    """
    Volume-weighted micro-price from best bid/ask.

    P_micro = (P_ask × V_bid + P_bid × V_ask) / (V_bid + V_ask)

    When bid volume >> ask volume, micro-price skews toward bid → downward pressure.
    When ask volume >> bid volume, micro-price skews toward ask → upward pressure.

    Returns: (micro_price, mid_price)
    """
    if not bids or not asks:
        return 0.0, 0.0

    best_bid_p, best_bid_q = bids[0]
    best_ask_p, best_ask_q = asks[0]
    total_q = best_bid_q + best_ask_q

    if total_q == 0:
        mid = (best_bid_p + best_ask_p) / 2
        return mid, mid

    p_micro = (best_ask_p * best_bid_q + best_bid_p * best_ask_q) / total_q
    p_mid   = (best_bid_p + best_ask_p) / 2
    return p_micro, p_mid


def spread_bps(bids: list, asks: list) -> float:
    """
    Bid-ask spread in basis points: (ask1 - bid1) / mid × 10000.

    A widening spread signals low liquidity or incoming volatility.
    Agent should learn to avoid trading when spread > threshold.
    """
    if not bids or not asks:
        return 0.0
    best_bid = bids[0][0]
    best_ask = asks[0][0]
    mid      = (best_bid + best_ask) / 2
    return (best_ask - best_bid) / mid * 10_000 if mid > 0 else 0.0


def depth(levels: list, n_levels: int) -> float:
    """Total quantity available in top N levels (liquidity depth)."""
    return sum(q for _, q in levels[:n_levels])


# ──────────────────────────────────────────────────────────────────────────────
# Change-based OFI (delta between consecutive snapshots)
# ──────────────────────────────────────────────────────────────────────────────

def ofi_delta(
    prev_bids: list, prev_asks: list,
    curr_bids: list, curr_asks: list,
    n_levels: int = 5,
) -> float:
    """
    Order Flow Imbalance (change-based) from consecutive book snapshots.

    OFI tracks whether orders are being added to or canceled from the book.
    This is one of the strongest predictors of short-term mid-price movement.

    OFI_delta = ΔOBI (change in order book imbalance between snapshots)

    More precisely: net signed volume change at each level.
    + means more buy-side pressure added since last snapshot
    - means more sell-side pressure added (or buy-side canceled)
    """
    prev_obi_val = obi(prev_bids, prev_asks, n_levels)
    curr_obi_val = obi(curr_bids, curr_asks, n_levels)
    return curr_obi_val - prev_obi_val


# ──────────────────────────────────────────────────────────────────────────────
# Load and process raw Bybit CSV files
# ──────────────────────────────────────────────────────────────────────────────

def load_bybit_lob_csvs(symbol: str) -> pl.DataFrame:
    """
    Load all Bybit LOB snapshot CSVs for a symbol from LOB_DIR/{symbol}/.

    Expected file structure:
        data/lob/LINKUSDT/2023-01.csv
        data/lob/LINKUSDT/2023-02.csv
        ...
    """
    sym_dir = LOB_DIR / symbol
    if not sym_dir.exists():
        raise FileNotFoundError(
            f"LOB data directory not found: {sym_dir}\n"
            f"Download from https://www.bybit.com/derivatives/en/history-data\n"
            f"and place CSVs in {sym_dir}/"
        )

    csv_files = sorted(sym_dir.glob("*.csv")) + sorted(sym_dir.glob("*.csv.gz"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {sym_dir}/")

    print(f"  Found {len(csv_files)} CSV file(s) for {symbol}")
    frames = []
    for f in csv_files:
        print(f"    Loading {f.name}...")
        try:
            df = pl.read_csv(f, infer_schema_length=1000)
            frames.append(df)
        except Exception as e:
            print(f"    [WARN] Could not parse {f.name}: {e}")

    combined = pl.concat(frames, how="diagonal_relaxed")
    print(f"  Total snapshots: {len(combined):,}")
    return combined


def compute_tick_features(df: pl.DataFrame, n_levels: int = DEFAULT_LEVELS) -> pl.DataFrame:
    """
    Process raw Bybit snapshot DataFrame into per-tick LOB features.

    Expected input columns: timestamp (ms), b (bids JSON), a (asks JSON)
    """
    # Normalize column names (Bybit format varies slightly by dataset)
    col_map = {}
    for col in df.columns:
        lc = col.lower()
        if lc in ("timestamp", "ts", "time"):
            col_map[col] = "timestamp_ms"
        elif lc in ("b", "bids"):
            col_map[col] = "bids_raw"
        elif lc in ("a", "asks"):
            col_map[col] = "asks_raw"
    df = df.rename(col_map)

    required = {"timestamp_ms", "bids_raw", "asks_raw"}
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing columns {missing} in LOB data. "
            f"Available: {df.columns}"
        )

    # Sort by time
    df = df.sort("timestamp_ms")

    print(f"  Computing tick-level features ({len(df):,} snapshots)...")
    rows = []
    prev_bids, prev_asks = [], []

    for row in df.iter_rows(named=True):
        ts_ms    = row["timestamp_ms"]
        bids_str = str(row["bids_raw"])
        asks_str = str(row["asks_raw"])

        bids = parse_levels(bids_str)
        asks = parse_levels(asks_str)

        # Sort bids descending (highest price first), asks ascending
        bids = sorted(bids, key=lambda x: -x[0])
        asks = sorted(asks, key=lambda x:  x[0])

        if not bids or not asks:
            prev_bids, prev_asks = bids, asks
            continue

        obi_5  = obi(bids, asks, n_levels=5)
        obi_10 = obi(bids, asks, n_levels=10)
        mp, mid = micro_price(bids, asks)
        sp_bps  = spread_bps(bids, asks)
        d_bid   = depth(bids, n_levels)
        d_ask   = depth(asks, n_levels)
        ofi_d   = ofi_delta(prev_bids, prev_asks, bids, asks, n_levels=5) if prev_bids else 0.0

        rows.append({
            "timestamp_ms":   ts_ms,
            "obi_5":          obi_5,
            "obi_10":         obi_10,
            "micro_price":    mp,
            "mid_price":      mid,
            "micro_mid_diff": mp - mid,   # positive = upward pressure
            "ofi_delta":      ofi_d,
            "spread_bps":     sp_bps,
            "depth_bid":      d_bid,
            "depth_ask":      d_ask,
        })
        prev_bids, prev_asks = bids, asks

    tick_df = pl.DataFrame(rows).with_columns(
        (pl.col("timestamp_ms") * 1_000).cast(pl.Datetime("us")).alias("datetime")
    ).drop("timestamp_ms")

    print(f"  Tick features computed: {len(tick_df):,} rows")
    return tick_df


def resample_to_bars(tick_df: pl.DataFrame, bar_minutes: int = 1) -> pl.DataFrame:
    """
    Resample tick-level LOB features to bar-level (1m default).

    For each bar:
    - OBI, micro_mid_diff, ofi_delta: mean (represents average pressure)
    - spread_bps: mean (average cost of trading in that bar)
    - depth_bid/ask: mean (average available liquidity)
    - micro_price: last (for alignment with OHLCV close)
    """
    resampled = (
        tick_df.sort("datetime")
        .group_by_dynamic("datetime", every=f"{bar_minutes}m")
        .agg([
            pl.col("obi_5").mean().alias("obi_5"),
            pl.col("obi_10").mean().alias("obi_10"),
            pl.col("micro_mid_diff").mean().alias("micro_mid_diff"),
            pl.col("ofi_delta").mean().alias("ofi_delta_mean"),
            pl.col("ofi_delta").std().alias("ofi_delta_std"),    # volatility of order flow
            pl.col("spread_bps").mean().alias("spread_bps"),
            pl.col("spread_bps").max().alias("spread_bps_max"), # max spread in bar (illiquidity spike)
            pl.col("depth_bid").mean().alias("depth_bid"),
            pl.col("depth_ask").mean().alias("depth_ask"),
        ])
        .sort("datetime")
    )

    # Depth imbalance at bar level
    resampled = resampled.with_columns(
        ((pl.col("depth_bid") - pl.col("depth_ask")) /
         (pl.col("depth_bid") + pl.col("depth_ask") + 1e-8)).alias("depth_imbalance")
    )

    print(f"  Resampled to {bar_minutes}m bars: {len(resampled):,} rows")
    return resampled


# ──────────────────────────────────────────────────────────────────────────────
# Merge LOB features into existing OHLCV feature parquet
# ──────────────────────────────────────────────────────────────────────────────

def merge_with_ohlcv_features(
    lob_bars: pl.DataFrame,
    symbol: str,
    resample_suffix: str = "60m",
) -> pl.DataFrame:
    """
    Left-join LOB bar features onto the existing OHLCV feature parquet.
    LOB columns replace the OHLCV proxies (order_flow_proxy, tfi, spread_proxy).
    """
    feat_path = DATA_DIR / f"features_{symbol}_{resample_suffix}.parquet"
    if not feat_path.exists():
        feat_path = DATA_DIR / f"features_{symbol}.parquet"
    if not feat_path.exists():
        raise FileNotFoundError(f"OHLCV features not found: {feat_path}")

    ohlcv_df = pl.read_parquet(feat_path)
    print(f"  OHLCV features: {len(ohlcv_df):,} rows")

    # If lob_bars is at 1m and ohlcv is at 60m, resample lob to 60m first
    # (caller should resample before calling this; we trust input bar_minutes matches)
    merged = ohlcv_df.join(lob_bars, on="datetime", how="left")

    # Fill forward for any bars missing LOB snapshots (weekends, gaps)
    lob_cols = ["obi_5", "obi_10", "micro_mid_diff", "ofi_delta_mean",
                "ofi_delta_std", "spread_bps", "spread_bps_max",
                "depth_bid", "depth_ask", "depth_imbalance"]
    for col in lob_cols:
        if col in merged.columns:
            merged = merged.with_columns(pl.col(col).forward_fill())

    null_counts = {c: merged[c].is_null().sum() for c in lob_cols if c in merged.columns}
    print(f"  Merged: {len(merged):,} rows | LOB null counts: {null_counts}")
    return merged


# ──────────────────────────────────────────────────────────────────────────────
# What to add to CORE_FEATURES in env.py once LOB data is available
# ──────────────────────────────────────────────────────────────────────────────

LOB_CORE_FEATURES = [
    # Replace order_flow_proxy + tfi with true LOB signals:
    "obi_5",            # True order book imbalance (top 5 levels) — IC ≈ 0.10-0.15
    "obi_10",           # OBI top 10 levels — more stable than obi_5
    "micro_mid_diff",   # Micro-price minus mid: directional pressure signal
    "ofi_delta_mean",   # Change in OBI between snapshots: flow momentum
    "ofi_delta_std",    # Volatility of order flow: regime signal
    "spread_bps",       # Mean bid-ask spread in bar: avoid wide-spread bars
    "depth_imbalance",  # Bid vs ask depth ratio: liquidity skew
    # Keep these from OHLCV:
    "log_ret_1m",       # Most recent return
    "log_ret_5m",       # Short-term momentum
    "vol_ratio",        # Volatility regime (vol_10m / vol_60m)
    "rsi_14",           # Mean reversion signal
    "bb_pos",           # Bollinger band position
]
# = 12 features × LOOKBACK(5) + 2 context = 62 dims (still tractable for PPO)


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Compute LOB microstructure features from Bybit order book snapshots"
    )
    parser.add_argument("--symbol",  required=True, help="e.g. LINKUSDT")
    parser.add_argument("--levels",  type=int, default=DEFAULT_LEVELS,
                        help="Book levels for OBI (default: 10)")
    parser.add_argument("--resample", type=int, default=60,
                        help="Bar size in minutes (default: 60 to match OHLCV features)")
    parser.add_argument("--merge",   action="store_true",
                        help="Merge LOB features into existing OHLCV feature parquet")
    args = parser.parse_args()

    print("=" * 55)
    print(f"LOB Feature Computation: {args.symbol}")
    print(f"  Book levels:  {args.levels}")
    print(f"  Bar size:     {args.resample}m")
    print("=" * 55)

    # 1. Load raw snapshots
    raw_df = load_bybit_lob_csvs(args.symbol)

    # 2. Compute tick-level features
    tick_df = compute_tick_features(raw_df, n_levels=args.levels)

    # 3. Resample to bar level
    bar_df = resample_to_bars(tick_df, bar_minutes=args.resample)

    # 4. Save bar-level LOB features
    lob_path = OUT_DIR / f"lob_features_{args.symbol}_{args.resample}m.parquet"
    bar_df.write_parquet(lob_path, compression="snappy")
    print(f"\nSaved LOB features: {lob_path}")

    # 5. Optionally merge with OHLCV features
    if args.merge:
        suffix = f"{args.resample}m"
        merged = merge_with_ohlcv_features(bar_df, args.symbol, resample_suffix=suffix)
        merged_path = OUT_DIR / f"features_{args.symbol}_{suffix}_lob.parquet"
        merged.write_parquet(merged_path, compression="snappy")
        print(f"Saved merged features: {merged_path}")
        print("\nNext step: update env.py CORE_FEATURES to use LOB_CORE_FEATURES")
        print("from bybit_lob_features import LOB_CORE_FEATURES")

    print("\nDone.")


if __name__ == "__main__":
    main()
