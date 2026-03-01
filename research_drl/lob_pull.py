"""
lob_pull.py — Download Binance futures bookTicker data and compute true LOB features.

Binance Data Vision provides free best-bid/ask snapshots (~20ms cadence) for
all USDM futures pairs. No auth needed. Same CDN as our OHLCV klines.

BookTicker format (per row):
    update_id, best_bid_price, best_bid_qty, best_ask_price, best_ask_qty,
    transaction_time (ms), event_time (ms)

Features computed per bar:
    obi_1         Order book imbalance from best bid/ask level (mean over bar)
                  = (bid_qty - ask_qty) / (bid_qty + ask_qty) ∈ [-1, +1]
    obi_1_std     Within-bar OBI volatility (regime signal)
    micro_mid     Micro-price minus mid-price (directional pressure, mean over bar)
                  = (ask_p × bid_q + bid_p × ask_q) / (bid_q + ask_q) − mid
    spread_bps    Bid-ask spread in basis points (mean, max)
    ofi_delta     Change in OBI between consecutive ticks (order flow momentum, mean over bar)
    ofi_delta_std Within-bar OFI volatility
    n_ticks       Number of bookTicker updates in bar (activity proxy)
    close         Last mid-price in bar (for mark-to-market in env)
    high          Max ask price in bar (for slippage calc in env)
    low           Min bid price in bar (for slippage calc in env)
    log_ret       Log return: log(close / prev_close) — computed at bar level
    vol_20        20-bar rolling std of log_ret (realized vol)

Why 30-second bars?
    - At 60m, by the time a bar closes the OBI signal has already been arb'd away.
    - At 30s, you catch the market's reaction BEFORE arbitrageurs neutralise the imbalance.
    - 30s gives ~920K bars for 320 available days vs 7,653 at 60m — 120x more gradient signal.

Processing:
    - Downloads daily ZIPs one day at a time (21MB each, 1.6M rows)
    - Computes features in Polars (vectorized, no Python loops over rows)
    - Resamples to bar_secs-second bars in memory — raw data never written to disk
    - Accumulates resampled bars; computes bar-level log_ret and vol after all days merged
    - Output: data/lob_{symbol}_{bar_secs}s.parquet

Data availability: bookTicker for LINKUSDT futures exists from ~2023-05-16 onward.
    Start date before that will produce 404s which are silently skipped.

Usage:
    python lob_pull.py --symbol LINKUSDT --start 2023-05-16 --end 2024-03-30
    python lob_pull.py --symbol LINKUSDT --start 2023-05-16 --end 2024-03-30 --bar-secs 10
    python lob_pull.py --symbol LINKUSDT --start 2023-05-16 --end 2024-03-30 --bar-secs 60
"""

import argparse
import io
import time
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import requests

DATA_DIR = Path(__file__).parent / "data"
SYMBOLS = ["LINKUSDT"]

BASE_URL = "https://data.binance.vision/data/futures/um/daily/bookTicker"


def download_day(symbol: str, date: datetime) -> pl.DataFrame | None:
    """Download one day of bookTicker data. Returns raw tick DataFrame or None on 404."""
    date_str = date.strftime("%Y-%m-%d")
    url = f"{BASE_URL}/{symbol}/{symbol}-bookTicker-{date_str}.zip"

    try:
        resp = requests.get(url, timeout=30)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()

        with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
            with z.open(z.namelist()[0]) as f:
                raw_bytes = f.read()

        df = pl.read_csv(
            io.BytesIO(raw_bytes),
            has_header=True,
            schema_overrides={
                "update_id":        pl.Int64,
                "best_bid_price":   pl.Float64,
                "best_bid_qty":     pl.Float64,
                "best_ask_price":   pl.Float64,
                "best_ask_qty":     pl.Float64,
                "transaction_time": pl.Int64,
                "event_time":       pl.Int64,
            },
            ignore_errors=True,
        )
        return df if len(df) >= 100 else None

    except (requests.RequestException, zipfile.BadZipFile, Exception):
        return None


def compute_bar_features(df: pl.DataFrame, bar_secs: int = 30) -> pl.DataFrame:
    """
    Compute LOB features from raw bookTicker ticks and resample to bar_secs-second bars.

    Input:  raw bookTicker DataFrame (~1.6M rows per day at ~20ms cadence)
    Output: resampled bar DataFrame (~2,880 rows per day at 30s)

    Features per bar:
        obi_1        Mean OBI (bid_qty - ask_qty) / (bid_qty + ask_qty) — directional pressure
        obi_1_std    Within-bar OBI std — regime signal (high std = unstable book)
        micro_mid    Mean (micro_price - mid_price) — volume-weighted price skew
        spread_bps   Mean bid-ask spread in bps — liquidity/trading cost signal
        spread_bps_max  Max spread in bar — illiquidity spike detector
        ofi_delta    Mean OBI change between consecutive ticks — order flow momentum
        ofi_delta_std  Within-bar OFI std — flow volatility
        n_ticks      Tick count in bar — activity proxy
        close        Last mid-price in bar — for env mark-to-market
        high         Max ask price in bar — for env slippage (adverse fill on buy)
        low          Min bid price in bar — for env slippage (adverse fill on sell)
    """
    mid = (pl.col("best_bid_price") + pl.col("best_ask_price")) / 2
    total_qty = pl.col("best_bid_qty") + pl.col("best_ask_qty")

    tick = df.with_columns([
        pl.from_epoch("transaction_time", time_unit="ms").dt.cast_time_unit("us").alias("datetime"),
        ((pl.col("best_bid_qty") - pl.col("best_ask_qty")) / total_qty).alias("obi_1"),
        ((pl.col("best_ask_price") * pl.col("best_bid_qty") +
          pl.col("best_bid_price") * pl.col("best_ask_qty")) / total_qty - mid).alias("micro_mid"),
        ((pl.col("best_ask_price") - pl.col("best_bid_price")) / mid * 10_000).alias("spread_bps"),
    ]).with_columns([
        (pl.col("obi_1") - pl.col("obi_1").shift(1)).alias("ofi_delta"),
    ]).drop_nulls("ofi_delta")

    bars = (
        tick.sort("datetime")
        .group_by_dynamic("datetime", every=f"{bar_secs}s")
        .agg([
            pl.col("obi_1").mean(),
            pl.col("obi_1").std().alias("obi_1_std"),
            pl.col("micro_mid").mean(),
            pl.col("spread_bps").mean(),
            pl.col("spread_bps").max().alias("spread_bps_max"),
            pl.col("ofi_delta").mean(),
            pl.col("ofi_delta").std().alias("ofi_delta_std"),
            pl.len().alias("n_ticks"),
            # Price columns for env execution
            ((pl.col("best_bid_price") + pl.col("best_ask_price")) / 2).last().alias("close"),
            pl.col("best_ask_price").max().alias("high"),
            pl.col("best_bid_price").min().alias("low"),
        ])
        .sort("datetime")
    )
    return bars


def add_bar_level_features(df: pl.DataFrame, vol_window: int = 20) -> pl.DataFrame:
    """
    Add bar-level log returns and rolling volatility.
    Must be called after all days are concatenated (needs cross-day continuity).
    """
    df = df.with_columns([
        (pl.col("close") / pl.col("close").shift(1)).log().alias("log_ret"),
    ]).with_columns([
        pl.col("log_ret").rolling_std(window_size=vol_window).alias("vol_20"),
    ])
    return df


def download_symbol(symbol: str, start: datetime, end: datetime, bar_secs: int = 30) -> pl.DataFrame:
    """Download all available daily bookTicker files and return aggregated LOB bars."""
    all_bars = []
    day = start
    n_days = (end - start).days + 1
    n_ok = 0
    n_miss = 0

    print(f"  Downloading {n_days} days for {symbol} at {bar_secs}s bars...")

    while day <= end:
        raw = download_day(symbol, day)
        if raw is not None:
            bars = compute_bar_features(raw, bar_secs=bar_secs)
            all_bars.append(bars)
            n_ok += 1
            if n_ok % 30 == 0:
                print(f"    {day.date()} — {n_ok}/{n_days} ({n_ok/n_days*100:.0f}%)")
        else:
            n_miss += 1

        day += timedelta(days=1)
        time.sleep(0.05)  # Polite to Binance CDN

    if not all_bars:
        raise RuntimeError(f"No data for {symbol} in range {start.date()} → {end.date()}")

    combined = pl.concat(all_bars).sort("datetime")

    # Compute log_ret and vol_20 at bar level (needs full timeline)
    combined = add_bar_level_features(combined)

    # Drop initial rows where vol_20 is null (first 20 bars)
    combined = combined.drop_nulls("vol_20")

    print(f"  Done: {len(combined):,} bars | {n_ok} days, {n_miss} skipped")
    print(f"  Range: {combined['datetime'].min()} → {combined['datetime'].max()}")
    print(f"  Expected bars/day at {bar_secs}s: {86400 // bar_secs:,}")
    return combined


def main():
    parser = argparse.ArgumentParser(
        description="Download Binance bookTicker and compute LOB microstructure features"
    )
    parser.add_argument("--symbol", default="LINKUSDT")
    parser.add_argument("--start", default="2023-05-16",
                        help="Start date (bookTicker available from ~2023-05-16)")
    parser.add_argument("--end", default="2024-03-30",
                        help="End date (bookTicker available to ~2024-03-30 for LINKUSDT)")
    parser.add_argument("--bar-secs", type=int, default=30,
                        help="Bar size in seconds (default: 30). Try 10 or 60.")
    args = parser.parse_args()

    start = datetime.strptime(args.start, "%Y-%m-%d")
    end   = datetime.strptime(args.end,   "%Y-%m-%d")
    n_days = (end - start).days + 1
    expected_bars = n_days * 86400 // args.bar_secs

    print("=" * 55)
    print("Binance bookTicker LOB Download")
    print(f"  Symbol:    {args.symbol}")
    print(f"  Date:      {start.date()} → {end.date()} ({n_days} days)")
    print(f"  Bar size:  {args.bar_secs}s")
    print(f"  Expected:  ~{expected_bars:,} bars")
    print(f"  Download:  ~{n_days * 21 // 1024:.0f} GB compressed")
    print("=" * 55)

    DATA_DIR.mkdir(exist_ok=True)

    lob_df = download_symbol(args.symbol, start, end, bar_secs=args.bar_secs)

    out = DATA_DIR / f"lob_{args.symbol}_{args.bar_secs}s.parquet"
    lob_df.write_parquet(out, compression="snappy")
    size_mb = out.stat().st_size / 1024 / 1024
    print(f"\nSaved: {out}  ({size_mb:.1f} MB)")
    print(f"Columns: {lob_df.columns}")
    print(f"\nNext step:")
    print(f"  conda run -n trading python research_drl/train.py \\")
    print(f"    --symbol {args.symbol} --resample {args.bar_secs}s_lob --lob --train-start 2023-05-16")


if __name__ == "__main__":
    main()
