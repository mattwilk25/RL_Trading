"""
enrich_lob.py — Add macro context features to an existing LOB parquet.

Downloads BTC 1m OHLCV from Binance Data Vision klines and computes:
    btc_1m_ret     BTC 1-minute log return (immediate macro momentum)
    btc_5m_ret     BTC 5-minute log return (short-horizon macro momentum)
    rsi_14         RSI-14 on LINK 15s close (SMA method, ~3.5 min)
    dist_vwap      Distance from daily session VWAP (mean-reversion anchor)
    atr_14_norm    ATR-14 / close — normalised intrabar volatility
    vol_adj_ticks  n_ticks / vol_20 — activity intensity vs vol regime (exotic OFI proxy)
    sin_hour       sin(2π × hour / 24) — time-of-day encoding
    cos_hour       cos(2π × hour / 24) — time-of-day encoding

Rationale:
    The 15s LOB features capture micro-structure. But the agent also needs
    "macro eyes" to contextualize noise. If BTC is crashing, an OBI spike
    on LINK means something different than in a quiet bull market.
    Time-of-day features capture session-level liquidity patterns
    (low at 3am UTC, high at 15:00 UTC NYSE open).

Usage:
    python enrich_lob.py
    python enrich_lob.py --input lob_LINKUSDT_15s.parquet
    python enrich_lob.py --input lob_LINKUSDT_15s.parquet --output lob_LINKUSDT_15s_enriched.parquet
"""

import argparse
import io
import time
import zipfile
from pathlib import Path

import numpy as np
import polars as pl
import requests

DATA_DIR = Path(__file__).parent / "data"

BTC_URL = "https://data.binance.vision/data/futures/um/monthly/klines/BTCUSDT/1m"


# ---------------------------------------------------------------------------
# BTC OHLCV download
# ---------------------------------------------------------------------------

def download_btc_month(year: int, month: int) -> pl.DataFrame | None:
    """
    Download BTCUSDT 1m OHLCV for one calendar month from Binance Data Vision.

    Returns DataFrame with columns [datetime, close] or None on 404.
    """
    date_str = f"{year}-{month:02d}"
    url = f"{BTC_URL}/BTCUSDT-1m-{date_str}.zip"

    try:
        resp = requests.get(url, timeout=60)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()

        with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
            with z.open(z.namelist()[0]) as f:
                raw_bytes = f.read()

        # Klines CSV has no header; columns are positional.
        # Read open_time as Utf8 first to filter any stray header rows safely.
        col_names = [
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "count",
            "taker_buy_volume", "taker_buy_quote_volume", "ignore",
        ]
        df = pl.read_csv(
            io.BytesIO(raw_bytes),
            has_header=False,
            new_columns=col_names,
            schema_overrides={"open_time": pl.Utf8},
            ignore_errors=True,
        )
        # Filter out any header-looking rows (open_time should be a 13-digit ms timestamp)
        df = df.filter(pl.col("open_time").str.len_chars() >= 10)

        df = df.with_columns([
            pl.col("open_time").cast(pl.Int64),
            pl.col("close").cast(pl.Float64),
        ]).with_columns([
            pl.from_epoch("open_time", time_unit="ms").dt.cast_time_unit("us").alias("datetime"),
        ]).select(["datetime", "close"])

        return df if len(df) >= 100 else None

    except Exception:
        return None


def fetch_btc_ohlcv(start_year: int, start_month: int,
                    end_year: int, end_month: int) -> pl.DataFrame:
    """Download all BTC 1m monthly files for the given range."""
    frames = []
    year, month = start_year, start_month

    while (year, month) <= (end_year, end_month):
        print(f"  BTC {year}-{month:02d}...", end=" ", flush=True)
        df = download_btc_month(year, month)
        if df is not None:
            frames.append(df)
            print(f"OK ({len(df):,} rows)")
        else:
            print("SKIP (404)")
        month += 1
        if month > 12:
            month = 1
            year += 1
        time.sleep(0.1)

    if not frames:
        raise RuntimeError("No BTC OHLCV data could be downloaded")

    return pl.concat(frames).sort("datetime").unique("datetime", keep="first")


# ---------------------------------------------------------------------------
# Feature computation
# ---------------------------------------------------------------------------

def compute_btc_features(btc_df: pl.DataFrame) -> pl.DataFrame:
    """Compute 1m and 5m log returns on BTC close prices."""
    return (
        btc_df.sort("datetime")
        .with_columns([
            (pl.col("close") / pl.col("close").shift(1)).log().alias("btc_1m_ret"),
            (pl.col("close") / pl.col("close").shift(5)).log().alias("btc_5m_ret"),
        ])
        .select(["datetime", "btc_1m_ret", "btc_5m_ret"])
        .drop_nulls()
    )


def compute_rsi(log_ret: pl.Series, period: int = 14) -> pl.Series:
    """RSI using Wilder's SMA approximation (SMA over period bars)."""
    delta = log_ret - log_ret.shift(1)
    gain = delta.clip(lower_bound=0.0)
    loss = (-delta).clip(lower_bound=0.0)
    avg_gain = gain.rolling_mean(window_size=period)
    avg_loss = loss.rolling_mean(window_size=period)
    rs = avg_gain / (avg_loss + 1e-10)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def add_enrichment_features(df: pl.DataFrame, btc_features: pl.DataFrame) -> pl.DataFrame:
    """
    Merge BTC macro features and compute LINK-specific enrichment features.
    Returns DataFrame with all original columns plus new enrichment columns.
    """
    # -- BTC features (backward join: each LINK bar gets most recent BTC 1m bar) --
    df = df.sort("datetime").join_asof(
        btc_features.sort("datetime"),
        on="datetime",
        strategy="backward",
    )

    # -- RSI-14 on LINK 15s close --
    rsi_series = compute_rsi(df["log_ret"], period=14)
    df = df.with_columns(rsi_series.alias("rsi_14"))

    # -- Session VWAP (daily reset, n_ticks as volume proxy) --
    # Typical price = (high + low + close) / 3
    df = df.with_columns([
        pl.col("datetime").dt.date().alias("_sess"),
        ((pl.col("high") + pl.col("low") + pl.col("close")) / 3 * pl.col("n_ticks")).alias("_tp_vol"),
    ]).with_columns([
        (
            pl.col("_tp_vol").cum_sum().over("_sess") /
            pl.col("n_ticks").cum_sum().over("_sess")
        ).alias("vwap"),
    ]).with_columns([
        ((pl.col("close") - pl.col("vwap")) / (pl.col("vwap") + 1e-10)).alias("dist_vwap"),
    ]).drop(["_sess", "_tp_vol"])

    # -- ATR-14 normalised (14-bar EWM of intrabar range, scaled by close) --
    # At 15s, (high - low) ≈ intrabar price movement + spread noise.
    # ATR-14 = ~3.5 min volatility proxy; normalised by close removes price level.
    df = df.with_columns([
        (pl.col("high") - pl.col("low")).alias("_hl_range"),
    ]).with_columns([
        pl.col("_hl_range").ewm_mean(span=14).alias("_atr_14"),
    ]).with_columns([
        (pl.col("_atr_14") / (pl.col("close") + 1e-10)).alias("atr_14_norm"),
    ]).drop(["_hl_range", "_atr_14"])

    # -- Volatility-adjusted tick count (exotic OFI-style feature) --
    # n_ticks / vol_20 captures activity intensity relative to the vol regime.
    # Spike in ticks during a quiet vol period → genuine order flow surge (high signal).
    # Same tick count during high vol → noise (normalised down by vol).
    df = df.with_columns([
        (pl.col("n_ticks") / (pl.col("vol_20") + 1e-10)).alias("vol_adj_ticks"),
    ])

    # -- Time-of-day encoding (24-hour cycle) --
    df = df.with_columns([
        (
            pl.col("datetime").dt.hour().cast(pl.Float64) +
            pl.col("datetime").dt.minute().cast(pl.Float64) / 60.0 +
            pl.col("datetime").dt.second().cast(pl.Float64) / 3600.0
        ).alias("_hour_frac"),
    ]).with_columns([
        (pl.col("_hour_frac") * 2.0 * np.pi / 24.0).alias("_hour_rad"),
    ]).with_columns([
        pl.col("_hour_rad").sin().alias("sin_hour"),
        pl.col("_hour_rad").cos().alias("cos_hour"),
    ]).drop(["_hour_frac", "_hour_rad"])

    return df


# ---------------------------------------------------------------------------
# Main enrichment pipeline
# ---------------------------------------------------------------------------

def enrich(input_path: Path, output_path: Path) -> None:
    """Load LOB parquet, add enrichment features, save enriched parquet."""
    print(f"\nLoading {input_path.name}...")
    df = pl.read_parquet(input_path).sort("datetime")
    print(f"  {len(df):,} bars | {df['datetime'].min()} → {df['datetime'].max()}")

    start_dt = df["datetime"].min()
    end_dt   = df["datetime"].max()

    print("\nDownloading BTC 1m OHLCV...")
    btc_raw = fetch_btc_ohlcv(
        start_dt.year, start_dt.month,
        end_dt.year,   end_dt.month,
    )
    print(f"  BTC total: {len(btc_raw):,} 1m bars")

    btc_features = compute_btc_features(btc_raw)

    print("\nComputing enrichment features...")
    df = add_enrichment_features(df, btc_features)

    # Drop rows with nulls in new columns (RSI needs 14 bars; BTC join may miss edges)
    new_cols = ["btc_1m_ret", "btc_5m_ret", "rsi_14", "dist_vwap", "atr_14_norm", "vol_adj_ticks", "sin_hour", "cos_hour"]
    n_before = len(df)
    df = df.drop_nulls(new_cols)
    n_dropped = n_before - len(df)
    if n_dropped:
        print(f"  Dropped {n_dropped:,} rows with nulls in new columns")

    output_path.parent.mkdir(exist_ok=True)
    df.write_parquet(output_path, compression="snappy")
    size_mb = output_path.stat().st_size / 1024 / 1024

    print(f"\n{'='*55}")
    print(f"Enriched parquet saved: {output_path.name}")
    print(f"  Rows: {len(df):,}")
    print(f"  Size: {size_mb:.1f} MB")
    print(f"  New:  {new_cols}")
    print(f"  All cols: {df.columns}")
    print(f"\nNext step:")
    print(f"  conda run -n trading python research_drl/train.py \\")
    print(f"    --symbol LINKUSDT --resample 15s_enriched --lob \\")
    print(f"    --train-start 2023-05-16 --timesteps 5000000")


def main():
    parser = argparse.ArgumentParser(
        description="Enrich LOB parquet with BTC macro and technical features"
    )
    parser.add_argument(
        "--input", type=str, default="lob_LINKUSDT_15s.parquet",
        help="Input parquet filename (relative to data/) or absolute path",
    )
    parser.add_argument(
        "--output", type=str, default="lob_LINKUSDT_15s_enriched.parquet",
        help="Output parquet filename (relative to data/) or absolute path",
    )
    args = parser.parse_args()

    input_path  = Path(args.input)  if Path(args.input).is_absolute()  else DATA_DIR / args.input
    output_path = Path(args.output) if Path(args.output).is_absolute() else DATA_DIR / args.output

    enrich(input_path, output_path)


if __name__ == "__main__":
    main()
