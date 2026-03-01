"""
data_pull.py — Download historical OHLCV klines from Binance Data Vision (free).

Downloads 1-minute klines for mid-cap crypto perpetual futures pairs.
Binance Data Vision provides data back to 2017 — ideal for DRL training.

Usage:
    python data_pull.py                          # Download all pairs, all years
    python data_pull.py --symbol LINKUSDT --years 2 # Last 2 years only
    python data_pull.py --symbol ADAUSDT          # Single pair

Output: data/ohlcv_{symbol}.parquet
    Columns: open_time, open, high, low, close, volume, quote_volume,
             n_trades, taker_buy_volume, taker_buy_quote_volume

Data source: https://data.binance.vision/
    - Free, no authentication needed
    - Goes back to 2017 for major pairs
    - 1-minute bars for perpetual futures (USDM)

Why Binance and not Bybit?
    - Binance Data Vision provides complete free OHLCV history
    - Bybit provides LOB (order book) snapshots but no OHLCV history API
    - For the DRL PoC, OHLCV + derived microstructure features is sufficient
    - Real LOB data (Bybit) can be added later as a feature enrichment step
"""

import argparse
import io
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import requests

DATA_DIR = Path(__file__).parent / "data"

# Mid-cap crypto targets (market cap $1B–$20B, high liquidity on Bybit perps)
# 8 symbols across DeFi, L1, L2, storage sectors — diverse market regimes
SYMBOLS = [
    "LINKUSDT",   # Chainlink — DeFi oracle, strong institutional flow
    "ADAUSDT",    # Cardano — academic/retail community
    "ATOMUSDT",   # Cosmos — IBC hub, governance-heavy
    "SOLUSDT",    # Solana — high throughput, distinct vol regime
    "AVAXUSDT",   # Avalanche — DeFi hub, institutional flows
    "DOTUSDT",    # Polkadot — parachain governance, slower price action
    "NEARUSDT",   # NEAR Protocol — mid-cap L1
    "INJUSDT",    # Injective — high momentum, derivatives-native
]

# Binance Data Vision base URL for USDM perpetual futures 1m klines
BASE_URL = "https://data.binance.vision/data/futures/um/monthly/klines"

KLINE_COLS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "n_trades",
    "taker_buy_volume", "taker_buy_quote_volume", "ignore",
]

KEEP_COLS = [
    "open_time", "open", "high", "low", "close", "volume",
    "quote_volume", "n_trades", "taker_buy_volume", "taker_buy_quote_volume",
]


def download_monthly_klines(symbol: str, year: int, month: int) -> pl.DataFrame | None:
    """Download one month of 1-minute klines from Binance Data Vision."""
    month_str = f"{month:02d}"
    filename = f"{symbol}-1m-{year}-{month_str}.zip"
    url = f"{BASE_URL}/{symbol}/1m/{filename}"

    try:
        resp = requests.get(url, timeout=30)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()

        # Unzip in-memory
        with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
            csv_name = z.namelist()[0]
            with z.open(csv_name) as f:
                raw = f.read().decode("utf-8")

        # Parse CSV — skip any header row (Binance sometimes includes one)
        lines = [
            line.split(",") for line in raw.strip().split("\n")
            if line and line[0].isdigit()  # Timestamp lines start with digits
        ]
        df = pl.DataFrame(
            {col: [row[i] for row in lines] for i, col in enumerate(KLINE_COLS)},
        )

        # Type casting
        df = df.select(KEEP_COLS).with_columns([
            pl.col("open_time").cast(pl.Int64),
            pl.col("open").cast(pl.Float64),
            pl.col("high").cast(pl.Float64),
            pl.col("low").cast(pl.Float64),
            pl.col("close").cast(pl.Float64),
            pl.col("volume").cast(pl.Float64),
            pl.col("quote_volume").cast(pl.Float64),
            pl.col("n_trades").cast(pl.Int64),
            pl.col("taker_buy_volume").cast(pl.Float64),
            pl.col("taker_buy_quote_volume").cast(pl.Float64),
        ]).with_columns(
            # Convert millisecond timestamp to datetime
            (pl.col("open_time") * 1_000).cast(pl.Datetime("us")).alias("datetime"),
        ).drop("open_time")

        return df

    except requests.RequestException as e:
        print(f"  [WARN] {symbol} {year}-{month_str}: {e}")
        return None


def download_symbol(symbol: str, n_years: int = 3) -> pl.DataFrame:
    """Download the last N years of 1-minute klines for a symbol."""
    now = datetime.utcnow()
    frames = []

    # Build (year, month) list going back n_years
    months = []
    dt = now.replace(day=1)
    for _ in range(n_years * 12):
        months.append((dt.year, dt.month))
        dt = (dt - timedelta(days=1)).replace(day=1)

    months = sorted(months)  # oldest first

    print(f"  Downloading {len(months)} months for {symbol}...")
    for year, month in months:
        df = download_monthly_klines(symbol, year, month)
        if df is not None:
            frames.append(df)
            print(f"    {year}-{month:02d}: {len(df):,} rows")

    if not frames:
        raise RuntimeError(f"No data downloaded for {symbol}")

    combined = pl.concat(frames).sort("datetime").unique("datetime")
    print(f"  Total: {len(combined):,} rows | {combined['datetime'].min()} → {combined['datetime'].max()}")
    return combined


def main():
    parser = argparse.ArgumentParser(description="Download Binance futures OHLCV klines")
    parser.add_argument("--symbol", type=str, default=None,
                        help="Single symbol (e.g. LINKUSDT). Default: all SYMBOLS")
    parser.add_argument("--years", type=int, default=3,
                        help="How many years of history to pull (default: 3)")
    args = parser.parse_args()

    DATA_DIR.mkdir(exist_ok=True)
    symbols = [args.symbol] if args.symbol else SYMBOLS

    for symbol in symbols:
        out_path = DATA_DIR / f"ohlcv_{symbol}.parquet"
        print(f"\n{'='*50}")
        print(f"Downloading {symbol} ({args.years} years)...")
        df = download_symbol(symbol, n_years=args.years)
        df.write_parquet(out_path, compression="snappy")
        print(f"Saved to {out_path}")

        # Sanity check
        print(f"  Shape: {df.shape}")
        print(f"  Null close prices: {df['close'].is_null().sum()}")
        print(df.tail(3))


if __name__ == "__main__":
    main()
