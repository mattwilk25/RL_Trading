"""
data_pull.py — Download historical OHLCV data for 50 S&P 500 tickers via yfinance.

Usage:
    python data_pull.py              # Download all tickers, save to data/
    python data_pull.py --ticker AAPL  # Download a single ticker

Output: data/prices.parquet — a Polars DataFrame with columns:
    date, ticker, open, high, low, close, volume, adj_close
"""

import argparse
from pathlib import Path

import polars as pl
import yfinance as yf

def get_sp500_tickers() -> list[str]:
    """Return S&P 500 universe. Uses static list — reliable and fast."""
    return SP500_UNIVERSE


# ~400 S&P 500 constituents covering all 11 GICS sectors (as of 2024)
SP500_UNIVERSE = [
    # Information Technology
    "AAPL", "MSFT", "NVDA", "AVGO", "AMD", "ORCL", "CRM", "ADBE", "INTC", "QCOM",
    "TXN", "NOW", "INTU", "IBM", "MU", "AMAT", "LRCX", "KLAC", "ADI", "MCHP",
    "CDNS", "SNPS", "FTNT", "PANW", "CRWD", "ANSS", "EPAM", "KEYS", "ZBRA", "TER",
    "MPWR", "SWKS", "QRVO", "GLW", "HPQ", "NTAP", "WDC", "STX", "ENPH", "FSLR",
    # Communication Services
    "GOOGL", "META", "NFLX", "DIS", "CMCSA", "VZ", "T", "TMUS", "EA", "TTWO",
    "ATVI", "OMC", "IPG", "LYV", "FOXA", "PARA", "WBD", "NWSA", "MTCH", "ZM",
    # Consumer Discretionary
    "AMZN", "TSLA", "HD", "MCD", "NKE", "SBUX", "TGT", "LOW", "BKNG", "YUM",
    "CMG", "ORLY", "AZO", "BBY", "ETSY", "EBAY", "GM", "F", "APTV", "RL",
    "HLT", "MAR", "RCL", "CCL", "NCLH", "DRI", "MHK", "PHM", "DHI", "LEN",
    "TOL", "NVR", "POOL", "ULTA", "VFC", "PVH", "TPR", "GPS", "LKQ", "TSCO",
    # Consumer Staples
    "WMT", "PG", "KO", "PEP", "COST", "PM", "MO", "CL", "GIS", "KMB",
    "MDLZ", "KHC", "HSY", "K", "CPB", "SJM", "CAG", "MKC", "CHD", "CLX",
    "EL", "COTY", "HRL", "TSN", "ADM", "BG", "SYY", "USFD", "PFGC", "KR",
    # Health Care
    "UNH", "JNJ", "LLY", "ABBV", "MRK", "TMO", "ABT", "DHR", "BMY", "AMGN",
    "GILD", "REGN", "ISRG", "SYK", "ZBH", "MDT", "BSX", "EW", "BAX", "BDX",
    "IQV", "CRL", "IQLT", "DGX", "LH", "HUM", "CVS", "CI", "ELV", "MOH",
    "CNC", "HCA", "THC", "UHS", "HSIC", "PDCO", "MCK", "ABC", "CAH", "VTRS",
    "BIIB", "ALXN", "VRTX", "INCY", "SGEN", "EXAS", "HOLX", "TECH", "IDXX", "ALGN",
    # Financials
    "JPM", "BAC", "GS", "MS", "WFC", "BLK", "AXP", "COF", "SCHW", "USB",
    "BK", "PNC", "TFC", "MTB", "FITB", "RF", "KEY", "HBAN", "CFG", "CMA",
    "ZION", "PBCT", "SIVB", "EWBC", "FRC", "WAL", "TCBI", "CATY", "BOKF", "SNV",
    "CB", "AIG", "MET", "PRU", "AFL", "ALL", "PGR", "TRV", "HIG", "LNC",
    "UNM", "GNW", "SFG", "FG", "FNF", "FAF", "LPLA", "RJF", "AMTD", "IBKR",
    "ICE", "CME", "CBOE", "NDAQ", "MKTX", "MSCI", "SPGI", "MCO", "VRSK", "BR",
    # Industrials
    "CAT", "DE", "HON", "GE", "RTX", "UNP", "BA", "LMT", "MMM", "EMR",
    "ITW", "PH", "ETN", "ROK", "AME", "FTV", "XYL", "CARR", "OTIS", "TT",
    "JCI", "ALLE", "IR", "GNRC", "HUBB", "AOS", "MAS", "SWK", "GWW", "FAST",
    "WSO", "MSC", "GGG", "PNR", "RRX", "TDG", "SPR", "HWM", "TXT", "HII",
    "NOC", "GD", "L3", "HEI", "DRS", "LDOS", "SAIC", "CACI", "BAH", "MANT",
    "FDX", "UPS", "CHRW", "XPO", "JBHT", "LSTR", "KNX", "SAIA", "WERN", "ARCB",
    "CSX", "NSC", "CNI", "CP", "WAB", "TRN", "GBX",
    # Energy
    "XOM", "CVX", "COP", "SLB", "EOG", "PSX", "VLO", "MPC", "OXY", "PXD",
    "DVN", "FANG", "HAL", "BKR", "MRO", "APA", "HES", "EQT", "OVV", "CTRA",
    "LNG", "CQP", "AM", "MPLX", "WES", "KMI", "ET", "EPD", "MMP", "PAA",
    # Materials
    "LIN", "APD", "ECL", "DD", "NEM", "FCX", "NUE", "STLD", "RS", "CMC",
    "ALB", "SQM", "LTHM", "MP", "CF", "MOS", "ICL", "FMC", "PPG", "SHW",
    "RPM", "AXTA", "EMN", "HUN", "OLN", "CE", "LYB", "WLK", "TROX", "IP",
    # Real Estate
    "AMT", "PLD", "CCI", "EQIX", "PSA", "DLR", "WELL", "VTR", "PEAK", "HR",
    "HST", "PK", "RHP", "SHO", "AHT", "O", "NNN", "SPG", "MAC", "BXP",
    # Utilities
    "NEE", "DUK", "SO", "D", "AEP", "EXC", "XEL", "SRE", "PCG", "ED",
    "EIX", "PEG", "FE", "ETR", "PPL", "CMS", "NI", "WEC", "ES", "AWK",
]

# Default universe
UNIVERSE = SP500_UNIVERSE

DATA_DIR = Path(__file__).parent / "data"
PRICES_PATH = DATA_DIR / "prices.parquet"
START_DATE = "2020-01-01"
END_DATE = "2025-01-01"


def download_batch(tickers: list[str], start: str, end: str) -> pl.DataFrame | None:
    """
    Download a batch of tickers in one yfinance call (much faster than individual calls).
    Returns a long-format Polars DataFrame.
    """
    try:
        raw = yf.download(
            tickers,
            start=start,
            end=end,
            auto_adjust=True,
            progress=False,
            group_by="ticker",
        )
        if raw.empty:
            return None

        # yfinance batch download returns MultiIndex columns: (field, ticker)
        frames = []
        for ticker in tickers:
            try:
                if ticker in raw.columns.get_level_values(0):
                    t_df = raw[ticker].copy().reset_index()
                elif (len(tickers) == 1):
                    # Single ticker — no MultiIndex
                    t_df = raw.copy().reset_index()
                else:
                    continue

                t_df.columns = [c.lower() for c in t_df.columns]
                t_df["ticker"] = ticker
                # Standardize close/open/high/low/volume
                col_map = {c: c.split()[0] for c in t_df.columns if c not in ("date", "ticker")}
                t_df = t_df.rename(columns=col_map)
                keep = [c for c in ["date", "ticker", "open", "high", "low", "close", "volume"]
                        if c in t_df.columns]
                t_df = t_df[keep].dropna(subset=["close"])
                if len(t_df) > 0:
                    frames.append(pl.from_pandas(t_df).with_columns([
                        pl.col("date").cast(pl.Date),
                        # Normalize volume to Float64 to avoid Int64/Float64 concat errors
                        pl.col("volume").cast(pl.Float64),
                        pl.col("open").cast(pl.Float64),
                        pl.col("high").cast(pl.Float64),
                        pl.col("low").cast(pl.Float64),
                        pl.col("close").cast(pl.Float64),
                    ]))
            except Exception:
                continue

        return pl.concat(frames, how="diagonal") if frames else None

    except Exception as e:
        print(f"  [ERROR] Batch download failed: {e}")
        return None


def download_all(tickers: list[str], start: str, end: str, batch_size: int = 50) -> pl.DataFrame:
    """
    Download all tickers in batches and return a combined DataFrame.
    Batch downloads are ~10x faster than individual calls.
    """
    # Deduplicate
    tickers = list(dict.fromkeys(tickers))
    frames = []
    n_batches = (len(tickers) + batch_size - 1) // batch_size

    for i in range(0, len(tickers), batch_size):
        batch = tickers[i:i + batch_size]
        batch_num = i // batch_size + 1
        print(f"Downloading batch {batch_num}/{n_batches} ({len(batch)} tickers)...")
        df = download_batch(batch, start, end)
        if df is not None:
            frames.append(df)
        else:
            print(f"  [WARN] Batch {batch_num} returned no data")

    if not frames:
        raise RuntimeError("No data downloaded. Check your internet connection and ticker list.")

    combined = pl.concat(frames, how="diagonal").sort(["ticker", "date"])
    n_tickers = combined["ticker"].n_unique()
    print(f"\nDownloaded {n_tickers}/{len(tickers)} tickers")
    print(f"Date range: {combined['date'].min()} to {combined['date'].max()}")
    print(f"Total rows: {len(combined):,}")
    return combined


def main():
    parser = argparse.ArgumentParser(description="Download OHLCV data for PoC universe")
    parser.add_argument("--ticker", type=str, default=None, help="Download a single ticker only")
    parser.add_argument("--start", type=str, default=START_DATE, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, default=END_DATE, help="End date (YYYY-MM-DD)")
    parser.add_argument("--output", type=str, default=str(PRICES_PATH), help="Output Parquet path")
    args = parser.parse_args()

    DATA_DIR.mkdir(exist_ok=True)
    output_path = Path(args.output)

    if args.ticker:
        tickers = [args.ticker]
    else:
        tickers = get_sp500_tickers()

    print(f"Downloading {len(tickers)} ticker(s) from {args.start} to {args.end}...")
    df = download_all(tickers, args.start, args.end)

    df.write_parquet(output_path, compression="snappy")
    print(f"\nSaved to {output_path}")

    # Quick sanity check
    print("\nSample data:")
    print(df.filter(pl.col("ticker") == tickers[0]).tail(5))


if __name__ == "__main__":
    main()
