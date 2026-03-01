"""
backtest.py — Walk-forward honest backtest using fold-specific models.

Trains a separate LightGBM model for each walk-forward fold (trained only on
data prior to the validation window) and simulates portfolio performance on
the out-of-sample periods only. This is the ONLY honest way to backtest.

Usage:
    python backtest.py                    # Run honest walk-forward backtest
    python backtest.py --n-top 20         # Hold top N stocks

Prerequisites:
    - data/features.parquet (from features.py)

Output:
    Prints out-of-sample performance per fold and aggregate metrics.
    Saves equity curve to data/equity_curve.parquet
    Saves backtest report to data/backtest_report.txt

WHY NOT USE model_final.pkl:
    The final model is trained on ALL data. Backtesting it on any subset of that
    data gives massively inflated results (the model has memorized patterns from
    the test period). Always use fold-specific models for honest backtesting.
"""

import argparse
from datetime import date
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from dateutil.relativedelta import relativedelta

DATA_DIR = Path(__file__).parent / "data"
FEATURES_PATH = DATA_DIR / "features.parquet"
EQUITY_PATH = DATA_DIR / "equity_curve.parquet"
REPORT_PATH = DATA_DIR / "backtest_report.txt"

FEATURE_COLS = [
    "ret_1d", "ret_5d", "ret_21d", "ret_63d", "ret_126d", "ret_252d",
    "mom_12_1", "vol_21d", "vol_63d", "vol_ratio", "rsi_14", "bb_pos",
    "dist_52w_high", "dist_200d_ma", "vol_ratio_vs_avg",
    "rank_ret_21d", "rank_ret_63d", "rank_vol_21d", "rank_mom_12_1",
]
TARGET_COL = "target_rank"


def train_fold_model(df: pl.DataFrame, train_end: date) -> lgb.LGBMRegressor:
    """Train a LightGBM model on data strictly before train_end."""
    available = [c for c in FEATURE_COLS if c in df.columns]
    train = df.filter(
        pl.col("date") <= pl.lit(train_end)
    ).filter(pl.col(TARGET_COL).is_not_null()).filter(
        pl.all_horizontal([pl.col(c).is_not_null() for c in available])
    )
    X = train.select(available).to_numpy().astype(np.float32)
    y = train[TARGET_COL].to_numpy().astype(np.float32)

    model = lgb.LGBMRegressor(
        objective="regression", num_leaves=31, learning_rate=0.05,
        n_estimators=300, min_child_samples=30, subsample=0.8,
        colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=0.1,
        verbosity=-1, random_state=42,
    )
    model.fit(X, y, callbacks=[lgb.log_evaluation(0)])
    return model, available


def get_oos_signals(
    df: pl.DataFrame,
    model,
    feature_cols: list[str],
    val_start: date,
    val_end: date,
) -> pl.DataFrame:
    """Generate signals on the out-of-sample validation window."""
    val = df.filter(
        (pl.col("date") >= pl.lit(val_start)) & (pl.col("date") <= pl.lit(val_end))
    ).filter(pl.col("ret_252d").is_not_null())

    available = [c for c in feature_cols if c in val.columns]
    X = val.select(available).to_numpy().astype(np.float32)
    X = np.nan_to_num(X, nan=0.0)
    signals = model.predict(X)
    return val.with_columns(pl.Series("signal", signals)).select(
        ["date", "ticker", "close", "signal"]
    )

# Transaction cost model
COMMISSION_BPS = 5      # 5 bps for regulatory fees (Alpaca is commission-free)
SLIPPAGE_BPS = 10       # 10 bps one-way slippage (conservative for S&P 500 names)
COST_PER_TRADE_BPS = COMMISSION_BPS + SLIPPAGE_BPS  # 15 bps per trade, one-way




def run_backtest(
    signals_df: pl.DataFrame,
    n_top: int = 20,
    initial_capital: float = 350.0,
    rebalance_every_n_days: int = 5,
) -> pl.DataFrame:
    """
    Simulate a long-only equal-weighted portfolio of the top N stocks by signal.
    Rebalances every `rebalance_every_n_days` trading days.

    Returns an equity curve DataFrame with columns: date, portfolio_value, daily_return.
    """
    dates = signals_df["date"].unique().sort()
    portfolio_value = initial_capital
    cash = initial_capital
    positions: dict[str, float] = {}  # ticker -> shares held
    position_prices: dict[str, float] = {}  # ticker -> last known price

    equity_records = []
    prev_portfolio_value = initial_capital
    rebalance_counter = 0

    for i, current_date in enumerate(dates):
        # Today's prices and signals
        today = signals_df.filter(pl.col("date") == current_date)
        price_map = dict(zip(today["ticker"].to_list(), today["close"].to_list()))

        # Update position prices to today's close
        position_prices.update(price_map)

        # Compute portfolio value: cash + market value of all positions
        position_value = sum(
            shares * position_prices.get(ticker, 0)
            for ticker, shares in positions.items()
        )
        portfolio_value = cash + position_value

        # Rebalance: select new top N stocks
        should_rebalance = (rebalance_counter % rebalance_every_n_days == 0)
        if should_rebalance:
            # Get top N by signal score, requiring valid prices
            top_stocks = (
                today
                .filter(pl.col("signal").is_not_null() & pl.col("close").is_not_null())
                .sort("signal", descending=True)
                .head(n_top)
                ["ticker"]
                .to_list()
            )

            if top_stocks:
                target_set = set(top_stocks)
                current_set = set(positions.keys())

                sells = current_set - target_set
                buys = target_set - current_set

                # Sell positions we're exiting
                for ticker in sells:
                    if ticker in position_prices and positions[ticker] > 0:
                        price = position_prices[ticker]
                        shares = positions[ticker]
                        proceeds = shares * price * (1 - COST_PER_TRADE_BPS / 10_000)
                        cash += proceeds
                        del positions[ticker]

                # Target equal weight across all positions
                target_n = len(top_stocks)
                if target_n > 0:
                    target_per_position = portfolio_value / target_n

                    # Buy new positions
                    for ticker in buys:
                        if ticker in price_map and price_map[ticker] > 0:
                            price = price_map[ticker]
                            cost = target_per_position * (1 + COST_PER_TRADE_BPS / 10_000)
                            if cash >= cost:
                                shares = target_per_position / price
                                positions[ticker] = shares
                                cash -= cost

                    # Rebalance existing positions to target weight
                    for ticker in (target_set & current_set):
                        if ticker in price_map and price_map[ticker] > 0:
                            price = price_map[ticker]
                            current_value = positions[ticker] * price
                            diff = target_per_position - current_value
                            if abs(diff) > 0.01 * target_per_position:  # >1% drift
                                if diff > 0 and cash >= diff * (1 + COST_PER_TRADE_BPS / 10_000):
                                    additional_shares = diff / price
                                    positions[ticker] += additional_shares
                                    cash -= diff * (1 + COST_PER_TRADE_BPS / 10_000)
                                elif diff < 0:
                                    reduce_shares = (-diff) / price
                                    positions[ticker] = max(0, positions[ticker] - reduce_shares)
                                    cash += (-diff) * (1 - COST_PER_TRADE_BPS / 10_000)

        # Recompute portfolio value after rebalancing
        position_value = sum(
            shares * position_prices.get(ticker, 0)
            for ticker, shares in positions.items()
        )
        portfolio_value = cash + position_value

        daily_return = (portfolio_value / prev_portfolio_value - 1) if prev_portfolio_value > 0 else 0
        equity_records.append({
            "date": current_date,
            "portfolio_value": portfolio_value,
            "daily_return": daily_return,
            "n_positions": len(positions),
            "cash": cash,
        })

        prev_portfolio_value = portfolio_value
        rebalance_counter += 1

    return pl.DataFrame(equity_records).sort("date")


def compute_metrics(equity_df: pl.DataFrame, initial_capital: float) -> dict:
    """Compute annualized Sharpe, Sortino, Calmar, max drawdown, total return."""
    returns = equity_df["daily_return"].to_numpy()
    values = equity_df["portfolio_value"].to_numpy()

    # Remove first row (0 return) and any NaN
    returns = returns[1:]
    returns = returns[~np.isnan(returns)]

    if len(returns) == 0:
        return {}

    trading_days = 252
    mean_daily = np.mean(returns)
    std_daily = np.std(returns)
    downside = returns[returns < 0]

    sharpe = (mean_daily / (std_daily + 1e-10)) * np.sqrt(trading_days)
    sortino_denom = np.std(downside) + 1e-10
    sortino = (mean_daily / sortino_denom) * np.sqrt(trading_days)

    # Max drawdown
    running_max = np.maximum.accumulate(values)
    drawdowns = (values - running_max) / running_max
    max_dd = drawdowns.min()

    # Total return and annualized return
    total_return = values[-1] / initial_capital - 1
    n_years = len(returns) / trading_days
    cagr = (1 + total_return) ** (1 / n_years) - 1 if n_years > 0 else 0

    calmar = cagr / abs(max_dd) if abs(max_dd) > 0 else 0
    win_rate = (returns > 0).mean()

    return {
        "total_return_pct": total_return * 100,
        "cagr_pct": cagr * 100,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_drawdown_pct": max_dd * 100,
        "calmar_ratio": calmar,
        "win_rate_pct": win_rate * 100,
        "n_trading_days": len(returns),
        "final_value": values[-1],
    }


def print_report(metrics: dict, n_top: int, initial_capital: float) -> str:
    lines = [
        "=" * 55,
        "POC BACKTEST REPORT",
        "=" * 55,
        f"  Strategy:        Top-{n_top} long-only by ML signal",
        f"  Initial capital: ${initial_capital:,.2f}",
        f"  Final value:     ${metrics.get('final_value', 0):,.2f}",
        f"  Trading days:    {metrics.get('n_trading_days', 0)}",
        "",
        "  RETURNS",
        f"  Total return:    {metrics.get('total_return_pct', 0):+.1f}%",
        f"  CAGR:            {metrics.get('cagr_pct', 0):+.1f}%",
        "",
        "  RISK-ADJUSTED",
        f"  Sharpe ratio:    {metrics.get('sharpe_ratio', 0):.3f}   (target: > 0.8)",
        f"  Sortino ratio:   {metrics.get('sortino_ratio', 0):.3f}",
        f"  Calmar ratio:    {metrics.get('calmar_ratio', 0):.3f}",
        "",
        "  RISK",
        f"  Max drawdown:    {metrics.get('max_drawdown_pct', 0):.1f}%  (target: < 25%)",
        f"  Win rate:        {metrics.get('win_rate_pct', 0):.1f}%",
        "",
    ]

    sharpe = metrics.get("sharpe_ratio", 0)
    max_dd = metrics.get("max_drawdown_pct", 0)
    if sharpe > 0.8 and max_dd > -25:
        lines += ["  RESULT: GO ✓", "  Backtest meets PoC criteria."]
    else:
        lines += ["  RESULT: NO-GO ✗", "  Backtest does not meet PoC criteria."]
        if sharpe <= 0.8:
            lines.append(f"  Sharpe {sharpe:.3f} < 0.8")
        if max_dd <= -25:
            lines.append(f"  Max drawdown {max_dd:.1f}% worse than -25%")

    lines.append("=" * 55)
    report = "\n".join(lines)
    print(report)
    return report


def main():
    parser = argparse.ArgumentParser(description="Honest walk-forward backtest")
    parser.add_argument("--n-top", type=int, default=20, help="Number of long positions")
    parser.add_argument("--capital", type=float, default=350.0, help="Initial capital in USD")
    parser.add_argument("--rebalance-days", type=int, default=5, help="Rebalance every N trading days")
    args = parser.parse_args()

    DATA_DIR.mkdir(exist_ok=True)

    print(f"Loading features from {FEATURES_PATH}...")
    df = pl.read_parquet(FEATURES_PATH).sort(["ticker", "date"])
    print(f"  {len(df):,} rows, {df['ticker'].n_unique()} tickers")
    print(f"  Date range: {df['date'].min()} to {df['date'].max()}")

    # Walk-forward folds — same scheme as model.py
    folds = [
        (date(2020, 1, 1), date(2022, 12, 11), date(2023, 1, 1),  date(2023, 6, 30)),
        (date(2020, 1, 1), date(2023, 6, 10),  date(2023, 7, 1),  date(2023, 12, 31)),
        (date(2020, 1, 1), date(2023, 12, 11), date(2024, 1, 1),  date(2024, 6, 30)),
        (date(2020, 1, 1), date(2024, 6, 10),  date(2024, 7, 1),  date(2024, 12, 31)),
    ]

    all_signals: list[pl.DataFrame] = []
    for i, (_, train_end, val_start, val_end) in enumerate(folds, 1):
        print(f"\nFold {i}: Training up to {train_end}, validating {val_start} → {val_end}")
        model, feature_cols = train_fold_model(df, train_end)
        signals = get_oos_signals(df, model, feature_cols, val_start, val_end)
        print(f"  Generated {len(signals):,} signal rows")
        all_signals.append(signals)

    signals_df = pl.concat(all_signals).sort("date")
    print(f"\nTotal out-of-sample signal rows: {len(signals_df):,}")

    print(f"\nRunning portfolio simulation (top-{args.n_top}, capital=${args.capital:,.0f})...")
    equity_df = run_backtest(
        signals_df,
        n_top=args.n_top,
        initial_capital=args.capital,
        rebalance_every_n_days=args.rebalance_days,
    )

    metrics = compute_metrics(equity_df, args.capital)
    report = print_report(metrics, args.n_top, args.capital)

    equity_df.write_parquet(EQUITY_PATH)
    print(f"\nEquity curve saved to {EQUITY_PATH}")

    with open(REPORT_PATH, "w") as f:
        f.write(report)
    print(f"Report saved to {REPORT_PATH}")

    print("\nEquity curve tail:")
    print(equity_df.tail(5))


if __name__ == "__main__":
    main()
