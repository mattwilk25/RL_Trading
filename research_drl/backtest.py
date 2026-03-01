"""
backtest.py — Deterministic sequential evaluation of a trained PPO agent.

Unlike train.py (which samples random episodes for validation), this runs the
agent sequentially over the entire held-out test period — no random starts,
no overlapping windows. This is the honest out-of-sample test.

Usage:
    python backtest.py --symbol LINKUSDT                   # Backtest on 2025 data
    python backtest.py --model data/models/ppo_fold3.zip  # Use specific fold model
    python backtest.py --all-symbols                       # Run on all 3 symbols

Output:
    Prints per-symbol metrics table
    Saves equity curves to data/equity_{symbol}.parquet
    Saves report to data/backtest_report_drl.txt
"""

import argparse
from pathlib import Path

import numpy as np
import polars as pl
from stable_baselines3 import PPO

from env import CryptoTradingEnv, EPISODE_LEN, LOOKBACK
from features import FEATURE_COLS

DATA_DIR = Path(__file__).parent / "data"
MODELS_DIR = DATA_DIR / "models"
SYMBOLS = ["LINKUSDT", "ADAUSDT", "ATOMUSDT"]

# Backtest the 2025 period (or whatever is most recent held-out)
TEST_START = "2025-01-01"


def run_sequential_backtest(
    model: PPO,
    df: pl.DataFrame,
    test_start: str = TEST_START,
    initial_capital: float = 10_000.0,
) -> pl.DataFrame:
    """
    Run the agent sequentially (bar by bar) over the test period.

    The agent takes actions at every bar. No episode resets — it runs
    continuously from test_start to end of data. This is the only honest
    way to evaluate a sequential trading strategy.
    """
    # Filter to test period
    test_df = df.filter(pl.col("datetime") >= pl.lit(test_start)).sort("datetime")
    if len(test_df) < LOOKBACK + 100:
        raise ValueError(f"Insufficient test data after {test_start}: {len(test_df)} bars")

    # Build env in evaluation mode (no random starts)
    # We'll manually step through instead of using Gymnasium episode structure
    feature_cols = [c for c in FEATURE_COLS if c in test_df.columns]
    closes = test_df["close"].to_numpy().astype(np.float64)
    datetimes = test_df["datetime"].to_list()

    # Build full env on test_df for feature normalization
    env = CryptoTradingEnv(test_df, training=False)
    obs, _ = env.reset()

    records = []
    capital = initial_capital
    position = 0
    entry_price = 0.0
    peak_capital = initial_capital

    cost_pct = env.cost_pct
    n_steps = len(closes) - LOOKBACK - 1

    for step in range(n_steps):
        bar_idx = LOOKBACK + step
        current_price = closes[bar_idx]
        current_dt = datetimes[bar_idx]

        # Agent decision
        action, _ = model.predict(obs, deterministic=True)
        action = int(action)
        new_position = action - 1  # {0→-1, 1→0, 2→1}

        trade_cost = 0.0
        realized_pnl = 0.0

        if new_position != position:
            # Close existing
            if position != 0:
                raw_pnl = position * (current_price / entry_price - 1)
                trade_cost = cost_pct
                realized_pnl = raw_pnl - trade_cost
                capital *= (1 + realized_pnl)

            # Open new
            if new_position != 0:
                entry_price = current_price
                trade_cost += cost_pct / 2
                capital *= (1 - cost_pct / 2)
            else:
                entry_price = 0.0

            position = new_position

        # Unrealized PnL for this bar
        next_bar = bar_idx + 1
        if next_bar < len(closes):
            next_price = closes[next_bar]
        else:
            next_price = current_price
        upnl = position * (next_price / current_price - 1) if position != 0 else 0.0

        if capital > peak_capital:
            peak_capital = capital

        records.append({
            "datetime": current_dt,
            "close": current_price,
            "action": action,
            "position": position,
            "capital": capital * (1 + upnl),  # Mark to market
            "realized_pnl": realized_pnl,
            "trade_cost": trade_cost,
        })

        # Step the env to get next observation
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break

    return pl.DataFrame(records).sort("datetime")


def compute_metrics(equity_df: pl.DataFrame, initial_capital: float) -> dict:
    """Compute performance metrics from equity curve."""
    capitals = equity_df["capital"].to_numpy()
    returns = np.diff(capitals) / capitals[:-1]
    returns = returns[~np.isnan(returns)]

    if len(returns) == 0:
        return {}

    total_return = capitals[-1] / initial_capital - 1
    n_years = len(returns) / 525_600  # 1-minute bars per year
    cagr = (1 + total_return) ** (1 / n_years) - 1 if n_years > 0 else 0

    sharpe = returns.mean() / (returns.std() + 1e-10) * np.sqrt(525_600)
    downside = returns[returns < 0]
    sortino_denom = np.std(downside) + 1e-10
    sortino = returns.mean() / sortino_denom * np.sqrt(525_600)

    running_max = np.maximum.accumulate(capitals)
    max_dd = ((capitals - running_max) / running_max).min()

    calmar = cagr / abs(max_dd) if abs(max_dd) > 0 else 0
    win_rate = (returns > 0).mean()

    n_trades = (equity_df["realized_pnl"].abs() > 0).sum()
    total_costs = equity_df["trade_cost"].sum()

    return {
        "total_return_pct": total_return * 100,
        "cagr_pct": cagr * 100,
        "sharpe_annualized": sharpe,
        "sortino_annualized": sortino,
        "calmar_ratio": calmar,
        "max_drawdown_pct": max_dd * 100,
        "win_rate_pct": win_rate * 100,
        "n_trades": int(n_trades),
        "total_costs_pct": total_costs * 100,
        "final_capital": capitals[-1],
        "n_bars": len(returns),
    }


def print_report(symbol: str, metrics: dict, model_path: str) -> str:
    lines = [
        "=" * 60,
        f"DRL BACKTEST REPORT — {symbol}",
        "=" * 60,
        f"  Model:          {model_path}",
        f"  Test period:    {TEST_START} → end",
        f"  Bars:           {metrics.get('n_bars', 0):,} (1-minute)",
        f"  Trades:         {metrics.get('n_trades', 0)}",
        "",
        "  RETURNS",
        f"  Total return:   {metrics.get('total_return_pct', 0):+.2f}%",
        f"  CAGR:           {metrics.get('cagr_pct', 0):+.2f}%",
        "",
        "  RISK-ADJUSTED",
        f"  Sharpe (1m):    {metrics.get('sharpe_annualized', 0):.3f}   (target: > 0.5)",
        f"  Sortino:        {metrics.get('sortino_annualized', 0):.3f}",
        f"  Calmar:         {metrics.get('calmar_ratio', 0):.3f}",
        "",
        "  RISK",
        f"  Max drawdown:   {metrics.get('max_drawdown_pct', 0):.1f}%  (target: < 30%)",
        f"  Win rate:       {metrics.get('win_rate_pct', 0):.1f}%",
        f"  Total costs:    {metrics.get('total_costs_pct', 0):.3f}%",
        "",
    ]

    sharpe = metrics.get("sharpe_annualized", 0)
    max_dd = metrics.get("max_drawdown_pct", 0)
    if sharpe > 0.5 and max_dd > -30:
        lines += ["  RESULT: GO ✓", "  Agent meets PoC criteria."]
    else:
        lines += ["  RESULT: NO-GO ✗"]
        if sharpe <= 0.5:
            lines.append(f"  Sharpe {sharpe:.3f} < 0.5")
        if max_dd <= -30:
            lines.append(f"  Max drawdown {max_dd:.1f}% < -30%")

    lines.append("=" * 60)
    report = "\n".join(lines)
    print(report)
    return report


def main():
    parser = argparse.ArgumentParser(description="Sequential backtest of trained PPO agent")
    parser.add_argument("--symbol", type=str, default=None,
                        help="Single symbol to backtest (default: all SYMBOLS)")
    parser.add_argument("--model", type=str, default=None,
                        help="Path to .zip model (default: data/models/ppo_final.zip)")
    parser.add_argument("--all-symbols", action="store_true",
                        help="Run on all symbols (default if no --symbol given)")
    parser.add_argument("--test-start", type=str, default=TEST_START,
                        help=f"Test period start date (default: {TEST_START})")
    args = parser.parse_args()

    symbols = [args.symbol] if args.symbol else SYMBOLS

    model_path = args.model or str(MODELS_DIR / "ppo_final.zip")
    if not Path(model_path).exists():
        # Fall back to last fold model
        for fold in range(3, 0, -1):
            fold_path = MODELS_DIR / f"ppo_fold{fold}.zip"
            if fold_path.exists():
                model_path = str(fold_path)
                break
        else:
            print("No model found. Run train.py first.")
            return

    print(f"Loading model from {model_path}...")
    model = PPO.load(model_path)

    all_reports = []
    for symbol in symbols:
        feat_path = DATA_DIR / f"features_{symbol}.parquet"
        if not feat_path.exists():
            print(f"  Skipping {symbol} — features not found ({feat_path})")
            continue

        print(f"\nBacktesting {symbol}...")
        df = pl.read_parquet(feat_path).sort("datetime")

        try:
            equity_df = run_sequential_backtest(model, df, test_start=args.test_start)
        except ValueError as e:
            print(f"  Skipping {symbol}: {e}")
            continue

        metrics = compute_metrics(equity_df, initial_capital=10_000.0)
        report = print_report(symbol, metrics, model_path)
        all_reports.append(report)

        equity_path = DATA_DIR / f"equity_{symbol}.parquet"
        equity_df.write_parquet(equity_path)
        print(f"Equity curve saved to {equity_path}")

    if all_reports:
        report_path = DATA_DIR / "backtest_report_drl.txt"
        with open(report_path, "w") as f:
            f.write("\n\n".join(all_reports))
        print(f"\nReport saved to {report_path}")


if __name__ == "__main__":
    main()
