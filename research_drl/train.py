"""
train.py — Train a PPO agent on crypto LOB data with walk-forward validation.

Walk-forward scheme (LOB folds, expanding window):
    Fold 1: Train May–Sep 2023   |  Validate Oct–Dec 2023
    Fold 2: Train May–Dec 2023   |  Validate Jan–Mar 2024

Parallel training via SubprocVecEnv (default: 8 envs).
Each env samples random 4-hour episodes from the training slice —
the "Flight Simulator" protocol: one episode may be a crash, the next
a rally. This prevents regime bias.

PPO hyperparameters (V2 — tuned for 15s LOB noise):
    n_steps=4096, batch_size=256, lr=3e-5, clip_range=0.1, gamma=0.999
    ent_coef: linear decay 0.01 → 0.001 (prevents premature convergence
    early on, forces selectivity near the end)

Evaluation metrics:
    Primary:   Profit Factor (gross gains / gross losses — avoids Sharpe distortion)
    Secondary: Avg Trade Duration (target: > 40 bars = 10 min at 15s bars)
    Tertiary:  Equity Curve R² (target: high = smooth, straight line up)
    Guard:     Annualised Sharpe, Max Drawdown, Win Rate

Go/No-Go:
    Profit Factor > 1.1 in both folds  →  GO (agent makes more than it loses)
    Avg Trade Duration > 40 bars       →  not chasing noise
    Max Drawdown < 30% in all folds    →  acceptable risk

Usage:
    python train.py                              # 5M steps, 8 envs, LOB folds
    python train.py --timesteps 1000000          # shorter run
    python train.py --n-envs 4                   # fewer parallel envs
    python train.py --resample 15s_enriched      # enriched LOB features
    python train.py --device cuda                # force GPU

Prerequisites:
    data/lob_LINKUSDT_15s_enriched.parquet  (run enrich_lob.py first)
    or
    data/lob_LINKUSDT_15s.parquet           (plain LOB, 9 features)
"""

from __future__ import annotations

import argparse
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import linregress
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from env import CryptoTradingEnv, MultiSymbolEnv

warnings.filterwarnings("ignore")

DATA_DIR   = Path(__file__).parent / "data"
MODELS_DIR = DATA_DIR / "models"
SYMBOLS    = ["LINKUSDT"]

# ---------------------------------------------------------------------------
# PPO hyperparameters — V2 (tuned for 15s LOB noise)
# ---------------------------------------------------------------------------
PPO_KWARGS = {
    "learning_rate":  3e-5,    # Slow and steady — prevents catastrophic policy shifts
    "n_steps":        4096,    # Large buffer: more stable gradients at 15s noise level
    "batch_size":     256,     # Larger batches smooth out 15s micro-noise
    "n_epochs":       10,
    "gamma":          0.999,   # High discount: value long-term trade survival
    "gae_lambda":     0.95,
    "clip_range":     0.1,     # Tight clipping: prevents destructive policy updates
    "vf_coef":        0.5,
    "max_grad_norm":  0.5,
    "policy_kwargs": {
        "net_arch": [{"pi": [256, 256], "vf": [256, 256]}],
    },
    "verbose": 0,
    # ent_coef is set dynamically as a decay schedule in run_walk_forward()
}

# ---------------------------------------------------------------------------
# Walk-forward fold definitions
# ---------------------------------------------------------------------------

# Standard folds (for OHLCV / 60m data): (train_end, val_start, val_end)
FOLDS = [
    (datetime(2023,  6, 30), datetime(2023,  7,  1), datetime(2023, 12, 31)),
    (datetime(2023, 12, 31), datetime(2024,  1,  1), datetime(2024,  6, 30)),
    (datetime(2024,  6, 30), datetime(2024,  7,  1), datetime(2024, 12, 31)),
]

# LOB folds — constrained by bookTicker availability (May 2023 – Mar 2024)
LOB_FOLDS = [
    (datetime(2023,  9, 30), datetime(2023, 10,  1), datetime(2023, 12, 31)),
    (datetime(2023, 12, 31), datetime(2024,  1,  1), datetime(2024,  3, 31)),
]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_symbol_data(symbol: str, resample: str = "") -> pl.DataFrame:
    """
    Load feature parquet for a symbol.

    Search order:
      1. data/lob_{symbol}_{resample}.parquet  — pure/enriched LOB file
      2. data/features_{symbol}_{resample}.parquet — OHLCV+LOB merged
      3. data/features_{symbol}.parquet — plain OHLCV 1m fallback
    """
    suffix = f"_{resample}" if resample else ""
    candidates = [
        DATA_DIR / f"lob_{symbol}{suffix}.parquet",
        DATA_DIR / f"features_{symbol}{suffix}.parquet",
        DATA_DIR / f"features_{symbol}.parquet",
    ]
    for path in candidates:
        if path.exists():
            return pl.read_parquet(path).sort("datetime")
    raise FileNotFoundError(
        f"No feature file found for {symbol} (resample='{resample}'). "
        f"Tried: {[str(c) for c in candidates]}"
    )


def detect_bars_per_year(df: pl.DataFrame) -> int:
    """Infer bar size from median datetime gap → bars per year for Sharpe annualisation."""
    deltas = df["datetime"].diff().drop_nulls()
    if len(deltas) == 0:
        return 8_760
    median_secs = deltas.dt.total_seconds().median()
    if median_secs and median_secs > 0:
        return max(1, int(365 * 24 * 3600 / median_secs))
    return 8_760


def slice_df(df: pl.DataFrame, start: datetime | None, end: datetime) -> pl.DataFrame:
    mask = pl.col("datetime") <= pl.lit(end)
    if start is not None:
        mask = mask & (pl.col("datetime") >= pl.lit(start))
    return df.filter(mask)


# ---------------------------------------------------------------------------
# Environment factory — must be a named function (not lambda) for SubprocVecEnv
# ---------------------------------------------------------------------------

def _make_env_fn(df: pl.DataFrame, training: bool = True, **env_kwargs):
    """Return a thunk that creates a CryptoTradingEnv. Safe for SubprocVecEnv (picklable)."""
    def _init():
        return CryptoTradingEnv(df, training=training, **env_kwargs)
    return _init


def make_vec_env_parallel(
    df: pl.DataFrame,
    n_envs: int = 8,
    training: bool = True,
    norm_reward: bool = True,
    gamma: float = 0.999,
    **env_kwargs,
) -> VecNormalize:
    """
    Create a normalised vectorised environment for training.

    Wraps SubprocVecEnv (or DummyVecEnv for n_envs=1) with VecNormalize:
      - norm_obs=False   : env already normalises features to [-3, 3] internally
      - norm_reward=True : divides rewards by running std → stable PPO gradients
      - clip_reward=10   : prevents reward outliers from destabilising training

    On Windows: SubprocVecEnv uses 'spawn' start method by default (safe).
    """
    env_fns = [_make_env_fn(df, training=training, **env_kwargs) for _ in range(n_envs)]
    base_env = SubprocVecEnv(env_fns) if n_envs > 1 else DummyVecEnv(env_fns)
    if norm_reward:
        return VecNormalize(
            base_env,
            norm_obs=False,      # obs already normalised in CryptoTradingEnv
            norm_reward=True,
            clip_reward=10.0,
            gamma=gamma,
        )
    return base_env


# ---------------------------------------------------------------------------
# Entropy schedule (linear decay)
# ---------------------------------------------------------------------------

def linear_ent_schedule(start: float = 0.01, end: float = 0.001):
    """
    Linear entropy coefficient decay.
    SB3 accepts ent_coef as a callable: progress_remaining ∈ [1.0, 0.0].
    """
    def schedule(progress_remaining: float) -> float:
        return end + (start - end) * progress_remaining
    return schedule


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------

def baseline_buy_hold(df: pl.DataFrame) -> float:
    """Buy-and-hold return for the full validation slice."""
    prices = df["close"].to_numpy()
    return float(prices[-1] / prices[0] - 1.0)


def baseline_sma_crossover(df: pl.DataFrame, fast: int = 5, slow: int = 20) -> float:
    """
    Simple SMA crossover: Long when fast_SMA > slow_SMA, else Flat.
    Fees modelled at ROUND_TRIP_COST on each entry/exit.
    Returns total net return over the full validation slice.
    """
    prices = df["close"].to_numpy(dtype=float)
    n = len(prices)
    if n < slow + 1:
        return 0.0

    # Compute SMAs using convolution (no lookahead — bar t uses bars t-window..t)
    def sma(arr, w):
        return np.convolve(arr, np.ones(w) / w, mode="valid")

    fast_sma = sma(prices, fast)
    slow_sma = sma(prices, slow)
    # Align arrays: slow_sma[i] covers prices[slow-1+i], fast_sma starts at fast-1
    # After convolution, slow_sma is shorter; align to the same end
    min_len = min(len(fast_sma), len(slow_sma))
    fast_sma = fast_sma[-min_len:]
    slow_sma = slow_sma[-min_len:]
    aligned_prices = prices[-(min_len + 1):]

    positions = np.where(fast_sma > slow_sma, 1.0, 0.0)
    bar_rets   = np.diff(aligned_prices) / aligned_prices[:-1]
    pos_cut    = positions[:len(bar_rets)]

    # Fee on each position change
    pos_changes = np.abs(np.diff(np.concatenate([[0.0], pos_cut])))
    from env import ROUND_TRIP_COST
    fees = pos_changes * ROUND_TRIP_COST

    net_rets = pos_cut * bar_rets - fees[:len(bar_rets)]
    return float(np.prod(1.0 + net_rets) - 1.0)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_agent(
    model: PPO,
    val_dfs: list[pl.DataFrame],
    n_episodes: int = 50,
) -> dict:
    """
    Run trained agent on validation data and compute comprehensive metrics.

    Metrics:
        Profit Factor  = gross_gains / gross_losses  (primary: target > 1.1)
        Trade Duration = avg consecutive bars held in a position (target: > 40 at 15s)
        Equity R²      = R² of linear fit to equity curve (target: > 0.5)
        Sharpe         = annualised per-step Sharpe (guard)
        Max Drawdown   = max equity decline from peak (guard)
        Win Rate       = fraction of episodes with positive return
    """
    all_returns      = []
    all_sharpes      = []
    all_max_dds      = []
    all_pf           = []   # profit factor per episode
    all_trade_dur    = []   # avg trade duration per episode
    all_eq_r2        = []   # equity curve R² per episode
    action_counts    = {0: 0, 1: 0, 2: 0}

    BARS_PER_YEAR = detect_bars_per_year(val_dfs[0]) if val_dfs else 8_760

    for _ in range(n_episodes):
        df = val_dfs[np.random.randint(len(val_dfs))]
        if len(df) < 200:
            continue

        env = CryptoTradingEnv(df, training=True)
        obs, _ = env.reset()
        capitals  = [env.initial_capital]
        positions = [0]
        done = False

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            action_counts[int(action)] += 1
            obs, _, terminated, truncated, info = env.step(int(action))
            capitals.append(info["capital"])
            positions.append(info["position"])
            done = terminated or truncated

        if len(capitals) < 3:
            continue

        cap_arr = np.array(capitals, dtype=np.float64)
        pos_arr = np.array(positions, dtype=np.int8)

        # ── Episode return ──────────────────────────────────────────
        total_ret = cap_arr[-1] / cap_arr[0] - 1.0
        all_returns.append(total_ret)

        # ── Sharpe ─────────────────────────────────────────────────
        step_rets = np.diff(cap_arr) / cap_arr[:-1]
        ret_std   = step_rets.std()
        if ret_std > 1e-8:
            sharpe = step_rets.mean() / ret_std * np.sqrt(BARS_PER_YEAR)
        else:
            sharpe = 0.0
        all_sharpes.append(sharpe)

        # ── Max drawdown ────────────────────────────────────────────
        running_max = np.maximum.accumulate(cap_arr)
        max_dd = ((cap_arr - running_max) / running_max).min()
        all_max_dds.append(max_dd)

        # ── Profit Factor ───────────────────────────────────────────
        gains  = step_rets[step_rets > 0].sum()
        losses = abs(step_rets[step_rets < 0].sum())
        pf = gains / losses if losses > 1e-10 else (float("inf") if gains > 0 else 0.0)
        all_pf.append(pf)

        # ── Avg Trade Duration (bars in a consecutive non-zero position) ──
        trade_bars = _compute_trade_durations(pos_arr)
        all_trade_dur.append(np.mean(trade_bars) if trade_bars else 0.0)

        # ── Equity Curve R² ─────────────────────────────────────────
        if len(cap_arr) > 2:
            x = np.arange(len(cap_arr), dtype=np.float64)
            _, _, r_val, _, _ = linregress(x, cap_arr)
            all_eq_r2.append(r_val ** 2)

    if not all_returns:
        return {"error": "No complete episodes"}

    total_actions = sum(action_counts.values()) or 1
    action_dist   = {k: v / total_actions for k, v in action_counts.items()}
    returns_arr   = np.array(all_returns)
    pf_arr        = np.array([min(p, 10.0) for p in all_pf])

    # Baselines — computed once over the full val slice (first symbol used)
    bh_ret  = baseline_buy_hold(val_dfs[0])
    sma_ret = baseline_sma_crossover(val_dfs[0])

    return {
        "n_episodes":              len(all_returns),
        "mean_return_pct":         returns_arr.mean() * 100,
        "std_return_pct":          returns_arr.std()  * 100,
        "sharpe_annualized":       float(np.mean(all_sharpes)),
        "max_drawdown_pct":        float(np.mean(all_max_dds)) * 100,
        "win_rate_pct":            (returns_arr > 0).mean() * 100,
        "profit_factor":           float(pf_arr.mean()),
        "avg_trade_duration_bars": float(np.mean(all_trade_dur)) if all_trade_dur else 0.0,
        "equity_r2":               float(np.mean(all_eq_r2))    if all_eq_r2    else 0.0,
        # Action space: 0=Short (pos=-1), 1=Flat (pos=0), 2=Long (pos=+1)
        "action_short_pct":        action_dist[0] * 100,
        "action_flat_pct":         action_dist[1] * 100,
        "action_long_pct":         action_dist[2] * 100,
        # Baselines (reality check — agent must beat these)
        "baseline_buy_hold_pct":   bh_ret  * 100,
        "baseline_sma_pct":        sma_ret * 100,
    }


def _compute_trade_durations(pos_arr: np.ndarray) -> list[int]:
    """Return a list of bar-counts for each consecutive non-zero position run."""
    durations = []
    count = 0
    for p in pos_arr:
        if p != 0:
            count += 1
        else:
            if count > 0:
                durations.append(count)
                count = 0
    if count > 0:
        durations.append(count)
    return durations


# ---------------------------------------------------------------------------
# Result printing
# ---------------------------------------------------------------------------

def print_fold_results(
    fold_idx: int,
    train_end: datetime,
    val_start: datetime,
    val_end: datetime,
    metrics: dict,
):
    print(f"\n  Fold {fold_idx}: Train → {train_end.date()} | Val {val_start.date()} → {val_end.date()}")
    if "error" in metrics:
        print(f"    ERROR: {metrics['error']}")
        return
    print(f"    Episodes:          {metrics['n_episodes']}")
    print(f"    Mean return:       {metrics['mean_return_pct']:+.2f}% ± {metrics['std_return_pct']:.2f}%")
    print(f"    Sharpe (ann):      {metrics['sharpe_annualized']:.3f}")
    print(f"    Max drawdown:      {metrics['max_drawdown_pct']:.1f}%")
    print(f"    Win rate:          {metrics['win_rate_pct']:.1f}%")
    print(f"    Profit Factor:     {metrics['profit_factor']:.3f}  (target: > 1.1)")
    dur_bars = metrics['avg_trade_duration_bars']
    dur_min  = dur_bars * 15 / 60  # assumes 15s bars
    print(f"    Avg trade dur:     {dur_bars:.1f} bars ({dur_min:.1f} min)  (target: > 40 bars)")
    print(f"    Equity R²:         {metrics['equity_r2']:.3f}  (target: > 0.5)")
    print(f"    Actions (S/F/L):   {metrics['action_short_pct']:.1f}% / "
          f"{metrics['action_flat_pct']:.1f}% / {metrics['action_long_pct']:.1f}%")
    bh  = metrics.get("baseline_buy_hold_pct", 0.0)
    sma = metrics.get("baseline_sma_pct", 0.0)
    agent = metrics["mean_return_pct"]
    beat_bh  = "✓" if agent > bh  else "✗"
    beat_sma = "✓" if agent > sma else "✗"
    print(f"    vs Buy-and-Hold:   agent {agent:+.1f}%  vs  B&H {bh:+.1f}%  {beat_bh}")
    print(f"    vs SMA crossover:  agent {agent:+.1f}%  vs  SMA {sma:+.1f}%  {beat_sma}")


def print_aggregate_results(fold_results: list[dict]):
    valid = [r for r in fold_results if "error" not in r]
    if not valid:
        print("\n  No valid fold results.")
        return

    sharpes  = [r["sharpe_annualized"]       for r in valid]
    dds      = [r["max_drawdown_pct"]         for r in valid]
    returns  = [r["mean_return_pct"]          for r in valid]
    pfs      = [r["profit_factor"]            for r in valid]
    durs     = [r["avg_trade_duration_bars"]  for r in valid]
    r2s      = [r["equity_r2"]               for r in valid]

    print("\n" + "=" * 57)
    print("DRL WALK-FORWARD AGGREGATE RESULTS")
    print("=" * 57)
    print(f"  Avg Sharpe (ann):       {np.mean(sharpes):+.3f}   (guard > 0.0)")
    print(f"  Avg Max Drawdown:       {np.mean(dds):.1f}%   (guard < 30%)")
    print(f"  Avg Episode Return:     {np.mean(returns):+.2f}%")
    print(f"  Avg Profit Factor:      {np.mean(pfs):.3f}   (target > 1.1)")
    avg_dur_min = np.mean(durs) * 15 / 60
    print(f"  Avg Trade Duration:     {np.mean(durs):.1f} bars / {avg_dur_min:.1f} min  (target > 40 bars)")
    print(f"  Avg Equity R²:          {np.mean(r2s):.3f}   (target > 0.5)")
    print(f"  Positive Sharpe folds:  {sum(s > 0 for s in sharpes)}/{len(sharpes)}")
    print()

    passes_pf    = all(p > 1.1   for p in pfs)
    passes_dur   = all(d > 40    for d in durs)
    passes_dd    = all(d > -30   for d in dds)

    if passes_pf and passes_dur and passes_dd:
        print("  RESULT: GO ✓")
        print("  Agent trades selectively with positive edge. Proceed to paper trading.")
    else:
        print("  RESULT: NO-GO ✗")
        if not passes_pf:
            print(f"  Profit Factor < 1.1 in some folds: {[round(p,3) for p in pfs]}")
        if not passes_dur:
            print(f"  Trade Duration < 40 bars (chasing noise): {[round(d,1) for d in durs]}")
        if not passes_dd:
            print(f"  Drawdown > 30% in some folds: {[round(d,1) for d in dds]}")
        print("  Consider: more timesteps, enriched features, reward tuning.")
    print("=" * 57)


# ---------------------------------------------------------------------------
# Walk-forward training
# ---------------------------------------------------------------------------

def run_walk_forward(
    symbols:       list[str],
    n_timesteps:   int,
    n_folds:       int,
    resample:      str  = "",
    use_lob_folds: bool = False,
    train_start:   datetime | None = None,
    episode_len:   int | None = None,
    ent_coef_start: float = 0.01,
    ent_coef_end:   float = 0.001,
    n_envs:        int  = 8,
    device:        str  = "auto",
) -> list[dict]:
    """Load data, run walk-forward folds, report results."""
    print(f"Loading features for {symbols} ({resample or '1m'} bars)...")
    all_dfs = {sym: load_symbol_data(sym, resample=resample) for sym in symbols}
    for sym, df in all_dfs.items():
        print(f"  {sym}: {len(df):,} rows | {df['datetime'].min()} → {df['datetime'].max()}")

    env_kwargs: dict = {}
    if episode_len is not None:
        env_kwargs["episode_len"] = episode_len

    ppo_kwargs = dict(PPO_KWARGS)
    ppo_kwargs["ent_coef"] = linear_ent_schedule(ent_coef_start, ent_coef_end)

    fold_results = []
    fold_set = LOB_FOLDS if use_lob_folds else FOLDS
    folds = fold_set if use_lob_folds else fold_set[:n_folds]

    for fold_idx, (train_end, val_start, val_end) in enumerate(folds, 1):
        print(f"\n{'─'*50}")
        print(f"Fold {fold_idx}/{len(folds)}: Training up to {train_end.date()}...")

        train_dfs = [slice_df(df, train_start, train_end) for df in all_dfs.values()]
        val_dfs   = [slice_df(df, val_start,   val_end)   for df in all_dfs.values()]
        val_dfs   = [df for df in val_dfs if len(df) > 200]

        print(f"  Train sizes: {[len(d) for d in train_dfs]} | Val sizes: {[len(d) for d in val_dfs]}")

        min_train = 2000 if use_lob_folds else 5000
        if not any(len(d) > min_train for d in train_dfs):
            print(f"  Skipping fold {fold_idx} — insufficient training data")
            continue

        # Build normalised vectorised training environment
        train_df = train_dfs[0]
        print(f"  Building {n_envs}× parallel envs (VecNormalize reward)...")
        vec_env = make_vec_env_parallel(
            train_df, n_envs=n_envs, training=True,
            norm_reward=True, gamma=ppo_kwargs.get("gamma", 0.999),
            **env_kwargs,
        )

        # Train PPO
        print(f"  Training PPO for {n_timesteps:,} timesteps across {n_envs} envs...")
        model = PPO("MlpPolicy", vec_env, device=device, **ppo_kwargs)
        model.learn(total_timesteps=n_timesteps)

        # Evaluate on held-out validation data (raw env, no VecNormalize needed —
        # obs already normalised internally; we measure raw capital, not scaled reward)
        print(f"  Evaluating on validation ({val_start.date()} → {val_end.date()})...")
        metrics = evaluate_agent(model, val_dfs)
        print_fold_results(fold_idx, train_end, val_start, val_end, metrics)
        fold_results.append(metrics)

        MODELS_DIR.mkdir(exist_ok=True)
        fold_path   = MODELS_DIR / f"ppo_fold{fold_idx}"
        vnorm_path  = MODELS_DIR / f"vecnorm_fold{fold_idx}.pkl"
        model.save(str(fold_path))
        vec_env.save(str(vnorm_path))   # save normaliser stats alongside model
        vec_env.close()
        print(f"  Fold model saved to {fold_path}.zip")
        print(f"  VecNormalize saved to {vnorm_path}")

    print_aggregate_results(fold_results)
    return fold_results


def train_final_model(
    symbols:     list[str],
    n_timesteps: int,
    resample:    str = "",
    n_envs:      int = 8,
    device:      str = "auto",
) -> PPO:
    """Train on all available data and save final model."""
    print("\nTraining final model on all data...")
    all_dfs = {sym: load_symbol_data(sym, resample=resample) for sym in symbols}
    train_df = list(all_dfs.values())[0]

    ppo_kwargs = dict(PPO_KWARGS)
    ppo_kwargs["ent_coef"] = linear_ent_schedule(0.01, 0.001)

    vec_env = make_vec_env_parallel(train_df, n_envs=n_envs, training=True, norm_reward=True)
    model   = PPO("MlpPolicy", vec_env, device=device, **ppo_kwargs)
    model.learn(total_timesteps=n_timesteps)
    vec_env.save(str(MODELS_DIR / "vecnorm_final.pkl"))
    vec_env.close()

    MODELS_DIR.mkdir(exist_ok=True)
    model_path = MODELS_DIR / "ppo_final"
    model.save(str(model_path))
    print(f"Final model saved to {model_path}.zip")
    return model


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train PPO agent on crypto LOB data")
    parser.add_argument("--symbol",      type=str,   default=None,
                        help="Single symbol (e.g. LINKUSDT). Default: all SYMBOLS")
    parser.add_argument("--timesteps",   type=int,   default=5_000_000,
                        help="Total PPO timesteps per fold across all envs (default: 5M)")
    parser.add_argument("--n-folds",     type=int,   default=3,
                        help="Walk-forward folds (ignored when --lob is set)")
    parser.add_argument("--resample",    type=str,   default="15s_enriched",
                        help="Parquet suffix to load (default: 15s_enriched → lob_LINKUSDT_15s_enriched.parquet)")
    parser.add_argument("--lob",         action="store_true",
                        help="Use LOB walk-forward folds (May 2023–Mar 2024 bookTicker window)")
    parser.add_argument("--train-start", type=str,   default="2023-05-16",
                        help="Restrict training data start date YYYY-MM-DD (default: 2023-05-16)")
    parser.add_argument("--final",       action="store_true",
                        help="Also train and save final model on all available data")
    parser.add_argument("--episode-len", type=int,   default=None,
                        help="Override episode length in bars (default: 960 = 4hr at 15s)")
    parser.add_argument("--ent-start",   type=float, default=0.01,
                        help="Initial entropy coefficient (default: 0.01)")
    parser.add_argument("--ent-end",     type=float, default=0.001,
                        help="Final entropy coefficient at end of training (default: 0.001)")
    parser.add_argument("--n-envs",      type=int,   default=8,
                        help="Parallel envs for SubprocVecEnv (default: 8; use 1 for debug)")
    parser.add_argument("--device",      type=str,   default="auto",
                        help="PyTorch device: auto | cpu | cuda | mps (default: auto)")
    args = parser.parse_args()

    symbols      = [args.symbol] if args.symbol else SYMBOLS
    train_start  = datetime.strptime(args.train_start, "%Y-%m-%d") if args.train_start else None
    n_folds      = len(LOB_FOLDS) if args.lob else args.n_folds

    print("=" * 57)
    print("DRL WALK-FORWARD VALIDATION — V2")
    print(f"  Symbols:     {symbols}")
    print(f"  Timesteps:   {args.timesteps:,} per fold")
    print(f"  Folds:       {'LOB' if args.lob else n_folds}")
    print(f"  Envs:        {args.n_envs}× parallel (SubprocVecEnv)")
    print(f"  Device:      {args.device}")
    print(f"  Resample:    {args.resample}")
    if train_start:
        print(f"  Train from:  {train_start.date()}")
    print(f"  Ent decay:   {args.ent_start} → {args.ent_end}")
    if args.episode_len:
        print(f"  Episode len: {args.episode_len} bars")
    print("=" * 57)

    fold_results = run_walk_forward(
        symbols,
        args.timesteps,
        n_folds,
        resample=args.resample,
        use_lob_folds=args.lob,
        train_start=train_start,
        episode_len=args.episode_len,
        ent_coef_start=args.ent_start,
        ent_coef_end=args.ent_end,
        n_envs=args.n_envs,
        device=args.device,
    )

    if args.final:
        train_final_model(symbols, args.timesteps, resample=args.resample,
                          n_envs=args.n_envs, device=args.device)


# SubprocVecEnv requires the main module to be guarded on Windows (spawn)
if __name__ == "__main__":
    main()
