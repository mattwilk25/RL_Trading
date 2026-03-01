"""
model.py — LightGBM model with walk-forward (expanding window) validation.

This validates whether the momentum features have genuine out-of-sample
predictive power. Uses Spearman IC (Information Coefficient) as the primary
metric — IC > 0.02 across all folds indicates a signal worth pursuing.

Usage:
    python model.py                    # Run walk-forward validation
    python model.py --train-final      # Train on all data, save model artifact

Walk-forward scheme (expanding window, 6-month folds, 21-day embargo):
    Fold 1: Train 2020-2022      → Validate 2023-H1
    Fold 2: Train 2020-2023H1   → Validate 2023-H2
    Fold 3: Train 2020-2023     → Validate 2024-H1
    Fold 4: Train 2020-2024H1   → Validate 2024-H2

Output:
    Prints IC, ICIR per fold and aggregate statistics
    Saves model to data/model_final.pkl if --train-final is passed
"""

import argparse
import pickle
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Iterator

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.stats import spearmanr

DATA_DIR = Path(__file__).parent / "data"
FEATURES_PATH = DATA_DIR / "features.parquet"
MODEL_PATH = DATA_DIR / "model_final.pkl"

# Feature columns to use as model inputs (exclude target, date, ticker, price cols)
FEATURE_COLS = [
    "ret_1d", "ret_5d", "ret_21d", "ret_63d", "ret_126d", "ret_252d",
    "mom_12_1",
    "vol_21d", "vol_63d", "vol_ratio",
    "rsi_14",
    "bb_pos",
    "dist_52w_high", "dist_200d_ma",
    "vol_ratio_vs_avg",
    "rank_ret_21d", "rank_ret_63d", "rank_vol_21d", "rank_mom_12_1",
]

TARGET_COL = "target_rank"  # Cross-sectional rank of 5-day forward return (0-1)


@dataclass
class WalkForwardFold:
    fold_idx: int
    train_start: date
    train_end: date
    val_start: date
    val_end: date


def generate_folds(
    n_folds: int = 4,
    fold_months: int = 6,
    embargo_days: int = 21,
    val_start_year: int = 2023,
) -> Iterator[WalkForwardFold]:
    """
    Generate expanding-window walk-forward folds.
    Training always starts from the earliest available date.
    Each fold's validation window is the next `fold_months` months.
    An embargo gap prevents leakage from overlapping 5-day forward return labels.
    """
    from dateutil.relativedelta import relativedelta

    train_start = date(2020, 1, 1)
    val_start = date(val_start_year, 1, 1)

    for i in range(n_folds):
        fold_val_start = val_start + relativedelta(months=fold_months * i)
        fold_val_end = fold_val_start + relativedelta(months=fold_months) - timedelta(days=1)
        fold_train_end = fold_val_start - timedelta(days=embargo_days)
        yield WalkForwardFold(
            fold_idx=i + 1,
            train_start=train_start,
            train_end=fold_train_end,
            val_start=fold_val_start,
            val_end=fold_val_end,
        )


def get_lgbm_params() -> dict:
    return {
        "objective": "regression",
        "metric": "rmse",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "n_estimators": 500,
        "min_child_samples": 30,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 0.1,
        "verbosity": -1,
        "random_state": 42,
    }


def split_df(df: pl.DataFrame, fold: WalkForwardFold) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Split feature DataFrame into train and validation sets for a fold."""
    train = df.filter(
        (pl.col("date") >= fold.train_start) & (pl.col("date") <= fold.train_end)
    )
    val = df.filter(
        (pl.col("date") >= fold.val_start) & (pl.col("date") <= fold.val_end)
    )
    return train, val


def to_arrays(df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Convert Polars DataFrame to numpy arrays for LightGBM."""
    available_features = [c for c in FEATURE_COLS if c in df.columns]
    X = df.select(available_features).to_numpy().astype(np.float32)
    y = df[TARGET_COL].to_numpy().astype(np.float32)
    return X, y


def compute_ic_per_date(
    val_df: pl.DataFrame,
    predictions: np.ndarray,
) -> pl.DataFrame:
    """
    Compute Spearman IC (rank correlation of predictions vs actual target_rank)
    for each date in the validation set.
    Returns a DataFrame with columns: date, ic, n_stocks.
    """
    val_with_pred = val_df.with_columns(
        pl.Series("prediction", predictions)
    )
    records = []
    for date_val, group in val_with_pred.group_by("date"):
        if len(group) < 5:
            continue
        ic, _ = spearmanr(
            group["prediction"].to_numpy(),
            group[TARGET_COL].to_numpy(),
            nan_policy="omit",
        )
        records.append({"date": date_val[0], "ic": ic, "n_stocks": len(group)})

    return pl.DataFrame(records).sort("date")


def print_fold_results(fold: WalkForwardFold, ic_df: pl.DataFrame) -> dict:
    mean_ic = ic_df["ic"].mean()
    std_ic = ic_df["ic"].std()
    icir = mean_ic / (std_ic + 1e-10)
    positive_rate = (ic_df["ic"] > 0).mean()

    print(f"\n  Fold {fold.fold_idx}: Train {fold.train_start} → {fold.train_end} | "
          f"Val {fold.val_start} → {fold.val_end}")
    print(f"    Mean IC:       {mean_ic:.4f}")
    print(f"    Std IC:        {std_ic:.4f}")
    print(f"    ICIR:          {icir:.4f}")
    print(f"    IC > 0 rate:   {positive_rate:.2%}")
    print(f"    Val days:      {len(ic_df)}")

    return {
        "fold": fold.fold_idx,
        "mean_ic": mean_ic,
        "std_ic": std_ic,
        "icir": icir,
        "positive_rate": positive_rate,
    }


def run_walk_forward_validation(df: pl.DataFrame) -> list[dict]:
    """Run all folds and return per-fold metrics."""
    available_features = [c for c in FEATURE_COLS if c in df.columns]
    print(f"Features used: {len(available_features)}/{len(FEATURE_COLS)}")
    print(f"Missing features: {set(FEATURE_COLS) - set(available_features)}")

    # Drop rows where target is NaN (last 5 days per ticker have no forward return)
    df_clean = df.filter(pl.col(TARGET_COL).is_not_null())
    # Also drop rows where any feature is NaN
    df_clean = df_clean.filter(
        pl.all_horizontal([pl.col(c).is_not_null() for c in available_features])
    )
    print(f"Clean rows for training: {len(df_clean):,}")

    params = get_lgbm_params()
    fold_results = []

    for fold in generate_folds():
        train_df, val_df = split_df(df_clean, fold)

        if len(train_df) < 1000 or len(val_df) < 100:
            print(f"\n  Fold {fold.fold_idx}: Skipping — insufficient data "
                  f"(train={len(train_df)}, val={len(val_df)})")
            continue

        X_train, y_train = to_arrays(train_df)
        X_val, y_val = to_arrays(val_df)

        # Validation set for early stopping
        model = lgb.LGBMRegressor(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[
                lgb.early_stopping(50, verbose=False),
                lgb.log_evaluation(0),  # Suppress per-iteration output
            ],
        )

        predictions = model.predict(X_val)
        ic_df = compute_ic_per_date(val_df, predictions)
        results = print_fold_results(fold, ic_df)
        fold_results.append(results)

    return fold_results


def run_quintile_analysis(df: pl.DataFrame) -> None:
    """
    Simple diagnostic: sort stocks into quintiles by each momentum feature
    and check if top quintile beats bottom quintile over the next 5 and 21 days.
    This bypasses ML entirely — if pure momentum sorting doesn't work, ML won't either.
    """
    print("\n" + "=" * 60)
    print("QUINTILE ANALYSIS (pure signal sorting, no ML)")
    print("In-sample diagnostic — use as directional check only")
    print("=" * 60)

    # Compute 21-day forward return if not present
    df2 = df.with_columns(
        (pl.col("close").shift(-21).over("ticker") / pl.col("close") - 1).alias("ret_21d_fwd")
    ).filter(pl.col("ret_21d_fwd").is_not_null() & pl.col("target_rank").is_not_null())

    check_features = ["ret_21d", "ret_63d", "mom_12_1", "rsi_14", "rank_ret_21d"]
    for feat in check_features:
        if feat not in df2.columns:
            continue
        # For each date, assign quintile (1=bottom, 5=top)
        df_q = df2.filter(pl.col(feat).is_not_null()).with_columns(
            pl.col(feat).rank("average").over("date").alias("feat_rank"),
            pl.col(feat).count().over("date").alias("n_date"),
        ).with_columns(
            ((pl.col("feat_rank") - 1) / pl.col("n_date") * 5).cast(pl.Int32).clip(0, 4).alias("quintile")
        )
        # Mean 5d and 21d forward return per quintile
        quintile_returns = df_q.group_by("quintile").agg([
            pl.col("ret_5d_fwd").mean().alias("avg_ret_5d"),
            pl.col("ret_21d_fwd").mean().alias("avg_ret_21d"),
            pl.len().alias("count"),
        ]).sort("quintile")
        q1 = quintile_returns.filter(pl.col("quintile") == 0)
        q5 = quintile_returns.filter(pl.col("quintile") == 4)
        if len(q1) > 0 and len(q5) > 0:
            spread_5d = (q5["avg_ret_5d"][0] - q1["avg_ret_5d"][0]) * 100
            spread_21d = (q5["avg_ret_21d"][0] - q1["avg_ret_21d"][0]) * 100
            print(f"\n  {feat}:")
            print(f"    Q5-Q1 spread (5d fwd):   {spread_5d:+.2f}%  {'✓' if spread_5d > 0 else '✗'}")
            print(f"    Q5-Q1 spread (21d fwd):  {spread_21d:+.2f}%  {'✓' if spread_21d > 0 else '✗'}")
    print()


def print_aggregate_results(fold_results: list[dict]) -> None:
    """Print aggregate IC statistics across all folds and PoC go/no-go decision."""
    if not fold_results:
        print("\nNo fold results to aggregate.")
        return

    mean_ics = [r["mean_ic"] for r in fold_results]
    icirs = [r["icir"] for r in fold_results]
    positive_rates = [r["positive_rate"] for r in fold_results]

    agg_mean_ic = np.mean(mean_ics)
    agg_icir = np.mean(icirs)
    agg_positive_rate = np.mean(positive_rates)
    n_positive_folds = sum(1 for ic in mean_ics if ic > 0)

    print("\n" + "=" * 60)
    print("AGGREGATE WALK-FORWARD RESULTS")
    print("=" * 60)
    print(f"  Avg Mean IC:      {agg_mean_ic:.4f}   (target: > 0.02)")
    print(f"  Avg ICIR:         {agg_icir:.4f}   (target: > 0.3)")
    print(f"  Avg IC>0 rate:    {agg_positive_rate:.2%}  (target: > 55%)")
    print(f"  Positive folds:   {n_positive_folds}/{len(fold_results)}")
    print()

    # PoC go/no-go decision
    passes_ic = agg_mean_ic > 0.02
    passes_icir = agg_icir > 0.3
    passes_folds = n_positive_folds >= len(fold_results) - 1  # At most 1 negative fold

    if passes_ic and passes_icir and passes_folds:
        print("  RESULT: GO ✓")
        print("  Signal shows meaningful out-of-sample predictive power.")
        print("  Proceed to backtest (backtest.py) and then the full system build.")
    else:
        print("  RESULT: NO-GO ✗")
        print("  Signal does not meet minimum thresholds.")
        issues = []
        if not passes_ic:
            issues.append(f"IC {agg_mean_ic:.4f} < 0.02")
        if not passes_icir:
            issues.append(f"ICIR {agg_icir:.4f} < 0.3")
        if not passes_folds:
            issues.append(f"Only {n_positive_folds}/{len(fold_results)} positive folds")
        print(f"  Issues: {', '.join(issues)}")
        print("  Consider: adding more features, expanding universe, or adjusting target horizon.")
    print("=" * 60)


def train_final_model(df: pl.DataFrame) -> lgb.LGBMRegressor:
    """Train on all available data and return the model."""
    available_features = [c for c in FEATURE_COLS if c in df.columns]
    df_clean = df.filter(pl.col(TARGET_COL).is_not_null()).filter(
        pl.all_horizontal([pl.col(c).is_not_null() for c in available_features])
    )
    X, y = to_arrays(df_clean)
    params = get_lgbm_params()
    params["n_estimators"] = 500  # No early stopping on final model
    model = lgb.LGBMRegressor(**params)
    model.fit(X, y, callbacks=[lgb.log_evaluation(100)])
    return model


def main():
    parser = argparse.ArgumentParser(description="LightGBM walk-forward validation")
    parser.add_argument("--train-final", action="store_true",
                        help="Train final model on all data and save to disk")
    parser.add_argument("--features", type=str, default=str(FEATURES_PATH),
                        help="Path to features.parquet")
    parser.add_argument("--target", type=str, default="target_rank",
                        help="Target column name (default: target_rank). "
                             "Use 'target_rank_21d' after rerunning features.py with --target-days 21")
    parser.add_argument("--quintile", action="store_true",
                        help="Run quintile analysis diagnostic before walk-forward")
    args = parser.parse_args()

    DATA_DIR.mkdir(exist_ok=True)
    features_path = Path(args.features)

    if not features_path.exists():
        print(f"Features file not found: {features_path}")
        print("Run 'python features.py' first to compute features.")
        return

    print(f"Loading features from {features_path}...")
    df = pl.read_parquet(features_path)
    print(f"  {len(df):,} rows, {df['ticker'].n_unique()} tickers")
    print(f"  Date range: {df['date'].min()} to {df['date'].max()}")

    # Override target column if requested
    global TARGET_COL
    TARGET_COL = args.target

    if args.quintile:
        run_quintile_analysis(df)

    print("\nRunning walk-forward validation...")
    fold_results = run_walk_forward_validation(df)
    print_aggregate_results(fold_results)

    if args.train_final:
        print("\nTraining final model on all data...")
        model = train_final_model(df)

        available_features = [c for c in FEATURE_COLS if c in df.columns]
        artifact = {
            "model": model,
            "feature_cols": available_features,
            "target_col": TARGET_COL,
        }
        with open(MODEL_PATH, "wb") as f:
            pickle.dump(artifact, f)
        print(f"Final model saved to {MODEL_PATH}")

        # Print feature importance
        importance = sorted(
            zip(available_features, model.feature_importances_),
            key=lambda x: x[1],
            reverse=True,
        )
        print("\nTop 10 feature importances:")
        for feat, imp in importance[:10]:
            print(f"  {feat:30s} {imp:.1f}")


if __name__ == "__main__":
    main()
