"""
env.py — Gymnasium trading environment for DRL on crypto LOB data.

Framing:
    State  → N-bar lookback of normalized microstructure + macro + technical features
    Action → Discrete(3): {0=Short, 1=Flat, 2=Long}
    Reward → Differential Sharpe Ratio (DSR) — directly optimises Sharpe ratio

Action mapping (action - 1):
    0 → position = -1  (Short)
    1 → position =  0  (Flat / close)
    2 → position = +1  (Long)

Reward — Differential Sharpe Ratio (Moody & Saffell, 1999):
    Net return first: r_net = ΔPnL − transaction_cost − step_penalty

    Online EMA statistics (adaptation rate η = ETA):
        A_t = A_{t-1} + η·(r_net − A_{t-1})     (EMA of returns)
        B_t = B_{t-1} + η·(r_net² − B_{t-1})    (EMA of returns²)

    DSR = (B_{t-1}·(r_net − A_{t-1}) − 0.5·A_{t-1}·(r_net² − B_{t-1}))
          ─────────────────────────────────────────────────────────────────
                         (B_{t-1} − A_{t-1}²)^{3/2}

    This is the marginal contribution of r_net to the overall Sharpe ratio.
    Positive DSR → this trade/hold improved Sharpe. Negative → degraded it.
    Falls back to raw r_net when variance hasn't built up (< 100 bars warm-up).

Execution model — "Maker-Bias":
    - New positions (from flat): limit order posted at decision-bar close.
      Fill only if the market comes to us (low ≤ posted for long,
      high ≥ posted for short). Fee: MAKER_FEE (0.02%) per leg.
    - Closes and reversals: always fill (market order semantics).
      Fee: TAKER_FEE (0.055%) per leg.
    - Slippage on non-maker fills: SLIPPAGE_FRAC = 10 bps per side (pessimistic model).
    - Latency: 1-bar delay before fill attempt (default).
    - Cooldown: COOLDOWN_STEPS bars after any fill where new orders are blocked
      (prevents 15-second noise chasing; 4 bars = 1 minute at 15s).

Feature sets (auto-detected from df.columns at init):
    LOB_CORE_FEATURES   True order-book features from lob_pull.py (9 cols)
    MACRO_FEATURES      BTC, RSI, VWAP, ATR, temporal from enrich_lob.py (7 cols)
    OHLCV_CORE_FEATURES Fallback proxies for OHLCV-only data

    Pure LOB  (9 feat):  obs_dim = 60×9+2   = 542
    Enriched  (17 feat): obs_dim = 60×17+2  = 1022

Usage:
    from env import CryptoTradingEnv
    import polars as pl
    df = pl.read_parquet("data/lob_LINKUSDT_15s_enriched.parquet")
    env = CryptoTradingEnv(df)
    obs, info = env.reset()
    obs, reward, terminated, truncated, info = env.step(2)  # Long
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# ---------------------------------------------------------------------------
# Feature column definitions
# ---------------------------------------------------------------------------

# Pure LOB features — from lob_pull.py (bookTicker data)
# IC ≈ 0.05–0.12 at 15s resolution
LOB_CORE_FEATURES = [
    "obi_1",           # Order book imbalance (bid−ask) / (bid+ask). Best predictor.
    "obi_1_std",       # Within-bar OBI volatility — unstable book signal
    "micro_mid",       # Micro-price − mid: volume-weighted directional pressure
    "spread_bps",      # Bid-ask spread bps — liquidity / cost signal
    "ofi_delta",       # Change in OBI between ticks — order flow momentum
    "ofi_delta_std",   # Within-bar OFI volatility — flow regime
    "log_ret",         # Bar log return — most recent price move
    "vol_20",          # 20-bar rolling vol (~5 min at 15s) — regime signal
    "n_ticks",         # Tick count per bar — market activity proxy
]

# Macro and technical enrichment features — from enrich_lob.py
MACRO_FEATURES = [
    "btc_1m_ret",      # BTC 1-minute return — broad market direction
    "btc_5m_ret",      # BTC 5-minute return — short-horizon macro momentum
    "rsi_14",          # RSI-14 on LINK 15s close — momentum / reversion signal
    "dist_vwap",       # (close − VWAP) / VWAP — intraday mean-reversion anchor
    "atr_14_norm",     # ATR-14 / close — normalised volatility (how noisy is now?)
    "vol_adj_ticks",   # n_ticks / vol_20 — activity intensity relative to vol regime
    "sin_hour",        # sin(2π × hour / 24) — time-of-day cyclical encoding
    "cos_hour",        # cos(2π × hour / 24)
]

# OHLCV proxy fallback (when only klines data is available)
OHLCV_CORE_FEATURES = [
    "order_flow_proxy",
    "tfi",
    "log_ret_1m",
    "log_ret_5m",
    "vol_ratio",
    "rsi_14",
    "bb_pos",
    "spread_proxy",
]

# Master list — env filters by df.columns at init, so only present cols are used.
CORE_FEATURES = LOB_CORE_FEATURES + MACRO_FEATURES + [
    c for c in OHLCV_CORE_FEATURES
    if c not in LOB_CORE_FEATURES and c not in MACRO_FEATURES
]

try:
    from features import FEATURE_COLS  # OHLCV feature list (optional dependency)
except ImportError:
    FEATURE_COLS = OHLCV_CORE_FEATURES

# ---------------------------------------------------------------------------
# Transaction cost model (Bybit USDM perpetuals, VIP 0)
# ---------------------------------------------------------------------------
MAKER_FEE       = 0.0002    # 0.02%  — limit (maker) order
TAKER_FEE       = 0.00055   # 0.055% — market (taker) order
ROUND_TRIP_COST = TAKER_FEE * 2   # 0.11% worst-case (used in reward signal)

# Penalty for the *decision* to change position (independent of actual fees).
STEP_CHANGE_PENALTY = 0.00005   # 0.5 bps per trade decision

# ---------------------------------------------------------------------------
# Environment defaults
# ---------------------------------------------------------------------------
LOOKBACK       = 60    # bars in observation window — 15 min context at 15s bars
EPISODE_LEN    = 960   # steps per episode — 4 hours at 15s bars (4 × 3600 / 15)
COOLDOWN_STEPS = 4     # bars blocked after any fill — 1 min at 15s

# Differential Sharpe Ratio (DSR) reward parameters
# ETA controls the EMA memory window: ETA=0.01 ≈ 100-bar (~25 min) memory
ETA            = 0.01
DSR_SCALE      = 100.0  # scale clipped DSR (dimensionless) to PPO-learnable range
REWARD_SCALE   = 1000.0 # fallback scale for raw returns (used before DSR warms up)

# Slippage for non-maker (market order / close) fills
# 10 bps per side = pessimistic model for mid-cap perps at 15s bars.
# Covers price impact + spread crossing on a ~$50k position in LINK.
SLIPPAGE_FRAC = 0.0010  # 10 bps per side


class CryptoTradingEnv(gym.Env):
    """
    Parameters
    ----------
    df               : Polars DataFrame with datetime, close, high, low, and feature columns.
    feature_cols     : Feature columns to use. Default: auto-detect from CORE_FEATURES ∩ df.columns.
    lookback         : Bars in each observation window (default: 60 = 15 min at 15s).
    episode_len      : Steps per episode.
    initial_capital  : Starting portfolio value.
    latency_bars     : Bars between decision and fill attempt (default: 1).
    training         : True → random episode start; False → sequential from beginning.
    cooldown_steps   : Bars after any fill where new orders are blocked (default: 4).
    eta              : DSR adaptation rate. ETA=0.01 → ~100-bar EMA memory.
    obs_noise_std    : Std of Gaussian noise added to observations during training.
                       Adversarial regularisation — prevents memorising exact patterns.
                       Applied only when training=True. Default: 0.005 (~0.2% of [-3,3]).
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        df,
        feature_cols:    list[str] | None = None,
        lookback:        int   = LOOKBACK,
        episode_len:     int   = EPISODE_LEN,
        initial_capital: float = 10_000.0,
        latency_bars:    int   = 1,
        training:        bool  = True,
        cooldown_steps:  int   = COOLDOWN_STEPS,
        eta:             float = ETA,
        obs_noise_std:   float = 0.005,
    ):
        super().__init__()

        self.feature_cols    = feature_cols or [c for c in CORE_FEATURES if c in df.columns]
        self.lookback        = lookback
        self.episode_len     = episode_len
        self.initial_capital = initial_capital
        self.latency_bars    = latency_bars
        self.training        = training
        self.cooldown_steps  = cooldown_steps
        self.eta             = eta
        self.obs_noise_std   = obs_noise_std

        # Fast numpy arrays for bar-by-bar access
        self.closes  = df["close"].to_numpy().astype(np.float64)
        self.highs   = df["high"].to_numpy().astype(np.float64)
        self.lows    = df["low"].to_numpy().astype(np.float64)
        self.n_bars  = len(self.closes)
        self.n_features = len(self.feature_cols)

        # Normalize features using this slice's statistics.
        # In walk-forward, train and val DataFrames are passed separately,
        # so each slice normalises itself — no data leakage from the future.
        raw = df.select(self.feature_cols).to_numpy().astype(np.float32)
        self._feat_mean = np.nanmean(raw, axis=0)
        self._feat_std  = np.nanstd(raw,  axis=0) + 1e-8
        normed = (raw - self._feat_mean) / self._feat_std
        self.features = np.clip(
            np.nan_to_num(normed, nan=0.0, posinf=3.0, neginf=-3.0),
            -3.0, 3.0,
        ).astype(np.float32)

        # Observation space: flat vector [lookback × n_features + 2 context]
        obs_dim = self.lookback * self.n_features + 2
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        # Action space: 0=Short (-1), 1=Flat (0), 2=Long (+1)
        self.action_space = spaces.Discrete(3)

        # State — fully initialised in reset()
        self._bar                = 0
        self._step               = 0
        self._position           = 0       # −1 / 0 / +1
        self._entry_price        = 0.0
        self._capital            = initial_capital
        self._peak_capital       = initial_capital
        self._pending_action     = None    # queued order (latency buffer)
        self._pending_countdown  = 0
        self._cooldown_remaining = 0       # bars until next order is allowed
        self._episode_start      = 0
        # DSR online statistics (EMA of returns and returns²)
        self._dsr_A              = 0.0     # EMA of net returns
        self._dsr_B              = 0.0     # EMA of net returns²
        self._dsr_warmup         = 0       # step counter — DSR needs ≥ 1/ETA steps

    # ================================================================
    # Gymnasium API
    # ================================================================

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        self._position           = 0
        self._entry_price        = 0.0
        self._capital            = self.initial_capital
        self._peak_capital       = self.initial_capital
        self._pending_action     = None
        self._pending_countdown  = 0
        self._cooldown_remaining = 0
        self._step               = 0
        self._dsr_A              = 0.0
        self._dsr_B              = 0.0
        self._dsr_warmup         = 0

        max_start = self.n_bars - self.episode_len - self.lookback - self.latency_bars - 2
        if max_start <= self.lookback:
            raise ValueError("DataFrame too short for requested lookback + episode_len")

        if self.training:
            self._episode_start = int(self.np_random.integers(self.lookback, max_start))
        else:
            self._episode_start = self.lookback

        self._bar = self._episode_start
        return self._get_obs(), {"capital": self._capital, "position": self._position}

    def step(self, action: int):
        """
        Execute one bar of the environment.

        Flow:
            1. Attempt fill of pending order (maker condition).
               Success → execute, start cooldown.
               Failure → order cancelled silently.
            2. Queue new order if action changes position,
               no pending order, and cooldown is zero.
            3. Advance bar.
            4. Compute ΔPnL and reward.
            5. Update capital and cooldown.
        """
        # ── 1. Attempt fill of pending order ─────────────────────────
        fill_price = None
        if self._pending_action is not None:
            self._pending_countdown -= 1
            if self._pending_countdown <= 0:
                fill_price = self._try_maker_fill(self._bar, self._pending_action)
                if fill_price is not None:
                    fee = self._get_fill_fee(self._pending_action)
                    self._execute_at(fill_price, self._pending_action, fee=fee)
                    self._cooldown_remaining = self.cooldown_steps
                # Order expires whether fill succeeded or not
                self._pending_action = None

        # ── 2. Queue new order if conditions allow ───────────────────
        target_pos = action - 1   # 0→-1 (Short), 1→0 (Flat), 2→+1 (Long)
        if (target_pos != self._position
                and self._pending_action is None
                and self._cooldown_remaining <= 0):
            self._pending_action    = action
            self._pending_countdown = self.latency_bars

        # ── 3. Advance bar ───────────────────────────────────────────
        self._bar  += 1
        self._step += 1
        current_price = self.closes[self._bar]
        prev_price    = self.closes[self._bar - 1]

        # ── 4. Differential Sharpe Ratio reward ─────────────────────
        bar_ret   = current_price / prev_price - 1.0
        delta_pnl = self._position * bar_ret

        # Net return after realistic costs (this is what DSR optimises)
        transaction_cost = ROUND_TRIP_COST     if fill_price is not None else 0.0
        step_penalty     = STEP_CHANGE_PENALTY if fill_price is not None else 0.0
        r_net = delta_pnl - transaction_cost - step_penalty

        # Update online EMA statistics
        self._dsr_A += self.eta * (r_net - self._dsr_A)
        self._dsr_B += self.eta * (r_net ** 2 - self._dsr_B)
        self._dsr_warmup += 1

        # DSR: marginal Sharpe contribution of r_net
        # Requires enough variance to have built up (warm-up guard)
        dsr_var = self._dsr_B - self._dsr_A ** 2
        if self._dsr_warmup >= int(1 / self.eta) and dsr_var > 1e-12:
            dsr_num = (
                self._dsr_B * (r_net - self._dsr_A)
                - 0.5 * self._dsr_A * (r_net ** 2 - self._dsr_B)
            )
            dsr = dsr_num / (dsr_var ** 1.5)
            reward = float(np.clip(dsr, -3.0, 3.0)) * DSR_SCALE
        else:
            # Fallback: raw net return until DSR has enough history
            reward = r_net * REWARD_SCALE

        # ── 5. Capital mark-to-market ────────────────────────────────
        self._capital *= (1.0 + delta_pnl)
        if self._capital > self._peak_capital:
            self._peak_capital = self._capital

        # ── 6. Decrement cooldown ────────────────────────────────────
        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1

        # ── 7. Termination ───────────────────────────────────────────
        terminated = self._step >= self.episode_len
        truncated  = False

        if terminated and self._position != 0:
            # Forced liquidation at last close (taker fee)
            close_ret = -self._position * TAKER_FEE
            self._capital *= (1.0 + close_ret)
            reward += close_ret * REWARD_SCALE
            self._position    = 0
            self._entry_price = 0.0

        obs  = self._get_obs()
        info = {
            "capital":   self._capital,
            "position":  self._position,
            "step":      self._step,
            "bar":       self._bar,
            "delta_pnl": delta_pnl,
            "filled":    fill_price is not None,
            "cooldown":  self._cooldown_remaining,
        }
        return obs, float(reward), terminated, truncated, info

    # ================================================================
    # Internals
    # ================================================================

    def _try_maker_fill(self, bar: int, action: int) -> float | None:
        """
        Maker-bias execution model.

        Opening from flat → limit order at close[bar-1]:
            Long:  fill if low[bar]  <= close[bar-1]  (market bid us)
            Short: fill if high[bar] >= close[bar-1]  (market ask us)
            Fill price = close[bar-1] (no adverse slippage)
            Returns None if condition not met (order expires).

        Close / reversal → always fill at close[bar] ± slippage.

        bar = fill bar (decision bar + latency_bars).
        """
        target_pos   = action - 1
        posted_price = self.closes[bar - 1]   # limit order price (decision bar close)

        # Opening a new position from flat — apply maker condition
        if self._position == 0 and target_pos != 0:
            if target_pos > 0:   # Long: market must come down to our bid
                if self.lows[bar] <= posted_price:
                    return posted_price
                return None
            else:                # Short: market must come up to our ask
                if self.highs[bar] >= posted_price:
                    return posted_price
                return None

        # Close or reversal — always fill with slippage
        return self._get_slippage_price(bar, action)

    def _get_slippage_price(self, bar: int, action: int) -> float:
        """3 bps fixed-fraction slippage for market-order fills."""
        close = self.closes[bar]
        target_pos = action - 1
        if target_pos > self._position:
            return close * (1.0 + SLIPPAGE_FRAC)
        elif target_pos < self._position:
            return close * (1.0 - SLIPPAGE_FRAC)
        return close

    def _get_fill_fee(self, action: int) -> float:
        """MAKER_FEE when opening from flat; TAKER_FEE for closes and reversals."""
        target_pos = action - 1
        if self._position == 0 and target_pos != 0:
            return MAKER_FEE
        return TAKER_FEE

    def _execute_at(self, fill_price: float, action: int, fee: float = TAKER_FEE):
        """Apply position change at fill_price, charging per-leg fee."""
        new_position = action - 1

        if self._position != 0:
            # Close existing: P&L = position × (fill/entry − 1) − fee
            raw_pnl = self._position * (fill_price / self._entry_price - 1.0)
            self._capital *= (1.0 + raw_pnl - fee)

        if new_position != 0:
            self._entry_price = fill_price
            self._capital    *= (1.0 - fee)
        else:
            self._entry_price = 0.0

        self._position = new_position

    def _get_obs(self) -> np.ndarray:
        """
        Flat observation: [lookback × n_features | position | upnl].

        During training, Gaussian noise (std=obs_noise_std) is added to the feature
        window before flattening. This acts as adversarial regularisation: the agent
        cannot memorise exact feature sequences and must learn robust patterns.
        Noise is NOT added to the position/upnl context variables.
        """
        window = self.features[self._bar - self.lookback: self._bar]

        if self.training and self.obs_noise_std > 0.0:
            noise = np.random.normal(0.0, self.obs_noise_std, window.shape).astype(np.float32)
            flat  = (window + noise).flatten()
        else:
            flat = window.flatten()

        upnl = 0.0
        if self._position != 0 and self._entry_price > 0:
            upnl = self._position * (self.closes[self._bar] / self._entry_price - 1.0)

        return np.append(flat, [float(self._position), float(upnl)]).astype(np.float32)


# ====================================================================
# Multi-symbol wrapper
# ====================================================================

class MultiSymbolEnv(gym.Env):
    """
    Wraps multiple CryptoTradingEnv instances (one per symbol).
    Each reset() randomly picks a symbol, giving the agent diverse
    market regimes to learn from.
    """

    def __init__(self, envs: list[CryptoTradingEnv]):
        super().__init__()
        self.envs    = envs
        self._active: CryptoTradingEnv = envs[0]
        self.observation_space = envs[0].observation_space
        self.action_space      = envs[0].action_space

    def reset(self, *, seed=None, options=None):
        idx = np.random.randint(len(self.envs))
        self._active = self.envs[idx]
        return self._active.reset(seed=seed, options=options)

    def step(self, action):
        return self._active.step(action)
