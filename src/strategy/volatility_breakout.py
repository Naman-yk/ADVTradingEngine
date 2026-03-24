"""
================================================================================
VOLATILITY BREAKOUT STRATEGY — Compression→Explosion Detector
================================================================================

Detects periods of low volatility compression followed by explosive
directional breakouts. Only trades when the expected move exceeds
the 0.2% round-trip fee barrier.

This strategy captures the BEST trades in the session:
  - Tight range compression → energy builds
  - Explosive breakout → energy releases directionally
  - Volume confirmation → institutional conviction
  - ML confirmation → statistical validation

Target: 5-10 trades per session, avg move > 0.5%, win rate > 55%.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, Tuple
import time


class VolatilityBreakoutStrategy:
    """
    Adaptive Volatility Breakout Strategy for 10-second tick data.
    
    Detection Pipeline:
      1. Volatility Compression (rolling vol < 25th percentile)
      2. Range Compression (30-bar range < 0.3%)
      3. Breakout Detection (price > range_high * 1.002)
      4. Volume Confirmation (volume_ratio > 1.4)
      5. ML Confirmation (probability > 0.55)
      6. Expected Move Gate (expected > 0.4%)
    """

    def __init__(
        self,
        vol_window: int = 30,
        vol_compression_pctile: float = 25.0,
        range_window: int = 30,
        max_range_width: float = 0.003,
        breakout_buffer: float = 1.002,
        volume_ratio_min: float = 1.4,
        model_confidence_min: float = 0.55,
        min_expected_move: float = 0.004,
        stop_loss_pct: float = 0.0025,
        profit_target_pct: float = 0.007,
        max_hold_ticks: int = 25,
        max_trades_per_hour: int = 8,
        max_trades_session: int = 25,
        cooldown_ticks: int = 8,
        long_only: bool = True,
    ):
        # --- Detection Parameters ---
        self.vol_window = vol_window
        self.vol_compression_pctile = vol_compression_pctile
        self.range_window = range_window
        self.max_range_width = max_range_width
        self.breakout_buffer = breakout_buffer
        self.volume_ratio_min = volume_ratio_min
        self.model_confidence_min = model_confidence_min
        self.min_expected_move = min_expected_move

        # --- Trade Management ---
        self.stop_loss_pct = stop_loss_pct
        self.profit_target_pct = profit_target_pct
        self.max_hold_ticks = max_hold_ticks
        self.max_trades_per_hour = max_trades_per_hour
        self.max_trades_session = max_trades_session
        self.cooldown_ticks = cooldown_ticks
        self.long_only = long_only

        # --- State ---
        self.position: int = 0
        self.entry_price: float = 0.0
        self.ticks_held: int = 0
        self.ticks_since_last_trade: int = 999
        self.session_trades: int = 0
        self.hour_trades: int = 0
        self.hour_start: float = time.time()
        self.trade_log: list = []

        # --- History Buffers ---
        self.close_history: list = []
        self.volume_history: list = []
        self.vol_history: list = []

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 1: VOLATILITY COMPRESSION DETECTOR
    # ─────────────────────────────────────────────────────────────────────────
    def _detect_vol_compression(self) -> bool:
        """
        Returns True if current volatility is below 25th percentile
        of recent volatility history → market is coiling.
        """
        if len(self.close_history) < self.vol_window + 5:
            return False

        prices = np.array(self.close_history[-self.vol_window:])
        log_returns = np.diff(np.log(prices))
        current_vol = np.std(log_returns)

        self.vol_history.append(current_vol)
        if len(self.vol_history) > 300:
            self.vol_history = self.vol_history[-200:]

        if len(self.vol_history) < 30:
            return False

        threshold = np.percentile(self.vol_history, self.vol_compression_pctile)
        return current_vol < threshold

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 2: RANGE COMPRESSION
    # ─────────────────────────────────────────────────────────────────────────
    def _detect_range_compression(self) -> Tuple[bool, float, float]:
        """
        Returns (is_compressed, range_high, range_low).
        Range is compressed when width < 0.3% of current price.
        """
        if len(self.close_history) < self.range_window:
            return False, 0.0, 0.0

        recent = self.close_history[-self.range_window:]
        range_high = max(recent)
        range_low = min(recent)
        current = self.close_history[-1]

        if current <= 0:
            return False, 0.0, 0.0

        range_width = (range_high - range_low) / current
        return range_width < self.max_range_width, range_high, range_low

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 3: BREAKOUT DETECTION
    # ─────────────────────────────────────────────────────────────────────────
    def _detect_breakout(self, current_price: float, range_high: float, range_low: float) -> str:
        """
        Detects if price has broken out of the compressed range.
        Returns "BUY", "SELL", or "NONE".
        """
        if current_price > range_high * self.breakout_buffer:
            return "BUY"
        elif not self.long_only and current_price < range_low * (2.0 - self.breakout_buffer):
            return "SELL"
        return "NONE"

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 4: VOLUME CONFIRMATION
    # ─────────────────────────────────────────────────────────────────────────
    def _check_volume_confirmation(self) -> bool:
        """Volume must be 1.4x above rolling mean to confirm breakout."""
        if len(self.volume_history) < self.range_window:
            return True  # No volume data → allow (some APIs don't give volume)

        current_vol = self.volume_history[-1]
        mean_vol = np.mean(self.volume_history[-self.range_window:])

        if mean_vol <= 0:
            return True

        return (current_vol / mean_vol) > self.volume_ratio_min

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 6: EXPECTED MOVE ESTIMATION
    # ─────────────────────────────────────────────────────────────────────────
    def _estimate_expected_move(self) -> float:
        """
        Estimates expected move = current_vol * sqrt(holding_period).
        For 10-second ticks, sqrt(10 ticks) ≈ 3.16.
        """
        if len(self.close_history) < self.vol_window:
            return 0.0

        prices = np.array(self.close_history[-self.vol_window:])
        log_returns = np.diff(np.log(prices))
        vol = np.std(log_returns)

        return vol * np.sqrt(10)

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 8: TRADE LIMITS
    # ─────────────────────────────────────────────────────────────────────────
    def _check_trade_limits(self) -> bool:
        """Enforces per-hour and per-session trade caps."""
        # Reset hourly counter every hour
        if time.time() - self.hour_start > 3600:
            self.hour_trades = 0
            self.hour_start = time.time()

        if self.hour_trades >= self.max_trades_per_hour:
            return False
        if self.session_trades >= self.max_trades_session:
            return False
        if self.ticks_since_last_trade < self.cooldown_ticks:
            return False

        return True

    # ─────────────────────────────────────────────────────────────────────────
    # EXIT LOGIC
    # ─────────────────────────────────────────────────────────────────────────
    def check_exit(self, current_price: float) -> Tuple[bool, str]:
        """Smart exit with asymmetric payoff."""
        if self.position == 0:
            return False, ""

        if self.position > 0:
            pnl_pct = (current_price - self.entry_price) / self.entry_price
        else:
            pnl_pct = (self.entry_price - current_price) / self.entry_price

        if pnl_pct <= -self.stop_loss_pct:
            return True, "STOP_LOSS"

        if pnl_pct >= self.profit_target_pct:
            return True, "PROFIT_TARGET"

        if self.ticks_held >= self.max_hold_ticks:
            return True, "TIME_EXIT"

        return False, ""

    # ─────────────────────────────────────────────────────────────────────────
    # RUN — One Tick
    # ─────────────────────────────────────────────────────────────────────────
    def run(
        self,
        features: pd.Series,
        capital: float,
        prediction: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Full breakout detection pipeline for one tick.
        """
        current_price = features.get('close', 0.0)
        current_volume = features.get('volume', 0)
        expected_move = self._estimate_expected_move()
        confidence = prediction.get('probability', 0.5) if prediction else 0.5

        # Update buffers
        if current_price > 0:
            self.close_history.append(current_price)
        if current_volume > 0:
            self.volume_history.append(current_volume)
        if len(self.close_history) > 300:
            self.close_history = self.close_history[-200:]
        if len(self.volume_history) > 300:
            self.volume_history = self.volume_history[-200:]

        self.ticks_since_last_trade += 1

        result: Dict[str, Any] = {
            "action": "HOLD",
            "signal": "HOLD",
            "position": self.position,
            "size": 0.0,
            "reason": "",
            "pnl_pct": 0.0,
            "strategy": "volatility_breakout",
            "confidence": confidence,
            "expected_move": expected_move,
        }

        # --- EXIT CHECK ---
        if self.position != 0:
            self.ticks_held += 1
            should_exit, reason = self.check_exit(current_price)

            if should_exit:
                if self.position > 0:
                    pnl_pct = (current_price - self.entry_price) / self.entry_price
                else:
                    pnl_pct = (self.entry_price - current_price) / self.entry_price

                self.trade_log.append({
                    "entry_price": self.entry_price,
                    "exit_price": current_price,
                    "direction": "LONG" if self.position > 0 else "SHORT",
                    "pnl_pct": pnl_pct,
                    "ticks_held": self.ticks_held,
                    "exit_reason": reason,
                })

                result["action"] = "SELL" if self.position > 0 else "BUY"
                result["reason"] = reason
                result["pnl_pct"] = pnl_pct

                self.position = 0
                self.entry_price = 0.0
                self.ticks_held = 0
                self.ticks_since_last_trade = 0
                return result

            return result  # Still holding, no action

        # --- ENTRY CHECK (Full Breakout Pipeline) ---
        if not self._check_trade_limits():
            return result

        # Step 1: Vol compression
        is_vol_compressed = self._detect_vol_compression()

        # Step 2: Range compression
        is_range_compressed, range_high, range_low = self._detect_range_compression()

        # Need AT LEAST ONE compression signal
        if not is_vol_compressed and not is_range_compressed:
            return result

        # Step 3: Breakout detection
        breakout_dir = self._detect_breakout(current_price, range_high, range_low)
        if breakout_dir == "NONE":
            return result

        # Step 4: Volume confirmation
        if not self._check_volume_confirmation():
            result["reason"] = "NO_VOLUME_CONFIRM"
            return result

        # Step 5: ML confirmation
        if prediction:
            prob = prediction.get('probability', 0.5)
            if prob < self.model_confidence_min:
                result["reason"] = "LOW_ML_CONFIDENCE"
                return result

        # Step 6: Expected move gate
        if expected_move < self.min_expected_move:
            result["reason"] = "EXPECTED_MOVE_TOO_LOW"
            return result

        # ═══ ALL GATES PASSED → BREAKOUT ENTRY ═══
        size = capital * 0.55  # Aggressive sizing for high-conviction breakouts

        self.position = 1 if breakout_dir == "BUY" else -1
        self.entry_price = current_price
        self.ticks_held = 0
        self.session_trades += 1
        self.hour_trades += 1
        self.ticks_since_last_trade = 0

        result["action"] = breakout_dir
        result["signal"] = breakout_dir
        result["position"] = self.position
        result["size"] = size
        result["reason"] = "VOLATILITY_BREAKOUT"
        result["confidence"] = confidence
        result["expected_move"] = expected_move
        return result
