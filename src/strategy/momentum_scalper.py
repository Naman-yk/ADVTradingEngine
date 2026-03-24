"""
================================================================================
MOMENTUM SCALPER — Rapid Directional Surge Detector
================================================================================

BONUS STRATEGY for exceptional returns.

Unlike Trend Following (slow) or Volatility Breakout (waits for compression),
this strategy detects SUDDEN directional momentum bursts in real-time.

Detection Logic:
  1. Compute 5-tick rate of change (ROC)
  2. If ROC > 0.15% in 5 ticks → momentum surge detected
  3. Confirm with RSI acceleration (RSI rising fast)
  4. Confirm with ML model direction agreement
  5. Enter with tight stop (0.15%) and aggressive target (0.5%)
  6. Hold max 15 ticks (2.5 minutes)

This captures the "waterfall" or "rocket" moves that happen
when large orders hit the book.

Target: 3-8 high-quality trades per session, avg move > 0.4%.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, Tuple
import time


class MomentumScalperStrategy:
    """
    Detects and rides sudden directional surges.
    Optimized for high-fee environments where only big moves matter.
    """

    def __init__(
        self,
        roc_window: int = 5,
        roc_threshold: float = 0.0015,    # 0.15% in 5 ticks = strong surge
        rsi_accel_threshold: float = 5.0,  # RSI must have jumped 5+ points
        model_confidence_min: float = 0.55,
        stop_loss_pct: float = 0.0015,     # 0.15% tight stop
        profit_target_pct: float = 0.005,  # 0.5% target (3.3:1 R:R)
        max_hold_ticks: int = 15,          # 2.5 minutes max
        cooldown_ticks: int = 10,          # 100 seconds between scalps
        max_trades_session: int = 20,
        long_only: bool = True,
    ):
        self.roc_window = roc_window
        self.roc_threshold = roc_threshold
        self.rsi_accel_threshold = rsi_accel_threshold
        self.model_confidence_min = model_confidence_min
        self.stop_loss_pct = stop_loss_pct
        self.profit_target_pct = profit_target_pct
        self.max_hold_ticks = max_hold_ticks
        self.cooldown_ticks = cooldown_ticks
        self.max_trades_session = max_trades_session
        self.long_only = long_only

        # --- State ---
        self.position: int = 0
        self.entry_price: float = 0.0
        self.ticks_held: int = 0
        self.ticks_since_last_trade: int = 999
        self.session_trades: int = 0
        self.trade_log: list = []

        # --- History ---
        self.close_history: list = []
        self.rsi_history: list = []

    # ─────────────────────────────────────────────────────────────────────────
    # SURGE DETECTION
    # ─────────────────────────────────────────────────────────────────────────
    def _detect_momentum_surge(self) -> str:
        """
        Detects if price has surged significantly over the last few ticks.
        Returns "BUY", "SELL", or "NONE".
        """
        if len(self.close_history) < self.roc_window + 1:
            return "NONE"

        current = self.close_history[-1]
        past = self.close_history[-(self.roc_window + 1)]

        if past <= 0:
            return "NONE"

        roc = (current - past) / past

        if roc > self.roc_threshold:
            return "BUY"
        elif roc < -self.roc_threshold and not self.long_only:
            return "SELL"

        return "NONE"

    def _check_rsi_acceleration(self) -> bool:
        """RSI must be accelerating (jumped 5+ points recently)."""
        if len(self.rsi_history) < 3:
            return True  # No RSI history → allow

        recent_rsi = self.rsi_history[-1]
        older_rsi = self.rsi_history[-3]

        return abs(recent_rsi - older_rsi) > self.rsi_accel_threshold

    def _estimate_expected_move(self) -> float:
        """Estimate move based on recent momentum strength."""
        if len(self.close_history) < self.roc_window + 1:
            return 0.0

        current = self.close_history[-1]
        past = self.close_history[-(self.roc_window + 1)]
        if past <= 0:
            return 0.0

        roc = abs((current - past) / past)
        # Momentum tends to continue for ~2x the initial burst
        return roc * 2.0

    # ─────────────────────────────────────────────────────────────────────────
    # EXIT
    # ─────────────────────────────────────────────────────────────────────────
    def check_exit(self, current_price: float) -> Tuple[bool, str]:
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
    # RUN
    # ─────────────────────────────────────────────────────────────────────────
    def run(
        self,
        features: pd.Series,
        capital: float,
        prediction: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        current_price = features.get('close', 0.0)
        rsi = features.get('rsi', 50)
        expected_move = self._estimate_expected_move()
        confidence = prediction.get('probability', 0.5) if prediction else 0.5

        # Update buffers
        if current_price > 0:
            self.close_history.append(current_price)
        self.rsi_history.append(rsi)
        if len(self.close_history) > 200:
            self.close_history = self.close_history[-150:]
        if len(self.rsi_history) > 200:
            self.rsi_history = self.rsi_history[-150:]

        self.ticks_since_last_trade += 1

        result: Dict[str, Any] = {
            "action": "HOLD",
            "signal": "HOLD",
            "position": self.position,
            "size": 0.0,
            "reason": "",
            "pnl_pct": 0.0,
            "strategy": "momentum_scalper",
            "confidence": confidence,
            "expected_move": expected_move,
        }

        # --- EXIT ---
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

            return result

        # --- ENTRY ---
        if self.ticks_since_last_trade < self.cooldown_ticks:
            return result
        if self.session_trades >= self.max_trades_session:
            return result

        # Detect surge
        surge_dir = self._detect_momentum_surge()
        if surge_dir == "NONE":
            return result

        # RSI acceleration check
        if not self._check_rsi_acceleration():
            return result

        # ML confirmation
        if prediction:
            prob = prediction.get('probability', 0.5)
            direction = prediction.get('direction', None)
            if prob < self.model_confidence_min:
                return result
            if surge_dir == "BUY" and direction == 0:
                return result  # Model disagrees
            if surge_dir == "SELL" and direction == 1:
                return result

        # Expected move gate
        if expected_move < 0.003:
            return result

        # ═══ ENTRY ═══
        size = capital * 0.50

        self.position = 1 if surge_dir == "BUY" else -1
        self.entry_price = current_price
        self.ticks_held = 0
        self.session_trades += 1
        self.ticks_since_last_trade = 0

        result["action"] = surge_dir
        result["signal"] = surge_dir
        result["position"] = self.position
        result["size"] = size
        result["reason"] = "MOMENTUM_SURGE"
        result["confidence"] = confidence
        result["expected_move"] = expected_move
        return result
