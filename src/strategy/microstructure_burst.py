"""
================================================================================
MICROSTRUCTURE MOMENTUM BURST DETECTOR
================================================================================

Detects short-lived, high-intensity liquidity imbalances (momentum bursts)
using tick-level microstructure analysis (log returns, acceleration, volume).

Target setup:
  - recent_return_3 > 0.12%
  - recent_return_5 > 0.20%
  - momentum is accelerating
  - volume confirms the surge

These bursts typically last 2–5 ticks and must be managed extremely tightly.
Max hold is 5 ticks.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, Tuple


class MicrostructureBurstStrategy:
    """
    Microstructure burst detector optimized for 10s tick data.
    Captures extreme short-term liquidity imbalances.
    """

    def __init__(
        self,
        rolling_window: int = 30,
        ret_3_threshold: float = 0.0012,
        ret_5_threshold: float = 0.0020,
        volume_ratio_min: float = 1.2,
        stop_loss_pct: float = 0.0025,
        profit_target_pct: float = 0.006,  # 0.6% target
        max_hold_ticks: int = 5,
        cooldown_ticks: int = 5,
        long_only: bool = True,
    ):
        # --- Detection Parameters ---
        self.rolling_window = rolling_window
        self.ret_3_threshold = ret_3_threshold
        self.ret_5_threshold = ret_5_threshold
        self.volume_ratio_min = volume_ratio_min

        # --- Trade Management ---
        self.stop_loss_pct = stop_loss_pct
        self.profit_target_pct = profit_target_pct
        self.max_hold_ticks = max_hold_ticks
        self.cooldown_ticks = cooldown_ticks
        self.long_only = long_only

        # --- State ---
        self.position: int = 0
        self.entry_price: float = 0.0
        self.ticks_held: int = 0
        self.ticks_since_last_trade: int = 999
        self.trade_log: list = []

        # --- History Buffers ---
        self.close_history: list = []
        self.volume_history: list = []

    # ─────────────────────────────────────────────────────────────────────────
    # DETECTION PIPELINE
    # ─────────────────────────────────────────────────────────────────────────
    def _detect_burst(self) -> str:
        """
        Computes microstructure features over the rolling window.
        Returns "BUY", "SELL", or "NONE".
        """
        if len(self.close_history) < self.rolling_window + 1:
            return "NONE"

        # Note: the user asked to compute log_returns = log(close_t / close_t-1)
        prices = np.array(self.close_history[-(self.rolling_window + 1):])
        log_returns = np.diff(np.log(prices))

        if len(log_returns) < 5:
            return "NONE"

        # recent_return_3 = sum(last 3 returns)
        recent_return_3 = np.sum(log_returns[-3:])
        
        # recent_return_5 = sum(last 5 returns)
        recent_return_5 = np.sum(log_returns[-5:])

        # momentum_acceleration = recent_return_3 - (recent_return_5 / 2)
        momentum_acceleration = recent_return_3 - (recent_return_5 / 2.0)

        # volume_ratio = current_volume / rolling_mean_volume
        if len(self.volume_history) >= self.rolling_window:
            current_vol = self.volume_history[-1]
            mean_vol = np.mean(self.volume_history[-self.rolling_window:])
            vol_ratio = (current_vol / mean_vol) if mean_vol > 0 else 1.0
        else:
            vol_ratio = 1.0  # Default if not enough volume data

        # BUY rule
        if (recent_return_3 > self.ret_3_threshold and 
            recent_return_5 > self.ret_5_threshold and 
            momentum_acceleration > 0 and 
            vol_ratio > self.volume_ratio_min):
            return "BUY"

        # SELL rule (symmetric for shorts if long_only is False)
        if not self.long_only:
            if (recent_return_3 < -self.ret_3_threshold and 
                recent_return_5 < -self.ret_5_threshold and 
                momentum_acceleration < 0 and 
                vol_ratio > self.volume_ratio_min):
                return "SELL"

        return "NONE"

    # ─────────────────────────────────────────────────────────────────────────
    # EXIT LOGIC
    # ─────────────────────────────────────────────────────────────────────────
    def check_exit(self, current_price: float) -> Tuple[bool, str]:
        """Strict timeframe and risk management for bursts."""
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

        # Very aggressive time exit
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
        Microstructure evaluation pipeline for one tick.
        """
        current_price = features.get('close', 0.0)
        current_volume = features.get('volume', 0.0)
        
        # We estimate a very fast move for this burst
        expected_move = 0.005  
        confidence = prediction.get('probability', 0.5) if prediction else 0.5

        # Update buffers
        if current_price > 0:
            self.close_history.append(current_price)
        if current_volume >= 0:
            self.volume_history.append(current_volume)
            
        if len(self.close_history) > 100:
            self.close_history = self.close_history[-50:]
        if len(self.volume_history) > 100:
            self.volume_history = self.volume_history[-50:]

        self.ticks_since_last_trade += 1

        result: Dict[str, Any] = {
            "action": "HOLD",
            "signal": "HOLD",
            "position": self.position,
            "size": 0.0,
            "reason": "",
            "pnl_pct": 0.0,
            "strategy": "microstructure_burst",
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

            return result

        # --- ENTRY CHECK ---
        if self.ticks_since_last_trade < self.cooldown_ticks:
            return result

        burst_dir = self._detect_burst()
        
        if burst_dir == "NONE":
            return result

        # ═══ ENTRY ═══
        size = capital * 0.40  # 40% position for rapid bursts

        self.position = 1 if burst_dir == "BUY" else -1
        self.entry_price = current_price
        self.ticks_held = 0
        self.ticks_since_last_trade = 0

        result["action"] = burst_dir
        result["signal"] = burst_dir
        result["position"] = self.position
        result["size"] = size
        result["reason"] = "MICROSTRUCTURE_BURST"
        result["confidence"] = max(confidence, 0.65)  # Boost confidence for manager
        result["expected_move"] = expected_move
        
        return result
