"""
================================================================================
DOUBLE LAG ALPHA STRATEGY
================================================================================

Exploits the statistically verified microstructure pattern:
  Lag-1 Autocorrelation = -0.24  (strong mean reversion)
  Lag-3 Autocorrelation = +0.14  (continuation momentum)

Pattern: Impulse → Reversal → Continuation
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, Tuple

class DoubleLagAlphaStrategy:
    def __init__(
        self,
        impulse_threshold: float = 0.0012,
        z_score_threshold: float = 2.0,
        vol_expansion_mult: float = 0.9,
        fee_aware_min_move: float = 0.0015,
        stop_loss_pct: float = 0.0025,
        profit_target_low: float = 0.0045,
        profit_target_high: float = 0.0070,
        max_hold_ticks: int = 6,
        cooldown_ticks: int = 4,
        long_only: bool = False,
    ):
        self.impulse_threshold = impulse_threshold
        self.z_score_threshold = z_score_threshold
        self.vol_expansion_mult = vol_expansion_mult
        self.fee_aware_min_move = fee_aware_min_move
        self.stop_loss_pct = stop_loss_pct
        self.profit_target_low = profit_target_low
        self.profit_target_high = profit_target_high
        self.max_hold_ticks = max_hold_ticks
        self.cooldown_ticks = cooldown_ticks
        self.long_only = long_only

        self.position: int = 0
        self.entry_price: float = 0.0
        self.ticks_held: int = 0
        self.ticks_since_last_trade: int = 999
        self.trade_log: list = []

        self.impulse_detected: bool = False
        self.impulse_direction: int = 0
        self.impulse_tick: int = 0
        self.impulse_price: float = 0.0
        self.reversal_confirmed: bool = False

        self.close_history: list = []
        self.volume_history: list = []
        self.vol_history: list = []

    def _detect_impulse(self, features: pd.Series) -> Tuple[bool, int]:
        if len(self.close_history) < 5: return False, 0
        prices = np.array(self.close_history[-4:])
        log_returns = np.diff(np.log(prices))
        recent_return_3 = np.sum(log_returns[-3:])
        z_score = features.get('ma_crossover_zscore', features.get('z_score', 0))
        if z_score is None: z_score = 0
        if abs(recent_return_3) > self.impulse_threshold or abs(float(z_score)) > self.z_score_threshold:
            return True, (1 if recent_return_3 > 0 else -1)
        return False, 0

    def _check_reversal(self) -> bool:
        if len(self.close_history) < 2: return False
        tick_return = np.log(self.close_history[-1] / self.close_history[-2])
        if self.impulse_direction == 1 and tick_return < 0: return True
        if self.impulse_direction == -1 and tick_return > 0: return True
        return False

    def _check_volatility_expansion(self) -> bool:
        if len(self.close_history) < 32: return False
        prices = np.array(self.close_history[-31:])
        log_returns = np.diff(np.log(prices))
        current_vol = np.std(log_returns)
        self.vol_history.append(current_vol)
        if len(self.vol_history) > 200: self.vol_history = self.vol_history[-150:]
        if len(self.vol_history) < 20: return True
        return current_vol >= np.median(self.vol_history) * self.vol_expansion_mult

    def _check_fee_viability(self) -> bool:
        if len(self.close_history) < 32: return False
        prices = np.array(self.close_history[-31:])
        log_returns = np.diff(np.log(prices))
        return (np.std(log_returns) * np.sqrt(3)) >= self.fee_aware_min_move

    def _check_exit(self, current_price: float) -> Tuple[bool, str]:
        if self.position == 0: return False, ""
        pnl = (current_price - self.entry_price) / self.entry_price if self.position > 0 else (self.entry_price - current_price) / self.entry_price
        if pnl <= -self.stop_loss_pct: return True, "STOP_LOSS"
        if pnl >= self.profit_target_high: return True, "PROFIT_TARGET"
        if self.ticks_held >= 3 and pnl >= self.profit_target_low: return True, "PROFIT_TARGET"
        if self.ticks_held >= self.max_hold_ticks: return True, "TIME_EXIT"
        return False, ""

    def run(self, features: pd.Series, capital: float, prediction: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        price = features.get('close', 0.0); vol = features.get('volume', 0.0); conf = prediction.get('probability', 0.5) if prediction else 0.5
        if price > 0: self.close_history.append(price)
        if vol >= 0: self.volume_history.append(vol)
        if len(self.close_history) > 150: self.close_history = self.close_history[-100:]
        if len(self.volume_history) > 150: self.volume_history = self.volume_history[-100:]
        self.ticks_since_last_trade += 1
        res = {"action": "HOLD", "signal": "HOLD", "position": self.position, "size": 0.0, "reason": "", "pnl_pct": 0.0, "strategy": "double_lag_alpha", "confidence": conf, "expected_move": 0.004}

        if self.position != 0:
            self.ticks_held += 1
            exit_flag, reason = self._check_exit(price)
            if exit_flag:
                pnl = (price - self.entry_price) / self.entry_price if self.position > 0 else (self.entry_price - price) / self.entry_price
                self.trade_log.append({"direction": "LONG" if self.position > 0 else "SHORT", "pnl_pct": pnl, "ticks_held": self.ticks_held, "exit_reason": reason})
                res.update({"action": "SELL" if self.position > 0 else "BUY", "reason": reason, "pnl_pct": pnl})
                self.position = 0; self.entry_price = 0.0; self.ticks_held = 0; self.ticks_since_last_trade = 0; self._reset_impulse_state(); return res
            return res

        if self.ticks_since_last_trade < self.cooldown_ticks: self._advance_impulse_state(); return res
        if not self.impulse_detected:
            detected, direction = self._detect_impulse(features)
            if detected: self.impulse_detected = True; self.impulse_direction = direction; self.impulse_tick = 0; self.impulse_price = price; self.reversal_confirmed = False
            return res
        self.impulse_tick += 1
        if self.impulse_tick > 4: self._reset_impulse_state(); return res
        if not self.reversal_confirmed and self.impulse_tick >= 1:
            if self._check_reversal(): self.reversal_confirmed = True
            elif self.impulse_tick >= 2: self._reset_impulse_state(); return res
        if self.reversal_confirmed and self.impulse_tick >= 2:
            if not self._check_volatility_expansion() or not self._check_fee_viability(): self._reset_impulse_state(); return res
            action = "BUY" if self.impulse_direction == 1 else "SELL"
            self.position = 1 if action == "BUY" else -1; self.entry_price = price; self.ticks_held = 0; self.ticks_since_last_trade = 0
            res.update({"action": action, "signal": action, "position": self.position, "size": capital * 0.35, "reason": "DOUBLE_LAG_ALPHA", "confidence": max(conf, 0.70)})
            self._reset_impulse_state(); return res
        return res

    def _reset_impulse_state(self): self.impulse_detected = False; self.impulse_direction = 0; self.impulse_tick = 0; self.impulse_price = 0.0; self.reversal_confirmed = False
    def _advance_impulse_state(self):
        if self.impulse_detected:
            self.impulse_tick += 1
            if self.impulse_tick > 4: self._reset_impulse_state()
