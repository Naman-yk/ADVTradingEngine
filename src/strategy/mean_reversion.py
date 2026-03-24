"""
Mean Reversion Strategy — Fee-Aware Production Implementation.
See 'mean_reversion_mentorship.txt' for theoretical background.

COMPETITION MODE:
  - 0.2% round-trip fee → only trade when expected move > 0.30%
  - Smart holding: profit_target 0.4%, stop_loss 0.2%
  - Anti-overtrading cooldown: 6 ticks (60 seconds)
  - Tighter risk than trend following (mean reversion blowup risk)
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple, Optional


class MeanReversionStrategy:
    """
    Fee-aware mean reversion strategy optimized for 10-second tick
    environments with 0.1% transaction fees.
    """

    def __init__(
        self,
        rsi_overbought: float = 70.0,
        rsi_oversold: float = 30.0,
        zscore_entry: float = 2.0,
        risk_fraction: float = 0.015,
        stop_loss_pct: float = 0.002,        # 0.2% tight stop (fee-aware)
        profit_target_pct: float = 0.004,    # 0.4% profit target (2x fee)
        max_hold_bars: int = 40,             # Hold up to ~7 minutes
        cooldown_bars: int = 6,              # 60 seconds between trades
        max_exposure_pct: float = 0.40,      # More conservative than trend
        model_confidence_threshold: float = 0.60,  # Strict ML gate
        long_only: bool = False,
    ):
        # --- Strategy Parameters ---
        self.overbought = rsi_overbought
        self.oversold = rsi_oversold
        self.zscore_entry = zscore_entry

        # --- Risk Parameters (FEE-AWARE, TIGHT) ---
        self.risk_fraction = risk_fraction
        self.stop_loss_pct = stop_loss_pct
        self.profit_target_pct = profit_target_pct
        self.max_hold_bars = max_hold_bars
        self.cooldown_bars = cooldown_bars
        self.max_exposure_pct = max_exposure_pct
        self.model_confidence_threshold = model_confidence_threshold
        self.long_only = long_only

        # --- Fee-Aware Thresholds ---
        self.fee_threshold = 0.0030          # 0.30% (slightly higher for MR risk)
        self.min_displacement_pct = 0.0015   # 0.15% minimum price displacement

        # --- Position State ---
        self.position: int = 0
        self.entry_price: float = 0.0
        self.bars_held: int = 0
        self.bars_since_exit: int = 999
        self.last_signal_price: float = 0.0
        self.trade_log: list = []

    # ─────────────────────────────────────────────────────────────────────────
    # FEE-AWARE EXPECTED MOVE ESTIMATOR
    # ─────────────────────────────────────────────────────────────────────────
    def estimate_expected_move(
        self,
        features: pd.Series,
        prediction: Optional[Dict[str, Any]] = None,
    ) -> float:
        """
        Estimates expected move for mean reversion trades.
        Mean reversion expects price to SNAP BACK to the mean,
        so the expected move is proportional to the z-score distance.
        """
        vol = abs(features.get('volatility_zscore', 0))
        zscore = abs(features.get('ma_crossover_zscore', features.get('ma_crossover', 0)))
        rsi = features.get('rsi', 50)
        rsi_distance = abs(rsi - 50) / 50  # 0.0 to 1.0

        # Base: distance from mean → expected snap-back
        base_move = zscore * 0.0015
        rsi_boost = rsi_distance * 0.002
        vol_boost = vol * 0.001

        expected_move = base_move + rsi_boost + vol_boost

        if prediction:
            prob = prediction.get('probability', 0.5)
            if prob > self.model_confidence_threshold:
                expected_move *= (1.0 + (prob - 0.5))

        return expected_move

    # ─────────────────────────────────────────────────────────────────────────
    # SIGNAL GENERATION (fee-aware)
    # ─────────────────────────────────────────────────────────────────────────
    def generate_signal(
        self,
        features: pd.Series,
        prediction: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Fee-aware mean reversion signal.
        RSI + Z-Score confluence with strict ML confidence gate.
        """
        rsi = features.get('rsi', 50)
        zscore = features.get('ma_crossover_zscore', 0)

        if rsi < self.oversold or zscore < -self.zscore_entry:
            tech_signal = "BUY"
        elif rsi > self.overbought or zscore > self.zscore_entry:
            tech_signal = "SELL"
        else:
            tech_signal = "HOLD"

        if self.long_only and tech_signal == "SELL":
            tech_signal = "HOLD"

        # --- Model Confidence Gate (strict 60%) ---
        if prediction and tech_signal != "HOLD":
            model_direction = prediction.get('direction', None)
            model_prob = prediction.get('probability', 0.5)

            if model_prob < self.model_confidence_threshold:
                return "HOLD"

            if tech_signal == "BUY" and model_direction == 1:
                return "BUY"
            elif tech_signal == "SELL" and model_direction == 0:
                return "SELL" if not self.long_only else "HOLD"
            else:
                return "HOLD"
            return tech_signal

        return tech_signal

    # ─────────────────────────────────────────────────────────────────────────
    # ENTRY LOGIC (fee-aware)
    # ─────────────────────────────────────────────────────────────────────────
    def check_entry(
        self,
        features: pd.Series,
        prediction: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        Fee-aware entry for mean reversion:
          1. Must be flat
          2. Must pass cooldown (6 ticks)
          3. Must have valid signal
          4. Expected move > fee_threshold (0.30%)
          5. Price displacement > 0.15%
          6. Volatility in sweet spot (0.5 - 3.0)
        """
        if self.position != 0:
            return False

        if self.bars_since_exit < self.cooldown_bars:
            return False

        signal = self.generate_signal(features, prediction)
        if signal == "HOLD":
            return False

        # --- FEE FILTER ---
        expected_move = self.estimate_expected_move(features, prediction)
        if expected_move < self.fee_threshold:
            return False

        # --- MINIMUM PRICE DISPLACEMENT ---
        current_price = features.get('close', 0)
        if self.last_signal_price > 0 and current_price > 0:
            displacement = abs(current_price - self.last_signal_price) / self.last_signal_price
            if displacement < self.min_displacement_pct:
                return False

        # --- VOLATILITY REGIME FILTER ---
        vol = features.get('volatility_zscore', 0)
        if vol < 0.5 or vol > 3.0:
            return False

        return True

    # ─────────────────────────────────────────────────────────────────────────
    # EXIT LOGIC (smart holding)
    # ─────────────────────────────────────────────────────────────────────────
    def check_exit(
        self,
        features: pd.Series,
        current_price: float,
    ) -> Tuple[bool, str]:
        """
        Smart exits:
          1. STOP_LOSS at 0.2%
          2. PROFIT_TARGET at 0.4%
          3. MEAN_REVERSION complete (RSI neutral)
          4. TIME_EXIT after 40 bars (~7 min)
        """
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

        # Mean reversion complete
        rsi = features.get('rsi', 50)
        if self.position > 0 and 45 <= rsi <= 55:
            if pnl_pct > 0.001:  # Only exit if at least covering fees
                return True, "MEAN_REVERSION"
        elif self.position < 0 and 45 <= rsi <= 55:
            if pnl_pct > 0.001:
                return True, "MEAN_REVERSION"

        if self.bars_held >= self.max_hold_bars:
            return True, "TIME_EXIT"

        return False, ""

    # ─────────────────────────────────────────────────────────────────────────
    # POSITION SIZING
    # ─────────────────────────────────────────────────────────────────────────
    def position_size(
        self,
        capital: float,
        features: pd.Series,
    ) -> float:
        """Kelly-influenced sizing scaled by distance from mean."""
        rsi = features.get('rsi', 50)
        distance = abs(rsi - 50) / 50

        raw_size = capital * self.risk_fraction * (1 + distance)
        max_size = capital * self.max_exposure_pct
        return min(raw_size, max_size)

    # ─────────────────────────────────────────────────────────────────────────
    # RUN — One Tick
    # ─────────────────────────────────────────────────────────────────────────
    def run(
        self,
        features: pd.Series,
        capital: float,
        prediction: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Fee-aware tick processing with confidence and expected_move metadata."""
        current_price = features.get('close', 0.0)
        expected_move = self.estimate_expected_move(features, prediction)
        confidence = prediction.get('probability', 0.5) if prediction else 0.5

        result: Dict[str, Any] = {
            "action": "HOLD",
            "signal": "HOLD",
            "position": self.position,
            "size": 0.0,
            "reason": "",
            "pnl_pct": 0.0,
            "strategy": "mean_reversion",
            "confidence": confidence,
            "expected_move": expected_move,
        }

        # --- Check exit ---
        if self.position != 0:
            self.bars_held += 1
            should_exit, reason = self.check_exit(features, current_price)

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
                    "bars_held": self.bars_held,
                    "exit_reason": reason,
                })

                result["action"] = "SELL" if self.position > 0 else "BUY"
                result["reason"] = reason
                result["pnl_pct"] = pnl_pct

                self.position = 0
                self.entry_price = 0.0
                self.bars_held = 0
                self.bars_since_exit = 0
                self.last_signal_price = current_price
                return result

        # --- Check entry ---
        if self.position == 0:
            self.bars_since_exit += 1

            if self.check_entry(features, prediction):
                signal = self.generate_signal(features, prediction)
                size = self.position_size(capital, features)

                self.position = 1 if signal == "BUY" else -1
                self.entry_price = current_price
                self.last_signal_price = current_price
                self.bars_held = 0

                result["action"] = signal
                result["signal"] = signal
                result["position"] = self.position
                result["size"] = size
                result["reason"] = "MEAN_REVERSION_SIGNAL"
                result["confidence"] = confidence
                result["expected_move"] = expected_move
                return result

        signal = self.generate_signal(features, prediction)
        result["signal"] = signal
        result["position"] = self.position
        return result
