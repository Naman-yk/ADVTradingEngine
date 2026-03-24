"""
Trend Following Strategy — Fee-Aware Production Implementation.
See 'trend_following_mentorship.txt' for theoretical background.

COMPETITION MODE:
  - 0.2% round-trip fee → only trade when expected move > 0.25%
  - Smart holding: profit_target 0.5%, stop_loss 0.2%
  - Anti-overtrading cooldown: 6 ticks (60 seconds)
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple, Optional


class TrendFollowingStrategy:
    """
    Fee-aware trend-following strategy optimized for 10-second tick
    environments with 0.1% transaction fees.
    """

    def __init__(
        self,
        risk_fraction: float = 0.02,
        stop_loss_pct: float = 0.002,        # 0.2% tight stop (fee-aware)
        profit_target_pct: float = 0.005,    # 0.5% profit target (2.5:1 vs fee)
        max_hold_bars: int = 60,             # Hold up to 10 minutes
        cooldown_bars: int = 6,              # 60 seconds between trades
        max_exposure_pct: float = 0.55,      # Use most of the 60% cap
        model_confidence_threshold: float = 0.60,  # Stricter ML gate
        long_only: bool = False,
    ):
        # --- Risk Parameters (FEE-AWARE) ---
        self.risk_fraction = risk_fraction
        self.stop_loss_pct = stop_loss_pct
        self.profit_target_pct = profit_target_pct
        self.max_hold_bars = max_hold_bars
        self.cooldown_bars = cooldown_bars
        self.max_exposure_pct = max_exposure_pct
        self.model_confidence_threshold = model_confidence_threshold
        self.long_only = long_only

        # --- Fee-Aware Thresholds ---
        self.fee_threshold = 0.0025          # 0.25% minimum expected move
        self.min_displacement_pct = 0.0015   # 0.15% minimum price displacement

        # --- Position State ---
        self.position: int = 0
        self.entry_price: float = 0.0
        self.bars_held: int = 0
        self.bars_since_exit: int = 999
        self.last_signal_price: float = 0.0   # Track last reference price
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
        Estimates likely magnitude of price movement based on:
          - Volatility (higher vol = larger expected moves)
          - Momentum strength (strong momentum = directional move)
          - Z-score deviation (extreme deviation = reversion potential)
          - Model confidence (high confidence = stronger signal)

        Returns estimated move as a fraction (e.g., 0.003 = 0.3%).
        """
        vol = abs(features.get('volatility_zscore', 0))
        momentum = abs(features.get('momentum_zscore', 0))
        zscore = abs(features.get('ma_crossover_zscore', features.get('ma_crossover', 0)))

        # Base expected move from volatility
        base_move = vol * 0.002  # 1 z-score of vol ≈ 0.2% expected move

        # Momentum boost
        momentum_boost = momentum * 0.001

        # Z-score deviation boost
        zscore_boost = zscore * 0.0005

        expected_move = base_move + momentum_boost + zscore_boost

        # Model confidence multiplier
        if prediction:
            prob = prediction.get('probability', 0.5)
            if prob > self.model_confidence_threshold:
                expected_move *= (1.0 + (prob - 0.5))  # Up to 1.5x boost

        return expected_move

    # ─────────────────────────────────────────────────────────────────────────
    # SIGNAL GENERATION (with fee filter)
    # ─────────────────────────────────────────────────────────────────────────
    def generate_signal(
        self,
        features: pd.Series,
        prediction: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Fee-aware signal generation.
        Only fires when expected move exceeds fee threshold.
        """
        ma_cross = features.get('ma_crossover', 0)
        momentum = features.get('momentum_zscore', 0)

        # --- Technical Signal ---
        if ma_cross > 0 and momentum > 0.5:
            tech_signal = "BUY"
        elif ma_cross < 0 and momentum < -0.5:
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
                return "HOLD"  # Not confident enough

            if tech_signal == "BUY" and model_direction == 1:
                return "BUY"
            elif tech_signal == "SELL" and model_direction == 0:
                return "SELL" if not self.long_only else "HOLD"
            else:
                return "HOLD"  # Conflict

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
        Fee-aware entry filters:
          1. Must be flat
          2. Must pass cooldown (6 ticks = 60 sec)
          3. Must have valid signal
          4. Expected move must exceed fee threshold (0.25%)
          5. Price must have moved >= 0.15% from last signal reference
          6. Volatility must not be extreme
        """
        if self.position != 0:
            return False

        if self.bars_since_exit < self.cooldown_bars:
            return False

        signal = self.generate_signal(features, prediction)
        if signal == "HOLD":
            return False

        # --- FEE FILTER: Expected move must beat fees ---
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
        if abs(vol) > 3.0:
            return False  # Extreme vol = regime break
        if vol < 0.3:
            return False  # Too quiet = micro-moves won't beat fees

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
        Smart position holding:
          1. STOP_LOSS at 0.2% (just above fee cost)
          2. PROFIT_TARGET at 0.5% (2.5x the fee barrier)
          3. TIME_EXIT after 60 bars (10 minutes)
          4. SIGNAL_REVERSAL only on strong reversal
        """
        if self.position == 0:
            return False, ""

        if self.position > 0:
            pnl_pct = (current_price - self.entry_price) / self.entry_price
        else:
            pnl_pct = (self.entry_price - current_price) / self.entry_price

        # 1. STOP LOSS
        if pnl_pct <= -self.stop_loss_pct:
            return True, "STOP_LOSS"

        # 2. PROFIT TARGET
        if pnl_pct >= self.profit_target_pct:
            return True, "PROFIT_TARGET"

        # 3. TIME EXIT
        if self.bars_held >= self.max_hold_bars:
            return True, "TIME_EXIT"

        # 4. SIGNAL REVERSAL (only on strong signals)
        signal = self.generate_signal(features)
        if self.position > 0 and signal == "SELL":
            return True, "SIGNAL_REVERSAL"
        elif self.position < 0 and signal == "BUY":
            return True, "SIGNAL_REVERSAL"

        return False, ""

    # ─────────────────────────────────────────────────────────────────────────
    # POSITION SIZING
    # ─────────────────────────────────────────────────────────────────────────
    def position_size(
        self,
        capital: float,
        features: pd.Series,
    ) -> float:
        """
        Volatility-adjusted position sizing.
        Larger positions when volatility is moderate (sweet spot for fees).
        """
        vol_zscore = features.get('volatility_zscore', 1.0)

        if pd.isna(vol_zscore) or vol_zscore <= 0.1:
            vol_multiplier = 1.0
        else:
            vol_multiplier = max(0.2, min(2.0, 1.0 / vol_zscore))

        risk_capital = capital * self.risk_fraction
        raw_size = risk_capital * vol_multiplier * 10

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
        """
        Fee-aware tick processing. Returns trade decision with confidence
        and expected_move metadata.
        """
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
            "strategy": "trend_following",
            "confidence": confidence,
            "expected_move": expected_move,
        }

        # --- Check exit if in position ---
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

        # --- Check entry if flat ---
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
                result["reason"] = "MOMENTUM_BREAKOUT"
                result["confidence"] = confidence
                result["expected_move"] = expected_move
                return result

        signal = self.generate_signal(features, prediction)
        result["signal"] = signal
        result["position"] = self.position
        return result
