"""
Funding Rate Arbitrage Strategy — Production Implementation.
See 'funding_arbitrage_mentorship.txt' for theoretical background.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple, Optional


class FundingArbitrageStrategy:
    """
    Delta-neutral funding rate arbitrage for crypto perpetual futures.

    This strategy is MARKET NEUTRAL — it does not care about price direction.
    It collects funding rate payments by holding a hedged position
    (long spot + short perp, or vice versa).

    Key Design:
      - Always evaluated FIRST by the StrategyManager (risk-free yield)
      - Position sizing is larger (lower risk per dollar deployed)
      - Exit based on yield compression, not price action
    """

    def __init__(
        self,
        min_apy_threshold: float = 0.20,
        exit_apy_threshold: float = 0.05,
        max_allocation_pct: float = 0.40,
        max_hold_bars: int = 90,
        cooldown_bars: int = 5,
    ):
        # --- Strategy Parameters ---
        self.min_apy = min_apy_threshold      # Enter if APY > 20%
        self.exit_apy = exit_apy_threshold    # Exit if APY < 5%
        self.max_allocation_pct = max_allocation_pct  # Deploy up to 40%
        self.max_hold_bars = max_hold_bars    # Max 90 bars (funding cycles)
        self.cooldown_bars = cooldown_bars

        # --- Position State ---
        self.position: int = 0               # +1 positive arb, -1 reverse arb, 0 flat
        self.entry_apy: float = 0.0
        self.cumulative_yield: float = 0.0
        self.bars_held: int = 0
        self.bars_since_exit: int = 999
        self.allocated_capital: float = 0.0
        self.trade_log: list = []

    # ─────────────────────────────────────────────────────────────────────────
    # SIGNAL GENERATION
    # ─────────────────────────────────────────────────────────────────────────
    def generate_signal(
        self,
        features: pd.Series,
        prediction: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Detects funding rate arbitrage opportunity.

        Signal Rules:
          EXECUTE_ARB         → Funding > 20% APY (longs pay shorts)
          EXECUTE_REVERSE_ARB → Funding < -20% APY (shorts pay longs)
          HOLD                → Funding rate too low to justify capital lock-up
        """
        funding_rate_8h = features.get('funding_rate', 0.0)
        if pd.isna(funding_rate_8h):
            return "HOLD"

        # Annualize: 3 funding periods/day × 365 days = 1095
        annualized_apy = (1 + abs(funding_rate_8h)) ** 1095 - 1

        if funding_rate_8h > 0 and annualized_apy > self.min_apy:
            return "BUY"   # Positive arb: long spot, short perp
        elif funding_rate_8h < 0 and annualized_apy > self.min_apy:
            return "SELL"  # Reverse arb: short spot, long perp
        else:
            return "HOLD"

    # ─────────────────────────────────────────────────────────────────────────
    # ENTRY LOGIC
    # ─────────────────────────────────────────────────────────────────────────
    def check_entry(
        self,
        features: pd.Series,
        prediction: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        Enter when funding rate indicates attractive yield.

        Filters:
          1. Must be flat
          2. Must pass cooldown
          3. Funding rate must exceed minimum APY threshold
        """
        if self.position != 0:
            return False

        if self.bars_since_exit < self.cooldown_bars:
            return False

        signal = self.generate_signal(features)
        return signal != "HOLD"

    # ─────────────────────────────────────────────────────────────────────────
    # EXIT LOGIC
    # ─────────────────────────────────────────────────────────────────────────
    def check_exit(
        self,
        features: pd.Series,
        current_price: float,
    ) -> Tuple[bool, str]:
        """
        Exit when yield compresses or max hold time reached.

        Exit Reasons:
          1. YIELD_COMPRESSION — Funding fell below exit threshold (not worth the capital)
          2. FUNDING_FLIP      — Funding direction reversed (we'd be PAYING instead of collecting)
          3. TIME_EXIT         — Held too long
        """
        if self.position == 0:
            return False, ""

        funding_rate_8h = features.get('funding_rate', 0.0)
        if pd.isna(funding_rate_8h):
            funding_rate_8h = 0.0

        annualized_apy = (1 + abs(funding_rate_8h)) ** 1095 - 1

        # 1. YIELD COMPRESSION
        if annualized_apy < self.exit_apy:
            return True, "YIELD_COMPRESSION"

        # 2. FUNDING FLIP (we're now paying instead of collecting)
        if self.position > 0 and funding_rate_8h < 0:
            return True, "FUNDING_FLIP"
        elif self.position < 0 and funding_rate_8h > 0:
            return True, "FUNDING_FLIP"

        # 3. TIME EXIT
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
        """
        Funding arb sizing is LARGER than directional because it is delta-neutral.
        Higher APY → larger allocation (more attractive opportunity).
        """
        funding_rate_8h = features.get('funding_rate', 0.0)
        if pd.isna(funding_rate_8h):
            return 0.0

        annualized_apy = (1 + abs(funding_rate_8h)) ** 1095 - 1

        # Scale allocation: 20% APY → base, 50%+ APY → max
        scale = min(1.0, annualized_apy / 0.50)  # Linear scale to 50% cap
        allocation = capital * self.max_allocation_pct * (0.5 + 0.5 * scale)

        return allocation

    # ─────────────────────────────────────────────────────────────────────────
    # RUN — One Tick of the Trading Loop
    # ─────────────────────────────────────────────────────────────────────────
    def run(
        self,
        features: pd.Series,
        capital: float,
        prediction: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Processes one market tick for funding arbitrage.

        Flow:
          1. If in position → accrue yield, check exit
          2. If flat → check entry
        """
        current_price = features.get('close', 0.0)
        funding_rate = features.get('funding_rate', 0.0)

        result: Dict[str, Any] = {
            "action": "HOLD",
            "signal": "HOLD",
            "position": self.position,
            "size": 0.0,
            "reason": "",
            "pnl_pct": 0.0,
            "cumulative_yield": self.cumulative_yield,
            "strategy": "funding_arbitrage",
        }

        # --- Check exit / accrue yield ---
        if self.position != 0:
            self.bars_held += 1

            # Accrue funding yield each bar
            if not pd.isna(funding_rate):
                yield_this_bar = abs(self.allocated_capital * funding_rate)
                self.cumulative_yield += yield_this_bar

            should_exit, reason = self.check_exit(features, current_price)

            if should_exit:
                yield_pct = self.cumulative_yield / self.allocated_capital if self.allocated_capital > 0 else 0

                self.trade_log.append({
                    "direction": "POSITIVE_ARB" if self.position > 0 else "REVERSE_ARB",
                    "cumulative_yield": self.cumulative_yield,
                    "yield_pct": yield_pct,
                    "bars_held": self.bars_held,
                    "exit_reason": reason,
                })

                result["action"] = "CLOSE_ARB"
                result["reason"] = reason
                result["pnl_pct"] = yield_pct
                result["cumulative_yield"] = self.cumulative_yield

                self.position = 0
                self.cumulative_yield = 0.0
                self.allocated_capital = 0.0
                self.bars_held = 0
                self.bars_since_exit = 0
                return result

            result["cumulative_yield"] = self.cumulative_yield

        # --- Check entry ---
        if self.position == 0:
            self.bars_since_exit += 1

            if self.check_entry(features):
                signal = self.generate_signal(features)
                size = self.position_size(capital, features)

                self.position = 1 if signal == "BUY" else -1
                self.allocated_capital = size
                self.cumulative_yield = 0.0
                self.bars_held = 0

                result["action"] = signal
                result["signal"] = signal
                result["position"] = self.position
                result["size"] = size
                result["reason"] = "ENTRY"
                return result

        signal = self.generate_signal(features)
        result["signal"] = signal
        result["position"] = self.position
        return result
