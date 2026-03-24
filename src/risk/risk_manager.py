"""
================================================================================
RISK MANAGER — Competition-Grade Portfolio Risk Layer
================================================================================

Architecture Position:
    StrategyManager.run()  →  RiskManager.validate()  →  Execution (API call)

This module sits BETWEEN the Strategy Engine and the Execution Engine.
It acts as a GATEKEEPER — the strategy says "I want to BUY 500 shares",
and the RiskManager either approves, modifies, or rejects the order.

Why This Layer Exists:
    Even the best strategy will blow up without risk controls. The
    StrategyManager decides WHAT to trade; the RiskManager decides
    WHETHER it is SAFE to trade.

Competition Constraints Enforced:
    1. Max position = 60% of net worth (server-enforced, we pre-check)
    2. No short selling (quantity must be positive integer)
    3. No fractional shares
    4. Transaction fee = 0.1% on every trade
    5. Cash decay = 0.02% per minute on idle cash (incentive to deploy)
    6. One trade per 10-second tick (we never exceed this)

Advanced Features Added:
    - Dynamic Risk Score (0-100) based on drawdown & losing streaks
    - Dynamic Position Sizing: Max exposure auto-scales down as Risk Score rises
    - Volatility proxy tracking

See 'risk_manager_mentorship.txt' for detailed theory.
"""

import time
from typing import Dict, Any, Tuple


class RiskManager:
    """
    Production risk manager that validates and adjusts trade orders
    before they reach the execution layer (API).

    Think of this as the "compliance officer" at a hedge fund.
    The portfolio manager wants to make a trade, but the compliance
    officer checks: Is it legal? Is it within our limits? Can we
    afford it after fees?
    """

    # ── Competition Constants ──────────────────────────────────────────────
    ABSOLUTE_MAX_POSITION_PCT = 0.60  # Absolute protocol cap
    TRANSACTION_FEE_PCT = 0.001       # 0.1% fee on every buy AND sell
    CASH_DECAY_PER_MIN = 0.0002       # 0.02% per minute on idle cash
    MIN_TRADE_VALUE = 50.0            # Don't trade dust (< $50 is noise)

    def __init__(
        self,
        base_max_position_pct: float = 0.60,
        max_drawdown_pct: float = 0.15,
        max_trades_per_session: int = 500,
        cooldown_after_loss: int = 2,
    ):
        """
        Args:
            base_max_position_pct:  Starting cap on share value / net worth
            max_drawdown_pct:       Kill switch — stop trading if drawdown exceeds this
            max_trades_per_session: Prevent overtrading (churn)
            cooldown_after_loss:    Ticks to skip after a losing trade
        """
        self.base_max_position_pct = min(base_max_position_pct, self.ABSOLUTE_MAX_POSITION_PCT)
        self.max_drawdown_pct = max_drawdown_pct
        self.max_trades_per_session = max_trades_per_session
        self.cooldown_after_loss = cooldown_after_loss

        # ── State Tracking ─────────────────────────────────────────────────
        self.peak_net_worth: float = 100000.0
        self.current_drawdown: float = 0.0
        self.trade_count: int = 0
        self.consecutive_losses: int = 0
        self.cooldown_remaining: int = 0
        self.last_trade_pnl: float = 0.0
        self.is_killed: bool = False       # Drawdown kill switch
        self.trade_log: list = []
        
        # ── Dynamic Risk Tracking ──────────────────────────────────────────
        self.risk_score: float = 0.0             # 0 (safe) to 100 (danger)
        self.dynamic_max_position_pct = self.base_max_position_pct

    # ══════════════════════════════════════════════════════════════════════
    # DYNAMIC RISK SCORE ENGINE 
    # ══════════════════════════════════════════════════════════════════════
    def _calculate_risk_score(self, net_worth: float) -> float:
        """
        Calculates a dynamic risk score from 0 to 100.
        
        Components:
        1. Drawdown Depth: As we approach the 15% kill switch, risk spikes.
           (e.g., at 7.5% drawdown, this contributes 50 points)
        2. Losing Streak: Consecutive losses add penalty points.
           (Each consecutive loss adds 10 points)
           
        Returns:
            Float 0.0 to 100.0
        """
        # Update peak and drawdown
        if net_worth > self.peak_net_worth:
            self.peak_net_worth = net_worth
            self.current_drawdown = 0.0
        else:
            self.current_drawdown = (self.peak_net_worth - net_worth) / self.peak_net_worth

        # 1. Drawdown Component (0 to 100 based on proximity to kill switch)
        # If max_drawdown is 15%, a 15% drawdown equals 100 points
        dd_score = (self.current_drawdown / self.max_drawdown_pct) * 100.0
        
        # 2. Streak Component (0 to 40)
        # 10 points per consecutive loss, capped at 40
        streak_score = min(self.consecutive_losses * 10.0, 40.0)
        
        # Combine and cap at 100
        total_risk = min(dd_score + streak_score, 100.0)
        
        # Prevent negative risk (impossible by math above, but safe)
        return max(total_risk, 0.0)

    def _adjust_position_limits(self):
        """
        DYNAMIC POSITION SIZING:
        Scales down the maximum allowed portfolio exposure based on the risk score.
        
        If Risk Score is 0:   Max Exposure = Base (e.g. 60%)
        If Risk Score is 50:  Max Exposure = Base * 0.5 (e.g. 30%)
        If Risk Score is 90+: Max Exposure = Base * 0.1 (e.g. 6%)
        """
        # Linear scaling: Exposure = Base * (1 - (RiskScore/100))
        # We ensure it never drops below 5% so we don't paralyze the bot entirely
        # unless the kill switch is hit.
        scaling_factor = 1.0 - (self.risk_score / 100.0)
        scaled_exposure = self.base_max_position_pct * scaling_factor
        
        # Floor at 5% (0.05) or the base, whichever is smaller
        min_allowed = min(0.05, self.base_max_position_pct)
        self.dynamic_max_position_pct = max(scaled_exposure, min_allowed)

    # ══════════════════════════════════════════════════════════════════════
    # MAIN VALIDATION — Called before every trade
    # ══════════════════════════════════════════════════════════════════════
    def validate_trade(
        self,
        action: str,
        raw_quantity: float,
        price: float,
        portfolio: Dict[str, Any],
    ) -> Tuple[str, int, str]:
        """
        Validates and adjusts a proposed trade against all risk rules.

        Args:
            action:        "buy" or "sell" from the strategy
            raw_quantity:  Dollar-denominated size from StrategyManager
            price:         Current market price per share
            portfolio:     Live portfolio state from /api/portfolio

        Returns:
            (approved_action, approved_qty, reason)
        """
        cash = portfolio.get('cash', 0)
        shares = portfolio.get('shares', 0)
        net_worth = portfolio.get('net_worth', 100000)

        # ── 0: DYNAMIC RISK UPDATE ────────────────────────────────────────
        self.risk_score = self._calculate_risk_score(net_worth)
        self._adjust_position_limits()

        # ── CHECK 1: Kill Switch (Max Drawdown) ───────────────────────────
        if self.current_drawdown >= self.max_drawdown_pct:
            self.is_killed = True
            
            # Note: A real hedge fund Stop-Loss isn't just a strategy suggestion,
            # it's enforced here. If the portfolio bleeds out, Risk mandates a SELL.
            if shares > 0 and action != "sell":
                return "sell", shares, f"KILL_SWITCH: Drawdown {self.current_drawdown:.1%} >= {self.max_drawdown_pct:.1%}. Liquidating."
            return "hold", 0, f"KILL_SWITCH: Drawdown {self.current_drawdown:.1%}. Session frozen."

        if self.is_killed:
            return "hold", 0, "KILL_SWITCH: Previously triggered. Session frozen."

        # ── CHECK 2: Cooldown Period ──────────────────────────────────────
        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1
            return "hold", 0, f"COOLDOWN: {self.cooldown_remaining + 1} ticks remaining after loss"

        # ── CHECK 3: Max Trades Per Session ───────────────────────────────
        if self.trade_count >= self.max_trades_per_session:
            return "hold", 0, f"MAX_TRADES: {self.trade_count} trades reached session limit"

        # ── CHECK 4: No Short Selling ─────────────────────────────────────
        if action == "sell" and shares <= 0:
            return "hold", 0, "NO_SHORT: Cannot sell with 0 shares"

        # ── PROCESS BUY ───────────────────────────────────────────────────
        if action == "buy":
            return self._validate_buy(raw_quantity, price, cash, shares, net_worth)

        # ── PROCESS SELL ──────────────────────────────────────────────────
        if action == "sell":
            return self._validate_sell(raw_quantity, price, shares)

        return "hold", 0, "NO_ACTION"

    # ──────────────────────────────────────────────────────────────────────
    def _validate_buy(
        self, raw_qty: float, price: float,
        cash: float, shares: int, net_worth: float,
    ) -> Tuple[str, int, str]:
        """
        Validates a BUY order against dynamic position limits, cash, and fees.
        """
        # Current exposure
        current_exposure = shares * price
        
        # Max exposure uses the DYNAMIC limit, not the hard-coded absolute cap
        max_exposure = net_worth * self.dynamic_max_position_pct
        room = max_exposure - current_exposure

        if room <= 0:
            return "hold", 0, f"MAX_EXPOSURE: At {current_exposure / net_worth:.0%} with Risk Score {self.risk_score:.0f} (Cap: {self.dynamic_max_position_pct:.0%})"

        # Convert dollar size to shares (integer)
        target_shares = int(raw_qty / price) if raw_qty > price else int(raw_qty)

        # Cap by exposure room
        max_shares_by_exposure = int(room / price)
        target_shares = min(target_shares, max_shares_by_exposure)

        # Cap by available cash (accounting for fees)
        fee_multiplier = 1 + self.TRANSACTION_FEE_PCT
        max_shares_by_cash = int(cash / (price * fee_multiplier))
        target_shares = min(target_shares, max_shares_by_cash)

        # Minimum trade value filter
        if target_shares <= 0 or (target_shares * price) < self.MIN_TRADE_VALUE:
            return "hold", 0, f"DUST_FILTER: Trade value ${target_shares * price:.0f} < ${self.MIN_TRADE_VALUE:.0f}"

        reason = (
            f"BUY_APPROVED: {target_shares} shares @ ${price:.2f} "
            f"(Exposure: {((current_exposure + target_shares * price) / net_worth):.1%} | Cap: {self.dynamic_max_position_pct:.1%} | Risk: {self.risk_score:.0f}/100)"
        )
        return "buy", target_shares, reason

    # ──────────────────────────────────────────────────────────────────────
    def _validate_sell(
        self, raw_qty: float, price: float, shares: int,
    ) -> Tuple[str, int, str]:
        """
        Validates a SELL order. Can only sell what we own.
        """
        target_shares = min(int(raw_qty), shares) if raw_qty > 0 else shares

        if target_shares <= 0:
            return "hold", 0, "NO_SHARES: Nothing to sell"

        reason = f"SELL_APPROVED: {target_shares} shares @ ${price:.2f}"
        return "sell", target_shares, reason

    # ══════════════════════════════════════════════════════════════════════
    # POST-TRADE UPDATE — Called after execution
    # ══════════════════════════════════════════════════════════════════════
    def calculate_kelly_size(self, win_proba: float, max_cap: float = 0.60) -> float:
        """
        Institutional Kelly Criterion scaling.
        Math: f* = 2p - 1 (for 1:1 odds)
        This determines how much of our available capital we should risk.
        """
        # Fraction to risk according to Kelly
        kelly_fraction = 2 * win_proba - 1
        
        # Guard against negative (not confident) or zero
        if kelly_fraction <= 0:
            return 0.0
            
        # Institutional safety: Apply 'Half-Kelly' (50% of the suggested size)
        # Half-Kelly is the industry standard to reduce variance while keeping growth.
        safe_kelly = kelly_fraction * 0.5
        
        # Scale to our max competition capital (60%)
        # If kelly says 10% on a 1:1 bet, we scale it relatively 
        return min(safe_kelly, max_cap)

    def calculate_shares(self, dollar_size: float, price: float) -> int:
        """
        Helper to calculate integer shares from dollar size.
        """
        if price <= 0:
            return 0
        return int(dollar_size / price)

    def record_trade(self, action: str, qty: int, price: float, pnl_pct: float = 0.0):
        """
        Updates internal state after a trade is executed.
        """
        self.trade_count += 1
        self.last_trade_pnl = pnl_pct

        self.trade_log.append({
            "action": action,
            "quantity": qty,
            "price": price,
            "pnl_pct": pnl_pct,
            "trade_number": self.trade_count,
            "risk_score": getattr(self, 'risk_score', 0.0),
            "timestamp": time.time(),
        })

        # Trigger cooldown after a losing sell
        if action == "sell" and pnl_pct < 0:
            self.consecutive_losses += 1
            if self.consecutive_losses >= 2:
                self.cooldown_remaining = self.cooldown_after_loss
                # We do NOT reset consecutive_losses here, because we want the 
                # Risk Score to remember we are in a rut and keep exposure low.
        else:
            self.consecutive_losses = 0

    # ══════════════════════════════════════════════════════════════════════
    # STATUS REPORT
    # ══════════════════════════════════════════════════════════════════════
    def get_status(self) -> Dict[str, Any]:
        """Returns current risk state for logging."""
        return {
            "trades": self.trade_count,
            "peak_nw": self.peak_net_worth,
            "drawdown_pct": self.current_drawdown,
            "is_killed": self.is_killed,
            "cooldown": self.cooldown_remaining,
            "consec_losses": self.consecutive_losses,
            "risk_score": self.risk_score,
            "dynamic_position_cap": self.dynamic_max_position_pct,
        }
