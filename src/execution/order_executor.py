"""
================================================================================
ORDER EXECUTOR — Signal-to-Trade Conversion Engine
================================================================================

Architecture Position:
    RiskManager.validate()  →  OrderExecutor.execute_signal()  →  BrokerAPI

This module is the BRIDGE between the brain (Strategy + Risk) and the hands
(BrokerAPI). The RiskManager tells us "BUY 150 shares is approved." The
OrderExecutor actually does it — or simulates doing it in paper trading mode.

Why This Is Separate From BrokerAPI:
    BrokerAPI is a dumb HTTP pipe. It doesn't know anything about trading.
    OrderExecutor knows about positions, PnL tracking, and trade logging.
    
    Separation of concerns:
        BrokerAPI  = HOW to talk to the server
        Executor   = WHAT to say to the server

Competition Rules Enforced:
    - Integer share quantities only
    - Max 60% of net worth in shares
    - No short selling
    - One trade per tick

See 'execution_mentorship.txt' for theory on real-world execution.
"""

import time
from typing import Dict, Any, Optional, Tuple

from src.execution.broker_api import BrokerAPI


class OrderExecutor:
    """
    Translates validated strategy signals into actual (or simulated) trades.
    
    Modes:
        LIVE:  Sends real orders to the competition API via BrokerAPI
        PAPER: Simulates trades locally for backtesting and debugging
    """

    def __init__(self, broker: Optional[BrokerAPI] = None, paper_mode: bool = False):
        """
        Args:
            broker:      BrokerAPI instance for live trading
            paper_mode:  If True, simulates trades locally instead of hitting API
        """
        self.broker = broker or BrokerAPI()
        self.paper_mode = paper_mode

        # ── Position Tracking ─────────────────────────────────────────────
        self.entry_price: Optional[float] = None
        self.current_position: int = 0   # shares held

        # ── Trade Log ─────────────────────────────────────────────────────
        self.trade_log: list = []
        self.total_trades: int = 0
        self.winning_trades: int = 0
        self.losing_trades: int = 0
        self.total_pnl: float = 0.0

        # ── Paper Trading State ───────────────────────────────────────────
        self.paper_cash: float = 100_000.0
        self.paper_shares: int = 0

    # ══════════════════════════════════════════════════════════════════════
    # MAIN EXECUTION METHOD
    # ══════════════════════════════════════════════════════════════════════
    def execute_signal(
        self,
        action: str,
        quantity: int,
        price: float,
        tick_number: int = 0,
    ) -> Dict[str, Any]:
        """
        Executes a validated trade signal.

        Args:
            action:       "buy" or "sell" (already validated by RiskManager)
            quantity:     Integer number of shares (already calculated)
            price:        Current market price
            tick_number:  Current tick for logging

        Returns:
            {
                "executed": bool,
                "action": str,
                "quantity": int,
                "price": float,
                "pnl_pct": float (for sells),
                "error": str or None,
            }
        """
        if action not in ("buy", "sell") or quantity <= 0:
            return {"executed": False, "action": "hold", "quantity": 0,
                    "price": price, "pnl_pct": 0.0, "error": None}

        if self.paper_mode:
            return self._execute_paper(action, quantity, price, tick_number)
        else:
            return self._execute_live(action, quantity, price, tick_number)

    # ──────────────────────────────────────────────────────────────────────
    def _execute_live(self, action: str, qty: int, price: float, tick: int) -> Dict[str, Any]:
        """
        Sends a real order to the competition server via BrokerAPI.
        """
        result = None
        pnl_pct = 0.0

        try:
            if action == "buy":
                result = self.broker.buy(qty)
                if result:
                    self.entry_price = price
                    self.current_position += qty
                    self._log_trade("buy", qty, price, 0.0, tick)
                    return {"executed": True, "action": "buy", "quantity": qty,
                            "price": price, "pnl_pct": 0.0, "error": None}

            elif action == "sell":
                # Calculate PnL before selling
                if self.entry_price and self.entry_price > 0:
                    pnl_pct = (price - self.entry_price) / self.entry_price
                
                result = self.broker.sell(qty)
                if result:
                    self.current_position = max(0, self.current_position - qty)
                    if self.current_position == 0:
                        self.entry_price = None
                    self._log_trade("sell", qty, price, pnl_pct, tick)
                    return {"executed": True, "action": "sell", "quantity": qty,
                            "price": price, "pnl_pct": pnl_pct, "error": None}

        except Exception as e:
            return {"executed": False, "action": action, "quantity": qty,
                    "price": price, "pnl_pct": 0.0, "error": str(e)}

        # API returned None (request failed after retries)
        error_msg = self.broker.last_error if self.broker else "Unknown error"
        return {"executed": False, "action": action, "quantity": qty,
                "price": price, "pnl_pct": 0.0, "error": error_msg}

    # ──────────────────────────────────────────────────────────────────────
    def _execute_paper(self, action: str, qty: int, price: float, tick: int) -> Dict[str, Any]:
        """
        Simulates a trade locally without hitting any API.
        Useful for backtesting and debugging strategy logic offline.
        
        Simulates:
        - 0.1% transaction fee (same as competition)
        - Integer share enforcement
        - Cash balance tracking
        """
        FEE = 0.001  # 0.1% per trade
        pnl_pct = 0.0

        if action == "buy":
            cost = qty * price * (1 + FEE)
            if cost > self.paper_cash:
                # Can't afford — reduce quantity
                qty = int(self.paper_cash / (price * (1 + FEE)))
                if qty <= 0:
                    return {"executed": False, "action": "buy", "quantity": 0,
                            "price": price, "pnl_pct": 0.0, "error": "Insufficient paper cash"}
                cost = qty * price * (1 + FEE)

            self.paper_cash -= cost
            self.paper_shares += qty
            self.entry_price = price
            self.current_position = self.paper_shares
            self._log_trade("buy", qty, price, 0.0, tick)

            return {"executed": True, "action": "buy", "quantity": qty,
                    "price": price, "pnl_pct": 0.0, "error": None}

        elif action == "sell":
            qty = min(qty, self.paper_shares)
            if qty <= 0:
                return {"executed": False, "action": "sell", "quantity": 0,
                        "price": price, "pnl_pct": 0.0, "error": "No paper shares to sell"}

            if self.entry_price and self.entry_price > 0:
                pnl_pct = (price - self.entry_price) / self.entry_price

            proceeds = qty * price * (1 - FEE)
            self.paper_cash += proceeds
            self.paper_shares -= qty
            self.current_position = self.paper_shares
            if self.paper_shares == 0:
                self.entry_price = None
            self._log_trade("sell", qty, price, pnl_pct, tick)

            return {"executed": True, "action": "sell", "quantity": qty,
                    "price": price, "pnl_pct": pnl_pct, "error": None}

        return {"executed": False, "action": action, "quantity": 0,
                "price": price, "pnl_pct": 0.0, "error": "Unknown action"}

    # ══════════════════════════════════════════════════════════════════════
    # TRADE LOGGING
    # ══════════════════════════════════════════════════════════════════════
    def _log_trade(self, action: str, qty: int, price: float, pnl_pct: float, tick: int):
        """Records every trade for post-session analysis."""
        self.total_trades += 1
        self.total_pnl += pnl_pct

        if action == "sell":
            if pnl_pct >= 0:
                self.winning_trades += 1
            else:
                self.losing_trades += 1

        self.trade_log.append({
            "tick": tick,
            "action": action,
            "quantity": qty,
            "price": price,
            "pnl_pct": round(pnl_pct, 4),
            "mode": "paper" if self.paper_mode else "live",
            "timestamp": time.time(),
        })

    # ══════════════════════════════════════════════════════════════════════
    # PERFORMANCE REPORT
    # ══════════════════════════════════════════════════════════════════════
    def get_performance(self) -> Dict[str, Any]:
        """Returns execution performance statistics."""
        sell_trades = self.winning_trades + self.losing_trades
        win_rate = self.winning_trades / max(sell_trades, 1)

        return {
            "total_trades": self.total_trades,
            "winning_trades": self.winning_trades,
            "losing_trades": self.losing_trades,
            "win_rate": f"{win_rate:.1%}",
            "cumulative_pnl": f"{self.total_pnl:.2%}",
            "mode": "paper" if self.paper_mode else "live",
        }

    def get_paper_portfolio(self) -> Dict[str, Any]:
        """Returns simulated portfolio state (paper mode only)."""
        if not self.paper_mode:
            return {}
        # Use last known price from trade log, or 0
        last_price = self.trade_log[-1]["price"] if self.trade_log else 0
        net_worth = self.paper_cash + self.paper_shares * last_price
        return {
            "cash": round(self.paper_cash, 2),
            "shares": self.paper_shares,
            "net_worth": round(net_worth, 2),
            "pnl_pct": round((net_worth / 100_000 - 1) * 100, 2),
        }
