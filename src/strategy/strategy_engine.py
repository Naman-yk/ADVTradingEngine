"""
Strategy Engine & Strategy Manager — Fee-Aware Production Implementation.
See 'strategy_engine_mentorship.txt' for theoretical background.

COMPETITION MODE:
  The StrategyManager acts as the top-level fee-aware signal filter.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional

from src.strategy.trend_following import TrendFollowingStrategy
from src.strategy.mean_reversion import MeanReversionStrategy
from src.strategy.funding_arbitrage import FundingArbitrageStrategy
from src.strategy.volatility_breakout import VolatilityBreakoutStrategy
from src.strategy.momentum_scalper import MomentumScalperStrategy
from src.strategy.microstructure_burst import MicrostructureBurstStrategy
from src.strategy.double_lag_alpha import DoubleLagAlphaStrategy


class StrategyEngine:
    def __init__(self):
        self.double_lag = DoubleLagAlphaStrategy()
        self.trend = TrendFollowingStrategy()
        self.mean_rev = MeanReversionStrategy()
        self.funding_arb = FundingArbitrageStrategy()
        self.vol_breakout = VolatilityBreakoutStrategy()
        self.momentum_scalp = MomentumScalperStrategy()
        self.micro_burst = MicrostructureBurstStrategy()

    def evaluate_market(self, features: pd.Series) -> str:
        vol = features.get('volatility_zscore', 0)
        if vol > 1.0: return "HIGH_VOLATILITY"
        elif vol < -0.5: return "SIDEWAYS"
        else: return "NORMAL"


class StrategyManager:
    def __init__(
        self,
        initial_capital: float = 100000.0,
        max_drawdown_pct: float = 0.15,
        max_total_exposure_pct: float = 0.60,
    ):
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.max_drawdown_pct = max_drawdown_pct
        self.max_total_exposure_pct = max_total_exposure_pct

        self.engine = StrategyEngine()
        self.double_lag = self.engine.double_lag
        self.trend = self.engine.trend
        self.mean_rev = self.engine.mean_rev
        self.funding_arb = self.engine.funding_arb
        self.vol_breakout = self.engine.vol_breakout
        self.momentum_scalp = self.engine.momentum_scalp
        self.micro_burst = self.engine.micro_burst

        self.peak_capital = initial_capital
        self.is_risk_off = False
        self.equity_curve: List[float] = []

        self.manager_cooldown_ticks = 4
        self.ticks_since_last_trade = 999
        self.manager_fee_threshold = 0.0014   # Harmonized with sub-strat 0.15% (Fee=0.2%)
        self.manager_confidence_gate = 0.45   # Relaxed for microstructure alpha
        self.last_trade_price: float = 0.0
        self.min_displacement = 0.0012        # 0.12% displacement

        self.vol_history: List[float] = []
        self.vol_percentile_threshold = 0.15  # Expanded to allow more ticks

    def _check_fee_gate(self, features: pd.Series, prediction: Optional[Dict[str, Any]] = None) -> tuple:
        if self.ticks_since_last_trade < self.manager_cooldown_ticks: return False, "COOLDOWN"
        if prediction:
            if prediction.get('probability', 0.5) < self.manager_confidence_gate: return False, "LOW_CONF"
        current_price = features.get('close', 0)
        if self.last_trade_price > 0 and current_price > 0:
            if abs(current_price - self.last_trade_price) / self.last_trade_price < self.min_displacement: return False, "LOW_DISPLACEMENT"
        vol = features.get('volatility_zscore', 0)
        self.vol_history.append(vol)
        if len(self.vol_history) > 200: self.vol_history = self.vol_history[-150:]
        if len(self.vol_history) >= 30:
            if vol < np.percentile(self.vol_history, self.vol_percentile_threshold * 100): return False, "LOW_VOL"
        return True, "PASSED"

    def _estimate_manager_expected_move(self, features: pd.Series, prediction: Optional[Dict[str, Any]] = None) -> float:
        vol = abs(features.get('volatility_zscore', 0))
        momentum = abs(features.get('momentum_zscore', 0))
        expected = (vol * 0.0015) + (momentum * 0.001)
        if prediction: expected *= (1.0 + (prediction.get('probability', 0.5) - 0.5))
        return expected

    def run(self, features: pd.Series, prediction: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        regime = self.engine.evaluate_market(features)
        expected_move = self._estimate_manager_expected_move(features, prediction)
        confidence = prediction.get('probability', 0.5) if prediction else 0.5
        self.ticks_since_last_trade += 1

        result = {"regime": regime, "capital": self.capital, "is_risk_off": self.is_risk_off, "strategies": {}, "final_action": "HOLD", "confidence": confidence, "expected_move": expected_move, "reason": ""}

        if self.capital < self.initial_capital * (1 - self.max_drawdown_pct):
            self.is_risk_off = True
            result.update({"final_action": "RISK_OFF", "reason": "DRAWDOWN", "action": "HOLD"})
            self.equity_curve.append(self.capital); return result

        # Run all
        arb_res = self.funding_arb.run(features, self.capital, prediction)
        dl_res = self.double_lag.run(features, self.capital, prediction)
        burst_res = self.micro_burst.run(features, self.capital, prediction)
        brk_res = self.vol_breakout.run(features, self.capital, prediction)
        scp_res = self.momentum_scalp.run(features, self.capital, prediction)
        
        if regime == "HIGH_VOLATILITY": dir_res = self.trend.run(features, self.capital, prediction)
        elif regime == "SIDEWAYS": dir_res = self.mean_rev.run(features, self.capital, prediction)
        else:
            dir_res = self.trend.run(features, self.capital, prediction)
            if dir_res["action"] == "HOLD": dir_res = self.mean_rev.run(features, self.capital, prediction)

        # Priority Selection
        chosen = None
        if dl_res["action"] != "HOLD": chosen = dl_res
        elif burst_res["action"] != "HOLD": chosen = burst_res
        elif brk_res["action"] != "HOLD": chosen = brk_res
        elif scp_res["action"] != "HOLD": chosen = scp_res
        elif dir_res["action"] != "HOLD": chosen = dir_res

        if chosen and chosen["action"] != "HOLD":
            exit_reasons = ("STOP_LOSS", "PROFIT_TARGET", "TIME_EXIT", "SIGNAL_REVERSAL")
            if chosen["action"] == "SELL" and chosen.get("reason") in exit_reasons:
                result.update({"final_action": chosen["action"], "reason": chosen.get("reason"), "size": chosen.get("size", 0)})
            else:
                passed, reason = self._check_fee_gate(features, prediction)
                if passed and (chosen.get("expected_move", 0) >= self.manager_fee_threshold or expected_move >= self.manager_fee_threshold):
                    result.update({"final_action": chosen["action"], "reason": chosen.get("reason"), "size": chosen.get("size", 0)})
                    self.ticks_since_last_trade = 0; self.last_trade_price = features.get('close', 0)
                else:
                    result.update({"final_action": "HOLD", "reason": f"MGR_FILTER:{reason}"})
        elif arb_res["action"] != "HOLD":
            result.update({"final_action": arb_res["action"], "reason": "ARB", "size": arb_res.get("size", 0)})

        result["action"] = result["final_action"]
        self.equity_curve.append(self.capital)
        return result
