"""
================================================================================
DECAY SHIELD STRATEGY
================================================================================

Positive Alpha Engineering for the Asset Alpha Competition.
Solves the -0.02%/min cash decay by deploying exactly 59% of net worth immediately.
Inverts the XGBoost model from an 'entry trigger' into a 'crash evasion radar'.

Rules:
1. Shield Deployment: Buy 59% of net worth at Tick 1. (59% ensures we never hit the 60% hard rejection limit).
2. Asymmetric Holding: Hold 99% of the time, avoiding 0.2% round-trip fees.
3. Crash Evasion: Sell 100% of holdings to cash ONLY if the XGBoost predicts a high-magnitude crash.
4. Re-entry: Buy back to 59% automatically once the crash momentum dissipates.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional

class DecayShieldStrategy:
    def __init__(self, target_exposure: float = 0.59):
        # Target 59% strictly under the 60% limit to avoid rejection
        self.target_exposure = target_exposure
        self.sold_for_crash = False
        self.ticks_since_crash = 0
        self.crash_protect_duration = 5  # Max ticks to stay fully in cash during a crash

    def run(self, features: pd.Series, capital: float, shares: float, price: float, prediction: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        net_worth = capital + (shares * price)
        current_exposure = (shares * price) / net_worth if net_worth > 0 else 0
        
        action = "HOLD"
        size = 0.0
        reason = ""

        # --- 1. Crash Radar Evaluation ---
        is_crashing = False
        if prediction:
            prob_down = 1.0 - prediction.get("up_proba", 0.5)
            momentum = features.get('momentum_zscore', 0)
            volatility = features.get('volatility_zscore', 0)
            
            # Massive crash logic: 85% confidence down + high negative momentum + explosive volatility
            if prob_down > 0.85 and momentum < -1.5 and volatility > 1.0:
                is_crashing = True
                
        # --- 2. State Machine Rules ---
        
        # Rule A: Shield Deployment (We are under-invested and the market is safe)
        if current_exposure < self.target_exposure - 0.02 and not self.sold_for_crash and not is_crashing:
            target_dollars = net_worth * self.target_exposure
            current_dollars = shares * price
            dollars_to_buy = target_dollars - current_dollars
            
            # Only buy if it's a meaningful chunk to avoid micro fees
            if dollars_to_buy > net_worth * 0.05:
                action = "BUY"
                size = dollars_to_buy
                reason = "DECAY_SHIELD_DEPLOY"
            
        # Rule B: Emergency Crash Evasion (Sell everything!)
        elif current_exposure > 0.05 and is_crashing:
            action = "SELL"
            size = shares * price # Dollar size equivalent to all current holdings
            reason = "CRASH_EVASION"
            self.sold_for_crash = True
            self.ticks_since_crash = 0
            print(f"  [DECAY-SHIELD] 🚨 CRASH EVASION TRIGGERED! ProbDown: {prob_down:.2f}, Mom: {momentum:.2f}")
            
        # Rule C: Post-Crash Re-entry
        elif self.sold_for_crash:
            self.ticks_since_crash += 1
            # Re-enter if danger passed OR max cash duration elapsed (decay is too painful to stay out)
            if not is_crashing or self.ticks_since_crash >= self.crash_protect_duration:
                action = "BUY"
                size = net_worth * self.target_exposure
                reason = "POST_CRASH_REENTRY"
                self.sold_for_crash = False
                self.ticks_since_crash = 0
                print(f"  [DECAY-SHIELD] 🛡️ RE-DEPLOYING SHIELD.")

        # Safety catch
        if size < 0:
            size = 0
            action = "HOLD"

        return {
            "action": action,
            "size": size,
            "reason": reason,
        }
