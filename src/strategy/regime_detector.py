"""
RegimeDetector Module
Institutional-grade market state classification for algorithmic trading.

Classifies the market into 3 regimes:
1. TRENDING: Strong directional movement (ADX > 25).
2. RANGING: Mean-reverting behavior (ADX < 20 and Volatility stable).
3. CHOPPY: High-noise, low-predictability state (High Volatility, Low ADX).
"""

import pandas as pd
import numpy as np
from typing import Dict, Any


class RegimeDetector:
    def __init__(self, adx_threshold: float = 25.0, choppy_vol_threshold: float = 2.0):
        self.adx_threshold = adx_threshold
        self.choppy_vol_threshold = choppy_vol_threshold

    def detect_regime(self, features: pd.Series) -> Dict[str, Any]:
        """
        Classifies the current market tick into a regime.
        """
        adx = features.get('adx', 0)
        vol_z = features.get('volatility_zscore', 0)
        atr_z = features.get('atr_zscore', 0)
        slope = features.get('slope', 0)
        
        regime = "CHOPPY"
        strength = 0.0
        
        # 1. TRENDING check
        if adx > self.adx_threshold:
            regime = "TRENDING"
            direction = "UP" if slope > 0 else "DOWN"
            strength = (adx - self.adx_threshold) / 20.0
        
        # 2. RANGING check
        elif adx < 20 and abs(vol_z) < 1.0:
            regime = "RANGING"
            direction = "NEUTRAL"
            strength = (20 - adx) / 10.0
            
        # 3. CHOPPY check
        elif vol_z > self.choppy_vol_threshold or atr_z > self.choppy_vol_threshold:
            regime = "CHOPPY"
            direction = "VOLATILE"
            strength = vol_z / self.choppy_vol_threshold
            
        return {
            "regime": regime,
            "direction": direction if 'direction' in locals() else "UNKNOWN",
            "strength": min(float(strength), 1.0),
            "adx": float(adx),
            "vol_z": float(vol_z)
        }
