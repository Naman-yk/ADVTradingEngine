import pandas as pd
import numpy as np
import requests

API_URL = "https://algotrading.sanyamchhabra.in"
API_KEY = "ak_8a2de3140d4b0b1b82cd8b1015744cdd"

resp = requests.get(f"{API_URL}/api/history", headers={"X-API-Key": API_KEY})
df = pd.DataFrame(resp.json())
closes = df['close'].values

# Find moves > 0.4% over 1, 3, 5, 10, 30 ticks
for window in [1, 3, 5, 10, 30, 60, 180]:
    returns = (df['close'].shift(-window) / df['close'] - 1) * 100
    big_up = (returns > 0.4).sum()
    big_down = (returns < -0.4).sum()
    avg_mag = returns.abs().mean()
    print(f"Window {window:3d} ticks ({window*10}s) | Avg Mag: {avg_mag:.3f}% | Moves > +0.4%: {big_up:4d} | Moves < -0.4%: {big_down:4d}")

# Let's find what triggers these bigger moves.
# Maybe we can trade momentum bursts instead of micro lags.
df['ret_10'] = (df['close'] / df['close'].shift(10) - 1) * 100
df['fwd_30'] = (df['close'].shift(-30) / df['close'] - 1) * 100

# High momentum -> Continuation?
high_mom = df[df['ret_10'] > 0.3]
if len(high_mom) > 0:
    print(f"\nCondition: 10-tick return > 0.3%")
    print(f"Subsequent 30-tick return mean: {high_mom['fwd_30'].mean():.3f}%")
    print(f"Win rate (> 0.2% fee): {(high_mom['fwd_30'] > 0.2).mean():.1%}")

low_mom = df[df['ret_10'] < -0.3]
if len(low_mom) > 0:
    print(f"\nCondition: 10-tick return < -0.3%")
    print(f"Subsequent 30-tick return mean: {low_mom['fwd_30'].mean():.3f}%")
    # if shorting was allowed... but wait, "Short selling Not permitted. You can only sell shares you already hold."
