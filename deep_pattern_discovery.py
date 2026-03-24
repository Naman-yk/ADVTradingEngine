"""
Deep Pattern Discovery on Training Data
The competition guide says: "There are hidden mathematical patterns in the price data."
The notebook hints: "Look at the features in Section 1 before the price chart. They were not chosen randomly."

Section 1 features: Rolling Volatility (5-period), Volume Ratio (10-period mean), Z-Score (30-period).
The notebook marks: vol 15th percentile and vol_ratio 1.8x as key thresholds.

Hypothesis: Volatility compression (vol drops below 15th pct) followed by 
volume expansion (vol_ratio > 1.8) predicts explosive directional moves.
"""

import pandas as pd
import numpy as np

df = pd.read_csv("asset_alpha_training.csv")
print(f"Training data: {len(df)} rows")
print(f"Price range: {df['Close'].min():.2f} - {df['Close'].max():.2f}")
print(f"Overall return: {(df['Close'].iloc[-1]/df['Close'].iloc[0]-1)*100:.2f}%")

# Compute the EXACT features from the starter notebook
closes = df['Close'].values
volumes = df['Volume'].values

roll_vol = pd.Series(closes).rolling(5).std()
vol_ratio = pd.Series(volumes) / pd.Series(volumes).rolling(10).mean()
roll_mean = pd.Series(closes).rolling(30).mean()
roll_std = pd.Series(closes).rolling(30).std()
zscore = (pd.Series(closes) - roll_mean) / roll_std

df['roll_vol'] = roll_vol
df['vol_ratio'] = vol_ratio
df['zscore'] = zscore

vol_15th = roll_vol.quantile(0.15)
print(f"\nVolatility 15th percentile: {vol_15th:.6f}")

# Forward returns at different horizons
for horizon in [5, 10, 30, 60]:
    df[f'fwd_{horizon}'] = (df['Close'].shift(-horizon) / df['Close'] - 1) * 100

# ============================================================
# PATTERN 1: Volatility Compression + Volume Expansion
# ============================================================
print("\n" + "="*60)
print("PATTERN 1: Vol Compression + Volume Expansion")
print("="*60)

# Low vol then high volume
mask_compression = (df['roll_vol'] < vol_15th) & (df['vol_ratio'] > 1.8)
compressed = df[mask_compression].dropna(subset=['fwd_30'])
print(f"Occurrences: {len(compressed)}")
if len(compressed) > 0:
    for h in [5, 10, 30, 60]:
        col = f'fwd_{h}'
        mean_ret = compressed[col].mean()
        win_rate = (compressed[col] > 0.2).mean()
        print(f"  Horizon {h:3d}m: Mean={mean_ret:+.3f}% | Win(>0.2%): {win_rate:.1%}")

# ============================================================
# PATTERN 2: Z-Score Extremes (Mean Reversion)
# ============================================================
print("\n" + "="*60)
print("PATTERN 2: Z-Score Extremes")
print("="*60)

for z_thresh in [-2.0, -2.5, -3.0, 2.0, 2.5, 3.0]:
    if z_thresh < 0:
        mask = df['zscore'] < z_thresh
        direction = "BUY (mean reversion up)"
    else:
        mask = df['zscore'] > z_thresh
        direction = "SELL (mean reversion down)"
    
    subset = df[mask].dropna(subset=['fwd_30'])
    if len(subset) > 0:
        mean_30 = subset['fwd_30'].mean()
        win = (subset['fwd_30'] > 0.2).mean() if z_thresh < 0 else (subset['fwd_30'] < -0.2).mean()
        print(f"  Z {'<' if z_thresh < 0 else '>'} {abs(z_thresh):.1f}: N={len(subset):5d} | {direction} | 30m Mean={mean_30:+.3f}% | Correct: {win:.1%}")

# ============================================================
# PATTERN 3: Volume Spike Prediction (The Notebook's "Breadcrumb")
# ============================================================
print("\n" + "="*60)
print("PATTERN 3: Volume Spike > 1.8x Avg")
print("="*60)

vol_spike = df[df['vol_ratio'] > 1.8].dropna(subset=['fwd_30'])
print(f"Volume Spikes > 1.8x: {len(vol_spike)}")
if len(vol_spike) > 0:
    # During spikes, does price go up or down?
    up_spikes = vol_spike[vol_spike['zscore'] < 0]
    down_spikes = vol_spike[vol_spike['zscore'] > 0]
    print(f"  Spikes when Z < 0 (oversold): {len(up_spikes)} | 30m fwd: {up_spikes['fwd_30'].mean():+.3f}%")
    print(f"  Spikes when Z > 0 (overbought): {len(down_spikes)} | 30m fwd: {down_spikes['fwd_30'].mean():+.3f}%")

# ============================================================
# PATTERN 4: Autocorrelation Structure
# ============================================================
print("\n" + "="*60)
print("PATTERN 4: Return Autocorrelation")
print("="*60)

returns = df['Close'].pct_change()
for lag in [1, 2, 3, 5, 10, 30, 60]:
    ac = returns.autocorr(lag)
    print(f"  Lag-{lag:3d}: {ac:+.4f}")

# ============================================================
# PATTERN 5: Regime Detection (Trending vs Mean Reverting)
# ============================================================
print("\n" + "="*60)
print("PATTERN 5: Regime Analysis")
print("="*60)

# Rolling 60-period directional consistency
df['ret'] = df['Close'].pct_change()
df['direction'] = np.sign(df['ret'])
df['dir_consistency'] = df['direction'].rolling(60).mean().abs()

# High consistency = trending, low = choppy
trending = df[df['dir_consistency'] > 0.15]
choppy = df[df['dir_consistency'] < 0.05]
print(f"Trending periods ({len(trending)} rows): 30m fwd mean = {trending['fwd_30'].dropna().mean():+.4f}%")
print(f"Choppy periods ({len(choppy)} rows): 30m fwd mean = {choppy['fwd_30'].dropna().mean():+.4f}%")

# ============================================================
# PERFECT FORESIGHT: What's the maximum possible return?
# ============================================================
print("\n" + "="*60)
print("PERFECT FORESIGHT (Oracle)")
print("="*60)

# If we knew the future: buy at every local min, sell at every local max
# within a 3-hour window (180 1-min bars)
window = 180  # 3 hours
total_segments = len(df) // window
segment_returns = []
for seg in range(total_segments):
    start = seg * window
    end = min(start + window, len(df))
    segment = df['Close'].iloc[start:end].values
    
    # Perfect: buy low sell high (long only, 60% max, with fees)
    lo, hi = segment.min(), segment.max()
    lo_idx = np.argmin(segment)
    hi_idx = np.argmax(segment)
    
    if hi_idx > lo_idx:  # Buy low then sell high
        gross_ret = (hi / lo - 1) * 100
        net_ret = gross_ret - 0.2  # Round trip fee
    else:  # High comes before low => no profitable long trade
        net_ret = 0
    
    segment_returns.append(net_ret)

avg_perfect = np.mean(segment_returns)
max_perfect = np.max(segment_returns)
total_perfect_on_60pct = avg_perfect * 0.60  # Only 60% deployed
print(f"  Average perfect 3h segment return: {avg_perfect:+.2f}%")
print(f"  Best single 3h segment: {max_perfect:+.2f}%")
print(f"  Expected return on 60% deployment: {total_perfect_on_60pct:+.2f}%")
print(f"  Minus 3h cash decay on 40%: {-0.02*180*0.40:.2f}%")
