import pandas as pd
import numpy as np

# Load training data
print("Loading asset_alpha_training.csv...")
df = pd.read_csv("asset_alpha_training.csv")
print(f"Loaded {len(df)} rows.")

# Calculate future maximums and minimums (Perfect foresight for analysis)
# We want to know: how often does the price go UP by > 0.8% within the next 30 minutes (30 rows, as it's 1m data)?
horizon = 30
df['future_max'] = df['Close'].rolling(window=horizon).max().shift(-horizon)
df['future_min'] = df['Close'].rolling(window=horizon).min().shift(-horizon)

df['max_fwd_ret'] = (df['future_max'] / df['Close'] - 1) * 100
df['min_fwd_ret'] = (df['future_min'] / df['Close'] - 1) * 100

# How many explosive opportunities exist?
explosive_longs = (df['max_fwd_ret'] > 0.8).sum()
explosive_shorts = (df['min_fwd_ret'] < -0.8).sum()

print(f"\nExplosive Opportunities (>{0.8}% within 30m):")
print(f"Longs: {explosive_longs} ({explosive_longs/len(df)*100:.1f}%)")
print(f"Shorts/Drops: {explosive_shorts} ({explosive_shorts/len(df)*100:.1f}%)")

# What predicts these explosive longs?
# Let's check RSI and Momentum and Zscore
df['roll_mean'] = df['Close'].rolling(30).mean()
df['roll_std'] = df['Close'].rolling(30).std()
df['zscore'] = (df['Close'] - df['roll_mean']) / df['roll_std']

df['ret_10'] = (df['Close'] / df['Close'].shift(10) - 1) * 100

# Find severe dips
severe_dips = df[df['zscore'] < -2.5]
print(f"\nSevere Dips (Z < -2.5): {len(severe_dips)} occurrences")
if len(severe_dips) > 0:
    print(f"Mean forward 30m max return: {severe_dips['max_fwd_ret'].mean():.2f}%")
    print(f"Win rate (>0.3% edge): {(severe_dips['max_fwd_ret'] > 0.3).mean():.1%}")

extreme_dips = df[(df['zscore'] < -3.0) & (df['ret_10'] < -1.0)]
print(f"\nExtreme Dips (Z < -3 & 10m drop < -1.0%): {len(extreme_dips)} occurrences")
if len(extreme_dips) > 0:
    print(f"Mean forward 30m max return: {extreme_dips['max_fwd_ret'].mean():.2f}%")
    print(f"Win rate (>0.4% edge): {(extreme_dips['max_fwd_ret'] > 0.4).mean():.1%}")
    
# Can we just trade extreme mean reversion?
