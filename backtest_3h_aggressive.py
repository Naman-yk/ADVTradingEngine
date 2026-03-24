"""
================================================================================
3-HOUR COMPETITION SIMULATOR — AGGRESSIVE TIMING
================================================================================
Tests multiple strategies on 3-hour windows from the training data to find
one that generates POSITIVE absolute returns.

Key insight: The sandbox backtest was 13+ hours, massively amplifying cash decay.
The real competition is only 3 hours. This changes everything.
================================================================================
"""
import pandas as pd
import numpy as np

# Load full training data (1-minute OHLCV, ~44k rows)  
df = pd.read_csv("asset_alpha_training.csv")

# Also convert to 10-second equivalent by treating each minute bar as ~6 ticks
# But for analysis, use 1-min bars with adjusted decay
DECAY_PER_MINUTE = 0.0002   # 0.02% per minute
FEE = 0.001                 # 0.1% per side
MAX_EXPOSURE = 0.59

# Compute features on full dataset
closes = df['Close'].values
volumes = df['Volume'].values
highs = df['High'].values
lows = df['Low'].values
opens = df['Open'].values

roll_vol_5 = pd.Series(closes).rolling(5).std().values
roll_mean_30 = pd.Series(closes).rolling(30).mean().values
roll_std_30 = pd.Series(closes).rolling(30).std().values
zscore = np.where(roll_std_30 > 0, (closes - roll_mean_30) / roll_std_30, 0)

ret_1 = np.zeros(len(closes))
ret_3 = np.zeros(len(closes))
ret_5 = np.zeros(len(closes))
ret_10 = np.zeros(len(closes))
for i in range(1, len(closes)):
    ret_1[i] = (closes[i]/closes[i-1]-1)*100
for i in range(3, len(closes)):
    ret_3[i] = (closes[i]/closes[i-3]-1)*100
for i in range(5, len(closes)):
    ret_5[i] = (closes[i]/closes[i-5]-1)*100
for i in range(10, len(closes)):
    ret_10[i] = (closes[i]/closes[i-10]-1)*100

# Volume ratio
vol_ratio = pd.Series(volumes) / pd.Series(volumes).rolling(10).mean()
vol_ratio = vol_ratio.values

# Upper/Lower wicks
body = np.abs(closes - opens)
total_range = highs - lows + 1e-10
upper_wick = (highs - np.maximum(opens, closes)) / total_range
lower_wick = (np.minimum(opens, closes) - lows) / total_range


def simulate_3h(start_idx, strategy_fn, label=""):
    """Simulates a 3-hour (180-minute) window starting at start_idx."""
    end_idx = min(start_idx + 180, len(closes))
    
    cash = 100_000.0
    shares = 0.0
    trades = 0
    entry_price = None
    
    for i in range(start_idx, end_idx):
        price = closes[i]
        cash *= (1 - DECAY_PER_MINUTE)  # per-minute decay
        
        nw = cash + shares * price
        exposure = (shares * price) / nw if nw > 0 else 0
        
        action = strategy_fn(i, price, cash, shares, nw, exposure)
        
        if action == "BUY" and exposure < 0.55:
            target = nw * MAX_EXPOSURE - shares * price
            if target > 100 and cash > target * 1.001:
                qty_shares = target / price
                cash -= target * (1 + FEE)
                shares += qty_shares
                trades += 1
                entry_price = price
                
        elif action == "SELL" and shares > 0:
            cash += (shares * price) * (1 - FEE)
            shares = 0
            trades += 1
            entry_price = None
    
    final_nw = cash + shares * closes[end_idx - 1]
    pnl = (final_nw / 100_000.0 - 1) * 100
    
    # Cash-only benchmark for this window
    cash_only = 100_000.0
    for _ in range(end_idx - start_idx):
        cash_only *= (1 - DECAY_PER_MINUTE)
    cash_pnl = (cash_only / 100_000.0 - 1) * 100
    
    mkt_ret = (closes[end_idx-1] / closes[start_idx] - 1) * 100
    
    return pnl, trades, cash_pnl, mkt_ret


# ============================================================
# DEFINE STRATEGIES
# ============================================================

def buy_hold(i, price, cash, shares, nw, exposure):
    """Pure buy and hold 59%"""
    if exposure < 0.1:
        return "BUY"
    return "HOLD"

def momentum_timing(i, price, cash, shares, nw, exposure):
    """Buy 59%, sell on strong negative momentum, buy back on bounce."""
    if exposure < 0.1:
        # Buy when not crashing
        if ret_5[i] > -0.3:
            return "BUY"
        return "HOLD"
    else:
        # Sell on crash momentum + high volatility
        if ret_3[i] < -0.25 and ret_5[i] < -0.35:
            return "SELL"
        return "HOLD"

def zscore_timing(i, price, cash, shares, nw, exposure):
    """Buy when oversold, sell when strongly overbought."""
    if exposure < 0.1:
        if zscore[i] < 0.5:  # Buy when not extremely overbought
            return "BUY"
        return "HOLD"
    else:
        # Only sell at extremely overbought + momentum confirms
        if zscore[i] > 2.0 and ret_3[i] < -0.1:
            return "SELL"
        return "HOLD"

def vol_breakout(i, price, cash, shares, nw, exposure):
    """Buy on vol compression breakout (the notebook's hint), sell on exhaustion."""
    vol_15th = 0.05  # approximate
    if exposure < 0.1:
        # Buy when vol is compressed and volume surges (the breadcrumb!)
        if not np.isnan(vol_ratio[i]) and not np.isnan(roll_vol_5[i]):
            if roll_vol_5[i] < vol_15th and vol_ratio[i] > 1.5:
                return "BUY"
            # Also buy if Z < -1 (oversold) 
            if zscore[i] < -1.0:
                return "BUY"
        # Default: buy to shield from decay
        if i > 0 and (i % 10 == 0):
            return "BUY"
        return "HOLD"
    else:
        # Sell on exhaustion: overbought + upper wick + momentum fading
        if zscore[i] > 2.0 and upper_wick[i] > 0.6 and ret_1[i] < -0.05:
            return "SELL"
        return "HOLD"

def crash_dodge_aggressive(i, price, cash, shares, nw, exposure):
    """Buy 59% immediately, sell on any significant dip, rebuy fast."""
    if exposure < 0.1:
        return "BUY"  # Always redeploy ASAP
    else:
        # Sell when 3 consecutive down bars with acceleration
        if ret_1[i] < -0.05 and ret_3[i] < -0.15 and ret_5[i] < -0.25:
            return "SELL"
        return "HOLD"

def dip_buyer(i, price, cash, shares, nw, exposure):
    """Wait for oversold dips, buy aggressively, sell at mean."""
    if exposure < 0.1:
        # Deploy immediately to shield from decay, but be ready to sell on overbought
        if zscore[i] < -0.5 or ret_5[i] < -0.2:
            return "BUY"
        # If we've been in cash too long, just buy (decay hurts)
        return "BUY"
    else:
        # Sell at overbought extremes
        if zscore[i] > 1.8 and ret_3[i] > 0.15:
            return "SELL"
        return "HOLD"


strategies = {
    "Buy & Hold 59%": buy_hold,
    "Momentum Timing": momentum_timing,
    "Z-Score Timing": zscore_timing,
    "Vol Breakout": vol_breakout,
    "Crash Dodge Aggressive": crash_dodge_aggressive,
    "Dip Buyer": dip_buyer,
}

# ============================================================
# RUN ON MULTIPLE 3-HOUR WINDOWS
# ============================================================
print("="*100)
print("3-HOUR COMPETITION WINDOW SIMULATOR")
print("="*100)

# Sample windows every 500 minutes (overlapping but diverse)
windows = list(range(100, len(closes) - 200, 500))
print(f"Testing {len(strategies)} strategies across {len(windows)} 3-hour windows\n")

# Aggregate results
agg_results = {name: [] for name in strategies}

for start in windows:
    for name, fn in strategies.items():
        pnl, trades, cash_pnl, mkt_ret = simulate_3h(start, fn)
        agg_results[name].append(pnl)

print(f"{'Strategy':<30} {'Mean PnL':>10} {'Median':>10} {'Best':>10} {'Worst':>10} {'%Positive':>10}")
print("-"*80)

best_strategy = None
best_mean = -999

for name in strategies:
    arr = np.array(agg_results[name])
    mean_pnl = arr.mean()
    median_pnl = np.median(arr)
    best = arr.max()
    worst = arr.min()
    pct_positive = (arr > 0).mean() * 100
    
    if mean_pnl > best_mean:
        best_mean = mean_pnl
        best_strategy = name
    
    print(f"{name:<30} {mean_pnl:>+10.3f}% {median_pnl:>+10.3f}% {best:>+10.3f}% {worst:>+10.3f}% {pct_positive:>9.0f}%")

print(f"\n🏆 BEST STRATEGY: {best_strategy} (Mean: {best_mean:+.3f}%)")

# Now show the cash decay benchmark
cash_3h = 100_000.0
for _ in range(180):
    cash_3h *= (1 - DECAY_PER_MINUTE)
cash_decay_3h = (cash_3h / 100_000.0 - 1) * 100
print(f"\n📉 Cash Decay in 3h: {cash_decay_3h:+.2f}%")
print(f"📊 Best strategy beats cash by: {best_mean - cash_decay_3h:+.2f}%")

# Market return statistics across all windows
mkt_returns = []
for start in windows:
    end = min(start + 180, len(closes))
    mkt_returns.append((closes[end-1] / closes[start] - 1) * 100)
mkt_arr = np.array(mkt_returns)
print(f"\n📈 Market 3h windows: Mean={mkt_arr.mean():+.3f}% | Best={mkt_arr.max():+.3f}% | Worst={mkt_arr.min():+.3f}% | %Up={((mkt_arr>0).mean()*100):.0f}%")
