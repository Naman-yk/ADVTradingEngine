"""
FINAL ATTEMPT: Active intra-session swing trading.
If the market has -0.166% average return over 3h, but swings ±1-2% within that window,
then we can sell at local peaks and buy at local troughs to capture the swing amplitude.
Goal: Make more from the swings than we lose from fees + decay.
"""
import pandas as pd
import numpy as np

df = pd.read_csv("asset_alpha_training.csv")
closes = df['Close'].values

DECAY_PER_MINUTE = 0.0002
FEE = 0.001
MAX_EXP = 0.59

# What's the total intra-session swing amplitude?
print("="*70)
print("INTRA-SESSION SWING ANALYSIS (3h windows)")
print("="*70)

windows = list(range(100, len(closes) - 200, 500))
swing_amps = []
for start in windows:
    end = min(start + 180, len(closes))
    seg = closes[start:end]
    hi = seg.max()
    lo = seg.min()
    amp = (hi/lo - 1) * 100
    swing_amps.append(amp)

swing_arr = np.array(swing_amps)
print(f"Mean swing amplitude: {swing_arr.mean():.2f}%")
print(f"Median swing amplitude: {np.median(swing_arr):.2f}%")
print(f"Max swing amplitude: {swing_arr.max():.2f}%")

# If we could perfectly time: buy at low, sell at high (within each 3h)
# Net = swing_amp * 0.59 - 0.2% (round trip fee) - 1.44% (cash decay in 3h)
potential_net = swing_arr * 0.59 - 0.2 - 1.44
pct_positive_perfect = (potential_net > 0).mean() * 100
print(f"\nPerfect timing potential: {potential_net.mean():+.2f}% mean | {pct_positive_perfect:.0f}% positive")

# ============================================================
# Strategy: "Pendulum" — trade the swings
# Uses rolling min/max channels to detect peaks and troughs
# ============================================================
def simulate_pendulum(start, lookback=20, sell_pct=0.8, buy_pct=0.2):
    """
    Buy when price is near recent low (bottom buy_pct of range).
    Sell when price is near recent high (top sell_pct of range).
    """
    end = min(start + 180, len(closes))
    cash = 100_000.0
    shares = 0.0
    trades = 0
    
    for i in range(start, end):
        price = closes[i]
        cash *= (1 - DECAY_PER_MINUTE)
        nw = cash + shares * price
        exposure = (shares * price) / nw if nw > 0 else 0
        
        if i - lookback < 0:
            if exposure < 0.1:
                target = nw * MAX_EXP
                cash -= target * (1 + FEE)
                shares += target / price
                trades += 1
            continue
        
        window = closes[i-lookback:i+1]
        lo, hi = window.min(), window.max()
        rng = hi - lo
        if rng < 1e-6:
            continue
        
        position_in_range = (price - lo) / rng  # 0 = at bottom, 1 = at top
        
        if exposure > 0.1:  # We hold shares
            if position_in_range > sell_pct:  # Near top → sell
                cash += (shares * price) * (1 - FEE)
                shares = 0
                trades += 1
        else:  # We are in cash
            if position_in_range < buy_pct:  # Near bottom → buy
                target = nw * MAX_EXP
                if cash > target * 1.001:
                    cash -= target * (1 + FEE)
                    shares += target / price
                    trades += 1
            # If we've been in cash for a while, buy anyway for decay shield
            # (track how many bars in cash)
    
    final_nw = cash + shares * closes[end - 1]
    return (final_nw / 100_000.0 - 1) * 100, trades

# Test different parameter combos
print("\n" + "="*70)
print("PENDULUM SWING TRADER")
print("="*70)
print(f"{'Lookback':>8} {'SellPct':>8} {'BuyPct':>8} {'Mean PnL':>10} {'Best':>10} {'Worst':>10} {'Trades':>8} {'%Positive':>10}")
print("-"*78)

best_pnl = -999
best_params = None

for lookback in [10, 15, 20, 30, 60]:
    for sell_pct in [0.7, 0.8, 0.9]:
        for buy_pct in [0.1, 0.2, 0.3]:
            pnls = []
            total_trades = 0
            for start in windows:
                pnl, trades = simulate_pendulum(start, lookback, sell_pct, buy_pct)
                pnls.append(pnl)
                total_trades += trades
            
            arr = np.array(pnls)
            mean_pnl = arr.mean()
            avg_trades = total_trades / len(windows)
            
            if mean_pnl > best_pnl:
                best_pnl = mean_pnl
                best_params = (lookback, sell_pct, buy_pct)
            
            if mean_pnl > -1.7:  # Only show promising ones
                print(f"{lookback:>8} {sell_pct:>8.1f} {buy_pct:>8.1f} {mean_pnl:>+10.3f}% {arr.max():>+10.3f}% {arr.min():>+10.3f}% {avg_trades:>8.1f} {(arr>0).mean()*100:>9.0f}%")

print(f"\n🏆 Best Pendulum: Lookback={best_params[0]} Sell>{best_params[1]} Buy<{best_params[2]} → PnL: {best_pnl:+.3f}%")

# Compare to buy and hold baseline
bh_pnls = []
for start in windows:
    end = min(start + 180, len(closes))
    cash = 100_000.0
    for _ in range(end - start):
        cash *= (1 - DECAY_PER_MINUTE)
    target = 100_000.0 * MAX_EXP
    remainder = 100_000.0 - target * (1 + FEE)
    # Approximate: remainder decays, target follows market
    mkt_ret = closes[end-1] / closes[start]
    final = remainder * (1 - DECAY_PER_MINUTE)**(end-start) + target * mkt_ret
    bh_pnls.append((final/100_000.0-1)*100)

bh_arr = np.array(bh_pnls)
print(f"\n📊 Buy & Hold baseline: Mean={bh_arr.mean():+.3f}% | Best={bh_arr.max():+.3f}%")
print(f"📊 Best Pendulum improvement over B&H: {best_pnl - bh_arr.mean():+.3f}%")
