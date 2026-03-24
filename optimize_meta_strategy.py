"""
===============================================================================
META-STRATEGY OPTIMIZER
===============================================================================
Tests EVERY viable approach on the LIVE sandbox data to find the absolute best.
Accounts for: cash decay, 0.1% per-side fees, 60% position limit, long-only.
===============================================================================
"""
import sys, os, warnings, requests
import pandas as pd
import numpy as np

sys.path.append(os.getcwd())
warnings.filterwarnings('ignore')

from src.features.feature_pipeline import FeaturePipeline
from src.models.price_predictor import ReturnPredictor

API_URL = "https://algotrading.sanyamchhabra.in"
API_KEY = "ak_8a2de3140d4b0b1b82cd8b1015744cdd"

print("Fetching history...")
resp = requests.get(f"{API_URL}/api/history", headers={"X-API-Key": API_KEY})
df = pd.DataFrame(resp.json())
closes = df['close'].values
volumes = df['volume'].values
highs = df['high'].values
lows = df['low'].values
opens = df['open'].values

N = len(closes)
print(f"Ticks: {N} | Duration: {N*10/3600:.1f}h")
print(f"Market return: {(closes[-1]/closes[0]-1)*100:+.3f}%")

# Precompute all technical features
roll_vol_5 = pd.Series(closes).rolling(5).std().values
roll_mean_30 = pd.Series(closes).rolling(30).mean().values
roll_std_30 = pd.Series(closes).rolling(30).std().values
zscore_30 = np.where(roll_std_30 > 0, (closes - roll_mean_30) / roll_std_30, 0)
vol_ratio = pd.Series(volumes) / pd.Series(volumes).rolling(10).mean()
vol_ratio = vol_ratio.values

# Momentum indicators
ret_1 = np.zeros(N)
ret_3 = np.zeros(N)  
ret_5 = np.zeros(N)
ret_10 = np.zeros(N)
for i in range(1, N):
    ret_1[i] = (closes[i] / closes[i-1] - 1) * 100
for i in range(3, N):
    ret_3[i] = (closes[i] / closes[i-3] - 1) * 100
for i in range(5, N):
    ret_5[i] = (closes[i] / closes[i-5] - 1) * 100
for i in range(10, N):
    ret_10[i] = (closes[i] / closes[i-10] - 1) * 100

# Wicks (OHLC pattern)
upper_wick = (highs - np.maximum(opens, closes)) / (highs - lows + 1e-10)
lower_wick = (np.minimum(opens, closes) - lows) / (highs - lows + 1e-10)

DECAY = 0.0002 * (10.0 / 60.0)
FEE = 0.001
EXPOSURE = 0.59

def simulate(strategy_fn, label=""):
    cash = 100_000.0
    shares = 0.0
    trades = 0
    max_nw = 100_000.0
    max_dd = 0.0
    returns_per_trade = []
    entry_price = None
    
    for i in range(30, N):
        price = closes[i]
        cash *= (1 - DECAY)
        nw = cash + shares * price
        max_nw = max(max_nw, nw)
        dd = (max_nw - nw) / max_nw
        max_dd = max(max_dd, dd)
        
        exposure = (shares * price) / nw if nw > 0 else 0
        
        action = strategy_fn(i, price, cash, shares, nw, exposure)
        
        if action == "BUY" and exposure < 0.55:
            target_dollars = nw * EXPOSURE - shares * price
            if target_dollars > 100:
                qty_dollars = target_dollars
                cash -= qty_dollars * (1 + FEE)
                shares += qty_dollars / price
                trades += 1
                entry_price = price
                
        elif action == "SELL" and shares > 0:
            if entry_price:
                trade_ret = (price / entry_price - 1) * 100
                returns_per_trade.append(trade_ret)
            cash += (shares * price) * (1 - FEE)
            shares = 0
            trades += 1
            entry_price = None
    
    final_nw = cash + shares * closes[-1]
    pnl = (final_nw / 100_000.0 - 1) * 100
    
    sharpe = 0
    if len(returns_per_trade) > 1:
        mean_r = np.mean(returns_per_trade)
        std_r = np.std(returns_per_trade)
        if std_r > 0:
            sharpe = mean_r / std_r
    
    return pnl, trades, max_dd * 100, sharpe

results = []

# ====== STRATEGY 1: Pure Buy & Hold 59% ======
def buy_hold(i, price, cash, shares, nw, exposure):
    if exposure < 0.1:
        return "BUY"
    return "HOLD"

pnl, trades, dd, sharpe = simulate(buy_hold)
results.append(("Buy & Hold 59%", pnl, trades, dd, sharpe))

# ====== STRATEGY 2: Momentum Continuation ======
# Buy when strong upward momentum, sell when momentum dies
for mom_buy in [0.1, 0.15, 0.2]:
    for mom_sell in [-0.05, -0.1, -0.15]:
        def momentum_factory(mb=mom_buy, ms=mom_sell):
            def strategy(i, price, cash, shares, nw, exposure):
                if exposure < 0.1:
                    if ret_5[i] > mb:
                        return "BUY"
                    return "HOLD"
                else:
                    if ret_5[i] < ms:
                        return "SELL"
                    return "HOLD"
            return strategy
        
        pnl, trades, dd, sharpe = simulate(momentum_factory())
        results.append((f"Momentum5 B>{mom_buy} S<{mom_sell}", pnl, trades, dd, sharpe))

# ====== STRATEGY 3: Z-Score Mean Reversion ======
# Buy when oversold (Z < -X), sell when overbought (Z > +Y)
for z_buy in [-1.0, -1.5, -2.0]:
    for z_sell in [1.0, 1.5, 2.0]:
        def zscore_factory(zb=z_buy, zs=z_sell):
            def strategy(i, price, cash, shares, nw, exposure):
                if exposure < 0.1:
                    if zscore_30[i] < zb:
                        return "BUY"
                    return "HOLD"
                else:
                    if zscore_30[i] > zs:
                        return "SELL"
                    return "HOLD"
            return strategy
        
        pnl, trades, dd, sharpe = simulate(zscore_factory())
        results.append((f"ZScore B<{z_buy} S>{z_sell}", pnl, trades, dd, sharpe))

# ====== STRATEGY 4: Volume-Spike Entry ======
# Buy on volume spike + oversold, hold until overbought
for vr_thresh in [1.5, 1.8, 2.0]:
    def volspike_factory(vrt=vr_thresh):
        def strategy(i, price, cash, shares, nw, exposure):
            if exposure < 0.1:
                if not np.isnan(vol_ratio[i]) and vol_ratio[i] > vrt and zscore_30[i] < -0.5:
                    return "BUY"
                return "HOLD"
            else:
                if zscore_30[i] > 1.5:
                    return "SELL"
                return "HOLD"
        return strategy
    
    pnl, trades, dd, sharpe = simulate(volspike_factory())
    results.append((f"VolSpike>{vr_thresh} + Z<-0.5", pnl, trades, dd, sharpe))

# ====== STRATEGY 5: Wick Reversal ======
# Long lower wick = buying pressure = go long
for wick_thresh in [0.6, 0.7, 0.8]:
    def wick_factory(wt=wick_thresh):
        def strategy(i, price, cash, shares, nw, exposure):
            if exposure < 0.1:
                if lower_wick[i] > wt:
                    return "BUY"
                return "HOLD"  
            else:
                if upper_wick[i] > wt:
                    return "SELL"
                return "HOLD"
        return strategy
    
    pnl, trades, dd, sharpe = simulate(wick_factory())
    results.append((f"Wick Reversal>{wick_thresh}", pnl, trades, dd, sharpe))

# ====== STRATEGY 6: Aggressive Rebalancing ======
# Always maintain exactly 59% exposure, rebalance every N ticks
for rebal_interval in [30, 60, 180, 360]:
    def rebal_factory(ri=rebal_interval):
        def strategy(i, price, cash, shares, nw, exposure):
            if i % ri == 0:
                if exposure < 0.55:
                    return "BUY"
                elif exposure > 0.63:
                    return "SELL"
            return "HOLD"
        return strategy
    
    pnl, trades, dd, sharpe = simulate(rebal_factory())
    results.append((f"Rebalance every {rebal_interval} ticks", pnl, trades, dd, sharpe))

# ====== STRATEGY 7: Decay Shield + Crash Evasion (Momentum Based) ======
# Always hold 59%, only sell if 3 consecutive large negative returns
def crash_evasion(i, price, cash, shares, nw, exposure):
    if exposure < 0.1:
        return "BUY"
    else:
        # Sell only if extreme consecutive drops
        if ret_1[i] < -0.1 and ret_3[i] < -0.2 and ret_5[i] < -0.3:
            return "SELL"
        return "HOLD"

pnl, trades, dd, sharpe = simulate(crash_evasion)
results.append(("Crash Evasion (Momentum)", pnl, trades, dd, sharpe))

# ====== SORT AND DISPLAY ======
results.sort(key=lambda x: x[1], reverse=True)

print("\n" + "="*90)
print(f"{'Strategy':<40} {'PnL%':>8} {'Trades':>7} {'MaxDD%':>8} {'Sharpe':>8}")
print("="*90)
for name, pnl, trades, dd, sharpe in results:
    marker = " <<<" if pnl == results[0][1] else ""
    print(f"{name:<40} {pnl:>+8.2f} {trades:>7d} {dd:>8.2f} {sharpe:>+8.3f}{marker}")
print("="*90)
print(f"\n🏆 BEST STRATEGY: {results[0][0]} with PnL: {results[0][1]:+.2f}%")
