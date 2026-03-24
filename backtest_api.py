"""
================================================================================
DECAY SHIELD BACKTEST — backtest_api.py
================================================================================
Matches agent.py logic: Buy 59% at Tick 1, Hold, Crash Evasion on triple-confirm.
================================================================================
"""

import sys, os, warnings, requests
import pandas as pd
import numpy as np

sys.path.append(os.getcwd())
warnings.filterwarnings('ignore')

from src.features.feature_pipeline import FeaturePipeline
from src.models.price_predictor import ReturnPredictor
from src.execution.order_executor import OrderExecutor

# ==============================================================================
# 1. LOAD DATA
# ==============================================================================
API_URL = os.getenv("API_URL", "https://algotrading.sanyamchhabra.in")
API_KEY = os.getenv("TEAM_API_KEY", "ak_8a2de3140d4b0b1b82cd8b1015744cdd")
HEADERS = {"X-API-Key": API_KEY}

print(f"Fetching full history from {API_URL}/api/history...")
resp = requests.get(f"{API_URL}/api/history", headers=HEADERS)
if resp.status_code != 200:
    print(f"❌ Failed to fetch history: HTTP {resp.status_code}")
    sys.exit(1)

history_data = resp.json()
df = pd.DataFrame(history_data)

# ==============================================================================
# 2. CONFIGURATION
# ==============================================================================
INITIAL_CAPITAL = 100_000.0
CASH_DECAY_PER_TICK = 0.0002 * (10.0 / 60.0)
TARGET_EXPOSURE = 0.59
FEE = 0.001
CRASH_MOMENTUM_THRESHOLD = -0.30
CRASH_VOLATILITY_THRESHOLD = 0.08
MAX_CASH_TICKS = 5

fp = FeaturePipeline()
predictor = ReturnPredictor()
MODEL_PATH = "data/institutional_model_v2.joblib"
if os.path.exists(MODEL_PATH):
    predictor.load_model(MODEL_PATH)
    print(f"  ✅ XGBoost Crash Radar loaded")

executor = OrderExecutor(paper_mode=True)
executor.paper_cash = INITIAL_CAPITAL

# ==============================================================================
# 3. RUN BACKTEST
# ==============================================================================
portfolio = {"cash": INITIAL_CAPITAL, "shares": 0, "net_worth": INITIAL_CAPITAL, "pnl_pct": 0.0}
rolling_history = []
equity_curve = []
trade_log = []

shield_deployed = False
in_crash_evasion = False
ticks_in_cash = 0

print(f"\n🚀 Running Decay Shield backtest on {len(df)} ticks...")

for i in range(len(df)):
    tick = df.iloc[i].to_dict()
    price = tick["close"]
    tick_num = tick.get("tick_number", i)
    
    rolling_history.append(tick)
    if len(rolling_history) > 150:
        rolling_history = rolling_history[-100:]

    # Cash Decay
    portfolio["cash"] *= (1 - CASH_DECAY_PER_TICK)
    
    net_worth = portfolio["cash"] + (portfolio["shares"] * price)
    shares = portfolio["shares"]
    cash = portfolio["cash"]
    current_exposure = (shares * price) / net_worth if net_worth > 0 else 0

    action = "HOLD"
    qty = 0

    # ── RULE 1: Deploy Shield ─────────────────────────────────────────
    if current_exposure < TARGET_EXPOSURE - 0.05 and not in_crash_evasion:
        target_dollars = net_worth * TARGET_EXPOSURE
        current_dollars = shares * price
        dollars_to_buy = target_dollars - current_dollars
        
        if dollars_to_buy > 50 and cash > dollars_to_buy * 1.002:
            qty = dollars_to_buy / price
            action = "BUY"
            shield_deployed = True

    # ── RULE 2: Post-Crash Re-entry ───────────────────────────────────
    elif in_crash_evasion:
        ticks_in_cash += 1
        should_reenter = ticks_in_cash >= MAX_CASH_TICKS
        
        if len(rolling_history) >= 5:
            closes = [t['close'] for t in rolling_history[-5:]]
            short_momentum = (closes[-1] / closes[0] - 1) * 100
            if short_momentum > 0.05:
                should_reenter = True
        
        if should_reenter:
            in_crash_evasion = False
            ticks_in_cash = 0
            target_dollars = net_worth * TARGET_EXPOSURE
            qty = target_dollars / price
            action = "BUY"

    # ── RULE 3: Crash Evasion ─────────────────────────────────────────
    elif shield_deployed and current_exposure > 0.1 and len(rolling_history) >= 30:
        crash_signals = 0
        
        closes_5 = [t['close'] for t in rolling_history[-5:]]
        momentum_5 = (closes_5[-1] / closes_5[0] - 1) * 100
        if momentum_5 < CRASH_MOMENTUM_THRESHOLD:
            crash_signals += 1
        
        closes_arr = np.array([t['close'] for t in rolling_history[-10:]])
        vol = np.std(closes_arr)
        if vol > CRASH_VOLATILITY_THRESHOLD:
            crash_signals += 1
        
        if predictor and predictor.is_trained:
            try:
                hist_df = pd.DataFrame(rolling_history[-60:])
                features_df = fp.generate_features(hist_df)
                if not features_df.empty:
                    row = features_df[predictor.FEATURE_COLUMNS].iloc[[-1]]
                    pp = predictor.predict_proba(row)[0]
                    prob_down = float(pp[0])
                    if prob_down > 0.75:
                        crash_signals += 1
            except:
                pass
        
        if crash_signals >= 3:
            in_crash_evasion = True
            ticks_in_cash = 0
            qty = shares
            action = "SELL"

    # ── EXECUTE ───────────────────────────────────────────────────────
    if action == "BUY" and qty > 0:
        result = executor.execute_signal("buy", qty, price, tick_num)
        if result["executed"]:
            portfolio["shares"] += qty
            portfolio["cash"] -= (qty * price) * (1 + FEE)
            trade_log.append(f"TICK {tick_num}: BUY {qty:.2f} @ {price:.4f}")

    elif action == "SELL" and qty > 0:
        sell_qty = min(qty, portfolio["shares"])
        if sell_qty > 0:
            result = executor.execute_signal("sell", sell_qty, price, tick_num)
            if result["executed"]:
                portfolio["shares"] -= sell_qty
                portfolio["cash"] += (sell_qty * price) * (1 - FEE)
                trade_log.append(f"TICK {tick_num}: SELL {sell_qty:.2f} @ {price:.4f}")

    portfolio["net_worth"] = portfolio["cash"] + (portfolio["shares"] * price)
    equity_curve.append(portfolio["net_worth"])

    if i % 200 == 0:
        exp = (portfolio["shares"] * price / portfolio["net_worth"] * 100) if portfolio["net_worth"] > 0 else 0
        print(f"Tick {i}/{len(df)} | NW: ${portfolio['net_worth']:.2f} | Exposure: {exp:.0f}%")

# ==============================================================================
# 4. RESULTS
# ==============================================================================
eq_arr = np.array(equity_curve)
final_nw = portfolio["net_worth"]
pnl_pct = (final_nw / INITIAL_CAPITAL - 1) * 100
peak = np.maximum.accumulate(eq_arr)
drawdowns = (peak - eq_arr) / (peak + 1e-9)
max_dd = drawdowns.max() * 100
btc_bh_ret = (df["close"].iloc[-1] / df["close"].iloc[0] - 1) * 100
perf = executor.get_performance()

# Cash-only benchmark (what happens if you never trade)
cash_only = INITIAL_CAPITAL
for _ in range(len(df)):
    cash_only *= (1 - CASH_DECAY_PER_TICK)

print("\n" + "=" * 70)
print("  📊 DECAY SHIELD BACKTEST RESULTS")
print("=" * 70)
print(f"  Final Net Worth:     ${final_nw:,.2f}")
print(f"  Total Return:        {pnl_pct:+.2f}%")
print(f"  Max Drawdown:        {max_dd:.2f}%")
print(f"  Total Trades:        {perf['total_trades']}")
print(f"  Ticker Return:       {btc_bh_ret:+.2f}%")
print(f"  Agent Alpha vs Mkt:  {pnl_pct - btc_bh_ret:+.2f}%")
print(f"  Cash-Only NW:        ${cash_only:,.2f} ({(cash_only/INITIAL_CAPITAL-1)*100:+.2f}%)")
print(f"  Alpha vs Cash:       {pnl_pct - (cash_only/INITIAL_CAPITAL-1)*100:+.2f}%")
print("=" * 70)

if trade_log:
    print("\n📝 Trade Log:")
    for t in trade_log:
        print(f"  {t}")
