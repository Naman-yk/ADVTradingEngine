"""
================================================================================
BITFINEX BTC BACKTEST — Full 6-Layer Pipeline
================================================================================
Simulates the 6-layer agent on Bitfinex BTC-USD data.
Handles custom formatting: commas in numbers, K/M/B suffixes in volume, 
and reverse chronological sorting.
"""

import sys, os, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import time as _time
from collections import Counter

from src.features.feature_pipeline import FeaturePipeline
from src.models.price_predictor import ReturnPredictor
from src.strategy.strategy_engine import StrategyManager
from src.risk.risk_manager import RiskManager
from src.execution.order_executor import OrderExecutor
from src.execution.broker_api import BrokerAPI

# ==============================================================================
# 1. HELPERS FOR DATA CLEANING
# ==============================================================================
def parse_vol(val):
    if pd.isna(val) or val == '-': return 0.0
    val = str(val).upper().replace(',', '')
    multiplier = 1.0
    if 'K' in val:
        multiplier = 1_000.0
        val = val.replace('K', '')
    elif 'M' in val:
        multiplier = 1_000_000.0
        val = val.replace('M', '')
    elif 'B' in val:
        multiplier = 1_000_000_000.0
        val = val.replace('B', '')
    try:
        return float(val) * multiplier
    except:
        return 0.0

def clean_num(val):
    if pd.isna(val) or val == '-': return 0.0
    try:
        return float(str(val).replace(',', ''))
    except:
        return 0.0

# ==============================================================================
# 2. LOAD AND CLEAN DATA
# ==============================================================================
INPUT_FILE = "BTC_USD Bitfinex Historical Data.csv"
if not os.path.exists(INPUT_FILE):
    print(f"❌ Error: {INPUT_FILE} not found.")
    sys.exit(1)

print(f"Reading and cleaning {INPUT_FILE}...")
df = pd.read_csv(INPUT_FILE)

# Map Bitfinex columns
# "Date","Price","Open","High","Low","Vol.","Change %"
df['date'] = pd.to_datetime(df['Date'], dayfirst=True)
df['close'] = df['Price'].apply(clean_num)
df['open'] = df['Open'].apply(clean_num)
df['high'] = df['High'].apply(clean_num)
df['low'] = df['Low'].apply(clean_num)
df['volume'] = df['Vol.'].apply(parse_vol)

# Sort chronologically (earliest first)
df = df.sort_values('date').reset_index(drop=True)
df['tick_number'] = range(len(df))

print("=" * 70)
print(f"  BITFINEX BTC BACKTEST — {df['date'].min().year} to {df['date'].max().year}")
print("=" * 70)
print(f"  Total Data: {len(df):,} days")
print(f"  Price range: ${df['close'].min():,.2f} — ${df['close'].max():,.2f}")

# ==============================================================================
# 3. INITIALIZE ALL 6 LAYERS
# ==============================================================================
INITIAL_CAPITAL = 1_000_000.0

fp = FeaturePipeline()

predictor = ReturnPredictor()
MODEL_PATH = "data/trained_model.joblib"
if os.path.exists(MODEL_PATH):
    predictor.load_model(MODEL_PATH)
    print(f"  ✅ XGBoost model loaded")
else:
    predictor = None
    print(f"  ⚠️ No model found, using technicals only")

sm = StrategyManager(
    initial_capital=INITIAL_CAPITAL, 
    max_drawdown_pct=0.25,
    max_total_exposure_pct=0.60
)
sm.trend.long_only = True
sm.mean_rev.long_only = True

rm = RiskManager(
    base_max_position_pct=0.60, 
    max_drawdown_pct=0.25,
    max_trades_per_session=10000,
    cooldown_after_loss=1
)

executor = OrderExecutor(broker=BrokerAPI(), paper_mode=True)
executor.paper_cash = INITIAL_CAPITAL

# ==============================================================================
# 4. RUN BACKTEST LOOP
# ==============================================================================
portfolio = {"cash": INITIAL_CAPITAL, "shares": 0, "net_worth": INITIAL_CAPITAL, "pnl_pct": 0.0}
history = []
equity_curve = []
regime_log = []

WARM_UP = 35
print(f"\n  Running backtest over {len(df)} days...\n")
start_time = _time.time()

for i in range(len(df)):
    tick = df.iloc[i].to_dict()
    price = tick["close"]
    
    history.append(tick)
    if len(history) > 200:
        history = history[-150:]

    if len(history) < WARM_UP:
        equity_curve.append(portfolio["net_worth"])
        continue

    # ── Layer 2: Features ────────────────────────────────────────────────
    try:
        hist_df = pd.DataFrame(history)
        features_df = fp.generate_features(hist_df)
        if features_df.empty:
            equity_curve.append(portfolio["net_worth"])
            continue
        current_features = features_df.iloc[-1]
    except:
        equity_curve.append(portfolio["net_worth"])
        continue

    # ── Layer 3: Prediction ──────────────────────────────────────────────
    prediction = None
    if predictor and predictor.is_trained:
        try:
            row = features_df[predictor.FEATURE_COLUMNS].iloc[[-1]]
            pc = predictor.predict(row)[0]
            pp = predictor.predict_proba(row)[0]
            prediction = {"direction": int(pc), "probability": float(max(pp))}
        except:
            pass

    # ── Layer 4: Strategy ────────────────────────────────────────────────
    sm.capital = portfolio["net_worth"]
    shares = portfolio["shares"]
    
    if shares > 0:
        if sm.trend.position == 0 and sm.mean_rev.position == 0:
            sm.trend.position = 1
            sm.trend.entry_price = price
    else:
        sm.trend.position = 0
        sm.mean_rev.position = 0

    decision = sm.run(current_features, prediction)
    raw_action = decision.get("final_action", "HOLD").lower()
    regime = decision.get("regime", "UNKNOWN")
    regime_log.append(regime)

    if raw_action == "risk_off":
        raw_action = "sell"

    # ── Layer 5+6: Risk + Execution ──────────────────────────────────────
    if raw_action != "hold":
        if raw_action == "buy":
            strat_data = decision.get("strategies", {}).get("directional", {})
            dollar_size = strat_data.get("size", 0.0)
            if dollar_size <= 0:
                dollar_size = portfolio["net_worth"] * 0.60
        else:
            dollar_size = float(shares)

        approved_action, approved_qty, reason = rm.validate_trade(
            raw_action, dollar_size, price, portfolio
        )

        if approved_action in ("buy", "sell") and approved_qty > 0:
            result = executor.execute_signal(approved_action, approved_qty, price, i)
            if result["executed"]:
                rm.record_trade(approved_action, approved_qty, price, result.get("pnl_pct", 0.0))
                ps = executor.get_paper_portfolio()
                portfolio["cash"] = ps["cash"]
                portfolio["shares"] = ps["shares"]
    
    portfolio["net_worth"] = portfolio["cash"] + portfolio["shares"] * price
    equity_curve.append(portfolio["net_worth"])

elapsed = _time.time() - start_time

# ==============================================================================
# 5. RESULTS
# ==============================================================================
eq_arr = np.array(equity_curve)
final_nw = portfolio["net_worth"]
pnl_pct = (final_nw / INITIAL_CAPITAL - 1) * 100
peak = np.maximum.accumulate(eq_arr)
drawdowns = (peak - eq_arr) / peak
max_dd = drawdowns.max() * 100
btc_start = df["close"].iloc[0]
btc_end = df["close"].iloc[-1]
btc_bh_ret = (btc_end / btc_start - 1) * 100
perf = executor.get_performance()
rc = Counter(regime_log)

print("\n" + "=" * 70)
print("  📊 BACKTEST RESULTS — BITFINEX BTC (2012-2025)")
print("=" * 70)
print(f"  Starting Capital:    ${INITIAL_CAPITAL:,.2f}")
print(f"  Final Net Worth:     ${final_nw:,.2f}")
print(f"  Total Return:        {pnl_pct:+.2f}%")
print(f"  Max Drawdown:        {max_dd:.2f}%")
print(f"  ─────────────────────────────────────")
print(f"  Total Trades:        {perf['total_trades']}")
print(f"  Win Rate:            {perf['win_rate']}")
print(f"  ─────────────────────────────────────")
print(f"  BTC Buy-and-Hold:    {btc_bh_ret:+.2f}%")
print(f"  Agent Alpha:         {pnl_pct - btc_bh_ret:+.2f}%")
print(f"  ─────────────────────────────────────")
for rn, cnt in rc.most_common():
    print(f"  Regime {rn:<15}: {cnt:>4} days ({cnt/len(regime_log):.1%})")

if executor.trade_log:
    print("\n  RECENT TRADES:")
    for t in executor.trade_log[-10:]:
        pnl_str = f"{t['pnl_pct']:+.2%}" if t['pnl_pct'] != 0 else "---"
        print(f"    {t['tick']:>5} | {t['action']:<4} {t['quantity']:>4} @ ${t['price']:>10,.2f} | PnL: {pnl_str}")

print("\n" + "=" * 70)
