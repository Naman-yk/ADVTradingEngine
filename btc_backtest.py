"""
================================================================================
BTCUSDT BACKTEST — Full 6-Layer Pipeline vs BTC 1-Min Data (Jan 2026)
================================================================================
Simulates the competition environment offline using BTCUSDT-1m-2026-01.csv.
Runs all 6 layers: Features → ML → Strategy → Risk → Execution (Paper Mode).
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
import time as _time

from src.features.feature_pipeline import FeaturePipeline
from src.models.price_predictor import ReturnPredictor
from src.strategy.strategy_engine import StrategyManager
from src.risk.risk_manager import RiskManager
from src.execution.order_executor import OrderExecutor
from src.execution.broker_api import BrokerAPI

# ==============================================================================
# LOAD BTC DATA
# ==============================================================================
print("=" * 70)
print("  BTCUSDT BACKTEST — 6-LAYER PIPELINE")
print("=" * 70)

df_raw = pd.read_csv("BTCUSDT-1m-2026-01.csv")
print(f"  Loaded {len(df_raw):,} rows")
print(f"  Columns: {list(df_raw.columns)}")
print(f"  Price range: ${df_raw['close'].min():,.2f} — ${df_raw['close'].max():,.2f}")
print(f"  Date range: {pd.to_datetime(df_raw['open_time'].iloc[0], unit='ms')} → {pd.to_datetime(df_raw['open_time'].iloc[-1], unit='ms')}")

# Subsample: 1-min data → simulate 10-sec ticks by using every row as a "tick"
# But 44k rows is too many for a full pipeline run; subsample to ~3000 ticks (every 15th row)
SUBSAMPLE = 15
df = df_raw.iloc[::SUBSAMPLE].reset_index(drop=True)
print(f"  Subsampled to {len(df)} ticks (every {SUBSAMPLE}th candle ≈ {SUBSAMPLE}-min bars)")

# ==============================================================================
# INITIALIZE ALL 6 LAYERS
# ==============================================================================
fp = FeaturePipeline()

predictor = ReturnPredictor()
MODEL_PATH = "data/trained_model.joblib"
if os.path.exists(MODEL_PATH):
    predictor.load_model(MODEL_PATH)
    print(f"  ✅ XGBoost model loaded")
else:
    predictor = None
    print(f"  ⚠️ No model found, using technicals only")

sm = StrategyManager(initial_capital=100_000.0, max_drawdown_pct=0.15, max_total_exposure_pct=0.60)
sm.trend.long_only = True
sm.mean_rev.long_only = True

rm = RiskManager(base_max_position_pct=0.60, max_drawdown_pct=0.15, max_trades_per_session=500, cooldown_after_loss=2)

executor = OrderExecutor(broker=BrokerAPI(), paper_mode=True)

# ==============================================================================
# RUN BACKTEST
# ==============================================================================
history = []
portfolio = {"cash": 100_000.0, "shares": 0, "net_worth": 100_000.0, "pnl_pct": 0.0}

equity_curve = []
trade_actions = []
regime_log = []
risk_score_log = []

WARM_UP = 35
total_ticks = len(df)

print(f"\n  Running backtest over {total_ticks} ticks...\n")
start = _time.time()

for i in range(total_ticks):
    price = df["close"].iloc[i]
    tick = {
        "open": df["open"].iloc[i],
        "high": df["high"].iloc[i],
        "low": df["low"].iloc[i],
        "close": price,
        "volume": df["volume"].iloc[i],
        "tick_number": i,
    }
    history.append(tick)

    # Keep history manageable
    if len(history) > 200:
        history = history[-150:]

    # Need warm-up for features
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
    except Exception:
        equity_curve.append(portfolio["net_worth"])
        continue

    # ── Layer 3: ML Prediction ───────────────────────────────────────────
    prediction = None
    if predictor and predictor.is_trained:
        try:
            row = features_df[predictor.FEATURE_COLUMNS].iloc[[-1]]
            pc = predictor.predict(row)[0]
            pp = predictor.predict_proba(row)[0]
            prediction = {"direction": int(pc), "probability": float(max(pp))}
        except Exception:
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

    if raw_action == "hold":
        equity_curve.append(portfolio["net_worth"])
        risk_score_log.append(rm.risk_score)
        trade_actions.append("HOLD")
        continue

    # Dollar size
    if raw_action == "buy":
        strat_data = decision.get("strategies", {}).get("directional", {})
        dollar_size = strat_data.get("size", 0.0)
        if dollar_size <= 0:
            dollar_size = portfolio["net_worth"] * 0.60
    else:
        dollar_size = float(shares)

    # ── Layer 5: Risk Validation ─────────────────────────────────────────
    approved_action, approved_qty, reason = rm.validate_trade(raw_action, dollar_size, price, portfolio)
    risk_score_log.append(rm.risk_score)

    if approved_action not in ("buy", "sell") or approved_qty <= 0:
        equity_curve.append(portfolio["net_worth"])
        trade_actions.append(f"BLOCKED:{reason[:20]}")
        continue

    # ── Layer 6: Paper Execution ─────────────────────────────────────────
    result = executor.execute_signal(approved_action, approved_qty, price, i)

    if result["executed"]:
        pnl = result.get("pnl_pct", 0.0)
        rm.record_trade(approved_action, approved_qty, price, pnl)
        trade_actions.append(f"{approved_action.upper()} {approved_qty}")

        # Update portfolio from paper state
        pp_state = executor.get_paper_portfolio()
        portfolio["cash"] = pp_state["cash"]
        portfolio["shares"] = pp_state["shares"]
        portfolio["net_worth"] = pp_state["net_worth"]
        portfolio["pnl_pct"] = pp_state["pnl_pct"]
    else:
        trade_actions.append("EXEC_FAIL")

    equity_curve.append(portfolio["net_worth"])

elapsed = _time.time() - start

# ==============================================================================
# RESULTS
# ==============================================================================
print("\n" + "=" * 70)
print("  📊 BACKTEST RESULTS — BTCUSDT Jan 2026")
print("=" * 70)

final_nw = portfolio["net_worth"]
pnl_pct = (final_nw / 100_000 - 1) * 100
perf = executor.get_performance()
risk_status = rm.get_status()

# Equity curve analysis
eq = np.array(equity_curve)
peak_eq = np.maximum.accumulate(eq)
drawdowns = (peak_eq - eq) / peak_eq
max_dd = drawdowns.max() * 100

# Daily-ish returns (every 60 ticks ≈ 1 "session")
chunk = 60
if len(eq) > chunk:
    period_returns = []
    for j in range(chunk, len(eq), chunk):
        ret = (eq[j] - eq[j - chunk]) / eq[j - chunk]
        period_returns.append(ret)
    period_returns = np.array(period_returns)
    sharpe = (period_returns.mean() / max(period_returns.std(), 1e-9)) * np.sqrt(len(period_returns))
else:
    sharpe = 0.0

# Regime breakdown
from collections import Counter
regime_counts = Counter(regime_log)

# Trade breakdown
buy_trades = [t for t in executor.trade_log if t["action"] == "buy"]
sell_trades = [t for t in executor.trade_log if t["action"] == "sell"]
winning_sells = [t for t in sell_trades if t["pnl_pct"] > 0]
losing_sells = [t for t in sell_trades if t["pnl_pct"] < 0]

avg_win = np.mean([t["pnl_pct"] for t in winning_sells]) * 100 if winning_sells else 0
avg_loss = np.mean([t["pnl_pct"] for t in losing_sells]) * 100 if losing_sells else 0

print(f"""
  ┌─────────────────────────────────────────────────────────┐
  │  PORTFOLIO SUMMARY                                      │
  ├─────────────────────────────────────────────────────────┤
  │  Starting Capital:    $100,000.00                       │
  │  Final Net Worth:     ${final_nw:>12,.2f}                       │
  │  Total Return:        {pnl_pct:>+10.2f}%                        │
  │  Max Drawdown:        {max_dd:>10.2f}%                        │
  │  Sharpe Ratio:        {sharpe:>10.2f}                          │
  ├─────────────────────────────────────────────────────────┤
  │  TRADE STATISTICS                                       │
  ├─────────────────────────────────────────────────────────┤
  │  Total Trades:        {perf['total_trades']:>10}                          │
  │  Buy Orders:          {len(buy_trades):>10}                          │
  │  Sell Orders:         {len(sell_trades):>10}                          │
  │  Win Rate:            {perf['win_rate']:>10}                        │
  │  Avg Win:             {avg_win:>+10.2f}%                        │
  │  Avg Loss:            {avg_loss:>+10.2f}%                        │
  ├─────────────────────────────────────────────────────────┤
  │  RISK MANAGEMENT                                        │
  ├─────────────────────────────────────────────────────────┤
  │  Final Risk Score:    {risk_status['risk_score']:>10.0f}/100                      │
  │  Position Cap:        {risk_status['dynamic_position_cap']:>10.0%}                        │
  │  Kill Switch:         {'TRIGGERED ❌' if risk_status['is_killed'] else 'OK ✅':>14}                    │
  │  Cooldowns Hit:       {risk_status['cooldown']:>10}                          │
  ├─────────────────────────────────────────────────────────┤
  │  MARKET REGIME BREAKDOWN                                │
  ├─────────────────────────────────────────────────────────┤""")

for regime_name, cnt in regime_counts.most_common():
    pct = cnt / len(regime_log) * 100
    print(f"  │  {regime_name:<20}  {cnt:>5} ticks ({pct:5.1f}%)               │")

print(f"""  ├─────────────────────────────────────────────────────────┤
  │  PERFORMANCE                                            │
  ├─────────────────────────────────────────────────────────┤
  │  Ticks Processed:     {total_ticks:>10,}                          │
  │  Backtest Runtime:    {elapsed:>10.1f}s                         │
  │  Ticks/Second:        {total_ticks / max(elapsed, 0.1):>10,.0f}                          │
  └─────────────────────────────────────────────────────────┘
""")

# Print individual trades
print("  TRADE LOG (most recent 20):")
print("  " + "-" * 65)
print(f"  {'Tick':>6} | {'Action':>5} | {'Qty':>5} | {'Price':>12} | {'PnL':>8} | {'Risk':>5}")
print("  " + "-" * 65)
for t in executor.trade_log[-20:]:
    print(f"  {t['tick']:>6} | {t['action']:>5} | {t['quantity']:>5} | ${t['price']:>10,.2f} | {t['pnl_pct']:>+7.2%} | {t.get('risk_score', 0):>4.0f}")
print("  " + "-" * 65)

# BTC price movement for context
btc_start = df["close"].iloc[0]
btc_end = df["close"].iloc[-1]
btc_return = (btc_end / btc_start - 1) * 100
print(f"\n  📈 BTC moved: ${btc_start:,.2f} → ${btc_end:,.2f} ({btc_return:+.2f}%)")
print(f"  🤖 Agent returned: {pnl_pct:+.2f}% (vs BTC buy-and-hold: {btc_return:+.2f}%)")

if pnl_pct > btc_return:
    print(f"  ✅ Agent OUTPERFORMED buy-and-hold by {pnl_pct - btc_return:+.2f}%")
elif pnl_pct > 0:
    print(f"  ⚠️ Agent profitable but underperformed buy-and-hold by {btc_return - pnl_pct:.2f}%")
else:
    print(f"  ❌ Agent lost money. Needs tuning.")

print("\n" + "=" * 70)
