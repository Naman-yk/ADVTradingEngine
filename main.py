"""
================================================================================
MAIN.PY — 6-LAYER TRADING SYSTEM ORCHESTRATOR
================================================================================

This is the central runtime that wires all 6 layers of the production 
algorithmic trading pipeline together:

    LAYER    MODULE                      RESPONSIBILITY
    ──────────────────────────────────────────────────────────────────────
    1. DATA      LiveFeed + BrokerAPI    Fetch ticks, manage history
    2. FEATURES  FeaturePipeline         RSI, Z-Scores, MA crossovers
    3. MODEL     ReturnPredictor         XGBoost directional prediction
    4. STRATEGY  StrategyManager         Regime detection → signals
    5. RISK      RiskManager             Dynamic risk score → sizing
    6. EXECUTION OrderExecutor + Broker  Validated trades → API calls

On every tick, data flows through all 6 layers in sequence.
Each layer can approve, modify, or reject the decision from the layer above.

Competition Rules:
    - Long-only (no short selling)
    - Max 60% net worth in shares
    - Integer shares only
    - 0.1% transaction fee
    - 10-second tick interval
    - Must run: API_URL=http://server TEAM_API_KEY=key python main.py

================================================================================
"""

import os
import sys
import time
import warnings

import pandas as pd

warnings.filterwarnings('ignore')

# ── Ensure project root is importable ───────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# ==============================================================================
# LAYER IMPORTS
# ==============================================================================

# Layer 1: Data Access
from src.execution.broker_api import BrokerAPI
from src.market_data.live_feed import LiveFeed

# Layer 2: Feature Engineering
from src.features.feature_pipeline import FeaturePipeline

# Layer 3: Prediction Model
from src.models.price_predictor import ReturnPredictor

# Layer 4: Strategy Engine & Meta-Layer
from src.strategy.strategy_engine import StrategyManager
from src.strategy.cash_decay_alpha import CashDecayAlphaEngine

# Layer 5: Risk Management
from src.risk.risk_manager import RiskManager

# Layer 6: Execution Engine
from src.execution.order_executor import OrderExecutor


# ==============================================================================
# SYSTEM CONFIGURATION
# ==============================================================================
MODEL_PATH = os.path.join(PROJECT_ROOT, "data", "trained_model.joblib")
BACKUP_STOP_LOSS = 0.015    # 1.5% hard stop (safety net in main loop)
MIN_TICKS_FOR_FEATURES = 35 # Need SMA-30 + RSI-14 warm-up
TICK_INTERVAL = 10           # Competition: 10 seconds between ticks


# ==============================================================================
# SYSTEM INITIALIZATION
# ==============================================================================
def init_system():
    """
    Initializes all 6 layers and returns them as a dict.
    This keeps the main loop clean and makes the system testable.
    """
    print("=" * 60)
    print("  ASSET ALPHA — 6-LAYER PRODUCTION SYSTEM")
    print("=" * 60)

    # ── Layer 1: Data Access ─────────────────────────────────────────────
    broker = BrokerAPI()
    data_feed = LiveFeed(broker=broker, max_history=150)
    print("  [INIT] ✅ Layer 1: Data Access (BrokerAPI + LiveFeed)")

    # ── Layer 2: Feature Engineering ──────────────────────────────────────
    features = FeaturePipeline()
    print("  [INIT] ✅ Layer 2: Feature Engineering (FeaturePipeline)")

    # ── Layer 3: Prediction Model ─────────────────────────────────────────
    model = None
    if os.path.exists(MODEL_PATH):
        try:
            model = ReturnPredictor()
            model.load_model(MODEL_PATH)
            print(f"  [INIT] ✅ Layer 3: Prediction Model (XGBoost loaded)")
        except Exception as e:
            print(f"  [INIT] ⚠️ Layer 3: Model failed ({e}). Technicals only.")
            model = None
    else:
        print(f"  [INIT] ⚠️ Layer 3: No model at {MODEL_PATH}. Technicals only.")

    # ── Layer 4: Strategy Engine ──────────────────────────────────────────
    strategy = StrategyManager(
        initial_capital=100_000.0,
        max_drawdown_pct=0.15,
        max_total_exposure_pct=0.60,
    )
    strategy.trend.long_only = True
    strategy.mean_rev.long_only = True
    print("  [INIT] ✅ Layer 4: Strategy Engine (Long-Only)")

    # ── Layer 5: Risk Management ──────────────────────────────────────────
    risk = RiskManager(
        base_max_position_pct=0.60,
        max_drawdown_pct=0.15,
        max_trades_per_session=500,
        cooldown_after_loss=2,
    )
    print("  [INIT] ✅ Layer 5: Risk Management (Dynamic Scoring)")

    # ── Layer 6: Execution Engine ─────────────────────────────────────────
    executor = OrderExecutor(broker=broker, paper_mode=False)
    print("  [INIT] ✅ Layer 6: Execution Engine (Live Mode)")

    # ── Meta-Layer: Cash Decay Alpha Engine ───────────────────────────────
    cda_engine = CashDecayAlphaEngine()
    print("  [INIT] 🚀 Meta-Layer: Cash Decay Alpha Engine (ACTIVE)")

    print("=" * 60)

    return {
        "broker": broker,
        "data_feed": data_feed,
        "features": features,
        "model": model,
        "strategy": strategy,
        "risk": risk,
        "executor": executor,
        "cda_engine": cda_engine,
    }


# ==============================================================================
# PIPELINE: ONE TICK PROCESSING
# ==============================================================================
def process_tick(tick, portfolio, layers):
    """
    Runs one complete pipeline cycle through Layers 2-6.

    Flow:
        tick → features → prediction → strategy → risk → execution

    Args:
        tick:       Latest price tick dict from Layer 1
        portfolio:  Current portfolio state from Layer 1
        layers:     Dict of all initialized layer objects

    Returns:
        (action, quantity, executed)
    """
    data_feed = layers["data_feed"]
    features   = layers["features"]
    model      = layers["model"]
    strategy   = layers["strategy"]
    risk       = layers["risk"]
    executor   = layers["executor"]

    price = tick.get("close", 0)
    tick_num = tick.get("tick_number", 0)

    if not price or price <= 0:
        return "hold", 0, False

    # ── Layer 1: Update History ──────────────────────────────────────────
    data_feed.update_history(tick)

    if not data_feed.is_ready(MIN_TICKS_FOR_FEATURES):
        print(f"  [{tick_num}] ⏳ Warming up ({data_feed.get_tick_count()}/{MIN_TICKS_FOR_FEATURES} ticks)")
        return "hold", 0, False

    # ── Layer 2: Feature Engineering ─────────────────────────────────────
    try:
        df = pd.DataFrame(data_feed.get_history())
        features_df = features.generate_features(df)
        if features_df.empty:
            return "hold", 0, False
        current_features = features_df.iloc[-1]
    except Exception as e:
        print(f"  [{tick_num}] ❌ Feature error: {e}")
        return "hold", 0, False

    # ── Layer 3: Model Prediction ────────────────────────────────────────
    prediction = None
    if model and model.is_trained:
        try:
            row = features_df[model.FEATURE_COLUMNS].iloc[[-1]]
            pred_class = model.predict(row)[0]
            pred_proba = model.predict_proba(row)[0]
            prediction = {
                "direction": int(pred_class),
                "probability": float(max(pred_proba)),
            }
        except Exception as e:
            print(f"  [{tick_num}] ⚠️ Prediction error: {e}")

    # ═══════════════════════════════════════════════════════════════════════
    # TARGET WEIGHT PORTFOLIO ROUTING
    # Core: CashDecayAlpha (50%)
    # Satellite: StrategyManager (10%)
    # ═══════════════════════════════════════════════════════════════════════
    target_weight_pct = 0.0
    cda_reason = "HOLD"
    sm_reason = "HOLD"
    
    # 1. CORE LAYER (Cash Decay Engine)
    cda_engine = layers.get("cda_engine")
    if cda_engine:
        cda_decision = cda_engine.run(current_features, portfolio, prediction, tick_num)
        cda_action = cda_decision.get("action", "hold")
        
        if cda_action == "buy":
            target_weight_pct += 0.50  # 50% core
            cda_reason = "DEPLOY"
        elif cda_action == "sell":
            target_weight_pct = 0.0    # 0% core (Crash avoidance)
            cda_reason = "CRASH_AVERT"
        elif cda_engine.is_deployed:
            target_weight_pct += 0.50  # Maintain core
            
    # 2. SATELLITE LAYER (StrategyManager)
    if target_weight_pct > 0:
        strategy.capital = portfolio.get("net_worth", 100_000)
        
        # Determine if satellite owns shares (current weight > core weight)
        current_val = portfolio.get("shares", 0) * price
        current_weight = current_val / portfolio.get("net_worth", 1.0)
        
        if current_weight > 0.55:
            strategy.trend.position = 1
            strategy.trend.entry_price = price
    decision = strategy.run(current_features, prediction)
    raw_action = decision.get("final_action", "HOLD").lower()
    regime = decision.get("regime", "UNKNOWN")

    if raw_action == "risk_off":
        raw_action = "sell"

    if raw_action == "hold":
        rs = risk.get_status()
        ml_str = ""
        if prediction:
            d = "↑" if prediction["direction"] == 1 else "↓"
            ml_str = f" | ML:{d}({prediction['probability']:.0%})"
        print(f"  [{tick_num}] ⚪ HOLD | ${price:.4f} | nw=${portfolio['net_worth']:,.0f} | "
              f"pnl={portfolio.get('pnl_pct',0):+.2f}% | {regime} | risk={rs['risk_score']:.0f}{ml_str}")
        return "hold", 0, False

    # ── Determine raw dollar size from strategy ──────────────────────────
    if raw_action == "buy":
        strat_data = decision.get("strategies", {})
        dollar_size = 0.0
        for strat_name in ['burst', 'breakout', 'scalper', 'directional']:
            s = strat_data.get(strat_name, {})
            if s.get('size', 0) > 0:
                dollar_size = s['size']
                break
        if dollar_size <= 0:
            dollar_size = portfolio.get("net_worth", 100_000) * 0.60
    else:
        dollar_size = float(shares)

    # ── Layer 5: Risk Validation ────────────────────────────────────────
    approved_action, approved_qty, reason = risk.validate_trade(
        action=raw_action,
        raw_quantity=dollar_size,
        price=price,
        portfolio=portfolio,
    )

    if approved_action not in ("buy", "sell") or approved_qty <= 0:
        print(f"  [{tick_num}] 🚫 BLOCKED | {reason}")
        return "hold", 0, False

    # ── Layer 6: Execution ──────────────────────────────────────────────
    result = executor.execute_signal(approved_action, approved_qty, price, tick_num)

    if result["executed"]:
        pnl = result.get("pnl_pct", 0.0)
        risk.record_trade(approved_action, approved_qty, price, pnl)
        icon = "🟢" if approved_action == "buy" else "🔴"
        print(f"  [{tick_num}] {icon} {approved_action.upper()} {approved_qty} @ ${price:.4f} | {reason}")
        return approved_action, approved_qty, True
    else:
        print(f"  [{tick_num}] ❌ EXEC FAILED: {result.get('error', 'Unknown')}")
        return approved_action, approved_qty, False


# ==============================================================================
# MAIN EVENT LOOP
# ==============================================================================
def main():
    """
    The competition runtime loop.
    
    Runs until:
        - Market phase becomes "closed"
        - User sends Ctrl+C
        - Unrecoverable error (should not happen)
    """
    layers = init_system()
    data_feed = layers["data_feed"]
    executor = layers["executor"]
    risk = layers["risk"]
    broker = layers["broker"]

    # ── Warm-up: Pre-fetch history ────────────────────────────────────────
    ticks_loaded = data_feed.warm_up()
    if ticks_loaded > 0:
        print(f"\n  ✅ Warm-up complete: {ticks_loaded} ticks loaded")
    else:
        print(f"\n  ⚠️ Warm-up failed. Starting from scratch.")

    print(f"  Agent running. Ctrl+C to stop.\n")

    while True:
        try:
            # ── Layer 1: Fetch live state ──────────────────────────────────
            tick = data_feed.get_latest_tick()
            portfolio = data_feed.get_portfolio()

            if not tick or not portfolio:
                print("  ⚠️ API returned None. Retrying next tick...")
                time.sleep(TICK_INTERVAL)
                continue

            price = tick.get("close", 0)

            # ── Market Close Check ─────────────────────────────────────────
            if tick.get("phase") == "closed":
                _print_session_summary(portfolio, executor, risk, broker)
                break

            # ── Backup Stop-Loss (safety net in main loop) ─────────────────
            if executor.entry_price and portfolio.get("shares", 0) > 0:
                if (price - executor.entry_price) / executor.entry_price < -BACKUP_STOP_LOSS:
                    shares = portfolio["shares"]
                    result = executor.execute_signal("sell", shares, price, tick.get("tick_number", 0))
                    if result["executed"]:
                        risk.record_trade("sell", shares, price, -BACKUP_STOP_LOSS)
                    print(f"  [{tick.get('tick_number',0)}] 🛑 STOP-LOSS @ ${price:.4f}")
                    time.sleep(TICK_INTERVAL)
                    continue

            # ── Run Full Pipeline (Layers 2-6) ─────────────────────────────
            process_tick(tick, portfolio, layers)

        except KeyboardInterrupt:
            perf = executor.get_performance()
            print(f"\n\n🛑 Stopped by user. Trades: {perf['total_trades']} | Win rate: {perf['win_rate']}")
            break
        except Exception as e:
            print(f"  ❌ Error: {e}")

        # ── Wait for next tick ─────────────────────────────────────────────
        time.sleep(TICK_INTERVAL)


def _print_session_summary(portfolio, executor, risk, broker):
    """Prints a comprehensive session report at market close."""
    perf = executor.get_performance()
    risk_status = risk.get_status()
    api_stats = broker.get_stats()

    print("\n" + "=" * 60)
    print("  🏁 MARKET CLOSED — SESSION SUMMARY")
    print("=" * 60)
    print(f"  Net Worth:      ${portfolio.get('net_worth', 0):,.2f}")
    print(f"  PnL:            {portfolio.get('pnl_pct', 0):+.2f}%")
    print(f"  Cash:           ${portfolio.get('cash', 0):,.2f}")
    print(f"  Shares:         {portfolio.get('shares', 0)}")
    print(f"  ─────────────────────────────────────")
    print(f"  Total Trades:   {perf['total_trades']}")
    print(f"  Win Rate:       {perf['win_rate']}")
    print(f"  Cumulative PnL: {perf['cumulative_pnl']}")
    print(f"  ─────────────────────────────────────")
    print(f"  Risk Score:     {risk_status['risk_score']:.0f}/100")
    print(f"  Max Drawdown:   {risk_status['drawdown_pct']:.2%}")
    print(f"  Position Cap:   {risk_status['dynamic_position_cap']:.0%}")
    print(f"  Kill Switch:    {'TRIGGERED ❌' if risk_status['is_killed'] else 'OK ✅'}")
    print(f"  ─────────────────────────────────────")
    print(f"  API Requests:   {api_stats['requests']}")
    print(f"  API Errors:     {api_stats['error_rate']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
