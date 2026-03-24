"""
================================================================================
ASSET ALPHA — AGENT.PY (Competition Submission)
================================================================================

STRATEGY: "Smart Decay Shield" — Context-Aware Deployment

SANDBOX MODE (no cash decay):
  - Deploy 59% immediately to capture market trend
  - Actively trade momentum signals for extra alpha
  - Use XGBoost + Z-Score for entry/exit timing

LIVE MODE (with cash decay):
  - Deploy 59% at Tick 1 to shield from decay
  - Hold by default, only sell on triple-confirmed crash
  - Re-enter immediately after crash evasion

The agent auto-detects which mode it's in based on the API phase.
================================================================================
"""

import os, sys, time, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.execution.broker_api import BrokerAPI
from src.execution.order_executor import OrderExecutor
from src.features.feature_pipeline import FeaturePipeline
from src.models.price_predictor import ReturnPredictor

# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════
TARGET_EXPOSURE = 0.59       # Just under the 60% server hard limit

# Active trading thresholds (used when we can afford to trade)
MOMENTUM_BUY_THRESHOLD = 0.15    # 5-tick ret > 0.15% → momentum entry
MOMENTUM_SELL_THRESHOLD = -0.20  # 5-tick ret < -0.20% → exit losing position
ZSCORE_OVERBOUGHT = 2.5         # Z > 2.5 → consider selling
ZSCORE_OVERSOLD = -2.0           # Z < -2.0 → strong buy signal

# Crash evasion (conservative, used in live mode)
CRASH_MOMENTUM = -0.30
CRASH_CONSEC_DOWN = 3

# ══════════════════════════════════════════════════════════════════════════════
# INITIALIZE LAYERS
# ══════════════════════════════════════════════════════════════════════════════
broker = BrokerAPI()
executor = OrderExecutor(broker=broker, paper_mode=False)
feature_pipeline = FeaturePipeline()

predictor = None
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "institutional_model_v2.joblib")
if os.path.exists(MODEL_PATH):
    try:
        predictor = ReturnPredictor()
        predictor.load_model(MODEL_PATH)
        print(f"[INIT] ✅ XGBoost model loaded.")
    except Exception as e:
        print(f"[INIT] ⚠️ Model load failed: {e}")

# ══════════════════════════════════════════════════════════════════════════════
# STATE
# ══════════════════════════════════════════════════════════════════════════════
shield_deployed = False
entry_price = None
consecutive_down = 0

def compute_signals(hist):
    """Compute momentum and z-score from raw tick history."""
    if len(hist) < 30:
        return {}
    
    closes = [t['close'] for t in hist[-30:]]
    c = np.array(closes)
    
    signals = {}
    
    # Momentum (5-tick)
    if len(c) >= 5:
        signals['mom_5'] = (c[-1] / c[-5] - 1) * 100
    
    # Momentum (10-tick)
    if len(c) >= 10:
        signals['mom_10'] = (c[-1] / c[-10] - 1) * 100
    
    # Z-Score (30-tick)
    if len(c) >= 30:
        mean_30 = c.mean()
        std_30 = c.std()
        if std_30 > 0:
            signals['zscore'] = (c[-1] - mean_30) / std_30
    
    # Consecutive direction
    if len(c) >= 4:
        rets = np.diff(c[-4:])
        signals['consec_down'] = int(np.all(rets < 0))
    
    # XGBoost prediction
    if predictor and predictor.is_trained:
        try:
            df = pd.DataFrame(hist[-60:])
            features_df = feature_pipeline.generate_features(df)
            if not features_df.empty:
                row = features_df[predictor.FEATURE_COLUMNS].iloc[[-1]]
                pp = predictor.predict_proba(row)[0]
                signals['up_proba'] = float(pp[1])
                signals['down_proba'] = float(pp[0])
        except:
            pass
    
    return signals


def decide(hist, port, price, phase="sandbox"):
    """
    Core decision engine.
    """
    global shield_deployed, entry_price, consecutive_down
    
    net_worth = port.get("net_worth", 100000)
    shares = port.get("shares", 0)
    cash = port.get("cash", net_worth)
    current_exposure = (shares * price) / net_worth if net_worth > 0 else 0
    
    signals = compute_signals(hist)
    mom_5 = signals.get('mom_5', 0)
    zscore = signals.get('zscore', 0)
    up_proba = signals.get('up_proba', 0.5)
    
    is_live = (phase == "live")  # Cash decay only in live mode
    
    # ────────────────────────────────────────────────────────────────
    # RULE 1: DEPLOY SHIELD (Get to 59% exposure ASAP)
    # This is always the highest priority action
    # ────────────────────────────────────────────────────────────────
    if current_exposure < TARGET_EXPOSURE - 0.05:
        # In sandbox: be slightly selective (wait for non-overbought)
        # In live: deploy immediately regardless (decay is worse)
        should_buy = True
        
        if not is_live and shield_deployed and len(hist) > 30:
            # Only hesitate if extremely overbought
            if zscore > 3.0 and mom_5 < -0.1:
                should_buy = False  # Wait for pullback
        
        if should_buy:
            target_dollars = net_worth * TARGET_EXPOSURE
            current_dollars = shares * price
            dollars_to_buy = target_dollars - current_dollars
            
            if dollars_to_buy > 50 and cash > dollars_to_buy * 1.002:
                qty = int(dollars_to_buy / price)
                if qty > 0:
                    shield_deployed = True
                    entry_price = price
                    return "buy", qty
    
    # ────────────────────────────────────────────────────────────────
    # RULE 2: ACTIVE TRADING (Sandbox only — no decay penalty for cash)
    # ────────────────────────────────────────────────────────────────
    if not is_live and shield_deployed and current_exposure > 0.1 and len(hist) > 30:
        # Sell on strong overbought + momentum reversal
        if zscore > ZSCORE_OVERBOUGHT and mom_5 < -0.05:
            # Check: is the model also bearish?
            if up_proba < 0.45:
                sell_qty = shares
                if sell_qty > 0:
                    entry_price = None
                    return "sell", sell_qty
        
        # Sell on strong crash momentum
        if mom_5 < MOMENTUM_SELL_THRESHOLD and signals.get('mom_10', 0) < -0.25:
            sell_qty = shares
            if sell_qty > 0:
                entry_price = None
                return "sell", sell_qty
    
    # ────────────────────────────────────────────────────────────────
    # RULE 3: CRASH EVASION (Live mode — very conservative)
    # ────────────────────────────────────────────────────────────────
    if is_live and shield_deployed and current_exposure > 0.1 and len(hist) > 30:
        crash_signals = 0
        
        if mom_5 < CRASH_MOMENTUM:
            crash_signals += 1
        if signals.get('consec_down', 0):
            crash_signals += 1
        if signals.get('down_proba', 0) > 0.75:
            crash_signals += 1
        
        if crash_signals >= 3:
            sell_qty = shares
            if sell_qty > 0:
                entry_price = None
                return "sell", sell_qty
    
    return "hold", 0


# ══════════════════════════════════════════════════════════════════════════════
# MAIN RUN LOOP
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 60)
    print("  ASSET ALPHA — SMART DECAY SHIELD v3.0")
    print("  Auto-detects sandbox vs live mode")
    print("=" * 60)

    hist = []
    try:
        hist = broker.get_history() or []
        print(f"  ✅ Pre-fetched {len(hist)} ticks.")
    except:
        pass

    while True:
        try:
            tick = broker.get_price()
            port = broker.get_portfolio()

            if not tick or not port:
                time.sleep(10)
                continue

            price = tick["close"]
            tick_num = tick.get("tick_number", 0)
            phase = tick.get("phase", "sandbox")

            # Update history
            if not hist or hist[-1].get("tick_number") != tick_num:
                hist.append(tick)
            if len(hist) > 200:
                hist = hist[-150:]

            # Market Close
            if phase == "closed":
                print(f"\n🏁 Session ended. Net Worth: ${port['net_worth']:,.2f}")
                break

            # Execute
            action, qty = decide(hist, port, price, phase)

            if action in ["buy", "sell"] and qty > 0:
                if action == "sell":
                    qty = min(qty, port["shares"])
                if qty > 0:
                    result = executor.execute_signal(action, qty, price, tick_num)
                    if result["executed"]:
                        label = "🛡️ SHIELD" if action == "buy" else "🚨 EXIT"
                        exp = ((port["shares"] + (qty if action == "buy" else -qty)) * price / port["net_worth"] * 100)
                        print(f"  [{tick_num}] {label} {action.upper()} {qty} @ {price:.4f} | Exposure → {exp:.0f}%")
            else:
                if tick_num % 100 == 0:
                    exposure = (port['shares'] * price / port['net_worth'] * 100) if port['net_worth'] > 0 else 0
                    print(f"  [{tick_num}] 🛡️ HOLD | NW: ${port['net_worth']:,.0f} | Exp: {exposure:.0f}% | PnL: {port['pnl_pct']:+.2f}%")

        except KeyboardInterrupt:
            print("\n⏹️ Agent stopped.")
            break
        except Exception as e:
            print(f"  ❌ Error: {e}")

        time.sleep(10)
