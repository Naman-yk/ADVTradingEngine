======================================================================
TEAM ASSET ALPHA — HACKATHON SUBMISSION README
======================================================================

1. STRATEGY OVERVIEW
----------------------------------------------------------------------
Our agent replaces the weak SMA crossover from the starter template
with a 4-layer production pipeline:

  Layer 2 — FeaturePipeline:
    Computes RSI-14, Z-Score (30-period), MA crossover (fast-10 / slow-30), 
    rolling volatility, and momentum from live OHLCV ticks.

  Layer 3 — ReturnPredictor (XGBoost):
    A pre-trained XGBoost classifier predicts UP/DOWN direction with
    probability confidence. Trained via walk-forward split on historical
    data to prevent lookahead bias.

  Layer 4 — StrategyManager:
    Detects market REGIME (high volatility → trend following, sideways
    → mean reversion) and routes signals accordingly. Both strategies
    are forced Long-Only for competition compliance.

  Layer 5 — RiskManager:
    Validates every trade before execution. Enforces:
      • 60% max position size (fee-adjusted)
      • No short selling
      • 15% drawdown kill switch
      • Cooldown after consecutive losses
      • Dust filter (rejects trades < $50)
      • Max 500 trades per session (anti-churn)

2. POSITION SIZING
----------------------------------------------------------------------
The StrategyManager calculates a dollar-denominated position size based
on volatility and regime. The RiskManager then:
  1. Converts dollars → integer shares
  2. Caps by available cash (after 0.1% fee)
  3. Caps by 60% exposure rule
  4. Rejects dust trades

3. RISK MANAGEMENT
----------------------------------------------------------------------
  • Backup stop-loss (1.5%) in the main loop (same pattern as starter)
  • Strategy-level stop-losses (2-3%)
  • Portfolio-level 15% drawdown kill switch
  • Cooldown period after 2 consecutive losing trades
  • Cash decay mitigation: deploy aggressively on high-conviction signals

4. ERROR HANDLING
----------------------------------------------------------------------
  • HTTP 429 rate limits: caught and skipped
  • Connection errors: caught, retry on next tick
  • Timeouts: caught, retry on next tick
  • KeyboardInterrupt: clean shutdown with trade count

5. HOW TO RUN
----------------------------------------------------------------------
  API_URL=http://server TEAM_API_KEY=your_key python agent.py

Dependencies: pandas, numpy, requests, xgboost, scikit-learn, joblib
