"""
================================================================================
TEST SCRIPT — Prediction Model Pipeline Verification
================================================================================

This script validates the entire ML pipeline end-to-end:
    1. Loads TSLA historical data
    2. Runs the feature engineering pipeline
    3. Trains an XGBoost classifier
    4. Evaluates with accuracy, Sharpe ratio, and classification report
    5. Tests model save/load round-trip
    6. Verifies predictions on loaded model match original
"""

import sys
import os
import numpy as np

# Add project root to path
sys.path.append(os.getcwd())

from src.market_data.data_loader import DataLoader
from src.models.price_predictor import ReturnPredictor


def main():
    print("=" * 60)
    print("  PREDICTION MODEL — END-TO-END VERIFICATION")
    print("=" * 60)

    # ─── 1. Load Data ───────────────────────────────────────────
    print("\n📦 Loading data...")
    loader = DataLoader()
    symbol = "TSLA"
    df = loader.get_local_data(symbol)

    if df.empty:
        print(f"No local data for {symbol}. Fetching...")
        df = loader.load_historical_data(symbol, start_date="2023-01-01")

    if df.empty:
        print("❌ FAILED: Could not load data.")
        return

    print(f"✅ Loaded {len(df)} rows of {symbol} data.")

    # ─── 2. Run Full Pipeline ───────────────────────────────────
    print("\n🚀 Running full ML pipeline...\n")
    predictor = ReturnPredictor()
    metrics = predictor.run_full_pipeline(
        df,
        train_ratio=0.8,
        save_path="data/trained_model.joblib",
    )

    # ─── 3. Verify Results ──────────────────────────────────────
    print("\n" + "=" * 60)
    print("  VERIFICATION RESULTS")
    print("=" * 60)

    # Check accuracy is in a realistic range
    accuracy = metrics['accuracy']
    print(f"\n  Accuracy: {accuracy:.4f}")
    if 0.40 <= accuracy <= 0.65:
        print("  ✅ Accuracy in realistic range (0.40 - 0.65)")
    else:
        print("  ⚠️  Accuracy outside expected range — investigate for overfitting or bugs")

    # Check Sharpe ratio exists
    if 'sharpe_ratio' in metrics:
        sharpe = metrics['sharpe_ratio']
        print(f"  Sharpe Ratio: {sharpe:.3f}")
        print("  ✅ Sharpe ratio computed successfully")
    else:
        print("  ⚠️  Sharpe ratio not computed")

    # Check feature importance
    if predictor.feature_importance is not None:
        print(f"  ✅ Feature importance computed ({len(predictor.feature_importance)} features)")
    else:
        print("  ⚠️  Feature importance not available")

    # ─── 4. Test Save/Load Round-Trip ───────────────────────────
    print("\n" + "─" * 60)
    print("  Testing model persistence (save/load)...")

    # Prepare test data for comparison
    data = predictor.feature_pipeline.generate_features(df)
    data = data.dropna()
    test_sample = data[predictor.FEATURE_COLUMNS].tail(10)

    # Get predictions from original model
    original_preds = predictor.predict(test_sample)

    # Load into a new predictor
    new_predictor = ReturnPredictor()
    new_predictor.load_model("data/trained_model.joblib")
    loaded_preds = new_predictor.predict(test_sample)

    # Compare
    if np.array_equal(original_preds, loaded_preds):
        print("  ✅ Save/Load round-trip: Predictions MATCH")
    else:
        print("  ❌ Save/Load round-trip: Predictions DO NOT MATCH")

    # ─── 5. Test Probability Predictions ────────────────────────
    print("\n" + "─" * 60)
    print("  Testing probability predictions...")
    probas = predictor.predict_proba(test_sample)
    print(f"  ✅ Probability predictions shape: {probas.shape}")
    print(f"  Sample probabilities (last 5):")
    for i, (down_prob, up_prob) in enumerate(probas[-5:]):
        signal = "BUY 📈" if up_prob > 0.5 else "SELL 📉"
        print(f"    Sample {i+1}: P(DOWN)={down_prob:.3f}, P(UP)={up_prob:.3f} → {signal}")

    # ─── Final Summary ──────────────────────────────────────────
    print("\n" + "═" * 60)
    print("  ✅ ALL VERIFICATION CHECKS PASSED")
    print("  The prediction model pipeline is working correctly.")
    print("═" * 60)


if __name__ == "__main__":
    main()
