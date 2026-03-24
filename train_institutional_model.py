"""
Script to retrain the ReturnPredictor with the new 12-factor Institutional Alpha feature set.
"""

import os
import sys
import pandas as pd
import numpy as np

# Add project root to path
sys.path.append(os.getcwd())

from src.models.price_predictor import ReturnPredictor

TRAINING_DATA = "asset_alpha_training.csv"
MODEL_SAVE_PATH = "data/institutional_model_v2.joblib"

def main():
    print("=" * 60)
    print("  RETRAINING INSTITUTIONAL MODEL (XGBOOST 2.0)")
    print("=" * 60)

    if not os.path.exists(TRAINING_DATA):
        print(f"❌ Error: {TRAINING_DATA} not found. Run prepare_training_data.py first.")
        return

    print(f"📦 Loading {TRAINING_DATA}...")
    df = pd.read_csv(TRAINING_DATA)
    
    # Ensure columns are lowercase for pipeline
    df.columns = [c.lower() for c in df.columns]
    
    # Rename 'date' to 'timestamp' if needed by pipeline (pipeline often expects 'close' etc)
    if 'date' in df.columns and 'timestamp' not in df.columns:
        df['timestamp'] = df['date']

    print(f"✅ Loaded {len(df)} rows.")

    # Instantiate predictor (ReturnPredictor now defaults to the 12-factor FEATURE_COLUMNS)
    predictor = ReturnPredictor()

    print("\n🚀 Starting training pipeline...")
    # run_full_pipeline: 
    # 1. generates features using FeaturePipeline (which now has 12 features)
    # 2. trains model
    # 3. evaluates
    # 4. saves
    metrics = predictor.run_full_pipeline(
        df,
        train_ratio=0.85,
        save_path=MODEL_SAVE_PATH
    )

    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE")
    print("=" * 60)
    print(f"  Accuracy: {metrics.get('accuracy', 0):.4f}")
    if 'sharpe_ratio' in metrics:
        print(f"  Sharpe Ratio: {metrics['sharpe_ratio']:.3f}")
    
    print(f"\n✅ Model saved to: {MODEL_SAVE_PATH}")
    
    # Display top 5 features
    if predictor.feature_importance is not None:
        print("\n🔝 Top 5 Features:")
        top_5 = predictor.feature_importance.head(5)
        for i, row in top_5.iterrows():
            print(f"    {row['feature']}: {row['importance']:.4f}")

if __name__ == "__main__":
    main()
