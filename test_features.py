import sys
import os
import pandas as pd

# Add the project root to sys.path
sys.path.append(os.getcwd())

from src.market_data.data_loader import DataLoader
from src.features.feature_pipeline import FeaturePipeline

def main():
    print("=== Feature Engineering Layer Verification ===")
    
    # 1. Load Data (Using our Phase 1 components)
    loader = DataLoader()
    symbol = "TSLA"
    df = loader.get_local_data(symbol)
    
    if df.empty:
        print(f"No local data for {symbol}. Fetching...")
        df = loader.load_historical_data(symbol, start_date="2023-01-01")
    
    # 2. Initialize Pipeline
    pipeline = FeaturePipeline()
    
    # 3. Generate Features
    print(f"Generating features for {symbol}...")
    feature_df = pipeline.generate_features(df)
    
    if not feature_df.empty:
        print("\nSuccess! Features generated.")
        print("\nColumns in Feature Matrix:")
        print(feature_df.columns.tolist())
        
        print("\nFirst 5 rows of Feature Matrix (Z-Scores):")
        cols_to_show = ['timestamp', 'close', 'ma_crossover_zscore', 'volatility_zscore', 'momentum_zscore', 'rsi_zscore']
        print(feature_df[cols_to_show].head())
        
        print("\nFeature Summary Statistics:")
        print(feature_df[['ma_crossover_zscore', 'volatility_zscore', 'momentum_zscore', 'rsi_zscore']].describe())
    else:
        print("Failed to generate features. Check your indicators and pipeline logic.")

if __name__ == "__main__":
    main()
