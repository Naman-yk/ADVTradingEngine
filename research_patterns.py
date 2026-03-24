import os
import requests
import pandas as pd
import numpy as np
from typing import Dict, List, Any

# Configuration
API_URL = os.getenv("API_URL", "https://algotrading.sanyamchhabra.in")
API_KEY = os.getenv("TEAM_API_KEY", "ak_8a2de3140d4b0b1b82cd8b1015744cdd")
HEADERS = {"X-API-Key": API_KEY}
TRAINING_DATA_PATH = "asset_alpha_training.csv"

def fetch_live_data():
    print(f"Fetching live data from {API_URL}/api/history...")
    try:
        resp = requests.get(f"{API_URL}/api/history", headers=HEADERS)
        if resp.status_code == 200:
            return pd.DataFrame(resp.json())
        else:
            print(f"Error fetching live data: {resp.status_code}")
            return None
    except Exception as e:
        print(f"Exception fetching live data: {e}")
        return None

def analyze_dataset(df, name):
    print(f"\n--- Analyzing {name} ({len(df)} rows) ---")
    
    # Standardize columns to lowercase
    df.columns = [c.lower() for c in df.columns]
    
    if 'close' in df.columns:
        price_col = 'close'
    elif 'price' in df.columns:
        price_col = 'price'
    else:
        print(f"Available columns: {df.columns}")
        return

    # 1. Return Autocorrelation
    df['log_return'] = np.log(df[price_col] / df[price_col].shift(1))
    df = df.dropna(subset=['log_return']).copy()
    
    print("\nSTEP 1: Return Autocorrelation (Lags 1-50)")
    autocorr = [df['log_return'].autocorr(lag=i) for i in range(1, 51)]
    significant_lags = []
    threshold = 2 / np.sqrt(len(df))
    for i, corr in enumerate(autocorr):
        if abs(corr) > threshold:
            significant_lags.append((i+1, corr))
    
    print(f"Top significant lags: {sorted(significant_lags, key=lambda x: abs(x[1]), reverse=True)[:10]}")

    # 2. Volatility Clustering
    print("\nSTEP 2: Volatility Clustering")
    df['rolling_vol'] = df['log_return'].rolling(window=30).std()
    df = df.dropna(subset=['rolling_vol']).copy()
    vol_autocorr = df['rolling_vol'].autocorr(lag=1)
    print(f"Volatility AR(1): {vol_autocorr:.4f}")

    # 3. Volume Impact
    if 'volume' in df.columns:
        vol_col = 'volume'
        print("\nSTEP 3: Volume Impact")
        df['volume_ratio'] = df[vol_col] / df[vol_col].rolling(window=20).mean()
        # Correlation between volume spike and next 3-tick return
        df['next_3_ret'] = df['log_return'].shift(-3).rolling(window=3).sum()
        df_vol = df.dropna(subset=['volume_ratio', 'next_3_ret']).copy()
        if len(df_vol) > 0:
            vol_impact_corr = df_vol[['volume_ratio', 'next_3_ret']].corr().iloc[0, 1]
            print(f"Volume Ratio correlation with next 3-tick return: {vol_impact_corr:.4f}")

    # 4. Cycle Detection (FFT)
    print("\nSTEP 4: Cycle Detection (FFT)")
    prices = df[price_col].values
    fft_vals = np.abs(np.fft.fft(prices - np.mean(prices)))
    freqs = np.fft.fftfreq(len(prices))
    # Find dominant frequency (excluding DC)
    idx = np.argmax(fft_vals[1:len(fft_vals)//2]) + 1
    dominant_period = 1 / freqs[idx]
    print(f"Dominant cycle period: {dominant_period:.2f} ticks")

    # 5. Range Expansion
    print("\nSTEP 5: Range Expansion")
    df['rolling_range'] = df[price_col].rolling(window=20).max() - df[price_col].rolling(window=20).min()
    df['next_move_size'] = np.abs(df['log_return'].shift(-5).rolling(window=5).sum())
    df_range = df.dropna(subset=['rolling_range', 'next_move_size']).copy()
    if len(df_range) > 0:
        range_move_corr = df_range[['rolling_range', 'next_move_size']].corr().iloc[0, 1]
        print(f"Rolling range correlation with next 5-tick move size: {range_move_corr:.4f}")

    # 6. Short-Horizon Predictability
    print("\nSTEP 6: Short-Horizon Predictability")
    df['recent_return_3'] = df['log_return'].rolling(window=3).sum()
    df['recent_return_5'] = df['log_return'].rolling(window=5).sum()
    df['z_score'] = (df[price_col] - df[price_col].rolling(window=20).mean()) / df[price_col].rolling(window=20).std()
    
    # Target for correlation
    df['next_3_ret'] = df['log_return'].shift(-3).rolling(window=3).sum()
    
    features = ['recent_return_3', 'recent_return_5', 'rolling_vol', 'z_score']
    if 'volume_ratio' in df.columns:
        features.append('volume_ratio')
        
    for feat in features:
        df_clean = df.dropna(subset=[feat, 'next_3_ret'])
        if len(df_clean) > 0:
            corr = df_clean[[feat, 'next_3_ret']].corr().iloc[0, 1]
            print(f"Feature '{feat}' correlation with next 3-tick return: {corr:.4f}")

def main():
    # Training Data
    if os.path.exists(TRAINING_DATA_PATH):
        df_train = pd.read_csv(TRAINING_DATA_PATH)
        analyze_dataset(df_train, "Training Data (OHLCV)")
    
    # Live Data
    df_live = fetch_live_data()
    if df_live is not None:
        analyze_dataset(df_live, "Live Data (Ticks)")

if __name__ == "__main__":
    main()
