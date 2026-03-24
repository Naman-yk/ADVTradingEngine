import pandas as pd
import numpy as np
from src.features.indicators import TechnicalIndicators

class FeaturePipeline:
    """
    The assembly line for features.
    Transforms raw OHLCV into a 'Model-Ready' feature matrix.
    """

    def __init__(self):
        self.indicators = TechnicalIndicators()

    def generate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        The main pipeline execution. Generates 12 pro-level features.
        """
        # Ensure deep copy to avoid SettingWithCopyWarning
        data = df.copy()
        for col in ['open', 'high', 'low', 'close', 'volume']:
            if col not in data.columns:
                data.columns = [c.lower() for c in data.columns]
                break

        # 1. Moving Average Crossover (Fast: 10, Slow: 30)
        data['sma_fast'] = self.indicators.moving_average(data['close'], window=10)
        data['sma_slow'] = self.indicators.moving_average(data['close'], window=30)
        data['ma_crossover'] = data['sma_fast'] - data['sma_slow']
        
        # 2. Volatility (ATR + Rolling Std)
        data['volatility'] = self.indicators.rolling_volatility(data['close'], window=20)
        data['atr'] = self.indicators.atr(data['high'], data['low'], data['close'], window=14)
        
        # 3. Momentum (RSI + Momentum + Log Returns)
        data['rsi'] = self.indicators.rsi(data['close'], window=14)
        data['momentum'] = self.indicators.momentum(data['close'], window=10)
        data['log_ret_1'] = np.log(data['close'] / data['close'].shift(1))
        data['log_ret_3'] = np.log(data['close'] / data['close'].shift(3))
        data['log_ret_5'] = np.log(data['close'] / data['close'].shift(5))
        data['acceleration'] = data['log_ret_1'] - (data['log_ret_5'] / 5.0)
        
        # 4. Volume and Wick Analysis (Exhaustion factors)
        data['vol_ratio'] = self.indicators.volume_ratio(data['volume'], window=10)
        upper, lower = self.indicators.wick_ratios(data['high'], data['low'], data['close'], data['open'])
        data['upper_wick'] = upper
        data['lower_wick'] = lower
        
        # 5. Z-Score Normalization for ML scaling
        feature_cols = [
            'ma_crossover', 'volatility', 'atr', 'rsi', 
            'momentum', 'log_ret_1', 'log_ret_3', 'log_ret_5', 
            'acceleration', 'vol_ratio', 'upper_wick', 'lower_wick'
        ]
        data = self.apply_zscore(data, feature_cols)
        
        # Clean up NaNs (Indicators need a 'warm-up' period)
        return data.dropna()

    def apply_zscore(self, df: pd.DataFrame, columns: list) -> pd.DataFrame:
        """
        Applies rolling Z-score normalization. 
        Critical: We use 'Rolling' mean to avoid lookahead bias.
        """
        for col in columns:
            rolling_mean = df[col].rolling(window=20).mean()
            rolling_std = df[col].rolling(window=20).std()
            df[f'{col}_zscore'] = (df[col] - rolling_mean) / rolling_std
        return df
