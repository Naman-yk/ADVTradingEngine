import pandas as pd
import numpy as np
from typing import Tuple

class TechnicalIndicators:
    """
    Mathematical engine for calculating technical indicators.
    Every indicator returns a Series to keep it compatible with Pandas joining.
    """

    @staticmethod
    def moving_average(series: pd.Series, window: int) -> pd.Series:
        """
        Calculates Simple Moving Average (SMA).
        Intuition: Filters out daily noise to find the 'True' average price.
        Math: (P1 + P2 + ... + Pn) / n
        """
        return series.rolling(window=window).mean()

    @staticmethod
    def exponential_moving_average(series: pd.Series, window: int) -> pd.Series:
        """
        Calculates EMA.
        Math: Multiplier = 2 / (window + 1); Today's EMA = (Price - Yesterday's EMA) * Multiplier + Yesterday's EMA
        Intuition: Reacts faster to recent price changes than SMA.
        """
        return series.ewm(span=window, adjust=False).mean()

    @staticmethod
    def rolling_volatility(series: pd.Series, window: int) -> pd.Series:
        """
        Math: Standard Deviation of the log-returns.
        Intuition: Measures the 'Dispersion' of price—how wild the swings are.
        """
        returns = np.log(series / series.shift(1))
        return returns.rolling(window=window).std() * np.sqrt(252) # type: ignore

    @staticmethod
    def rsi(series: pd.Series, window: int = 14) -> pd.Series:
        """
        Relative Strength Index (RSI).
        Math: 100 - (100 / (1 + RS)), where RS = Avg Gain / Avg Loss.
        Intuition: Measures momentum. >70 is 'Overbought', <30 is 'Oversold'.
        """
        delta = series.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        
        rs = gain / loss
        return 100 - (100 / (1 + rs))

    @staticmethod
    def momentum(series: pd.Series, window: int = 10) -> pd.Series:
        """
        Math: Price_today - Price_n_days_ago.
        Intuition: Is the horse running faster today than it was yesterday?
        """
        return series.diff(window)

    @staticmethod
    def atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
        """
        Average True Range (ATR).
        Measures the market 'Breathing Room' or total volatility.
        """
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.rolling(window=window).mean()

    @staticmethod
    def wick_ratios(high: pd.Series, low: pd.Series, close: pd.Series, open: pd.Series) -> Tuple[pd.Series, pd.Series]:
        """
        Upper and Lower wick ratios.
        Intuition: Long upper wicks = Exhaustion (Bearish). Long lower wicks = Support (Bullish).
        """
        body = abs(close - open)
        upper_wick = high - np.maximum(open, close)
        lower_wick = np.minimum(open, close) - low
        
        # Avoid division by zero
        total_range = high - low
        total_range = total_range.replace(0, 1e-9)
        
        return upper_wick / total_range, lower_wick / total_range

    @staticmethod
    def volume_ratio(volume: pd.Series, window: int = 10) -> pd.Series:
        """
        Current volume relative to its moving average.
        Intuition: 2x volume on a breakout = High Conviction.
        """
        return volume / volume.rolling(window=window).mean()

    @staticmethod
    def adx(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
        """
        Average Directional Index (ADX).
        Math: Smoothed moving average of DX.
        Intuition: >25 = Trending, <20 = Non-trending (Choppy).
        """
        plus_dm = high.diff().clip(lower=0)
        minus_dm = (-low.diff()).clip(lower=0)
        
        tr = pd.concat([
            high - low,
            abs(high - close.shift(1)),
            abs(low - close.shift(1))
        ], axis=1).max(axis=1)
        
        atr = tr.rolling(window=window).mean()
        
        plus_di = 100 * (plus_dm.rolling(window=window).mean() / atr)
        minus_di = 100 * (minus_dm.rolling(window=window).mean() / atr)
        
        dx = 100 * (abs(plus_di - minus_di) / (plus_di + minus_di).replace(0, 1e-9))
        return dx.rolling(window=window).mean()

    @staticmethod
    def slope(series: pd.Series, window: int = 5) -> pd.Series:
        """
        Calculates the linear regression slope of the price.
        Intuition: Degrees of ascent/descent.
        """
        return series.diff(window) / window
