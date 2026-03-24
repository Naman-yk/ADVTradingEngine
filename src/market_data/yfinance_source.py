import yfinance as yf
import pandas as pd
from typing import Optional
from src.market_data.base_data_source import MarketDataSource

class YFinanceSource(MarketDataSource):
    """
    Concrete implementation of MarketDataSource using Yahoo Finance.
    Best for historical daily/intraday OHLCV data.
    """

    def get_data(self, symbol: str, start_date: str, end_date: Optional[str] = None) -> pd.DataFrame:
        """
        Fetches historical data using yfinance.
        """
        try:
            ticker = yf.Ticker(symbol)
            df = ticker.history(start=start_date, end=end_date)
            
            # Standardizing Column Names (Crucial for downstream layers)
            df = df.reset_index()
            cols = {
                'Date': 'timestamp',
                'Datetime': 'timestamp',
                'Open': 'open',
                'High': 'high',
                'Low': 'low',
                'Close': 'close',
                'Volume': 'volume'
            }
            df = df.rename(columns=cols)
            
            # Drop unnecessary columns
            df = df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]
            return df
        except Exception as e:
            print(f"Error fetching data from YFinance for {symbol}: {e}")
            return pd.DataFrame()

    def get_latest_price(self, symbol: str) -> float:
        """
        Fetches the last closing price.
        """
        ticker = yf.Ticker(symbol)
        data = ticker.history(period="1d")
        if not data.empty:
            return float(data['Close'].iloc[-1])
        return 0.0
