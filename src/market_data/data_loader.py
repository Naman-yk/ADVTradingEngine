import pandas as pd
import sys
import os
from typing import Optional

# Ensure project root is in path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.market_data.yfinance_source import YFinanceSource

class DataLoader:
    """
    The DataLoader is the 'Persistence Layer' of our Market Data.
    It orchestrates fetching data from sources and saving it for offline use.
    """
    
    def __init__(self, storage_dir: str = "data"):
        self.storage_dir = storage_dir
        self.source = YFinanceSource()
        
        # Ensure data directory exists
        if not os.path.exists(self.storage_dir):
            os.makedirs(self.storage_dir)

    def load_historical_data(self, symbol: str, start_date: str, end_date: Optional[str] = None, save: bool = True) -> pd.DataFrame:
        """
        Fetches historical data and optionally saves it localy.
        
        System Design: This method acts as a 'Facade' - it simplifies the 
        complex details of fetching and saving into one clean interface.
        """
        print(f"Loading data for {symbol}...")
        df = self.source.get_data(symbol, start_date, end_date)
        
        if df.empty:
            return df
            
        if save:
            file_path = os.path.join(self.storage_dir, f"{symbol}_historical.csv")
            df.to_csv(file_path, index=False)
            print(f"Data saved to {file_path}")
            
        return df

    def get_local_data(self, symbol: str) -> pd.DataFrame:
        """
        Reads data from local storage to avoid redundant API calls.
        """
        file_path = os.path.join(self.storage_dir, f"{symbol}_historical.csv")
        if os.path.exists(file_path):
            return pd.read_csv(file_path)
        return pd.DataFrame()

if __name__ == "__main__":
    loader = DataLoader()
    data = loader.load_historical_data("TSLA", "2024-01-01")
    print(data.head())
