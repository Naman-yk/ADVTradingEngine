from abc import ABC, abstractmethod
import pandas as pd
from typing import Optional

class MarketDataSource(ABC):
    """
    Abstract Base Class for all Market Data Sources.
    
    This ensures that regardless of the provider (YFinance, Bloomberg, Alpaca),
    the data provided to the rest of the system is consistent.
    """

    @abstractmethod
    def get_data(self, symbol: str, start_date: str, end_date: Optional[str] = None) -> pd.DataFrame:
        """
        Fetch historical OHLCV data for a given symbol.
        """
        pass

    @abstractmethod
    def get_latest_price(self, symbol: str) -> float:
        """
        Fetch the most recent price for a given symbol.
        """
        pass
