import time
import sys
import os
from typing import Callable, List

# Ensure project root is in path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.market_data.yfinance_source import YFinanceSource

class MarketStream:
    """
    The MarketStream represents the 'Live' part of the data layer.
    In a production system, this would be a WebSocket connection.
    Here, we simulate it using polling.
    """

    def __init__(self, symbols: List[str]):
        self.symbols = symbols
        self.source = YFinanceSource()
        self.is_running = False
        self.callbacks: List[Callable] = []

    def subscribe(self, callback: Callable):
        """
        Add a function (callback) to be executed whenever new data arrives.
        This is a 'Publisher-Subscriber' pattern.
        """
        self.callbacks.append(callback)

    def start(self, interval_seconds: int = 5):
        """
        Starts the 'stream' (polling loop).
        """
        self.is_running = True
        print(f"Starting stream for {self.symbols}...")
        
        try:
            while self.is_running:
                for symbol in self.symbols:
                    price = self.source.get_latest_price(symbol)
                    
                    # Notify all subscribers
                    for callback in self.callbacks:
                        callback(symbol, price)
                
                time.sleep(interval_seconds)
        except KeyboardInterrupt:
            self.stop()

    def stop(self):
        """
        Stops the stream loop.
        """
        self.is_running = False
        print("Stream stopped.")

# Example usage (Mentorship demonstration)
def my_trading_strategy_callback(symbol, price):
    print(f"[STRATEGY] New data arrived: {symbol} is now ${price}")

if __name__ == "__main__":
    stream = MarketStream(["AAPL", "GOOGL"])
    stream.subscribe(my_trading_strategy_callback)
    
    # We only run for 15 seconds for this demo
    print("Demo: Running stream for 15 seconds...")
    from threading import Thread
    thread = Thread(target=stream.start, kwargs={'interval_seconds': 2})
    thread.start()
    time.sleep(15)
    stream.stop()
    thread.join()
