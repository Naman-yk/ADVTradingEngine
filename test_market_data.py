import sys
import os

# Add src to path so we can import our modules
sys.path.append(os.path.join(os.getcwd(), 'src'))

from src.market_data.yfinance_source import YFinanceSource

def main():
    print("=== Market Data Layer Verification ===")
    
    # Initialize Source
    source = YFinanceSource()
    symbol = "AAPL"
    
    print(f"Fetching historical data for {symbol}...")
    df = source.get_data(symbol, start_date="2024-01-01", end_date="2024-03-01")
    
    if not df.empty:
        print("Success! Data fetched successfully.")
        print("\nFirst 5 rows of normalized data:")
        print(df.head())
        
        print(f"\nLast price for {symbol}:")
        price = source.get_latest_price(symbol)
        print(f"${price}")
    else:
        print("Failed to fetch data. Check your internet connection or ticker symbol.")

if __name__ == "__main__":
    main()
