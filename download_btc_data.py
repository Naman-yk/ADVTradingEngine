import yfinance as yf
import pandas as pd
import os

# 📌 Define the ticker and date range
ticker = "BTC-USD"
start_date = "2014-01-01"
end_date = "2026-12-31"

print(f"Downloading {ticker} data from {start_date} to {end_date}...")

try:
    # 📥 Download historical data
    # Note: interval="1d" is default
    btc = yf.download(ticker, start=start_date, end=end_date, interval="1d")

    if btc.empty:
        print("❌ Error: Downloaded dataframe is empty. Check internet connection or ticker.")
    else:
        # Flatten MultiIndex columns if necessary (yfinance v0.2.40+ often returns MultiIndex)
        if isinstance(btc.columns, pd.MultiIndex):
            btc.columns = btc.columns.get_level_values(0)

        # 🧾 Show top 5 rows
        print("\nFirst 5 rows:")
        print(btc.head())

        # 💾 Save to CSV
        output_file = "BTC_USD_historical_2014_2026.csv"
        btc.to_csv(output_file)
        print(f"\n✅ Download complete! CSV saved as {output_file}")
        print(f"Total rows: {len(btc)}")
except Exception as e:
    print(f"❌ An error occurred during download: {e}")
