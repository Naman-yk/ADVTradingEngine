import pandas as pd
import os

INPUT_FILE = "BTCUSD_2026-01.csv"
OUTPUT_FILE = "asset_alpha_training.csv"

if not os.path.exists(INPUT_FILE):
    print(f"❌ Error: {INPUT_FILE} not found.")
    exit(1)

print(f"Aggregating {INPUT_FILE} into 1-minute bars...")

# Speed up with chunking or reading specific columns
# product_symbol,price,size,timestamp,buyer_role
# We only need price, size, timestamp
cols = ['price', 'size', 'timestamp']

# Read data
df = pd.read_csv(INPUT_FILE, usecols=cols)

# Convert timestamp
print("Converting timestamps...")
df['timestamp'] = pd.to_datetime(df['timestamp'], format='ISO8601')
df.set_index('timestamp', inplace=True)

print("Resampling to 1-minute bars...")
# Resample to 1 minute
ohlcv = df['price'].resample('1min').ohlc()
ohlcv['volume'] = df['size'].resample('1min').sum()

# drop NaNs if any (e.g. gaps in data)
ohlcv.dropna(inplace=True)

# Rename to match expected format (Capitalized Close/Open etc for notebook or lowercase for my pipeline)
# Let's keep them capitalized for the notebook but I can handle them in the backtest.
ohlcv.reset_index(inplace=True)
ohlcv.rename(columns={
    'open': 'Open',
    'high': 'High',
    'low': 'Low',
    'close': 'Close',
    'volume': 'Volume',
    'timestamp': 'Date'
}, inplace=True)

ohlcv.to_csv(OUTPUT_FILE, index=False)

print(f"✅ Created {OUTPUT_FILE} with {len(ohlcv)} rows.")
print(f"Price range: ${ohlcv['Close'].min():,.2f} - ${ohlcv['Close'].max():,.2f}")
