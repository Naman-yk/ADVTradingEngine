import requests, time, os, sys
import numpy as np

API_URL = "http://10.0.1.5:8001"  # Or use "https://algotrading.sanyamchhabra.in"
API_KEY = "ak_8a2de3140d4b0b1b82cd8b1015744cdd"
headers = {"X-API-Key": API_KEY}

print("=" * 60)
print("  📡 LIVE AGENT MONITOR")
print("  Watching portfolio and price without interfering.")
print("  Press Ctrl+C to exit monitor (Agent stays running!).")
print("=" * 60)

last_shares = None
last_nw = None

try:
    while True:
        try:
            port = requests.get(f"{API_URL}/api/portfolio", headers=headers, timeout=5).json()
            price = requests.get(f"{API_URL}/api/price", headers=headers, timeout=5).json()
            
            shares = port.get("shares", 0)
            nw = port.get("net_worth", 0)
            pnl = port.get("pnl_pct", 0)
            current_price = price.get("close", 0)
            tick = price.get("tick_number", 0)
            phase = price.get("phase", "?")
            
            exposure = (shares * current_price / nw * 100) if nw > 0 else 0
            
            # Detect changes made by the background agent
            action = "🛡️ HOLD "
            if last_shares is not None:
                if shares > last_shares:
                    action = f"✅ BOUGHT {shares - last_shares} "
                elif shares < last_shares:
                    action = f"🚨 SOLD {last_shares - shares} "
            
            # Print status
            color = "\033[92m" if pnl > 0 else ("\033[91m" if pnl < 0 else "\033[0m")
            reset = "\033[0m"
            
            sys.stdout.write(f"\r[{tick:>4d}] {action} | "
                             f"Shares: {shares:<4d} (Exp: {exposure:2.0f}%) | "
                             f"Price: ${current_price:.4f} | "
                             f"NW: ${nw:,.0f} | "
                             f"PnL: {color}{pnl:+.2f}%{reset}   ")
            sys.stdout.flush()
            
            last_shares = shares
            last_nw = nw
            
        except requests.exceptions.RequestException:
            sys.stdout.write(f"\r[API] ⚠️ Connection slow/dropped. Retrying...       ")
            sys.stdout.flush()
        except Exception as e:
            pass
            
        time.sleep(10)
        
except KeyboardInterrupt:
    print("\n\nMonitor stopped. Your background agent IS STILL RUNNING safely! ✅")
