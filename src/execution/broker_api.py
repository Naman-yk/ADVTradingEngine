"""
================================================================================
BROKER API — Competition Server Communication Layer
================================================================================

Architecture Position:
    This is the LOWEST layer of our 6-layer pipeline. It handles the raw HTTP
    communication with the Asset Alpha competition server.

    OrderExecutor  →  BrokerAPI  →  HTTP  →  Competition Server

Why This Is Separate From OrderExecutor:
    In real trading, you might switch brokers (Interactive Brokers → Alpaca → 
    Binance) without changing your strategy logic. By isolating the HTTP calls
    here, we can swap the entire API backend without touching OrderExecutor.

    This pattern is called the "Adapter Pattern" in software engineering.

Competition API Endpoints:
    GET  /api/price     → { open, high, low, close, volume, tick_number, phase }
    GET  /api/portfolio → { cash, shares, net_worth, pnl_pct }
    POST /api/buy       → { quantity } → returns updated portfolio
    POST /api/sell      → { quantity } → returns updated portfolio
    GET  /api/history   → [ ...all ticks so far... ]

See 'execution_mentorship.txt' for theory on execution in real markets.
"""

import os
import time
import requests
from typing import Dict, Any, Optional


class BrokerAPI:
    """
    HTTP wrapper for the Asset Alpha competition API.
    
    Features:
    - Reads API_URL and TEAM_API_KEY from environment variables
    - Automatic retry on transient failures (connection errors, timeouts)
    - Rate limit (HTTP 429) awareness with exponential backoff
    - Structured error handling (never crashes the agent)
    
    Usage:
        broker = BrokerAPI()
        tick = broker.get_price()
        port = broker.get_portfolio()
        result = broker.buy(50)
    """

    def __init__(
        self,
        api_url: Optional[str] = None,
        api_key: Optional[str] = None,
        max_retries: int = 3,
        timeout: int = 5,
    ):
        """
        Args:
            api_url:     Competition server URL (default: from env var API_URL)
            api_key:     Team API key (default: from env var TEAM_API_KEY)
            max_retries: Number of retries on transient failures
            timeout:     HTTP request timeout in seconds
        """
        self.api_url = api_url or os.getenv("API_URL", "http://SERVER_IP:8001")
        self.api_key = api_key or os.getenv("TEAM_API_KEY", "YOUR_KEY_HERE")
        self.headers = {"X-API-Key": self.api_key}
        self.max_retries = max_retries
        self.timeout = timeout

        #-the exact respo

        # ── Request Tracking ────────────────────────────────────────────
        self.request_count: int = 0
        self.error_count: int = 0
        self.last_error: str = ""

    # ══════════════════════════════════════════════════════════════════════
    # CORE HTTP METHOD (with retry logic)
    # ══════════════════════════════════════════════════════════════════════
    def _request(self, method: str, endpoint: str, json_body: dict = None) -> Optional[Dict[str, Any]]:
        """
        Makes an HTTP request with automatic retry on transient failures.

        Retry Strategy:
            Attempt 1 → immediate
            Attempt 2 → wait 1 second
            Attempt 3 → wait 2 seconds
            (exponential backoff)

        This prevents a single network hiccup from crashing a 3-hour session.
        """
        url = f"{self.api_url}{endpoint}"

        for attempt in range(1, self.max_retries + 1):
            try:
                self.request_count += 1

                if method == "GET":
                    resp = requests.get(url, headers=self.headers, timeout=self.timeout)
                elif method == "POST":
                    resp = requests.post(url, json=json_body, headers=self.headers, timeout=self.timeout)
                else:
                    return None

                # ── Handle HTTP errors ──────────────────────────────────
                if resp.status_code == 429:
                    # Rate limited — back off
                    wait = 2 ** attempt
                    self.last_error = f"HTTP 429 Rate Limit (waiting {wait}s)"
                    time.sleep(wait)
                    continue

                resp.raise_for_status()
                return resp.json()

            except requests.exceptions.ConnectionError:
                self.error_count += 1
                self.last_error = f"Connection error (attempt {attempt}/{self.max_retries})"
                if attempt < self.max_retries:
                    time.sleep(attempt)  # 1s, 2s backoff

            except requests.exceptions.Timeout:
                self.error_count += 1
                self.last_error = f"Timeout (attempt {attempt}/{self.max_retries})"
                if attempt < self.max_retries:
                    time.sleep(1)

            except requests.exceptions.HTTPError as e:
                self.error_count += 1
                self.last_error = f"HTTP {e.response.status_code}: {e}"
                return None  # Non-retryable HTTP error

            except Exception as e:
                self.error_count += 1
                self.last_error = f"Unexpected: {e}"
                return None

        # All retries exhausted
        return None

    # ══════════════════════════════════════════════════════════════════════
    # PUBLIC API METHODS
    # ══════════════════════════════════════════════════════════════════════
    def get_price(self) -> Optional[Dict[str, Any]]:
        """
        GET /api/price
        Returns: { open, high, low, close, volume, tick_number, phase, timestamp }
        Returns None if the request fails after all retries.
        """
        return self._request("GET", "/api/price")

    def get_portfolio(self) -> Optional[Dict[str, Any]]:
        """
        GET /api/portfolio
        Returns: { cash, shares, net_worth, pnl_pct, last_trade_tick }
        """
        return self._request("GET", "/api/portfolio")

    def buy(self, quantity: int) -> Optional[Dict[str, Any]]:
        """
        POST /api/buy  { "quantity": N }
        Buys N shares at current close price.
        """
        if quantity <= 0:
            return None
        return self._request("POST", "/api/buy", {"quantity": int(quantity)})

    def sell(self, quantity: int) -> Optional[Dict[str, Any]]:
        """
        POST /api/sell  { "quantity": N }
        Sells N shares at current close price.
        """
        if quantity <= 0:
            return None
        return self._request("POST", "/api/sell", {"quantity": int(quantity)})

    def get_history(self) -> Optional[list]:
        """
        GET /api/history
        Returns all price ticks broadcast so far. Used for indicator warm-up.
        """
        result = self._request("GET", "/api/history")
        return result if isinstance(result, list) else None

    # ══════════════════════════════════════════════════════════════════════
    # DIAGNOSTICS
    # ══════════════════════════════════════════════════════════════════════
    def get_stats(self) -> Dict[str, Any]:
        """Returns API communication statistics for debugging."""
        return {
            "requests": self.request_count,
            "errors": self.error_count,
            "error_rate": f"{self.error_count / max(self.request_count, 1):.1%}",
            "last_error": self.last_error,
        }
