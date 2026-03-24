"""
================================================================================
LIVE FEED — Competition API Data Access Layer
================================================================================

Architecture Position:
    This is the DATA LAYER of our pipeline. It sits at the very top:
    
    LiveFeed (fetch + history) → FeaturePipeline → Predictor → Strategy → Risk → Execution

What This Module Does:
    - Fetches live price ticks from the competition API
    - Fetches current portfolio state
    - Manages a rolling history buffer (deduplicates ticks)
    - Provides clean, structured data to the FeaturePipeline

What This Module Does NOT Do:
    - No trading logic (that's the Strategy layer)
    - No risk checks (that's the Risk layer)
    - No API writes (that's the Execution layer via BrokerAPI)

Why This Is Separate From BrokerAPI:
    BrokerAPI is a generic HTTP wrapper (it could talk to any REST API).
    LiveFeed is domain-specific: it understands ticks, history buffers,
    and warm-up periods. It uses BrokerAPI internally for the HTTP calls.

See 'data_loader_mentorship.txt' for theory on data ingestion.
"""

from typing import Dict, Any, Optional, List

from src.execution.broker_api import BrokerAPI


class LiveFeed:
    """
    Competition API data access layer.
    
    Responsibilities:
    1. Fetch latest price tick (OHLCV + metadata)
    2. Fetch current portfolio state
    3. Maintain a rolling history buffer
    4. Deduplicate ticks (only add new tick_numbers)
    5. Provide warm-up by fetching /api/history on startup
    """

    def __init__(self, broker: BrokerAPI, max_history: int = 150):
        """
        Args:
            broker:       BrokerAPI instance for HTTP communication
            max_history:  Maximum ticks to keep in rolling buffer
        """
        self.broker = broker
        self.max_history = max_history

        # ── Rolling History Buffer ─────────────────────────────────────────
        self.history: List[Dict[str, Any]] = []
        self.last_tick_number: int = -1
        self.is_warmed_up: bool = False

    # ══════════════════════════════════════════════════════════════════════
    # WARM-UP — Pre-fill history from /api/history
    # ══════════════════════════════════════════════════════════════════════
    def warm_up(self) -> int:
        """
        Fetches all historical ticks to seed the rolling buffer.
        This allows indicators (SMA-30, RSI-14) to produce values 
        immediately instead of waiting 5+ minutes.
        
        Returns:
            Number of ticks loaded (0 if warm-up failed)
        """
        data = self.broker.get_history()
        if data and isinstance(data, list) and len(data) > 0:
            self.history = data
            self.last_tick_number = data[-1].get("tick_number", -1)
            self.is_warmed_up = True
            return len(data)
        return 0

    # ══════════════════════════════════════════════════════════════════════
    # TICK FETCHING
    # ══════════════════════════════════════════════════════════════════════
    def get_latest_tick(self) -> Optional[Dict[str, Any]]:
        """
        Fetches the latest price tick from the competition API.
        Returns None if the request fails.
        """
        return self.broker.get_price()

    def get_portfolio(self) -> Optional[Dict[str, Any]]:
        """
        Fetches the current portfolio state from the competition API.
        Returns None if the request fails.
        """
        return self.broker.get_portfolio()

    # ══════════════════════════════════════════════════════════════════════
    # HISTORY MANAGEMENT
    # ══════════════════════════════════════════════════════════════════════
    def update_history(self, tick: Dict[str, Any]) -> bool:
        """
        Adds a new tick to the rolling history buffer if it's new.
        
        Deduplication Logic:
            Only appends if tick_number != last_tick_number.
            This prevents duplicate entries when the API returns
            the same tick on consecutive polls.
        
        Returns:
            True if the tick was new and added, False if duplicate.
        """
        tick_num = tick.get("tick_number", -1)

        if tick_num == self.last_tick_number:
            return False  # Duplicate tick

        self.history.append(tick)
        self.last_tick_number = tick_num

        # Trim to max_history (keep recent 100 when buffer exceeds 150)
        if len(self.history) > self.max_history:
            self.history = self.history[-100:]

        return True

    def get_history(self) -> List[Dict[str, Any]]:
        """Returns the current rolling history buffer."""
        return self.history

    def is_ready(self, min_ticks: int = 35) -> bool:
        """
        Checks if enough ticks have accumulated for indicators.
        SMA-30 needs 30 ticks, RSI-14 needs 14, and dropna() 
        eliminates ~5 more rows → 35 ticks minimum.
        """
        return len(self.history) >= min_ticks

    def get_tick_count(self) -> int:
        """Returns the number of ticks in the history buffer."""
        return len(self.history)
