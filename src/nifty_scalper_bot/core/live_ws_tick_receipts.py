"""Purpose: Verify the canonical MDM live WebSocket receipt owner.

Responsibilities: Publish the legacy runtime installation proof only when
native current-generation receipt accounting is available.
Safety: Never wrap tick or snapshot methods or renew stale ingress timestamps.
"""

from __future__ import annotations


def apply_patch() -> bool:
    """Publish the legacy installation proof only for the native owner."""
    from nifty_scalper_bot.data.market_data_manager import MarketDataManager

    if not getattr(MarketDataManager, "_native_live_ws_receipt_owner", False):
        return False
    setattr(MarketDataManager, "_live_ws_tick_receipt_patch_installed", True)
    return True


__all__ = ["apply_patch"]
