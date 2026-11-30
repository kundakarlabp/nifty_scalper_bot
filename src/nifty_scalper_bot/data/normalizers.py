"""Normalize completed OHLCV rows for runner history and indicators.

Accept finite, nonnegative completed-minute volume without arbitrary option
ceilings; MDM owns exchange cumulative-to-interval conversion and its trust
checks. Invalid numeric data remains non-executable or zero volume, never a
fabricated positive trade. Reject explicitly synthetic or unfinished rows
before their provenance can be erased by normalization.
"""

from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any, Mapping


def is_observed_completed_row(row: Mapping[str, Any]) -> bool:
    """Reject explicit non-observed or unfinished history; allow broker OHLCV."""
    return (
        row.get("is_complete") is not False
        and not row.get("is_provisional")
        and not row.get("provisional")
        and not row.get("synthetic")
    )


def normalize_history_row(symbol: str, row: Any, source: str = "historical") -> dict[str, Any] | None:
    """Normalize one OHLCV row. Args: symbol,row,source. Returns: canonical bar/None. Raises: none."""
    try:
        if isinstance(row, Mapping):
            if not is_observed_completed_row(row):
                return None
            ts = row.get("timestamp") or row.get("date") or row.get("time")
            open_ = row.get("open")
            high = row.get("high")
            low = row.get("low")
            close = row.get("close")
            volume = row.get("volume", 0)
            oi = row.get("oi", row.get("open_interest"))
        elif isinstance(row, (list, tuple)) and len(row) >= 5:
            ts, open_, high, low, close = row[:5]
            volume = row[5] if len(row) > 5 else 0
            oi = row[6] if len(row) > 6 else None
        else:
            return None
        if ts is None:
            return None
        if isinstance(ts, str):
            ts = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        elif not isinstance(ts, datetime):
            ts = datetime.fromtimestamp(float(ts), tz=timezone.utc)
        ts = ts.replace(tzinfo=timezone.utc) if ts.tzinfo is None else ts.astimezone(timezone.utc)
        o, h, l, c = float(open_), float(high), float(low), float(close)
        if not all(math.isfinite(value) and value > 0 for value in (o, h, l, c)):
            return None
        # The MDM/CandleEngine owns volume provenance and interval deltas.
        # A fixed option-minute cap discards legitimate high-volume bars
        # (notably expiry sessions) and breaks runner/indicator parity.
        try:
            volume_value = max(int(float(volume or 0)), 0)
        except (TypeError, ValueError, OverflowError):
            volume_value = 0
        bar = {
            "symbol": str(symbol),
            "timestamp": ts,
            "open": o,
            "high": h,
            "low": l,
            "close": c,
            "volume": volume_value,
            "source": source,
        }
        if oi is not None:
            try:
                oi_value = float(oi)
                if math.isfinite(oi_value) and oi_value >= 0 and oi_value.is_integer():
                    bar["oi"] = int(oi_value)
            except (TypeError, ValueError, OverflowError):
                pass
        return bar
    except Exception:
        return None
