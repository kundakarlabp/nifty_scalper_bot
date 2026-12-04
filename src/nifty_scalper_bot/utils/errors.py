"""Typed failure hierarchy for the NIFTY scalper.

Responsibilities: Broker placement distinguishes an explicit rejection from an unknown outcome
so order owners can keep the reconciliation hold without re-sending requests.
These exceptions classify failures only; they do not perform recovery.
"""

from __future__ import annotations


class BotError(Exception):
    """Base exception for all bot related errors."""


class ConfigurationError(BotError):
    """Raised when configuration is invalid or incomplete."""


class RateLimitError(BotError):
    """Raised when rate limit thresholds are exceeded."""


class BrokerError(BotError):
    """Raised when broker integrations fail."""


class BrokerAuthenticationError(BrokerError):
    """Terminal broker authentication or session failure."""


class BrokerBalanceUnavailableError(BrokerError):
    """Broker account balance could not be obtained safely."""


class OrderPlacementError(BrokerError):
    """Raised when order placement fails after retries or validation."""


class OrderSubmissionUncertain(OrderPlacementError):
    """The order may have reached the broker; do not submit it again."""


class OrderSubmissionRejected(OrderPlacementError):
    """A structured broker response explicitly declined the placement."""


class DataStaleError(BotError):
    """Raised when market data is considered stale."""


class WebSocketError(BotError):
    """Raised when websocket connectivity fails."""


__all__ = [
    "BotError",
    "ConfigurationError",
    "RateLimitError",
    "BrokerError",
    "BrokerAuthenticationError",
    "BrokerBalanceUnavailableError",
    "OrderPlacementError",
    "OrderSubmissionRejected",
    "OrderSubmissionUncertain",
    "DataStaleError",
    "WebSocketError",
]
