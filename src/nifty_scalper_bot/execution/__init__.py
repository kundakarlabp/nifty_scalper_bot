"""Canonical execution package exports.

Only production runtime owners are part of the package-level public API.
Resolve them lazily so importing configuration or readiness helpers does not
load order and bracket managers before their configuration is initialized.
Compatibility aliases continue to reference the same canonical owners.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from nifty_scalper_bot.execution.adaptive_trailing import (
        AdaptiveTrailingController,
        HardenedAdaptiveTrailingController,
    )
    from nifty_scalper_bot.execution.bracket_manager import (
        BoundBracketManager,
        BracketManager,
    )
    from nifty_scalper_bot.execution.order_manager import (
        OrderManager,
        RuntimeOrderManager,
    )

    CanonicalBracketManager = BracketManager

_COMPAT_BRACKET_ALIASES = {
    "FillIntegrityBracketManager",
    "HardenedBracketManager",
    "LedgerBracketManager",
    "RuntimeBracketManager",
}


def __getattr__(name: str) -> Any:
    if name in {"AdaptiveTrailingController", "HardenedAdaptiveTrailingController"}:
        from nifty_scalper_bot.execution import adaptive_trailing

        return getattr(adaptive_trailing, name)
    if name in {"OrderManager", "RuntimeOrderManager"}:
        from nifty_scalper_bot.execution import order_manager

        return getattr(order_manager, name)
    if (
        name
        in {
            "BoundBracketManager",
            "BracketManager",
            "CanonicalBracketManager",
        }
        or name in _COMPAT_BRACKET_ALIASES
    ):
        from nifty_scalper_bot.execution import bracket_manager

        if name == "BoundBracketManager":
            return bracket_manager.BoundBracketManager
        return bracket_manager.BracketManager
    raise AttributeError(name)


__all__ = [
    "AdaptiveTrailingController",
    "BoundBracketManager",
    "BracketManager",
    "CanonicalBracketManager",
    "HardenedAdaptiveTrailingController",
    "OrderManager",
    "RuntimeOrderManager",
]
