"""P0 regressions: live risk-breaker flatten and elite capital-fraction sizing."""

from __future__ import annotations

import inspect

from nifty_scalper_bot.core.app import (
    configured_elite_capital_fraction,
    initialize_components,
    risk_breaker_emergency_flatten,
)

SYMBOL = "NFO:NIFTY26NOV25700CE"


class _EmergencyManager:
    def __init__(self, result: object) -> None:
        self.result = result
        self.calls: list[str] = []
        self.place_order_calls: list[dict[str, object]] = []

    def emergency_stop(self, reason: str = "telegram_emergency") -> object:
        self.calls.append(reason)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result

    def place_order(self, **kwargs: object) -> str:
        self.place_order_calls.append(dict(kwargs))
        return "should-not-place"


def test_risk_breaker_flatten_uses_emergency_stop_reduce_path() -> None:
    manager = _EmergencyManager(
        {
            "kill_switch": True,
            "reason": "daily_loss_limit",
            "cancel": {"cancelled": ["stop-1"], "failed": []},
            "flatten": {
                "cancel": {"cancelled": ["stop-1"], "failed": []},
                "submitted": [
                    {
                        "symbol": SYMBOL,
                        "qty": 65,
                        "side": "SELL",
                        "order_id": "flat-1",
                    }
                ],
                "failed": [],
            },
        }
    )

    outcome = risk_breaker_emergency_flatten(manager, "daily_loss_limit")

    assert manager.calls == ["daily_loss_limit"]
    assert manager.place_order_calls == []
    assert outcome["ok"] is True
    assert outcome["flattened"] == [SYMBOL]
    assert outcome["cancelled"] == ["stop-1"]
    assert outcome["failed"] == []


def test_risk_breaker_flatten_does_not_report_failed_or_none_as_flattened() -> None:
    manager = _EmergencyManager(
        {
            "kill_switch": True,
            "reason": "daily_loss_limit",
            "cancel": {"cancelled": ["stop-1"], "failed": []},
            "flatten": {
                "cancel": {"cancelled": ["stop-1"], "failed": []},
                "submitted": [],
                "failed": [
                    {
                        "symbol": SYMBOL,
                        "qty": 65,
                        "error": "missing_order_id",
                    }
                ],
            },
        }
    )

    outcome = risk_breaker_emergency_flatten(manager, "daily_loss_limit")

    assert outcome["ok"] is False
    assert outcome["flattened"] == []
    assert outcome["failed"]


def test_risk_breaker_flatten_fails_closed_when_emergency_stop_returns_none() -> None:
    manager = _EmergencyManager(None)

    outcome = risk_breaker_emergency_flatten(manager, "daily_loss_limit")

    assert outcome["ok"] is False
    assert outcome["flattened"] == []
    assert outcome["failed"]


def test_risk_breaker_flatten_fails_closed_when_emergency_stop_raises() -> None:
    manager = _EmergencyManager(RuntimeError("broker_readback_unavailable"))

    outcome = risk_breaker_emergency_flatten(manager, "daily_loss_limit")

    assert outcome["ok"] is False
    assert outcome["flattened"] == []
    assert outcome["failed"]


def test_risk_breaker_flatten_fails_closed_when_cancel_unconfirmed() -> None:
    manager = _EmergencyManager(
        {
            "kill_switch": True,
            "reason": "daily_loss_limit",
            "cancel": {"cancelled": [], "failed": ["stop-1"]},
            "flatten": {
                "cancel": {"cancelled": [], "failed": ["stop-1"]},
                "submitted": [],
                "failed": [{"symbol": SYMBOL, "reason": "cancel_unconfirmed"}],
            },
        }
    )

    outcome = risk_breaker_emergency_flatten(manager, "daily_loss_limit")

    assert outcome["ok"] is False
    assert outcome["flattened"] == []
    assert "stop-1" in outcome["cancel_failed"]


def test_elite_capital_fraction_honors_configured_pct() -> None:
    assert configured_elite_capital_fraction(1.5) == 0.015
    assert configured_elite_capital_fraction(2.0) == 0.02
    assert configured_elite_capital_fraction(15.0) == 0.15
    assert configured_elite_capital_fraction(0.0) == 0.01


def test_initialize_components_source_drops_silent_boost_and_raw_flatten() -> None:
    source = inspect.getsource(initialize_components)
    assert "FORCE-BOOSTING Position Size" not in source
    assert "elite_fraction_boosted" not in source
    assert "raw_pct = 15.0" not in source
    assert "risk_breaker_emergency_flatten" in source
    flatten_idx = source.find("def _flatten_positions")
    handler_idx = source.find("def _handle_risk_breaker")
    assert handler_idx != -1
    handler_src = source[handler_idx:]
    assert "place_order(" not in handler_src.split("risk_manager.alert_callback")[0]
    if flatten_idx != -1:
        flatten_src = source[flatten_idx:handler_idx]
        assert "place_order(" not in flatten_src
        assert 'intent="REDUCE"' not in flatten_src or "emergency_stop" in flatten_src


def test_risk_breaker_handler_source_flattens_before_disabling_live() -> None:
    source = inspect.getsource(initialize_components)
    handler_idx = source.find("def _handle_risk_breaker")
    callback_idx = source.find("risk_manager.alert_callback = _handle_risk_breaker")
    handler_src = source[handler_idx:callback_idx]
    flatten_at = handler_src.find("risk_breaker_emergency_flatten")
    disable_at = handler_src.find("set_live_enabled(False)")
    assert flatten_at != -1
    assert disable_at != -1
    assert flatten_at < disable_at
