"""Regression coverage for fresh-but-directionless LIVE market context.

These checks never enable order placement or substitute an option-derived bias.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from nifty_scalper_bot.strategies.runner import StrategyRunner


def _context(**values: object) -> dict[str, object]:
    return {"timestamp": 995.0, **values}


def _runner_with_context(monkeypatch, *, spot: dict, futures: dict) -> StrategyRunner:
    runner = StrategyRunner.__new__(StrategyRunner)
    runner._strategy_manager = SimpleNamespace(
        _latest_context_snapshots={
            "spot_context": spot,
            "futures_context": futures,
        },
        _live_context_max_age_seconds=lambda: 60.0,
    )
    monkeypatch.setattr("nifty_scalper_bot.strategies.runner.time.time", lambda: 1000.0)
    return runner


def test_fresh_underlying_quotes_without_direction_do_not_authorize_a_side(
    monkeypatch,
) -> None:
    runner = _runner_with_context(
        monkeypatch,
        spot=_context(role="spot_context", direction_context_reasons=["neutral"]),
        futures=_context(
            role="futures_context", direction_context_reasons=["range_unresolved"]
        ),
    )

    result = runner._underlying_context_from_strategy_manager()

    assert result["spot_fresh"] is True
    assert result["futures_fresh"] is True
    assert result["context_fresh"] is True
    assert result["direction_bias"] is None
    assert result["underlying_direction_bias"] is None
    assert result["underlying_direction_confidence"] is None
    assert "direction_context_conflict" not in result


def test_fresh_opposing_spot_futures_direction_does_not_choose_spot(
    monkeypatch,
) -> None:
    runner = _runner_with_context(
        monkeypatch,
        spot=_context(role="spot_context", underlying_direction_bias="CE"),
        futures=_context(role="futures_context", underlying_direction_bias="PE"),
    )

    result = runner._underlying_context_from_strategy_manager()

    assert result["direction_context_conflict"] is True
    assert result["direction_bias"] is None
    assert result["underlying_direction_bias"] is None


def test_one_valid_underlying_source_can_still_supply_direction(
    monkeypatch,
) -> None:
    runner = _runner_with_context(
        monkeypatch,
        spot=_context(role="spot_context", underlying_direction_bias="CE"),
        futures=_context(role="futures_context"),
    )

    result = runner._underlying_context_from_strategy_manager()

    assert result["direction_bias"] == "CE"
    assert result["underlying_direction_bias"] == "CE"
    assert result["direction_context_source"] == "spot_context"


def test_agreement_uses_futures_confidence_and_age(monkeypatch) -> None:
    runner = _runner_with_context(
        monkeypatch,
        spot=_context(
            role="spot_context",
            direction_bias="CE",
            underlying_direction_confidence=0.95,
        ),
        futures=_context(
            role="futures_context",
            direction_bias="CE",
            timestamp=999.0,
            underlying_direction_confidence=0.81,
        ),
    )
    result = runner._underlying_context_from_strategy_manager()
    assert result["direction_bias"] == "CE"
    assert result["direction_context_source"] == "futures_context"
    assert result["underlying_direction_confidence"] == 0.81
    assert result["context_age_seconds"] == 1.0
    assert result["direction_resolution_reason"] == "spot_futures_agree"


def test_pending_reversal_does_not_authorize_old_agreed_direction(monkeypatch) -> None:
    runner = _runner_with_context(
        monkeypatch,
        spot=_context(role="spot_context", direction_bias="CE"),
        futures=_context(
            role="futures_context",
            direction_bias="CE",
            direction_reversal_candidate="PE",
        ),
    )
    result = runner._underlying_context_from_strategy_manager()
    assert result["underlying_direction_bias"] is None
    assert result["direction_transition"] is True
    assert result["direction_resolution_reason"] == "underlying_reversal_pending"


def test_future_market_clock_rejects_recent_processing_time(monkeypatch) -> None:
    runner = _runner_with_context(
        monkeypatch,
        spot=_context(timestamp=1001.0, underlying_direction_bias="CE"),
        futures=_context(
            context_market_time_valid=False, underlying_direction_bias="PE"
        ),
    )
    result = runner._underlying_context_from_strategy_manager()
    assert result["spot_fresh"] is False
    assert result["futures_fresh"] is False
    assert result["underlying_direction_bias"] is None


def test_stale_or_rolled_future_cannot_supply_context_metrics(monkeypatch) -> None:
    runner = _runner_with_context(
        monkeypatch,
        spot=_context(timestamp=900.0, ltp=25000.0, vwap=24990.0),
        futures=_context(
            symbol="NFO:NIFTY26NOVFUT",
            ltp=25020.0,
            vwap=25010.0,
            vwap_source="active_future_quote_vwap",
            underlying_direction_bias="CE",
        ),
    )
    runner._active_futures_symbol = "NFO:NIFTY26DECFUT"

    result = runner._underlying_context_from_strategy_manager()

    assert result["spot_fresh"] is False
    assert result["futures_fresh"] is False
    assert result["spot_context"] == {}
    assert result["futures_context"] == {}
    assert result["spot_vwap"] is None
    assert result["futures_vwap"] is None
    assert result["direction_bias"] is None


def test_direction_diagnostics_never_use_option_vwap_or_volume() -> None:
    runner = StrategyRunner.__new__(StrategyRunner)
    _, details = runner._direction_context_missing_reason(
        {"vwap": 200.0, "vwap_slope": 0.5, "volume_ratio": 2.0}
    )
    assert details["spot_vwap"] is None
    assert details["futures_vwap_slope"] is None
    assert details["futures_volume_ratio"] is None
    assert details["spot_fresh"] is False
    assert details["fut_fresh"] is False


def test_direction_skip_log_carries_underlying_provenance_and_still_rejects() -> None:
    source = Path("src/nifty_scalper_bot/strategies/runner.py").read_text(
        encoding="utf-8"
    )
    start = source.index('f"direction_context_blocked:{symbol}:{direction_reason}"')
    end = source.index("self._emit_runner_eval_decision(", start)
    diagnostic = source[start:end]
    for marker in (
        "spot_bias=%s",
        "fut_bias=%s",
        "spot_direction_reasons=%s",
        "fut_direction_reasons=%s",
        '"spot_bias": spot_bias',
        '"fut_bias": futures_bias',
        '"spot_direction_reasons": (',
        '"fut_direction_reasons": (',
        "level=logging.WARNING",
    ):
        assert marker in diagnostic
    decision = source[end : end + 550]
    assert "allowed=False" in decision
    assert "return" in decision
