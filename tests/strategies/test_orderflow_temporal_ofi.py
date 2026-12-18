from unittest.mock import Mock

import pytest

import nifty_scalper_bot.strategies.elite_strategies.order_flow as order_flow_module
from nifty_scalper_bot.strategies.elite_strategies.order_flow import (
    OrderFlowStrategy,
    OrderFlowStrategyConfig,
)

SYMBOL = "NFO:NIFTY26SEP25000CE"


def _strategy() -> OrderFlowStrategy:
    return OrderFlowStrategy(
        OrderFlowStrategyConfig(enabled=True, quantity=1),
        indicator_engine=None,
    )


def _indicators(
    *,
    buy: float,
    sell: float,
    ofi_value: float,
    supports: bool,
) -> dict[str, object]:
    return {
        "bid": 100.0,
        "ask": 100.5,
        "spread_pct": 0.50,
        "depth": {
            "buy": [{"quantity": buy}],
            "sell": [{"quantity": sell}],
        },
        "tick_direction": "UP",
        "direction_bias": "CE",
        "atr": 2.0,
        "data_age_seconds": 0.2,
        "context_age_seconds": 0.2,
        "quote_update_version": 3,
        "ofi_ready": True,
        "ofi_event": ofi_value,
        "ofi_1s": ofi_value,
        "ofi_3s": ofi_value,
        "ofi_1s_normalized": ofi_value,
        "ofi_3s_normalized": ofi_value,
        "ofi_update_count_1s": 2,
        "ofi_update_count_3s": 3,
        "ofi_3s_span_seconds": 2.0,
        "ofi_3s_complete": True,
        "ofi_source": "runner_datahub_tick_updates",
        "queue_imbalance_top": (buy - sell) / max(buy + sell, 1.0),
        "_expected_support": supports,
    }


def test_orderflow_consumes_upstream_ofi_instead_of_tick_bonus() -> None:
    strategy = _strategy()
    indicators = _indicators(
        buy=160.0,
        sell=100.0,
        ofi_value=0.50,
        supports=True,
    )
    indicators.pop("_expected_support")

    signal = strategy._evaluate_signal(SYMBOL, indicators, current_price=100.25)

    assert signal is not None
    assert signal.metadata["flow_confirmation_source"] == "temporal_ofi"
    assert signal.metadata["ofi_supports_side"] is True
    assert signal.metadata["flow_supports_side"] is True
    assert "temporal_ofi_alignment" in signal.metadata["setup_reasons"]
    assert "tick_direction_alignment" not in signal.metadata["setup_reasons"]
    assert not hasattr(strategy, "_ofi_state")


def test_strong_temporal_ofi_can_confirm_with_neutral_depth() -> None:
    strategy = _strategy()
    indicators = _indicators(
        buy=105.0,
        sell=100.0,
        ofi_value=0.50,
        supports=True,
    )
    indicators.pop("_expected_support")

    signal = strategy._evaluate_signal(SYMBOL, indicators, current_price=100.25)

    assert signal is not None
    assert signal.metadata["depth_supports_side"] is False
    assert signal.metadata["ofi_supports_side"] is True
    assert signal.metadata["effective_context_alignment"] is True
    assert signal.metadata["effective_context_conflict"] is False
    assert signal.metadata["context_alignment_source"] == "temporal_ofi"


def test_strong_adverse_depth_blocks_supportive_temporal_ofi() -> None:
    strategy = _strategy()
    indicators = _indicators(
        buy=100.0,
        sell=400.0,
        ofi_value=0.50,
        supports=True,
    )
    indicators.pop("_expected_support")

    signal = strategy._evaluate_signal(SYMBOL, indicators, current_price=100.25)

    assert signal is not None
    assert signal.metadata["ofi_supports_side"] is True
    assert signal.metadata["strong_depth_conflicts_side"] is True
    assert signal.metadata["effective_context_alignment"] is False
    assert signal.metadata["effective_context_conflict"] is True


def test_orderflow_context_log_exposes_microstructure_diagnostics(
    monkeypatch,
) -> None:
    logger = Mock()
    monkeypatch.setattr(order_flow_module, "LOGGER", logger)
    strategy = _strategy()
    indicators = _indicators(
        buy=105.0,
        sell=100.0,
        ofi_value=0.50,
        supports=True,
    )
    indicators.pop("_expected_support")

    signal = strategy._evaluate_signal(SYMBOL, indicators, current_price=100.25)

    assert signal is not None
    calls = [
        call
        for call in logger.info.call_args_list
        if call.kwargs.get("extra", {}).get("event") == "ORDERFLOW_CONTEXT_EVIDENCE"
    ]
    assert len(calls) == 1
    extra = calls[0].kwargs["extra"]
    assert extra["context_alignment_source"] == "temporal_ofi"
    assert extra["ofi_ready"] is True
    assert extra["ofi_1s_normalized"] == 0.50
    assert extra["ofi_update_count_1s"] == 2
    assert extra["ofi_3s_normalized"] == 0.50
    assert extra["ofi_update_count_3s"] == 3
    assert extra["ofi_3s_span_seconds"] == 2.0
    assert extra["ofi_sustained_confirmation"] is True
    assert extra["context_alignment_block_reason"] is None
    assert extra["ofi_unavailable_reason"] is None
    assert extra["depth_imbalance"] == signal.metadata["depth_imbalance"]
    assert extra["strong_depth_conflicts_side"] is False


def test_live_short_ofi_cannot_authorize_vwap_or_orb_entry_context(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    strategy = _strategy()
    indicators = _indicators(buy=300.0, sell=100.0, ofi_value=3.14, supports=True)
    indicators.pop("_expected_support")
    # Two book events can flip the one-second imbalance instantly.
    indicators["ofi_update_count_3s"] = 2
    indicators["ofi_3s_span_seconds"] = 0.15

    signal = strategy._evaluate_signal(SYMBOL, indicators, current_price=100.25)

    assert signal is not None
    assert signal.metadata["ofi_supports_side"] is True
    assert signal.metadata["ofi_sustained_confirmation"] is False
    assert signal.metadata["effective_context_alignment"] is False
    assert (
        signal.metadata["context_alignment_block_reason"]
        == "ofi_3s_insufficient_coverage"
    )
    assert signal.metadata["context_alignment_source"] is None
    assert signal.metadata["effective_context_conflict"] is False


def test_live_opposing_three_second_flow_cannot_confirm_positive_one_second(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    strategy = _strategy()
    indicators = _indicators(buy=300.0, sell=100.0, ofi_value=0.50, supports=True)
    indicators.pop("_expected_support")
    indicators["ofi_3s_normalized"] = -0.40

    signal = strategy._evaluate_signal(SYMBOL, indicators, current_price=100.25)

    assert signal is not None
    assert signal.metadata["ofi_sustained_confirmation"] is False
    assert signal.metadata["effective_context_alignment"] is False
    assert signal.metadata["ofi_3s_conflicts_side"] is True
    assert signal.metadata["effective_context_conflict"] is True
    assert signal.metadata["context_alignment_block_reason"] == "adverse_microstructure"


@pytest.mark.parametrize("side", ["CE", "PE"])
@pytest.mark.parametrize("short_ready", [False, True])
def test_verified_adverse_long_window_vetoes_neutral_short_and_depth(
    monkeypatch, side, short_ready
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    clock = [100.0]
    monkeypatch.setattr(order_flow_module.time, "monotonic", lambda: clock[0])
    strategy = _strategy()
    indicators = _indicators(buy=400.0, sell=100.0, ofi_value=0.0, supports=True)
    indicators.update(
        direction_bias=side,
        ofi_ready=short_ready,
        ofi_update_count_1s=2 if short_ready else 1,
        ofi_3s_normalized=-0.5,
    )
    symbol = SYMBOL.replace("CE", side)
    for timestamp, version in ((100.0, 3), (101.2, 4)):
        clock[0] = timestamp
        indicators["quote_update_version"] = version
        signal = strategy._evaluate_signal(symbol, indicators, 100.25)
        assert signal is not None
        assert signal.metadata["ofi_3s_verified"] is True
        assert signal.metadata["ofi_3s_conflicts_side"] is True
        assert signal.metadata["effective_context_conflict"] is True
        assert signal.metadata["effective_context_alignment"] is False
        assert signal.metadata["context_alignment_source"] is None
        assert (
            signal.metadata["context_alignment_block_reason"]
            == "adverse_microstructure"
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"ofi_3s_complete": False},
        {"ofi_update_count_3s": 2},
        {"ofi_3s_span_seconds": 1.0},
    ],
)
def test_incomplete_long_window_is_not_verified_adverse_or_support(
    monkeypatch, changes
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    indicators = _indicators(buy=400.0, sell=100.0, ofi_value=0.5, supports=True)
    indicators["ofi_3s_normalized"] = -0.5
    indicators.update(changes)
    signal = _strategy()._evaluate_signal(SYMBOL, indicators, 100.25)
    assert signal is not None
    assert signal.metadata["ofi_3s_verified"] is False
    assert signal.metadata["ofi_3s_conflicts_side"] is False
    assert signal.metadata["effective_context_alignment"] is False
    assert (
        signal.metadata["context_alignment_block_reason"]
        == "ofi_3s_insufficient_coverage"
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"ofi_1s_normalized": float("inf")},
        {"ofi_1s_normalized": float("nan")},
        {"ofi_1s_complete": False},
        {"ofi_3s_normalized": float("inf")},
        {"ofi_3s_normalized": None},
    ],
)
def test_invalid_claimed_ofi_proof_cannot_fall_back_to_depth(
    monkeypatch, changes
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    clock = [100.0]
    monkeypatch.setattr(order_flow_module.time, "monotonic", lambda: clock[0])
    strategy = _strategy()
    indicators = _indicators(buy=400.0, sell=100.0, ofi_value=0.5, supports=True)
    indicators.update(changes)
    for timestamp, version in ((100.0, 3), (101.2, 4)):
        clock[0] = timestamp
        indicators["quote_update_version"] = version
        signal = strategy._evaluate_signal(SYMBOL, indicators, 100.25)
        assert signal is not None
        assert signal.metadata["ofi_evidence_invalid"] is True
        assert signal.metadata["effective_context_alignment"] is False
        assert (
            signal.metadata["context_alignment_block_reason"] == "ofi_evidence_invalid"
        )


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"ofi_1s_complete": False}, "ofi_evidence_invalid"),
        ({"ofi_3s_normalized": -0.5}, "adverse_microstructure"),
        ({}, "underlying_direction_mismatch"),
    ],
)
def test_direction_mismatch_cannot_hide_invalid_or_adverse_flow(
    monkeypatch, changes, expected
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    indicators = _indicators(buy=400.0, sell=100.0, ofi_value=0.5, supports=True)
    indicators["direction_bias"] = "PE"
    indicators.update(changes)
    signal = _strategy()._evaluate_signal(SYMBOL, indicators, 100.25)
    assert signal is not None
    assert signal.metadata["effective_context_conflict"] is True
    assert signal.metadata["effective_context_alignment"] is False
    assert signal.metadata["context_alignment_block_reason"] == expected


def test_explicitly_stale_context_cannot_confirm_despite_fresh_numeric_age(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    indicators = _indicators(buy=400.0, sell=100.0, ofi_value=0.5, supports=True)
    indicators["context_fresh"] = False
    signal = _strategy()._evaluate_signal(SYMBOL, indicators, 100.25)
    assert signal is not None
    assert signal.metadata["context_fresh"] is False
    assert signal.metadata["context_quality_eligible"] is False
    assert signal.metadata["effective_context_alignment"] is False


@pytest.mark.parametrize(
    "interruption",
    [{"stale_data_used": True}, {"bid": 0.0}, {"depth": {}}],
)
def test_depth_persistence_does_not_bridge_invalid_book(
    monkeypatch, interruption
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    clock = [100.0]
    monkeypatch.setattr(order_flow_module.time, "monotonic", lambda: clock[0])
    strategy = _strategy()
    indicators = _indicators(buy=400.0, sell=100.0, ofi_value=0.0, supports=True)
    indicators["ofi_ready"] = False
    first = strategy._evaluate_signal(SYMBOL, indicators, 100.25)
    assert first is not None
    assert first.metadata["effective_context_alignment"] is False

    clock[0] = 100.5
    interrupted = {**indicators, **interruption, "quote_update_version": 4}
    assert strategy._evaluate_signal(SYMBOL, interrupted, 100.25) is None

    clock[0] = 101.2
    indicators["quote_update_version"] = 5
    next_book = strategy._evaluate_signal(SYMBOL, indicators, 100.25)
    assert next_book is not None
    assert next_book.metadata["effective_context_alignment"] is False

    clock[0] = 102.3
    indicators["quote_update_version"] = 6
    recovered = strategy._evaluate_signal(SYMBOL, indicators, 100.25)
    assert recovered is not None
    assert recovered.metadata["effective_context_alignment"] is True


def test_live_strong_depth_without_ofi_requires_distinct_temporal_snapshots(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    clock = [100.0]
    monkeypatch.setattr(order_flow_module.time, "monotonic", lambda: clock[0])
    strategy = _strategy()
    indicators = _indicators(buy=400.0, sell=100.0, ofi_value=0.0, supports=True)
    indicators.pop("_expected_support")
    indicators["ofi_ready"] = False
    indicators["tick_direction"] = "NONE"

    first = strategy._evaluate_signal(SYMBOL, indicators, current_price=100.25)
    assert first is not None
    assert first.metadata["context_alignment_candidate_source"] == "strong_depth"
    assert first.metadata["effective_context_alignment"] is False
    assert (
        first.metadata["context_alignment_block_reason"]
        == "depth_persistence_unconfirmed"
    )

    clock[0] = 101.2
    indicators["quote_update_version"] = 4
    later = strategy._evaluate_signal(SYMBOL, indicators, current_price=100.25)
    assert later is not None
    assert later.metadata["effective_context_alignment"] is True


def test_live_tick_only_depth_confirmation_needs_two_distinct_fresh_snapshots(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    clock = [100.0]
    monkeypatch.setattr(order_flow_module.time, "monotonic", lambda: clock[0])
    strategy = _strategy()
    indicators = _indicators(buy=250.0, sell=100.0, ofi_value=0.0, supports=True)
    indicators.pop("_expected_support")
    indicators["ofi_ready"] = False

    first = strategy._evaluate_signal(SYMBOL, indicators, current_price=100.25)
    assert first is not None
    assert first.metadata["context_alignment_candidate_source"] == "depth_plus_flow"
    assert first.metadata["context_alignment_source"] is None
    assert first.metadata["effective_context_alignment"] is False
    assert (
        first.metadata["ofi_unavailable_reason"] == "upstream_temporal_evidence_unready"
    )

    clock[0] = 100.5
    repeat = strategy._evaluate_signal(SYMBOL, indicators, current_price=100.25)
    assert repeat is not None
    assert repeat.metadata["effective_context_alignment"] is False

    clock[0] = 101.0
    indicators["quote_update_version"] = 4
    confirmed = strategy._evaluate_signal(SYMBOL, indicators, current_price=100.25)
    assert confirmed is not None
    assert confirmed.metadata["effective_context_alignment"] is True

    clock[0] = 120.0
    indicators["quote_update_version"] = 5
    expired = strategy._evaluate_signal(SYMBOL, indicators, current_price=100.25)
    assert expired is not None
    assert expired.metadata["effective_context_alignment"] is False


def test_adverse_upstream_ofi_cannot_add_context_bonus() -> None:
    strategy = _strategy()
    indicators = _indicators(
        buy=220.0,
        sell=100.0,
        ofi_value=-0.50,
        supports=False,
    )
    indicators.pop("_expected_support")

    signal = strategy._evaluate_signal(SYMBOL, indicators, current_price=100.25)

    assert signal is not None
    assert signal.metadata["ofi_conflicts_side"] is True
    assert signal.metadata["ofi_supports_side"] is False
    assert signal.metadata["flow_supports_side"] is False
    assert signal.metadata["effective_context_alignment"] is False
    assert "temporal_ofi_alignment" not in signal.metadata["setup_reasons"]


def test_live_depth_persistence_survives_multiple_fast_quote_versions(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    clock = [100.0]
    monkeypatch.setattr(order_flow_module.time, "monotonic", lambda: clock[0])
    strategy = _strategy()
    indicators = _indicators(buy=250.0, sell=100.0, ofi_value=0.0, supports=True)
    indicators.pop("_expected_support")
    indicators["ofi_ready"] = False

    for timestamp, version in ((100.0, 3), (100.4, 4), (100.8, 5)):
        clock[0] = timestamp
        indicators["quote_update_version"] = version
        signal = strategy._evaluate_signal(SYMBOL, indicators, current_price=100.25)
        assert signal is not None
        assert signal.metadata["effective_context_alignment"] is False

    clock[0] = 101.2
    indicators["quote_update_version"] = 6
    confirmed = strategy._evaluate_signal(SYMBOL, indicators, current_price=100.25)
    assert confirmed is not None
    assert confirmed.metadata["effective_context_alignment"] is True


@pytest.mark.parametrize(
    ("mode", "isolated", "expect_holdoff"),
    [
        ("LIVE", False, True),
        ("LIVE_SIMULATION", True, True),
        ("LIVE_SIMULATION", False, False),
    ],
)
def test_recent_opposing_live_ofi_cannot_instantly_confirm_smc_context(
    monkeypatch,
    mode,
    isolated,
    expect_holdoff,
) -> None:
    """The protected replay reproduces a recent adverse book on its clock."""
    monkeypatch.setenv("EXECUTION_MODE", mode)
    if mode == "LIVE_SIMULATION":
        monkeypatch.setenv("REPLAY_ISOLATED_PROCESS", "true" if isolated else "false")
        monkeypatch.setenv("BROKER_SIMULATION", "true")
        for key in (
            "ALLOW_NETWORK",
            "ALLOW_REAL_BROKER",
            "ENABLE_LIVE",
            "ENABLE_LIVE_TRADING",
            "ORDERS__ENABLE_LIVE",
        ):
            monkeypatch.setenv(key, "false")
    monkeypatch.setenv("ORDERFLOW_OFI_REVERSAL_HOLDOFF_SECONDS", "15")
    clock = [100.0]
    monkeypatch.setattr(order_flow_module.time, "monotonic", lambda: clock[0])
    strategy = _strategy()
    indicators = _indicators(buy=105.0, sell=100.0, ofi_value=-3.43, supports=False)
    indicators.pop("_expected_support")

    opposing = strategy._evaluate_signal(SYMBOL, indicators, current_price=100.25)
    assert opposing is not None
    assert opposing.metadata["effective_context_conflict"] is True

    # Reproduce the observed Oct 12 transition: -3.43 at 14:15:17,
    # then +0.47 at 14:15:29 (only 12 seconds later).
    clock[0] = 112.0
    indicators["ofi_1s_normalized"] = 0.47
    indicators["ofi_3s_normalized"] = 0.47
    indicators["quote_update_version"] = 4
    premature = strategy._evaluate_signal(SYMBOL, indicators, current_price=100.25)
    assert premature is not None
    assert premature.metadata["ofi_supports_side"] is True
    assert premature.metadata["ofi_reversal_holdoff_active"] is expect_holdoff
    if expect_holdoff:
        assert premature.metadata["effective_context_alignment"] is False
        assert (
            premature.metadata["context_alignment_block_reason"]
            == "ofi_reversal_holdoff"
        )

    clock[0] = 115.1
    indicators["ofi_3s_normalized"] = 0.47
    indicators["quote_update_version"] = 5
    recovered = strategy._evaluate_signal(SYMBOL, indicators, current_price=100.25)
    assert recovered is not None
    assert recovered.metadata["ofi_reversal_holdoff_active"] is False
    assert recovered.metadata["effective_context_alignment"] is True
    assert recovered.metadata["context_alignment_block_reason"] is None


def test_duplicate_adverse_book_does_not_restart_reversal_holdoff(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ORDERFLOW_OFI_REVERSAL_HOLDOFF_SECONDS", "15")
    monkeypatch.setenv("ORDERFLOW_OFI_ADAPTIVE_HOLDOFF_ENABLED", "false")
    clock = [100.0]
    monkeypatch.setattr(order_flow_module.time, "monotonic", lambda: clock[0])
    strategy = _strategy()
    indicators = _indicators(buy=105.0, sell=100.0, ofi_value=-0.5, supports=False)
    first = strategy._evaluate_signal(SYMBOL, indicators, 100.25)
    assert first is not None
    assert first.metadata["effective_context_conflict"] is True
    assert first.metadata["ofi_reversal_holdoff_elapsed_seconds"] == 0.0

    clock[0] = 101.0
    duplicate = strategy._evaluate_signal(SYMBOL, indicators, 100.25)
    assert duplicate is not None
    assert duplicate.metadata["effective_context_conflict"] is True
    assert duplicate.metadata["ofi_reversal_holdoff_elapsed_seconds"] == 1.0

    clock[0] = 115.1
    indicators["quote_update_version"] = 4
    indicators["ofi_1s_normalized"] = 0.5
    indicators["ofi_3s_normalized"] = 0.5
    recovered = strategy._evaluate_signal(SYMBOL, indicators, 100.25)
    assert recovered is not None
    assert recovered.metadata["ofi_reversal_holdoff_active"] is False
    assert recovered.metadata["ofi_reversal_holdoff_elapsed_seconds"] == pytest.approx(
        15.1
    )
    assert recovered.metadata["effective_context_alignment"] is True

    # A distinct later adverse book still starts the full holdoff.
    clock[0] = 116.0
    indicators["quote_update_version"] = 5
    indicators["ofi_1s_normalized"] = -0.5
    indicators["ofi_3s_normalized"] = -0.5
    adverse = strategy._evaluate_signal(SYMBOL, indicators, 100.25)
    assert adverse is not None
    assert adverse.metadata["effective_context_conflict"] is True
    clock[0] = 117.0
    indicators["quote_update_version"] = 6
    indicators["ofi_1s_normalized"] = 0.5
    indicators["ofi_3s_normalized"] = 0.5
    held = strategy._evaluate_signal(SYMBOL, indicators, 100.25)
    assert held is not None
    assert held.metadata["ofi_reversal_holdoff_active"] is True
    assert held.metadata["ofi_reversal_holdoff_elapsed_seconds"] == 1.0
    assert held.metadata["ofi_reversal_holdoff_seconds"] == 15.0
    assert held.metadata["effective_context_alignment"] is False


def test_ofi_reversal_holdoff_does_not_modify_nonlive_confirmation(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    strategy = _strategy()
    indicators = _indicators(buy=105.0, sell=100.0, ofi_value=-0.50, supports=False)
    indicators.pop("_expected_support")
    assert strategy._evaluate_signal(SYMBOL, indicators, 100.25) is not None
    indicators["ofi_1s_normalized"] = 0.50
    indicators["ofi_3s_normalized"] = 0.50
    recovered = strategy._evaluate_signal(SYMBOL, indicators, 100.25)
    assert recovered is not None
    assert recovered.metadata["ofi_reversal_holdoff_active"] is False
    assert recovered.metadata["range_research_holdoff_active"] is True
    assert recovered.metadata["effective_context_alignment"] is True


def test_adaptive_holdoff_requires_complete_flow_and_strong_same_side_depth(
    monkeypatch,
) -> None:
    """The optional 10s path must not erase a genuinely adverse 3s book."""
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ORDERFLOW_OFI_ADAPTIVE_HOLDOFF_ENABLED", "true")
    monkeypatch.setenv("ORDERFLOW_OFI_REVERSAL_HOLDOFF_SECONDS", "15")
    clock = [100.0]
    monkeypatch.setattr(order_flow_module.time, "monotonic", lambda: clock[0])
    strategy = _strategy()
    indicators = _indicators(buy=400.0, sell=100.0, ofi_value=-0.5, supports=False)
    indicators.pop("_expected_support")
    first = strategy._evaluate_signal(SYMBOL, indicators, 100.25)
    assert first is not None
    assert first.metadata["effective_context_conflict"] is True

    clock[0] = 111.0
    indicators["quote_update_version"] = 4
    indicators["ofi_1s_normalized"] = 0.5
    indicators["ofi_3s_normalized"] = 0.5
    supported = strategy._evaluate_signal(SYMBOL, indicators, 100.25)
    assert supported is not None
    assert supported.metadata["ofi_reversal_holdoff_seconds"] == 10.0
    assert supported.metadata["ofi_reversal_holdoff_active"] is False
    assert supported.metadata["effective_context_alignment"] is True

    # A one-second flip with opposing three-second flow is not eligible.
    indicators["ofi_3s_normalized"] = -0.5
    indicators["quote_update_version"] = 5
    unconfirmed = strategy._evaluate_signal(SYMBOL, indicators, 100.25)
    assert unconfirmed is not None
    assert unconfirmed.metadata["ofi_reversal_holdoff_seconds"] == 15.0
    assert unconfirmed.metadata["effective_context_alignment"] is False


def test_adaptive_holdoff_opt_out_and_neutral_depth_preserve_fifteen_seconds(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ORDERFLOW_OFI_REVERSAL_HOLDOFF_SECONDS", "15")
    clock = [100.0]
    monkeypatch.setattr(order_flow_module.time, "monotonic", lambda: clock[0])
    strategy = _strategy()
    indicators = _indicators(buy=400.0, sell=100.0, ofi_value=-0.5, supports=False)
    indicators.pop("_expected_support")
    assert strategy._evaluate_signal(SYMBOL, indicators, 100.25) is not None

    clock[0] = 111.0
    indicators["ofi_1s_normalized"] = 0.5
    indicators["ofi_3s_normalized"] = 0.5
    indicators["quote_update_version"] = 4
    monkeypatch.setenv("ORDERFLOW_OFI_ADAPTIVE_HOLDOFF_ENABLED", "false")
    unchanged = strategy._evaluate_signal(SYMBOL, indicators, 100.25)
    assert unchanged is not None
    assert unchanged.metadata["ofi_reversal_holdoff_seconds"] == 15.0
    assert unchanged.metadata["ofi_reversal_holdoff_active"] is True

    monkeypatch.setenv("ORDERFLOW_OFI_ADAPTIVE_HOLDOFF_ENABLED", "true")
    indicators["depth"] = {
        "buy": [{"quantity": 105}],
        "sell": [{"quantity": 100}],
    }
    neutral = strategy._evaluate_signal(SYMBOL, indicators, 100.25)
    assert neutral is not None
    assert neutral.metadata["ofi_reversal_holdoff_seconds"] == 15.0
    assert neutral.metadata["ofi_reversal_holdoff_active"] is True


def test_adaptive_reversal_holdoff_is_never_shorter_than_ten_seconds(
    monkeypatch,
) -> None:
    """A manually short base must not make the optional experiment unsafe."""
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ORDERFLOW_OFI_REVERSAL_HOLDOFF_SECONDS", "5")
    monkeypatch.setenv("ORDERFLOW_OFI_ADAPTIVE_HOLDOFF_ENABLED", "true")
    clock = [100.0]
    monkeypatch.setattr(order_flow_module.time, "monotonic", lambda: clock[0])
    strategy = _strategy()
    indicators = _indicators(buy=400.0, sell=100.0, ofi_value=-0.5, supports=False)
    indicators.pop("_expected_support")
    assert strategy._evaluate_signal(SYMBOL, indicators, 100.25) is not None
    clock[0] = 107.0
    indicators["ofi_1s_normalized"] = 0.5
    indicators["ofi_3s_normalized"] = 0.5
    indicators["quote_update_version"] = 4
    held = strategy._evaluate_signal(SYMBOL, indicators, 100.25)
    assert held is not None
    assert held.metadata["ofi_reversal_holdoff_seconds"] == 10.0
    assert held.metadata["ofi_reversal_holdoff_active"] is True
    clock[0] = 110.5
    indicators["quote_update_version"] = 5
    cleared = strategy._evaluate_signal(SYMBOL, indicators, 100.25)
    assert cleared is not None
    assert cleared.metadata["ofi_reversal_holdoff_seconds"] == 10.0
    assert cleared.metadata["ofi_reversal_holdoff_active"] is False


def test_orderflow_context_logging_ignores_numeric_churn_until_five_minutes(
    monkeypatch,
) -> None:
    """High-frequency OFI and quote versions never generate INFO floods."""
    logger = Mock()
    monkeypatch.setattr(order_flow_module, "LOGGER", logger)
    clock = [100.0]
    monkeypatch.setattr(order_flow_module.time, "monotonic", lambda: clock[0])
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    strategy = _strategy()
    indicators = _indicators(buy=105.0, sell=100.0, ofi_value=0.50, supports=True)
    indicators.pop("_expected_support")

    def emitted() -> int:
        return sum(
            call.kwargs.get("extra", {}).get("event") == "ORDERFLOW_CONTEXT_EVIDENCE"
            for call in logger.info.call_args_list
        )

    first = strategy._evaluate_signal(SYMBOL, indicators, current_price=100.25)
    assert first is not None
    assert first.metadata["effective_context_alignment"] is True
    assert emitted() == 1

    for timestamp, version, ofi in (
        (101.0, 4, 0.40),
        (150.0, 5, 0.30),
        (399.0, 6, 0.60),
    ):
        clock[0] = timestamp
        indicators["quote_update_version"] = version
        indicators["ofi_1s_normalized"] = ofi
        indicators["ofi_3s_normalized"] = ofi
        signal = strategy._evaluate_signal(SYMBOL, indicators, current_price=100.25)
        assert signal is not None
        assert signal.metadata["ofi_1s_normalized"] == ofi
        assert emitted() == 1

    clock[0] = 400.0
    assert strategy._evaluate_signal(SYMBOL, indicators, 100.25) is not None
    assert emitted() == 2

    # A new contract has independent visibility at its first observation.
    other = SYMBOL.replace("25000CE", "25050CE")
    assert strategy._evaluate_signal(other, indicators, 100.25) is not None
    assert emitted() == 3


def test_orderflow_material_context_change_logs_after_one_minute(
    monkeypatch,
) -> None:
    logger = Mock()
    monkeypatch.setattr(order_flow_module, "LOGGER", logger)
    clock = [100.0]
    monkeypatch.setattr(order_flow_module.time, "monotonic", lambda: clock[0])
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    strategy = _strategy()
    indicators = _indicators(buy=105.0, sell=100.0, ofi_value=0.50, supports=True)
    indicators.pop("_expected_support")

    first = strategy._evaluate_signal(SYMBOL, indicators, 100.25)
    assert first is not None
    assert first.metadata["effective_context_alignment"] is True

    indicators["ofi_1s_normalized"] = -0.50
    indicators["ofi_3s_normalized"] = -0.50
    for timestamp in (101.0, 159.0):
        clock[0] = timestamp
        adverse = strategy._evaluate_signal(SYMBOL, indicators, 100.25)
        assert adverse is not None
        assert adverse.metadata["effective_context_conflict"] is True
    assert logger.info.call_count == 1

    clock[0] = 160.0
    changed = strategy._evaluate_signal(SYMBOL, indicators, 100.25)
    assert changed is not None
    assert changed.metadata["effective_context_conflict"] is True
    assert logger.info.call_count == 2
    assert (
        logger.info.call_args.kwargs["extra"]["context_alignment_block_reason"]
        == "adverse_microstructure"
    )

    clock[0] = 161.0
    assert strategy._evaluate_signal(SYMBOL, indicators, 100.25) is not None
    assert logger.info.call_count == 2


@pytest.mark.parametrize(
    ("mode", "isolated", "released"),
    [
        ("LIVE", True, False),
        ("LIVE_SIMULATION", False, False),
        ("LIVE_SIMULATION", True, True),
    ],
)
def test_ofi_recovery_ablation_requires_isolation_and_clean_window(
    monkeypatch, mode, isolated, released
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", mode)
    monkeypatch.setenv("REPLAY_ISOLATED_PROCESS", "true" if isolated else "false")
    monkeypatch.setenv("BROKER_SIMULATION", "true")
    monkeypatch.setenv("ORDERFLOW_OFI_RECOVERY_REPLAY", "true")
    monkeypatch.setenv("ORDERFLOW_OFI_ADAPTIVE_HOLDOFF_ENABLED", "false")
    monkeypatch.setenv("ORDERFLOW_OFI_REVERSAL_HOLDOFF_SECONDS", "15")
    for key in (
        "ALLOW_NETWORK",
        "ALLOW_REAL_BROKER",
        "ENABLE_LIVE",
        "ENABLE_LIVE_TRADING",
        "ORDERS__ENABLE_LIVE",
    ):
        monkeypatch.setenv(key, "false")
    clock = [100.0]
    monkeypatch.setattr(order_flow_module.time, "monotonic", lambda: clock[0])
    strategy = _strategy()
    indicators = _indicators(buy=400.0, sell=100.0, ofi_value=-0.5, supports=False)
    adverse = strategy._evaluate_signal(SYMBOL, indicators, 100.25)
    assert adverse is not None
    assert adverse.metadata["effective_context_conflict"] is True
    indicators.update(ofi_1s_normalized=0.5, ofi_3s_normalized=0.5)
    indicators["quote_update_version"] = 4
    clock[0] = 102.9
    early = strategy._evaluate_signal(SYMBOL, indicators, 100.25)
    assert early is not None
    assert early.metadata["range_research_holdoff_active"] is True
    clock[0] = 103.1
    indicators["quote_update_version"] = 5
    recovered = strategy._evaluate_signal(SYMBOL, indicators, 100.25)
    assert recovered is not None
    assert recovered.metadata["range_research_holdoff_active"] is (not released)


@pytest.mark.parametrize("cached_spread", [5.0, "unavailable"])
def test_context_uses_executable_spread_not_cached_summary(
    monkeypatch, cached_spread
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ORDERFLOW_CONTEXT_MAX_SPREAD_PCT", "0.75")
    indicators = _indicators(buy=300.0, sell=100.0, ofi_value=0.5, supports=True)
    indicators["spread_pct"] = cached_spread
    signal = _strategy()._evaluate_signal(SYMBOL, indicators, 100.25)
    assert signal is not None
    assert signal.metadata["quote_readiness_allowed"] is True
    assert signal.metadata["effective_context_alignment"] is True
    assert signal.metadata["spread_pct"] == pytest.approx(0.4988)

    indicators.update(ask=102.0, spread_pct=0.1)
    wide = _strategy()._evaluate_signal(SYMBOL, indicators, 100.25)
    assert wide is not None
    assert wide.metadata["quote_readiness_allowed"] is False
    assert wide.metadata["effective_context_alignment"] is False


def test_live_depth_renews_only_on_distinct_fresh_books(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    clock = [100.0]
    monkeypatch.setattr(order_flow_module.time, "monotonic", lambda: clock[0])
    strategy = _strategy()
    indicators = _indicators(buy=400.0, sell=100.0, ofi_value=0.0, supports=True)
    indicators.update(ofi_ready=False, tick_direction="NONE")
    for timestamp, version, expected in (
        (100.0, 3, False),
        (101.2, 4, True),
        (107.0, 5, True),
        (112.1, 6, True),
        (118.0, 6, True),
        (124.2, 6, False),
        (124.5, 7, False),
        (125.4, 8, True),
    ):
        clock[0] = timestamp
        indicators["quote_update_version"] = version
        signal = strategy._evaluate_signal(SYMBOL, indicators, 100.25)
        assert signal is not None
        assert signal.metadata["effective_context_alignment"] is expected
