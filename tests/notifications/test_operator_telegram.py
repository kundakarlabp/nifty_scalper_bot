from __future__ import annotations

import re
from types import SimpleNamespace
from typing import Any

import pytest
from telegram.ext import CommandHandler

from nifty_scalper_bot.notifications.operator_telegram import (
    OPERATOR_COMMAND_NAMES,
    _make_bound_handler,
    register_operator_commands,
    registered_command_names,
)


class FakeApp:
    def __init__(self) -> None:
        self.handlers: dict[int, list[object]] = {0: []}

    def add_handler(self, handler: object, group: int = 0) -> None:
        self.handlers.setdefault(group, []).append(handler)


class DummyMessage:
    def __init__(self) -> None:
        self.replies: list[str] = []
        self.chat = SimpleNamespace(id=12345)
        self.text = "/ping"

    async def reply_text(self, text: str, **_: Any) -> None:
        self.replies.append(text)


class DummyUpdate:
    def __init__(self, chat_id: int = 12345, text: str = "/ping") -> None:
        self.effective_chat = SimpleNamespace(id=chat_id)
        self.effective_message = DummyMessage()
        self.effective_message.chat = self.effective_chat
        self.effective_message.text = text
        self.message = self.effective_message


class DummyContext:
    pass


def _handler(app: FakeApp, command: str) -> CommandHandler:
    for item in app.handlers.get(0, []):
        if isinstance(item, CommandHandler) and command in item.commands:
            return item
    raise AssertionError(f"missing command {command}")


@pytest.mark.asyncio
async def test_operator_registry_keeps_only_production_commands(caplog: pytest.LogCaptureFixture) -> None:
    app = FakeApp()
    app.add_handler(CommandHandler("legacy", lambda *_: None))
    service = SimpleNamespace(chat_id=12345)

    with caplog.at_level("INFO"):
        commands = register_operator_commands(app, service)  # type: ignore[arg-type]

    assert commands == sorted(OPERATOR_COMMAND_NAMES)
    assert registered_command_names(app) == sorted(OPERATOR_COMMAND_NAMES)  # type: ignore[arg-type]
    assert "legacy" not in commands
    assert any("TELEGRAM_COMMAND_REGISTRY_FINAL" in rec.getMessage() for rec in caplog.records)


@pytest.mark.asyncio
async def test_help_is_grouped_and_lists_kept_commands() -> None:
    app = FakeApp()
    service = SimpleNamespace(chat_id=12345)
    register_operator_commands(app, service)  # type: ignore[arg-type]
    update = DummyUpdate(text="/help")

    await _handler(app, "help").callback(update, DummyContext())  # type: ignore[arg-type]

    reply = update.effective_message.replies[-1]
    assert "Operator commands" in reply
    assert "Core" in reply
    assert "/status - compact current runtime status" in reply
    assert "/market - operator-grade selected CE/PE quote" in reply
    assert "/flatten [confirmed-destructive]" in reply
    assert "/flat [confirmed-destructive]" in reply
    assert "mode -" not in reply
    assert "emergencystop -" not in reply


@pytest.mark.asyncio
async def test_ping_replies_pong_with_missing_subsystems(caplog: pytest.LogCaptureFixture) -> None:
    app = FakeApp()
    service = SimpleNamespace(chat_id=12345)
    register_operator_commands(app, service)  # type: ignore[arg-type]
    update = DummyUpdate(text="/ping")

    with caplog.at_level("INFO"):
        await _handler(app, "ping").callback(update, DummyContext())  # type: ignore[arg-type]

    assert update.effective_message.replies == ["pong"]
    assert "TELEGRAM_COMMAND_RECEIVED command=ping chat_id=12345" in caplog.text
    assert "TELEGRAM_COMMAND_AUTHORIZED command=ping" in caplog.text
    assert "TELEGRAM_COMMAND_HANDLER_STARTED command=ping" in caplog.text
    assert "TELEGRAM_COMMAND_HANDLER_DONE command=ping" in caplog.text


@pytest.mark.asyncio
async def test_unauthorized_chat_is_rejected_and_logged(caplog: pytest.LogCaptureFixture) -> None:
    app = FakeApp()
    service = SimpleNamespace(chat_id=12345)
    register_operator_commands(app, service)  # type: ignore[arg-type]
    update = DummyUpdate(chat_id=999)

    with caplog.at_level("WARNING"):
        await _handler(app, "ping").callback(update, DummyContext())  # type: ignore[arg-type]

    assert update.effective_message.replies == []
    assert "received_chat_id=999 expected_chat_id=12345" in caplog.text


@pytest.mark.asyncio
async def test_missing_subsystem_warns_not_silent() -> None:
    app = FakeApp()
    service = SimpleNamespace(chat_id=12345)
    register_operator_commands(app, service)  # type: ignore[arg-type]
    update = DummyUpdate(text="/check_core")

    await _handler(app, "check_core").callback(update, DummyContext())  # type: ignore[arg-type]

    assert "WARN: StrategyRunner not attached" in update.effective_message.replies[-1]


@pytest.mark.asyncio
async def test_selftest_is_read_only() -> None:
    app = FakeApp()
    broker = SimpleNamespace(place_order=lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not trade")))
    order = SimpleNamespace(cancel_order=lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not cancel")))
    service = SimpleNamespace(chat_id=12345, deps=SimpleNamespace(broker_client=broker, order_manager=order))
    register_operator_commands(app, service)  # type: ignore[arg-type]
    update = DummyUpdate(text="/selftest")

    await _handler(app, "selftest").callback(update, DummyContext())  # type: ignore[arg-type]

    assert "Selftest (read-only)" in update.effective_message.replies[-1]


@pytest.mark.asyncio
async def test_emergency_calls_kill_switch_only_when_available() -> None:
    app = FakeApp()
    called: list[str] = []

    def kill_switch(reason: str) -> str:
        called.append(reason)
        return "armed"

    service = SimpleNamespace(
        chat_id=12345,
        deps=SimpleNamespace(order_manager=SimpleNamespace(engage_kill_switch=kill_switch)),
    )
    register_operator_commands(app, service)  # type: ignore[arg-type]
    update = DummyUpdate(text="/emergency")

    await _handler(app, "emergency").callback(update, DummyContext())  # type: ignore[arg-type]

    assert called == ["telegram_emergency"]
    assert "Emergency kill switch triggered" in update.effective_message.replies[-1]


@pytest.mark.asyncio
async def test_emergency_does_not_flatten_by_default() -> None:
    app = FakeApp()
    flattened: list[str] = []
    service = SimpleNamespace(chat_id=12345, close_all_positions=lambda: flattened.append("flat"))
    register_operator_commands(app, service)  # type: ignore[arg-type]
    update = DummyUpdate(text="/emergency")

    await _handler(app, "emergency").callback(update, DummyContext())  # type: ignore[arg-type]

    assert flattened == []
    assert update.effective_message.replies == ["Emergency handler not wired."]


@pytest.mark.asyncio
async def test_emergency_reports_unwired_without_side_effect() -> None:
    app = FakeApp()
    service = SimpleNamespace(chat_id=12345)
    register_operator_commands(app, service)  # type: ignore[arg-type]
    update = DummyUpdate(text="/emergency")

    await _handler(app, "emergency").callback(update, DummyContext())  # type: ignore[arg-type]

    assert update.effective_message.replies == ["Emergency handler not wired."]


@pytest.mark.asyncio
async def test_handler_exception_logs_structured_error(caplog: pytest.LogCaptureFixture) -> None:
    async def failing_handler(update: Any, context: Any, service: Any) -> None:
        del update, context, service
        raise RuntimeError("boom")

    service = SimpleNamespace(chat_id=12345)
    update = DummyUpdate(text="/boom")
    bound = _make_bound_handler(service, failing_handler)

    with caplog.at_level("ERROR"):
        await bound(update, DummyContext())  # type: ignore[arg-type]

    assert update.effective_message.replies == ["ERROR: RuntimeError: boom"]
    assert "TELEGRAM_COMMAND_HANDLER_ERROR command=boom error_type=RuntimeError error=boom" in caplog.text


EXPECTED_OPERATOR_COMMANDS = (
    "start",
    "help",
    "ping",
    "status",
    "why",
    "doctor",
    "health",
    "diag",
    "check",
    "check_connectivity",
    "check_market",
    "check_core",
    "check_execution",
    "market",
    "exec",
    "risk",
    "positions",
    "bracket",
    "reconcile",
    "today",
    "latency",
    "version",
    "errors",
    "logs",
    "sessionlogs",
    "dumplogs",
    "stderror",
    "selftest",
    "pause",
    "resume",
    "shadow",
    "emergency",
    "flatten",
    "flat",
    "cancel_pending",
    "confirm",
)


def test_registered_command_names_equal_expected_set() -> None:
    assert OPERATOR_COMMAND_NAMES == EXPECTED_OPERATOR_COMMANDS
    assert OPERATOR_COMMAND_NAMES.count("check_execution") == 1
    assert OPERATOR_COMMAND_NAMES.count("emergency") == 1
    assert OPERATOR_COMMAND_NAMES.count("flat") == 1


@pytest.mark.asyncio
async def test_why_includes_diagnostic_sections() -> None:
    app = FakeApp()
    runner = SimpleNamespace(
        _trade_candidate_selector=SimpleNamespace(_last_rejects={"cost_edge_insufficient": 2}),
        last_signal_reason="adx_hard_gate",
    )
    risk = SimpleNamespace(_last_rejection="MAX_TRADES:3/3", settings=SimpleNamespace(max_trades_per_day=3))
    order = SimpleNamespace(_last_skip_reason="order_preflight_rejected")
    service = SimpleNamespace(
        chat_id=12345,
        deps=SimpleNamespace(
            bot_context=SimpleNamespace(
                market_open=True,
                live_orders_armed=False,
                live_block_reason="live_orders_not_armed",
                selected_ce="NIFTY24JUN24000CE",
                selected_pe="NIFTY24JUN24000PE",
                data_hard_ready=True,
                evaluation_ready=True,
                selected_ce_exec_ready=False,
                selected_pe_exec_ready=True,
            ),
            strategy_runner=runner,
            risk_manager=risk,
            order_manager=order,
            broker_client=SimpleNamespace(is_connected=True),
        ),
    )
    register_operator_commands(app, service)  # type: ignore[arg-type]
    update = DummyUpdate(text="/why")

    await _handler(app, "why").callback(update, DummyContext())  # type: ignore[arg-type]

    reply = update.effective_message.replies[-1]
    assert "Why no trade?" in reply
    assert "readiness:" in reply
    assert "strategy:" in reply
    assert "discipline:" in reply
    assert "execution:" in reply
    assert "final_reason: live_orders_not_armed" in reply
    assert "candidate_rejects: cost_edge_insufficient=2" in reply


@pytest.mark.asyncio
async def test_check_execution_includes_readiness_blockers() -> None:
    app = FakeApp()
    service = SimpleNamespace(
        chat_id=12345,
        deps=SimpleNamespace(
            bot_context=SimpleNamespace(
                live_orders_armed=False,
                live_block_reason="hydration_quote_depth_not_ready",
                execution_block_reason="broker_unavailable",
                selected_ce_exec_ready=False,
                selected_pe_exec_ready=False,
                broker_ready=False,
            ),
            order_manager=SimpleNamespace(_last_skip_reason="selected_option_bid_ask_missing"),
            risk_manager=SimpleNamespace(_breaker_tripped=True, _last_rejection="BREAKER"),
        ),
    )
    register_operator_commands(app, service)  # type: ignore[arg-type]
    update = DummyUpdate(text="/check_execution")

    await _handler(app, "check_execution").callback(update, DummyContext())  # type: ignore[arg-type]

    reply = update.effective_message.replies[-1]
    assert "live_block_reason: hydration_quote_depth_not_ready" in reply
    assert "execution_block_reason: broker_unavailable" in reply
    assert "selected_ce_exec_ready: BLOCKED" in reply
    assert "selected_pe_exec_ready: BLOCKED" in reply


@pytest.mark.asyncio
async def test_stale_rejections_do_not_become_current_execution_reason() -> None:
    app = FakeApp()
    service = SimpleNamespace(
        chat_id=12345,
        deps=SimpleNamespace(
            bot_context=SimpleNamespace(
                live_orders_armed=True,
                live_block_reason=None,
                execution_block_reason=None,
            ),
            order_manager=SimpleNamespace(_last_skip_reason="margin_api_down"),
            risk_manager=SimpleNamespace(_breaker_tripped=False, _last_rejection=None),
            strategy_runner=SimpleNamespace(last_signal_reason="regime_gate"),
        ),
    )
    register_operator_commands(app, service)  # type: ignore[arg-type]
    update = DummyUpdate(text="/check_execution")

    await _handler(app, "check_execution").callback(update, DummyContext())  # type: ignore[arg-type]

    reply = update.effective_message.replies[-1]
    assert "recent_last_order_rejection: margin_api_down" in reply
    assert "execution_block_reason: none" in reply
    assert "current_execution_blocker: none" in reply


def test_registered_command_handlers_are_sorted_unique() -> None:
    app = FakeApp()
    service = SimpleNamespace(chat_id=12345)
    commands = register_operator_commands(app, service)  # type: ignore[arg-type]
    assert commands == sorted(set(commands))


def test_command_list_has_no_legacy_duplicates_or_fuzz_names() -> None:
    joined = " ".join(OPERATOR_COMMAND_NAMES)
    assert not re.search(r"\b(statuscheck|diagnostics|panic|emergencystop|go_live)\b", joined)
    assert len(OPERATOR_COMMAND_NAMES) == len(set(OPERATOR_COMMAND_NAMES))


@pytest.mark.asyncio
async def test_missing_chat_configuration_fails_closed() -> None:
    app = FakeApp()
    service = SimpleNamespace()
    register_operator_commands(app, service)  # type: ignore[arg-type]
    update = DummyUpdate()
    await _handler(app, "ping").callback(update, DummyContext())  # type: ignore[arg-type]
    assert update.effective_message.replies == []


@pytest.mark.asyncio
async def test_long_reply_preserves_every_character() -> None:
    from nifty_scalper_bot.notifications.operator_telegram import safe_reply

    update = DummyUpdate()
    payload = "market\n" * 1200 + "📈" * 2000
    await safe_reply(update, payload)  # type: ignore[arg-type]
    replies = update.effective_message.replies
    assert len(replies) > 1
    assert "".join(replies) == payload
    assert all(len(part.encode("utf-16-le")) // 2 <= 3500 for part in replies)


@pytest.mark.asyncio
async def test_execution_preserves_explicit_false_and_zero() -> None:
    app = FakeApp()
    service = SimpleNamespace(
        chat_id=12345,
        deps=SimpleNamespace(
            bot_context=SimpleNamespace(broker_ready=False, live_orders_armed=True),
            broker_client=SimpleNamespace(is_connected=True),
            risk_manager=SimpleNamespace(trades_today=0, breaker_tripped=False),
            position_manager=SimpleNamespace(trades_today=5, open_positions=[]),
            order_manager=SimpleNamespace(open_positions=["stale"]),
        ),
    )
    register_operator_commands(app, service)  # type: ignore[arg-type]
    update = DummyUpdate(text="/exec")
    await _handler(app, "exec").callback(update, DummyContext())  # type: ignore[arg-type]
    reply = update.effective_message.replies[-1]
    assert "Execution: BLOCKED" in reply
    assert "Admission" in reply
    assert "Exposure and protection" in reply
    assert "broker_ready: BLOCKED" in reply
    assert "daily_trades: 0" in reply
    assert "open_positions: 0" in reply
    assert "risk_breaker: False" in reply


@pytest.mark.asyncio
async def test_market_and_check_market_share_report() -> None:
    app = FakeApp()
    register_operator_commands(app, SimpleNamespace(chat_id=12345))  # type: ignore[arg-type]
    market = DummyUpdate(text="/market")
    check = DummyUpdate(text="/check_market")
    await _handler(app, "market").callback(market, DummyContext())  # type: ignore[arg-type]
    await _handler(app, "check_market").callback(check, DummyContext())  # type: ignore[arg-type]
    assert market.effective_message.replies == check.effective_message.replies
    assert "Call (CE)" in market.effective_message.replies[0]
    assert "Put (PE)" in market.effective_message.replies[0]


@pytest.mark.asyncio
async def test_risk_and_today_use_canonical_zero_realized_pnl() -> None:
    app = FakeApp()
    risk = SimpleNamespace(
        snapshot=lambda: {"daily_realized": 0.0, "daily_loss_limit": 0.0},
        day_pnl=99.0,
        daily_loss_limit=99.0,
    )
    service = SimpleNamespace(chat_id=12345, risk_manager=risk)
    register_operator_commands(app, service)  # type: ignore[arg-type]
    for command in ("risk", "today"):
        update = DummyUpdate(text=f"/{command}")
        await _handler(app, command).callback(update, DummyContext())  # type: ignore[arg-type]
        reply = update.effective_message.replies[-1]
        assert "daily_pnl: 0.0" in reply
        if command == "risk":
            assert "daily_loss_limit: 0.0" in reply


@pytest.mark.asyncio
async def test_position_count_match_is_not_reconciliation_proof() -> None:
    app = FakeApp()
    service = SimpleNamespace(
        chat_id=12345,
        broker=SimpleNamespace(positions=[{"symbol": "CE", "qty": 1}]),
        position_manager=SimpleNamespace(open_positions=[{"symbol": "PE", "qty": 2}]),
    )
    register_operator_commands(app, service)  # type: ignore[arg-type]
    update = DummyUpdate(text="/positions")
    await _handler(app, "positions").callback(update, DummyContext())  # type: ignore[arg-type]
    assert (
        "COUNT MATCH: verify symbols and quantities"
        in update.effective_message.replies[-1]
    )


@pytest.mark.asyncio
async def test_version_uses_same_build_sha_as_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nifty_scalper_bot.notifications import operator_telegram

    monkeypatch.setattr(operator_telegram, "_resolve_build_sha", lambda: "deployed-sha")
    app = FakeApp()
    service = SimpleNamespace(chat_id=12345, git_sha="stale-sha")
    register_operator_commands(app, service)  # type: ignore[arg-type]
    update = DummyUpdate(text="/version")
    await _handler(app, "version").callback(update, DummyContext())  # type: ignore[arg-type]
    assert "git_sha: deployed-sha" in update.effective_message.replies[-1]
