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
    "guarded_vwap",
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


@pytest.mark.asyncio
async def test_doctor_distinguishes_waiting_for_setup_from_an_entry_block():
    app = FakeApp()
    ctx = SimpleNamespace(
        live_orders_armed=True,
        broker_ready=True,
        data_hard_ready=True,
        evaluation_ready=True,
        strategy_runner=SimpleNamespace(last_signal_reason="no_setup_valid_trigger"),
    )
    service = SimpleNamespace(chat_id=12345, deps=SimpleNamespace(bot_context=ctx))
    register_operator_commands(app, service)
    update = DummyUpdate(text="/doctor")
    await _handler(app, "doctor").callback(update, DummyContext())
    assert "status: OK/WAIT" in update.effective_message.replies[-1]
    assert "top_reason: no_setup_valid_trigger" in update.effective_message.replies[-1]

    ctx.order_manager = SimpleNamespace(
        read_entry_diagnostics=lambda: {
            "precheck": "unresolved_terminal_order",
            "precheck_available": True,
        }
    )
    await _handler(app, "doctor").callback(update, DummyContext())
    assert "status: BLOCKED" in update.effective_message.replies[-1]
    assert (
        "top_reason: unresolved_terminal_order" in update.effective_message.replies[-1]
    )


@pytest.mark.asyncio
async def test_checks_read_live_context_with_units_and_no_order_control_calls():
    def forbidden():
        pytest.fail("a diagnostic cannot invoke broker reconciliation or reset a latch")

    def quote(symbol):
        return {"bid": 10, "ask": 11, "ltp": 10.5}

    def no_signal(symbol):
        return {
            "reason": "no_setup_valid_trigger",
            "strategy_reasons": {
                "ORBPro": (
                    "awaiting_orb_retest"
                    if symbol.endswith("PE")
                    else "underlying_direction_conflict_fail_closed"
                )
            },
        }

    mdm = SimpleNamespace(
        get_quote=quote,
        quote_age_ms=lambda symbol: 957 if symbol.endswith("PE") else 0,
        get_cached_ltp=lambda symbol: 25654.0,
        ws_status_snapshot=lambda: {
            "tokens": 10,
            "last_tick_age_s": 0.5,
            "last_pong_age_s": 0,
        },
    )
    ctx = SimpleNamespace(
        live_orders_armed=True,
        broker_ready=True,
        data_hard_ready=True,
        evaluation_ready=True,
        market_data_manager=mdm,
        bracket_manager=SimpleNamespace(has_unresolved_exit=lambda: False),
        order_manager=SimpleNamespace(
            current_entry_blocker=forbidden,
            is_kill_switch_active=forbidden,
            read_entry_diagnostics=lambda: {
                "precheck": "unresolved_terminal_order",
                "precheck_available": True,
                "kill_switch_latched": False,
            },
        ),
        position_manager=SimpleNamespace(
            get_pending_orders=lambda: [],
            get_open_positions=lambda: [],
            unresolved_terminal_summary=lambda: {
                "count": 24,
                "oldest_age_s": 4919085,
                "current_session_count": 0,
                "prior_session_count": 24,
            },
        ),
        strategy_runner=SimpleNamespace(_running=True),
        strategy_manager=SimpleNamespace(get_last_no_signal_decision=no_signal),
        market_regime_manager=SimpleNamespace(
            get_latest_snapshot=lambda: SimpleNamespace(regime="trend"),
            get_raw_snapshot=lambda: SimpleNamespace(regime="volatile"),
        ),
        active_contract_basket={"futures_symbol": "NFO:NIFTY26DECFUT"},
        selected_ce="NFO:NIFTY26D0825650CE",
        selected_pe="NFO:NIFTY26D0825650PE",
    )
    app = FakeApp()
    service = SimpleNamespace(chat_id=12345, deps=SimpleNamespace(bot_context=ctx))
    register_operator_commands(app, service)

    async def reply(command):
        update = DummyUpdate(text=f"/{command}")
        await _handler(app, command).callback(update, DummyContext())
        return update.effective_message.replies[-1]

    market = await reply("check_market")
    assert (
        "spot_price: 25654.0" in market
        and "futures_symbol: NFO:NIFTY26DECFUT" in market
    )
    assert "websocket_subscribed_tokens: 10" in market
    assert (
        "selected_ce_tick_age_ms: 0" in market
        and "selected_pe_tick_age_ms: 957" in market
    )
    latency = await reply("latency")
    assert "ws_last_tick_age_s: 0.5" in latency and "ws_last_pong_age_s: 0" in latency
    core = await reply("check_core")
    assert (
        "regime_current_state: trend" in core and "regime_raw_state: volatile" in core
    )
    assert "runner_running: OK" in core and "awaiting_orb_retest" in core
    execution = await reply("check_execution")
    assert (
        "Execution: BLOCKED" in execution
        and "bracket_manager_attached: OK" in execution
    )
    assert (
        "local_pending_orders: 0" in execution
        and "unresolved_terminal_prior_sessions: 24" in execution
    )
    assert "unresolved_terminal_this_session: 0" in execution
    assert "local_entry_precheck: unresolved_terminal_order" in await reply("diag")


@pytest.mark.asyncio
async def test_layer_reports_do_not_conflate_strategy_with_cached_precheck():
    app = FakeApp()
    ctx = SimpleNamespace(
        market_open=True,
        live_orders_armed=True,
        broker_ready=True,
        data_hard_ready=True,
        evaluation_ready=True,
        strategy_runner=SimpleNamespace(last_signal_reason="no_setup_valid_trigger"),
        order_manager=SimpleNamespace(
            read_entry_diagnostics=lambda: {
                "precheck": "unresolved_terminal_order",
                "precheck_available": True,
            }
        ),
    )
    register_operator_commands(
        app, SimpleNamespace(chat_id=12345, deps=SimpleNamespace(bot_context=ctx))
    )

    async def reply(command):
        update = DummyUpdate(text=f"/{command}")
        await _handler(app, command).callback(update, DummyContext())
        return update.effective_message.replies[-1]

    core = await reply("check_core")
    assert "last_strategy_gate_reason: no_setup_valid_trigger" in core
    assert "unresolved_terminal_order" not in core
    why = await reply("why")
    assert "final_reason: no_setup_valid_trigger" in why
    assert "local_entry_precheck: unresolved_terminal_order" in why
    assert "Execution: BLOCKED" in await reply("check_execution")


@pytest.mark.asyncio
async def test_execution_requires_cached_entry_verdict_and_keeps_pnl_separate():
    app = FakeApp()
    ctx = SimpleNamespace(
        live_orders_armed=True,
        broker_ready=True,
        data_hard_ready=True,
        evaluation_ready=True,
        order_manager=SimpleNamespace(),
        position_manager=SimpleNamespace(
            current_pnl_reconciliation_blocker=lambda: "pnl_baseline_uninitialized"
        ),
    )
    register_operator_commands(
        app, SimpleNamespace(chat_id=12345, deps=SimpleNamespace(bot_context=ctx))
    )

    async def reply():
        update = DummyUpdate(text="/check_execution")
        await _handler(app, "check_execution").callback(update, DummyContext())
        return update.effective_message.replies[-1]

    assert "Execution: WAIT" in await reply()
    ctx.order_manager.read_entry_diagnostics = lambda: {
        "precheck_available": True,
        "precheck": None,
    }
    result = await reply()
    assert "Execution: OK" in result
    assert "current_execution_blocker: none" in result
    assert "current_pnl_reconciliation_blocker: pnl_baseline_uninitialized" in result

    # A hard blocker reported by the canonical precheck must never be masked.
    ctx.order_manager.read_entry_diagnostics = lambda: {
        "precheck_available": True,
        "precheck": "pnl_baseline_uninitialized",
    }
    assert "Execution: BLOCKED" in await reply()


@pytest.mark.asyncio
async def test_guarded_vwap_confirmation_persists_only_flag_and_queues(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    from nifty_scalper_bot import superlite_admin_core
    from nifty_scalper_bot.ops import service_control

    env = tmp_path / "niftybot.env"
    env.write_text("ENABLE_LIVE=true\nEXECUTION_MODE=LIVE\nKEEP_ME=unchanged\n")
    monkeypatch.setattr(superlite_admin_core, "ENV_PATH", env)
    monkeypatch.setattr(superlite_admin_core, "ENV_CACHE", {"at": 0.0, "data": {}})
    monkeypatch.setenv("DEPLOYMENT_PLATFORM", "aws_lightsail")
    monkeypatch.delenv("ENABLE_GUARDED_VWAP_LIVE", raising=False)
    queued: list[str] = []
    monkeypatch.setattr(
        service_control,
        "queue_validated_restart",
        lambda: (
            queued.append("restart")
            or service_control.ControlResult(True, "restart_bot", "queued")
        ),
    )
    app = FakeApp()
    service = SimpleNamespace(chat_id=12345)
    register_operator_commands(app, service)  # type: ignore[arg-type]

    def message(
        text: str, *, user: int = 12345, chat_type: str = "private"
    ) -> DummyUpdate:
        update = DummyUpdate(text=text)
        update.effective_chat.type = chat_type
        update.effective_user = SimpleNamespace(id=user)
        return update

    async def invoke(command: str, update: DummyUpdate) -> str:
        await _handler(app, command).callback(update, DummyContext())  # type: ignore[arg-type]
        return update.effective_message.replies[-1]

    original = env.read_text()
    invalid = await invoke("guarded_vwap", message("/guarded_vwap maybe"))
    assert "Usage:" in invalid
    assert env.read_text() == original and not queued
    group = await invoke("guarded_vwap", message("/guarded_vwap on", chat_type="group"))
    assert "private" in group and not queued
    status = await invoke("guarded_vwap", message("/guarded_vwap"))
    assert "configured=true" in status
    request = await invoke("guarded_vwap", message("/guarded_vwap on"))
    code = re.search(r"/confirm guarded_vwap (\d{4})", request)
    assert code is not None
    assert env.read_text() == original and not queued
    wrong_user = await invoke(
        "confirm", message(f"/confirm guarded_vwap {code[1]}", user=987)
    )
    assert "private" in wrong_user and not queued
    bad_code = "0000"
    assert "mismatch" in await invoke(
        "confirm", message(f"/confirm guarded_vwap {bad_code}")
    )
    assert env.read_text() == original and not queued
    reply = await invoke("confirm", message(f"/confirm guarded_vwap {code[1]}"))
    assert "queued" in reply and "not yet" in reply
    assert env.read_text() == original + "ENABLE_GUARDED_VWAP_LIVE=true\n"
    assert queued == ["restart"]
    assert "No pending" in await invoke(
        "confirm", message(f"/confirm guarded_vwap {code[1]}")
    )
    assert queued == ["restart"]
    status = await invoke("guarded_vwap", message("/guarded_vwap"))
    assert "configured=true" in status and "effective=false" in status
    request = await invoke("guarded_vwap", message("/guarded_vwap off"))
    code = re.search(r"/confirm guarded_vwap (\d{4})", request)
    assert code is not None
    service._telegram_pending_confirmations["guarded_vwap"]["deadline"] = 0
    reply = await invoke("confirm", message(f"/confirm guarded_vwap {code[1]}"))
    assert "expired" in reply and queued == ["restart"]
    assert env.read_text().endswith("ENABLE_GUARDED_VWAP_LIVE=true\n")
    request = await invoke("guarded_vwap", message("/guarded_vwap off"))
    code = re.search(r"/confirm guarded_vwap (\d{4})", request)
    assert code is not None
    await invoke("confirm", message(f"/confirm guarded_vwap {code[1]}"))
    assert env.read_text().endswith("ENABLE_GUARDED_VWAP_LIVE=false\n")
    assert queued == ["restart", "restart"]


@pytest.mark.asyncio
async def test_guarded_vwap_config_failure_is_not_activation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    from nifty_scalper_bot import superlite_admin_core
    from nifty_scalper_bot.ops import service_control

    env = tmp_path / "niftybot.env"
    monkeypatch.setattr(superlite_admin_core, "ENV_PATH", env)
    monkeypatch.setattr(superlite_admin_core, "ENV_CACHE", {"at": 0.0, "data": {}})
    monkeypatch.setenv("DEPLOYMENT_PLATFORM", "aws_lightsail")
    app = FakeApp()
    service = SimpleNamespace(chat_id=12345)
    register_operator_commands(app, service)  # type: ignore[arg-type]

    async def invoke(text: str) -> str:
        update = DummyUpdate(text=text)
        update.effective_chat.type = "private"
        update.effective_user = SimpleNamespace(id=12345)
        await _handler(app, text.split()[0][1:]).callback(update, DummyContext())  # type: ignore[arg-type]
        return update.effective_message.replies[-1]

    assert "unavailable" in await invoke("/guarded_vwap on")
    assert not env.exists()
    env.write_text("ENABLE_LIVE=true\n")
    queued: list[str] = []

    def failed_write(updates: dict[str, str]) -> None:
        raise OSError("private file path")

    def failed_restart() -> service_control.ControlResult:
        queued.append("attempt")
        return service_control.ControlResult(False, "restart_bot", "trigger failed")

    monkeypatch.setattr(service_control, "queue_validated_restart", failed_restart)
    with monkeypatch.context() as patch:
        patch.setattr(superlite_admin_core, "write_env", failed_write)
        code = re.search(
            r"/confirm guarded_vwap (\d{4})", await invoke("/guarded_vwap on")
        )
        assert code is not None
        reply = await invoke(f"/confirm guarded_vwap {code[1]}")
        assert "not saved" in reply and "private file path" not in reply
        assert not queued
    code = re.search(r"/confirm guarded_vwap (\d{4})", await invoke("/guarded_vwap on"))
    assert code is not None
    reply = await invoke(f"/confirm guarded_vwap {code[1]}")
    assert "restart not confirmed" in reply
    assert env.read_text().endswith("ENABLE_GUARDED_VWAP_LIVE=true\n")
    assert queued == ["attempt"]
