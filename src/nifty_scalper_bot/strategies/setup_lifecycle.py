"""Canonical structural setup lifecycle observability.

Strategies own setup semantics; StrategyManager owns arbitration; Runner owns
structural execution validation; execution owners remain unchanged. This module
owns only the shared, bounded lifecycle record keyed by structural setup identity.
Snapshot terminal reasons count retained unique setups, not evaluation attempts.
Rotation expiry uses the active subscribed option universe, not the ATM pointer
alone, so an armed contract that remains subscribed is not closed as rotated.
"""

from __future__ import annotations

import threading
import time
from collections import Counter, OrderedDict
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any, Iterable, Mapping

from nifty_scalper_bot.utils.logging import get_logger

LOGGER = get_logger(__name__)


class SetupStage(StrEnum):
    ARMED = "SETUP_ARMED"
    CONFIRMING = "CONFIRMING"
    TRIGGER_QUALIFIED = "TRIGGER_QUALIFIED"
    MANAGER_QUALIFIED = "MANAGER_QUALIFIED"
    RUNNER_APPROVED = "RUNNER_APPROVED"
    TRADE_PLAN = "TRADE_PLAN"
    BROKER_ACCEPTED = "BROKER_ACCEPTED"
    INVALIDATED = "INVALIDATED"
    EXPIRED = "EXPIRED"
    CONTEXT_VETOED = "CONTEXT_VETOED"
    CONTRACT_REJECTED = "CONTRACT_REJECTED"
    RISK_REJECTED = "RISK_REJECTED"
    EXECUTION_REJECTED = "EXECUTION_REJECTED"


_TERMINAL = {
    SetupStage.BROKER_ACCEPTED,
    SetupStage.INVALIDATED,
    SetupStage.EXPIRED,
    SetupStage.CONTEXT_VETOED,
    SetupStage.CONTRACT_REJECTED,
    SetupStage.RISK_REJECTED,
    SetupStage.EXECUTION_REJECTED,
}
_RANK = {
    SetupStage.ARMED: 10,
    SetupStage.CONFIRMING: 20,
    SetupStage.TRIGGER_QUALIFIED: 30,
    SetupStage.MANAGER_QUALIFIED: 40,
    SetupStage.RUNNER_APPROVED: 50,
    SetupStage.TRADE_PLAN: 60,
    SetupStage.BROKER_ACCEPTED: 70,
}


@dataclass(slots=True)
class SetupLifecycleRecord:
    key: str
    setup_id: str
    strategy: str
    symbol: str
    side: str
    stage: str
    reason: str | None
    first_seen_ts: float
    updated_ts: float
    last_observed_ts: float | None = None
    transitions: int = 1


class SetupLifecycleRegistry:
    """Bounded in-process SSOT for setup-stage observability only."""

    def __init__(self, limit: int = 2048) -> None:
        self._limit = max(128, int(limit))
        self._lock = threading.RLock()
        self._records: OrderedDict[str, SetupLifecycleRecord] = OrderedDict()
        self._transition_counts: Counter[str] = Counter()
        self._last_transition_ts: dict[str, float] = {}

    @staticmethod
    def key(strategy: object, setup_id: object, side: object = "") -> str:
        strategy_key = str(strategy or "unknown").strip().lower()
        side_key = str(side or "").strip().upper()
        setup_key = str(setup_id or "").strip()
        return f"{strategy_key}:{side_key}:{setup_key}"

    def transition(
        self,
        stage: SetupStage | str,
        *,
        strategy: object,
        setup_id: object,
        symbol: object = "",
        side: object = "",
        reason: object = None,
    ) -> SetupLifecycleRecord | None:
        setup = str(setup_id or "").strip()
        if not setup:
            return None
        resolved = SetupStage(stage)
        key = self.key(strategy, setup, side)
        now = time.time()
        with self._lock:
            previous = self._records.get(key)
            if previous is not None:
                previous_stage = SetupStage(previous.stage)
                if previous_stage in _TERMINAL:
                    return previous
                previous_rank = _RANK.get(previous_stage, 0)
                next_rank = _RANK.get(resolved, previous_rank + 1)
                if resolved not in _TERMINAL and next_rank < previous_rank:
                    return previous
                if previous_stage == resolved:
                    # Repeated evaluations and changing explanations are not
                    # another transition through the same lifecycle stage.
                    # Preserve updated_ts for actual stage-change age, while
                    # tracking the most recent observation separately.
                    previous.last_observed_ts = now
                    previous.reason = str(reason) if reason not in (None, "") else None
                    self._records.move_to_end(key)
                    return previous
                first_seen = previous.first_seen_ts
                transitions = previous.transitions + 1
            else:
                first_seen = now
                transitions = 1
            record = SetupLifecycleRecord(
                key=key,
                setup_id=setup,
                strategy=str(strategy or "unknown"),
                symbol=str(symbol or ""),
                side=str(side or "").upper(),
                stage=resolved.value,
                reason=str(reason) if reason not in (None, "") else None,
                first_seen_ts=first_seen,
                updated_ts=now,
                last_observed_ts=now,
                transitions=transitions,
            )
            self._records[key] = record
            self._records.move_to_end(key)
            self._transition_counts[resolved.value] += 1
            self._last_transition_ts[resolved.value] = now
            while len(self._records) > self._limit:
                self._records.popitem(last=False)
        LOGGER.info(
            (
                "SETUP_LIFECYCLE stage=%s strategy=%s symbol=%s side=%s "
                "setup_id=%s reason=%s"
            ),
            resolved.value,
            record.strategy,
            record.symbol,
            record.side,
            record.setup_id,
            record.reason,
            extra={
                "event": "SETUP_LIFECYCLE",
                "setup_stage": resolved.value,
                "strategy": record.strategy,
                "symbol": record.symbol,
                "side": record.side,
                "setup_id": record.setup_id,
                "reason": record.reason,
            },
        )
        return record

    def expire_unselected_option_setups(
        self,
        selected_ce: str,
        selected_pe: str,
        active_option_symbols: Iterable[object] | None = None,
    ) -> int:
        """Close observability records for option contracts dropped from the basket.

        This registry is observational only: expiration must never cancel orders,
        invalidate strategy-native state or change any execution admission gate.
        An incomplete/invalid contract selection is not sufficient proof that an
        earlier setup has expired. A routine ATM pointer shift is also not proof:
        expiration requires the armed contract to be absent from the active
        subscribed option universe.
        """
        ce = str(selected_ce or "").strip()
        pe = str(selected_pe or "").strip()
        if (
            not ce.startswith("NFO:")
            or not ce.endswith("CE")
            or not pe.startswith("NFO:")
            or not pe.endswith("PE")
        ):
            return 0
        if active_option_symbols is None:
            return 0
        selected = {ce, pe}
        for raw in active_option_symbols:
            symbol = str(raw or "").strip()
            if symbol.startswith("NFO:") and symbol.endswith(("CE", "PE")):
                selected.add(symbol)
        if not selected:
            return 0
        expired = 0
        with self._lock:
            old_setups = [
                (record.strategy, record.setup_id, record.symbol, record.side)
                for record in self._records.values()
                if (
                    SetupStage(record.stage) not in _TERMINAL
                    and record.symbol.startswith("NFO:")
                    and record.symbol.endswith(("CE", "PE"))
                    and record.symbol not in selected
                )
            ]
            for strategy, setup_id, symbol, side in old_setups:
                result = self.transition(
                    SetupStage.EXPIRED,
                    strategy=strategy,
                    setup_id=setup_id,
                    symbol=symbol,
                    side=side,
                    reason="selected_option_contract_rotated",
                )
                if result is not None and result.stage == SetupStage.EXPIRED.value:
                    expired += 1
        return expired

    def snapshot(self) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            active = [
                asdict(item)
                for item in self._records.values()
                if SetupStage(item.stage) not in _TERMINAL
            ]
            terminal: Counter[str] = Counter()
            terminal_reasons: dict[str, Counter[str]] = {}
            for item in self._records.values():
                stage = SetupStage(item.stage)
                if stage not in _TERMINAL:
                    continue
                terminal[item.stage] += 1
                if stage is not SetupStage.BROKER_ACCEPTED:
                    terminal_reasons.setdefault(item.stage, Counter())[
                        item.reason or "unspecified"
                    ] += 1
            last_transition_ts = dict(self._last_transition_ts)
            # Each lifecycle key is one underlying strategy setup, regardless
            # of repeated option evaluations or manager veto observations.
            smc_wait_reasons = {
                "smc_independent_confirmation_missing",
                "capacity_retry_independent_confirmation_missing",
                "independent_confirmation_missing",
            }
            smc_waits: Counter[str] = Counter(
                str(item.reason)
                for item in self._records.values()
                if str(item.strategy).strip().upper() == "SMC"
                and item.stage == SetupStage.TRIGGER_QUALIFIED.value
                and item.reason in smc_wait_reasons
            )
            return {
                "active_count": len(active),
                "smc_confirmation_wait": {
                    "unique_active_setups": sum(smc_waits.values()),
                    "by_reason": dict(sorted(smc_waits.items())),
                },
                "active": active,
                "terminal_counts": dict(terminal),
                "retained_terminal_nonaccepted_counts_by_stage_reason": {
                    stage: dict(counts) for stage, counts in terminal_reasons.items()
                },
                "transition_counts": dict(self._transition_counts),
                "last_transition_ts": last_transition_ts,
                "last_transition_age_sec": {
                    stage: round(max(0.0, now - ts), 3)
                    for stage, ts in last_transition_ts.items()
                },
                "tracked_count": len(self._records),
            }


SETUP_LIFECYCLE = SetupLifecycleRegistry()


def transition_setup(
    stage: SetupStage | str,
    metadata: Mapping[str, Any] | None = None,
    *,
    strategy: object = "",
    setup_id: object = "",
    symbol: object = "",
    side: object = "",
    reason: object = None,
) -> SetupLifecycleRecord | None:
    payload = dict(metadata or {})
    return SETUP_LIFECYCLE.transition(
        stage,
        strategy=strategy or payload.get("strategy_name") or payload.get("strategy"),
        setup_id=(
            setup_id or payload.get("setup_id") or payload.get("setup_structure_id")
        ),
        symbol=symbol or payload.get("candidate_symbol") or payload.get("symbol"),
        side=(
            side
            or payload.get("contract_side")
            or payload.get("trade_side")
            or payload.get("side")
        ),
        reason=reason,
    )


__all__ = [
    "SETUP_LIFECYCLE",
    "SetupLifecycleRecord",
    "SetupLifecycleRegistry",
    "SetupStage",
    "transition_setup",
]
