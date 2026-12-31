"""Purpose: Rank NIFTY option candidates after execution and economic gates.

Responsibilities: Reuse canonical quote/spread and entry-policy decisions,
enforce premium/freshness limits, and rank by executable net economics using
only the remaining spread crossing when entry is already the executable ask.
Use the canonical contract lot resolver for both economic calculations.
Evaluate verified absolute levels only on their own contract.
Boundaries: Quote parsing and LIVE policy belong to execution.readiness
and config.entry_policy; risk approval and broker orders remain external.
Safety: Invalid quote proof, non-finite premium or unresolved LIVE lot size
cannot authorize an entry.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from math import isfinite
from typing import Any, Callable

from nifty_scalper_bot.config.entry_policy import resolve_entry_policy
from nifty_scalper_bot.config.env_utils import parse_int_env
from nifty_scalper_bot.execution.quote_readiness import (
    resolve_real_tick_count,
    resolve_tick_age_ms,
)
from nifty_scalper_bot.execution.readiness import resolve_quote_bid_ask_spread
from nifty_scalper_bot.risk.cost_model import (
    cost_half_spread_for_buy_entry,
    evaluate_net_reward_risk,
)
from nifty_scalper_bot.risk.expiry_gate import expiry_theta_block, midday_pause_block
from nifty_scalper_bot.risk.net_rr_gate import minimum_risk_distance_for_net_rr
from nifty_scalper_bot.utils.logging import get_logger, log_once_or_throttled
from nifty_scalper_bot.utils.symbols import normalize_symbol

LOGGER = get_logger(__name__)


def _float_env(name: str, default: float, *, minimum: float = 0.0) -> float:
    try:
        value = float(os.getenv(name, str(default)) or default)
    except (TypeError, ValueError, OverflowError):
        value = default
    if not isfinite(value):
        value = default
    return max(float(minimum), float(value))


@dataclass(slots=True)
class DataQualityResult:
    allowed: bool
    reasons: list[str]


@dataclass(slots=True)
class TradeCandidate:
    symbol: str
    side: str
    reasons: list[str]
    spread_pct: float | None
    tick_age_s: float | None
    premium: float | None
    atm_distance: int | None
    entry_price: float | None = None
    stop_loss: float | None = None
    target: float | None = None
    rr: float | None = None
    net_rr: float | None = None


class TradeCandidateSelector:
    def __init__(
        self,
        *,
        quality_mode: str = "normal",
        option_strike_window_each_side: int = 2,
        min_option_premium: float | None = None,
        max_option_premium: float | None = None,
        max_tick_age_s: float | None = None,
        max_option_spread_pct: float | None = None,
        require_real_ticks_last_60s: int | None = None,
        option_metrics_getter: Any | None = None,
        lot_size_resolver: Callable[[str], int] | None = None,
    ) -> None:
        self.quality_mode = quality_mode
        self.option_metrics_getter = (
            option_metrics_getter if callable(option_metrics_getter) else None
        )
        self._lot_size_resolver = lot_size_resolver
        self.option_strike_window_each_side = option_strike_window_each_side
        # EXECUTION policy: the binding premium floor. Owned by
        # config.entry_policy so it cannot drift from the evaluation floor.
        policy = resolve_entry_policy()
        self.min_option_premium = float(
            min_option_premium
            if min_option_premium is not None
            else policy.execution_min_premium
        )
        self.max_option_premium = float(
            max_option_premium if max_option_premium is not None else policy.max_premium
        )
        if not isfinite(self.min_option_premium) or self.min_option_premium <= 0:
            raise ValueError("min_option_premium must be finite and > 0")
        if (
            not isfinite(self.max_option_premium)
            or self.max_option_premium <= self.min_option_premium
        ):
            raise ValueError(
                "max_option_premium must be finite and > min_option_premium"
            )
        self.max_tick_age_s = max_tick_age_s
        self.max_option_spread_pct = max_option_spread_pct
        for label, limit, allow_zero in (
            ("max_tick_age_s", max_tick_age_s, False),
            ("max_option_spread_pct", max_option_spread_pct, True),
        ):
            if limit is not None:
                value = self._f(limit)
                if value is None or (value < 0 if allow_zero else value <= 0):
                    raise ValueError(f"{label} must be finite and valid")
        if require_real_ticks_last_60s is not None and (
            isinstance(require_real_ticks_last_60s, bool)
            or not isinstance(require_real_ticks_last_60s, int)
            or require_real_ticks_last_60s < 0
        ):
            raise ValueError("require_real_ticks_last_60s must be a nonnegative int")
        if (
            isinstance(option_strike_window_each_side, bool)
            or not isinstance(option_strike_window_each_side, int)
            or option_strike_window_each_side < 0
        ):
            raise ValueError("option_strike_window_each_side must be a nonnegative int")
        self.require_real_ticks_last_60s = require_real_ticks_last_60s
        self._last_rejects: dict[str, int] = {}
        # Contract, absolute stop/target and lot from this selection call only.
        # This is scheduling evidence, never an entry authorization.
        self._last_absolute_net_rr_rejection: tuple[str, float, float, int] | None = (
            None
        )
        self._candidate_reject_log_throttle_seconds = max(
            1.0, float(os.getenv("CANDIDATE_REJECT_LOG_THROTTLE_SECONDS", "120") or 120)
        )
        self._candidate_summary_log_throttle_seconds = max(
            1.0,
            float(os.getenv("CANDIDATE_SUMMARY_LOG_THROTTLE_SECONDS", "300") or 300),
        )

    def _log_reject(
        self,
        reason: str,
        symbol: str,
        *,
        throttle_key_parts: tuple[Any, ...],
        **fields: Any,
    ) -> None:
        key = "CANDIDATE_REJECTED:" + ":".join(str(part) for part in throttle_key_parts)
        log_once_or_throttled(
            LOGGER,
            key,
            f"CANDIDATE_REJECTED symbol={symbol} reason={reason} fields={fields}",
            interval_sec=self._candidate_reject_log_throttle_seconds,
            level=logging.INFO,
            extra={
                "event": "CANDIDATE_REJECTED",
                "symbol": symbol,
                "reason": reason,
                **fields,
            },
        )

    def _limits(self) -> tuple[float, float, int]:
        if self.quality_mode == "strict":
            return 3.0, 5.0, 2
        if self.quality_mode == "loose":
            return 7.0, 15.0, 1
        return 5.0, 10.0, 1

    def _effective_limits(self) -> tuple[float, float, int, bool]:
        max_spread, max_age, min_ticks = self._limits()
        if self.max_option_spread_pct is not None:
            max_spread = float(self.max_option_spread_pct)
        if self.max_tick_age_s is not None:
            max_age = float(self.max_tick_age_s)
        if self.require_real_ticks_last_60s is not None:
            min_ticks = int(self.require_real_ticks_last_60s)
        policy = resolve_entry_policy()
        is_live = policy.is_live
        if is_live:
            # The policy owner also defines the binding execution spread cap.
            max_spread = min(max_spread, policy.execution_max_spread_pct)
            max_age = min(
                max_age, _float_env("LIVE_CANDIDATE_MAX_TICK_AGE_S", 2.5, minimum=0.1)
            )
            min_ticks = max(
                min_ticks,
                parse_int_env(os.getenv("LIVE_CANDIDATE_MIN_REAL_TICKS_60S"), 2),
            )
        return max_spread, max_age, min_ticks, is_live

    def select_ranked_candidates(
        self,
        *,
        direction_bias: str,
        atm_strike: int,
        snapshots: list[dict[str, Any]],
        gross_rr: float = 2.0,
        absolute_bracket: tuple[str, float | None, float | None] | None = None,
    ) -> list[TradeCandidate]:
        self._last_absolute_net_rr_rejection = None
        blocked, gate_reason = expiry_theta_block()
        if not blocked:
            blocked, gate_reason = midday_pause_block()
        if blocked:
            self._last_rejects = {"entry_window_blocked": len(snapshots)}
            log_once_or_throttled(
                LOGGER,
                f"entry_window_blocked:{gate_reason}:{direction_bias}",
                (
                    "CANDIDATE_SELECTION_BLOCKED "
                    f"reason={gate_reason} direction={direction_bias} "
                    f"total={len(snapshots)}"
                ),
                interval_sec=self._candidate_summary_log_throttle_seconds,
                level=logging.INFO,
                extra={
                    "event": "CANDIDATE_SELECTION_BLOCKED",
                    "reason": gate_reason,
                    "direction": direction_bias,
                    "total": len(snapshots),
                },
            )
            return []

        max_spread, max_age, min_ticks, is_live = self._effective_limits()
        atm_value = self._f(atm_strike)
        rr_value = self._f(gross_rr)
        if (
            atm_value is None
            or atm_value <= 0
            or not atm_value.is_integer()
            or rr_value is None
            or rr_value <= 0
        ):
            self._last_rejects = {"invalid_selection_context": len(snapshots)}
            LOGGER.warning(
                "CANDIDATE_SELECTION_BLOCKED reason=invalid_selection_context"
            )
            return []
        atm_strike = int(atm_value)
        allow_ltp_only = (not is_live) and os.getenv(
            "ALLOW_LTP_ONLY_CANDIDATE", "false"
        ).lower() in {"1", "true", "yes", "on"}
        ranked: list[TradeCandidate] = []
        rejects = {
            "side_mismatch": 0,
            "atm_distance": 0,
            "invalid_strike": 0,
            "missing_bid_ask": 0,
            "live_bid_ask_required": 0,
            "premium_out_of_range": 0,
            "spread_too_wide": 0,
            "tick_stale": 0,
            "insufficient_ticks": 0,
            "invalid_rr": 0,
            "lot_size_unresolved": 0,
            "net_rr_insufficient": 0,
        }
        ltp_only_used = 0
        absolute_symbol = (
            normalize_symbol(absolute_bracket[0])
            if absolute_bracket is not None
            else ""
        )

        for s in snapshots:
            side = str(s.get("side") or s.get("option_type") or "").upper()
            symbol = str(s.get("symbol") or "")
            if side != direction_bias:
                rejects["side_mismatch"] += 1
                self._log_reject(
                    "side_mismatch",
                    symbol,
                    throttle_key_parts=("side_mismatch", symbol, side, direction_bias),
                    side=side,
                    expected_direction=direction_bias,
                )
                continue
            strike_value = self._f(s.get("strike"))
            if (
                strike_value is None
                or strike_value <= 0
                or not strike_value.is_integer()
            ):
                rejects["invalid_strike"] += 1
                self._log_reject(
                    "invalid_strike",
                    symbol,
                    throttle_key_parts=("invalid_strike", symbol),
                    strike=s.get("strike"),
                )
                continue
            strike = int(strike_value)
            atm_distance = abs(strike - atm_strike) // 50
            if atm_distance > self.option_strike_window_each_side:
                rejects["atm_distance"] += 1
                self._log_reject(
                    "atm_distance",
                    symbol,
                    throttle_key_parts=("atm_distance", symbol, strike, atm_strike),
                    strike=strike,
                    atm_strike=atm_strike,
                    atm_distance=atm_distance,
                    allowed_window=self.option_strike_window_each_side,
                )
                continue

            bid, ask, resolved_spread_pct, _quote_source = resolve_quote_bid_ask_spread(
                s
            )
            ltp = self._f(s.get("ltp"))
            has_bid_ask = bid is not None and ask is not None
            if is_live and not has_bid_ask:
                rejects["live_bid_ask_required"] += 1
                self._log_reject(
                    "live_bid_ask_required",
                    symbol,
                    throttle_key_parts=("live_bid_ask_required", symbol),
                    ltp=ltp,
                    bid=bid,
                    ask=ask,
                    quote_quality=s.get("quote_quality"),
                    ltp_only_fallback=bool(s.get("ltp_only_fallback")),
                )
                continue
            if ltp is None or ltp <= 0:
                rejects["missing_bid_ask"] += 1
                self._log_reject(
                    "missing_bid_ask",
                    symbol,
                    throttle_key_parts=("missing_bid_ask", symbol, "invalid_ltp"),
                    ltp=ltp,
                    bid=bid,
                    ask=ask,
                    quote_quality=s.get("quote_quality"),
                    ltp_only_fallback=bool(s.get("ltp_only_fallback")),
                    allow_ltp_only=allow_ltp_only,
                )
                continue

            premium = ltp
            # This selector is the execution-candidate gate.  The canonical
            # execution premium floor is binding here; dynamic widening belongs
            # only in the evaluation universe and must never manufacture an
            # execution-eligible contract below EntryPolicy.execution_min_premium.
            if premium < self.min_option_premium or premium > self.max_option_premium:
                rejects["premium_out_of_range"] += 1
                self._log_reject(
                    "premium_out_of_range",
                    symbol,
                    throttle_key_parts=(
                        "premium_out_of_range",
                        symbol,
                        int(self.min_option_premium),
                        int(self.max_option_premium),
                    ),
                    premium=premium,
                    min_option_premium=self.min_option_premium,
                    max_option_premium=self.max_option_premium,
                    ltp=ltp,
                    bid=bid,
                    ask=ask,
                    strike=strike,
                    atm=atm_strike,
                    atm_distance=atm_distance,
                )
                continue

            tick_age_ms = resolve_tick_age_ms(s)
            tick_age_s = None if tick_age_ms is None else tick_age_ms / 1000.0
            if tick_age_s is None or tick_age_s > max_age:
                rejects["tick_stale"] += 1
                self._log_reject(
                    "tick_stale",
                    symbol,
                    throttle_key_parts=("tick_stale", symbol, int(max_age)),
                    tick_age_s=tick_age_s,
                    tick_age_ms=tick_age_ms,
                    max_age_s=max_age,
                )
                continue
            real_ticks, real_ticks_derived = resolve_real_tick_count(
                s,
                tick_age_ms=tick_age_ms,
                max_age_ms=max_age * 1000.0,
                has_bid_ask=has_bid_ask,
            )
            if real_ticks < min_ticks:
                rejects["insufficient_ticks"] += 1
                self._log_reject(
                    "insufficient_ticks",
                    symbol,
                    throttle_key_parts=("insufficient_ticks", symbol, min_ticks),
                    real_ticks_last_60s=real_ticks,
                    real_tick_count_derived=real_ticks_derived,
                    min_ticks=min_ticks,
                )
                continue

            reasons = ["candidate_valid"]
            if real_ticks_derived:
                reasons.append("real_tick_count_derived_from_fresh_ms_quote")
            spread_pct: float | None = None
            if has_bid_ask:
                spread_pct = resolved_spread_pct
                if spread_pct is None or spread_pct > max_spread:
                    rejects["spread_too_wide"] += 1
                    self._log_reject(
                        "spread_too_wide",
                        symbol,
                        throttle_key_parts=(
                            "spread_too_wide",
                            symbol,
                            int(max_spread * 100),
                        ),
                        bid=bid,
                        ask=ask,
                        spread_pct=spread_pct,
                        max_spread_pct=max_spread,
                    )
                    continue
                entry = ask if (ask or 0.0) > 0 else ltp
            else:
                ltp_only_flag = (
                    bool(s.get("ltp_only_fallback"))
                    or str(s.get("quote_quality") or "").lower() == "ltp_only"
                )
                if not (allow_ltp_only and ltp_only_flag):
                    rejects["missing_bid_ask"] += 1
                    self._log_reject(
                        "missing_bid_ask",
                        symbol,
                        throttle_key_parts=("missing_bid_ask", symbol, "no_bidask"),
                        ltp=ltp,
                        bid=bid,
                        ask=ask,
                        quote_quality=s.get("quote_quality"),
                        ltp_only_fallback=ltp_only_flag,
                        allow_ltp_only=allow_ltp_only,
                    )
                    continue
                entry = ltp * 1.003
                ltp_only_used += 1
                reasons.append("ltp_only_fallback")

            # Use the same contract size as runner affordability and final sizing.
            # An unavailable LIVE resolver/result must not use a synthetic lot.
            lot_size: int | None = None
            try:
                if self._lot_size_resolver is not None:
                    lot_size = self._lot_size_resolver(symbol)
                elif not is_live:
                    lot_size = parse_int_env(os.getenv("NIFTY_LOT_SIZE"), 65)
            except Exception:
                lot_size = None
            if (
                isinstance(lot_size, bool)
                or not isinstance(lot_size, int)
                or lot_size <= 0
            ):
                rejects["lot_size_unresolved"] += 1
                self._log_reject(
                    "lot_size_unresolved",
                    symbol,
                    throttle_key_parts=("lot_size_unresolved", symbol),
                    resolver_available=self._lot_size_resolver is not None,
                )
                continue

            atr = self._f(s.get("atr_option")) or max(
                entry * 0.012, max((ask or 0.0) - (bid or 0.0), 0.0) * 1.5, 1.0
            )
            half_spread = (
                (((ask or 0.0) - (bid or 0.0)) / 2.0) if has_bid_ask else entry * 0.003
            )
            cost_half_spread = cost_half_spread_for_buy_entry(
                entry_price=entry,
                ask_price=ask if has_bid_ask else None,
                observed_half_spread=half_spread,
            )
            if (
                absolute_bracket is not None
                and absolute_symbol
                and normalize_symbol(symbol) == absolute_symbol
            ):
                sl = self._f(absolute_bracket[1])
                target = self._f(absolute_bracket[2])
                # Fixed technical levels must remain intact. The actual ask
                # must still lie strictly between them.
                if sl is None or target is None or not (0.0 < sl < entry < target):
                    rejects["invalid_rr"] += 1
                    self._log_reject(
                        "invalid_rr",
                        symbol,
                        throttle_key_parts=("invalid_rr", symbol, "absolute_bracket"),
                        entry=entry,
                        stop_loss=sl,
                        target=target,
                        detail="absolute_bracket_invalid",
                    )
                    continue
                s.pop("candidate_min_risk_distance", None)
                s["candidate_gross_rr"] = (target - entry) / (entry - sl)
                reasons.append("verified_absolute_bracket")
            else:
                strategy_rr = rr_value
                economic_floor = minimum_risk_distance_for_net_rr(
                    entry_price=entry,
                    gross_rr=strategy_rr,
                    quantity=lot_size,
                    half_spread=cost_half_spread,
                    maximum_distance=entry * 0.60,
                )
                if economic_floor is None:
                    rejects["net_rr_insufficient"] += 1
                    self._log_reject(
                        "net_rr_insufficient",
                        symbol,
                        throttle_key_parts=("net_rr_insufficient", symbol),
                        entry=entry,
                        gross_rr=strategy_rr,
                        detail="no_viable_distance",
                    )
                    continue
                s["candidate_min_risk_distance"] = float(economic_floor)
                s["candidate_gross_rr"] = float(strategy_rr)
                risk = max(atr * 0.8, entry * 0.08, 5.0)
                risk = max(min(18.0, max(4.0, risk)), economic_floor)
                sl = entry - risk
                if sl <= 0:
                    continue
                target = entry + strategy_rr * risk
            rr = (target - entry) / (entry - sl)
            if rr < 1.5:
                rejects["invalid_rr"] += 1
                self._log_reject(
                    "invalid_rr",
                    symbol,
                    throttle_key_parts=("invalid_rr", symbol),
                    entry=entry,
                    stop_loss=sl,
                    target=target,
                    rr=rr,
                    min_rr=1.5,
                )
                continue
            economics = evaluate_net_reward_risk(
                entry_price=entry,
                stop_price=sl,
                target_price=target,
                quantity=lot_size,
                half_spread=cost_half_spread,
            )
            if not economics.allowed:
                if (
                    absolute_symbol
                    and normalize_symbol(symbol) == absolute_symbol
                    and bid is not None
                    and ask is not None
                ):
                    self._last_absolute_net_rr_rejection = (
                        absolute_symbol,
                        sl,
                        target,
                        lot_size,
                    )
                rejects["net_rr_insufficient"] += 1
                self._log_reject(
                    "net_rr_insufficient",
                    symbol,
                    throttle_key_parts=("net_rr_insufficient", symbol),
                    entry=entry,
                    stop_loss=sl,
                    target=target,
                    net_rr=round(economics.net_rr, 2),
                    min_net_rr=economics.minimum,
                    target_cost=round(economics.target_cost.total, 2),
                    stop_cost=round(economics.stop_cost.total, 2),
                )
                continue
            reasons.append(f"net_rr_{economics.net_rr:.1f}x")

            dq = self.evaluate_data_quality(
                s,
                tick_age_ms=tick_age_ms,
                real_ticks=real_ticks,
                max_spread=max_spread,
                max_age=max_age,
                min_ticks=min_ticks,
            )
            if not dq.allowed:
                rejects["data_quality_rejected"] = (
                    rejects.get("data_quality_rejected", 0) + 1
                )
                self._log_reject(
                    "data_quality_rejected",
                    symbol,
                    throttle_key_parts=("data_quality_rejected", symbol),
                    reasons=dq.reasons,
                )
                continue
            ranked.append(
                TradeCandidate(
                    symbol=symbol,
                    side=side,
                    reasons=reasons,
                    spread_pct=spread_pct,
                    tick_age_s=tick_age_s,
                    premium=premium,
                    atm_distance=atm_distance,
                    entry_price=entry,
                    stop_loss=sl,
                    target=target,
                    rr=rr,
                    net_rr=economics.net_rr,
                )
            )

        # Rank only candidates that already passed the hard execution/economic
        # gates. Lexicographic ordering keeps heterogeneous evidence separate:
        # post-cost economics first, then tighter/fresher/nearer contracts.
        sorted_ranked = sorted(
            ranked,
            key=lambda c: (
                -(c.net_rr if c.net_rr is not None else float("-inf")),
                c.spread_pct if c.spread_pct is not None else float("inf"),
                c.tick_age_s if c.tick_age_s is not None else float("inf"),
                c.atm_distance if c.atm_distance is not None else 10**9,
            ),
        )
        self._last_rejects = dict(rejects)
        event_extra = {
            "event": "CANDIDATE_SELECTION_SUMMARY",
            "direction": direction_bias,
            "atm": atm_strike,
            "total": len(snapshots),
            "ranked": len(sorted_ranked),
            "rejects": rejects,
            "ltp_only_used": ltp_only_used,
        }
        if sorted_ranked:
            LOGGER.debug(
                "CANDIDATE_SELECTION_SUMMARY direction=%s atm=%s total=%s "
                "ranked=%s ltp_only_used=%s rejects=%s",
                direction_bias,
                atm_strike,
                len(snapshots),
                len(sorted_ranked),
                ltp_only_used,
                rejects,
                extra=event_extra,
            )
        else:
            log_once_or_throttled(
                LOGGER,
                f"candidate_summary_empty:{direction_bias}:{atm_strike}",
                (
                    "CANDIDATE_SELECTION_SUMMARY "
                    f"direction={direction_bias} atm={atm_strike} "
                    f"total={len(snapshots)} ranked=0 "
                    f"ltp_only_used={ltp_only_used} rejects={rejects}"
                ),
                interval_sec=self._candidate_summary_log_throttle_seconds,
                level=logging.INFO,
                extra=event_extra,
            )
        return sorted_ranked

    def select_best_candidate(
        self,
        *,
        underlying: str,
        direction_bias: str,
        atm_strike: int,
        snapshots: list[dict[str, Any]],
    ) -> TradeCandidate | None:
        ranked = self.select_ranked_candidates(
            direction_bias=direction_bias, atm_strike=atm_strike, snapshots=snapshots
        )
        return ranked[0] if ranked else None

    def evaluate_data_quality(
        self,
        snapshot: dict[str, Any],
        *,
        tick_age_ms: float | None = None,
        real_ticks: int | None = None,
        max_spread: float | None = None,
        max_age: float | None = None,
        min_ticks: int | None = None,
    ) -> DataQualityResult:
        """Evaluate canonical quote evidence as independent boolean gates."""
        default_spread, default_age, default_ticks, _ = self._effective_limits()
        max_spread = default_spread if max_spread is None else float(max_spread)
        max_age = default_age if max_age is None else float(max_age)
        min_ticks = default_ticks if min_ticks is None else int(min_ticks)
        reasons: list[str] = []

        if tick_age_ms is None:
            tick_age_ms = resolve_tick_age_ms(snapshot)
        tick_age = None if tick_age_ms is None else tick_age_ms / 1000.0
        if tick_age is None or tick_age > max_age:
            reasons.append("tick_stale")

        bid, ask, resolved_spread_pct, _quote_source = resolve_quote_bid_ask_spread(
            snapshot
        )
        has_bid_ask = bid is not None and ask is not None
        if not has_bid_ask:
            reasons.append("missing_bid_ask")
        else:
            if resolved_spread_pct is None or resolved_spread_pct > max_spread:
                reasons.append("spread_too_wide")

        if real_ticks is None:
            real_ticks, _ = resolve_real_tick_count(
                snapshot,
                tick_age_ms=tick_age_ms,
                max_age_ms=max_age * 1000.0,
                has_bid_ask=has_bid_ask,
            )
        if real_ticks < min_ticks:
            reasons.append("insufficient_ticks")
        return DataQualityResult(
            allowed=not reasons,
            reasons=reasons or ["data_quality_ok"],
        )

    @staticmethod
    def _f(v: Any) -> float | None:
        try:
            number = float(v)
        except (TypeError, ValueError, OverflowError):
            return None
        return number if isfinite(number) else None


__all__ = ["DataQualityResult", "TradeCandidate", "TradeCandidateSelector"]
