"""Purpose: Strategy-aware, executable-bid profit protection for open brackets.

Responsibilities: Assess continuation by independent premium/underlying/fresh
futures-volume evidence; classify original entry setup subtype from provenance;
calculate cost-adjusted, monotonic stops from fresh full-size bids, spread,
fresh futures quotes and timestamped completed futures-volume candles; preserve
the original FINAL_TP for VWAP mean-reversion entries.
Interface: assess_continuation, tighten_adaptive_profit_lock and
tighten_verified_tier_fallback provide independent continuation evidence,
one optional full-depth-verified trailing stop per tick, with verified
live tiers used only when adaptive is disabled, and strict broker-confirmed
canonical synchronization; the private
_trace_adaptive_no_ratchet helper emits bounded, reason-coded diagnostics and
retains a bounded per-position skip summary when an observed bid or explicitly
labeled LTP-only proxy crosses 0.6R (neither proves executable quantity).
_exit_strategy_family, _verified_futures_volume_ratio and
_adaptive_cost_per_unit resolve the entry thesis, independent completed
futures volume and uncapped round-trip fee estimates.
Ownership: BoundBracketManager selects ONE optional trailing algorithm per
tick. The canonical BracketManager alone modifies exchange stop orders and
owns hard SL, TP1, time-stop, pending exits, reconciliation and final fills.
Safety: Stale, nonfinite, future-dated or contradictory bid/depth/futures
quotes cannot authorize STRONG continuation or adaptive ratcheting. LIVE
adaptive quotes must agree with the canonical protected-tick bid/ask;
option and futures confirmation require validated aware exchange-event
provenance AND fresh receipt time, never receipt-only freshness. Adaptive proposals
remain virtual until the canonical broker orderbook confirms the intended
stop order and geometry. A recorded trigger is NOT an orderbook-confirmed
stop or guaranteed fill. A LIVE final-target extension also requires a
quantity-matched, verified exchange stop covering its new profit-lock floor.
No broker calls or competing exchange-stop owner are introduced here.
Evidence comes from the already-wired IndicatorEngine and market-data cache.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import nullcontext, suppress
from dataclasses import dataclass
from datetime import datetime, timezone
import logging
import math
import os
import statistics
import time
from typing import Any

from nifty_scalper_bot.config.regime_ontology import MarketRegime, normalize_regime
from nifty_scalper_bot.core.active_basket import active_contract_selection_from_basket

LOGGER = logging.getLogger("nifty_scalper_bot.execution.market_aware_profit_extension")
_TICK_SIZE = 0.05

_OPTION_INDICATORS = (
    "ltp",
    "price",
    "close",
    "exchange_vwap",
    "session_vwap",
    "vwap",
    "ema_fast",
    "ema_9",
    "ema_slow",
    "ema_21",
    "adx",
    "atr",
    "volume",
    "avg_volume",
    "volume_ratio",
)
_CONTEXT_INDICATORS = (
    *_OPTION_INDICATORS,
    "futures_volume_ratio",
    "direction_bias",
    "underlying_direction_bias",
    "underlying_direction_confidence",
    "direction_confidence",
    "regime",
    "market_regime",
    "context_age_seconds",
)


@dataclass(frozen=True, slots=True)
class ContinuationDecision:
    """Read-only continuation assessment for one open option position."""

    extend: bool
    evidence_count: int
    positive: tuple[str, ...]
    negative: tuple[str, ...]
    critical_block: bool
    snapshot: Mapping[str, Any]


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def adaptive_profit_lock_enabled(manager: Any) -> bool:
    """Enable canonical adaptive trailing in real broker LIVE by default.

    Explicit operator false disables it immediately for subsequent evaluations.
    Paper, shadow, offline replay and unknown broker states remain opt-in.
    """
    override = os.getenv("ADAPTIVE_PROFIT_LOCK_ENABLED")
    if override is not None:
        return _env_bool("ADAPTIVE_PROFIT_LOCK_ENABLED", False)
    live_checker = getattr(manager, "_is_live_execution", None)
    if not callable(live_checker):
        return False
    try:
        return bool(live_checker())
    except Exception:  # noqa: BLE001 - unknown broker mode fails closed
        return False


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return float(default)


def _as_float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _positive(value: Any) -> float | None:
    parsed = _as_float(value)
    return parsed if parsed is not None and parsed > 0 else None


def _round_tick(value: float) -> float:
    return round(round(float(value) / _TICK_SIZE) * _TICK_SIZE, 2)


def _mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    items = getattr(value, "items", None)
    if callable(items):
        with suppress(Exception):
            return dict(items())
    return {}


def _quote(manager: Any, symbol: str) -> dict[str, Any]:
    source = getattr(manager, "_market_data", None)
    if source is None:
        return {}
    for name in ("get_quote", "get_latest_tick", "get_tick", "get_ltp_snapshot"):
        getter = getattr(source, name, None)
        if not callable(getter):
            continue
        try:
            value = (
                getter(symbol, allow_pull=False)
                if name == "get_quote"
                else getter(symbol)
            )
        except TypeError:
            with suppress(Exception):
                value = getter(symbol)
                mapped = _mapping(value)
                if mapped:
                    return mapped
            continue
        except Exception:
            continue
        mapped = _mapping(value)
        if mapped:
            return mapped
    return {}


def _indicator_snapshot(
    manager: Any, symbol: str, names: Sequence[str]
) -> dict[str, Any]:
    engine = getattr(manager, "_indicator_engine", None)
    getter = getattr(engine, "get_indicators", None)
    if not callable(getter):
        return {}
    try:
        return _mapping(getter(symbol, list(names)))
    except Exception as exc:  # noqa: BLE001 - missing context must fail closed
        LOGGER.debug(
            "PROFIT_CONTEXT_INDICATORS_UNAVAILABLE symbol=%s error=%s", symbol, exc
        )
        return {}


def _field(payload: Mapping[str, Any], *names: str) -> float | None:
    for name in names:
        value = _positive(payload.get(name))
        if value is not None:
            return value
    return None


def _raw_float(payload: Mapping[str, Any], *names: str) -> float | None:
    for name in names:
        value = _as_float(payload.get(name))
        if value is not None:
            return value
    return None


def _active_basket(manager: Any) -> Any | None:
    source = getattr(manager, "_market_data", None)
    candidates = [
        source,
        getattr(source, "market_data_manager", None),
        getattr(source, "_mdm", None),
    ]
    for candidate in candidates:
        if candidate is None:
            continue
        getter = getattr(candidate, "get_active_contract_basket", None)
        if callable(getter):
            with suppress(Exception):
                basket = getter()
                if basket is not None:
                    return basket
        for attr in ("_active_contract_basket", "active_contract_basket"):
            basket = getattr(candidate, attr, None)
            if basket is not None:
                return basket
    return None


def _selection(manager: Any):
    return active_contract_selection_from_basket(_active_basket(manager))


def _market_metric(
    manager: Any, symbol: str, kind: str, quote: Mapping[str, Any]
) -> float | None:
    source = getattr(manager, "_market_data", None)
    method_names = {
        "oi": ("get_oi",),
        "iv": ("get_iv", "get_implied_volatility"),
    }
    for method_name in method_names.get(kind, ()):
        getter = getattr(source, method_name, None)
        if callable(getter):
            with suppress(Exception):
                value = _positive(getter(symbol))
                if value is not None:
                    return value
    aliases = {
        "oi": ("oi", "open_interest"),
        "iv": ("iv", "implied_volatility"),
    }
    return _field(quote, *aliases.get(kind, (kind,)))


def _greeks(manager: Any, symbol: str) -> dict[str, Any]:
    source = getattr(manager, "_market_data", None)
    getter = getattr(source, "get_greeks", None)
    if callable(getter):
        with suppress(Exception):
            return _mapping(getter(symbol))
    return {}


def _chain_pcr(manager: Any) -> float | None:
    selection = _selection(manager)
    symbols = list(selection.option_symbols or ())[:24]
    if not symbols:
        for symbol in (selection.selected_ce, selection.selected_pe):
            if symbol:
                symbols.append(symbol)
    ce_oi = 0.0
    pe_oi = 0.0
    for symbol in symbols:
        normalized = str(symbol or "").upper()
        if not normalized.endswith(("CE", "PE")):
            continue
        quote = _quote(manager, normalized)
        oi = _market_metric(manager, normalized, "oi", quote)
        if oi is None:
            continue
        if normalized.endswith("CE"):
            ce_oi += oi
        else:
            pe_oi += oi
    if ce_oi <= 0 or pe_oi <= 0:
        return None
    return pe_oi / ce_oi


def _quote_age_seconds(
    quote: Mapping[str, Any], *, require_exchange_time: bool = False
) -> float | None:
    """Require fresh exchange-time evidence; never replace it with receipt time.

    MDM normalizes broker-local naive exchange datetimes into an aware
    canonical timestamp and labels its verified source. Prefer that proven
    canonical field to reinterpreting the raw naive datetime as UTC.
    """
    canonical = quote.get("timestamp")
    source = str(quote.get("timestamp_source") or "").strip().lower()
    exchange_sources = {
        "exchange_timestamp",
        "last_trade_time",
        "last_traded_time",
        "last_trade_timestamp",
        "exchange_update_time",
        "last_price_time",
    }
    authoritative: str | datetime | None = None
    if quote.get("source_timestamp_valid") is True and source in exchange_sources:
        if isinstance(canonical, datetime) and canonical.tzinfo is not None:
            authoritative = canonical
        elif isinstance(canonical, str):
            with suppress(ValueError, TypeError):
                stamp = datetime.fromisoformat(canonical.replace("Z", "+00:00"))
                if stamp.tzinfo is not None:
                    authoritative = canonical
    if require_exchange_time and authoritative is None:
        return None
    raw = authoritative or (
        quote.get("exchange_timestamp")
        or quote.get("timestamp")
        or quote.get("received_at")
    )
    if raw is None:
        return None
    try:
        if isinstance(raw, datetime):
            stamp = raw if raw.tzinfo else raw.replace(tzinfo=timezone.utc)
            age = (
                datetime.now(timezone.utc) - stamp.astimezone(timezone.utc)
            ).total_seconds()
        elif isinstance(raw, (int, float)):
            timestamp = float(raw)
            if not math.isfinite(timestamp):
                return None
            seconds = timestamp / 1000.0 if timestamp > 1e12 else timestamp
            age = time.time() - seconds
        else:
            stamp = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=timezone.utc)
            age = (
                datetime.now(timezone.utc) - stamp.astimezone(timezone.utc)
            ).total_seconds()
        # Never classify a nonfinite or future-dated quote as fresh.
        # Tolerate up to one second of exchange/host clock skew.
        if not math.isfinite(age) or age < -1.0:
            return None
        return max(0.0, age)
    except (TypeError, ValueError, OSError, OverflowError):
        return None


def _spread_pct(quote: Mapping[str, Any]) -> float | None:
    bid = _field(quote, "bid", "best_bid", "bid_price")
    ask = _field(quote, "ask", "best_ask", "ask_price")
    if bid is None or ask is None or ask < bid:
        return None
    mid = (bid + ask) / 2.0
    return ((ask - bid) / mid) * 100.0 if mid > 0 else None


def _option_momentum(manager: Any, symbol: str) -> float | None:
    ticks = getattr(manager, "_recent_ticks", {}).get(symbol)
    if ticks is None or len(ticks) < 5:
        return None
    try:
        first = float(ticks[-5])
        last = float(ticks[-1])
    except (TypeError, ValueError, IndexError):
        return None
    if first <= 0:
        return None
    return ((last - first) / first) * 100.0


def _side_alignment(
    option_symbol: str, price: float | None, reference: float | None
) -> int:
    if price is None or reference is None:
        return 0
    bullish = str(option_symbol).upper().endswith("CE")
    if bullish:
        return 1 if price > reference else -1 if price < reference else 0
    return 1 if price < reference else -1 if price > reference else 0


def _ema_alignment(option_symbol: str, payload: Mapping[str, Any]) -> int:
    fast = _field(payload, "ema_fast", "ema_9", "ema9")
    slow = _field(payload, "ema_slow", "ema_21", "ema21")
    if fast is None or slow is None:
        return 0
    bullish = str(option_symbol).upper().endswith("CE")
    if bullish:
        return 1 if fast > slow else -1 if fast < slow else 0
    return 1 if fast < slow else -1 if fast > slow else 0


def _record_evidence(
    label: str,
    supportive: bool,
    *,
    positive: list[str],
    negative: list[str],
) -> None:
    """Record one observed continuation fact without numeric weighting."""
    (positive if supportive else negative).append(label)


def capture_entry_market_baseline(manager: Any, bracket: Any) -> bool:
    """Persist entry-time OI/IV/volume/chain baselines for later comparisons."""
    provenance = getattr(bracket, "trade_provenance", None)
    if not isinstance(provenance, dict):
        provenance = dict(provenance or {}) if isinstance(provenance, Mapping) else {}
        bracket.trade_provenance = provenance
    if provenance.get("profit_extension_baseline_captured"):
        return False

    quote = _quote(manager, str(bracket.symbol))
    indicators = _indicator_snapshot(manager, str(bracket.symbol), _OPTION_INDICATORS)
    oi = _market_metric(manager, str(bracket.symbol), "oi", quote)
    iv = _market_metric(manager, str(bracket.symbol), "iv", quote)
    volume = _field(quote, "volume", "volume_traded") or _field(indicators, "volume")
    chain_pcr = _chain_pcr(manager)
    greeks = _greeks(manager, str(bracket.symbol))

    if oi is not None:
        provenance["profit_extension_entry_oi"] = oi
    if iv is not None:
        provenance["profit_extension_entry_iv"] = iv
    if volume is not None:
        provenance["profit_extension_entry_volume"] = volume
    if chain_pcr is not None:
        provenance["profit_extension_entry_chain_pcr"] = chain_pcr
    delta = _as_float(greeks.get("delta"))
    if delta is not None:
        provenance["profit_extension_entry_delta"] = delta
    provenance["profit_extension_baseline_captured"] = True
    provenance["profit_extension_policy_version"] = 1
    return True


def assess_continuation(manager: Any, bracket: Any, ltp: float) -> ContinuationDecision:
    """Assess continuation using explicit evidence contracts, not weighted values."""

    def empty(reason: str) -> ContinuationDecision:
        return ContinuationDecision(False, 0, (), (), False, {"reason": reason})

    if not _env_bool("MARKET_AWARE_PROFIT_EXTENSION_ENABLED", True):
        return empty("disabled")
    if str(getattr(bracket, "side", "BUY") or "BUY").upper() != "BUY":
        return empty("non_long_option")
    symbol = str(getattr(bracket, "symbol", "") or "").upper()
    if not symbol.endswith(("CE", "PE")):
        return empty("non_option")

    quote = _quote(manager, symbol)
    option = _indicator_snapshot(manager, symbol, _OPTION_INDICATORS)
    selection = _selection(manager)
    spot_symbol = "NSE:NIFTY"
    future_symbol = str(selection.futures_symbol or "")
    spot = _indicator_snapshot(manager, spot_symbol, _CONTEXT_INDICATORS)
    future = (
        _indicator_snapshot(manager, future_symbol, _CONTEXT_INDICATORS)
        if future_symbol
        else {}
    )
    spot_quote = _quote(manager, spot_symbol)
    future_quote = _quote(manager, future_symbol) if future_symbol else {}

    positive: list[str] = []
    negative: list[str] = []
    evidence_count = 0
    critical_block = False

    momentum = _option_momentum(manager, symbol)
    if momentum is not None:
        evidence_count += 1
        if momentum >= 0.20:
            _record_evidence(
                "premium_momentum",
                True,
                positive=positive,
                negative=negative,
            )
        elif momentum <= -0.15:
            _record_evidence(
                "premium_momentum_reversal",
                False,
                positive=positive,
                negative=negative,
            )

    premium_vwap = _field(option, "exchange_vwap", "session_vwap", "vwap")
    if premium_vwap is not None:
        evidence_count += 1
        _record_evidence(
            "premium_vwap_hold" if ltp >= premium_vwap else "premium_vwap_lost",
            ltp >= premium_vwap,
            positive=positive,
            negative=negative,
        )

    fast = _field(option, "ema_fast", "ema_9", "ema9")
    slow = _field(option, "ema_slow", "ema_21", "ema21")
    if fast is not None and slow is not None:
        evidence_count += 1
        _record_evidence(
            "premium_ema_support" if fast >= slow else "premium_ema_weak",
            fast >= slow,
            positive=positive,
            negative=negative,
        )

    adx = _raw_float(option, "adx")
    if adx is not None:
        evidence_count += 1
        if adx >= 20.0:
            _record_evidence(
                "premium_adx",
                True,
                positive=positive,
                negative=negative,
            )
        elif adx < 15.0:
            _record_evidence(
                "premium_adx_weak",
                False,
                positive=positive,
                negative=negative,
            )

    volume = _field(quote, "volume", "volume_traded") or _field(option, "volume")
    avg_volume = _field(option, "avg_volume")
    volume_ratio = _raw_float(option, "volume_ratio")
    provenance = getattr(bracket, "trade_provenance", {})
    provenance = provenance if isinstance(provenance, Mapping) else {}
    entry_volume = _positive(provenance.get("profit_extension_entry_volume"))
    if volume_ratio is None and volume is not None:
        reference = avg_volume or entry_volume
        if reference is not None and reference > 0:
            volume_ratio = volume / reference
    if volume_ratio is not None:
        evidence_count += 1
        if volume_ratio >= 1.20:
            _record_evidence(
                "premium_volume_expansion",
                True,
                positive=positive,
                negative=negative,
            )
        elif volume_ratio <= 0.70:
            _record_evidence(
                "premium_volume_fade",
                False,
                positive=positive,
                negative=negative,
            )

    current_oi = _market_metric(manager, symbol, "oi", quote)
    entry_oi = _positive(provenance.get("profit_extension_entry_oi"))
    oi_change_pct = None
    if current_oi is not None and entry_oi is not None:
        evidence_count += 1
        oi_change_pct = ((current_oi - entry_oi) / entry_oi) * 100.0
        if oi_change_pct >= 5.0 and (momentum is None or momentum >= 0):
            _record_evidence(
                "option_oi_build_with_price",
                True,
                positive=positive,
                negative=negative,
            )

    current_iv = _market_metric(manager, symbol, "iv", quote)
    entry_iv = _positive(provenance.get("profit_extension_entry_iv"))
    iv_change_pct = None
    if current_iv is not None and entry_iv is not None:
        evidence_count += 1
        iv_change_pct = ((current_iv - entry_iv) / entry_iv) * 100.0
        if iv_change_pct >= 3.0:
            _record_evidence(
                "iv_support",
                True,
                positive=positive,
                negative=negative,
            )
        elif iv_change_pct <= -5.0:
            _record_evidence(
                "iv_crush",
                False,
                positive=positive,
                negative=negative,
            )

    greeks = _greeks(manager, symbol)
    delta = _as_float(greeks.get("delta"))
    if delta is not None:
        evidence_count += 1
        if 0.35 <= abs(delta) <= 0.85:
            _record_evidence(
                "responsive_delta",
                True,
                positive=positive,
                negative=negative,
            )

    spread_pct = _spread_pct(quote)
    if spread_pct is not None:
        evidence_count += 1
        if spread_pct <= 1.0:
            _record_evidence(
                "executable_spread",
                True,
                positive=positive,
                negative=negative,
            )
        elif spread_pct > _env_float("PROFIT_EXTENSION_MAX_SPREAD_PCT", 1.5):
            _record_evidence(
                "wide_spread",
                False,
                positive=positive,
                negative=negative,
            )
            critical_block = True

    quote_age = _quote_age_seconds(quote)
    if quote_age is not None:
        evidence_count += 1
        if quote_age > _env_float("PROFIT_EXTENSION_QUOTE_MAX_AGE_SEC", 3.0):
            _record_evidence(
                "held_quote_stale",
                False,
                positive=positive,
                negative=negative,
            )
            critical_block = True

    context_votes = 0
    context_available = 0
    for payload, live_quote in ((spot, spot_quote), (future, future_quote)):
        if not payload and not live_quote:
            continue
        price = _field(live_quote, "ltp", "last_price", "price") or _field(
            payload, "ltp", "price", "close"
        )
        vwap = _field(payload, "exchange_vwap", "session_vwap", "vwap")
        alignment = _side_alignment(symbol, price, vwap)
        if price is not None and vwap is not None:
            context_available += 1
            context_votes += alignment
    if context_available:
        evidence_count += 1
        if context_votes == context_available:
            _record_evidence(
                "underlying_vwap_alignment",
                True,
                positive=positive,
                negative=negative,
            )
        elif context_votes <= -context_available:
            _record_evidence(
                "underlying_vwap_conflict",
                False,
                positive=positive,
                negative=negative,
            )

    ema_votes = [
        _ema_alignment(symbol, payload) for payload in (spot, future) if payload
    ]
    ema_votes = [vote for vote in ema_votes if vote != 0]
    if ema_votes:
        evidence_count += 1
        if all(vote > 0 for vote in ema_votes):
            _record_evidence(
                "underlying_ema_alignment",
                True,
                positive=positive,
                negative=negative,
            )
        elif all(vote < 0 for vote in ema_votes):
            _record_evidence(
                "underlying_ema_conflict",
                False,
                positive=positive,
                negative=negative,
            )

    future_quote_age = _quote_age_seconds(future_quote)
    futures_volume_ratio, futures_bar_age = _verified_futures_volume_ratio(
        manager, future_symbol, future_quote
    )
    futures_volume_verified = futures_volume_ratio is not None
    # The ratio is based on a completed, timestamped futures bar and *earlier*
    # completed bars from the current active contract. Repeated option ticks,
    # premium volume, or stale futures candles cannot synthesize confirmation.
    if futures_volume_ratio is not None:
        evidence_count += 1
        if futures_volume_ratio >= 1.10:
            _record_evidence(
                "futures_volume_confirmation",
                True,
                positive=positive,
                negative=negative,
            )
        elif futures_volume_ratio <= 0.80:
            _record_evidence(
                "futures_volume_fade",
                False,
                positive=positive,
                negative=negative,
            )
    direction_bias = str(
        future.get("direction_bias")
        or future.get("underlying_direction_bias")
        or spot.get("direction_bias")
        or spot.get("underlying_direction_bias")
        or ""
    ).upper()
    direction_conf = _raw_float(
        future,
        "underlying_direction_confidence",
        "direction_confidence",
    ) or _raw_float(spot, "underlying_direction_confidence", "direction_confidence")
    if (
        direction_bias in {"CE", "PE"}
        and direction_conf is not None
        and direction_conf >= 0.55
    ):
        evidence_count += 1
        aligned = direction_bias == symbol[-2:]
        _record_evidence(
            (
                "underlying_direction_context"
                if aligned
                else "underlying_direction_conflict"
            ),
            aligned,
            positive=positive,
            negative=negative,
        )
        if not aligned:
            critical_block = True

    regime = normalize_regime(
        future.get("regime")
        or future.get("market_regime")
        or spot.get("regime")
        or spot.get("market_regime")
    )
    if regime is not MarketRegime.UNKNOWN:
        evidence_count += 1
        if regime is MarketRegime.TREND and direction_bias == symbol[-2:]:
            _record_evidence(
                "trend_regime",
                True,
                positive=positive,
                negative=negative,
            )
        elif regime in {MarketRegime.RANGE, MarketRegime.LOW_ACTIVITY}:
            _record_evidence(
                "nontrend_regime",
                False,
                positive=positive,
                negative=negative,
            )

    current_pcr = _chain_pcr(manager)
    entry_pcr = _positive(provenance.get("profit_extension_entry_chain_pcr"))
    pcr_change_pct = None
    if current_pcr is not None:
        evidence_count += 1
        if entry_pcr is not None:
            pcr_change_pct = ((current_pcr - entry_pcr) / entry_pcr) * 100.0
        if symbol.endswith("CE") and (
            current_pcr >= 1.05
            or (pcr_change_pct is not None and pcr_change_pct >= 3.0)
        ):
            _record_evidence(
                "chain_put_support",
                True,
                positive=positive,
                negative=negative,
            )
        elif symbol.endswith("PE") and (
            current_pcr <= 0.95
            or (pcr_change_pct is not None and pcr_change_pct <= -3.0)
        ):
            _record_evidence(
                "chain_call_pressure",
                True,
                positive=positive,
                negative=negative,
            )

    min_evidence = max(1, int(_env_float("MARKET_AWARE_PROFIT_MIN_EVIDENCE", 4.0)))
    premium_support = any(
        item in positive
        for item in ("premium_momentum", "premium_vwap_hold", "premium_ema_support")
    )
    underlying_support = any(
        item in positive
        for item in (
            "underlying_vwap_alignment",
            "underlying_ema_alignment",
            "underlying_direction_context",
        )
    )
    activity_support = bool(
        futures_volume_verified and "futures_volume_confirmation" in positive
    )
    should_extend = bool(
        not critical_block
        and evidence_count >= min_evidence
        and premium_support
        and underlying_support
        and activity_support
        and len(positive) >= 4
        and len(negative) <= 1
    )
    snapshot = {
        "momentum_pct": momentum,
        "volume_ratio": volume_ratio,
        "oi_change_pct": oi_change_pct,
        "iv_change_pct": iv_change_pct,
        "spread_pct": spread_pct,
        "quote_age_s": quote_age,
        "futures_volume_ratio": futures_volume_ratio,
        "futures_volume_verified": futures_volume_verified,
        "future_quote_age_s": future_quote_age,
        "futures_bar_age_s": futures_bar_age,
        "regime": regime or None,
        "direction_bias": direction_bias or None,
        "direction_confidence": direction_conf,
        "chain_pcr": current_pcr,
        "chain_pcr_change_pct": pcr_change_pct,
        "future_symbol": future_symbol or None,
        "premium_support": premium_support,
        "underlying_support": underlying_support,
        "activity_support": activity_support,
    }
    return ContinuationDecision(
        extend=should_extend,
        evidence_count=evidence_count,
        positive=tuple(positive),
        negative=tuple(negative),
        critical_block=critical_block,
        snapshot=snapshot,
    )


def _cached_assessment(manager: Any, bracket: Any, ltp: float) -> ContinuationDecision:
    now = time.monotonic()
    cache_seconds = max(0.0, _env_float("PROFIT_EXTENSION_CONTEXT_CACHE_SEC", 0.75))
    previous_at = _as_float(getattr(bracket, "_profit_extension_assessed_mono", None))
    previous = getattr(bracket, "_profit_extension_decision", None)
    previous_ltp = _as_float(getattr(bracket, "_profit_extension_assessed_ltp", None))
    if (
        previous_at is not None
        and isinstance(previous, ContinuationDecision)
        and (now - previous_at) <= cache_seconds
        and previous_ltp is not None
        and abs(previous_ltp - ltp) <= max(_TICK_SIZE, abs(ltp) * 0.002)
    ):
        return previous
    decision = assess_continuation(manager, bracket, ltp)
    bracket._profit_extension_assessed_mono = now
    bracket._profit_extension_assessed_ltp = float(ltp)
    bracket._profit_extension_decision = decision
    return decision


def _initial_risk(bracket: Any) -> float:
    entry = _positive(getattr(bracket, "entry_price", None))
    initial_sl = _positive(
        getattr(bracket, "initial_sl_trigger_price", None)
        or getattr(bracket, "sl_trigger_price", None)
    )
    if entry is None or initial_sl is None:
        return 0.0
    return abs(entry - initial_sl)


def _mfe_points(bracket: Any, ltp: float) -> float:
    entry = float(getattr(bracket, "entry_price", 0.0) or 0.0)
    if str(getattr(bracket, "side", "BUY")).upper() == "BUY":
        return max(
            0.0,
            max(float(getattr(bracket, "highest_ltp", entry) or entry), ltp) - entry,
        )
    return max(
        0.0, entry - min(float(getattr(bracket, "lowest_ltp", entry) or entry), ltp)
    )


def _cost_floor(manager: Any, bracket: Any) -> float:
    getter = getattr(manager, "_breakeven_cost_per_unit", None)
    if callable(getter):
        with suppress(Exception):
            return max(0.0, float(getter(bracket) or 0.0))
    return 0.0


def _protected_profit_floor(manager: Any, bracket: Any) -> bool:
    entry = float(getattr(bracket, "entry_price", 0.0) or 0.0)
    current_sl = float(getattr(bracket, "sl_trigger_price", 0.0) or 0.0)
    cost = _cost_floor(manager, bracket)
    if entry <= 0 or current_sl <= 0:
        return False
    side = str(getattr(bracket, "side", "BUY")).upper()
    required = max(cost, _TICK_SIZE)
    virtual_protected = (
        current_sl >= entry + required - 1e-9
        if side == "BUY"
        else current_sl <= entry - required + 1e-9
    )
    if not virtual_protected:
        return False
    live_probe = getattr(manager, "_is_live_execution", None)
    try:
        live = bool(live_probe()) if callable(live_probe) else False
    except Exception:  # noqa: BLE001 - unknown broker mode cannot prove protection
        return False
    stop_id = getattr(bracket, "exchange_stop_order_id", None)
    if live and not stop_id:
        return False
    # The canonical orderbook verifier owns this state. A submitted or
    # modified stop is not verified merely because its local price is stored.
    if stop_id:
        if getattr(bracket, "exchange_stop_degraded_reason", None):
            return False
        if live:
            try:
                held = int(getattr(bracket, "remaining_quantity", 0) or 0)
                covered = int(getattr(bracket, "exchange_stop_quantity", 0) or 0)
            except (TypeError, ValueError, OverflowError):
                return False
            if held <= 0 or covered != held:
                return False
        broker_stop = _positive(getattr(bracket, "exchange_stop_trigger_price", None))
        if broker_stop is None:
            return False
        return (
            broker_stop >= entry + required - 1e-9
            if side == "BUY"
            else broker_stop <= entry - required + 1e-9
        )
    return True


def _ratchet_stop(
    manager: Any, bracket: Any, candidate: float, ltp: float, *, reason: str
) -> bool:
    current = float(getattr(bracket, "sl_trigger_price", 0.0) or 0.0)
    side = str(getattr(bracket, "side", "BUY") or "BUY").upper()
    candidate = _round_tick(candidate)
    if side == "BUY":
        candidate = min(candidate, _round_tick(ltp - _TICK_SIZE))
        if candidate <= current or candidate >= ltp:
            return False
    else:
        candidate = max(candidate, _round_tick(ltp + _TICK_SIZE))
        if current > 0 and candidate >= current:
            return False
        if candidate <= ltp:
            return False

    validator = getattr(manager, "_is_trail_candidate_allowed", None)
    if callable(validator):
        try:
            if not bool(validator(bracket, candidate, ltp)):
                return False
        except Exception as exc:  # noqa: BLE001 - do not bypass stop validation
            LOGGER.warning(
                "PROFIT_RATCHET_VALIDATOR_FAILED symbol=%s error_type=%s",
                getattr(bracket, "symbol", ""),
                type(exc).__name__,
            )
            return False

    lock = getattr(manager, "_lock", None)
    context = lock if hasattr(lock, "__enter__") else nullcontext()
    with context:
        current = float(getattr(bracket, "sl_trigger_price", 0.0) or 0.0)
        if side == "BUY" and candidate <= current:
            return False
        if side != "BUY" and current > 0 and candidate >= current:
            return False
        bracket.sl_trigger_price = candidate
        bracket.updated_at = time.time()
        bracket.last_trail_price = float(ltp)
        bracket.trail_revision = int(getattr(bracket, "trail_revision", 0) or 0) + 1
        live_probe = getattr(manager, "_is_live_execution", None)
        if reason == "adaptive_profit_lock" and callable(live_probe) and live_probe():
            config = getattr(bracket, "trailing_config", None)
            if isinstance(config, dict):
                config["_adaptive_profit_pending_confirmation"] = {
                    "order_id": str(
                        getattr(bracket, "exchange_stop_order_id", "") or ""
                    ),
                    "stop": candidate,
                }

    LOGGER.info(
        "MARKET_AWARE_PROFIT_FLOOR_RATCHET symbol=%s old_sl=%.2f new_sl=%.2f ltp=%.2f reason=%s",
        getattr(bracket, "symbol", ""),
        current,
        candidate,
        ltp,
        reason,
        extra={
            "event": "MARKET_AWARE_PROFIT_FLOOR_RATCHET",
            "symbol": getattr(bracket, "symbol", ""),
            "old_sl": current,
            "new_sl": candidate,
            "ltp": ltp,
            "reason": reason,
        },
    )
    # The virtual stop is not the broker's resting stop. Commit the virtual
    # ratchet first, then synchronize through BracketManager's single broker
    # modification authority without holding its state lock over network I/O.
    synchronizer = getattr(manager, "_sync_exchange_protective_stop", None)
    if callable(synchronizer):
        synchronizer(bracket)
    return True


def extend_final_target_if_supported(
    manager: Any,
    bracket: Any,
    ltp: float,
    final_action: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Return original FINAL_TP action unless a protected strong winner can run."""
    action = dict(final_action)
    if str(action.get("type") or "") != "FINAL_TP":
        return action
    # VWAP mean-reversion takes profit at its thesis target; converting its
    # successful reversion into a breakout trade changes the entry contract.
    if _exit_strategy_family(bracket) in {"MEAN_REVERSION", "VWAP_RECLAIM"}:
        return action
    if not _env_bool("MARKET_AWARE_PROFIT_EXTENSION_ENABLED", True):
        return action

    risk = _initial_risk(bracket)
    entry = float(getattr(bracket, "entry_price", 0.0) or 0.0)
    if risk <= 0 or entry <= 0 or not _protected_profit_floor(manager, bracket):
        return action

    side = str(getattr(bracket, "side", "BUY") or "BUY").upper()
    current_target = float(getattr(bracket, "tp_trigger_price", 0.0) or 0.0)
    max_r = max(1.0, _env_float("PROFIT_EXTENSION_MAX_R", 4.0))
    max_target = entry + risk * max_r if side == "BUY" else entry - risk * max_r
    at_cap = (
        current_target >= max_target - (_TICK_SIZE / 2)
        if side == "BUY"
        else current_target <= max_target + (_TICK_SIZE / 2)
    )
    if at_cap:
        return action

    decision = _cached_assessment(manager, bracket, ltp)
    if not decision.extend:
        return action

    step_r = max(0.25, _env_float("PROFIT_EXTENSION_STEP_R", 0.75))
    candidate_target = (
        current_target + risk * step_r
        if side == "BUY"
        else current_target - risk * step_r
    )
    if side == "BUY":
        new_target = min(candidate_target, max_target)
        if new_target <= current_target + (_TICK_SIZE / 2):
            return action
    else:
        new_target = max(candidate_target, max_target)
        if new_target >= current_target - (_TICK_SIZE / 2):
            return action
    new_target = _round_tick(new_target)

    mfe = _mfe_points(bracket, ltp)
    lock_fraction = min(
        0.90,
        max(0.0, _env_float("PROFIT_EXTENSION_LOCK_FRACTION", 0.50)),
    )
    cost = _cost_floor(manager, bracket)
    protected_points = max(cost, mfe * lock_fraction)
    candidate_sl = (
        entry + protected_points if side == "BUY" else entry - protected_points
    )

    old_sl = float(getattr(bracket, "sl_trigger_price", 0.0) or 0.0)
    old_target = current_target
    stop_changed = _ratchet_stop(
        manager,
        bracket,
        candidate_sl,
        ltp,
        reason="strong_continuation_extension",
    )

    # An optional virtual ratchet cannot defer an already-triggered FINAL_TP
    # until the canonical stop owner has confirmed the new profit floor at
    # the exchange. A failed/ambiguous modify retains the original exit.
    live_probe = getattr(manager, "_is_live_execution", None)
    try:
        live = bool(live_probe()) if callable(live_probe) else False
    except Exception:  # noqa: BLE001
        return action
    if live:
        broker_stop = _positive(getattr(bracket, "exchange_stop_trigger_price", None))
        required_stop = _round_tick(candidate_sl)
        locked = broker_stop is not None and (
            broker_stop >= required_stop - (_TICK_SIZE / 2)
            if side == "BUY"
            else broker_stop <= required_stop + (_TICK_SIZE / 2)
        )
        if not locked or not _protected_profit_floor(manager, bracket):
            return action

    lock = getattr(manager, "_lock", None)
    context = lock if hasattr(lock, "__enter__") else nullcontext()
    with context:
        bracket.tp_trigger_price = new_target
        bracket.updated_at = time.time()
        provenance = getattr(bracket, "trade_provenance", None)
        if not isinstance(provenance, dict):
            provenance = (
                dict(provenance or {}) if isinstance(provenance, Mapping) else {}
            )
            bracket.trade_provenance = provenance
        provenance.setdefault("profit_extension_original_tp", old_target)
        provenance["profit_extension_count"] = (
            int(provenance.get("profit_extension_count", 0) or 0) + 1
        )
        provenance["profit_extension_last_evidence_count"] = decision.evidence_count
        provenance["profit_extension_last_positive"] = list(decision.positive)
        provenance["profit_extension_last_negative"] = list(decision.negative)
        provenance["profit_extension_last_snapshot"] = dict(decision.snapshot)
        provenance["profit_extension_last_target"] = new_target
        provenance["profit_extension_last_sl"] = float(
            getattr(bracket, "sl_trigger_price", old_sl) or old_sl
        )
        provenance["profit_extension_last_at"] = time.time()

    saver = getattr(manager, "save_state", None)
    if callable(saver):
        with suppress(Exception):
            saver()
    notifier = getattr(manager, "_notify_event", None)
    payload = {
        "symbol": getattr(bracket, "symbol", ""),
        "evidence_count": decision.evidence_count,
        "old_tp": round(old_target, 2),
        "new_tp": round(new_target, 2),
        "old_sl": round(old_sl, 2),
        "new_sl": round(
            float(getattr(bracket, "sl_trigger_price", old_sl) or old_sl),
            2,
        ),
        "stop_changed": stop_changed,
        "positive": list(decision.positive),
        "negative": list(decision.negative),
    }
    LOGGER.info(
        "PROFIT_TARGET_EXTENDED symbol=%s evidence=%s old_tp=%.2f "
        "new_tp=%.2f old_sl=%.2f new_sl=%.2f",
        payload["symbol"],
        decision.evidence_count,
        old_target,
        new_target,
        old_sl,
        float(getattr(bracket, "sl_trigger_price", old_sl) or old_sl),
        extra={"event": "PROFIT_TARGET_EXTENDED", **payload},
    )
    if callable(notifier):
        with suppress(Exception):
            notifier("PROFIT_TARGET_EXTENDED", payload)
    return None


def _adaptive_positive_env(name: str, default: float, cap: float) -> float:
    """Bound experimental monetary tolerances even under malformed env input."""
    value = _as_float(os.getenv(name))
    if value is None:
        value = default
    return min(cap, max(0.0, value))


def _trace_adaptive_no_ratchet(
    manager: Any, bracket: Any, reason: str, *, quote: Mapping[str, Any] | None = None
) -> None:
    """Bounded diagnosis of a skipped 0.6R trail; never changes exit eligibility.

    A fresh protected-tick bid is evidence of price, NOT a whole-lot fill.
    An unmatched book bid or LTP-only threshold is labeled as diagnostic
    context only. No diagnostic can relax any adaptive or broker gate.
    """
    try:
        entry = _positive(getattr(bracket, "entry_price", None))
        initial = _positive(getattr(bracket, "initial_sl_trigger_price", None))
        symbol = str(getattr(bracket, "symbol", ""))
        if entry is None or initial is None or initial >= entry or not symbol:
            return
        now_wall = time.time()
        config = getattr(bracket, "trailing_config", None)
        if not isinstance(config, dict):
            return
        now_mono = time.monotonic()
        previous = _as_float(config.get("_adaptive_last_skip_trace_mono"))
        if previous is not None and 0 <= now_mono - previous < 8.0:
            return

        cached_quotes = getattr(manager, "_exit_quotes", None)
        cached = (
            cached_quotes.get(symbol) if isinstance(cached_quotes, Mapping) else None
        )
        cached_bid = (
            _positive(cached[0])
            if isinstance(cached, (tuple, list)) and len(cached) >= 3
            else None
        )
        seen_at = (
            _as_float(cached[2])
            if isinstance(cached, (tuple, list)) and len(cached) >= 3
            else None
        )
        protected_bid = (
            cached_bid
            if cached_bid is not None
            and seen_at is not None
            and 0 <= now_wall - seen_at <= 3.0
            else None
        )
        book = _mapping(quote) if quote is not None else _quote(manager, symbol)
        live_probe = getattr(manager, "_is_live_execution", None)
        live = bool(live_probe()) if callable(live_probe) else False
        book_age = _quote_age_seconds(book, require_exchange_time=live)
        book_bid = (
            _positive(book.get("bid"))
            if book_age is not None and book_age <= 3.0
            else None
        )
        bid = protected_bid if protected_bid is not None else book_bid
        observed_price = bid or _positive(getattr(bracket, "last_ltp", None))
        if observed_price is None or observed_price < entry + 0.60 * (entry - initial):
            return
        source = (
            "protected_tick_bid"
            if protected_bid is not None
            else (
                "unmatched_book_bid"
                if book_bid is not None
                else "ltp_only_not_executable"
            )
        )
        config["_adaptive_last_skip_trace_mono"] = now_mono
        depth = book.get("depth")
        buys = depth.get("buy") if isinstance(depth, Mapping) else None
        first = buys[0] if isinstance(buys, list) and buys else {}
        qty = _as_float(first.get("quantity")) if isinstance(first, Mapping) else None
        received = book.get("received_at")
        received_age = (
            _quote_age_seconds({"received_at": received})
            if received is not None
            else None
        )
        if reason in {
            "full_size_quote_unqualified",
            "fallback_full_depth_unavailable",
        }:
            if not book:
                gate = "no_cached_quote"
            elif book_age is None:
                gate = "unverified_or_invalid_exchange_timestamp"
            elif book_age > _adaptive_positive_env(
                "ADAPTIVE_PROFIT_QUOTE_MAX_AGE_SEC", 3.0, 5.0
            ):
                gate = "stale_event_timestamp"
            elif not isinstance(depth, Mapping):
                gate = "missing_depth"
            elif not isinstance(buys, list) or not buys:
                gate = "empty_bid_levels"
            elif qty is None:
                gate = "missing_bid_quantity"
            elif qty < int(getattr(bracket, "remaining_quantity", 0) or 0):
                gate = "undersized_top_bid"
            elif _positive(first.get("price")) is None:
                gate = "invalid_top_bid"
            elif _positive(book.get("ask")) is None:
                gate = "missing_ask"
            elif (_spread_pct(book) or 0.0) > _adaptive_positive_env(
                "ADAPTIVE_PROFIT_MAX_SPREAD_PCT", 1.5, 2.0
            ):
                gate = "excessive_spread"
            else:
                gate = "book_mismatch_or_other"
            reason = f"{reason}:{gate}"
        if protected_bid is None:
            reason = f"{reason}:protected_tick_bid_missing"
        # The original 20 Nov logs could not distinguish a policy not
        # evaluated from a price-only quote rejected at a specific gate.
        # Keep bounded evidence in the existing bracket state so the final
        # broker-ledger outcome preserves the decision even after log rotation.
        reason_counts = config.get("_adaptive_skip_reasons")
        if not isinstance(reason_counts, dict):
            reason_counts = {}
            config["_adaptive_skip_reasons"] = reason_counts
        key = reason if reason in reason_counts or len(reason_counts) < 12 else "other"
        try:
            count = int(reason_counts.get(key, 0) or 0)
        except (TypeError, ValueError, OverflowError):
            count = 0
        reason_counts[key] = min(10000, max(0, count) + 1)
        config["_adaptive_last_skip_reason"] = reason
        config["_adaptive_last_skip_bid"] = round(bid, 2) if bid is not None else None
        config["_adaptive_last_skip_evidence_source"] = source
        config["_adaptive_last_skip_at"] = round(now_wall, 3)
        LOGGER.warning(
            "ADAPTIVE_PROFIT_LOCK_SKIP symbol=%s reason=%s "
            "observed_bid=%s observed_mfe_r=%.3f evidence_source=%s "
            "top_bid_quantity_sufficient=%s top_bid_qty=%s required_qty=%s "
            "book_bid=%s book_age_s=%s received_age_s=%s "
            "quote_source=%s spread_pct=%s broker_stop_trigger=%s "
            "quote_version=%s timestamp_source=%s exchange_time_valid=%s",
            symbol,
            reason,
            bid,
            (observed_price - entry) / (entry - initial),
            source,
            bool(
                qty is not None
                and qty >= int(getattr(bracket, "remaining_quantity", 0) or 0) > 0
            ),
            qty,
            int(getattr(bracket, "remaining_quantity", 0) or 0),
            book.get("bid"),
            book_age,
            received_age,
            book.get("source"),
            _spread_pct(book),
            getattr(bracket, "exchange_stop_trigger_price", None),
            book.get("quote_update_version"),
            book.get("timestamp_source"),
            book.get("source_timestamp_valid"),
            extra={
                "event": "ADAPTIVE_PROFIT_LOCK_SKIP",
                "reason": reason,
                "symbol": symbol,
            },
        )
    except Exception:  # noqa: BLE001 - telemetry must never affect protection
        return


def _adaptive_executable_bid(
    manager: Any, bracket: Any
) -> tuple[float, float, dict[str, Any]] | None:
    """Require recent FULL-size bid depth, not last-trade-price excursions."""
    symbol = str(getattr(bracket, "symbol", ""))
    quote = _quote(manager, symbol)
    live_probe = getattr(manager, "_is_live_execution", None)
    live = bool(live_probe()) if callable(live_probe) else False
    age = _quote_age_seconds(quote, require_exchange_time=live)
    max_age = _adaptive_positive_env("ADAPTIVE_PROFIT_QUOTE_MAX_AGE_SEC", 3.0, 5.0)
    if age is None or age > max_age:
        return None
    depth = quote.get("depth")
    if not isinstance(depth, Mapping):
        return None
    buys = depth.get("buy")
    if not isinstance(buys, list) or not buys or not isinstance(buys[0], Mapping):
        return None
    bid = _positive(buys[0].get("price"))
    visible = _as_float(buys[0].get("quantity"))
    ask = _positive(quote.get("ask"))
    quantity = int(getattr(bracket, "remaining_quantity", 0) or 0)
    if (
        bid is None
        or ask is None
        or visible is None
        or quantity <= 0
        or visible < quantity
        or ask < bid
    ):
        return None
    spread = ask - bid
    top_bid = _positive(quote.get("bid"))
    if top_bid is not None and abs(top_bid - bid) > max(0.10, spread * 1.5):
        return None
    if spread / ((bid + ask) / 2) * 100 > _adaptive_positive_env(
        "ADAPTIVE_PROFIT_MAX_SPREAD_PCT", 1.5, 2.0
    ):
        return None

    # WS arrival may publish a later FULL book before the serial protection
    # callback evaluates its earlier tick. LIVE adaptive protection must use
    # the same fresh bid/ask seen by the canonical bracket exit owner.
    if live:
        current_books = getattr(manager, "_exit_quotes", None)
        current = (
            current_books.get(symbol) if isinstance(current_books, Mapping) else None
        )
        if not isinstance(current, (tuple, list)) or len(current) < 3:
            return None
        current_bid = _positive(current[0])
        current_ask = _positive(current[1])
        captured_at = _as_float(current[2])
        if (
            current_bid is None
            or current_ask is None
            or captured_at is None
            or not 0 <= time.time() - captured_at <= max_age
            or abs(current_bid - bid) > _TICK_SIZE / 2
            or abs(current_ask - ask) > _TICK_SIZE / 2
        ):
            return None
    return bid, spread, quote


def _exit_strategy_family(bracket: Any) -> str:
    """Use the actual frozen setup subtype; VWAPPro itself is not a thesis."""
    provenance = getattr(bracket, "trade_provenance", {})
    proof = provenance if isinstance(provenance, Mapping) else {}
    setup = str(proof.get("setup_name") or "").strip().lower()
    strategy_raw = (
        proof.get("strategy_name")
        or proof.get("strategy")
        or getattr(bracket, "tag", None)
        or ""
    )
    strategy = str(strategy_raw).strip().lower()
    if "failed_breakout" in setup or "failed-breakout" in setup:
        return "REVERSAL"
    if (
        setup == "session_vwap_reentry_live"
        or "mean_reversion" in setup
        or "mean-reversion" in setup
        or strategy in {"rangevwapreclaim", "range_vwap_reclaim"}
    ):
        return "MEAN_REVERSION"
    if setup in {
        "vwap_trend_pullback_retest",
        "vwap_reclaim_momentum",
        "vwap_continuation",
    }:
        return "TREND_CONTINUATION"
    if setup.startswith("vwap_") or strategy == "vwappro":
        # A simple premium VWAP reclaim/penetration is not automatically a
        # confirmed trend breakout, nor is it a return-to-value exit.
        return "VWAP_RECLAIM"
    if "liquidity_sweep" in setup or any(token in strategy for token in ("smc", "orb")):
        return "TREND_CONTINUATION"
    return "UNCLASSIFIED"


def _adaptive_cost_per_unit(manager: Any, bracket: Any, bid: float) -> float | None:
    """Conservative full round-trip fee model; never use a capped fee as net P&L."""
    existing = _cost_floor(manager, bracket)
    entry = _positive(getattr(bracket, "entry_price", None))
    quantity = int(getattr(bracket, "remaining_quantity", 0) or 0)
    if existing <= 0 or entry is None or quantity <= 0:
        return None
    try:
        from nifty_scalper_bot.risk.cost_model import estimate_round_trip_cost

        modeled = estimate_round_trip_cost(
            entry_price=entry, exit_price=bid, quantity=quantity
        )
        actual_model = _positive(getattr(modeled, "cost_per_unit", None))
    except Exception:  # noqa: BLE001 - missing fees must block net-profit claims
        return None
    return max(existing, actual_model) if actual_model is not None else None


def _verified_futures_volume_ratio(
    manager: Any, symbol: str, quote: Mapping[str, Any]
) -> tuple[float | None, float | None]:
    """Return volume from a recent completed futures bar, never provisional data.

    An independently fresh WS futures quote proves the contract is active; an
    unambiguous completed historical bar supplies the volume numerator and
    earlier completed bars supply the denominator. Generic runtime direction
    context ages do NOT certify the volume source's candle time.
    """
    quote_age = _quote_age_seconds(quote, require_exchange_time=True)
    received_age = _quote_age_seconds({"received_at": quote.get("received_at")})
    if (
        not symbol
        or quote_age is None
        or quote_age > 3.0
        or received_age is None
        or received_age > 3.0
    ):
        return None, None
    getter = getattr(getattr(manager, "_indicator_engine", None), "get_history", None)
    if not callable(getter):
        return None, None
    try:
        bars = getter(symbol, count=22, field="bars")
    except Exception:  # noqa: BLE001 - no inference from absent history
        return None, None
    if not isinstance(bars, (list, tuple)):
        return None, None
    completed: list[tuple[float, float]] = []
    for bar in bars:
        if not isinstance(bar, Mapping):
            continue
        if bar.get("is_complete") is not True or bar.get("is_provisional") is True:
            continue
        volume = _as_float(bar.get("volume"))
        age = _quote_age_seconds({"timestamp": bar.get("timestamp")})
        if volume is not None and volume >= 0 and age is not None:
            completed.append((age, volume))
    if len(completed) < 6:
        return None, None
    bar_age, current_volume = completed[-1]
    # Candle timestamps may be the minute OPEN; last completed one-minute
    # candle can legitimately be 60-120 seconds old at the next observation.
    if bar_age > 150.0 or current_volume <= 0:
        return None, bar_age
    # The first bars after the open must not borrow yesterday's volumes as
    # today's baseline. Previous completed bars must precede this bar and be
    # recent enough to belong to the same active intraday observation window.
    earlier = [volume for age, volume in completed[-21:-1] if bar_age < age <= 1800.0]
    if len(earlier) < 5:
        return None, bar_age
    average = sum(earlier) / len(earlier)
    if average <= 0:
        return None, bar_age
    return current_volume / average, bar_age


def _adaptive_continuation_state(decision: ContinuationDecision, bracket: Any) -> str:
    """Count premium, underlying and *verified futures* activity only once each."""
    positives = set(decision.positive)
    negatives = set(decision.negative)
    strategy = _exit_strategy_family(bracket)
    premium_support = bool(
        positives & {"premium_momentum", "premium_vwap_hold", "premium_ema_support"}
    )
    underlying_support = bool(
        positives
        & {
            "underlying_vwap_alignment",
            "underlying_ema_alignment",
            "underlying_direction_context",
        }
    )
    # Option momentum and option volume share an information source and must
    # not count as two independent votes for a STRONG trend continuation.
    futures_verified = decision.snapshot.get("futures_volume_verified") is True
    activity_support = futures_verified and "futures_volume_confirmation" in positives
    premium_conflict = bool(
        negatives
        & {
            "premium_momentum_reversal",
            "premium_vwap_lost",
            "premium_ema_weak",
            "premium_adx_weak",
            "premium_volume_fade",
        }
    )
    underlying_conflict = bool(
        negatives
        & {
            "underlying_vwap_conflict",
            "underlying_ema_conflict",
            "underlying_direction_conflict",
        }
    )
    activity_conflict = futures_verified and "futures_volume_fade" in negatives
    provenance = getattr(bracket, "trade_provenance", {})
    provenance = provenance if isinstance(provenance, Mapping) else {}
    entry_invalid = any(
        isinstance(provenance.get(key), Mapping)
        and provenance[key].get("passed") is False
        for key in ("direction_contract", "setup_contract", "confirmation_contract")
    )
    regime = normalize_regime(decision.snapshot.get("regime"))
    # RANGE is not evidence of a failed mean-reversion or failed-breakout
    # thesis. It *is* adverse to an explicitly trend-continuation setup.
    invalid_regime = regime in {
        MarketRegime.RANGE,
        MarketRegime.LOW_ACTIVITY,
    } and strategy in {"TREND_CONTINUATION", "UNCLASSIFIED"}
    if (
        entry_invalid
        or underlying_conflict
        or sum((premium_conflict, underlying_conflict, activity_conflict)) >= 2
        or invalid_regime
    ):
        return "WEAK"
    # Keep a VWAP trade's original reversion target; do not widen its trail
    # merely because the option premium and the index both show momentum.
    # Unknown entry provenance must not earn a wider trend-continuation trail.
    if strategy in {"MEAN_REVERSION", "VWAP_RECLAIM", "UNCLASSIFIED"}:
        return "NORMAL"
    if (
        regime is MarketRegime.TREND
        and premium_support
        and underlying_support
        and activity_support
        and not decision.critical_block
    ):
        return "STRONG"
    return "NORMAL"


def tighten_adaptive_profit_lock(manager: Any, bracket: Any, ltp: float) -> bool:
    """Propose one cost-aware, quality-scaled giveback stop from executable bids.

    Only the canonical BracketManager can submit the resulting modification.
    Enabled by default for verified broker-live execution, with an explicit
    ADAPTIVE_PROFIT_LOCK_ENABLED=false operator override.
    """
    if not adaptive_profit_lock_enabled(manager):
        return False
    if (
        str(getattr(bracket, "side", "")).upper() != "BUY"
        or not bool(getattr(bracket, "trailing_enabled", True))
        or not bool(getattr(bracket, "active", True))
        or getattr(bracket, "exit_pending", False)
        or getattr(bracket, "exit_executed", False)
        or getattr(bracket, "exchange_stop_degraded_reason", None)
    ):
        return False
    live_mode = getattr(manager, "_is_live_execution", None)
    if callable(live_mode) and live_mode():
        acknowledged = _positive(getattr(bracket, "exchange_stop_trigger_price", None))
        protected_qty = int(getattr(bracket, "exchange_stop_quantity", 0) or 0)
        remaining_qty = int(getattr(bracket, "remaining_quantity", 0) or 0)
        if (
            not getattr(bracket, "exchange_stop_order_id", None)
            or acknowledged is None
            or protected_qty < remaining_qty
            or remaining_qty <= 0
        ):
            # A broker order ID alone does not prove the resting trigger/size.
            _trace_adaptive_no_ratchet(manager, bracket, "broker_stop_unverified")
            return False
    entry = _positive(getattr(bracket, "entry_price", None))
    initial_stop = _positive(getattr(bracket, "initial_sl_trigger_price", None))
    if entry is None or initial_stop is None or initial_stop >= entry:
        return False
    executable = _adaptive_executable_bid(manager, bracket)
    if executable is None:
        _trace_adaptive_no_ratchet(manager, bracket, "full_size_quote_unqualified")
        return False
    bid, spread, quote = executable
    if bid <= entry:
        return False
    cost = _adaptive_cost_per_unit(manager, bracket, bid)
    if cost is None or not math.isfinite(cost) or cost <= 0:
        # Never call a capped, unavailable or zero fee estimate NET profit.
        _trace_adaptive_no_ratchet(
            manager, bracket, "cost_evidence_unavailable", quote=quote
        )
        return False
    config = getattr(bracket, "trailing_config", None)
    if not isinstance(config, dict):
        return False

    # Quote identity is required before updating MFE or accumulating evidence.
    # Re-evaluation of a cached snapshot must not fabricate fresh observations.
    sample = (
        quote.get("received_at")
        or quote.get("timestamp")
        or quote.get("exchange_timestamp")
    )
    if sample is None:
        _trace_adaptive_no_ratchet(
            manager, bracket, "quote_identity_missing", quote=quote
        )
        return False
    # Kite exchange timestamps can repeat across distinct within-second FULL
    # books. De-duplicate identical quotes, not different executable prices.
    identity = f"{sample}:{bid:.2f}:{bid + spread:.2f}"
    if identity == config.get("_adaptive_profit_last_sample"):
        _trace_adaptive_no_ratchet(
            manager, bracket, "duplicate_quote_identity", quote=quote
        )
        return False
    config["_adaptive_profit_last_sample"] = identity
    now = time.monotonic()
    prior = _positive(config.get("_adaptive_profit_executable_high")) or entry
    high = max(prior, bid)
    config["_adaptive_profit_executable_high"] = _round_tick(high)
    peak_at = _as_float(config.get("_adaptive_profit_peak_at_mono"))
    if high > prior + (_TICK_SIZE / 2) or peak_at is None or peak_at > now:
        peak_at = now
        config["_adaptive_profit_peak_at_mono"] = now
    peak_age = max(0.0, now - peak_at)
    config["_adaptive_profit_peak_age_seconds"] = round(peak_age, 2)
    mfe = max(0.0, high - entry)
    risk = entry - initial_stop
    if mfe < risk * 0.60:
        return False

    # The shared assessment cache is retained for rate control. Two quality
    # confirmations need distinct assessments, not just distinct option ticks.
    decision = _cached_assessment(manager, bracket, bid)
    assessment_at = _as_float(getattr(bracket, "_profit_extension_assessed_mono", None))
    wanted = _adaptive_continuation_state(decision, bracket)
    state = str(config.get("_adaptive_profit_state") or "NORMAL")
    if assessment_at is not None and assessment_at != config.get(
        "_adaptive_profit_last_assessment_mono"
    ):
        config["_adaptive_profit_last_assessment_mono"] = assessment_at
        pending = str(config.get("_adaptive_profit_pending") or "")
        count = (
            int(config.get("_adaptive_profit_pending_count") or 0) + 1
            if pending == wanted
            else 1
        )
        config["_adaptive_profit_pending"] = wanted
        config["_adaptive_profit_pending_count"] = min(2, count)
        if count >= 2:
            state = wanted
            config["_adaptive_profit_state"] = wanted

    # Recent delivered bid volatility is a liquidity/noise allowance, not a
    # direction forecast. Time-bound samples; do not treat eight rapid ticks
    # as eight seconds of market behavior.
    history = config.get("_adaptive_profit_recent_bids")
    recent: list[list[float]] = []
    if isinstance(history, list):
        for row in history[-32:]:
            if not isinstance(row, (list, tuple)) or len(row) != 2:
                continue
            at, price = _as_float(row[0]), _positive(row[1])
            if at is not None and price is not None and 0 <= now - at <= 8.0:
                recent.append([at, price])
    recent.append([now, round(bid, 2)])
    config["_adaptive_profit_recent_bids"] = recent[-32:]
    moves = [abs(recent[i][1] - recent[i - 1][1]) for i in range(1, len(recent))]
    micro_noise = statistics.median(moves) if moves else 0.0

    fractions = {"STRONG": 0.40, "NORMAL": 0.50, "WEAK": 0.65}
    atr_factors = {"STRONG": 2.0, "NORMAL": 1.5, "WEAK": 1.0}
    fraction = fractions.get(state, 0.50)
    negatives = set(decision.negative)
    premium_reverse = bool(
        negatives
        & {
            "premium_momentum_reversal",
            "premium_vwap_lost",
            "premium_ema_weak",
        }
    )
    # Match the continuation classifier's independent evidence families.
    # Option-volume fade belongs to the premium family, not a second vote.
    other_reverse = bool(
        negatives
        & {
            "underlying_direction_conflict",
            "underlying_vwap_conflict",
            "underlying_ema_conflict",
        }
    ) or (
        decision.snapshot.get("futures_volume_verified") is True
        and "futures_volume_fade" in negatives
    )
    stall_seconds = max(
        5.0,
        _adaptive_positive_env("ADAPTIVE_PROFIT_STALL_SECONDS", 8.0, 30.0),
    )
    stalled = bool(
        state == "WEAK"
        and peak_age >= stall_seconds
        and premium_reverse
        and other_reverse
    )
    if stalled:
        fraction = min(0.75, fraction + 0.10)

    slippage = _adaptive_positive_env("ADAPTIVE_PROFIT_SLIPPAGE_POINTS", 0.50, 3.0)
    fixed = _adaptive_positive_env("ADAPTIVE_PROFIT_MIN_POINTS", 1.0, 3.0)
    floor = entry + cost + slippage + max(fixed, risk * 0.10)

    # An ATR limit is an allowance for noise, NOT a competing tight stop.
    # Use the larger giveback distance, respecting the selected quality lock.
    atr = None
    if mfe >= risk:
        indicators = _indicator_snapshot(
            manager, str(getattr(bracket, "symbol", "")), ("atr",)
        )
        value = _positive(indicators.get("atr"))
        indicator_age = _as_float(indicators.get("context_age_seconds"))
        if (
            value is not None
            and value <= entry * 0.25
            and indicator_age is not None
            and 0 <= indicator_age <= 60
        ):
            atr = value
    allowance = max(
        (1.0 - fraction) * mfe,
        (atr_factors.get(state, 1.5) * atr) if atr is not None else 0.0,
        micro_noise * 3.0,
    )
    candidate = max(floor, high - allowance) if mfe >= risk else floor
    room = max(_TICK_SIZE, spread * 1.5, micro_noise * 1.5)
    candidate = _round_tick(min(candidate, bid - room))
    if candidate < floor - _TICK_SIZE:
        _trace_adaptive_no_ratchet(
            manager, bracket, "insufficient_bid_room", quote=quote
        )
        return False
    old = float(getattr(bracket, "sl_trigger_price", 0.0) or 0.0)
    if candidate < old + max(0.50, old * 0.0025):
        _trace_adaptive_no_ratchet(
            manager, bracket, "no_monotonic_improvement", quote=quote
        )
        return False
    if not _ratchet_stop(
        manager, bracket, candidate, bid, reason="adaptive_profit_lock"
    ):
        _trace_adaptive_no_ratchet(manager, bracket, "ratchet_rejected", quote=quote)
        return False
    # A virtual candidate is not broker protection. The canonical exchange
    # stop confirmer assigns durable adaptive ownership after orderbook proof.
    provenance = getattr(bracket, "trade_provenance", None)
    if isinstance(provenance, dict):
        # A successful modify_order response updates the local broker record;
        # only an orderbook-reconciled trail revision proves exchange geometry.
        # A virtual ratchet, recorded broker trigger, and confirmed broker stop
        # must NEVER be conflated with an actual exit fill.
        recorded = _positive(getattr(bracket, "exchange_stop_trigger_price", None))
        confirmed_stop = None
        config_history = (getattr(bracket, "trailing_config", {}) or {}).get(
            "trail_history", []
        )
        if recorded is not None and isinstance(config_history, list):
            for record in reversed(config_history):
                if not isinstance(record, Mapping):
                    continue
                if not record.get("broker_confirmed"):
                    continue
                if str(record.get("exchange_order_id") or "") != str(
                    getattr(bracket, "exchange_stop_order_id", None) or ""
                ):
                    continue
                level = _positive(record.get("new_sl"))
                if level is not None and abs(level - recorded) <= _TICK_SIZE / 2:
                    confirmed_stop = recorded
                    break
        # A synchronous broker proof may precede provenance serialization.
        # Report it from the exact confirmed stop owner, not only trail_history.
        if (
            confirmed_stop is None
            and config.get("_adaptive_profit_has_ratcheted") is True
            and config.get("_adaptive_profit_confirmed_order_id")
            == getattr(bracket, "exchange_stop_order_id", None)
            and recorded is not None
            and abs(recorded - candidate) <= _TICK_SIZE / 2
        ):
            confirmed_stop = recorded
        provenance["adaptive_profit_lock"] = {
            "strategy_family": _exit_strategy_family(bracket),
            "state": state,
            "highest_executable_bid": round(high, 2),
            "bid": round(bid, 2),
            "mfe_r": round(mfe / risk, 4),
            "retention": round(fraction, 2),
            "giveback_allowance": round(allowance, 2),
            "micro_noise": round(micro_noise, 3),
            "peak_age_sec": round(peak_age, 2),
            "stalled": stalled,
            "virtual_stop": round(candidate, 2),
            "broker_recorded_stop": recorded,
            "broker_orderbook_confirmed_stop": confirmed_stop,
            "modeled_cost_per_unit": round(cost, 4),
            "estimated_net_at_virtual_trigger_points": round(
                candidate - entry - cost - slippage, 4
            ),
            "estimated_net_at_recorded_trigger_points": (
                round(recorded - entry - cost - slippage, 4)
                if recorded is not None
                else None
            ),
            "estimated_net_at_confirmed_trigger_points": (
                round(confirmed_stop - entry - cost - slippage, 4)
                if confirmed_stop is not None
                else None
            ),
        }
    saver = getattr(manager, "save_state", None)
    if callable(saver):
        with suppress(Exception):
            saver()
    return True


def tighten_verified_tier_fallback(manager: Any, bracket: Any, ltp: float) -> bool:
    """Fallback to the canonical tier schedule on verified executable evidence.

    This is selected only when adaptive is explicitly disabled in LIVE.
    Neither LTP nor a bare best bid may promote a live stop. The canonical broker owner
    remains responsible for serial stop modifications and acknowledgements.
    """
    if not _env_bool("VERIFIED_TIER_FALLBACK_ENABLED", True):
        return False
    # An active adaptive policy owns the whole position, including NOOPs.
    # Verified tiers are an explicit LIVE opt-out, never a second candidate.
    if adaptive_profit_lock_enabled(manager):
        return False
    if (
        str(getattr(bracket, "side", "")).upper() != "BUY"
        or not bool(getattr(bracket, "trailing_enabled", True))
        or not bool(getattr(bracket, "active", False))
        or not bool(getattr(bracket, "entry_confirmed", False))
        or getattr(bracket, "entry_status", "ACTIVE") != "ACTIVE"
        or getattr(bracket, "exit_pending", False)
        or getattr(bracket, "exit_executed", False)
        or getattr(bracket, "exchange_stop_degraded_reason", None)
    ):
        return False
    live_mode = getattr(manager, "_is_live_execution", None)
    if not callable(live_mode) or not live_mode():
        # Paper/replay retains its separately tested legacy behaviour.
        return False
    remaining = int(getattr(bracket, "remaining_quantity", 0) or 0)
    if (
        remaining <= 0
        or not getattr(bracket, "exchange_stop_order_id", None)
        or _positive(getattr(bracket, "exchange_stop_trigger_price", None)) is None
        or int(getattr(bracket, "exchange_stop_quantity", 0) or 0) < remaining
    ):
        _trace_adaptive_no_ratchet(manager, bracket, "fallback_stop_unverified")
        return False
    # Avoid a second full quote/depth/fee evaluation on every quiet tick.
    # Only assess fallback after an observed or earlier certified MFE
    # is at least the original trailing activation threshold.
    observed_fast = getattr(manager, "_exit_quotes", {}).get(
        str(getattr(bracket, "symbol", ""))
    )
    if not isinstance(observed_fast, (tuple, list)) or not observed_fast:
        return False
    fast_bid = _positive(observed_fast[0])
    fast_entry = _positive(getattr(bracket, "entry_price", None))
    fast_stop = _positive(getattr(bracket, "initial_sl_trigger_price", None))
    if (
        fast_bid is None
        or fast_entry is None
        or fast_stop is None
        or fast_stop >= fast_entry
    ):
        return False
    fast_config = getattr(bracket, "trailing_config", None)
    if not isinstance(fast_config, dict):
        return False
    get_fast_activation = getattr(manager, "_trail_activation_r", None)
    fast_activation = (
        float(get_fast_activation(bracket)) if callable(get_fast_activation) else 0.60
    )
    if max(
        fast_bid,
        _positive(fast_config.get("_adaptive_profit_executable_high")) or fast_entry,
        _positive(fast_config.get("_verified_legacy_executable_high")) or fast_entry,
    ) < fast_entry + fast_activation * (fast_entry - fast_stop):
        return False

    executable = _adaptive_executable_bid(manager, bracket)
    if executable is None:
        _trace_adaptive_no_ratchet(manager, bracket, "fallback_full_depth_unavailable")
        return False
    bid, spread, quote = executable

    # Verify the full-size book and the bracket exit-price cache agree. Do
    # not promote a quote from a different tick/contract into live protection.
    observed = getattr(manager, "_exit_quotes", {}).get(
        str(getattr(bracket, "symbol", ""))
    )
    if not isinstance(observed, (tuple, list)) or len(observed) < 3:
        _trace_adaptive_no_ratchet(manager, bracket, "fallback_tick_unmatched")
        return False
    cached_bid = _positive(observed[0])
    seen_at = _as_float(observed[2])
    if (
        cached_bid is None
        or seen_at is None
        or not 0 <= time.time() - seen_at <= 3.0
        or abs(cached_bid - bid) > _TICK_SIZE / 2
    ):
        _trace_adaptive_no_ratchet(manager, bracket, "fallback_tick_unmatched")
        return False

    entry = _positive(getattr(bracket, "entry_price", None))
    initial_sl = _positive(getattr(bracket, "initial_sl_trigger_price", None))
    if entry is None or initial_sl is None or initial_sl >= entry:
        return False
    cost = _adaptive_cost_per_unit(manager, bracket, bid)
    if cost is None or cost <= 0 or not math.isfinite(cost):
        _trace_adaptive_no_ratchet(manager, bracket, "fallback_cost_unverified")
        return False
    risk = entry - initial_sl
    config = getattr(bracket, "trailing_config", None)
    if not isinstance(config, dict):
        return False
    get_activation = getattr(manager, "_trail_activation_r", None)
    activation = float(get_activation(bracket)) if callable(get_activation) else 0.60
    if not math.isfinite(activation) or activation <= 0:
        return False

    # Both adaptive and verified legacy watermarks come from full-lot bids.
    # A newer qualifying tick may overtake an older stored adaptive high.
    high = max(
        entry,
        _positive(config.get("_adaptive_profit_executable_high")) or entry,
        _positive(config.get("_verified_legacy_executable_high")) or entry,
        bid,
    )
    config["_verified_legacy_executable_high"] = _round_tick(high)
    mfe = high - entry
    if mfe + 1e-9 < risk * activation:
        return False

    schedule = getattr(manager, "_calculate_tiered_trailing_sl", None)
    if not callable(schedule):
        return False
    indicator = _indicator_snapshot(manager, str(bracket.symbol), ("atr",))
    atr = _positive(indicator.get("atr"))
    age = _as_float(indicator.get("context_age_seconds"))
    if age is None or not 0 <= age <= 60:
        atr = None
    try:
        proposed = schedule(
            bracket=bracket,
            ltp=bid,
            profit_pct=(bid - entry) / entry * 100,
            high_water=high,
            atr=atr or 0.0,
        )
    except Exception as exc:  # noqa: BLE001 - hard stop must remain active
        LOGGER.warning(
            "VERIFIED_TIER_FALLBACK_SCHEDULE_FAILED symbol=%s error_type=%s",
            bracket.symbol,
            type(exc).__name__,
        )
        return False
    if proposed is None:
        return False

    # Cost-plus-slippage makes a nominal entry-price stop a NET loss.
    # The tier schedule defines the giveback; this floor and executable
    # quote room decide whether it is safe to submit that proposal.
    slippage = _adaptive_positive_env("ADAPTIVE_PROFIT_SLIPPAGE_POINTS", 0.50, 3.0)
    fixed = _adaptive_positive_env("ADAPTIVE_PROFIT_MIN_POINTS", 1.0, 3.0)
    floor = entry + cost + slippage + max(fixed, risk * 0.10)
    room = max(_TICK_SIZE, spread * 1.5)
    candidate = _round_tick(min(max(float(proposed), floor), bid - room))
    if candidate < floor - _TICK_SIZE / 2:
        _trace_adaptive_no_ratchet(
            manager, bracket, "fallback_no_bid_room", quote=quote
        )
        return False
    current = float(getattr(bracket, "sl_trigger_price", 0.0) or 0.0)
    if candidate <= current + _TICK_SIZE / 2:
        return False
    if not _ratchet_stop(
        manager, bracket, candidate, bid, reason="verified_legacy_tier_fallback"
    ):
        _trace_adaptive_no_ratchet(
            manager, bracket, "fallback_ratchet_rejected", quote=quote
        )
        return False
    config["_verified_legacy_last_quote_identity"] = str(
        quote.get("quote_update_version")
        or quote.get("received_at")
        or quote.get("timestamp")
    )
    LOGGER.info(
        "VERIFIED_TIER_FALLBACK_RATCHET symbol=%s bid=%.2f "
        "mfe_r=%.3f tier_stop=%.2f new_sl=%.2f "
        "full_lot_qty=%s source=%s",
        bracket.symbol,
        bid,
        mfe / risk,
        float(proposed),
        candidate,
        remaining,
        quote.get("source"),
    )
    return True


def tighten_market_aware_floor(manager: Any, bracket: Any, ltp: float) -> bool:
    """Tighten an already-profitable trade when continuation evidence deteriorates."""
    if not _env_bool("MARKET_AWARE_PROFIT_TIGHTEN_ENABLED", True):
        return False
    risk = _initial_risk(bracket)
    if risk <= 0:
        return False
    mfe = _mfe_points(bracket, ltp)
    if mfe < risk:
        return False
    decision = _cached_assessment(manager, bracket, ltp)
    min_evidence = max(1, int(_env_float("MARKET_AWARE_PROFIT_MIN_EVIDENCE", 4.0)))
    deterioration_confirmed = bool(
        decision.critical_block
        or (
            len(decision.negative) >= 3
            and len(decision.negative) > len(decision.positive)
        )
    )
    if decision.evidence_count < min_evidence or not deterioration_confirmed:
        return False

    lock_fraction = min(0.90, max(0.0, _env_float("PROFIT_WEAK_LOCK_FRACTION", 0.65)))
    entry = float(getattr(bracket, "entry_price", 0.0) or 0.0)
    cost = _cost_floor(manager, bracket)
    protected_points = max(cost, mfe * lock_fraction)
    side = str(getattr(bracket, "side", "BUY") or "BUY").upper()
    candidate = entry + protected_points if side == "BUY" else entry - protected_points
    changed = _ratchet_stop(
        manager,
        bracket,
        candidate,
        ltp,
        reason="weak_continuation_profit_lock",
    )
    if not changed:
        return False

    provenance = getattr(bracket, "trade_provenance", None)
    if isinstance(provenance, dict):
        provenance["profit_tighten_last_at"] = time.time()
    saver = getattr(manager, "save_state", None)
    if callable(saver):
        with suppress(Exception):
            saver()
    return True


__all__ = [
    "ContinuationDecision",
    "assess_continuation",
    "capture_entry_market_baseline",
    "extend_final_target_if_supported",
    "tighten_market_aware_floor",
    "adaptive_profit_lock_enabled",
    "tighten_adaptive_profit_lock",
    "tighten_verified_tier_fallback",
]
