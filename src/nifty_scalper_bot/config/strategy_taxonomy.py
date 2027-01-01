"""Purpose: Own canonical names, context roles and signal-family semantics.

Responsibilities: Normalize strategy identity; classify RangeVWAPReclaim as a
trigger in the explicit LIVE pilot or an isolated, broker-free replay trial;
otherwise it remains research context. The coordinated local-center ablation
requires an explicitly armed, isolated Range VWAP replay.
strategy_regime_eligible maps structural entry triggers to the canonical market
regime without replacing strategy-owned setup checks or OrderFlow context.
Guarded live pilots route confirmed local ranges in TREND and ORB in RANGE,
with explicit rollback switches and no change to strategy-owned proofs.
Isolated broker-free replay follows the same ORB RANGE rollback policy and
may explicitly replay the guarded LIVE directional VOLATILE VWAP route.
Quiet-range structure has a separate captured rollback policy.
The owner-authorized LIVE pilot is limited to guarded VWAP retests and
has an explicit rollback.
Both routes require manager approval, stable regime and fresh spot/futures agreement.
Trend compression is a LIVE retest trigger under the common execution mode
and an explicitly isolated replay trigger. LIVE context-only routing still
requires the independent safety gate.
Reliable session-bias versus EMA-structure disagreement may be evaluated only
as an isolated replay research candidate; LIVE stays fail-closed by default.
The futures-led regime policy has a live rollback and isolated replay parity.
The live structural V3 policy supports one rollback and captured replay parity.
The opening-only 25-bar ablation remains available in broker-free replay.
Safety: Canonical role mapping is authoritative across builder and manager.

Attested LIVE context-only safety permits native evaluation independent of labels.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

from nifty_scalper_bot.config.regime_ontology import MarketRegime, normalize_regime


@dataclass(frozen=True, slots=True)
class StrategyTaxon:
    key: str
    role: str
    signal_family: str


_ALIASES: dict[str, str] = {
    "smc": "smc_lite",
    "smc_liquidity": "smc_lite",
    "smc_lite": "smc_lite",
    "smc_liquidity_sweep_lite": "smc_lite",
    "vwappro": "vwap_pro",
    "vwap_pro": "vwap_pro",
    "vwap": "vwap_pro",
    "range_vwap": "range_vwap_reclaim",
    "range_vwap_reclaim": "range_vwap_reclaim",
    "rangevwapreclaim": "range_vwap_reclaim",
    "trendcompressionbreakout": "trend_compression_breakout",
    "orbpro": "orb_pro",
    "orb_pro": "orb_pro",
    "orb": "orb_pro",
    "orderflow": "order_flow",
    "order_flow": "order_flow",
    "oimaxpain": "oi_max_pain",
    "oi_max_pain": "oi_max_pain",
    "bbsqueeze": "bb_squeeze",
    "bb_squeeze": "bb_squeeze",
    "cpr": "cpr_breakout",
    "cprbreakout": "cpr_breakout",
    "cpr_breakout": "cpr_breakout",
    "rsidivergence": "rsi_divergence",
    "rsi_div": "rsi_divergence",
    "rsi_divergence": "rsi_divergence",
    "gammascalping": "gamma_scalping",
    "gamma_scalping": "gamma_scalping",
    "elite_tuesday_gamma_buyer": "tuesday_gamma_buyer",
    "tuesday_gamma_buyer": "tuesday_gamma_buyer",
}

_TAXONOMY: dict[str, StrategyTaxon] = {
    "smc_lite": StrategyTaxon("smc_lite", "trigger", "reclaim_structure"),
    "vwap_pro": StrategyTaxon("vwap_pro", "trigger", "reclaim_structure"),
    "range_vwap_reclaim": StrategyTaxon(
        "range_vwap_reclaim", "context", "range_reversion_research"
    ),
    "orb_pro": StrategyTaxon("orb_pro", "trigger", "opening_breakout"),
    "trend_compression_breakout": StrategyTaxon(
        "trend_compression_breakout", "trigger", "opening_breakout"
    ),
    "gamma_scalping": StrategyTaxon("gamma_scalping", "trigger", "expiry_trigger"),
    "tuesday_gamma_buyer": StrategyTaxon(
        "tuesday_gamma_buyer", "trigger", "expiry_trigger"
    ),
    "order_flow": StrategyTaxon("order_flow", "context", "directional_context"),
    "oi_max_pain": StrategyTaxon("oi_max_pain", "context", "directional_context"),
    "bb_squeeze": StrategyTaxon("bb_squeeze", "context", "directional_context"),
    "cpr_breakout": StrategyTaxon("cpr_breakout", "context", "directional_context"),
    "rsi_divergence": StrategyTaxon("rsi_divergence", "context", "directional_context"),
}


def normalize_strategy_name(name: str | None) -> str:
    raw = str(name or "").strip().lower().replace(" ", "_").replace("-", "_")
    return _ALIASES.get(raw, raw)


def strategy_taxon(name: str | None) -> StrategyTaxon | None:
    return _TAXONOMY.get(normalize_strategy_name(name))


def _enabled(key: str) -> bool:
    return str(os.getenv(key, "false")).strip().lower() in {"1", "true", "yes", "on"}


def _live_strategy_mode() -> bool:
    """Require the existing live enablement and exclude paper and shadow."""
    return (
        str(os.getenv("EXECUTION_MODE", "SHADOW")).strip().upper() == "LIVE"
        and (_enabled("ENABLE_LIVE") or _enabled("ENABLE_LIVE_TRADING"))
        and not _enabled("PAPER__ENABLED")
        and not _enabled("PAPER_MODE")
        and not _enabled("SHADOW_MODE")
    )


def guarded_vwap_live_enabled() -> bool:
    """Default to guarded retests only in LIVE. Explicit invalid values veto."""
    return (
        _live_strategy_mode()
        and os.getenv("ENABLE_GUARDED_VWAP_LIVE", "true").strip().lower()
        in {"1", "true", "yes", "on"}
        and not _enabled("REPLAY_ISOLATED_PROCESS")
        and not _enabled("BROKER_SIMULATION")
        and os.getenv("ALLOW_REAL_BROKER", "true").strip().lower()
        in {"1", "true", "yes", "on"}
    )


def regime_context_only_live_enabled() -> bool:
    """Use the independent safety gate in LIVE or captured isolated replay."""
    if _isolated_broker_replay():
        return os.getenv("REGIME_CONTEXT_ONLY_REPLAY") == "true"
    return (
        _live_strategy_mode()
        and not _enabled("REPLAY_ISOLATED_PROCESS")
        and not _enabled("BROKER_SIMULATION")
        and os.getenv("ALLOW_REAL_BROKER", "true").strip().lower()
        in {"1", "true", "yes", "on"}
        and os.getenv("REGIME_CONTEXT_ONLY_LIVE", "true").strip().lower()
        in {"1", "true", "yes", "on"}
    )


def range_vwap_live_enabled() -> bool:
    """Explicit real-broker pilot; paper, shadow and ambiguous modes fail closed."""
    return _live_strategy_mode() and _enabled("ENABLE_RANGE_VWAP_LIVE")


def _isolated_broker_replay() -> bool:
    """Prove the existing broker-free runtime replay environment."""
    return (
        os.getenv("EXECUTION_MODE") == "LIVE_SIMULATION"
        and os.getenv("REPLAY_ISOLATED_PROCESS") == "true"
        and os.getenv("BROKER_SIMULATION") == "true"
        and all(
            os.getenv(key) == "false"
            for key in (
                "ALLOW_REAL_BROKER",
                "ALLOW_NETWORK",
                "ENABLE_LIVE",
                "ENABLE_LIVE_TRADING",
                "ORDERS__ENABLE_LIVE",
                "PAPER__ENABLED",
                "PAPER_MODE",
                "SHADOW_MODE",
            )
        )
    )


def guarded_vwap_pilot_policy_enabled() -> bool:
    """Replay a captured pilot only in the fully isolated environment."""
    return guarded_vwap_live_enabled() or (
        _isolated_broker_replay()
        and os.getenv("REGIME_GUARDED_VWAP_PILOT_REPLAY") == "true"
    )


def opening_adx_warmup_replay_enabled() -> bool:
    """Authorize the opening ADX hypothesis only in broker-free replay."""
    return (
        _isolated_broker_replay()
        and os.getenv("REGIME_OPENING_ADX_WARMUP_REPLAY") == "true"
    )


def horizon_disagreement_research_enabled() -> bool:
    """Allow reliable horizon-disagreement evaluation only in isolated replay."""
    return (
        _isolated_broker_replay()
        and os.getenv("STRATEGY_RESEARCH_HORIZON_DISAGREEMENT") == "true"
    )


def futures_regime_enabled() -> bool:
    """Select the live futures classifier or its explicitly isolated replay."""
    if _isolated_broker_replay():
        return os.getenv("REGIME_FUTURES_LED_REPLAY") == "true"
    return os.getenv("EXECUTION_MODE", "").strip().upper() == "LIVE" and os.getenv(
        "REGIME_FUTURES_LED_ENABLED", "true"
    ).strip().lower() in {"1", "true", "yes", "on"}


def futures_structure_v3_enabled() -> bool:
    """Select the live structural simplification or its captured replay policy."""
    if not futures_regime_enabled():
        return False
    default = "false" if _isolated_broker_replay() else "true"
    value = os.getenv("REGIME_FUTURES_STRUCTURE_V3_ENABLED", default)
    return value.strip().lower() in {"1", "true", "yes", "on"}


def futures_quiet_range_enabled() -> bool:
    """Separate a proven quiet range from the legacy participation floor."""
    if not futures_structure_v3_enabled():
        return False
    default = "false" if _isolated_broker_replay() else "true"
    return os.getenv("REGIME_FUTURES_QUIET_RANGE_ENABLED", default).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def futures_opening_25_replay_enabled() -> bool:
    """Allow the shorter opening structure window only in isolated replay."""
    return (
        _isolated_broker_replay()
        and os.getenv("REGIME_FUTURES_OPENING_25_REPLAY") == "true"
    )


def trend_compression_replay_enabled() -> bool:
    """Require the existing fully isolated replay contract, never live orders."""
    return (
        _isolated_broker_replay()
        and os.getenv("ENABLE_TREND_COMPRESSION_REPLAY") == "true"
    )


def trend_compression_retest_replay_enabled() -> bool:
    """Replay the live retest policy only inside the broker-free worker."""
    return (
        trend_compression_replay_enabled()
        and os.getenv("ENABLE_TREND_COMPRESSION_RETEST_REPLAY") == "true"
    )


def trend_compression_live_enabled() -> bool:
    """Use the common real-broker LIVE mode, not a strategy-specific switch."""
    return (
        _live_strategy_mode()
        and not _enabled("REPLAY_ISOLATED_PROCESS")
        and not _enabled("BROKER_SIMULATION")
        and os.getenv("ALLOW_REAL_BROKER", "true").strip().lower()
        in {"1", "true", "yes", "on"}
    )


def range_vwap_entry_enabled() -> bool:
    """Keep real-broker authorization separate from an explicit replay trial."""
    return range_vwap_live_enabled() or (
        _isolated_broker_replay() and os.getenv("ENABLE_RANGE_VWAP_REPLAY") == "true"
    )


def range_vwap_local_replay_enabled() -> bool:
    """Authorize the coordinated classifier/local-center ablation offline only."""
    return (
        os.getenv("EXECUTION_MODE") == "LIVE_SIMULATION"
        and os.getenv("RANGE_VWAP_LOCAL_REPLAY") == "true"
        and range_vwap_entry_enabled()
    )


def range_vwap_local_trend_enabled() -> bool:
    """Guarded nested-range route; existing live pilot authorization is required."""
    return range_vwap_entry_enabled() and os.getenv(
        "ENABLE_RANGE_VWAP_LOCAL_TREND_LIVE", "true"
    ).strip().lower() in {"1", "true", "yes", "on"}


def canonical_strategy_role(name: str | None, *, default: str = "trigger") -> str:
    taxon = strategy_taxon(name)
    if taxon is not None and taxon.key == "range_vwap_reclaim":
        return "trigger" if range_vwap_entry_enabled() else "context"
    return taxon.role if taxon is not None else default


def canonical_signal_family(
    name: str | None, *, default: str = "directional_trigger"
) -> str:
    taxon = strategy_taxon(name)
    return taxon.signal_family if taxon is not None else default


def strategy_regime_eligible(
    name: str | None,
    regime: object,
    *,
    symbol: str = "",
    context: Mapping[str, object] | None = None,
) -> bool:
    """Route structural triggers; strategy-owned setup gates remain binding."""
    key = normalize_strategy_name(name)
    state = normalize_regime(regime)
    if key == "trend_compression_breakout":
        if (
            trend_compression_live_enabled()
            or trend_compression_retest_replay_enabled()
        ):
            if context is not None and context.get("regime_gate_allowed") is not True:
                return False
            if (
                context is not None
                and context.get("regime_context_only") is True
                and context.get("regime_gate_allowed") is True
                and regime_context_only_live_enabled()
            ):
                return True
            return state is MarketRegime.TREND
        return trend_compression_replay_enabled() and state is MarketRegime.TREND
    # The manager's freshly assessed market-safety decision authorizes
    # native evaluation, not a strategy vote or order. Keep research-only
    # and explicitly disabled strategy roles separate.
    if (
        key in {"vwap_pro", "smc_lite", "orb_pro", "range_vwap_reclaim"}
        and context is not None
        and context.get("regime_context_only") is True
        and context.get("regime_gate_allowed") is True
        and regime_context_only_live_enabled()
    ):
        return True
    eligible = {
        "range_vwap_reclaim": {MarketRegime.RANGE},
        "vwap_pro": {MarketRegime.TREND},
        "smc_lite": {
            MarketRegime.TREND,
            MarketRegime.RANGE,
            MarketRegime.VOLATILE,
            MarketRegime.EVENT,
        },
        "orb_pro": {
            MarketRegime.TREND,
            MarketRegime.RANGE,
            MarketRegime.VOLATILE,
            MarketRegime.EVENT,
        },
    }
    if key == "vwap_pro" and state is MarketRegime.VOLATILE:
        # Use the same evidence in both callers. Replay cannot enable LIVE.
        live = (
            _live_strategy_mode()
            and not _enabled("REPLAY_ISOLATED_PROCESS")
            and not _enabled("BROKER_SIMULATION")
        )
        replay = (
            _isolated_broker_replay()
            and os.getenv("VWAP_DIRECTIONAL_VOLATILE_REPLAY") == "true"
        )
        if context is None or not (live or replay):
            return False
        side = symbol.upper()[-2:]
        confidence = context.get("underlying_direction_confidence")
        age = context.get("context_age_seconds")
        return (
            side in {"CE", "PE"}
            and all(
                normalize_regime(context.get(field)) is MarketRegime.VOLATILE
                for field in ("regime", "regime_stable", "regime_raw")
            )
            and context.get("regime_gate_allowed") is True
            and context.get("regime_transition_pending") is False
            and context.get("regime_evidence_status") == "manager_allowed"
            and context.get("context_fresh") is True
            and context.get("direction_transition") is False
            and context.get("direction_resolution_reason") == "spot_futures_agree"
            and context.get("underlying_direction_bias") == side
            and context.get("underlying_direction_state")
            == ("CONFIRMED_BULL" if side == "CE" else "CONFIRMED_BEAR")
            and isinstance(confidence, (int, float))
            and not isinstance(confidence, bool)
            and 0.80 <= confidence <= 1.0
            and isinstance(age, (int, float))
            and not isinstance(age, bool)
            and 0.0 <= age <= 2.0
        )
    if key == "range_vwap_reclaim" and state is MarketRegime.TREND:
        return range_vwap_local_trend_enabled()
    if key == "orb_pro" and state is MarketRegime.RANGE:
        mode = os.getenv("EXECUTION_MODE", "SHADOW").strip().upper()
        if mode == "LIVE" or _isolated_broker_replay():
            return os.getenv(
                "ORB_LIVE_ALLOW_RANGE_TRANSITION", "true"
            ).strip().lower() in {"1", "true", "yes", "on"}
        return mode == "SHADOW" and os.getenv(
            "ORB_RESEARCH_ALLOW_RANGE_TRANSITION", "false"
        ).strip().lower() in {"1", "true", "yes", "on"}
    return state in eligible[key] if key in eligible else True


def is_context_only_strategy(name: str | None) -> bool:
    return canonical_strategy_role(name) == "context"


__all__ = [
    "StrategyTaxon",
    "canonical_signal_family",
    "canonical_strategy_role",
    "is_context_only_strategy",
    "normalize_strategy_name",
    "range_vwap_entry_enabled",
    "range_vwap_live_enabled",
    "guarded_vwap_live_enabled",
    "regime_context_only_live_enabled",
    "guarded_vwap_pilot_policy_enabled",
    "range_vwap_local_replay_enabled",
    "range_vwap_local_trend_enabled",
    "horizon_disagreement_research_enabled",
    "strategy_taxon",
    "trend_compression_replay_enabled",
    "trend_compression_retest_replay_enabled",
    "trend_compression_live_enabled",
    "strategy_regime_eligible",
]
