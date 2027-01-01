"""Purpose: Construct the canonical elite strategy runtime catalog.

Responsibilities: Bind enabled configurations to authoritative trigger/context
roles and opt-in research extensions without proliferating parallel builders.
Report effective guarded regime routes in the production strategy profile.
Safety: RangeVWAPReclaim triggers only in the LIVE pilot or isolated replay.
TrendCompressionBreakout uses the common LIVE mode or isolated-replay opt-in.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict
from typing import Any, Dict, List, Mapping, Sequence, Type

from nifty_scalper_bot.config.entry_policy import resolve_entry_policy
from nifty_scalper_bot.config.strategy_taxonomy import (
    canonical_strategy_role,
    range_vwap_entry_enabled,
    range_vwap_local_trend_enabled,
    strategy_regime_eligible,
    trend_compression_live_enabled,
    trend_compression_replay_enabled,
)
from nifty_scalper_bot.strategies.elite_strategies.base_elite import EliteStrategy
from nifty_scalper_bot.strategies.elite_strategies.bb_squeeze import BBSqueezeStrategy
from nifty_scalper_bot.strategies.elite_strategies.config_models import (
    EliteStrategiesSettings,
)
from nifty_scalper_bot.strategies.elite_strategies.cpr_breakout import (
    CPRBreakoutStrategy,
)
from nifty_scalper_bot.strategies.elite_strategies.gamma_scalping import (
    GammaScalpingStrategy,
)
from nifty_scalper_bot.strategies.elite_strategies.oi_max_pain import OIMaxPainStrategy
from nifty_scalper_bot.strategies.elite_strategies.orb_pro import ORBProStrategy
from nifty_scalper_bot.strategies.elite_strategies.order_flow import OrderFlowStrategy
from nifty_scalper_bot.strategies.elite_strategies.range_vwap_reclaim import (
    RangeVWAPReclaimStrategy,
)
from nifty_scalper_bot.strategies.elite_strategies.rsi_divergence import (
    RSIDivergenceStrategy,
)
from nifty_scalper_bot.strategies.elite_strategies.smc_liquidity import SMCStrategy
from nifty_scalper_bot.strategies.elite_strategies.trend_compression_breakout import (
    TrendCompressionBreakoutStrategy,
)
from nifty_scalper_bot.strategies.elite_strategies.vwap_pro import VWAPProStrategy
from nifty_scalper_bot.strategies.elite_tuesday_gamma_buyer import (
    EliteTuesdayGammaBuyer,
)
from nifty_scalper_bot.utils.logging import get_logger

LOGGER = get_logger(__name__)

# field -> (module, class, display label). This is the single runtime catalog.
STRATEGY_CATALOG: dict[str, tuple[str, Type[EliteStrategy], str]] = {
    "smc": ("smc_liquidity", SMCStrategy, "SMC Liquidity"),
    "vwap": ("vwap_pro", VWAPProStrategy, "VWAP Pro Pullback"),
    "oi_max_pain": ("oi_max_pain", OIMaxPainStrategy, "OI Mean Reversion"),
    "gamma_scalping": ("gamma_scalping", GammaScalpingStrategy, "Gamma Acceleration"),
    "tuesday_gamma_buyer": (
        "elite_tuesday_gamma_buyer",
        EliteTuesdayGammaBuyer,
        "Tuesday Gamma Buyer",
    ),
    "cpr": ("cpr_breakout", CPRBreakoutStrategy, "CPR Trend Breakout"),
    "order_flow": ("order_flow", OrderFlowStrategy, "Order Flow Imbalance"),
    # Must follow OrderFlow: it consumes same-evaluation, same-quote proof,
    # never the preceding evaluation or an absent=False holdoff default.
    "range_vwap": (
        "range_vwap_reclaim",
        RangeVWAPReclaimStrategy,
        "Range VWAP Reclaim Research",
    ),
    "bb_squeeze": ("bb_squeeze", BBSqueezeStrategy, "BB Volatility Squeeze"),
    "rsi_div": ("rsi_divergence", RSIDivergenceStrategy, "RSI Divergence"),
    "orb": ("orb_pro", ORBProStrategy, "Opening Range Breakout"),
    "trend_compression_breakout": (
        "trend_compression_breakout",
        TrendCompressionBreakoutStrategy,
        "Trend Compression Breakout",
    ),
}

_EXPERIMENTAL_CONTEXT_FLAGS = {
    "range_vwap": "ENABLE_RANGE_VWAP_RESEARCH",
    "bb_squeeze": "ENABLE_BB_SQUEEZE_CONTEXT",
    "cpr": "ENABLE_CPR_EXPERIMENTAL",
    "rsi_div": "ENABLE_RSI_DIVERGENCE_EXPERIMENTAL",
}
_EXPIRY_ONLY = {"gamma_scalping", "tuesday_gamma_buyer"}
_DIRECTIONAL_TRIGGER_FIELDS = frozenset({"smc", "vwap", "orb"})
_TRUE_VALUES = {"1", "true", "yes", "on"}
_POLICY_ENV_PREFIXES = (
    "ORB_",
    "VWAP_",
    "SMC_",
    "ORDERFLOW_",
    "RANGE_VWAP_",
    "ENABLE_RANGE_VWAP_",
    "ENABLE_TREND_COMPRESSION_",
    "ENABLE_OI_",
    "ENABLE_BB_",
    "ENABLE_CPR_",
    "ENABLE_RSI_",
)
_POLICY_ENV_KEYS = frozenset(
    {
        "ALLOW_EXPIRY_GAMMA_STRATEGIES",
        "EXECUTION_MAX_OPTION_SPREAD_PCT",
        "LIVE_CANDIDATE_MAX_SPREAD_PCT",
        "MAX_OPTION_SPREAD_PCT_FOR_EVAL",
        "ORDER_MAX_SPREAD_PCT",
        "SPREAD_MAX_PCT",
        "STRATEGY_MODE",
    }
)


def _material_policy_environment() -> dict[str, str]:
    """Return only non-secret environment values that can change decisions."""

    return {
        key: value
        for key, value in sorted(os.environ.items())
        if key in _POLICY_ENV_KEYS
        or any(key.startswith(prefix) for prefix in _POLICY_ENV_PREFIXES)
    }


def _strategy_config_snapshots(
    strategies: Sequence[EliteStrategy],
) -> dict[str, dict[str, Any]]:
    """Return immutable material strategy config snapshots for provenance."""

    snapshots: dict[str, dict[str, Any]] = {}
    for strategy in strategies:
        config = getattr(strategy, "config", None)
        if config is None:
            continue
        try:
            payload = asdict(config)
        except TypeError:
            continue
        snapshots[str(strategy.name)] = payload
    return snapshots


def _env_true(name: str, default: str = "false") -> bool:
    return str(os.getenv(name, default) or default).strip().lower() in _TRUE_VALUES


def strategy_module_names() -> tuple[str, ...]:
    """Return module identifiers owned by the canonical runtime catalog."""
    return tuple(spec[0] for spec in STRATEGY_CATALOG.values())


def build_strategy_module(module: str, indicator_engine: Any = None) -> EliteStrategy:
    """Build one catalog strategy for compatibility callers."""
    requested = str(module or "").strip()
    for field_name, (module_name, strategy_cls, _label) in STRATEGY_CATALOG.items():
        if module_name != requested:
            continue
        config = getattr(EliteStrategiesSettings(), field_name)
        return strategy_cls(config=config, indicator_engine=indicator_engine)
    raise KeyError(f"Unknown elite strategy module: {module}")


def _strategy_runtime_role(
    field_name: str,
    *,
    strategy_mode: str,
    allow_expiry_gamma: bool,
) -> str | None:
    """Return canonical runtime role for a strategy field, or None when inactive."""
    if field_name == "trend_compression_breakout":
        return (
            "trigger"
            if strategy_mode == "directional_scalp"
            and (trend_compression_live_enabled() or trend_compression_replay_enabled())
            else None
        )
    if field_name == "oi_max_pain" and not _env_true("ENABLE_OI_CONTEXT_PROVIDER"):
        return None
    if field_name == "range_vwap" and range_vwap_entry_enabled():
        return "trigger" if strategy_mode == "directional_scalp" else None

    experimental_flag = _EXPERIMENTAL_CONTEXT_FLAGS.get(field_name)
    if experimental_flag and not _env_true(experimental_flag):
        return None

    if field_name in _EXPIRY_ONLY:
        return (
            "trigger"
            if strategy_mode == "expiry_gamma" and allow_expiry_gamma
            else None
        )

    if strategy_mode == "directional_scalp":
        role = canonical_strategy_role(field_name, default="inactive")
        if role == "trigger":
            return "trigger" if field_name in _DIRECTIONAL_TRIGGER_FIELDS else None
        return "context" if role == "context" else None

    if strategy_mode == "expiry_gamma":
        role = canonical_strategy_role(field_name, default="inactive")
        return "context" if role == "context" else None

    # Unsupported/retired modes (including legacy theta) fail closed.
    return None


def _production_strategy_roles(
    active_names: Sequence[str],
    *,
    strategy_mode: str,
) -> tuple[list[str], list[str]]:
    """Return the effective trigger and context strategy sets."""
    del strategy_mode
    context_names = [
        name for name in active_names if canonical_strategy_role(name) == "context"
    ]
    trigger_names = [
        name for name in active_names if canonical_strategy_role(name) != "context"
    ]
    return trigger_names, context_names


def build_production_strategy_profile(
    *,
    settings: Any,
    strategies: Sequence[EliteStrategy],
    mode_profile: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a deterministic, observational snapshot of material live settings."""
    strategy_mode = str(os.getenv("STRATEGY_MODE", "directional_scalp")).strip().lower()
    active_names = [str(strategy.name) for strategy in strategies]
    trigger_names, context_names = _production_strategy_roles(
        active_names,
        strategy_mode=strategy_mode,
    )
    from nifty_scalper_bot.config import settings as app_settings

    entry_policy = resolve_entry_policy()
    profile: dict[str, Any] = {
        "schema_version": 3,
        "execution_mode": str(mode_profile.get("mode") or settings.execution_mode),
        "strategies": {
            "mode": strategy_mode,
            "active": active_names,
            "trigger_capable": trigger_names,
            "context_only": context_names,
        },
        "structural_entry_policy": {
            "mode_gate": dict(mode_profile),
            "direction": "spot_futures_structural_agreement",
            "setup": "strategy_owned_boolean_contract",
            "confirmation": "independent_trigger_or_fresh_context",
            "execution": "hard_quote_and_post_cost_economics",
            "nested_range_in_trend": range_vwap_local_trend_enabled(),
            "orb_range_transition": strategy_regime_eligible("ORBPro", "RANGE"),
        },
        "strategy_configs": _strategy_config_snapshots(strategies),
        "decision_environment": _material_policy_environment(),
        "quote_policy": {
            "order_max_age_ms": int(settings.orders.max_quote_age_ms),
            "liquidity_max_spread_pct": float(settings.liquidity.max_spread_pct),
            "evaluation_max_spread_pct": entry_policy.evaluation_max_spread_pct,
            "execution_max_spread_pct": entry_policy.execution_max_spread_pct,
        },
        "risk": {
            "per_trade_risk_pct": float(settings.risk.per_trade_risk_pct),
            "per_trade_cap_pct": float(settings.risk.per_trade_cap_pct),
            "min_lots": int(settings.risk.min_lots_per_trade),
            "max_lots": int(settings.risk.max_lots_per_trade),
            "max_open_positions": int(settings.risk.max_open_positions),
        },
        "exit_policy": {
            **asdict(settings.orders.lifecycle),
            "atr_stop_multiple": float(settings.risk.atr_stop_multiple),
        },
        "regime": {
            "adaptive_enabled": bool(app_settings.USE_REGIME_ADAPTIVE),
            "sizing_multipliers": {
                "trend": float(app_settings.REGIME_TREND_SIZING_MULT),
                "range": float(app_settings.REGIME_RANGE_SIZING_MULT),
                "volatile": float(app_settings.REGIME_VOLATILE_SIZING_MULT),
                "event": float(app_settings.REGIME_EVENT_SIZING_MULT),
            },
        },
    }
    canonical = json.dumps(profile, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode()).hexdigest()[:12]
    profile["version"] = f"production-v3-{digest}"
    return profile


def build_elite_strategies(
    settings: EliteStrategiesSettings,
    indicator_engine: Any,
) -> List[EliteStrategy]:
    """Instantiate enabled strategies using the canonical runtime-role policy."""
    strategies: List[EliteStrategy] = []
    strategy_mode = str(os.getenv("STRATEGY_MODE", "directional_scalp")).strip().lower()
    allow_expiry_gamma = _env_true("ALLOW_EXPIRY_GAMMA_STRATEGIES")
    active_names: list[str] = []
    disabled_names: list[str] = []

    LOGGER.info("🏗️  Building Elite Strategy Engine...")

    for field_name, (_module, strategy_cls, _label) in STRATEGY_CATALOG.items():
        try:
            if not hasattr(settings, field_name):
                LOGGER.warning(
                    "⚠️  Builder: No config found for '%s'. Skipping.", field_name
                )
                continue

            strat_config = getattr(settings, field_name)
            class_name = strategy_cls.__name__.replace("Strategy", "")
            if not strat_config or not strat_config.enabled:
                disabled_names.append(class_name)
                continue

            role = _strategy_runtime_role(
                field_name,
                strategy_mode=strategy_mode,
                allow_expiry_gamma=allow_expiry_gamma,
            )
            if role is None:
                disabled_names.append(class_name)
                continue

            strategy_instance = strategy_cls(
                config=strat_config,
                indicator_engine=indicator_engine,
            )
            strategies.append(strategy_instance)
            active_names.append(strategy_instance.name)
            LOGGER.info(
                "✅ Strategy Loaded: %s role=%s",
                strategy_instance.name,
                role,
            )
        except Exception as exc:
            LOGGER.error(
                "❌ Critical Failure loading '%s': %s",
                field_name,
                exc,
                exc_info=True,
            )

    if getattr(settings, "straddle", None) is not None:
        disabled_names.append("StraddleTheta")
        LOGGER.info(
            "STRATEGY_RETIRED strategy=StraddleTheta reason=multi_leg_execution_contract_required"
        )

    LOGGER.info(
        "📊 Strategy Build Complete: %s/%s active.",
        len(strategies),
        len(STRATEGY_CATALOG),
    )
    trigger_capable, context_names = _production_strategy_roles(
        active_names,
        strategy_mode=strategy_mode,
    )
    LOGGER.info(
        "STRATEGY_PRODUCTION_SET active=%s trigger_capable=%s context_only=%s disabled=%s",
        active_names,
        trigger_capable,
        context_names,
        sorted(set(disabled_names)),
    )
    return strategies


def get_strategy_tags(settings: EliteStrategiesSettings) -> Dict[str, List[str]]:
    """Return UI tags only for strategies that can actually load in this mode."""
    tags: Dict[str, List[str]] = {}
    strategy_mode = str(os.getenv("STRATEGY_MODE", "directional_scalp")).strip().lower()
    allow_expiry_gamma = _env_true("ALLOW_EXPIRY_GAMMA_STRATEGIES")

    for field_name, (_module, _strategy_cls, label) in STRATEGY_CATALOG.items():
        config = getattr(settings, field_name, None)
        if not config or not config.enabled:
            continue
        role = _strategy_runtime_role(
            field_name,
            strategy_mode=strategy_mode,
            allow_expiry_gamma=allow_expiry_gamma,
        )
        if role is not None:
            tags[label] = ["Elite", "Active"]
    return tags


__all__ = [
    "STRATEGY_CATALOG",
    "build_elite_strategies",
    "build_production_strategy_profile",
    "build_strategy_module",
    "get_strategy_tags",
    "strategy_module_names",
]
