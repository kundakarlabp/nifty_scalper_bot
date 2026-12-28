"""Purpose: Normalize execution-mode settings and runtime environment defaults.

Responsibilities:
- normalise_live_env_defaults enforces explicit LIVE authorization and risk caps.
- _bounded_live_risk_pct reconciles restrictive operator aliases and migrates
  retired 2%/5% LIVE limits to the authorized 8%/10% GitHub policy.
- _live_absolute_loss_cap retires the previous INR 773 default.
- supabase_telemetry_enabled controls monitoring; parse_float_env and
  resolve_build_sha provide safe configuration and release identity.

Boundaries: GitHub configuration owns policy; protected AWS env holds secrets.
Safety: Conflicting trading-mode settings fail closed; telemetry cannot arm LIVE.
"""

from __future__ import annotations

import logging
import math
import os

from nifty_scalper_bot.config import defaults

LOGGER = logging.getLogger(__name__)
LIVE_PER_TRADE_RISK_PCT = defaults.DEFAULT_LIVE_PER_TRADE_RISK_PCT
# Daily loss is an independent portfolio-level circuit breaker. An indivisible
# lot that cannot fit the per-trade risk budget is skipped rather than widening
# either limit at runtime.
LIVE_DAILY_LOSS_PCT = defaults.DEFAULT_LIVE_DAILY_LOSS_PCT
PRODUCTION_LIVE_DEFAULT_INITIALIZED = "PRODUCTION_LIVE_DEFAULT_INITIALIZED"


def _strip_inline_comment(text: str) -> str:
    """Remove an inline ``# comment`` and surrounding whitespace.

    Env files sometimes contain ``KEY=30.0   # note`` and the value read back
    includes the comment, which breaks ``float()``/``int()``.
    """
    # Only treat ``#`` as a comment when it is clearly trailing (preceded by a
    # space) or starts the value; this avoids mangling values that legitimately
    # contain ``#``. For numeric config this is safe.
    if "#" in text:
        text = text.split("#", 1)[0]
    return text.strip().strip('"').strip("'").strip()


def parse_float_env(value: object, default: float) -> float:
    """Safely parse a float from a config/env value.

    Accepts an int/float directly, or a string that may contain surrounding
    whitespace, quotes, or an inline ``# comment``. Returns *default* for
    None/blank/invalid input (logging a warning on invalid), never raising.
    """
    if value is None:
        return default
    if isinstance(value, bool):  # guard: bool is a subclass of int
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    cleaned = _strip_inline_comment(str(value))
    if cleaned == "":
        return default
    try:
        return float(cleaned)
    except (TypeError, ValueError):
        LOGGER.warning(
            "parse_float_env: invalid value %r, using default %s", value, default
        )
        return default


def parse_int_env(value: object, default: int) -> int:
    """Safely parse an int (via float to tolerate '30.0'). See parse_float_env."""
    if value is None:
        return default
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return int(value)
    cleaned = _strip_inline_comment(str(value))
    if cleaned == "":
        return default
    try:
        return int(float(cleaned))
    except (TypeError, ValueError):
        LOGGER.warning(
            "parse_int_env: invalid value %r, using default %s", value, default
        )
        return default


def parse_bool_env(value: object, default: bool = False) -> bool:
    """Safely parse a bool from a config/env value (inline comments stripped)."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    cleaned = _strip_inline_comment(str(value)).lower()
    if cleaned == "":
        return default
    if cleaned in {"1", "true", "yes", "on"}:
        return True
    if cleaned in {"0", "false", "no", "off"}:
        return False
    LOGGER.warning("parse_bool_env: invalid value %r, using default %s", value, default)
    return default


def truthy(value: str | None) -> bool:
    """Parse truthy env flags. Args: value. Returns: bool. Raises: none."""
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes", "on"}


def setdefault_env(key: str, value: str) -> None:
    """Set env key only when missing. Args: key, value. Returns: None. Raises: none."""
    if os.getenv(key) is None:
        os.environ[key] = value


def supabase_telemetry_enabled(key: str) -> bool:
    """Enable only on the receiver-authorized Lightsail host unless overridden.

    Secrets, trade control, and broker execution are never read or modified.
    """
    explicit = os.getenv(key)
    if explicit is not None:
        return truthy(explicit)
    return (os.getenv("DEPLOYMENT_PLATFORM") or "").strip().lower() == "aws_lightsail"


def _bounded_live_risk_pct(
    keys: tuple[str, ...], ceiling: str, *, superseded_pcts: tuple[float, ...] = ()
) -> str:
    """Use the strictest valid cap, migrating only retired LIVE policy values.

    The user-authorized 8%/10% policy supersedes legacy 2%/5% aliases. Other
    explicitly stricter caps still win, and values above GitHub's ceiling
    cannot widen risk. All aliases are inspected and invalid values fail closed.
    """
    selected = float(ceiling)
    for key in keys:
        raw = os.getenv(key)
        if raw is None or not raw.strip():
            continue
        try:
            value = float(_strip_inline_comment(raw))
        except ValueError as exc:
            raise ValueError(f"invalid_live_risk_limit:{key}") from exc
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"invalid_live_risk_limit:{key}")
        if value in superseded_pcts:
            LOGGER.warning(
                "LIVE_RISK_LEGACY_CAP_MIGRATED key=%s old_pct=%s new_pct=%s",
                key,
                value,
                ceiling,
            )
            continue
        selected = min(selected, value)
    return str(selected)


def _live_absolute_loss_cap() -> str:
    """Retire the old INR 773 cap; preserve explicitly tighter custom caps.

    Zero means no fixed INR ceiling, not a disabled percentage circuit.
    Invalid aliases fail closed just as the percentage aliases do.
    """
    caps: list[float] = []
    for key in ("RISK__MAX_DAY_LOSS", "RISK_MAX_DAY_LOSS"):
        raw = os.getenv(key)
        if raw is None or not raw.strip():
            continue
        try:
            value = float(_strip_inline_comment(raw))
        except ValueError as exc:
            raise ValueError(f"invalid_live_risk_limit:{key}") from exc
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid_live_risk_limit:{key}")
        if value == 773.0:
            LOGGER.warning("LIVE_RISK_LEGACY_ABSOLUTE_CAP_RETIRED key=%s", key)
        elif value > 0:
            caps.append(value)
    return str(min(caps, default=0.0))


def normalise_live_env_defaults() -> None:
    """Resolve a coherent trading mode from explicit operator settings.

    LIVE requires both canonical controls. Missing/conflicting controls fail
    closed, including on a fresh AWS instance. No environment file is written.
    """
    enable_live = truthy(os.getenv("ENABLE_LIVE"))
    mode = (os.getenv("EXECUTION_MODE") or "").strip().upper()
    live_requested = enable_live and mode == "LIVE"
    invalid_live_risk: ValueError | None = None
    per_trade_limit = LIVE_PER_TRADE_RISK_PCT
    daily_limit = LIVE_DAILY_LOSS_PCT
    absolute_loss_cap = "0.0"
    if live_requested:
        try:
            per_trade_limit = _bounded_live_risk_pct(
                (
                    "RISK__PER_TRADE_RISK_PCT",
                    "RISK_PER_TRADE_PCT",
                    "PER_TRADE_RISK_PCT",
                ),
                LIVE_PER_TRADE_RISK_PCT,
                superseded_pcts=(2.0, 5.0),
            )
            daily_limit = _bounded_live_risk_pct(
                (
                    "RISK_DAILY_LOSS_PCT",
                    "RISK_DAILY_PNL_CAP_PCT",
                    "RISK_MAX_DAILY_LOSS_PCT",
                    "DAILY_PNL_CAP_PCT",
                ),
                LIVE_DAILY_LOSS_PCT,
                superseded_pcts=(2.0, 5.0),
            )
            absolute_loss_cap = _live_absolute_loss_cap()
        except ValueError as exc:
            invalid_live_risk = exc
            live_requested = False
            LOGGER.error("LIVE_RISK_CONFIG_INVALID_FAIL_CLOSED key=%s", exc)

    if live_requested:
        values = {
            "ENABLE_LIVE": "true",
            "ENABLE_LIVE_TRADING": "true",
            "EXECUTION_MODE": "LIVE",
            "ORDERS__ENABLE_LIVE": "true",
            "PAPER__ENABLED": "false",
            "PAPER_MODE": "false",
            "SHADOW_MODE": "false",
        }
    else:
        # Conflicting ENABLE_LIVE / EXECUTION_MODE settings always disable
        # live orders; retain an explicit paper or shadow request where valid.
        nonlive = (
            mode
            if mode in {"SHADOW", "PAPER"}
            else ("SHADOW" if mode or enable_live else "PAPER")
        )
        values = {
            "ENABLE_LIVE": "false",
            "ENABLE_LIVE_TRADING": "false",
            "EXECUTION_MODE": nonlive,
            "ORDERS__ENABLE_LIVE": "false",
            "PAPER__ENABLED": "true",
            "PAPER_MODE": "true",
            "SHADOW_MODE": "true",
        }
        if enable_live or mode == "LIVE":
            LOGGER.error(
                "LIVE_MODE_CONFLICT_FAIL_CLOSED enable_live=%s execution_mode=%s",
                enable_live,
                mode,
            )

    # This is one canonical, in-process normalization owner; legacy aliases
    # cannot re-arm a supposedly disarmed environment.
    for key, value in values.items():
        os.environ[key] = value

    if invalid_live_risk is not None:
        # Leave every broker-live alias disabled; startup must not silently
        # replace a malformed restrictive cap with the permissive default.
        raise invalid_live_risk

    if live_requested:
        # Operator-approved bounded entry paths; each explicit false wins.
        setdefault_env("SMC_SUSTAINED_FLOW_CONFIRMATION_ENABLED", "true")
        setdefault_env("VWAP_TREND_RETEST_EXTENSION_ENABLED", "true")
        setdefault_env("ORDERFLOW_OFI_ADAPTIVE_HOLDOFF_ENABLED", "true")
        LOGGER.warning(
            "SMC_SUSTAINED_FLOW_ADMISSION_CONFIG enabled=%s mode=LIVE",
            truthy(os.getenv("SMC_SUSTAINED_FLOW_CONFIRMATION_ENABLED")),
        )
        LOGGER.warning(
            "LIVE_ENTRY_QUALITY_CONFIG vwap_retest=%s adaptive_ofi=%s mode=LIVE",
            truthy(os.getenv("VWAP_TREND_RETEST_EXTENSION_ENABLED")),
            truthy(os.getenv("ORDERFLOW_OFI_ADAPTIVE_HOLDOFF_ENABLED")),
        )

        # Apply the current user-authorized 8%/10% LIVE envelope. The canonical
        # values live in config/defaults.py; aliases are normalized for older
        # consumers, with superseded 2%/5% operator settings migrated above.
        os.environ["RISK__PER_TRADE_RISK_PCT"] = per_trade_limit
        os.environ["RISK_PER_TRADE_PCT"] = per_trade_limit
        os.environ["PER_TRADE_RISK_PCT"] = per_trade_limit
        os.environ["RISK_DAILY_LOSS_PCT"] = daily_limit
        os.environ["RISK_DAILY_PNL_CAP_PCT"] = daily_limit
        os.environ["RISK_MAX_DAILY_LOSS_PCT"] = daily_limit
        os.environ["DAILY_PNL_CAP_PCT"] = daily_limit
        os.environ["RISK__MAX_DAY_LOSS"] = absolute_loss_cap
        os.environ["RISK_MAX_DAY_LOSS"] = absolute_loss_cap
        LOGGER.warning(
            "LIVE_RISK_ENVELOPE_CONFIG per_trade_pct=%s daily_loss_pct=%s "
            "absolute_loss_cap=%s",
            per_trade_limit,
            daily_limit,
            absolute_loss_cap,
        )


def resolve_build_sha() -> str:
    """Canonical build/commit SHA for the running deployment.

    Single source of truth for main.py startup banner, runner status blocks
    and the Telegram /status command — previously three divergent env
    fallback chains. Railway sets RAILWAY_GIT_COMMIT_SHA.
    """
    import os

    return (
        os.getenv("RAILWAY_GIT_COMMIT_SHA")
        or os.getenv("GIT_COMMIT_SHA")
        or os.getenv("SOURCE_VERSION")
        or os.getenv("GIT_SHA")
        or "unknown"
    )
