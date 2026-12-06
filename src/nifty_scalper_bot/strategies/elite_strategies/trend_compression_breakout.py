"""Purpose: Replay-only futures continuation after completed local compression.

Responsibilities: Use bounded indicator history, canonical direction and regime,
and existing EliteSignal/manager/runner risk and execution contracts.
Safety: No broker access, second classifier, subscriptions or exit owner.
The hypothesis and initial parameters are unvalidated.
"""

from __future__ import annotations

import math
from datetime import timedelta
from statistics import mean
from typing import Any, Mapping
from zoneinfo import ZoneInfo

from nifty_scalper_bot.config.regime_ontology import MarketRegime, normalize_regime
from nifty_scalper_bot.config.strategy_taxonomy import trend_compression_replay_enabled
from nifty_scalper_bot.instruments.active_contracts import (
    canonical_nifty_future_symbol,
    canonical_nifty_option_symbol,
)
from nifty_scalper_bot.strategies.elite_strategies.base_elite import (
    EliteSignal,
    EliteStrategy,
)
from nifty_scalper_bot.strategies.elite_strategies.config_models import (
    TrendCompressionBreakoutStrategyConfig,
)
from nifty_scalper_bot.strategies.elite_strategies.orb_pro import (
    _coerce_datetime,
    _safe_float,
)

_IST = ZoneInfo("Asia/Kolkata")


def compression_breakout(
    rows: list[dict[str, Any]],
    side: str,
    config: TrendCompressionBreakoutStrategyConfig,
) -> dict[str, float] | None:
    """Evaluate a fixed prior window and a distinct completed breakout bar."""
    n = config.compression_bars
    if not 3 <= n <= 6 or len(rows) != 16 + n or side not in {"CE", "PE"}:
        return None
    if any(
        right["timestamp"] - left["timestamp"] != timedelta(minutes=1)
        for left, right in zip(rows, rows[1:])
    ):
        return None
    if (
        rows[0]["timestamp"].astimezone(_IST).date()
        != rows[-1]["timestamp"].astimezone(_IST).date()
    ):
        return None
    prior, compression, breakout = rows[:15], rows[15:-1], rows[-1]
    atr = mean(
        max(
            row["high"] - row["low"],
            abs(row["high"] - previous["close"]),
            abs(row["low"] - previous["close"]),
        )
        for previous, row in zip(prior, prior[1:])
    )
    if atr <= 0 or any(row["volume"] <= 0 for row in rows):
        return None
    high = max(row["high"] for row in compression)
    low = min(row["low"] for row in compression)
    sign = 1 if side == "CE" else -1
    boundary = high if side == "CE" else low
    penetration = sign * (breakout["close"] - boundary) / atr
    impulse = sign * (prior[-1]["close"] - prior[-6]["close"]) / atr
    body = sign * (breakout["close"] - breakout["open"])
    span = breakout["high"] - breakout["low"]
    volume_ratio = breakout["volume"] / mean(row["volume"] for row in rows[:-1])
    width = (high - low) / atr
    # Compression must retain the directional impulse rather than retrace it.
    retained = sign * (compression[-1]["close"] - prior[-6]["close"]) / atr
    if not (
        0 < width <= config.max_width_atr
        and impulse >= config.min_impulse_atr
        and retained >= 0.5 * impulse
        and config.min_breakout_atr <= penetration <= config.max_breakout_atr
        and span > 0
        and body / span >= config.min_body_fraction
        and volume_ratio >= config.min_volume_ratio
    ):
        return None
    return {
        "underlying_atr": atr,
        "compression_high": high,
        "compression_low": low,
        "compression_width_atr": width,
        "prior_impulse_atr": impulse,
        "breakout_penetration_atr": penetration,
        "underlying_volume_ratio": volume_ratio,
        "underlying_invalidation": low if side == "CE" else high,
    }


class TrendCompressionBreakoutStrategy(EliteStrategy):
    """Emit only through the existing isolated replay strategy lifecycle."""

    ROLE = "trigger"
    MIN_BARS_REQUIRED = 5

    def __init__(
        self, config: TrendCompressionBreakoutStrategyConfig, indicator_engine: Any
    ) -> None:
        super().__init__(config=config, indicator_engine=indicator_engine)
        self._cfg = config
        self._last_accepted_setup: dict[str, str] = {}

    def get_required_indicators(self) -> list[str]:
        """Request existing strategy context, not a second data pipeline."""
        return [
            "atr",
            "regime",
            "underlying_direction_bias",
            "futures_symbol",
            "spread_pct",
            "quote_depth_valid",
            "tradable_quote",
        ]

    def notify_entry_accepted(self, side: str, *, setup_id: str | None = None) -> None:
        """Consume an accepted underlying setup across selected option strikes."""
        if setup_id:
            self._last_accepted_setup[side] = setup_id

    def _evaluate_signal(
        self,
        symbol: str = "",
        indicators: dict[str, Any] | None = None,
        current_price: float = 0.0,
        position: Any | None = None,
    ) -> EliteSignal | None:
        del position
        self._no_vote("trend_compression_replay_not_enabled")
        if not trend_compression_replay_enabled() or indicators is None:
            return None
        self._no_vote("trend_compression_direction_or_regime_unverified")
        contract = canonical_nifty_option_symbol(symbol)
        future = canonical_nifty_future_symbol(indicators.get("futures_symbol"))
        if not contract or not future:
            return None
        side = contract[-2:]
        if (
            normalize_regime(indicators.get("regime")) is not MarketRegime.TREND
            or indicators.get("underlying_direction_bias") != side
            or indicators.get("direction_resolution_reason") != "spot_futures_agree"
            or indicators.get("context_fresh") is not True
            or indicators.get("stale_data_used")
            or indicators.get("direction_transition") is not False
        ):
            return None
        self._no_vote("trend_compression_quote_unverified")
        bid = _safe_float(indicators.get("bid"))
        ask = _safe_float(indicators.get("ask"))
        option_atr = _safe_float(indicators.get("atr"))
        if (
            bid is None
            or ask is None
            or not 0 < bid <= ask
            or option_atr is None
            or option_atr <= 0
            or not math.isfinite(current_price)
            or current_price <= 0.05
            or indicators.get("quote_depth_valid") is not True
            or indicators.get("tradable_quote") is not True
        ):
            return None

        self._no_vote("trend_compression_completed_history_unverified")
        anchor = _coerce_datetime(indicators.get("latest_bar_ts"))
        if anchor is None or self._indicator_engine is None:
            return None
        n = self._cfg.compression_bars
        if not 3 <= n <= 6:
            return None
        # One bounded history snapshot; no broker/history requests or full-session scan.
        from nifty_scalper_bot.data.normalizers import normalize_history_row

        rows: list[dict[str, Any]] = []
        history = self._indicator_engine.get_history(future, count=24, field="bars")
        for raw in history or ():
            if not isinstance(raw, Mapping):
                continue
            stamp = _coerce_datetime(raw.get("timestamp"))
            if stamp is None or stamp > anchor:
                continue
            row = normalize_history_row(future, raw)
            if row is None:
                continue
            if not (
                row["low"]
                <= min(row["open"], row["close"])
                <= max(row["open"], row["close"])
                <= row["high"]
            ):
                continue
            row["timestamp"] = stamp
            rows.append(row)
        rows.sort(key=lambda row: row["timestamp"])
        if not rows or rows[-1]["timestamp"] != anchor:
            return None
        rows = rows[-(16 + n) :]
        self._no_vote("trend_compression_structure_not_confirmed")
        evidence = compression_breakout(rows, side, self._cfg)
        if evidence is None:
            return None
        setup_id = f"tcb:{future}:{side}:{anchor.isoformat()}"
        if self._last_accepted_setup.get(side) == setup_id:
            self._no_vote("trend_compression_setup_consumed")
            return None

        # Provisional option-premium geometry, not a claim of attainable reward.
        # The existing selected-contract cost, risk and stop gates remain binding.
        distance = min(0.75 * option_atr, 0.08 * ask)
        stop = ask - distance
        target = ask + 2.0 * distance
        if not 0.05 <= stop < ask < target:
            self._no_vote("trend_compression_invalid_premium_geometry")
            return None
        return EliteSignal(
            symbol=symbol,
            signal="BUY",
            confidence=1.0,
            entry_price=ask,
            stop_loss=stop,
            target=target,
            quantity=self._cfg.quantity,
            strategy_name=self.name,
            metadata={
                "role": "trigger",
                "setup_pass": True,
                "setup_id": setup_id,
                "setup_type": "underlying_trend_compression_breakout",
                "source_domain": "futures_completed_bars",
                "side": side,
                "trade_side": side,
                "contract_side": side,
                "underlying_symbol": future,
                "setup_candle_timestamp": anchor.timestamp(),
                "premium_stop_distance": distance,
                "premium_target_rr": 2.0,
                "invalidation_level_domain": "option_premium",
                "requires_runner_execution_validation": True,
                "required_data_present": True,
                "stale_data_used": False,
                **evidence,
            },
        )
