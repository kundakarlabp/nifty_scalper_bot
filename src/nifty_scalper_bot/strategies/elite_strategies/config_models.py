"""Purpose: Define and validate elite strategy configuration interfaces.

Responsibilities: Maintain inherited dataclass configs and the aggregate
EliteStrategiesSettings registry. RangeVWAPReclaimStrategyConfig carries
prespecified, unvalidated research thresholds; they do not authorize trades.
Its optional fixed cash ceiling defaults to absent; LIVE uses the risk owner.
TrendCompressionBreakoutStrategyConfig defines the opt-in live/replay retest.
Safety: Existing SMC, VWAPPro, ORB and broker-risk configurations are unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(slots=True)
class EliteStrategyConfig:
    """Base configuration shared by all elite strategies."""

    enabled: bool = True
    cooldown_seconds: float = 60.0

    # Context Injection Fields: Populated at runtime by the Strategy Engine
    symbol: Optional[str] = None
    quantity: int = 1

    def __post_init__(self) -> None:
        """Validate and self-heal configuration values."""
        if self.cooldown_seconds < 0:
            self.cooldown_seconds = 0.0

        if self.quantity <= 0:
            self.quantity = 1


# --- Strategy Specific Configurations ---


@dataclass(slots=True)
class SMCStrategyConfig(EliteStrategyConfig):
    """SMC Liquidity sweep and participation thresholds."""

    sweep_distance_points: float = 15.0
    volume_spike_mult: float = 2.0


@dataclass(slots=True)
class VWAPProStrategyConfig(EliteStrategyConfig):
    """VWAP Pro structural and warm-up configuration.

    ``proximity_pct`` is expressed in percentage points (0.15 == 0.15%) and is
    consumed directly by :class:`VWAPProStrategy`. ``ema_period`` is the native
    history warm-up floor for the existing EMA-aware context contract; it does
    not create another admission layer or a second direction authority.
    """

    ema_period: int = 50
    proximity_pct: float = 0.15


@dataclass(slots=True)
class RangeVWAPReclaimStrategyConfig(EliteStrategyConfig):
    """Prespecified uncalibrated thresholds for guarded research/live pilot."""

    min_history_bars: int = 40
    band_atr_multiple: float = 0.80
    band_sigma_multiple: float = 1.10
    max_vwap_slope_bps_per_min: float = 1.20
    max_directional_efficiency: float = 0.35
    max_range_width_atr: float = 6.0
    min_reclaim_volume_ratio: float = 0.85
    min_remaining_center_gap_atr: float = 0.75
    max_secondary_center_deviation_atr: float = 1.00
    # A bounded, higher-quality failed-breakout exception is permitted only
    # within the existing guarded Range VWAP pilot. Not a generic relaxation.
    enable_conditional_center_tolerance: bool = True
    max_conditional_center_deviation_atr: float = 1.25
    min_failed_breakout_reentry_atr: float = 0.15
    max_failed_breakout_recent_tr_ratio: float = 1.50
    min_conditional_option_ofi_3s: float = 0.20
    min_conditional_net_reward_risk: float = 1.75
    max_exchange_vwap_disagreement_atr: float = 0.50
    min_band_reentry_atr: float = 0.10
    min_reclaim_body_fraction: float = 0.30
    min_regime_completed_bars: int = 2
    max_option_spread_pct: float = 0.40
    slippage_stress_bps: float = 25.0
    # Preserve legacy target setting as a *maximum* research ceiling, not
    # an assumed reachable option target (now futures/delta derived).
    gross_target_r: float = 2.5
    min_net_reward_risk: float = 1.5
    # Optional research ceiling; LIVE risk is owned by RiskManager's
    # percentage and remaining-day budget, not a legacy fixed rupee cap.
    max_trade_cash_risk: float | None = None
    min_abs_option_delta: float = 0.25
    max_abs_option_delta: float = 0.85
    target_delta_haircut: float = 0.80  # Retained for old config serialization.
    assumed_hold_minutes: float = 15.0
    unknown_theta_haircut_pct: float = 1.0
    unknown_iv_haircut_pct: float = 1.0
    adverse_iv_change_points: float = 1.0
    adverse_basis_change_atr: float = 0.10
    minimum_days_to_expiry: int = 1
    max_near_atm_distance_points: float = 50.0


@dataclass(slots=True)
class OIMaxPainStrategyConfig(EliteStrategyConfig):
    """OI Max Pain: Mean reversion thresholds."""

    min_deviation_pct: float = 0.5


@dataclass(slots=True)
class GammaScalpingStrategyConfig(EliteStrategyConfig):
    """Gamma Scalper: Acceleration thresholds."""

    min_gamma: float = 0.0005


@dataclass(slots=True)
class TuesdayGammaBuyerStrategyConfig(EliteStrategyConfig):
    """Tuesday Gamma Buyer: expiry day and ATR-risk controls."""

    atr_multiplier: float = 1.2
    target_multiplier: float = 1.8


@dataclass(slots=True)
class CPRBreakoutStrategyConfig(EliteStrategyConfig):
    """CPR Breakout: Pivot width thresholds."""

    narrow_cpr_threshold: float = 0.25


@dataclass(slots=True)
class OrderFlowStrategyConfig(EliteStrategyConfig):
    """OrderFlow native microstructure context thresholds.

    ``large_order_threshold_pct`` becomes the normalized depth-imbalance support
    floor. ``imbalance_ratio_min`` is converted to normalized imbalance for
    strong-depth confirmation. Both are consumed directly by OrderFlowStrategy.
    """

    imbalance_ratio_min: float = 2.8
    large_order_threshold_pct: float = 15.0


@dataclass(slots=True)
class BBSqueezeStrategyConfig(EliteStrategyConfig):
    """BB Squeeze: Volatility thresholds."""

    squeeze_threshold_pct: float = 0.5


@dataclass(slots=True)
class RSIDivergenceStrategyConfig(EliteStrategyConfig):
    """RSI Divergence: Oscillator periods."""

    rsi_period: int = 14


@dataclass(slots=True)
class ORBProStrategyConfig(EliteStrategyConfig):
    """ORB Pro: Time-based range thresholds."""

    orb_minutes: int = 15


@dataclass(slots=True)
class TrendCompressionBreakoutStrategyConfig(EliteStrategyConfig):
    """Bounded continuation parameters; not a claim of calibrated profitability."""

    compression_bars: int = 4
    max_width_atr: float = 1.5
    min_impulse_atr: float = 1.0
    min_breakout_atr: float = 0.10
    max_breakout_atr: float = 0.75
    min_body_fraction: float = 0.50
    min_volume_ratio: float = 1.20


@dataclass(slots=True)
class StraddleThetaStrategyConfig(EliteStrategyConfig):
    """Legacy theta settings retained until a canonical multi-leg contract exists."""

    adx_threshold: float = 25.0
    min_iv: float = 12.0


@dataclass(slots=True)
class EliteStrategiesSettings:
    """Aggregate configuration for the elite strategy suite."""

    max_concurrent_strategies: int = 3
    position_size_pct: float = 2.0

    smc: SMCStrategyConfig = field(default_factory=SMCStrategyConfig)
    vwap: VWAPProStrategyConfig = field(default_factory=VWAPProStrategyConfig)
    range_vwap: RangeVWAPReclaimStrategyConfig = field(
        default_factory=RangeVWAPReclaimStrategyConfig
    )
    oi_max_pain: OIMaxPainStrategyConfig = field(
        default_factory=OIMaxPainStrategyConfig
    )
    gamma_scalping: GammaScalpingStrategyConfig = field(
        default_factory=GammaScalpingStrategyConfig
    )
    tuesday_gamma_buyer: TuesdayGammaBuyerStrategyConfig = field(
        default_factory=TuesdayGammaBuyerStrategyConfig
    )
    cpr: CPRBreakoutStrategyConfig = field(default_factory=CPRBreakoutStrategyConfig)
    order_flow: OrderFlowStrategyConfig = field(default_factory=OrderFlowStrategyConfig)
    bb_squeeze: BBSqueezeStrategyConfig = field(default_factory=BBSqueezeStrategyConfig)
    rsi_div: RSIDivergenceStrategyConfig = field(
        default_factory=RSIDivergenceStrategyConfig
    )
    orb: ORBProStrategyConfig = field(default_factory=ORBProStrategyConfig)
    trend_compression_breakout: TrendCompressionBreakoutStrategyConfig = field(
        default_factory=TrendCompressionBreakoutStrategyConfig
    )
    # Parse compatibility only; the single-leg placeholder runtime was retired.
    straddle: StraddleThetaStrategyConfig = field(
        default_factory=StraddleThetaStrategyConfig
    )

    def __post_init__(self) -> None:
        """Final aggregate validation."""
        if self.max_concurrent_strategies <= 0:
            self.max_concurrent_strategies = 1
        if self.position_size_pct < 0:
            self.position_size_pct = 0.0


__all__ = [
    "EliteStrategyConfig",
    "SMCStrategyConfig",
    "VWAPProStrategyConfig",
    "RangeVWAPReclaimStrategyConfig",
    "OIMaxPainStrategyConfig",
    "GammaScalpingStrategyConfig",
    "TuesdayGammaBuyerStrategyConfig",
    "CPRBreakoutStrategyConfig",
    "OrderFlowStrategyConfig",
    "BBSqueezeStrategyConfig",
    "RSIDivergenceStrategyConfig",
    "ORBProStrategyConfig",
    "TrendCompressionBreakoutStrategyConfig",
    "StraddleThetaStrategyConfig",
    "EliteStrategiesSettings",
]
