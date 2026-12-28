from __future__ import annotations

import os

import pytest

from nifty_scalper_bot.config.env_utils import (
    LIVE_DAILY_LOSS_PCT,
    LIVE_PER_TRADE_RISK_PCT,
    normalise_live_env_defaults,
)
from nifty_scalper_bot.config.settings import _build_risk_settings


@pytest.fixture(autouse=True)
def _not_production_migration(monkeypatch):
    monkeypatch.delenv("DEPLOYMENT_PLATFORM", raising=False)
    monkeypatch.delenv("PRODUCTION_LIVE_DEFAULT_INITIALIZED", raising=False)
    monkeypatch.delenv("PRODUCTION_DEFAULT_LIVE", raising=False)
    for key in (
        "RISK__PER_TRADE_RISK_PCT",
        "RISK_PER_TRADE_PCT",
        "PER_TRADE_RISK_PCT",
        "RISK_DAILY_LOSS_PCT",
        "RISK_DAILY_PNL_CAP_PCT",
        "RISK_MAX_DAILY_LOSS_PCT",
        "DAILY_PNL_CAP_PCT",
        "RISK__MAX_DAY_LOSS",
        "RISK_MAX_DAY_LOSS",
    ):
        monkeypatch.setenv(key, os.getenv(key, ""))
        monkeypatch.delenv(key)


@pytest.mark.parametrize(
    ("previous_limit", "expected_trade", "expected_day"),
    [
        ("2.0", "8.0", "10.0"),
        ("5.0", "8.0", "10.0"),
        ("12.0", "8.0", "10.0"),
        ("7.0", "7.0", "7.0"),
        ("1.5", "1.5", "1.5"),
    ],
)
def test_live_mode_migrates_superseded_caps_but_preserves_other_stricter_caps(
    monkeypatch, previous_limit, expected_trade, expected_day
) -> None:
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("RISK__PER_TRADE_RISK_PCT", previous_limit)
    monkeypatch.setenv("RISK_PER_TRADE_PCT", previous_limit)
    monkeypatch.setenv("PER_TRADE_RISK_PCT", previous_limit)
    monkeypatch.setenv("RISK_DAILY_LOSS_PCT", previous_limit)
    monkeypatch.setenv("RISK_DAILY_PNL_CAP_PCT", previous_limit)
    monkeypatch.setenv("RISK_MAX_DAILY_LOSS_PCT", previous_limit)
    monkeypatch.setenv("DAILY_PNL_CAP_PCT", previous_limit)

    normalise_live_env_defaults()

    assert LIVE_PER_TRADE_RISK_PCT == "8.0"
    assert LIVE_DAILY_LOSS_PCT == "10.0"
    assert os.environ["RISK__PER_TRADE_RISK_PCT"] == expected_trade
    assert os.environ["RISK_PER_TRADE_PCT"] == expected_trade
    assert os.environ["PER_TRADE_RISK_PCT"] == expected_trade
    assert os.environ["RISK_DAILY_LOSS_PCT"] == expected_day
    assert os.environ["RISK_DAILY_PNL_CAP_PCT"] == expected_day
    assert os.environ["RISK_MAX_DAILY_LOSS_PCT"] == expected_day
    assert os.environ["DAILY_PNL_CAP_PCT"] == expected_day

    settings = _build_risk_settings()
    assert settings.per_trade_risk_pct == pytest.approx(float(expected_trade))
    assert settings.daily_loss_pct == pytest.approx(float(expected_day))
    assert settings.daily_pnl_cap_pct == pytest.approx(float(expected_day))


def test_live_conflicting_aliases_choose_strictest_limit(monkeypatch) -> None:
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("RISK__PER_TRADE_RISK_PCT", "4.0")
    monkeypatch.setenv("RISK_PER_TRADE_PCT", "0.75")
    monkeypatch.setenv("RISK_DAILY_LOSS_PCT", "4.5")
    monkeypatch.setenv("RISK_DAILY_PNL_CAP_PCT", "1.5")
    monkeypatch.setenv("RISK_MAX_DAILY_LOSS_PCT", "2.5")
    monkeypatch.setenv("DAILY_PNL_CAP_PCT", "6.0")

    normalise_live_env_defaults()

    assert os.environ["RISK__PER_TRADE_RISK_PCT"] == "0.75"
    assert os.environ["RISK_PER_TRADE_PCT"] == "0.75"
    assert os.environ["RISK_DAILY_LOSS_PCT"] == "1.5"
    assert os.environ["RISK_DAILY_PNL_CAP_PCT"] == "1.5"
    assert os.environ["RISK_MAX_DAILY_LOSS_PCT"] == "1.5"
    assert os.environ["DAILY_PNL_CAP_PCT"] == "1.5"
    assert _build_risk_settings().per_trade_risk_pct == pytest.approx(0.75)


@pytest.mark.parametrize("invalid", ["garbage", "-1", "0", "nan", "inf"])
def test_invalid_live_risk_limit_fails_closed_before_authorization(
    monkeypatch, invalid
) -> None:
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("RISK__PER_TRADE_RISK_PCT", invalid)

    with pytest.raises(ValueError, match="RISK__PER_TRADE_RISK_PCT"):
        normalise_live_env_defaults()
    assert os.getenv("ENABLE_LIVE") == "false"
    assert os.getenv("EXECUTION_MODE") == "SHADOW"
    assert os.getenv("ENABLE_LIVE_TRADING") == "false"
    assert os.getenv("ORDERS__ENABLE_LIVE") == "false"


def test_non_live_mode_does_not_relax_explicit_risk_limits(monkeypatch) -> None:
    monkeypatch.setenv("ENABLE_LIVE", "false")
    monkeypatch.setenv("ENABLE_LIVE_TRADING", "false")
    monkeypatch.setenv("EXECUTION_MODE", "PAPER")
    monkeypatch.setenv("RISK__PER_TRADE_RISK_PCT", "1.0")
    monkeypatch.setenv("RISK_PER_TRADE_PCT", "1.0")
    monkeypatch.setenv("RISK_DAILY_LOSS_PCT", "2.0")
    monkeypatch.setenv("RISK_DAILY_PNL_CAP_PCT", "2.0")

    normalise_live_env_defaults()

    assert os.environ["RISK__PER_TRADE_RISK_PCT"] == "1.0"
    assert os.environ["RISK_PER_TRADE_PCT"] == "1.0"
    assert os.environ["RISK_DAILY_LOSS_PCT"] == "2.0"
    assert os.environ["RISK_DAILY_PNL_CAP_PCT"] == "2.0"


def _track_admission_test_environment(monkeypatch) -> None:
    """Restore values normalized directly into os.environ after tests."""
    for key in (
        "SMC_SUSTAINED_FLOW_CONFIRMATION_ENABLED",
        "VWAP_TREND_RETEST_EXTENSION_ENABLED",
        "ORDERFLOW_OFI_ADAPTIVE_HOLDOFF_ENABLED",
        "ENABLE_LIVE_TRADING",
        "ORDERS__ENABLE_LIVE",
        "PAPER__ENABLED",
        "PAPER_MODE",
        "SHADOW_MODE",
        "RISK__PER_TRADE_RISK_PCT",
        "RISK_PER_TRADE_PCT",
        "RISK_DAILY_LOSS_PCT",
        "RISK_DAILY_PNL_CAP_PCT",
        "RISK_MAX_DAILY_LOSS_PCT",
        "DAILY_PNL_CAP_PCT",
        "RISK__MAX_DAY_LOSS",
        "RISK_MAX_DAY_LOSS",
        "PER_TRADE_RISK_PCT",
    ):
        monkeypatch.setenv(key, os.getenv(key, ""))


_ENTRY_FLAGS = (
    "SMC_SUSTAINED_FLOW_CONFIRMATION_ENABLED",
    "VWAP_TREND_RETEST_EXTENSION_ENABLED",
    "ORDERFLOW_OFI_ADAPTIVE_HOLDOFF_ENABLED",
)


@pytest.mark.parametrize("platform", ["aws_lightsail", "railway", ""])
def test_live_entry_defaults_use_execution_mode_not_host(
    monkeypatch, caplog, platform
) -> None:
    _track_admission_test_environment(monkeypatch)
    monkeypatch.setenv("DEPLOYMENT_PLATFORM", platform)
    monkeypatch.setenv("PRODUCTION_LIVE_DEFAULT_INITIALIZED", "true")
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    for key in _ENTRY_FLAGS:
        monkeypatch.delenv(key, raising=False)

    normalise_live_env_defaults()
    assert all(os.environ[key] == "true" for key in _ENTRY_FLAGS)
    assert "SMC_SUSTAINED_FLOW_ADMISSION_CONFIG enabled=True" in caplog.text
    assert "LIVE_ENTRY_QUALITY_CONFIG vwap_retest=True adaptive_ofi=True" in caplog.text


@pytest.mark.parametrize("disabled_flag", _ENTRY_FLAGS)
def test_live_entry_flags_retain_independent_false_override(
    monkeypatch, disabled_flag
) -> None:
    _track_admission_test_environment(monkeypatch)
    monkeypatch.setenv("DEPLOYMENT_PLATFORM", "railway")
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    for key in _ENTRY_FLAGS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv(disabled_flag, "false")

    normalise_live_env_defaults()
    for key in _ENTRY_FLAGS:
        assert os.environ[key] == ("false" if key == disabled_flag else "true")
    normalise_live_env_defaults()
    assert os.environ[disabled_flag] == "false"


@pytest.mark.parametrize("platform", ["aws_lightsail", "railway", ""])
@pytest.mark.parametrize("mode", ["PAPER", "SHADOW"])
def test_nonlive_entry_features_remain_unset(monkeypatch, platform, mode) -> None:
    _track_admission_test_environment(monkeypatch)
    monkeypatch.setenv("DEPLOYMENT_PLATFORM", platform)
    monkeypatch.setenv("PRODUCTION_LIVE_DEFAULT_INITIALIZED", "true")
    monkeypatch.setenv("ENABLE_LIVE", "false")
    monkeypatch.setenv("EXECUTION_MODE", mode)
    for key in _ENTRY_FLAGS:
        monkeypatch.delenv(key, raising=False)

    normalise_live_env_defaults()
    assert all(os.getenv(key) is None for key in _ENTRY_FLAGS)


@pytest.mark.parametrize(
    ("mode", "enable_live"),
    [("LIVE", "false"), ("PAPER", "true")],
)
def test_inconsistent_mode_flags_do_not_admit_live_features(
    monkeypatch, mode, enable_live
) -> None:
    _track_admission_test_environment(monkeypatch)
    monkeypatch.setenv("DEPLOYMENT_PLATFORM", "railway")
    monkeypatch.setenv("EXECUTION_MODE", mode)
    monkeypatch.setenv("ENABLE_LIVE", enable_live)
    for key in _ENTRY_FLAGS:
        monkeypatch.delenv(key, raising=False)

    normalise_live_env_defaults()
    assert all(os.getenv(key) is None for key in _ENTRY_FLAGS)


def test_retired_percent_aliases_are_migrated_idempotently(
    monkeypatch,
) -> None:
    _track_admission_test_environment(monkeypatch)
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    for key in ("RISK__PER_TRADE_RISK_PCT", "RISK_PER_TRADE_PCT"):
        monkeypatch.setenv(key, "5.0")
    monkeypatch.setenv("RISK_DAILY_LOSS_PCT", "5.0")
    monkeypatch.setenv("RISK_DAILY_PNL_CAP_PCT", "2.00")
    monkeypatch.setenv("RISK_MAX_DAILY_LOSS_PCT", "5.0")
    monkeypatch.setenv("DAILY_PNL_CAP_PCT", "5.0")

    normalise_live_env_defaults()

    assert os.environ["RISK_DAILY_LOSS_PCT"] == "10.0"
    assert os.environ["RISK_DAILY_PNL_CAP_PCT"] == "10.0"
    assert os.environ["RISK_MAX_DAILY_LOSS_PCT"] == "10.0"
    assert os.environ["DAILY_PNL_CAP_PCT"] == "10.0"
    assert _build_risk_settings().daily_loss_pct == pytest.approx(10.0)
    # A second normalization must not reintroduce the retired 2% or 5% cap.
    normalise_live_env_defaults()
    assert _build_risk_settings().daily_loss_pct == pytest.approx(10.0)


def test_unset_risk_settings_use_requested_8_and_10pct_policy(monkeypatch) -> None:
    for key in (
        "RISK_DAILY_LOSS_PCT",
        "RISK_DAILY_PNL_CAP_PCT",
        "RISK__PER_TRADE_RISK_PCT",
        "RISK_PER_TRADE_PCT",
    ):
        monkeypatch.delenv(key, raising=False)
    risk = _build_risk_settings()
    assert risk.daily_loss_pct == pytest.approx(10.0)
    assert risk.daily_pnl_cap_pct == pytest.approx(10.0)
    assert risk.per_trade_risk_pct == pytest.approx(8.0)


def test_unset_absolute_cap_does_not_impose_a_fixed_rupee_ceiling(monkeypatch) -> None:
    monkeypatch.delenv("RISK__MAX_DAY_LOSS", raising=False)
    monkeypatch.delenv("RISK_MAX_DAY_LOSS", raising=False)
    settings = _build_risk_settings()
    assert settings.max_daily_loss_absolute == pytest.approx(0.0)


@pytest.mark.parametrize("legacy", ["773.0", "773", "0.0"])
def test_retired_absolute_cap_is_disabled_for_live_policy(monkeypatch, legacy) -> None:
    _track_admission_test_environment(monkeypatch)
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("RISK__MAX_DAY_LOSS", legacy)
    monkeypatch.setenv("RISK_MAX_DAY_LOSS", legacy)
    normalise_live_env_defaults()
    assert _build_risk_settings().max_daily_loss_absolute == 0.0
    assert os.environ["RISK__MAX_DAY_LOSS"] == "0.0"
    assert os.environ["RISK_MAX_DAY_LOSS"] == "0.0"


def test_explicit_independent_tighter_absolute_override_still_wins(monkeypatch) -> None:
    _track_admission_test_environment(monkeypatch)
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("RISK__MAX_DAY_LOSS", "773")
    monkeypatch.setenv("RISK_MAX_DAY_LOSS", "500")
    normalise_live_env_defaults()
    assert _build_risk_settings().max_daily_loss_absolute == 500.0


@pytest.mark.parametrize("invalid", ["garbage", "-1", "nan", "inf"])
def test_invalid_absolute_cap_fails_closed(monkeypatch, invalid) -> None:
    _track_admission_test_environment(monkeypatch)
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("RISK__MAX_DAY_LOSS", invalid)
    with pytest.raises(ValueError, match="RISK__MAX_DAY_LOSS"):
        normalise_live_env_defaults()
    assert os.environ["ORDERS__ENABLE_LIVE"] == "false"


def test_live_absolute_ceiling_respects_stricter_operator_override(monkeypatch) -> None:
    monkeypatch.delenv("RISK__MAX_DAY_LOSS", raising=False)
    monkeypatch.setenv("RISK_MAX_DAY_LOSS", "500")
    assert _build_risk_settings().max_daily_loss_absolute == pytest.approx(500.0)
