"""Unit tests for application configuration."""

from __future__ import annotations

import os

import pytest
from pydantic import ValidationError

from osint_profiler.config import AppSettings, InvestigationDepth, PrivacyMode


class TestAppSettingsDefaults:
    """Verify sane default configuration values."""

    def test_default_privacy_mode(self) -> None:
        settings = AppSettings()
        assert settings.privacy_mode == PrivacyMode.STRICT_LOCAL

    def test_default_depth(self) -> None:
        settings = AppSettings()
        assert settings.default_depth == InvestigationDepth.STANDARD

    def test_default_max_cost(self) -> None:
        settings = AppSettings()
        assert settings.max_cost == 5.00

    def test_default_database_url(self) -> None:
        settings = AppSettings()
        assert "sqlite" in settings.database_url

    def test_no_default_api_keys(self) -> None:
        """BYOK: No API keys should have default values."""
        settings = AppSettings()
        assert settings.ai_provider == ""
        assert settings.search_provider == ""


class TestAppSettingsFromEnv:
    """Verify settings can be overridden via environment variables."""

    def test_privacy_mode_from_env(self, monkeypatch: object) -> None:
        os.environ["OSINT_PRIVACY_MODE"] = "cloud_assisted"
        try:
            settings = AppSettings()
            assert settings.privacy_mode == PrivacyMode.CLOUD_ASSISTED
        finally:
            del os.environ["OSINT_PRIVACY_MODE"]

    def test_max_cost_from_env(self, monkeypatch: object) -> None:
        os.environ["OSINT_MAX_COST"] = "10.50"
        try:
            settings = AppSettings()
            assert settings.max_cost == 10.50
        finally:
            del os.environ["OSINT_MAX_COST"]


class TestPrivacyModeEnum:
    """Verify privacy mode enumeration."""

    def test_strict_local_value(self) -> None:
        assert PrivacyMode.STRICT_LOCAL.value == "strict_local"

    def test_cloud_assisted_value(self) -> None:
        assert PrivacyMode.CLOUD_ASSISTED.value == "cloud_assisted"


class TestInvestigationDepthEnum:
    """Verify investigation depth enumeration."""

    def test_all_depths_exist(self) -> None:
        depths = {d.value for d in InvestigationDepth}
        assert depths == {"quick", "standard", "deep"}


@pytest.mark.parametrize("name", ["OSINT_MAX_COST", "OSINT_PRICE_PER_SEARCH"])
@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "-1"])
def test_a_cost_must_be_a_real_amount(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError, match=name.removeprefix("OSINT_").lower()):
        AppSettings()
