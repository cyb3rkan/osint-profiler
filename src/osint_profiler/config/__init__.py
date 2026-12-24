"""OSINT Profiler — Application configuration skeleton.

Configuration is loaded from environment variables and/or .env files.
No secrets are hard-coded. All provider keys come from the user (BYOK).
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from osint_profiler.core.budget.model import Prices
from osint_profiler.core.collectors.domain.dns import DEFAULT_DOH_ENDPOINT
from osint_profiler.core.models import InvestigationDepth

__all__ = [
    "AppSettings",
    "InvestigationDepth",
    "Prices",
    "PrivacyMode",
    "get_settings",
]


#: A sum in USD. A ceiling of NaN would never be reached, so it is not one.
Amount = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class PrivacyMode(StrEnum):
    """Privacy mode controls where data is processed."""

    STRICT_LOCAL = "strict_local"
    CLOUD_ASSISTED = "cloud_assisted"


class AppSettings(BaseSettings):
    """Root application settings — sourced from environment / .env file.

    No default API keys are provided. Users supply their own (BYOK model).
    """

    model_config = SettingsConfigDict(
        env_prefix="OSINT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Privacy ---
    privacy_mode: PrivacyMode = PrivacyMode.STRICT_LOCAL

    # --- AI Provider ---
    ai_provider: str = ""

    # --- Search Provider ---
    search_provider: str = ""

    # --- DNS Resolver ---
    # Domain lookups go over DNS-over-HTTPS so they pass through the same
    # guarded HTTP client as everything else. The trade-off is that this
    # resolver sees which domains are looked up, so it is configurable.
    doh_endpoint: str = DEFAULT_DOH_ENDPOINT

    # --- Database ---
    database_url: str = "sqlite:///osint_profiler.db"

    # --- HTTP API (§56) ---
    # Comma-separated origins allowed to call the API from a browser. Empty by
    # default, which sends no CORS headers at all: the bundled frontend is
    # served from this same origin and needs no grant. Anything else is a
    # deliberate decision by an operator who has a reason, and this server has
    # no authentication of its own to fall back on if that decision is wrong.
    api_allowed_origins: str = ""

    # --- Investigation defaults ---
    default_depth: InvestigationDepth = InvestigationDepth.STANDARD
    max_cost: Amount = 5.00

    # --- Provider prices (USD) ---
    # Every price defaults to zero, and that is deliberate. Provider pricing
    # changes, so a hard-coded rate ages into a wrong answer that reads as
    # authoritative. An unpriced run under-reports visibly; a wrongly-priced
    # one does not.
    price_per_search: Amount = 0.0
    price_per_fetch: Amount = 0.0
    price_per_1k_ai_tokens: Amount = 0.0
    price_per_image: Amount = 0.0

    def prices(self) -> Prices:
        """The configured provider prices, as the budget engine wants them."""
        return Prices(
            per_search=self.price_per_search,
            per_fetch=self.price_per_fetch,
            per_1k_ai_tokens=self.price_per_1k_ai_tokens,
            per_image=self.price_per_image,
        )


def get_settings() -> AppSettings:
    """Create and return application settings (reads env / .env)."""
    return AppSettings()
