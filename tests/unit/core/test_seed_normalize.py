"""Seed normalization and validation tests.

Seeds are user-controlled input that later drives fetches and search queries,
so both the rejection rules and the canonical forms are pinned here.
"""

from __future__ import annotations

import pytest

from osint_profiler.core.models import SeedType
from osint_profiler.core.seed.normalize import (
    MAX_SEED_LENGTH,
    SeedValidationError,
    normalize_seed,
    turkish_lower,
    turkish_title,
)


class TestTurkishCasing:
    """Python's default casing corrupts Turkish dotted/dotless i."""

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ("IŞIK", "ışık"),
            ("İSTANBUL", "istanbul"),
            ("ERKAN", "erkan"),
            ("ŞAHİN", "şahin"),
        ],
    )
    def test_lowercase(self, value: str, expected: str) -> None:
        assert turkish_lower(value) == expected

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ("ERKAN ŞAHİN", "Erkan Şahin"),
            ("ışık yılmaz", "Işık Yılmaz"),
            ("istanbul", "İstanbul"),
        ],
    )
    def test_title_case(self, value: str, expected: str) -> None:
        assert turkish_title(value) == expected

    def test_full_name_seed_keeps_turkish_characters(self) -> None:
        """Regression: this used to produce 'Şahi̇n' with a stray combining dot."""
        assert normalize_seed(SeedType.FULL_NAME, "ERKAN ŞAHİN") == "Erkan Şahin"


class TestUnsafeUrlSchemes:
    """Only public web URLs may become seeds."""

    @pytest.mark.parametrize(
        "value",
        [
            "javascript:alert(1)",
            "file:///etc/passwd",
            "data:text/html,<script>alert(1)</script>",
            "mailto:someone@example.com",
            "ftp://example.com/x",
        ],
    )
    def test_scheme_is_rejected(self, value: str) -> None:
        with pytest.raises(SeedValidationError, match="scheme"):
            normalize_seed(SeedType.WEBSITE, value)

    @pytest.mark.parametrize("scheme", ["http", "https", "HTTPS", "HtTp"])
    def test_web_schemes_are_accepted(self, scheme: str) -> None:
        result = normalize_seed(SeedType.WEBSITE, f"{scheme}://example.com/about")
        assert result.startswith(scheme.lower())

    def test_bare_host_gets_https(self) -> None:
        assert normalize_seed(SeedType.WEBSITE, "example.com/about") == (
            "https://example.com/about"
        )

    def test_port_is_preserved(self) -> None:
        assert normalize_seed(SeedType.WEBSITE, "HTTPS://Example.com:8443/x") == (
            "https://example.com:8443/x"
        )

    def test_invalid_port_is_rejected(self) -> None:
        with pytest.raises(SeedValidationError, match="port"):
            normalize_seed(SeedType.WEBSITE, "https://example.com:notaport/x")


class TestEmailValidation:
    @pytest.mark.parametrize(
        "value",
        [
            "not-an-email-at-all",
            "a@b@c@example.com",
            "@example.com",
            "user@",
            "user@nodot",
        ],
    )
    def test_malformed_is_rejected(self, value: str) -> None:
        with pytest.raises(SeedValidationError):
            normalize_seed(SeedType.EMAIL, value)

    def test_valid_email_is_lowercased(self) -> None:
        assert normalize_seed(SeedType.EMAIL, "  Erkan@Example.COM ") == (
            "erkan@example.com"
        )


class TestDomainValidation:
    @pytest.mark.parametrize(
        "value",
        ["not a domain!!", "nodot", "-leading.example.com", "exa mple.com"],
    )
    def test_malformed_is_rejected(self, value: str) -> None:
        with pytest.raises(SeedValidationError):
            normalize_seed(SeedType.DOMAIN, value)

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ("https://Example.com/path?q=1", "example.com"),
            ("Example.COM", "example.com"),
            ("example.com.", "example.com"),
            ("user@example.com", "example.com"),
            ("example.com:8080", "example.com"),
        ],
    )
    def test_reduced_to_bare_host(self, value: str, expected: str) -> None:
        assert normalize_seed(SeedType.DOMAIN, value) == expected

    def test_ip_literal_is_accepted(self) -> None:
        """Reachability is the fetcher's SSRF guard to enforce, not the parser's."""
        assert normalize_seed(SeedType.DOMAIN, "93.184.216.34") == "93.184.216.34"


class TestUsernameValidation:
    @pytest.mark.parametrize(
        "value",
        ["user name with spaces", "../../etc/passwd", "user/name", "a" * 100],
    )
    def test_malformed_is_rejected(self, value: str) -> None:
        with pytest.raises(SeedValidationError):
            normalize_seed(SeedType.USERNAME, value)

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ("  ERKAN_sahin  ", "erkan_sahin"),
            ("erkan.sahin", "erkan.sahin"),
            ("erkan-sahin", "erkan-sahin"),
        ],
    )
    def test_valid_username_is_normalized(self, value: str, expected: str) -> None:
        assert normalize_seed(SeedType.USERNAME, value) == expected

    def test_handles_use_invariant_casing_not_turkish(self) -> None:
        """A handle is a platform identifier, not a Turkish word.

        Turkish casing would fold ASCII 'I' to 'ı', turning ERKAN_SAHIN into
        erkan_sahın — a different account entirely.
        """
        assert normalize_seed(SeedType.USERNAME, "ERKAN_SAHIN") == "erkan_sahin"

    def test_email_uses_invariant_casing(self) -> None:
        assert normalize_seed(SeedType.EMAIL, "ERKAN.SAHIN@EXAMPLE.COM") == (
            "erkan.sahin@example.com"
        )

    def test_domain_uses_invariant_casing(self) -> None:
        assert normalize_seed(SeedType.DOMAIN, "BILGI.EXAMPLE.COM") == (
            "bilgi.example.com"
        )


class TestGeneralRules:
    def test_blank_is_rejected(self) -> None:
        with pytest.raises(SeedValidationError, match="required"):
            normalize_seed(SeedType.CITY, "   ")

    @pytest.mark.parametrize(
        ("seed_type", "value"),
        [
            (SeedType.CITY, "<şehrin>"),
            (SeedType.CITY, "  < şehrin > "),
            (SeedType.CITY, "{city}"),
            (SeedType.COMPANY, "{{ company }}"),
            (SeedType.SCHOOL, "${SCHOOL}"),
            (SeedType.FULL_NAME, "<ad> <soyad>"),
            (SeedType.FULL_NAME, "Erkan <soyad>"),
            (SeedType.USERNAME, "<username>"),
            (SeedType.EMAIL, "<ad>@example.com"),
            (SeedType.DOMAIN, "<domain>"),
            (SeedType.WEBSITE, "https://github.com/<kullanıcı>"),
        ],
    )
    def test_a_template_value_is_rejected(self, seed_type: SeedType, value: str) -> None:
        """One was stored as a city and helped to open the gate."""
        with pytest.raises(SeedValidationError, match="placeholder"):
            normalize_seed(seed_type, value)

    @pytest.mark.parametrize(
        ("seed_type", "value"),
        [
            (SeedType.FULL_NAME, "Çağrı Öğüt Işık"),
            (SeedType.FULL_NAME, "Erkan Şahin Jr."),
            (SeedType.CITY, "Şehirköy"),
            (SeedType.CITY, "Elazığ (Merkez)"),
            (SeedType.CITY, "City"),
            (SeedType.COMPANY, "I <3 Kebap"),
            (SeedType.COMPANY, "A > B Yazılım"),
            (SeedType.COMPANY, "Şirket {Holding} A.Ş."),
            (SeedType.COMPANY, "[x] Labs"),
            (SeedType.WEBSITE, "https://example.com/a?b=1&c={d}"),
        ],
    )
    def test_a_real_value_is_not_taken_for_one(self, seed_type: SeedType, value: str) -> None:
        assert normalize_seed(seed_type, value) == value

    def test_oversized_value_is_rejected(self) -> None:
        with pytest.raises(SeedValidationError, match="exceeds"):
            normalize_seed(SeedType.FULL_NAME, "x" * (MAX_SEED_LENGTH + 1))

    def test_internal_whitespace_is_collapsed(self) -> None:
        assert normalize_seed(SeedType.CITY, "  Elazığ   Merkez  ") == "Elazığ Merkez"

    def test_freeform_types_keep_their_text(self) -> None:
        assert normalize_seed(SeedType.COMPANY, "Example Corp") == "Example Corp"

    def test_unicode_is_nfc_normalized(self) -> None:
        """Decomposed and precomposed forms must compare equal."""
        decomposed = "Elaziğ"  # g + combining breve
        precomposed = "Elaziğ"
        assert normalize_seed(SeedType.CITY, decomposed) == normalize_seed(
            SeedType.CITY, precomposed
        )
