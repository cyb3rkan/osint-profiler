"""Cache fingerprinting tests.

Two failure modes are under test throughout: equivalent requests that miss
(wasted fetches) and inequivalent requests that collide (one page's content
served as another's).
"""

from __future__ import annotations

import pytest

from osint_profiler.core.cache.fingerprint import (
    normalize_query_text,
    normalize_url,
    search_fingerprint,
    url_fingerprint,
)


class TestEquivalentUrlsShareAKey:
    @pytest.mark.parametrize(
        "variant",
        [
            "https://example.com/about",
            "https://example.com/about/",
            "https://EXAMPLE.com/about",
            "https://Example.COM/about",
            "https://example.com:443/about",
            "https://example.com/about#section",
            "https://example.com/about?utm_source=twitter",
            "https://example.com/about?fbclid=abc123",
            "  https://example.com/about  ",
        ],
    )
    def test_variants_match_the_canonical_form(self, variant: str) -> None:
        assert url_fingerprint(variant) == url_fingerprint("https://example.com/about")

    def test_query_parameter_order_does_not_matter(self) -> None:
        assert url_fingerprint("https://example.com/s?b=2&a=1") == url_fingerprint(
            "https://example.com/s?a=1&b=2"
        )

    def test_http_default_port_is_dropped(self) -> None:
        assert url_fingerprint("http://example.com:80/x") == url_fingerprint(
            "http://example.com/x"
        )


class TestDistinctUrlsStayDistinct:
    """A collision here would attribute one page's content to another URL."""

    def test_paths_are_case_sensitive(self) -> None:
        """Regression: the whole URL used to be lowercased.

        Paths are case-sensitive, so /Users/ErkanSahin and /users/erkansahin
        are different resources and must not share a cache entry.
        """
        assert url_fingerprint("https://example.com/Users/ErkanSahin") != url_fingerprint(
            "https://example.com/users/erkansahin"
        )

    @pytest.mark.parametrize(
        ("first", "second"),
        [
            ("https://example.com/a", "https://example.com/b"),
            ("https://example.com/s?q=1", "https://example.com/s?q=2"),
            ("https://example.com/x", "https://other.com/x"),
            ("http://example.com/x", "https://example.com/x"),
            ("https://example.com:8080/x", "https://example.com/x"),
            ("https://sub.example.com/x", "https://example.com/x"),
        ],
    )
    def test_different_resources_differ(self, first: str, second: str) -> None:
        assert url_fingerprint(first) != url_fingerprint(second)

    def test_method_is_part_of_the_key(self) -> None:
        assert url_fingerprint("https://example.com/", method="GET") != url_fingerprint(
            "https://example.com/", method="HEAD"
        )

    def test_meaningful_query_values_are_kept(self) -> None:
        normalized = normalize_url("https://example.com/s?q=erkan&utm_source=x")
        assert "q=erkan" in normalized
        assert "utm_source" not in normalized


class TestUrlNormalizationDetails:
    def test_fragment_is_removed(self) -> None:
        assert "#" not in normalize_url("https://example.com/x#frag")

    def test_root_path_is_preserved(self) -> None:
        assert normalize_url("https://example.com") == "https://example.com/"

    def test_non_default_port_is_kept(self) -> None:
        assert ":8443" in normalize_url("https://example.com:8443/x")

    def test_malformed_url_does_not_raise(self) -> None:
        assert normalize_url("not-a-url") == "not-a-url"


class TestSearchFingerprint:
    @pytest.mark.parametrize(
        "variant",
        [
            "Erkan Şahin GitHub",
            "  Erkan Şahin GitHub  ",
            "erkan şahin github",
            "GitHub Erkan Şahin",
            "ERKAN ŞAHİN GITHUB",
        ],
    )
    def test_cosmetic_query_variants_share_a_key(self, variant: str) -> None:
        assert search_fingerprint(variant, provider="brave") == search_fingerprint(
            "Erkan Şahin GitHub", provider="brave"
        )

    def test_provider_is_part_of_the_key(self) -> None:
        """The same query put to two engines is two different observations."""
        assert search_fingerprint("erkan", provider="brave") != search_fingerprint(
            "erkan", provider="google"
        )

    def test_different_queries_differ(self) -> None:
        assert search_fingerprint("erkan sahin") != search_fingerprint("mehmet yilmaz")

    def test_limit_is_part_of_the_key(self) -> None:
        assert search_fingerprint("erkan", limit=10) != search_fingerprint(
            "erkan", limit=50
        )

    def test_extra_parameters_are_order_independent(self) -> None:
        first = search_fingerprint("erkan", extra={"lang": "tr", "region": "TR"})
        second = search_fingerprint("erkan", extra={"region": "TR", "lang": "tr"})
        assert first == second

    def test_query_normalization_sorts_terms(self) -> None:
        assert normalize_query_text("GitHub Erkan") == normalize_query_text(
            "Erkan GitHub"
        )

    def test_mixed_language_query_folds_both_i_forms(self) -> None:
        """A query is routinely part Turkish, part borrowed English.

        Turkish casing alone would turn GITHUB into 'gıthub'; invariant
        casing alone would turn ŞAHİN into 'şahi' plus a combining dot.
        Folding both forms keeps the two spellings on one key.
        """
        assert normalize_query_text("ERKAN ŞAHİN GITHUB") == normalize_query_text(
            "Erkan Şahin GitHub"
        )

    def test_url_paths_never_fold_i_forms(self) -> None:
        """The query compromise must not leak into URL keying.

        A wrong cache hit on a URL serves one page's content as another's;
        the same trade-off is not acceptable there.
        """
        assert url_fingerprint("https://example.com/ışık") != url_fingerprint(
            "https://example.com/isik"
        )
