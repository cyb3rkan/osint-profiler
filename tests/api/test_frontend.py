"""The browser interface (§57).

There is no JavaScript test runner in this project and adding one would mean
adding the dependency tree the frontend was built to avoid. So these tests
cover what can be checked from Python, which is more than it sounds: the
assets are plain files, and the properties that matter most are properties of
their *text*.

Three things are pinned here.

**Nothing is fetched from anyone else.** §6 promises no third party learns
about a subject. A CDN reference would tell that CDN every time an operator
opens a case, and would do it silently. This is asserted against the file
rather than trusted to review.

**Server data never reaches the DOM as markup.** Everything the page displays
traces back to fetched content, which §39 treats as untrusted. `innerHTML` in
this file would turn a stored payload in a subject's bio into script running
in the operator's browser.

**The page holds no investigation logic.** §1 again: the gate verdict and the
deletion guarantee are the server's words, shown as written. A frontend that
computed either would put a second opinion on screen.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import osint_profiler.api as api_package
from osint_profiler.api import create_app

pytestmark = pytest.mark.integration

#: Resolved from the imported package rather than from the working directory,
#: so these tests read the assets that would actually be served — and keep
#: working when pytest is invoked from somewhere other than the repo root.
STATIC = Path(api_package.__file__).parent / "static"


@pytest.fixture(autouse=True)
def isolated_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    database = tmp_path / "frontend.db"
    monkeypatch.setenv("OSINT_DATABASE_URL", f"sqlite:///{database}")
    return database


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(create_app(), base_url="http://127.0.0.1") as test_client:
        yield test_client


@pytest.fixture(scope="module")
def app_js() -> str:
    return (STATIC / "app.js").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def index_html() -> str:
    return (STATIC / "index.html").read_text(encoding="utf-8")


class TestTheAssetsAreServed:
    @pytest.mark.parametrize(
        ("path", "content_type"),
        [
            ("/", {"text/html"}),
            # Python asks the Windows registry, which may hold the older name.
            ("/static/app.js", {"text/javascript", "application/javascript"}),
            ("/static/style.css", {"text/css"}),
        ],
    )
    def test_each_asset_is_reachable(
        self, client: TestClient, path: str, content_type: set[str]
    ) -> None:
        response = client.get(path)

        assert response.status_code == 200
        assert response.headers["content-type"].partition(";")[0] in content_type

    def test_the_assets_live_inside_the_package(self) -> None:
        """So they ship with an install rather than only from a checkout.

        The assets have no build step, so if a packaging change ever dropped
        them the only symptom would be `/` returning 404 on an installed copy
        — silent everywhere else.
        """
        assert STATIC.is_dir()
        for name in ("index.html", "app.js", "style.css"):
            assert (STATIC / name).is_file(), name

    def test_the_frontend_is_same_origin_with_the_api(
        self, client: TestClient
    ) -> None:
        """Which is why the CORS allow-list can stay empty (§56).

        A frontend on a second host would need a grant, and this server has no
        authentication to make that grant safe.
        """
        assert client.get("/").status_code == 200
        assert client.get("/health").status_code == 200


class TestNothingIsFetchedFromAnyoneElse:
    """§6, made structural rather than a matter of review discipline."""

    @pytest.mark.parametrize("name", ["index.html", "app.js", "style.css"])
    def test_no_asset_references_an_external_host(self, name: str) -> None:
        text = (STATIC / name).read_text(encoding="utf-8")

        # Prose in comments may say the word "http"; a URL is what matters.
        urls = re.findall(r"https?://[^\s\"'<>)]+", text)

        assert urls == [], urls

    def test_the_page_declares_a_restrictive_policy(
        self, index_html: str
    ) -> None:
        """Defence in depth: even if an external reference were added later,
        the browser refuses it."""
        assert "Content-Security-Policy" in index_html
        assert "default-src 'none'" in index_html
        assert "connect-src 'self'" in index_html

    def test_the_page_sends_no_referrer(self, index_html: str) -> None:
        """An investigation's URL should not travel to anywhere it links."""
        assert 'name="referrer" content="no-referrer"' in index_html

    def test_no_inline_script_block(self, index_html: str) -> None:
        """`script-src 'self'` would break one, and an inline block is where
        a copied snippet ends up when someone is in a hurry."""
        assert not re.search(r"<script(?![^>]*\ssrc=)[^>]*>", index_html)


class TestUntrustedContentCannotBecomeMarkup:
    """§39: everything on screen traces back to a page someone else wrote."""

    def test_the_script_never_assigns_innerhtml(self, app_js: str) -> None:
        code = _without_comments(app_js)

        for unsafe in ("innerHTML", "outerHTML", "insertAdjacentHTML"):
            assert unsafe not in code, unsafe

    def test_the_script_never_evaluates_strings(self, app_js: str) -> None:
        code = _without_comments(app_js)

        assert "eval(" not in code
        assert "new Function" not in code
        assert "document.write" not in code

    def test_values_reach_the_dom_through_text_content(
        self, app_js: str
    ) -> None:
        """The positive half: rendering happens, and it happens safely."""
        assert app_js.count("textContent") > 10


class TestThePageHoldsNoInvestigationLogic:
    """§1. The frontend is the third adapter, not a third implementation."""

    def test_the_gate_verdict_comes_from_the_server(self, app_js: str) -> None:
        """A threshold compared in the browser would be a second opinion that
        nothing else in the platform agrees with."""
        code = _without_comments(app_js)

        assert "opens_intelligence_mode" in code
        # No local scoring: no threshold constants, no comparison against one.
        assert not re.search(r"score\s*[<>]=?\s*0?\.\d", code)

    def test_the_deletion_guarantee_comes_from_the_server(
        self, app_js: str
    ) -> None:
        """§52: a plain delete leaves bytes in the file and says so. The page
        must not replace that sentence with a cheerful one of its own."""
        code = _without_comments(app_js)

        assert "result.detail" in code
        assert "purge" in code

    def test_the_page_says_the_pipeline_is_a_console_operation(
        self, index_html: str
    ) -> None:
        """The page runs agent mode only. It says so, or its one button would
        pass for the whole investigation."""
        assert "osint-profiler investigate" in index_html


class TestAgentModeOnThePage:
    """The page offers the operator's decisions and makes none of them."""

    def test_the_controls_call_the_routes_that_exist(self, app_js: str) -> None:
        code = _without_comments(app_js)

        assert "/agent`" in code
        assert "}/resume`" in code
        assert "/reject`" in code

    def test_a_resume_sends_approvals_and_nothing_else(self, app_js: str) -> None:
        """Limits belong to the run being continued, not to an approval."""
        code = _without_comments(app_js)

        assert "JSON.stringify({ approve })" in code

    def test_no_lead_is_approved_by_default(self, app_js: str) -> None:
        assert "checked = true" not in _without_comments(app_js)

    def test_every_element_the_script_uses_is_on_the_page(
        self, app_js: str, index_html: str
    ) -> None:
        used = set(re.findall(r"""\$\("([a-z-]+)"\)""", _without_comments(app_js)))

        assert {name for name in used if f'id="{name}"' not in index_html} == set()


class TestFailuresAreNotShownAsEmptyResults:
    """An operator who reads "no seeds" when the truth is "the server did not
    answer" is drawing a conclusion about a person from a network error."""

    def test_a_failed_request_raises_rather_than_returning_empty(
        self, app_js: str
    ) -> None:
        code = _without_comments(app_js)

        assert "if (!response.ok)" in code
        assert "throw new Error" in code

    def test_the_server_detail_is_surfaced_when_present(
        self, app_js: str
    ) -> None:
        """Core refusals are written for an operator; discarding them for a
        generic message throws away the useful half."""
        assert "body.detail" in app_js

    def test_an_unreachable_server_is_named_as_such(self, app_js: str) -> None:
        assert "Could not reach the server" in app_js


def _without_comments(source: str) -> str:
    """Strip comments so prose about `innerHTML` does not fail a test for it."""
    source = re.sub(r"/\*.*?\*/", "", source, flags=re.DOTALL)
    return re.sub(r"^\s*//.*$", "", source, flags=re.MULTILINE)
