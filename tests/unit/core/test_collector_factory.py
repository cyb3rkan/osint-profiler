"""What depth selects, and why the selection is the point.

QUICK is a narrower run, not a hurried one. The distinction has a failure mode
attached: narrowing the roster produces thinness an operator can attribute to a
source never asked, while hurrying every collector produces thinness scattered
across every area with nothing to point at.
"""

from __future__ import annotations

import pytest

from osint_profiler.core.collectors.factory import (
    COLLECTOR_FACTORIES,
    COLLECTORS_BY_DEPTH,
    build_registry,
    collector_names,
    skipped_at,
)
from osint_profiler.core.models import InvestigationDepth


class TestRoster:
    def test_every_depth_has_a_roster(self) -> None:
        assert set(COLLECTORS_BY_DEPTH) == set(InvestigationDepth)

    def test_every_named_collector_can_be_built(self) -> None:
        """A roster naming a collector nobody registered would fail at run time."""
        for names in COLLECTORS_BY_DEPTH.values():
            assert set(names) <= set(COLLECTOR_FACTORIES)

    def test_rosters_widen_with_depth(self) -> None:
        quick = set(collector_names(InvestigationDepth.QUICK))
        standard = set(collector_names(InvestigationDepth.STANDARD))
        deep = set(collector_names(InvestigationDepth.DEEP))

        assert quick < standard < deep

    def test_deep_runs_everything(self) -> None:
        assert set(collector_names(InvestigationDepth.DEEP)) == set(
            COLLECTOR_FACTORIES
        )

    def test_every_depth_keeps_the_username_sweep(self) -> None:
        """The cheapest way to turn a handle into corroboration; a run that
        skipped it would miss what most often anchors an identity."""
        for depth in InvestigationDepth:
            assert "username" in collector_names(depth)

    def test_quick_works_only_from_what_the_operator_supplied(self) -> None:
        """Its collectors need no derived starting point, which is what makes
        them safe to run before an identity is well established."""
        assert set(collector_names(InvestigationDepth.QUICK)) == {
            "username",
            "website",
            "visual",
        }

    def test_supplied_images_are_read_at_every_depth(self) -> None:
        """An operator who handed over a photograph is asking about it, and a
        local image costs a file read and no requests at all."""
        for depth in InvestigationDepth:
            assert "visual" in collector_names(depth)


class TestImageRoot:
    """The one collector setting that cannot come from the run context.

    Regression: the roster built the visual collector without a root, so every
    local image seed was refused and the run reported nothing amiss — a source
    that silently read nothing looks exactly like a subject with no photographs.
    """

    def test_the_root_reaches_the_visual_collector(self, tmp_path) -> None:
        registry = build_registry(
            InvestigationDepth.STANDARD, image_root=tmp_path
        )

        visual = registry.get("visual")
        assert visual is not None
        assert visual.image_root == tmp_path

    def test_without_a_root_local_images_stay_refused(self) -> None:
        """The safe default: reading off someone's disk is opt-in."""
        registry = build_registry(InvestigationDepth.STANDARD)

        visual = registry.get("visual")
        assert visual is not None
        assert visual.image_root is None

    def test_the_root_does_not_disturb_other_collectors(self, tmp_path) -> None:
        registry = build_registry(
            InvestigationDepth.STANDARD, image_root=tmp_path
        )

        assert set(registry.names()) == set(
            collector_names(InvestigationDepth.STANDARD)
        )


class TestBuilding:
    def test_a_registry_holds_the_depths_collectors(self) -> None:
        registry = build_registry(InvestigationDepth.QUICK)

        assert set(registry.names()) == set(
            collector_names(InvestigationDepth.QUICK)
        )

    def test_collectors_are_constructed_without_arguments(self) -> None:
        """A collector reads what it needs from its context, which is what
        keeps an unguarded client out of it."""
        registry = build_registry(InvestigationDepth.DEEP)

        assert len(registry) == len(COLLECTOR_FACTORIES)

    def test_only_narrows_the_roster(self) -> None:
        registry = build_registry(InvestigationDepth.DEEP, only=["username"])

        assert registry.names() == ["username"]

    def test_only_cannot_widen_past_the_depth(self) -> None:
        """Asking for a collector this depth does not run gets nothing, not
        a quiet promotion to a deeper roster."""
        registry = build_registry(InvestigationDepth.QUICK, only=["document"])

        assert registry.names() == []

    def test_an_unknown_collector_is_refused(self) -> None:
        """A typo that silently ran nothing looks like a source with nothing."""
        with pytest.raises(ValueError, match="Unknown collector"):
            build_registry(InvestigationDepth.DEEP, only=["nonsense"])

    def test_the_refusal_lists_what_is_available(self) -> None:
        with pytest.raises(ValueError, match="Known:"):
            build_registry(InvestigationDepth.DEEP, only=["nonsense"])

    def test_every_registered_collector_has_a_distinct_name(self) -> None:
        registry = build_registry(InvestigationDepth.DEEP)

        assert len(set(registry.names())) == len(registry)


class TestSkipped:
    def test_quick_reports_what_it_does_not_ask(self) -> None:
        """The report needs this: a source never asked and one that found
        nothing are otherwise the same shape."""
        skipped = set(skipped_at(InvestigationDepth.QUICK))

        assert skipped == {"github", "domain", "document"}

    def test_deep_skips_nothing(self) -> None:
        assert skipped_at(InvestigationDepth.DEEP) == ()

    def test_run_and_skipped_partition_the_roster(self) -> None:
        for depth in InvestigationDepth:
            both = set(collector_names(depth)) | set(skipped_at(depth))
            assert both == set(COLLECTOR_FACTORIES)
