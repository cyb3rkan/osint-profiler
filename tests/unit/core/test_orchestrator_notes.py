"""Wording of the notes a run leaves behind (§54).

Phase notes are the operator's account of what the run did, and they are read
far more often than any structured field. Separate from the orchestrator's
behavioural tests because these are synchronous — those files mark every test
asyncio — and because the thing under test is a formatter rather than a run.

The reason a formatter is tested at all: an end-to-end run cannot reach the
case that broke. Offline collection leaves every count at zero, so the
singular form is never rendered, and "graph holds 4 nodes and 1 edges" only
appears on a machine with working network access.
"""

from __future__ import annotations

import pytest

from osint_profiler.core.graph.service import GraphSummary
from osint_profiler.core.orchestrator.engine import describe_graph_note

pytestmark = pytest.mark.unit


class TestTheGraphNoteReadsAsASentence:
    @pytest.mark.parametrize("count", [0, 1, 2])
    def test_every_count_is_pluralised(self, count: int) -> None:
        """Found by walking the CLI as an operator: the note rendered as
        "graph holds 4 nodes and 1 edges"."""
        note = describe_graph_note(
            GraphSummary(node_count=count, edge_count=count, evidence_count=count)
        )

        assert f"{count} nodes" not in note, note
        assert f"{count} edges" not in note, note
        assert f"{count} observations" not in note, note

    def test_the_note_still_reports_the_counts(self) -> None:
        """Grammatical and uninformative would be no improvement."""
        note = describe_graph_note(
            GraphSummary(node_count=4, edge_count=1, evidence_count=7)
        )

        assert "4 node(s)" in note
        assert "1 edge(s)" in note
        assert "7 observation(s)" in note

    def test_an_empty_graph_still_says_so(self) -> None:
        """A run that built nothing must report that, not print nothing —
        silence reads as "not attempted" rather than as "found nothing"."""
        assert describe_graph_note(GraphSummary()).startswith("graph holds")
