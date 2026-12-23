"""Places a model wanted to look, kept for the operator to decide on.

Collected text is written by third parties, and "also look at X" is the easiest
thing for one of them to write. So a target a model comes up with is never
investigated because the model came up with it. It is written down here, with
where it came from, and the run goes on without it.

`expansion` keeps the same line for the deterministic pipeline: a derived seed
never joins the operator's own.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any

from osint_profiler.core.agent.tools import Tool, ToolResult
from osint_profiler.core.expansion.follow import SEED_TYPE_BY_LEAD
from osint_profiler.core.expansion.model import Lead, LeadKind
from osint_profiler.core.models import Seed
from osint_profiler.core.providers.ai.fencing import flatten

#: Longest target and stated reason kept. Both are model output, and both end
#: up in front of an operator.
MAX_TARGET_LENGTH = 300
MAX_REASON_LENGTH = 300

#: Proposals one run may make. Past this a list stops being reviewed.
MAX_PROPOSALS = 20

#: What a lead with no stated reason says instead of leaving it blank.
NO_REASON = "no reason given"


class LeadBook:
    """The leads one run recorded, each once."""

    def __init__(self) -> None:
        self._by_key: dict[str, Lead] = {}

    @property
    def items(self) -> tuple[Lead, ...]:
        return tuple(self._by_key.values())

    def requested(self, kind: LeadKind, target: str, reason: object) -> None:
        """Note a target a tool was asked for and refused to touch."""
        self._add(kind, target, "requested", reason, ())

    def proposed(
        self, kind: LeadKind, target: str, reason: object, evidence_ids: Sequence[str]
    ) -> None:
        """Note a target the model suggested for review."""
        self._add(kind, target, "proposed", reason, evidence_ids)

    def _add(
        self,
        kind: LeadKind,
        target: str,
        how: str,
        reason: object,
        evidence_ids: Sequence[str],
    ) -> None:
        why = flatten(reason, MAX_REASON_LENGTH) if isinstance(reason, str) else ""
        lead = Lead(
            kind=kind,
            target=flatten(target, MAX_TARGET_LENGTH),
            origin=f"{how} by the model: {why or NO_REASON}",
            evidence_ids=list(evidence_ids),
            depth=1,
        )
        self._by_key.setdefault(lead.key, lead)


class ProposeLeadTool(Tool):
    """Lets a model say where to look next without being able to go there."""

    name = "propose_lead"
    description = (
        "Record an account, domain, profile or document that seems worth "
        "investigating but is not an approved subject. The operator reviews it "
        "later. Nothing is fetched, and you will not see a result in this run."
    )
    input_schema: Mapping[str, Any] = {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": [k.value for k in SEED_TYPE_BY_LEAD]},
            "target": {
                "type": "string",
                "description": "The username, domain or URL itself.",
            },
            "reason": {
                "type": "string",
                "description": "One sentence on why it may concern the subject.",
            },
            "evidence_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Ids of the evidence that points to it.",
            },
        },
        "required": ["kind", "target", "reason", "evidence_ids"],
        "additionalProperties": False,
    }
    max_calls = MAX_PROPOSALS

    def __init__(
        self, leads: LeadBook, *, subjects: Sequence[Seed], supplied: Collection[str]
    ) -> None:
        self.leads = leads
        self._subjects = {(s.seed_type, s.value.strip().lower()) for s in subjects}
        #: Evidence ids the model has been given. Read live, as it grows.
        self._supplied = supplied

    async def execute(self, tool_input: Mapping[str, Any]) -> ToolResult:
        # Only kinds with a seed form: approving a lead means making it one.
        kinds = {kind.value: kind for kind in SEED_TYPE_BY_LEAD}
        kind = kinds.get(str(tool_input.get("kind")))
        target = tool_input.get("target")
        if kind is None or not isinstance(target, str) or not target.strip():
            return ToolResult("a lead needs a listed kind and a target", is_error=True)

        if (SEED_TYPE_BY_LEAD[kind], target.strip().lower()) in self._subjects:
            return ToolResult("already an approved subject; nothing was recorded")

        cited = tool_input.get("evidence_ids")
        self.leads.proposed(
            kind,
            target,
            tool_input.get("reason"),
            # An id it was never given is an invented provenance.
            [i for i in cited if isinstance(i, str) and i in self._supplied]
            if isinstance(cited, list)
            else [],
        )
        return ToolResult("recorded for the operator to review; not investigated")
