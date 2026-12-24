"""A collector, offered to a model as a tool it may ask for.

The model proposes and this adapter disposes. A call names a target; whether
that target may be reached, and whether the run can pay for it, is settled here
from the engagement and the budget, neither of which the model can see or
change. Both answers come before anything leaves the process.

**A model does not choose whom to investigate.** Scope says which hosts may be
reached; every account on a permitted host is inside it. So a call must also
name a subject the operator supplied or approved. Anything else is recorded as
a lead for them to decide on, and nothing is fetched.

**The model's word is worth nothing as provenance.** The collector is run on the
operator's own seed for the subject, not on the model's input. A profile URL
they supplied is their assertion that the account is the subject's, and
collectors record it as reliable on that basis. Approving a lead asserts less:
it may be looked at, and whose it is stays open.

**Fetches are counted where they happen.** `SecureHttpClient` checks and records
each request against the budget attached to it. The adapter makes sure that is
the run's budget, and does not count again.

**Stored and shown are different.** What a collector observes is persisted as
`Evidence` in full. What the model reads is a bounded summary carrying the ids,
which is what a later finding has to cite.
"""

from __future__ import annotations

import json
from abc import abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any
from uuid import uuid4

from osint_profiler.core.agent.leads import LeadBook
from osint_profiler.core.agent.tools import Tool, ToolResult
from osint_profiler.core.budget.engine import BudgetEngine
from osint_profiler.core.budget.model import Resource
from osint_profiler.core.collectors.base import (
    Collector,
    CollectorContext,
    CollectorResult,
)
from osint_profiler.core.collectors.github.api import profile_endpoint
from osint_profiler.core.collectors.github.collector import GitHubCollector
from osint_profiler.core.collectors.registry import CollectorRegistry
from osint_profiler.core.evidence.service import EvidenceIntake, EvidenceService
from osint_profiler.core.expansion.model import LeadKind
from osint_profiler.core.models import Evidence, Seed, SeedType
from osint_profiler.core.providers.ai.conversation import (
    MAX_TOOL_RESULT_LENGTH,
    ToolErrorKind,
)

#: Longest single value shown to the model. The stored evidence is not cut.
MAX_SHOWN_VALUE_LENGTH = 300

#: Characters of a result kept free for everything besides the evidence list,
#: so what went wrong is never the part that gets cut off.
_RESERVED_LENGTH = 1_000

#: Calls one run may make to one source, and how long each may take. A public
#: API answers in seconds; the timeout allows for the client's own politeness
#: delay and retries.
DEFAULT_MAX_CALLS = 5
DEFAULT_TIMEOUT_SECONDS = 60.0


@dataclass(frozen=True, slots=True)
class Reading:
    """How a collection went, in words a model can act on."""

    #: Targets that gave no answer, as `{"target": ..., "outcome": ...}`.
    failures: tuple[Mapping[str, str], ...] = ()
    #: Parts of the answer known to be missing.
    incomplete: tuple[str, ...] = ()
    #: Whether the source failed to answer, as opposed to answering "nothing".
    failed: bool = False


@dataclass(slots=True)
class _Recorder(EvidenceService):
    """Passes observations to the run's evidence service, noting each one.

    A collector reports only evidence that is new. A model asking about an
    account someone already looked up would be told there was nothing, so
    duplicates are noted here too.
    """

    context: CollectorContext | None = None
    seen: dict[str, Evidence] = field(default_factory=dict)

    def submit(self, **observation: Any) -> EvidenceIntake:
        assert self.context is not None
        source = observation.get("source_url")
        if source:
            # Before storing, not after: nothing outside scope is persisted.
            self.context.check_scope(source)
        intake = self.context.evidence.submit(**observation)
        self.seen[intake.evidence.id] = intake.evidence
        return intake


class CollectorTool(Tool):
    """Runs one collector for a model, on approved subjects, in scope and budget.

    `context.seeds` are the operator's own and `approved` are leads they agreed
    to. Together they are everyone the tool may be asked about; with neither, it
    may be asked about nobody.

    A subclass says how to read the model's input and what will be contacted;
    it does not decide whether the call may go ahead.
    """

    #: What an unapproved target is recorded as.
    lead_kind: LeadKind

    def __init__(
        self,
        collector: Collector,
        context: CollectorContext,
        *,
        approved: Sequence[Seed] = (),
        leads: LeadBook | None = None,
        max_calls: int = DEFAULT_MAX_CALLS,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        if context.budget is None:
            # Collectors tolerate this for the operator's own CLI commands. A
            # model choosing how often to call is not that case.
            raise ValueError("a collector tool needs a budget to draw against")
        if context.http is not None:
            if context.http.budget is None:
                context.http.budget = context.budget
            elif context.http.budget is not context.budget:
                raise ValueError(
                    "the HTTP client draws on a different budget from the run; "
                    "its fetches would not count toward the ceiling"
                )
        self.collector = collector
        self.context = context
        self.budget: BudgetEngine = context.budget
        self.approved = tuple(approved)
        self.leads = leads if leads is not None else LeadBook()
        #: Ids of the evidence this tool has put in front of the model.
        self.shown: set[str] = set()
        self.max_calls = max_calls
        self.timeout_seconds = timeout_seconds

    @abstractmethod
    def seed(self, tool_input: Mapping[str, Any]) -> Seed | None:
        """Read the model's input as a seed, or None if it is unusable.

        Must not return a seed type that asserts the target is the subject's.
        """

    @abstractmethod
    def subject(self, seed: Seed) -> str | None:
        """The target `seed` names for this tool, in one comparable form.

        None when it names none. Read it the way the collector will, or a call
        could be approved for one target and carried out on another.
        """

    @abstractmethod
    def targets(self, seed: Seed) -> tuple[str, ...]:
        """Everything that will be contacted or cited. All must be in scope."""

    @abstractmethod
    def read(self, result: CollectorResult) -> Reading:
        """Say how the collection went. No exception text: it reaches a model."""

    async def execute(self, tool_input: Mapping[str, Any]) -> ToolResult:
        """Authorize the call, run the collector, and summarize what it saw."""
        seed = self.seed(tool_input)
        subject = self.subject(seed) if seed is not None else None
        if seed is None or subject is None:
            return ToolResult("the input does not match this tool's schema", is_error=True)

        seeds = [own for own in self.context.seeds if self.subject(own) == subject]
        if not seeds and any(self.subject(lead) == subject for lead in self.approved):
            seeds = [seed]
        if not seeds:
            self.leads.requested(self.lead_kind, subject, tool_input.get("reason"))
            return ToolResult(
                f"refused: {subject} is not a subject the operator supplied or "
                "approved. It was recorded as a lead for them to review.",
                error_kind=ToolErrorKind.UNAPPROVED_SUBJECT,
            )

        # Scope first: whether a target may be touched does not depend on
        # whether it can be afforded.
        engagement = self.context.engagement
        for target in self.targets(seed):
            if not self.context.engagements.is_in_scope(engagement, target):
                return ToolResult(
                    f"refused: {target} is outside the engagement's scope",
                    error_kind=ToolErrorKind.OUT_OF_SCOPE,
                )

        decision = self.budget.can_afford(Resource.FETCH)
        if not decision.allowed:
            self.budget.refuse()
            return ToolResult(
                f"refused: {decision.reason}", error_kind=ToolErrorKind.BUDGET
            )

        recorder = _Recorder(context=self.context)
        refusals = self.budget.spend.refusals
        result = await CollectorRegistry().run_one(
            self.collector, replace(self.context, seeds=seeds, evidence=recorder)
        )

        if result.error is not None:
            return ToolResult(
                f"the {self.name} source could not be read",
                is_error=True,
                error_detail=result.error,
            )
        if result.skipped_reason is not None:
            return ToolResult(f"nothing was asked: {result.skipped_reason}", is_error=True)

        reading = self.read(result)
        shown = _shown(list(recorder.seen.values()))
        self.shown.update(entry["id"] for entry in shown["evidence"])
        summary: dict[str, Any] = {
            **shown,
            "failures": [dict(failure) for failure in reading.failures],
            "incomplete": list(reading.incomplete),
            # A fetch refused partway looks like a source with less to say.
            "stopped_by_budget": self.budget.spend.refusals > refusals,
        }
        return ToolResult(summary, is_error=reading.failed)


class GitHubTool(CollectorTool):
    """Reads one public GitHub account by username."""

    name = "github"
    lead_kind = LeadKind.USERNAME
    description = (
        "Read one public GitHub account by username: its profile, repositories "
        "and organizations. Only accounts the operator supplied or approved; "
        "any other is recorded as a lead and not read. Returns observations "
        "with evidence ids. A matching username does not show the account "
        "belongs to the subject. In `failures`, only not_found means the account does not exist; "
        "rate_limited and error mean GitHub gave no answer."
    )
    input_schema: Mapping[str, Any] = {
        "type": "object",
        "properties": {
            "username": {
                "type": "string",
                "description": "The account's username, not a URL.",
            },
            "reason": {
                "type": "string",
                "description": "One sentence on why this call is worth making.",
            },
        },
        "required": ["username", "reason"],
        "additionalProperties": False,
    }

    def __init__(
        self,
        context: CollectorContext,
        *,
        approved: Sequence[Seed] = (),
        leads: LeadBook | None = None,
        max_calls: int = DEFAULT_MAX_CALLS,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        self._github = GitHubCollector()
        super().__init__(
            self._github,
            context,
            approved=approved,
            leads=leads,
            max_calls=max_calls,
            timeout_seconds=timeout_seconds,
        )

    def seed(self, tool_input: Mapping[str, Any]) -> Seed | None:
        username = tool_input.get("username")
        if not isinstance(username, str) or not username.strip():
            return None
        # USERNAME, never a profile seed: the collector treats a handle as a
        # candidate and a supplied profile as the subject's own.
        return Seed(
            id=f"agent-{uuid4()}", seed_type=SeedType.USERNAME, value=username.strip()
        )

    def subject(self, seed: Seed) -> str | None:
        # The collector's own reading of a seed, not a copy of it: the two
        # disagreeing is how an unapproved account would get fetched.
        login: str | None = None
        if seed.seed_type in (SeedType.WEBSITE, SeedType.PUBLIC_SOCIAL_PROFILE):
            login = self._github._login_from_url(seed.value)
        elif seed.seed_type in (SeedType.USERNAME, SeedType.KNOWN_ALIAS):
            handle = seed.value.strip()
            login = handle if self._github._is_plausible_login(handle) else None
        return login.lower() if login else None

    def targets(self, seed: Seed) -> tuple[str, ...]:
        return (
            profile_endpoint(seed.value, api_root=self._github.api_root),
            f"https://github.com/{seed.value}",
        )

    def read(self, result: CollectorResult) -> Reading:
        failures = _records(result.metadata.get("failures"))
        missing = {
            str(part)
            for account in _records(result.metadata.get("accounts_read"))
            for part in account.get("truncated", ())
        }
        return Reading(
            # The collector's `reason` can quote an exception, so it is dropped.
            failures=tuple(
                {"target": str(f["login"]), "outcome": str(f["outcome"])}
                for f in failures
            ),
            incomplete=tuple(sorted(missing)),
            failed=any(f["outcome"] != "not_found" for f in failures),
        )


def _records(value: object) -> list[dict[str, Any]]:
    """Read a metadata field that holds a list of records."""
    return value if isinstance(value, list) else []


def _shown(evidence: list[Evidence]) -> dict[str, Any]:
    """Summarize evidence for the model, whole items only.

    Cut here rather than by the fence's own limit, which would end the text
    mid-record and leave the model an id it could not read in full.
    """
    room = MAX_TOOL_RESULT_LENGTH - _RESERVED_LENGTH
    shown: list[dict[str, str]] = []
    for item in evidence:
        entry = {
            "id": item.id,
            "type": item.data_type.value,
            "reliability": item.source_reliability.value,
            "value": item.normalized_value[:MAX_SHOWN_VALUE_LENGTH],
        }
        # Two for the separator between list items.
        room -= len(json.dumps(entry, ensure_ascii=False)) + 2
        if room < 0:
            break
        shown.append(entry)
    return {"evidence": shown, "evidence_not_shown": len(evidence) - len(shown)}

