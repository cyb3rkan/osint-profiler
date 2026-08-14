"""Gathering what an investigation can say about itself (§47), how it got there
(§48), and how it leaves this machine (§49)."""

from osint_profiler.core.reporting.assemble import build_dashboard
from osint_profiler.core.reporting.build_tree import build_tree
from osint_profiler.core.reporting.dashboard import (
    Dashboard,
    EvidenceBreakdown,
    IdentityStanding,
)
from osint_profiler.core.reporting.export import (
    DOCUMENT_KIND,
    SCHEMA_VERSION,
    ExportOptions,
    export_investigation,
)
from osint_profiler.core.reporting.masking import (
    MASK_MARKER,
    MaskingNote,
    MaskPolicy,
)
from osint_profiler.core.reporting.report import (
    IntelligenceReport,
    ReportItem,
    ReportSection,
    SourceRecord,
    build_report,
)
from osint_profiler.core.reporting.tree import (
    Branch,
    BranchKind,
    InvestigationTree,
    collectors_for,
)

__all__ = [
    "DOCUMENT_KIND",
    "MASK_MARKER",
    "SCHEMA_VERSION",
    "Branch",
    "BranchKind",
    "Dashboard",
    "EvidenceBreakdown",
    "ExportOptions",
    "IdentityStanding",
    "IntelligenceReport",
    "InvestigationTree",
    "MaskPolicy",
    "MaskingNote",
    "ReportItem",
    "ReportSection",
    "SourceRecord",
    "build_dashboard",
    "build_report",
    "build_tree",
    "collectors_for",
    "export_investigation",
]
