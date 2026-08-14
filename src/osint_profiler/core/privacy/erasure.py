"""Removing an investigation, and meaning it (§52).

§52 asks for delete and purge. The repositories already delete rows, and for
most purposes that is the whole job — the data is gone from every query the
platform can make.

It is not gone from the file. SQLite marks a deleted page as free and reuses it
later; until something overwrites it, the bytes are still there and `strings`
finds them. That gap does not matter for an ordinary delete, and matters a great
deal for the one case §52 is actually about: an operator finishing an engagement
who has undertaken to destroy what they collected about a person. Telling them
"deleted" when the raw evidence is still recoverable from the file makes the
platform party to a promise it did not keep.

So erasure is two operations with different names and different costs:

**Delete** removes the investigation and everything hanging off it. Fast,
transactional, complete as far as the platform is concerned. The default,
because it is what almost every deletion means.

**Purge** deletes and then rewrites the database file, so freed pages are not
merely marked reusable. It costs a full rewrite of the file and it is the only
version that can honestly be called destruction.

The distinction is surfaced rather than hidden behind a single command, because
an operator who needs the second one needs to know they asked for it — and one
who does not should not pay for a rewrite of a multi-gigabyte database to remove
one investigation.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from osint_profiler.core.storage.sqlite import SQLiteStore


@dataclass(frozen=True, slots=True)
class ErasureResult:
    """What was removed, counted before the rows went away.

    Counts are taken up front rather than derived from `rowcount`. Cascading
    deletes do not report what they removed downstream, so a caller reading
    rowcount alone would report "1 record deleted" for an investigation that
    took four hundred observations with it.
    """

    investigation_id: str
    found: bool
    evidence: int = 0
    entities: int = 0
    relations: int = 0
    #: Whether the file was rewritten so freed pages could not be read back.
    purged: bool = False

    @property
    def total(self) -> int:
        """Records removed, not counting the investigation itself."""
        return self.evidence + self.entities + self.relations

    def describe(self) -> str:
        """What happened, in terms an operator can repeat to someone else."""
        if not self.found:
            return f"No investigation {self.investigation_id}"

        line = (
            f"Deleted investigation {self.investigation_id} and {self.total} "
            f"associated record(s): {self.evidence} evidence, "
            f"{self.entities} entities, {self.relations} relations."
        )

        if self.purged:
            return (
                line + " The database file was rewritten, so the freed pages "
                "no longer hold the deleted content."
            )

        return (
            line + " The rows are gone from the database. Their bytes may "
            "remain in free pages of the file until it is rewritten — use "
            "purge if the data must be unrecoverable."
        )


def erase_investigation(
    store: SQLiteStore,
    investigation_id: str,
    *,
    purge: bool = False,
    database_path: str | None = None,
) -> ErasureResult:
    """Delete an investigation and everything recorded under it.

    Deletion relies on the schema's `ON DELETE CASCADE`, which requires
    `PRAGMA foreign_keys = ON` — the store sets it per connection. Deleting the
    child tables by hand instead would work today and would silently stop
    covering any table added later, which is exactly the kind of omission that
    leaves a person's data behind.

    `purge` additionally VACUUMs. That cannot run inside the store's
    transaction, so it opens its own connection to `database_path` — passed in
    rather than read from settings, so the caller cannot accidentally vacuum a
    different database from the one it just deleted from.
    """
    investigation = store.investigations.get(investigation_id)
    if investigation is None:
        return ErasureResult(investigation_id=investigation_id, found=False)

    # Counted before deleting: cascades do not report what they took.
    evidence = len(store.evidence.list(investigation_id))
    entities = len(store.entities.list(investigation_id))
    relations = len(store.relations.list(investigation_id))

    store.investigations.delete(investigation_id)

    purged = False
    if purge and database_path:
        _rewrite(database_path)
        purged = True

    return ErasureResult(
        investigation_id=investigation_id,
        found=True,
        evidence=evidence,
        entities=entities,
        relations=relations,
        purged=purged,
    )


def _rewrite(database_path: str) -> None:
    """Rebuild the database file so freed pages no longer hold old content.

    VACUUM writes a fresh file and swaps it in. The old pages are released to
    the filesystem rather than scrubbed, so on a copy-on-write filesystem or an
    SSD with wear levelling the original blocks may still exist physically.
    This is the strongest guarantee available through SQLite; a promise beyond
    it would be one the platform cannot keep.
    """
    connection = sqlite3.connect(database_path)
    try:
        connection.execute("VACUUM")
        connection.commit()
    finally:
        connection.close()
