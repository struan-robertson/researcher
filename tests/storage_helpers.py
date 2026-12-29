from collections.abc import Sequence

from researcher.storage import (
    Candidate,
    DuplicatePair,
    Identifier,
    PaperSummary,
    SourceSnapshot,
    Storage,
)


def duplicate_pair(first_id: str, second_id: str) -> DuplicatePair:
    return DuplicatePair(
        PaperSummary(first_id, (), None),
        PaperSummary(second_id, (), None),
        False,
    )


def add_paper(
    storage: Storage,
    *,
    title: str | None = None,
    abstract: str | None = None,
    authors: Sequence[str] = (),
    published: str | None = None,
    identifiers: Sequence[Identifier] = (),
    source: SourceSnapshot | None = None,
) -> str:
    return storage.retain_candidate(
        Candidate(
            title=title,
            abstract=abstract,
            authors=authors,
            published=published,
            identifiers=identifiers,
            source=source,
        )
    ).paper_id


def paper_count(storage: Storage) -> int:
    return storage._connection.execute("SELECT count(*) FROM papers").fetchone()[0]


def paper_ids(storage: Storage) -> list[str]:
    rows = storage._connection.execute("SELECT paper_id FROM papers ORDER BY rowid")
    return [row["paper_id"] for row in rows]


def are_distinct(storage: Storage, first_id: str, second_id: str) -> bool:
    first, second = sorted((first_id, second_id))
    row = storage._connection.execute(
        "SELECT 1 FROM paper_comparisons"
        " WHERE first_id = ? AND second_id = ? AND status = 'distinct'",
        (first, second),
    ).fetchone()
    return row is not None


def pending_peers(storage: Storage, paper_id: str) -> tuple[str, ...]:
    rows = storage._connection.execute(
        "SELECT CASE WHEN first_id = ? THEN second_id ELSE first_id END"
        " AS peer_id FROM paper_comparisons"
        " WHERE (first_id = ? OR second_id = ?) AND status = 'pending'"
        " ORDER BY peer_id",
        (paper_id, paper_id, paper_id),
    ).fetchall()
    return tuple(row["peer_id"] for row in rows)
