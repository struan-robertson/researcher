"""Durable paper storage: SQLite records and managed artefact files."""

import json
import sqlite3
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from itertools import groupby
from pathlib import Path
from typing import Any, Self

from platformdirs import user_data_path

from researcher.artefacts import ArtefactStore, Blob
from researcher.question import Question
from researcher.schema import SCHEMA, SCHEMA_VERSION, ArtefactRole, EnrichmentLevel
from researcher.text import nonblank, tokenise

DATABASE_FILENAME = "library.sqlite3"
ARTEFACT_DIRECTORY = "artefacts"
DEFAULT_MEDIA_TYPE = "application/octet-stream"
VERSION_LABELS = ("version", "revision")


class LibraryError(Exception):
    """The library cannot satisfy the request."""


@dataclass(frozen=True)
class Paper:
    """Shared identity and selected metadata for a bibliographic work."""

    paper_id: str
    title: str | None
    abstract: str | None
    authors: tuple[str, ...]
    published: str | None
    enrichment_level: EnrichmentLevel


@dataclass(frozen=True)
class Identifier:
    namespace: str
    value: str


@dataclass(frozen=True)
class SourceSnapshot:
    """A provider's metadata record for a paper, incoming or retained."""

    provider: str
    metadata: Mapping[str, Any]
    url: str | None = None
    pdf_locations: Sequence[str] = ()


@dataclass(frozen=True)
class Candidate:
    """An incoming paper record to ingest against the library."""

    identifiers: Sequence[Identifier] = ()
    title: str | None = None
    authors: Sequence[str] = ()
    abstract: str | None = None
    published: str | None = None
    source: SourceSnapshot | None = None
    paper_id: str | None = None


@dataclass(frozen=True)
class PaperSource:
    """One provider's retained snapshot for a paper."""

    paper_id: str
    snapshot: SourceSnapshot
    retrieved_at: str


@dataclass(frozen=True)
class PaperSummary:
    """Bibliographic metadata used to screen a possible duplicate."""

    paper_id: str
    authors: tuple[str, ...]
    published: str | None


@dataclass(frozen=True)
class DuplicatePair:
    """A possible duplicate pair oriented oldest first."""

    first: PaperSummary
    second: PaperSummary
    exact_title: bool


@dataclass(frozen=True)
class CandidateResolution:
    """The survivor of one candidate and any paper IDs merged into it."""

    paper_id: str
    absorbed: tuple[str, ...]


@dataclass(frozen=True)
class Artefact:
    artefact_id: str
    byte_size: int
    media_type: str
    path: Path


@dataclass(frozen=True)
class ScreeningDecision:
    """The first completed screening result for one question and paper."""

    question_id: str
    paper_id: str
    passed: bool
    model_id: str
    prompt_version: str


@dataclass(frozen=True)
class AssessmentDecision:
    """The first completed assessment result for one question and paper."""

    question_id: str
    paper_id: str
    surface: bool
    model_id: str
    prompt_version: str
    explanation: str | None
    pdf_filename: str | None


@dataclass(frozen=True)
class DecisionCounts:
    """Distinct questions that reached each stage for one paper."""

    screened: int
    passed_screening: int
    assessed: int
    approved_assessment: int


@dataclass(frozen=True)
class ArtefactLink:
    """A retained artefact associated with a paper in one role."""

    artefact: Artefact
    role: ArtefactRole
    source: str | None
    url: str | None


class Storage:
    """Paper storage in the user data directory or an explicit location.

    The directory holds the SQLite database and a content-addressed artefact
    store. Callers own ingestion, identity and enrichment policies; this class
    only records their results within database transactions.
    """

    def __init__(self, root: Path | None = None) -> None:
        self.root = (
            Path(root)
            if root is not None
            else user_data_path("researcher", appauthor=False)
        )
        self.root.mkdir(parents=True, exist_ok=True)
        self.database_path = self.root / DATABASE_FILENAME
        self._artefacts = ArtefactStore(self.root / ARTEFACT_DIRECTORY)
        self._connection = sqlite3.connect(self.database_path, isolation_level=None)
        self._connection.row_factory = sqlite3.Row
        try:
            self._connection.execute("PRAGMA foreign_keys = ON")
            self._prepare_schema()
        except BaseException:
            self._connection.close()
            raise

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def get_paper(self, paper_id: str) -> Paper | None:
        rows = self._connection.execute(_GET_PAPER_QUERY, (paper_id,)).fetchall()
        return _paper(rows)

    def merge_papers(self, first_id: str, second_id: str) -> str:
        """Merge the second paper into the first and return the retained ID.

        Both papers must exist and must not have been recorded distinct; a pair
        recorded distinct raises ``LibraryError`` without changes. The first
        paper keeps its ID and wins conflicts, while the second paper's
        non-conflicting references and comparisons are transferred. A side's
        distinct decisions survive only when its evidence matches the merged
        record, and retained decisions win collisions. The survivor requires
        reconciliation when either paper was already awaiting one, its evidence
        changed or stale decisions were removed.
        """
        with self._transaction():
            if self._are_distinct(first_id, second_id):
                raise LibraryError(f"papers recorded distinct: {first_id}, {second_id}")
            self._merge_into(first_id, second_id)
        return first_id

    def pending_paper_ids(self) -> tuple[str, ...]:
        """Return papers awaiting bibliographic reconciliation in insertion order."""
        rows = self._connection.execute(
            "SELECT paper_id FROM papers WHERE needs_reconciliation = 1 ORDER BY rowid"
        )
        return tuple(row["paper_id"] for row in rows)

    def queue_comparisons(self, paper_id: str, pairs: Sequence[DuplicatePair]) -> None:
        """Queue the shortlisted pairs and clear the paper's mark atomically.

        An empty shortlist still clears the mark. Existing comparisons keep
        their status. A self-pair or a pair referencing a missing paper raises
        ``sqlite3.IntegrityError`` and rolls back the transaction.
        """
        with self._transaction():
            self._connection.executemany(
                "INSERT INTO paper_comparisons (first_id, second_id, status)"
                " VALUES (?, ?, 'pending')"
                " ON CONFLICT (first_id, second_id) DO NOTHING",
                (
                    _ordered_pair(pair.first.paper_id, pair.second.paper_id)
                    for pair in pairs
                ),
            )
            self._connection.execute(
                "UPDATE papers SET needs_reconciliation = 0 WHERE paper_id = ?",
                (paper_id,),
            )

    def retain_candidate(self, candidate: Candidate) -> CandidateResolution:
        """Retain a candidate whose identifiers are already normalised and expanded.

        Existing owners of the identifiers and any explicit retained paper ID
        are merged oldest first even when recorded distinct, or a paper is
        inserted only when none exist. Unowned identifiers are attached, blank
        metadata and missing authors filled, and a provider snapshot retained
        only when that provider has none. Insertion, new bibliographic data
        or a new provider snapshot marks the survivor for reconciliation, while
        changing values supplied to the duplicate model removes its recorded
        distinct decisions. Raises ``LibraryError`` if the paper is missing.
        """
        if isinstance(candidate.authors, str):
            raise TypeError("authors must be a sequence of names, not a string")
        if candidate.source is not None and isinstance(
            candidate.source.pdf_locations, str
        ):
            raise TypeError("pdf_locations must be a sequence of URLs, not a string")
        with self._transaction():
            owners = self._find_owners(candidate.paper_id, candidate.identifiers)
            if owners:
                survivor = owners[0]
                absorbed = owners[1:]
                for owner_id in absorbed:
                    self._merge_into(survivor, owner_id)
                self._fill_candidate_metadata(survivor, candidate)
            else:
                survivor = self._insert_paper(candidate)
                absorbed = ()
            self._bind_identifiers(survivor, candidate.identifiers)
            if candidate.source is not None:
                self._fill_source(survivor, candidate.source)
        return CandidateResolution(survivor, absorbed)

    def find_paper_id(self, identifier: Identifier) -> str | None:
        """Return the owner of a normalised identifier, or None if unbound."""
        row = self._connection.execute(
            "SELECT paper_id FROM external_identifiers"
            " WHERE namespace = ? AND value = ?",
            (identifier.namespace, identifier.value),
        ).fetchone()
        return None if row is None else row["paper_id"]

    def identifiers(self, paper_id: str) -> tuple[Identifier, ...]:
        rows = self._connection.execute(
            "SELECT namespace, value FROM external_identifiers WHERE paper_id = ?"
            " ORDER BY namespace, value",
            (paper_id,),
        )
        return tuple(Identifier(row["namespace"], row["value"]) for row in rows)

    def record_distinct(self, first_id: str, second_id: str) -> None:
        """Remember that two papers have been adjudicated as distinct works.

        An existing pending comparison becomes distinct; a recorded distinct
        decision is left unchanged. A self-pair or a missing paper raises
        ``sqlite3.IntegrityError``.
        """
        first, second = _ordered_pair(first_id, second_id)
        self._connection.execute(
            "INSERT INTO paper_comparisons (first_id, second_id, status)"
            " VALUES (?, ?, 'distinct')"
            " ON CONFLICT (first_id, second_id) DO UPDATE SET status = 'distinct'"
            " WHERE paper_comparisons.status = 'pending'",
            (first, second),
        )

    def peek_pending_comparison(self) -> tuple[str, str] | None:
        """Return the first queued pair, older paper first, without removing it."""
        row = self._connection.execute(_PEEK_PENDING_COMPARISON_QUERY).fetchone()
        if row is None:
            return None
        return row["first_id"], row["second_id"]

    def find_possible_duplicates(self, paper_id: str) -> tuple[DuplicatePair, ...]:
        """Return indexed title candidates without queued or distinct comparisons.

        Each pair contains the target paper and one peer, and is oriented oldest
        first by insertion order. Peers appear in insertion order. A peer either
        matches the target's normalised title exactly or meets the distinct-word
        overlap threshold. Pairs already queued or recorded distinct are omitted.
        Returns an empty tuple when the target is missing.
        """
        target_rows = self._connection.execute(
            _TARGET_PAPER_QUERY, (paper_id,)
        ).fetchall()
        if not target_rows:
            return ()
        first = target_rows[0]
        target_order = first["insertion_order"]
        target = _paper_summary(target_rows)
        rows = self._connection.execute(
            _POSSIBLE_DUPLICATES_QUERY,
            {
                "paper_id": paper_id,
                "title_tokens": first["title_tokens"],
                "target_word_count": first["title_word_count"],
            },
        )
        pairs: list[DuplicatePair] = []
        for _, group in groupby(rows, key=lambda row: row["paper_id"]):
            peer_rows = list(group)
            peer_first = peer_rows[0]
            peer = _paper_summary(peer_rows)
            older, newer = (
                (peer, target)
                if peer_first["insertion_order"] < target_order
                else (target, peer)
            )
            pairs.append(
                DuplicatePair(
                    first=older,
                    second=newer,
                    exact_title=bool(peer_first["exact_title"]),
                )
            )
        return tuple(pairs)

    def paper_sources(self, paper_id: str) -> tuple[PaperSource, ...]:
        rows = self._connection.execute(
            """
            SELECT
                s.paper_id,
                s.provider,
                s.metadata,
                s.url,
                s.retrieved_at,
                l.url AS pdf_url
            FROM paper_sources AS s
            LEFT JOIN paper_pdf_locations AS l
                ON l.paper_id = s.paper_id AND l.provider = s.provider
            WHERE s.paper_id = ?
            ORDER BY s.provider, l.position
            """,
            (paper_id,),
        )
        sources: list[PaperSource] = []
        for provider, group in groupby(rows, key=lambda row: row["provider"]):
            provider_rows = list(group)
            first = provider_rows[0]
            sources.append(
                PaperSource(
                    paper_id=first["paper_id"],
                    snapshot=SourceSnapshot(
                        provider=provider,
                        metadata=json.loads(first["metadata"]),
                        url=first["url"],
                        pdf_locations=tuple(
                            row["pdf_url"]
                            for row in provider_rows
                            if row["pdf_url"] is not None
                        ),
                    ),
                    retrieved_at=first["retrieved_at"],
                )
            )
        return tuple(sources)

    def metadata_evidence(
        self, paper_id: str, labels: Sequence[str]
    ) -> list[dict[str, str]]:
        """Return allowed provider metadata labels in provider and label order."""
        rows = self._connection.execute(
            "SELECT provider, metadata FROM paper_sources"
            " WHERE paper_id = ? ORDER BY provider",
            (paper_id,),
        )
        evidence: list[dict[str, str]] = []
        for row in rows:
            evidence.extend(
                _provider_metadata_evidence(
                    row["provider"], json.loads(row["metadata"]), labels
                )
            )
        return evidence

    def same_work_evidence(self, paper: Paper) -> dict[str, Any]:
        """Return the evidence the duplicate model receives for one paper."""
        record = bibliographic_evidence(paper)
        versions = self.metadata_evidence(paper.paper_id, VERSION_LABELS)
        if versions:
            record["versions"] = versions
        return record

    def add_citation(
        self,
        citing_paper_id: str,
        cited_paper_id: str,
        *,
        source: str | None = None,
        url: str | None = None,
    ) -> None:
        """Record a directed edge; repeating an edge keeps the first provenance."""
        self._connection.execute(
            """
            INSERT INTO citations (
                citing_paper_id, cited_paper_id, source, url, discovered_at
            )
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT DO NOTHING
            """,
            (citing_paper_id, cited_paper_id, source, url, _utc_now()),
        )

    def citing_papers(self, paper_id: str) -> tuple[str, ...]:
        """Return the IDs of papers that cite the given paper."""
        rows = self._connection.execute(
            "SELECT citing_paper_id FROM citations WHERE cited_paper_id = ?"
            " ORDER BY citing_paper_id",
            (paper_id,),
        )
        return tuple(row["citing_paper_id"] for row in rows)

    def cited_papers(self, paper_id: str) -> tuple[str, ...]:
        """Return the IDs of papers that the given paper cites."""
        rows = self._connection.execute(
            "SELECT cited_paper_id FROM citations WHERE citing_paper_id = ?"
            " ORDER BY cited_paper_id",
            (paper_id,),
        )
        return tuple(row["cited_paper_id"] for row in rows)

    def record_question(self, question: Question) -> None:
        """Store a brief's identity and Markdown, keeping the first copy.

        The loader validates and hashes the exact file bytes, so the identity
        and text are recorded unchanged.
        """
        self._connection.execute(
            "INSERT INTO questions (question_id, text) VALUES (?, ?)"
            " ON CONFLICT (question_id) DO NOTHING",
            (question.question_id, question.text),
        )

    def question_text(self, question_id: str) -> str | None:
        row = self._connection.execute(
            "SELECT text FROM questions WHERE question_id = ?", (question_id,)
        ).fetchone()
        return None if row is None else row["text"]

    def record_screening(
        self,
        question_id: str,
        paper_id: str,
        passed: bool,
        *,
        model_id: str,
        prompt_version: str,
    ) -> None:
        """Keep the first completed screening result for this question and paper.

        Repeated writes are ignored, and the model and prompt versions record
        the provenance of the retained result rather than identifying it.
        """
        self._connection.execute(
            """
            INSERT INTO screening_decisions (
                question_id, paper_id, passed, model_id, prompt_version
            )
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT (question_id, paper_id) DO NOTHING
            """,
            (question_id, paper_id, passed, model_id, prompt_version),
        )

    def get_screening(
        self, question_id: str, paper_id: str
    ) -> ScreeningDecision | None:
        row = self._connection.execute(
            "SELECT passed, model_id, prompt_version FROM screening_decisions"
            " WHERE question_id = ? AND paper_id = ?",
            (question_id, paper_id),
        ).fetchone()
        if row is None:
            return None
        return ScreeningDecision(
            question_id=question_id,
            paper_id=paper_id,
            passed=bool(row["passed"]),
            model_id=row["model_id"],
            prompt_version=row["prompt_version"],
        )

    def record_assessment(
        self,
        question_id: str,
        paper_id: str,
        surface: bool,
        *,
        model_id: str,
        prompt_version: str,
        explanation: str | None = None,
        pdf_filename: str | None = None,
    ) -> None:
        """Keep the first completed assessment result for this question and paper.

        A rejection carries no explanation or filename, while an approval
        requires a nonblank explanation and may suggest a filename. Repeated
        writes are ignored like screening writes.
        """
        self._connection.execute(
            """
            INSERT INTO assessment_decisions (
                question_id, paper_id, surface, model_id, prompt_version,
                explanation, pdf_filename
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (question_id, paper_id) DO NOTHING
            """,
            (
                question_id,
                paper_id,
                surface,
                model_id,
                prompt_version,
                explanation,
                pdf_filename,
            ),
        )

    def get_assessment(
        self, question_id: str, paper_id: str
    ) -> AssessmentDecision | None:
        row = self._connection.execute(
            "SELECT surface, model_id, prompt_version, explanation, pdf_filename"
            " FROM assessment_decisions WHERE question_id = ? AND paper_id = ?",
            (question_id, paper_id),
        ).fetchone()
        if row is None:
            return None
        return AssessmentDecision(
            question_id=question_id,
            paper_id=paper_id,
            surface=bool(row["surface"]),
            model_id=row["model_id"],
            prompt_version=row["prompt_version"],
            explanation=row["explanation"],
            pdf_filename=row["pdf_filename"],
        )

    def decision_counts(self, paper_id: str) -> DecisionCounts:
        """Count the distinct questions that checked and approved this paper.

        A single statement reads both stages, so the counts describe one
        snapshot. Papers without any decision count zero at every stage.
        """
        row = self._connection.execute(
            """
            WITH screening AS (
                SELECT COUNT(*) AS screened, COALESCE(SUM(passed), 0) AS passed
                FROM screening_decisions WHERE paper_id = :paper_id
            ),
            assessment AS (
                SELECT COUNT(*) AS assessed, COALESCE(SUM(surface), 0) AS approved
                FROM assessment_decisions WHERE paper_id = :paper_id
            )
            SELECT
                screening.screened,
                screening.passed,
                assessment.assessed,
                assessment.approved
            FROM screening, assessment
            """,
            {"paper_id": paper_id},
        ).fetchone()
        return DecisionCounts(
            screened=row["screened"],
            passed_screening=row["passed"],
            assessed=row["assessed"],
            approved_assessment=row["approved"],
        )

    def promote(self, paper_id: str, level: EnrichmentLevel) -> EnrichmentLevel:
        """Raise a paper's enrichment level, never lowering it.

        Returns the level in effect afterwards, which equals the request only if
        the paper advanced. The caller remains responsible for acquiring inputs.
        """
        target = EnrichmentLevel(level)
        with self._transaction():
            row = self._connection.execute(
                "SELECT enrichment_level FROM papers WHERE paper_id = ?",
                (paper_id,),
            ).fetchone()
            if row is None:
                raise LibraryError(f"paper not found: {paper_id}")
            current = EnrichmentLevel(row["enrichment_level"])
            if _level_rank(target) <= _level_rank(current):
                return current
            self._connection.execute(
                "UPDATE papers SET enrichment_level = ?, updated_at = ?"
                " WHERE paper_id = ?",
                (target.value, _utc_now(), paper_id),
            )
            return target

    def add_artefact_bytes(
        self,
        paper_id: str,
        data: bytes,
        *,
        role: ArtefactRole,
        media_type: str = DEFAULT_MEDIA_TYPE,
        source: str | None = None,
        url: str | None = None,
    ) -> str:
        """Store bytes and associate them with a paper.

        A paper holds at most one PDF and one extracted-text artefact, so
        supplying different bytes for an occupied main role raises
        ``sqlite3.IntegrityError``. Supplementary artefacts are unlimited.
        The completed file and its directory entry are synced before any
        database reference is committed. Repeating an association keeps its
        first source and URL. An existing blob keeps its media type unless the
        registered default is upgraded to a specific type; conflicting
        specific types raise ``LibraryError``.
        """
        role = ArtefactRole(role)
        return self._record_artefact(
            paper_id,
            self._artefacts.put_bytes(data),
            role,
            media_type,
            source,
            url,
        )

    def add_artefact_file(
        self,
        paper_id: str,
        path: Path,
        *,
        role: ArtefactRole,
        media_type: str = DEFAULT_MEDIA_TYPE,
        source: str | None = None,
        url: str | None = None,
    ) -> str:
        """Import a file by content, leaving the given file unchanged.

        Provenance, role, media-type and durability rules match
        ``add_artefact_bytes``.
        """
        role = ArtefactRole(role)
        return self._record_artefact(
            paper_id,
            self._artefacts.put_file(path),
            role,
            media_type,
            source,
            url,
        )

    def get_artefact(self, artefact_id: str) -> Artefact | None:
        row = self._connection.execute(
            "SELECT artefact_id, byte_size, media_type FROM artefacts"
            " WHERE artefact_id = ?",
            (artefact_id,),
        ).fetchone()
        if row is None:
            return None
        return self._artefact(row)

    def _artefact(self, row: sqlite3.Row) -> Artefact:
        return Artefact(
            artefact_id=row["artefact_id"],
            byte_size=row["byte_size"],
            media_type=row["media_type"],
            path=self._artefacts.path(row["artefact_id"]),
        )

    def paper_artefacts(self, paper_id: str) -> tuple[ArtefactLink, ...]:
        rows = self._connection.execute(
            "SELECT a.artefact_id, a.byte_size, a.media_type, pa.role,"
            " pa.source, pa.url"
            " FROM paper_artefacts AS pa JOIN artefacts AS a USING (artefact_id)"
            " WHERE pa.paper_id = ? ORDER BY a.artefact_id, pa.role",
            (paper_id,),
        )
        return tuple(
            ArtefactLink(
                artefact=self._artefact(row),
                role=ArtefactRole(row["role"]),
                source=row["source"],
                url=row["url"],
            )
            for row in rows
        )

    def _record_artefact(
        self,
        paper_id: str,
        blob: Blob,
        role: ArtefactRole,
        media_type: str,
        source: str | None,
        url: str | None,
    ) -> str:
        now = _utc_now()
        with self._transaction():
            registered = self._connection.execute(
                "SELECT media_type FROM artefacts WHERE artefact_id = ?",
                (blob.artefact_id,),
            ).fetchone()
            if registered is None:
                self._connection.execute(
                    "INSERT INTO artefacts (artefact_id, byte_size, media_type,"
                    " created_at) VALUES (?, ?, ?, ?)",
                    (blob.artefact_id, blob.byte_size, media_type, now),
                )
            self._connection.execute(
                "INSERT INTO paper_artefacts (paper_id, artefact_id, role,"
                " created_at, source, url) VALUES (?, ?, ?, ?, ?, ?)"
                " ON CONFLICT (paper_id, artefact_id, role) DO NOTHING",
                (paper_id, blob.artefact_id, role.value, now, source, url),
            )
            if registered is not None:
                self._reconcile_media_type(
                    blob.artefact_id, registered["media_type"], media_type
                )
        return blob.artefact_id

    def _prepare_schema(self) -> None:
        version = self._connection.execute("PRAGMA user_version").fetchone()[0]
        if version == SCHEMA_VERSION:
            return
        if version != 0:
            raise LibraryError(
                f"library schema version {version} is not supported: "
                f"{self.database_path}"
            )
        with self._transaction():
            for statement in SCHEMA:
                self._connection.execute(statement)
            self._connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        self._connection.execute("BEGIN IMMEDIATE")
        try:
            yield
            self._connection.execute("COMMIT")
        except BaseException:
            self._connection.execute("ROLLBACK")
            raise

    def _insert_title_words(self, paper_id: str, words: Sequence[str]) -> None:
        self._connection.executemany(
            "INSERT INTO paper_title_words (paper_id, word) VALUES (?, ?)",
            ((paper_id, word) for word in words),
        )

    def _fill_title_index(
        self,
        paper_id: str,
        previous: str | None,
        current: str | None,
    ) -> None:
        """A title can only change from blank, so there are no old words to remove."""
        if previous == current:
            return
        tokens, word_count, words = _title_index_values(current)
        self._connection.execute(
            "UPDATE papers SET title_tokens = ?, title_word_count = ? WHERE paper_id = ?",
            (tokens, word_count, paper_id),
        )
        self._insert_title_words(paper_id, words)

    def _insert_authors(self, paper_id: str, names: Sequence[str]) -> None:
        self._connection.executemany(
            "INSERT INTO paper_authors (paper_id, position, name) VALUES (?, ?, ?)",
            ((paper_id, position, name) for position, name in enumerate(names)),
        )

    def _find_owners(
        self,
        paper_id: str | None,
        identifiers: Sequence[Identifier],
    ) -> tuple[str, ...]:
        owners: set[str] = set()
        if paper_id is not None:
            row = self._connection.execute(
                "SELECT 1 FROM papers WHERE paper_id = ?", (paper_id,)
            ).fetchone()
            if row is None:
                raise LibraryError(f"paper not found: {paper_id}")
            owners.add(paper_id)
        for identifier in identifiers:
            if (owner := self.find_paper_id(identifier)) is not None:
                owners.add(owner)
        if len(owners) < 2:
            return tuple(owners)
        placeholders = ", ".join("?" for _ in owners)
        return tuple(
            row["paper_id"]
            for row in self._connection.execute(
                f"SELECT paper_id FROM papers"
                f" WHERE paper_id IN ({placeholders}) ORDER BY rowid",
                tuple(owners),
            )
        )

    def _insert_paper(self, candidate: Candidate) -> str:
        paper_id = str(uuid.uuid4())
        now = _utc_now()
        title_tokens, title_word_count, title_words = _title_index_values(
            candidate.title
        )
        self._connection.execute(
            """
            INSERT INTO papers (
                paper_id, title, title_tokens, title_word_count, abstract,
                published, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                paper_id,
                candidate.title,
                title_tokens,
                title_word_count,
                candidate.abstract,
                candidate.published,
                now,
                now,
            ),
        )
        self._insert_title_words(paper_id, title_words)
        self._insert_authors(paper_id, candidate.authors)
        return paper_id

    def _bind_identifiers(
        self,
        paper_id: str,
        bindings: Sequence[Identifier],
    ) -> None:
        now = _utc_now()
        self._connection.executemany(
            """
            INSERT INTO external_identifiers (namespace, value, paper_id, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT (namespace, value) DO NOTHING
            """,
            (
                (identifier.namespace, identifier.value, paper_id, now)
                for identifier in bindings
            ),
        )

    def _fill_candidate_metadata(self, paper_id: str, candidate: Candidate) -> None:
        if (
            nonblank(candidate.title) is None
            and nonblank(candidate.abstract) is None
            and nonblank(candidate.published) is None
            and not candidate.authors
        ):
            return
        row = self._connection.execute(
            "SELECT title, abstract, published FROM papers WHERE paper_id = ?",
            (paper_id,),
        ).fetchone()
        new_title = _prefer_nonblank(row["title"], candidate.title)
        new_abstract = _prefer_nonblank(row["abstract"], candidate.abstract)
        new_published = _prefer_nonblank(row["published"], candidate.published)
        fill_authors = bool(candidate.authors) and (
            self._connection.execute(
                "SELECT 1 FROM paper_authors WHERE paper_id = ? LIMIT 1", (paper_id,)
            ).fetchone()
            is None
        )
        if not fill_authors and (
            new_title == row["title"]
            and new_abstract == row["abstract"]
            and new_published == row["published"]
        ):
            return
        if fill_authors:
            self._insert_authors(paper_id, candidate.authors)
        self._connection.execute(
            "UPDATE papers SET title = ?, abstract = ?, published = ?,"
            " updated_at = ? WHERE paper_id = ?",
            (new_title, new_abstract, new_published, _utc_now(), paper_id),
        )
        self._fill_title_index(paper_id, row["title"], new_title)
        self._invalidate_distinct_decisions(paper_id)
        self._mark_for_reconciliation(paper_id)

    def _insert_pdf_locations(
        self,
        paper_id: str,
        provider: str,
        locations: Sequence[str],
    ) -> None:
        self._connection.executemany(
            "INSERT INTO paper_pdf_locations"
            " (paper_id, provider, position, url) VALUES (?, ?, ?, ?)",
            (
                (paper_id, provider, position, location)
                for position, location in enumerate(locations)
            ),
        )

    def _fill_source(
        self,
        paper_id: str,
        source: SourceSnapshot,
    ) -> None:
        existing = self._connection.execute(
            "SELECT 1 FROM paper_sources WHERE paper_id = ? AND provider = ?",
            (paper_id, source.provider),
        ).fetchone()
        if existing is not None:
            return
        self._connection.execute(
            """
            INSERT INTO paper_sources (
                paper_id, provider, metadata, url, retrieved_at
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                paper_id,
                source.provider,
                json.dumps(dict(source.metadata), sort_keys=True),
                source.url,
                _utc_now(),
            ),
        )
        self._insert_pdf_locations(paper_id, source.provider, source.pdf_locations)
        if _provider_metadata_evidence(
            source.provider, source.metadata, VERSION_LABELS
        ):
            self._invalidate_distinct_decisions(paper_id)
        self._mark_for_reconciliation(paper_id)

    def _load_merge_papers(
        self, first_id: str, second_id: str
    ) -> tuple[Paper, Paper, bool]:
        """Load both papers and report whether either is awaiting a duplicate search."""
        rows = self._connection.execute(
            """
            SELECT
                p.paper_id,
                p.title,
                p.abstract,
                p.published,
                p.enrichment_level,
                p.needs_reconciliation,
                a.name
            FROM papers AS p
            LEFT JOIN paper_authors AS a ON a.paper_id = p.paper_id
            WHERE p.paper_id IN (?, ?)
            ORDER BY p.paper_id, a.position
            """,
            (first_id, second_id),
        ).fetchall()
        loaded: dict[str, Paper] = {}
        for paper_id, group in groupby(rows, key=lambda row: row["paper_id"]):
            paper = _paper(list(group))
            if paper is not None:
                loaded[paper_id] = paper
        if first_id not in loaded:
            raise LibraryError(f"paper not found: {first_id}")
        if second_id not in loaded:
            raise LibraryError(f"paper not found: {second_id}")
        pending = any(row["needs_reconciliation"] for row in rows)
        return loaded[first_id], loaded[second_id], pending

    def _merge_bibliographic_fields(self, first: Paper, second: Paper) -> Paper:
        """Fill the first paper's missing fields and raise its enrichment level."""
        new_title = _prefer_nonblank(first.title, second.title)
        new_abstract = _prefer_nonblank(first.abstract, second.abstract)
        new_published = _prefer_nonblank(first.published, second.published)
        new_level = max(
            first.enrichment_level, second.enrichment_level, key=_level_rank
        )
        if not first.authors and second.authors:
            self._connection.execute(
                "UPDATE paper_authors SET paper_id = ? WHERE paper_id = ?",
                (first.paper_id, second.paper_id),
            )
        self._connection.execute(
            """
            UPDATE papers SET
                title = ?,
                abstract = ?,
                published = ?,
                enrichment_level = ?,
                updated_at = ?
            WHERE paper_id = ?
            """,
            (
                new_title,
                new_abstract,
                new_published,
                new_level.value,
                _utc_now(),
                first.paper_id,
            ),
        )
        self._fill_title_index(first.paper_id, first.title, new_title)
        return replace(
            first,
            title=new_title,
            abstract=new_abstract,
            authors=first.authors or second.authors,
            published=new_published,
            enrichment_level=new_level,
        )

    def _transfer_identifiers(self, first_id: str, second_id: str) -> None:
        self._connection.execute(
            "UPDATE external_identifiers SET paper_id = ? WHERE paper_id = ?",
            (first_id, second_id),
        )

    def _transfer_sources(self, first_id: str, second_id: str) -> None:
        self._connection.execute(
            """
            UPDATE paper_sources AS incoming
            SET paper_id = ?
            WHERE incoming.paper_id = ?
              AND NOT EXISTS (
                  SELECT 1 FROM paper_sources AS existing
                  WHERE existing.paper_id = ?
                    AND existing.provider = incoming.provider
              )
            """,
            (first_id, second_id, first_id),
        )

    def _redirect_citations(self, first_id: str, second_id: str) -> None:
        self._connection.execute(
            """
            INSERT INTO citations (
                citing_paper_id, cited_paper_id, source, url, discovered_at
            )
            SELECT citing_paper_id, ?, source, url, discovered_at
            FROM citations
            WHERE cited_paper_id = ? AND citing_paper_id <> ?
            ON CONFLICT (citing_paper_id, cited_paper_id) DO NOTHING
            """,
            (first_id, second_id, first_id),
        )
        self._connection.execute(
            """
            INSERT INTO citations (
                citing_paper_id, cited_paper_id, source, url, discovered_at
            )
            SELECT ?, cited_paper_id, source, url, discovered_at
            FROM citations
            WHERE citing_paper_id = ? AND cited_paper_id <> ?
            ON CONFLICT (citing_paper_id, cited_paper_id) DO NOTHING
            """,
            (first_id, second_id, first_id),
        )

    def _transfer_decisions(self, first_id: str, second_id: str) -> None:
        self._connection.execute(
            """
            INSERT INTO screening_decisions (
                question_id, paper_id, passed, model_id, prompt_version
            )
            SELECT question_id, ?, passed, model_id, prompt_version
            FROM screening_decisions
            WHERE paper_id = ?
            ON CONFLICT (question_id, paper_id) DO NOTHING
            """,
            (first_id, second_id),
        )
        self._connection.execute(
            """
            INSERT INTO assessment_decisions (
                question_id, paper_id, surface, model_id, prompt_version,
                explanation, pdf_filename
            )
            SELECT question_id, ?, surface, model_id, prompt_version,
                   explanation, pdf_filename
            FROM assessment_decisions
            WHERE paper_id = ?
            ON CONFLICT (question_id, paper_id) DO NOTHING
            """,
            (first_id, second_id),
        )

    def _transfer_artefacts(self, first_id: str, second_id: str) -> None:
        self._connection.execute(
            """
            INSERT INTO paper_artefacts (
                paper_id, artefact_id, role, created_at, source, url
            )
            SELECT ?, artefact_id, role, created_at, source, url
            FROM paper_artefacts
            WHERE paper_id = ?
            ON CONFLICT DO NOTHING
            """,
            (first_id, second_id),
        )

    def _redirect_comparisons(self, first_id: str, second_id: str) -> None:
        self._connection.execute(
            """
            INSERT INTO paper_comparisons (first_id, second_id, status)
            SELECT min(?, other_id), max(?, other_id), status
            FROM (
                SELECT
                    CASE WHEN first_id = ? THEN second_id ELSE first_id END
                        AS other_id,
                    status
                FROM paper_comparisons
                WHERE first_id = ? OR second_id = ?
            )
            WHERE other_id <> ?
            ON CONFLICT (first_id, second_id) DO UPDATE SET status = 'distinct'
            WHERE excluded.status = 'distinct'
              AND paper_comparisons.status <> 'distinct'
            """,
            (first_id, first_id, second_id, second_id, second_id, first_id),
        )

    def _merge_into(
        self,
        first_id: str,
        second_id: str,
    ) -> None:
        """Merge one paper into another within an open write transaction."""
        first, second, pending = self._load_merge_papers(first_id, second_id)
        if first_id == second_id:
            return

        first_evidence = self.same_work_evidence(first)
        second_evidence = self.same_work_evidence(second)
        merged = self._merge_bibliographic_fields(first, second)
        self._transfer_identifiers(first_id, second_id)
        self._transfer_sources(first_id, second_id)

        merged_evidence = self.same_work_evidence(merged)
        survivor_changed = merged_evidence != first_evidence
        if survivor_changed:
            self._invalidate_distinct_decisions(first_id)
        stale_removed = False
        if merged_evidence != second_evidence:
            stale_removed = self._invalidate_distinct_decisions(second_id)
        if pending or survivor_changed or stale_removed:
            self._mark_for_reconciliation(first_id)

        self._redirect_citations(first_id, second_id)
        self._transfer_decisions(first_id, second_id)
        self._transfer_artefacts(first_id, second_id)
        self._redirect_comparisons(first_id, second_id)
        self._connection.execute("DELETE FROM papers WHERE paper_id = ?", (second_id,))

    def _are_distinct(self, first_id: str, second_id: str) -> bool:
        first, second = _ordered_pair(first_id, second_id)
        row = self._connection.execute(
            "SELECT 1 FROM paper_comparisons"
            " WHERE first_id = ? AND second_id = ? AND status = 'distinct'",
            (first, second),
        ).fetchone()
        return row is not None

    def _invalidate_distinct_decisions(self, paper_id: str) -> bool:
        """Remove all distinct decisions involving this paper and report whether any existed."""
        return (
            self._connection.execute(
                "DELETE FROM paper_comparisons"
                " WHERE status = 'distinct' AND (first_id = ? OR second_id = ?)",
                (paper_id, paper_id),
            ).rowcount
            > 0
        )

    def _mark_for_reconciliation(self, paper_id: str) -> None:
        self._connection.execute(
            "UPDATE papers SET needs_reconciliation = 1"
            " WHERE paper_id = ? AND needs_reconciliation = 0",
            (paper_id,),
        )

    def _reconcile_media_type(
        self,
        artefact_id: str,
        registered: str,
        supplied: str,
    ) -> None:
        if supplied == registered or supplied == DEFAULT_MEDIA_TYPE:
            return
        if registered == DEFAULT_MEDIA_TYPE:
            self._connection.execute(
                "UPDATE artefacts SET media_type = ? WHERE artefact_id = ?",
                (supplied, artefact_id),
            )
            return
        raise LibraryError(
            f"artefact {artefact_id} is already registered as {registered}"
        )


_PEEK_PENDING_COMPARISON_QUERY = """
SELECT
    CASE WHEN p1.rowid <= p2.rowid THEN c.first_id ELSE c.second_id END AS first_id,
    CASE WHEN p1.rowid <= p2.rowid THEN c.second_id ELSE c.first_id END AS second_id
FROM paper_comparisons AS c
JOIN papers AS p1 ON p1.paper_id = c.first_id
JOIN papers AS p2 ON p2.paper_id = c.second_id
WHERE c.status = 'pending'
ORDER BY c.rowid
LIMIT 1
"""

_GET_PAPER_QUERY = """
SELECT
    p.paper_id,
    p.title,
    p.abstract,
    p.published,
    p.enrichment_level,
    a.name
FROM papers AS p
LEFT JOIN paper_authors AS a ON a.paper_id = p.paper_id
WHERE p.paper_id = ?
ORDER BY a.position
"""

_TARGET_PAPER_QUERY = """
SELECT
    p.paper_id,
    p.rowid AS insertion_order,
    p.published,
    p.title_tokens,
    p.title_word_count,
    a.name
FROM papers AS p
LEFT JOIN paper_authors AS a ON a.paper_id = p.paper_id
WHERE p.paper_id = ?
ORDER BY a.position
"""

_POSSIBLE_DUPLICATES_QUERY = """
WITH shared AS (
    SELECT
        peer_word.paper_id,
        COUNT(*) AS common
    FROM paper_title_words AS target_word
    JOIN paper_title_words AS peer_word
      ON peer_word.word = target_word.word
     AND peer_word.paper_id <> :paper_id
    WHERE target_word.paper_id = :paper_id
    GROUP BY peer_word.paper_id
    HAVING COUNT(*) >= 2
),
candidates(peer_id) AS (
    SELECT paper_id
    FROM papers
    WHERE title_tokens = :title_tokens
      AND title_tokens <> ''
      AND paper_id <> :paper_id
    UNION
    SELECT shared.paper_id
    FROM shared
    JOIN papers AS p ON p.paper_id = shared.paper_id
    WHERE 3 * shared.common >=
          2 * (:target_word_count + p.title_word_count - shared.common)
)
SELECT
    p.paper_id,
    p.rowid AS insertion_order,
    p.published,
    a.name,
    p.title_tokens = :title_tokens AND p.title_tokens <> '' AS exact_title
FROM candidates AS candidate
JOIN papers AS p ON p.paper_id = candidate.peer_id
LEFT JOIN paper_comparisons AS c
  ON c.first_id = min(:paper_id, p.paper_id)
 AND c.second_id = max(:paper_id, p.paper_id)
LEFT JOIN paper_authors AS a ON a.paper_id = p.paper_id
WHERE c.status IS NULL
ORDER BY p.rowid, a.position
"""


def _paper(rows: Sequence[sqlite3.Row]) -> Paper | None:
    """Build one paper from its rows, which pair metadata with ordered authors."""
    if not rows:
        return None
    first = rows[0]
    return Paper(
        paper_id=first["paper_id"],
        title=first["title"],
        abstract=first["abstract"],
        authors=tuple(row["name"] for row in rows if row["name"] is not None),
        published=first["published"],
        enrichment_level=EnrichmentLevel(first["enrichment_level"]),
    )


def _paper_summary(rows: Sequence[sqlite3.Row]) -> PaperSummary:
    """Build a duplicate-search summary from rows carrying ordered authors."""
    first = rows[0]
    return PaperSummary(
        paper_id=first["paper_id"],
        authors=tuple(row["name"] for row in rows if row["name"] is not None),
        published=first["published"],
    )


def _title_index_values(title: str | None) -> tuple[str, int, tuple[str, ...]]:
    words = tokenise(title)
    distinct = tuple(sorted(set(words)))
    return " ".join(words), len(distinct), distinct


def _level_rank(level: EnrichmentLevel) -> int:
    return tuple(EnrichmentLevel).index(level)


def _prefer_nonblank(first: str | None, second: str | None) -> str | None:
    if nonblank(first) is not None:
        return first
    if nonblank(second) is not None:
        return second
    return first


def bibliographic_evidence(paper: Paper) -> dict[str, Any]:
    """Return the shared metadata block of a paper, omitting absent fields."""
    record: dict[str, Any] = {}
    title = nonblank(paper.title)
    if title is not None:
        record["title"] = title
    if paper.authors:
        record["authors"] = list(paper.authors)
    published = nonblank(paper.published)
    if published is not None:
        record["published"] = published
    abstract = nonblank(paper.abstract)
    if abstract is not None:
        record["abstract"] = abstract
    return record


def _provider_metadata_evidence(
    provider: str, metadata: Mapping[str, Any], labels: Sequence[str]
) -> list[dict[str, str]]:
    """Collect allowed string labels from one provider's metadata record."""
    evidence: list[dict[str, str]] = []
    for label in labels:
        value = metadata.get(label)
        if isinstance(value, str) and value.strip():
            evidence.append({"provider": provider, "label": label, "value": value})
    return evidence


def _ordered_pair(first_id: str, second_id: str) -> tuple[str, str]:
    return (first_id, second_id) if first_id < second_id else (second_id, first_id)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
