import hashlib
import json
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import fields
from pathlib import Path

import pytest
from storage_helpers import add_paper, are_distinct, duplicate_pair, pending_peers

from researcher import artefacts
from researcher.question import load_question
from researcher.storage import (
    _PEEK_PENDING_COMPARISON_QUERY,
    DATABASE_FILENAME,
    DEFAULT_MEDIA_TYPE,
    SCHEMA_VERSION,
    ArtefactLink,
    ArtefactRole,
    AssessmentDecision,
    Candidate,
    CandidateResolution,
    DuplicatePair,
    EnrichmentLevel,
    Identifier,
    LibraryError,
    Paper,
    PaperSource,
    PaperSummary,
    ScreeningDecision,
    SourceSnapshot,
    Storage,
)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_default_library_uses_xdg_data_not_working_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data_home = tmp_path / "data"
    cache_home = tmp_path / "cache"
    working = tmp_path / "working"
    working.mkdir()
    monkeypatch.setenv("XDG_DATA_HOME", str(data_home))
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_home))
    monkeypatch.chdir(working)
    expected = data_home / "researcher"
    with Storage() as storage:
        assert storage.root == expected
        assert storage.database_path == expected / DATABASE_FILENAME
        paper_id = add_paper(storage, title="Stored outside the working directory")
        artefact_id = storage.add_artefact_bytes(
            paper_id, b"paper text", role=ArtefactRole.EXTRACTED_TEXT
        )
        assert storage.get_artefact(artefact_id).path.parent == expected / "artefacts"
    with Storage() as reopened:
        assert reopened.get_paper(paper_id) is not None
        assert reopened.get_artefact(artefact_id).path.read_bytes() == b"paper text"
    assert list(working.iterdir()) == []
    assert not cache_home.exists()


@pytest.mark.parametrize("data_home", [None, "", "relative/data"])
def test_default_library_uses_standard_xdg_data_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, data_home: str | None
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    working = tmp_path / "working"
    working.mkdir()
    monkeypatch.setenv("HOME", str(home))
    if data_home is None:
        monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    else:
        monkeypatch.setenv("XDG_DATA_HOME", data_home)
    monkeypatch.chdir(working)
    with Storage() as storage:
        assert storage.root == home / ".local/share/researcher"
        assert storage.database_path.is_file()
    assert list(working.iterdir()) == []


def test_explicit_library_root_overrides_xdg_data_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data_home = tmp_path / "data"
    monkeypatch.setenv("XDG_DATA_HOME", str(data_home))
    explicit = tmp_path / "explicit"
    with Storage(explicit) as storage:
        assert storage.root == explicit
        assert storage.database_path == explicit / DATABASE_FILENAME
    assert not data_home.exists()


def test_minimal_paper_record_is_sparse(storage: Storage) -> None:
    paper_id = add_paper(storage)
    assert storage.get_paper(paper_id) == Paper(
        paper_id=paper_id,
        title=None,
        abstract=None,
        authors=(),
        published=None,
        enrichment_level=EnrichmentLevel.DISCOVERY,
    )


def test_metadata_round_trip(storage: Storage) -> None:
    paper_id = add_paper(
        storage,
        title="Sparse rewards",
        abstract="We study sparse rewards.",
        authors=("Ada Lovelace", "Alan Turing"),
        published="2024-05-01",
    )
    paper = storage.get_paper(paper_id)
    assert paper is not None
    assert paper.title == "Sparse rewards"
    assert paper.abstract == "We study sparse rewards."
    assert paper.authors == ("Ada Lovelace", "Alan Turing")
    assert paper.published == "2024-05-01"


def test_paper_id_survives_metadata_fills(storage: Storage) -> None:
    paper_id = add_paper(storage)
    assert storage.retain_candidate(
        Candidate(paper_id=paper_id, title="Published title", authors=["A. Author"])
    ) == CandidateResolution(paper_id, ())
    paper = storage.get_paper(paper_id)
    assert paper is not None
    assert paper.paper_id == paper_id
    assert paper.title == "Published title"
    assert paper.authors == ("A. Author",)


def test_author_rows_keep_order_repeats_and_blank_names(storage: Storage) -> None:
    first = add_paper(
        storage, title="First", authors=["Alan Turing", "Ada Lovelace", ""]
    )
    second = add_paper(
        storage, title="Second", authors=["Ada Lovelace", "Ada Lovelace"]
    )
    assert storage.get_paper(first).authors == ("Alan Turing", "Ada Lovelace", "")
    assert storage.get_paper(second).authors == ("Ada Lovelace", "Ada Lovelace")


def test_exact_name_selection_returns_every_matching_paper(storage: Storage) -> None:
    first = add_paper(storage, title="First", authors=["Ada Lovelace", "Alan Turing"])
    second = add_paper(storage, title="Second", authors=["Ada Lovelace"])
    unrelated = add_paper(storage, title="Third", authors=["Grace Hopper"])
    connection = sqlite3.connect(storage.database_path)
    try:
        rows = connection.execute(
            "SELECT paper_id FROM paper_authors WHERE name = ?", ("Ada Lovelace",)
        ).fetchall()
    finally:
        connection.close()
    selected = [row[0] for row in rows]
    assert sorted(selected) == sorted([first, second])
    assert unrelated not in selected


def test_retain_candidate_rejects_a_bare_string_without_writing(
    storage: Storage,
) -> None:
    with pytest.raises(TypeError, match="authors"):
        storage.retain_candidate(Candidate(title="Stringly", authors="Ada Lovelace"))
    connection = sqlite3.connect(storage.database_path)
    try:
        assert connection.execute("SELECT count(*) FROM papers").fetchone()[0] == 0
    finally:
        connection.close()


def test_retain_candidate_rejects_a_bare_string_without_updating(
    storage: Storage,
) -> None:
    paper_id = add_paper(storage, authors=["Ada Lovelace", "Alan Turing"])
    with pytest.raises(TypeError, match="authors"):
        storage.retain_candidate(
            Candidate(paper_id=paper_id, title="Renamed", authors="Grace Hopper")
        )
    paper = storage.get_paper(paper_id)
    assert paper is not None
    assert paper.title is None
    assert paper.authors == ("Ada Lovelace", "Alan Turing")


def test_failed_author_insert_leaves_no_paper(storage: Storage) -> None:
    # The NULL name fails the column constraint after the paper row is written.
    with pytest.raises(sqlite3.IntegrityError):
        storage.retain_candidate(
            Candidate(title="Broken", authors=["Ada Lovelace", None])
        )
    connection = sqlite3.connect(storage.database_path)
    try:
        assert connection.execute("SELECT count(*) FROM papers").fetchone()[0] == 0
    finally:
        connection.close()


def test_failed_author_fill_restores_metadata_and_rows(storage: Storage) -> None:
    paper_id = add_paper(storage, abstract="Original abstract")
    with pytest.raises(sqlite3.IntegrityError):
        storage.retain_candidate(
            Candidate(
                paper_id=paper_id,
                title="Filled title",
                abstract="Filled abstract",
                authors=["Alan Turing", None],
            )
        )
    paper = storage.get_paper(paper_id)
    assert paper is not None
    assert (paper.title, paper.abstract) == (None, "Original abstract")
    assert paper.authors == ()


def test_retain_candidate_fill_preserves_sources_and_artefacts(
    storage: Storage,
) -> None:
    paper_id = add_paper(storage, source=SourceSnapshot("openalex", {"id": "W1"}))
    artefact_id = storage.add_artefact_bytes(
        paper_id, b"supplementary", role=ArtefactRole.SUPPLEMENTARY
    )
    assert storage.retain_candidate(
        Candidate(paper_id=paper_id, title="Filled title")
    ) == CandidateResolution(paper_id, ())
    paper = storage.get_paper(paper_id)
    assert paper is not None and paper.title == "Filled title"
    [source] = storage.paper_sources(paper_id)
    assert source.snapshot.metadata == {"id": "W1"}
    [link] = storage.paper_artefacts(paper_id)
    assert link.artefact.artefact_id == artefact_id


@pytest.mark.parametrize("fields", [{}, {"title": "Title"}])
def test_retain_candidate_missing_paper_is_reported(
    storage: Storage, fields: dict[str, str]
) -> None:
    with pytest.raises(LibraryError, match="paper not found"):
        storage.retain_candidate(Candidate(paper_id="missing", **fields))


class InterleavingStorage(Storage):
    """A library whose first child-row read can trigger an outside write."""

    interleaved = False

    def update_on_author_read(self, update: Callable[[], object]) -> None:
        def authorizer(
            action: int, table: str | None, _column: str | None, *_args: object
        ) -> int:
            if (
                action == sqlite3.SQLITE_READ
                and table == "paper_authors"
                and not self.interleaved
            ):
                self.interleaved = True
                update()
            return sqlite3.SQLITE_OK

        self._connection.set_authorizer(authorizer)

    def update_on_location_read(self, update: Callable[[], object]) -> None:
        """Trigger an outside write when the locations are first read."""

        def authorizer(
            action: int, table: str | None, _column: str | None, *_args: object
        ) -> int:
            if (
                action == sqlite3.SQLITE_READ
                and table == "paper_pdf_locations"
                and not self.interleaved
            ):
                self.interleaved = True
                update()
            return sqlite3.SQLITE_OK

        self._connection.set_authorizer(authorizer)


def test_get_paper_reads_metadata_and_authors_coherently(tmp_path: Path) -> None:
    root = tmp_path / "library"
    with InterleavingStorage(root) as storage, Storage(root) as writer:
        paper_id = add_paper(storage)
        storage.update_on_author_read(
            lambda: writer.retain_candidate(
                Candidate(
                    paper_id=paper_id,
                    title="Filled title",
                    authors=["Alan Turing", "Ada Lovelace"],
                )
            )
        )
        paper = storage.get_paper(paper_id)
    assert storage.interleaved
    assert paper is not None
    assert (paper.title, paper.authors) == (
        "Filled title",
        ("Alan Turing", "Ada Lovelace"),
    )


def test_find_paper_id_reads_only_identifiers(storage: Storage) -> None:
    paper_id = add_paper(
        storage,
        title="Identified",
        authors=["Ada Lovelace"],
        identifiers=[Identifier("doi", "10.1000/only")],
    )
    read_tables: set[str] = set()

    def authorizer(
        action: int, table: str | None, _column: str | None, *_args: object
    ) -> int:
        if action == sqlite3.SQLITE_READ and table is not None:
            read_tables.add(table)
        return sqlite3.SQLITE_OK

    storage._connection.set_authorizer(authorizer)
    try:
        assert storage.find_paper_id(Identifier("doi", "10.1000/only")) == paper_id
        assert storage.find_paper_id(Identifier("doi", "10.1000/missing")) is None
    finally:
        storage._connection.set_authorizer(None)
    assert read_tables == {"external_identifiers"}


def test_paper_sources_reads_metadata_and_locations_coherently(tmp_path: Path) -> None:
    root = tmp_path / "library"
    with InterleavingStorage(root) as storage, Storage(root) as writer:
        paper_id = add_paper(
            storage,
            title="Sourced",
            source=SourceSnapshot(
                "arxiv",
                {"version": "v1"},
                pdf_locations=["https://arxiv.example/1v1.pdf"],
            ),
        )
        storage.update_on_location_read(
            lambda: writer.retain_candidate(
                Candidate(
                    paper_id=paper_id,
                    source=SourceSnapshot(
                        "openalex",
                        {"id": "W2"},
                        pdf_locations=[
                            "https://openalex.example/2v1.pdf",
                            "https://openalex.example/2v2.pdf",
                        ],
                    ),
                )
            )
        )
        sources = storage.paper_sources(paper_id)
    assert storage.interleaved
    assert [source.snapshot for source in sources] == [
        SourceSnapshot(
            "arxiv",
            {"version": "v1"},
            pdf_locations=("https://arxiv.example/1v1.pdf",),
        ),
        SourceSnapshot(
            "openalex",
            {"id": "W2"},
            pdf_locations=(
                "https://openalex.example/2v1.pdf",
                "https://openalex.example/2v2.pdf",
            ),
        ),
    ]


def test_same_work_evidence_reads_ordered_provider_labels_without_locations(
    storage: Storage,
) -> None:
    paper_id = add_paper(
        storage,
        title="Evidence",
        authors=["Ada Lovelace"],
        source=SourceSnapshot(
            "openreview",
            {
                "venue": "Synthetic Conference",
                "decision": "Accept (poster)",
                "version": "v1",
                "revision": "r1",
            },
            pdf_locations=["https://openreview.example/1.pdf"],
        ),
    )
    storage.retain_candidate(
        Candidate(
            paper_id=paper_id,
            source=SourceSnapshot(
                "arxiv",
                {"version": "v2", "revision": " ", "decision": 7},
                pdf_locations=["https://arxiv.example/1.pdf"],
            ),
        )
    )
    storage.retain_candidate(
        Candidate(
            paper_id=paper_id,
            source=SourceSnapshot(
                "openalex",
                {"version": 2, "revision": "r3", "venue": None},
                pdf_locations=["https://openalex.example/1.pdf"],
            ),
        )
    )
    paper = storage.get_paper(paper_id)
    assert paper is not None
    read_tables: set[str] = set()

    def authorizer(
        action: int, table: str | None, _column: str | None, *_args: object
    ) -> int:
        if action == sqlite3.SQLITE_READ and table is not None:
            read_tables.add(table)
        return sqlite3.SQLITE_OK

    storage._connection.set_authorizer(authorizer)
    try:
        evidence = storage.same_work_evidence(paper)
        versions = storage.metadata_evidence(paper_id, ("version", "revision"))
        publications = storage.metadata_evidence(paper_id, ("decision", "venue"))
    finally:
        storage._connection.set_authorizer(None)
    assert read_tables == {"paper_sources"}
    assert evidence == {
        "title": "Evidence",
        "authors": ["Ada Lovelace"],
        "versions": [
            {"provider": "arxiv", "label": "version", "value": "v2"},
            {"provider": "openalex", "label": "revision", "value": "r3"},
            {"provider": "openreview", "label": "version", "value": "v1"},
            {"provider": "openreview", "label": "revision", "value": "r1"},
        ],
    }
    assert versions == evidence["versions"]
    assert publications == [
        {
            "provider": "openreview",
            "label": "decision",
            "value": "Accept (poster)",
        },
        {
            "provider": "openreview",
            "label": "venue",
            "value": "Synthetic Conference",
        },
    ]


def test_same_work_evidence_omits_absent_fields_and_empty_versions(
    storage: Storage,
) -> None:
    paper_id = add_paper(
        storage,
        source=SourceSnapshot(
            "arxiv", {"version": " ", "revision": 2, "venue": "Unrelated"}
        ),
    )
    paper = storage.get_paper(paper_id)
    assert paper is not None
    assert storage.same_work_evidence(paper) == {}
    assert storage.metadata_evidence(paper_id, ("version", "revision")) == []


def test_identifier_lookup_and_listing(storage: Storage) -> None:
    paper_id = add_paper(
        storage,
        title="Identified",
        authors=["Ada Lovelace", "Alan Turing"],
        identifiers=[
            Identifier("doi", "10.1000/example"),
            Identifier("arxiv", "2401.00001"),
        ],
    )
    assert storage.find_paper_id(Identifier("doi", "10.1000/example")) == paper_id
    assert storage.find_paper_id(Identifier("arxiv", "2401.00001")) == paper_id
    assert storage.find_paper_id(Identifier("doi", "10.1000/other")) is None
    assert storage.identifiers(paper_id) == (
        Identifier(namespace="arxiv", value="2401.00001"),
        Identifier(namespace="doi", value="10.1000/example"),
    )


def test_identifier_for_missing_paper_violates_foreign_key(storage: Storage) -> None:
    with closing(sqlite3.connect(storage.database_path)) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO external_identifiers (namespace, value, paper_id,"
                " created_at) VALUES (?, ?, ?, ?)",
                ("doi", "10.1000/missing", "missing", "now"),
            )


def test_paper_source_shape_and_provider_key(storage: Storage) -> None:
    paper_id = add_paper(
        storage, title="Sourced", source=SourceSnapshot("openalex", {"id": "W1"})
    )
    [source] = storage.paper_sources(paper_id)
    assert [field.name for field in fields(PaperSource)] == [
        "paper_id",
        "snapshot",
        "retrieved_at",
    ]
    assert isinstance(source.snapshot, SourceSnapshot)
    assert [field.name for field in fields(SourceSnapshot)] == [
        "provider",
        "metadata",
        "url",
        "pdf_locations",
    ]
    assert (source.paper_id, source.snapshot.provider) == (paper_id, "openalex")
    assert not any(
        hasattr(source, name)
        for name in ("provider", "metadata", "url", "pdf_locations")
    )
    assert source.snapshot.metadata == {"id": "W1"}
    assert source.snapshot.pdf_locations == ()
    assert source.snapshot.url is None
    assert source.retrieved_at
    assert storage.paper_sources("missing") == ()


def test_paper_sources_are_retained_per_provider(storage: Storage) -> None:
    paper_id = add_paper(
        storage,
        title="Sourced",
        source=SourceSnapshot(
            "openalex",
            {"id": "W1", "counts": {"cited_by": 3}},
            url="https://openalex.example/W1",
            pdf_locations=["https://openalex.example/W1.pdf"],
        ),
    )
    storage.retain_candidate(
        Candidate(
            paper_id=paper_id, source=SourceSnapshot("arxiv", {"id": "2401.00001"})
        )
    )
    storage.retain_candidate(
        Candidate(
            paper_id=paper_id,
            source=SourceSnapshot(
                "openalex",
                {"id": "W1", "counts": {"cited_by": 4}},
                url="https://other.example/W1",
                pdf_locations=["https://other.example/W1.pdf"],
            ),
        )
    )
    records = {
        record.snapshot.provider: record for record in storage.paper_sources(paper_id)
    }
    assert all(record.paper_id == paper_id for record in records.values())
    assert records["openalex"].snapshot.metadata == {
        "id": "W1",
        "counts": {"cited_by": 3},
    }
    assert records["openalex"].snapshot.url == "https://openalex.example/W1"
    assert records["openalex"].snapshot.pdf_locations == (
        "https://openalex.example/W1.pdf",
    )
    assert records["arxiv"].snapshot.metadata == {"id": "2401.00001"}
    assert records["arxiv"].snapshot.url is None
    assert records["arxiv"].snapshot.pdf_locations == ()
    assert all(record.retrieved_at for record in records.values())


@pytest.mark.parametrize("existing", [False, True])
def test_pdf_locations_reject_a_bare_string_without_changing_sources(
    storage: Storage, existing: bool
) -> None:
    paper_id = add_paper(storage, title="Located")
    if existing:
        storage.retain_candidate(
            Candidate(
                paper_id=paper_id,
                source=SourceSnapshot(
                    "arxiv",
                    {"version": "v1"},
                    pdf_locations=["https://arxiv.example/paper.pdf"],
                ),
            )
        )
    before = storage.paper_sources(paper_id)
    with pytest.raises(TypeError, match="pdf_locations"):
        storage.retain_candidate(
            Candidate(
                paper_id=paper_id,
                source=SourceSnapshot(
                    "arxiv",
                    {"version": "v2"},
                    pdf_locations="https://arxiv.example/paper.pdf",
                ),
            )
        )
    assert storage.paper_sources(paper_id) == before


def test_missing_paper_source_violates_foreign_key(storage: Storage) -> None:
    with closing(sqlite3.connect(storage.database_path)) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO paper_sources (paper_id, provider, metadata, url,"
                " retrieved_at) VALUES (?, ?, ?, ?, ?)",
                ("missing", "openalex", '{"id": "W1"}', None, "now"),
            )


def test_one_pdf_and_one_extracted_text_coexist(storage: Storage) -> None:
    paper_id = add_paper(storage, title="Main pair")
    pdf = storage.add_artefact_bytes(
        paper_id, b"%PDF-1.7", role=ArtefactRole.PDF, media_type="application/pdf"
    )
    text = storage.add_artefact_bytes(
        paper_id, b"extracted text", role=ArtefactRole.EXTRACTED_TEXT
    )
    links = storage.paper_artefacts(paper_id)
    assert {(link.artefact.artefact_id, link.role) for link in links} == {
        (pdf, ArtefactRole.PDF),
        (text, ArtefactRole.EXTRACTED_TEXT),
    }
    assert {link.source for link in links} == {None}


@pytest.mark.parametrize(
    ("role", "media_type"),
    [
        (ArtefactRole.PDF, "application/pdf"),
        (ArtefactRole.EXTRACTED_TEXT, "text/plain"),
    ],
)
def test_a_paper_holds_one_artefact_per_main_role(
    storage: Storage, role: ArtefactRole, media_type: str
) -> None:
    paper_id = add_paper(storage, title="One main artefact")
    recorded = storage.add_artefact_bytes(
        paper_id, b"first", role=role, media_type=media_type, source="arxiv"
    )
    with pytest.raises(
        sqlite3.IntegrityError, match="paper_artefacts.paper_id, paper_artefacts.role"
    ):
        storage.add_artefact_bytes(
            paper_id, b"second", role=role, media_type=media_type, source="openalex"
        )
    [link] = storage.paper_artefacts(paper_id)
    assert (link.artefact.artefact_id, link.source) == (recorded, "arxiv")
    assert link.artefact.path.read_bytes() == b"first"
    # The rejected artefact leaves no record but may leave its completed blob.
    assert storage.get_artefact(digest(b"second")) is None
    assert (storage.root / "artefacts" / digest(b"second")).read_bytes() == b"second"


def test_repeated_main_artefact_keeps_one_link_and_first_provenance(
    storage: Storage,
) -> None:
    paper_id = add_paper(storage, title="Repeated main artefact")
    first = storage.add_artefact_bytes(
        paper_id,
        b"%PDF-1.7",
        role=ArtefactRole.PDF,
        source="arxiv",
        url="https://arxiv.example/pdf/1",
    )
    second = storage.add_artefact_bytes(
        paper_id,
        b"%PDF-1.7",
        role=ArtefactRole.PDF,
        source="openalex",
        url="https://openalex.example/pdf/1",
    )
    assert first == second
    [link] = storage.paper_artefacts(paper_id)
    assert (link.source, link.url) == ("arxiv", "https://arxiv.example/pdf/1")


@pytest.mark.parametrize("from_file", [False, True])
def test_invalid_role_does_not_store_an_artefact(
    storage: Storage, tmp_path: Path, from_file: bool
) -> None:
    paper_id = add_paper(storage, title="Invalid role")
    data = b"unretained input"
    source = tmp_path / "source.txt"
    source.write_bytes(data)
    with pytest.raises(ValueError, match="not-a-role"):
        if from_file:
            storage.add_artefact_file(paper_id, source, role="not-a-role")
        else:
            storage.add_artefact_bytes(paper_id, data, role="not-a-role")
    assert storage.paper_artefacts(paper_id) == ()
    assert storage.get_artefact(digest(data)) is None
    assert list((storage.root / "artefacts").iterdir()) == []
    assert source.read_bytes() == data


def test_supplementary_artefacts_are_unlimited(storage: Storage) -> None:
    paper_id = add_paper(storage, title="Supplementary set")
    stored = [
        storage.add_artefact_bytes(
            paper_id,
            f"review {index}".encode(),
            role=ArtefactRole.SUPPLEMENTARY,
            source="openreview",
        )
        for index in range(3)
    ]
    assert [
        link.artefact.artefact_id for link in storage.paper_artefacts(paper_id)
    ] == sorted(stored)


def test_main_artefact_limits_are_per_paper(storage: Storage) -> None:
    first, second = (add_paper(storage, title=title) for title in ("First", "Second"))
    first_pdf = storage.add_artefact_bytes(
        first, b"%PDF-1.7 first", role=ArtefactRole.PDF
    )
    second_pdf = storage.add_artefact_bytes(
        second, b"%PDF-1.7 second", role=ArtefactRole.PDF
    )
    with pytest.raises(
        sqlite3.IntegrityError, match="paper_artefacts.paper_id, paper_artefacts.role"
    ):
        storage.add_artefact_bytes(first, b"%PDF-1.7 second", role=ArtefactRole.PDF)
    [link] = storage.paper_artefacts(first)
    assert link.artefact.artefact_id == first_pdf
    [link] = storage.paper_artefacts(second)
    assert link.artefact.artefact_id == second_pdf


def test_direct_writes_enforce_one_main_artefact_per_paper(storage: Storage) -> None:
    paper_id = add_paper(storage, title="Direct")
    other = add_paper(storage, title="Other")
    recorded = storage.add_artefact_bytes(
        paper_id, b"%PDF-1.7 recorded", role=ArtefactRole.PDF
    )
    spare = storage.add_artefact_bytes(other, b"%PDF-1.7 spare", role=ArtefactRole.PDF)
    connection = sqlite3.connect(storage.database_path)
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        with pytest.raises(
            sqlite3.IntegrityError,
            match="paper_artefacts.paper_id, paper_artefacts.role",
        ):
            connection.execute(
                "INSERT INTO paper_artefacts (paper_id, artefact_id, role,"
                " created_at) VALUES (?, ?, ?, ?)",
                (paper_id, spare, ArtefactRole.PDF.value, "now"),
            )
        for artefact_id in (recorded, spare):
            connection.execute(
                "INSERT INTO paper_artefacts (paper_id, artefact_id, role,"
                " created_at) VALUES (?, ?, ?, ?)",
                (paper_id, artefact_id, ArtefactRole.SUPPLEMENTARY.value, "now"),
            )
        assert (
            connection.execute(
                "SELECT COUNT(*) FROM paper_artefacts WHERE paper_id = ?",
                (paper_id,),
            ).fetchone()[0]
            == 3
        )
    finally:
        connection.rollback()
        connection.close()


def test_supplementary_artefact_records_provenance(storage: Storage) -> None:
    paper_id = add_paper(storage, title="Supplementary")
    artefact_id = storage.add_artefact_bytes(
        paper_id,
        b"<html>reviews</html>",
        role=ArtefactRole.SUPPLEMENTARY,
        source="openreview",
        url="https://openreview.example/forum?id=1",
    )
    [link] = storage.paper_artefacts(paper_id)
    assert [field.name for field in fields(ArtefactLink)] == [
        "artefact",
        "role",
        "source",
        "url",
    ]
    assert link.artefact == storage.get_artefact(artefact_id)
    assert link.artefact.artefact_id == artefact_id
    assert (link.source, link.url) == (
        "openreview",
        "https://openreview.example/forum?id=1",
    )
    assert link.artefact.path.read_bytes() == b"<html>reviews</html>"


def test_shared_content_is_stored_once(storage: Storage) -> None:
    data = b"%PDF-1.7 shared"
    first = add_paper(storage, title="First")
    second = add_paper(storage, title="Second")
    first_artefact = storage.add_artefact_bytes(first, data, role=ArtefactRole.PDF)
    second_artefact = storage.add_artefact_bytes(second, data, role=ArtefactRole.PDF)
    assert first_artefact == second_artefact == digest(data)
    artefact = storage.get_artefact(first_artefact)
    assert artefact is not None
    assert artefact.byte_size == len(data)
    assert [path.name for path in artefact.path.parent.iterdir()] == [digest(data)]
    assert storage.paper_artefacts(first)[0].artefact.artefact_id == first_artefact
    assert storage.paper_artefacts(second)[0].artefact.artefact_id == second_artefact


def test_imported_file_keeps_source_and_uses_managed_path(
    storage: Storage, tmp_path: Path
) -> None:
    paper_id = add_paper(storage, title="Imported")
    source = tmp_path / "Downloads" / "final final.pdf"
    source.parent.mkdir()
    source.write_bytes(b"%PDF-1.7 imported")
    before = source.stat()
    artefact_id = storage.add_artefact_file(
        paper_id, source, role=ArtefactRole.PDF, media_type="application/pdf"
    )
    after = source.stat()
    assert source.read_bytes() == b"%PDF-1.7 imported"
    assert after.st_mtime_ns == before.st_mtime_ns
    path = storage.get_artefact(artefact_id).path
    assert path.name == digest(b"%PDF-1.7 imported")
    assert path.parent == storage.root / "artefacts"
    assert "final final" not in str(path)


@pytest.mark.parametrize("root", [Path("library"), Path("sub/../library")])
def test_import_with_a_relative_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, root: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "sub").mkdir()
    data = b"%PDF-1.7 relative"
    source = tmp_path / "download.pdf"
    source.write_bytes(data)
    with Storage(root) as storage:
        paper_id = add_paper(storage, title="Relative")
        artefact_id = storage.add_artefact_file(paper_id, source, role=ArtefactRole.PDF)
        assert storage.get_artefact(artefact_id).path.read_bytes() == data
        assert storage.paper_artefacts(paper_id)[0].artefact.artefact_id == artefact_id


def test_failed_link_rolls_back_the_artefact_record(storage: Storage) -> None:
    data = b"%PDF-1.7 unlinked"
    with pytest.raises(sqlite3.IntegrityError):
        storage.add_artefact_bytes("missing", data, role=ArtefactRole.PDF)
    assert storage.get_artefact(digest(data)) is None
    # A completed but unreferenced blob is acceptable; no temporary file remains.
    assert [path.name for path in (storage.root / "artefacts").iterdir()] == [
        digest(data)
    ]


def test_failed_write_removes_the_artefact_record(
    storage: Storage, monkeypatch: pytest.MonkeyPatch
) -> None:
    paper_id = add_paper(storage, title="Interrupted")

    def fail_replace(source: Path, destination: Path) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(artefacts.os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated"):
        storage.add_artefact_bytes(paper_id, b"%PDF-1.7", role=ArtefactRole.PDF)
    assert storage.get_artefact(digest(b"%PDF-1.7")) is None
    assert list((storage.root / "artefacts").iterdir()) == []


def test_partial_import_copy_leaves_no_artefact(
    storage: Storage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paper_id = add_paper(storage, title="Partial import")
    data = b"%PDF-1.7 partial"
    source = tmp_path / "download.pdf"
    source.write_bytes(data)

    def fail_after_partial_copy(source_path: Path, destination: Path) -> None:
        Path(destination).write_bytes(data[:4])
        raise OSError("simulated copy failure")

    monkeypatch.setattr(artefacts.shutil, "copyfile", fail_after_partial_copy)
    with pytest.raises(OSError, match="simulated"):
        storage.add_artefact_file(paper_id, source, role=ArtefactRole.PDF)
    assert storage.get_artefact(digest(data)) is None
    assert storage.paper_artefacts(paper_id) == ()
    assert list((storage.root / "artefacts").iterdir()) == []
    assert source.read_bytes() == data


def test_citations_are_idempotent_and_traverse_both_directions(
    storage: Storage,
) -> None:
    citing, cited, other = (add_paper(storage, title=name) for name in ("A", "B", "C"))
    storage.add_citation(citing, cited, source="openalex", url="https://example/A")
    storage.add_citation(citing, other)
    storage.add_citation(citing, cited, source="openalex", url="https://example/A")
    assert len(storage.cited_papers(citing)) == 2
    assert set(storage.cited_papers(citing)) == {cited, other}
    assert storage.citing_papers(cited) == (citing,)
    assert storage.citing_papers(other) == (citing,)
    assert storage.citing_papers(citing) == ()
    assert storage.cited_papers(cited) == ()


def test_citation_for_missing_paper_violates_foreign_key(storage: Storage) -> None:
    paper_id = add_paper(storage, title="Present")
    with pytest.raises(sqlite3.IntegrityError):
        storage.add_citation("missing", paper_id)
    with pytest.raises(sqlite3.IntegrityError):
        storage.add_citation(paper_id, "missing")


@pytest.mark.parametrize("level", EnrichmentLevel)
def test_promotion_is_monotonic(storage: Storage, level: EnrichmentLevel) -> None:
    paper_id = add_paper(storage, title="Levelled")
    assert storage.promote(paper_id, level) == level
    assert storage.get_paper(paper_id).enrichment_level == level
    levels = tuple(EnrichmentLevel)
    for lower in levels[: levels.index(level)]:
        assert storage.promote(paper_id, lower) == level
        assert storage.get_paper(paper_id).enrichment_level == level


def test_promote_missing_paper_is_reported(storage: Storage) -> None:
    with pytest.raises(LibraryError, match="paper not found"):
        storage.promote("missing", EnrichmentLevel.SCREENING_READY)


def test_state_survives_close_and_reopen(tmp_path: Path) -> None:
    root = tmp_path / "library"
    with Storage(root) as storage:
        paper_id = add_paper(
            storage,
            title="Persisted",
            authors=["Alan Turing", "Ada Lovelace"],
            identifiers=[Identifier("doi", "10.1000/persisted")],
            source=SourceSnapshot(
                "openalex", {"id": "W1"}, pdf_locations=["https://example/1.pdf"]
            ),
        )
        artefact_id = storage.add_artefact_bytes(
            paper_id,
            b"%PDF-1.7 persisted",
            role=ArtefactRole.PDF,
            source="arxiv",
            url="https://arxiv.example/pdf/1v1",
        )
        citing = add_paper(storage, title="Citing")
        storage.add_citation(citing, paper_id)
        storage.promote(paper_id, EnrichmentLevel.READING_READY)
    with Storage(root) as reopened:
        paper = reopened.get_paper(paper_id)
        assert paper is not None
        assert paper.title == "Persisted"
        assert paper.enrichment_level == EnrichmentLevel.READING_READY
        assert paper.authors == ("Alan Turing", "Ada Lovelace")
        assert (
            reopened.find_paper_id(Identifier("doi", "10.1000/persisted")) == paper_id
        )
        [source] = reopened.paper_sources(paper_id)
        assert source.snapshot.metadata == {"id": "W1"}
        assert source.snapshot.pdf_locations == ("https://example/1.pdf",)
        [link] = reopened.paper_artefacts(paper_id)
        assert link.artefact.artefact_id == artefact_id
        assert (link.role, link.source, link.url) == (
            ArtefactRole.PDF,
            "arxiv",
            "https://arxiv.example/pdf/1v1",
        )
        assert (
            reopened.get_artefact(artefact_id).path.read_bytes()
            == b"%PDF-1.7 persisted"
        )
        assert reopened.citing_papers(paper_id) == (citing,)


def test_paper_retains_sources_locations_and_discussion_across_reopen(
    tmp_path: Path,
) -> None:
    """One paper keeps provider metadata, its main pair and supplementary discussion."""
    root = tmp_path / "library"
    review_body = "SENTINEL review body paragraph. " * 25
    discussion = json.dumps(
        {
            "forum": "forum-1",
            "notes": [
                {
                    "id": f"note-{index}",
                    "invitation": "Synthetic/-/Official_Review",
                    "content": {"review": review_body, "rating": index % 10},
                }
                for index in range(10)
            ],
        }
    ).encode()
    pdf_bytes = b"%PDF-1.7 selected main document"
    text_bytes = b"Extracted text for the selected main document."
    arxiv_locations = [
        "https://arxiv.example/pdf/2401.00001v2",
        "https://arxiv.example/pdf/2401.00001v1",
        "https://mirror.example/papers/2401.00001.pdf",
    ]
    openalex_locations = [
        "https://openalex.example/W000000001.pdf",
        "https://repository.example/bitstream/2401.00001.pdf",
    ]
    with Storage(root) as storage:
        paper_id = add_paper(
            storage,
            title="Synthetic provider paper",
            abstract="A synthetic paper used to exercise storage conformance.",
            authors=("Ada Lovelace",),
            published="2024-06-01",
            identifiers=[
                Identifier("arxiv", "2401.00001"),
                Identifier("openreview", "forum-1"),
            ],
            source=SourceSnapshot(
                "arxiv",
                {"id": "2401.00001", "version": "v2"},
                pdf_locations=arxiv_locations,
                url="https://arxiv.example/abs/2401.00001",
            ),
        )
        storage.retain_candidate(
            Candidate(
                paper_id=paper_id,
                source=SourceSnapshot(
                    "openalex",
                    {"id": "W000000001"},
                    pdf_locations=openalex_locations,
                    url="https://openalex.example/W000000001",
                ),
            )
        )
        storage.retain_candidate(
            Candidate(
                paper_id=paper_id,
                source=SourceSnapshot(
                    "openreview",
                    {
                        "forum": "forum-1",
                        "submission_number": 17,
                        "revision": "v3",
                        "decision": "Accept (poster)",
                        "venue": "Synthetic Conference 2024",
                    },
                    url="https://openreview.example/forum?id=forum-1",
                ),
            )
        )
        pdf_id = storage.add_artefact_bytes(
            paper_id,
            pdf_bytes,
            role=ArtefactRole.PDF,
            media_type="application/pdf",
            source="arxiv",
            url=arxiv_locations[0],
        )
        text_id = storage.add_artefact_bytes(
            paper_id,
            text_bytes,
            role=ArtefactRole.EXTRACTED_TEXT,
            media_type="text/plain",
            source="arxiv",
            url=arxiv_locations[0],
        )
        discussion_id = storage.add_artefact_bytes(
            paper_id,
            discussion,
            role=ArtefactRole.SUPPLEMENTARY,
            media_type="application/json",
            source="openreview",
            url="https://openreview.example/forum?id=forum-1",
        )
    with Storage(root) as reopened:
        paper = reopened.get_paper(paper_id)
        assert paper is not None
        assert paper.title == "Synthetic provider paper"
        assert set(reopened.identifiers(paper_id)) == {
            Identifier(namespace="arxiv", value="2401.00001"),
            Identifier(namespace="openreview", value="forum-1"),
        }
        records = {
            record.snapshot.provider: record
            for record in reopened.paper_sources(paper_id)
        }
        assert set(records) == {"arxiv", "openalex", "openreview"}
        assert {record.paper_id for record in records.values()} == {paper_id}
        assert records["arxiv"].snapshot.metadata == {
            "id": "2401.00001",
            "version": "v2",
        }
        assert records["arxiv"].snapshot.pdf_locations == tuple(arxiv_locations)
        assert records["arxiv"].snapshot.url == "https://arxiv.example/abs/2401.00001"
        assert records["openalex"].snapshot.metadata == {"id": "W000000001"}
        assert records["openalex"].snapshot.pdf_locations == tuple(openalex_locations)
        assert records["openreview"].snapshot.pdf_locations == ()
        assert records["openreview"].snapshot.metadata == {
            "forum": "forum-1",
            "submission_number": 17,
            "revision": "v3",
            "decision": "Accept (poster)",
            "venue": "Synthetic Conference 2024",
        }
        assert (
            records["openreview"].snapshot.url
            == "https://openreview.example/forum?id=forum-1"
        )

        links = {link.role: link for link in reopened.paper_artefacts(paper_id)}
        assert set(links) == set(ArtefactRole)
        assert links[ArtefactRole.PDF].artefact.artefact_id == pdf_id
        assert links[ArtefactRole.EXTRACTED_TEXT].artefact.artefact_id == text_id
        assert links[ArtefactRole.SUPPLEMENTARY].artefact.artefact_id == discussion_id
        assert links[ArtefactRole.PDF].artefact.path.read_bytes() == pdf_bytes
        assert (
            links[ArtefactRole.EXTRACTED_TEXT].artefact.path.read_bytes() == text_bytes
        )
        assert (
            links[ArtefactRole.SUPPLEMENTARY].artefact.path.read_bytes() == discussion
        )
        assert len(discussion) > 1000
        assert (links[ArtefactRole.PDF].source, links[ArtefactRole.PDF].url) == (
            "arxiv",
            arxiv_locations[0],
        )
        assert (
            links[ArtefactRole.SUPPLEMENTARY].source,
            links[ArtefactRole.SUPPLEMENTARY].url,
        ) == ("openreview", "https://openreview.example/forum?id=forum-1")
        assert (
            b"SENTINEL" in links[ArtefactRole.SUPPLEMENTARY].artefact.path.read_bytes()
        )

        # Candidate PDF locations stay in provider records, not the artefact store.
        stored_urls = {link.url for link in links.values()}
        unused = (set(arxiv_locations) | set(openalex_locations)) - stored_urls
        assert len(unused) == 4
        assert len(list((root / "artefacts").iterdir())) == 3

        # Full review bodies live only in the supplementary payload.
        compact = json.dumps([record.snapshot.metadata for record in records.values()])
        assert "SENTINEL" not in compact


def test_reopening_keeps_the_schema_version(tmp_path: Path) -> None:
    root = tmp_path / "library"
    with Storage(root):
        pass
    with Storage(root):
        pass
    connection = sqlite3.connect(root / DATABASE_FILENAME)
    try:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    finally:
        connection.close()


def test_unsupported_schema_version_is_reported(tmp_path: Path) -> None:
    root = tmp_path / "library"
    with Storage(root):
        pass
    connection = sqlite3.connect(root / DATABASE_FILENAME)
    try:
        connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
        connection.commit()
    finally:
        connection.close()
    with pytest.raises(LibraryError, match="schema version"):
        Storage(root)


def test_constraints_apply_to_direct_database_writes(storage: Storage) -> None:
    paper_id = add_paper(
        storage, title="Direct", identifiers=[Identifier("doi", "10.1000/direct")]
    )
    other_id = add_paper(storage, title="Other")
    connection = sqlite3.connect(storage.database_path)
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO external_identifiers (namespace, value, paper_id,"
                " created_at) VALUES (?, ?, ?, ?)",
                ("doi", "10.1000/direct", other_id, "now"),
            )
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO paper_artefacts (paper_id, artefact_id, role,"
                " created_at) VALUES (?, ?, ?, ?)",
                (paper_id, "0" * 64, ArtefactRole.SUPPLEMENTARY.value, "now"),
            )
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO papers (paper_id, enrichment_level, created_at,"
                " updated_at) VALUES (?, ?, ?, ?)",
                ("paper", "unknown", "now", "now"),
            )
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO paper_sources (paper_id, provider, metadata, url,"
                " retrieved_at) VALUES (?, ?, ?, ?, ?)",
                (paper_id, "openalex", "not json", None, "now"),
            )
    finally:
        connection.rollback()
        connection.close()


def test_source_is_unique_per_paper_and_provider(storage: Storage) -> None:
    paper_id = add_paper(
        storage,
        title="Direct",
        source=SourceSnapshot("arxiv", {"id": "2401.00001"}),
    )
    connection = sqlite3.connect(storage.database_path)
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO paper_sources (paper_id, provider, metadata,"
                " retrieved_at) VALUES (?, ?, ?, ?)",
                (paper_id, "arxiv", "{}", "now"),
            )
    finally:
        connection.close()
    [source] = storage.paper_sources(paper_id)
    assert source.snapshot.metadata == {"id": "2401.00001"}


def test_pdf_locations_are_ordered_child_rows(storage: Storage) -> None:
    locations = (
        "https://arxiv.example/pdf/2401.00001v2",
        "https://mirror.example/2401.00001.pdf",
        "https://arxiv.example/pdf/2401.00001v2",
        "",
    )
    paper_id = add_paper(
        storage,
        title="Located",
        source=SourceSnapshot("arxiv", {"id": "2401.00001"}, pdf_locations=locations),
    )
    connection = sqlite3.connect(storage.database_path)
    try:
        rows = connection.execute(
            "SELECT position, url FROM paper_pdf_locations"
            " WHERE paper_id = ? AND provider = ? ORDER BY position",
            (paper_id, "arxiv"),
        ).fetchall()
        source_columns = {
            row[1] for row in connection.execute("PRAGMA table_info('paper_sources')")
        }
    finally:
        connection.close()
    assert rows == [
        (0, locations[0]),
        (1, locations[1]),
        (2, locations[2]),
        (3, ""),
    ]
    assert "pdf_locations" not in source_columns
    [source] = storage.paper_sources(paper_id)
    assert source.snapshot.pdf_locations == locations


def test_source_location_schema_uses_a_composite_key_and_cascade(
    storage: Storage,
) -> None:
    connection = sqlite3.connect(storage.database_path)
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        columns = {
            row[1]: (row[2], row[3], row[5])
            for row in connection.execute("PRAGMA table_info('paper_pdf_locations')")
        }
        foreign_keys = {
            (row[2], row[3], row[4], row[6])
            for row in connection.execute(
                "PRAGMA foreign_key_list('paper_pdf_locations')"
            )
        }
        source_columns = {
            row[1] for row in connection.execute("PRAGMA table_info('paper_sources')")
        }
    finally:
        connection.close()
    assert columns == {
        "paper_id": ("TEXT", 1, 1),
        "provider": ("TEXT", 1, 2),
        "position": ("INTEGER", 1, 3),
        "url": ("TEXT", 1, 0),
    }
    assert foreign_keys == {
        ("paper_sources", "paper_id", "paper_id", "CASCADE"),
        ("paper_sources", "provider", "provider", "CASCADE"),
    }
    assert "pdf_locations" not in source_columns


def test_source_location_constraints_apply_to_direct_writes(storage: Storage) -> None:
    paper_id = add_paper(storage, title="Direct")
    connection = sqlite3.connect(storage.database_path)
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        connection.execute(
            "INSERT INTO paper_sources (paper_id, provider, metadata, retrieved_at)"
            " VALUES (?, 'arxiv', '{}', 'now')",
            (paper_id,),
        )
        connection.execute(
            "INSERT INTO paper_pdf_locations (paper_id, provider, position, url)"
            " VALUES (?, 'arxiv', 0, 'https://arxiv.example/1.pdf')",
            (paper_id,),
        )
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO paper_pdf_locations (paper_id, provider, position, url)"
                " VALUES (?, 'arxiv', -1, 'https://arxiv.example/negative.pdf')",
                (paper_id,),
            )
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO paper_pdf_locations (paper_id, provider, position, url)"
                " VALUES (?, 'arxiv', 1, NULL)",
                (paper_id,),
            )
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO paper_pdf_locations (paper_id, provider, position, url)"
                " VALUES (?, 'arxiv', 0, 'https://arxiv.example/duplicate.pdf')",
                (paper_id,),
            )
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO paper_pdf_locations (paper_id, provider, position, url)"
                " VALUES ('missing', 'arxiv', 0, 'https://arxiv.example/orphan.pdf')"
            )
        connection.execute(
            "DELETE FROM paper_sources WHERE paper_id = ? AND provider = 'arxiv'",
            (paper_id,),
        )
        remaining = connection.execute(
            "SELECT COUNT(*) FROM paper_pdf_locations WHERE paper_id = ?",
            (paper_id,),
        ).fetchone()[0]
    finally:
        connection.rollback()
        connection.close()
    assert remaining == 0
    assert storage.paper_sources(paper_id) == ()


def test_deleting_paper_cascades_sources_and_locations(storage: Storage) -> None:
    paper_id = add_paper(
        storage,
        title="Cascade",
        source=SourceSnapshot(
            "arxiv", {}, pdf_locations=["https://arxiv.example/1.pdf"]
        ),
    )
    with sqlite3.connect(storage.database_path) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("DELETE FROM papers WHERE paper_id = ?", (paper_id,))
        assert (
            connection.execute(
                "SELECT COUNT(*) FROM paper_sources WHERE paper_id = ?", (paper_id,)
            ).fetchone()[0]
            == 0
        )
        assert (
            connection.execute(
                "SELECT COUNT(*) FROM paper_pdf_locations WHERE paper_id = ?",
                (paper_id,),
            ).fetchone()[0]
            == 0
        )


def test_failed_location_insert_leaves_no_source_rows(storage: Storage) -> None:
    paper_id = add_paper(storage, title="Failed")
    with pytest.raises(sqlite3.IntegrityError):
        storage.retain_candidate(
            Candidate(
                paper_id=paper_id,
                source=SourceSnapshot(
                    "arxiv",
                    {"id": "2401.00001"},
                    pdf_locations=["https://arxiv.example/1.pdf", None],
                ),
            )
        )
    assert storage.get_paper(paper_id) is not None
    assert storage.paper_sources(paper_id) == ()
    connection = sqlite3.connect(storage.database_path)
    try:
        sources = connection.execute(
            "SELECT COUNT(*) FROM paper_sources WHERE paper_id = ?", (paper_id,)
        ).fetchone()[0]
        locations = connection.execute(
            "SELECT COUNT(*) FROM paper_pdf_locations WHERE paper_id = ?", (paper_id,)
        ).fetchone()[0]
    finally:
        connection.close()
    assert (sources, locations) == (0, 0)


def test_failed_location_fill_leaves_existing_source_unchanged(
    storage: Storage,
) -> None:
    paper_id = add_paper(
        storage,
        title="Failed fill",
        source=SourceSnapshot(
            "arxiv",
            {"id": "2401.00001", "version": "v1"},
            pdf_locations=[
                "https://arxiv.example/1v1.pdf",
                "https://mirror.example/2401.00001.pdf",
            ],
            url="https://arxiv.example/abs/2401.00001v1",
        ),
    )
    [before] = storage.paper_sources(paper_id)
    with pytest.raises(sqlite3.IntegrityError):
        storage.retain_candidate(
            Candidate(
                paper_id=paper_id,
                source=SourceSnapshot(
                    "openalex",
                    {"id": "W2", "version": "v2"},
                    pdf_locations=["https://openalex.example/1v2.pdf", None],
                    url="https://openalex.example/abs/W2",
                ),
            )
        )
    [after] = storage.paper_sources(paper_id)
    assert (
        after.snapshot.metadata
        == before.snapshot.metadata
        == {"id": "2401.00001", "version": "v1"}
    )
    assert (
        after.snapshot.url
        == before.snapshot.url
        == "https://arxiv.example/abs/2401.00001v1"
    )
    assert after.retrieved_at == before.retrieved_at
    assert (
        after.snapshot.pdf_locations
        == before.snapshot.pdf_locations
        == (
            "https://arxiv.example/1v1.pdf",
            "https://mirror.example/2401.00001.pdf",
        )
    )


def test_artefact_directory_sync_precedes_database_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    real_sync = artefacts._fsync_directory

    def record_sync(path: Path) -> None:
        events.append("fsync-directory")
        real_sync(path)

    monkeypatch.setattr(artefacts, "_fsync_directory", record_sync)

    class RecordingStorage(Storage):
        @contextmanager
        def _transaction(self) -> Iterator[None]:
            events.append("begin")
            with super()._transaction():
                yield
            events.append("commit")

    with RecordingStorage(tmp_path / "library") as storage:
        paper_id = add_paper(storage)
        storage.add_artefact_bytes(paper_id, b"%PDF-1.7 ordered", role=ArtefactRole.PDF)

    assert events[-3:] == ["fsync-directory", "begin", "commit"]


def test_directory_sync_failure_prevents_database_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_sync(path: Path) -> None:
        raise OSError("simulated directory sync failure")

    monkeypatch.setattr(artefacts, "_fsync_directory", fail_sync)
    data = b"%PDF-1.7 unsynced"
    with Storage(tmp_path / "library") as storage:
        paper_id = add_paper(storage, title="Unsynced")
        with pytest.raises(OSError, match="simulated"):
            storage.add_artefact_bytes(paper_id, data, role=ArtefactRole.PDF)
        assert storage.get_artefact(digest(data)) is None
        assert storage.paper_artefacts(paper_id) == ()
        assert [path.name for path in (storage.root / "artefacts").iterdir()] == [
            digest(data)
        ]


def test_media_type_can_upgrade_from_the_default(storage: Storage) -> None:
    data = b"%PDF-1.7 upgraded"
    first = add_paper(storage, title="First")
    second = add_paper(storage, title="Second")
    artefact_id = storage.add_artefact_bytes(
        first, data, role=ArtefactRole.SUPPLEMENTARY
    )
    artefact = storage.get_artefact(artefact_id)
    assert artefact is not None
    assert artefact.media_type == DEFAULT_MEDIA_TYPE
    storage.add_artefact_bytes(
        second, data, role=ArtefactRole.PDF, media_type="application/pdf"
    )
    artefact = storage.get_artefact(artefact_id)
    assert artefact is not None
    assert artefact.media_type == "application/pdf"
    [link] = storage.paper_artefacts(second)
    assert link.artefact.media_type == "application/pdf"


def test_default_media_type_does_not_downgrade(storage: Storage) -> None:
    data = b"%PDF-1.7 specific"
    first = add_paper(storage, title="First")
    second = add_paper(storage, title="Second")
    artefact_id = storage.add_artefact_bytes(
        first, data, role=ArtefactRole.PDF, media_type="application/pdf"
    )
    storage.add_artefact_bytes(second, data, role=ArtefactRole.SUPPLEMENTARY)
    artefact = storage.get_artefact(artefact_id)
    assert artefact is not None
    assert artefact.media_type == "application/pdf"


def test_conflicting_specific_media_types_are_rejected(storage: Storage) -> None:
    data = b"%PDF-1.7 conflicting"
    first = add_paper(storage, title="First")
    second = add_paper(storage, title="Second")
    artefact_id = storage.add_artefact_bytes(
        first, data, role=ArtefactRole.PDF, media_type="application/pdf"
    )
    with pytest.raises(LibraryError, match="already registered"):
        storage.add_artefact_bytes(
            second, data, role=ArtefactRole.PDF, media_type="text/plain"
        )
    artefact = storage.get_artefact(artefact_id)
    assert artefact is not None
    assert artefact.media_type == "application/pdf"
    assert storage.paper_artefacts(second) == ()
    storage.add_artefact_bytes(second, data, role=ArtefactRole.SUPPLEMENTARY)
    assert len(storage.paper_artefacts(second)) == 1


def test_repeated_artefact_link_keeps_first_provenance(storage: Storage) -> None:
    paper_id = add_paper(storage, title="Provenance")
    data = b"<html>reviews</html>"
    storage.add_artefact_bytes(
        paper_id,
        data,
        role=ArtefactRole.SUPPLEMENTARY,
        source="openreview",
        url="https://openreview.example/first",
    )
    storage.add_artefact_bytes(
        paper_id,
        data,
        role=ArtefactRole.SUPPLEMENTARY,
        source="snapshot",
        url="https://example/second",
    )
    [link] = storage.paper_artefacts(paper_id)
    assert (link.source, link.url) == (
        "openreview",
        "https://openreview.example/first",
    )


def test_paper_author_constraints_apply_to_direct_writes(storage: Storage) -> None:
    paper_id = add_paper(storage)
    connection = sqlite3.connect(storage.database_path)
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO paper_authors (paper_id, position, name)"
                " VALUES ('missing', 0, 'Ada Lovelace')"
            )
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO paper_authors (paper_id, position, name)"
                " VALUES (?, -1, 'Ada Lovelace')",
                (paper_id,),
            )
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO paper_authors (paper_id, position, name)"
                " VALUES (?, 0, NULL)",
                (paper_id,),
            )
        connection.execute(
            "INSERT INTO paper_authors (paper_id, position, name)"
            " VALUES (?, 0, 'Ada Lovelace')",
            (paper_id,),
        )
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO paper_authors (paper_id, position, name)"
                " VALUES (?, 0, 'Alan Turing')",
                (paper_id,),
            )
    finally:
        connection.rollback()
        connection.close()
    assert storage.get_paper(paper_id).authors == ()


def test_author_schema_indexes_names_and_drops_the_json_column(
    storage: Storage,
) -> None:
    connection = sqlite3.connect(storage.database_path)
    try:
        paper_columns = {
            row[1] for row in connection.execute("PRAGMA table_info('papers')")
        }
        indexes = {
            row[1]: row
            for row in connection.execute("PRAGMA index_list('paper_authors')")
        }
        indexed_columns = [
            row[2]
            for row in connection.execute("PRAGMA index_info('paper_authors_name')")
        ]
    finally:
        connection.close()
    assert "authors" not in paper_columns
    assert indexes["paper_authors_name"][2] == 0
    assert indexed_columns == ["name"]


def test_self_citation_is_rejected(storage: Storage) -> None:
    paper_id = add_paper(storage, title="Self")
    with pytest.raises(sqlite3.IntegrityError):
        storage.add_citation(paper_id, paper_id)
    connection = sqlite3.connect(storage.database_path)
    try:
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO citations (citing_paper_id, cited_paper_id,"
                " discovered_at) VALUES (?, ?, ?)",
                (paper_id, paper_id, "now"),
            )
    finally:
        connection.close()
    assert storage.citing_papers(paper_id) == ()
    assert storage.cited_papers(paper_id) == ()


def test_possible_duplicate_query_excludes_queued_and_distinct(
    storage: Storage,
) -> None:
    target = add_paper(
        storage,
        title="Caf\u00e9: Routing Networks",
        authors=["Ada Lovelace", "Grace Hopper"],
        published="2023",
    )
    exact_same = add_paper(storage, title="cafe routing networks")
    overlap_boundary = add_paper(storage, title="Cafe routing")
    below_threshold = add_paper(storage, title="Cafe routing models")
    one_shared = add_paper(storage, title="Routing only")
    distinct_match = add_paper(storage, title="Cafe routing networks")
    queued_unrelated = add_paper(storage, title="Unrelated pending")
    storage.record_distinct(target, distinct_match)
    storage.queue_comparisons(target, [duplicate_pair(target, queued_unrelated)])

    pairs = storage.find_possible_duplicates(target)
    assert [field.name for field in fields(PaperSummary)] == [
        "paper_id",
        "authors",
        "published",
    ]
    assert [field.name for field in fields(DuplicatePair)] == [
        "first",
        "second",
        "exact_title",
    ]
    target_summary = PaperSummary(
        paper_id=target,
        authors=("Ada Lovelace", "Grace Hopper"),
        published="2023",
    )
    assert pairs
    assert all(pair.first == target_summary for pair in pairs)
    assert all(pair.first is pairs[0].first for pair in pairs)
    candidates = {pair.second.paper_id: pair for pair in pairs}
    assert list(candidates) == [exact_same, overlap_boundary]
    assert below_threshold not in candidates
    assert one_shared not in candidates
    assert distinct_match not in candidates
    assert queued_unrelated not in candidates
    assert candidates[exact_same].exact_title is True
    assert candidates[overlap_boundary].exact_title is False
    assert pending_peers(storage, target) == (queued_unrelated,)
    assert storage.find_possible_duplicates("missing") == ()


def test_possible_duplicate_query_orders_peers_when_target_is_newer(
    storage: Storage,
) -> None:
    older_exact = add_paper(storage, title="Cafe routing")
    older_overlap = add_paper(storage, title="Cafe routing networks")
    target = add_paper(
        storage,
        title="Caf\u00e9 routing",
        authors=("Ada Lovelace",),
        published="2023",
    )
    newer_exact = add_paper(storage, title="Cafe routing")

    pairs = storage.find_possible_duplicates(target)
    assert [(pair.first.paper_id, pair.second.paper_id) for pair in pairs] == [
        (older_exact, target),
        (older_overlap, target),
        (target, newer_exact),
    ]
    assert pairs[0].second is pairs[1].second
    assert pairs[2].first is pairs[0].second
    assert (pairs[0].second.authors, pairs[0].second.published) == (
        ("Ada Lovelace",),
        "2023",
    )
    assert [pair.exact_title for pair in pairs] == [True, False, True]


def test_possible_duplicate_query_matches_one_word_and_repeated_exactly(
    storage: Storage,
) -> None:
    repeated = add_paper(storage, title="Routing Routing")
    repeated_peer = add_paper(storage, title="routing routing")
    add_paper(storage, title="routing")
    pairs = storage.find_possible_duplicates(repeated)
    assert [(pair.first.paper_id, pair.second.paper_id) for pair in pairs] == [
        (repeated, repeated_peer)
    ]
    assert pairs[0].exact_title

    one = add_paper(storage, title="Caf\u00e9")
    one_peer = add_paper(storage, title="cafe")
    pairs = storage.find_possible_duplicates(one)
    assert [(pair.first.paper_id, pair.second.paper_id) for pair in pairs] == [
        (one, one_peer)
    ]
    assert pairs[0].exact_title


def test_empty_titles_never_match_and_queued_pairs_are_excluded(
    storage: Storage,
) -> None:
    first = add_paper(storage, title="")
    add_paper(storage, title="   ")
    third = add_paper(storage, title=None)
    assert storage.find_possible_duplicates(first) == ()
    storage.queue_comparisons(first, [duplicate_pair(first, third)])
    assert storage.find_possible_duplicates(first) == ()


def test_pending_reconciliation_tracks_bibliographic_fills(
    storage: Storage,
) -> None:
    paper = add_paper(
        storage,
        title="Initial",
        abstract="Abstract",
        published="2020",
        authors=["Ada", "Grace"],
    )
    assert storage.pending_paper_ids() == (paper,)
    storage.queue_comparisons(paper, ())
    assert storage.pending_paper_ids() == ()
    assert storage.retain_candidate(
        Candidate(
            paper_id=paper,
            title="Initial",
            abstract="Abstract",
            published="2020",
            authors=["Ada", "Grace"],
        )
    ) == CandidateResolution(paper, ())
    storage.promote(paper, EnrichmentLevel.SCREENING_READY)
    storage.retain_candidate(
        Candidate(paper_id=paper, identifiers=[Identifier("doi", "10.1000/pending")])
    )
    assert storage.pending_paper_ids() == ()
    before = storage.get_paper(paper)
    for change in (
        {"title": "New title"},
        {"abstract": "New abstract"},
        {"published": "2021"},
        {"authors": ["Ada"]},
        {"authors": ["Grace", "Ada"]},
    ):
        assert storage.retain_candidate(Candidate(paper_id=paper, **change)) == (
            CandidateResolution(paper, ())
        )
        assert storage.get_paper(paper) == before
        assert storage.pending_paper_ids() == ()
    filled = add_paper(storage)
    storage.queue_comparisons(filled, ())
    for change in (
        {"title": "Filled title"},
        {"abstract": "Filled abstract"},
        {"published": "2021"},
        {"authors": ["Ada"]},
    ):
        storage.retain_candidate(Candidate(paper_id=filled, **change))
        assert storage.pending_paper_ids() == (filled,)
        storage.queue_comparisons(filled, ())


def test_new_sources_mark_reconciliation_and_keep_first_snapshot(
    storage: Storage,
) -> None:
    paper = add_paper(storage)
    storage.queue_comparisons(paper, [])
    storage.retain_candidate(
        Candidate(paper_id=paper, source=SourceSnapshot("arxiv", {"version": "v1"}))
    )
    assert storage.pending_paper_ids() == (paper,)
    storage.queue_comparisons(paper, [])
    storage.retain_candidate(
        Candidate(paper_id=paper, source=SourceSnapshot("arxiv", {"version": "v2"}))
    )
    assert storage.pending_paper_ids() == ()
    assert storage.paper_sources(paper)[0].snapshot.metadata == {"version": "v1"}
    storage.retain_candidate(
        Candidate(
            paper_id=paper,
            source=SourceSnapshot("arxiv", {"version": "v2", "id": "changed"}),
        )
    )
    assert storage.pending_paper_ids() == ()
    assert storage.paper_sources(paper)[0].snapshot.metadata == {"version": "v1"}
    storage.retain_candidate(
        Candidate(paper_id=paper, source=SourceSnapshot("openalex", {}))
    )
    assert storage.pending_paper_ids() == (paper,)


def test_source_version_evidence_invalidates_distinct_decisions(
    storage: Storage,
) -> None:
    def pair() -> tuple[str, str]:
        paper = add_paper(storage, title="Shared title")
        peer = add_paper(storage, title="Shared title")
        for paper_id in (paper, peer):
            storage.queue_comparisons(paper_id, ())
        assert storage.pending_paper_ids() == ()
        storage.record_distinct(paper, peer)
        return paper, peer

    paper, peer = pair()
    storage.retain_candidate(
        Candidate(
            paper_id=paper,
            source=SourceSnapshot(
                "arxiv",
                {"version": "v1", "id": "old"},
                url="u1",
                pdf_locations=["p1"],
            ),
        )
    )
    assert not are_distinct(storage, paper, peer)
    assert storage.pending_paper_ids() == (paper,)
    storage.queue_comparisons(paper, ())
    storage.record_distinct(paper, peer)
    storage.retain_candidate(
        Candidate(
            paper_id=paper,
            source=SourceSnapshot(
                "arxiv",
                {"version": "v2", "revision": "r2"},
                url="u2",
                pdf_locations=["p2"],
            ),
        )
    )
    assert are_distinct(storage, paper, peer)
    assert storage.pending_paper_ids() == ()
    [source] = storage.paper_sources(paper)
    assert (
        source.snapshot.metadata,
        source.snapshot.url,
        source.snapshot.pdf_locations,
    ) == ({"version": "v1", "id": "old"}, "u1", ("p1",))

    paper, peer = pair()
    storage.retain_candidate(
        Candidate(
            paper_id=paper,
            source=SourceSnapshot(
                "openalex", {"version": "  ", "revision": 3, "id": "no version"}
            ),
        )
    )
    assert are_distinct(storage, paper, peer)
    assert storage.pending_paper_ids() == (paper,)
    storage.queue_comparisons(paper, ())

    paper, peer = pair()
    storage.retain_candidate(
        Candidate(
            paper_id=paper, source=SourceSnapshot("openreview", {"revision": "r1"})
        )
    )
    assert not are_distinct(storage, paper, peer)
    assert storage.pending_paper_ids() == (paper,)
    storage.queue_comparisons(paper, ())

    paper, peer = pair()
    storage.retain_candidate(
        Candidate(paper_id=paper, source=SourceSnapshot("openalex", {"version": " "}))
    )
    assert are_distinct(storage, paper, peer)
    assert storage.pending_paper_ids() == (paper,)
    storage.queue_comparisons(paper, ())
    storage.record_distinct(paper, peer)
    storage.retain_candidate(
        Candidate(paper_id=paper, source=SourceSnapshot("arxiv", {"version": "v1"}))
    )
    assert not are_distinct(storage, paper, peer)
    assert storage.pending_paper_ids() == (paper,)


def test_failed_distinct_invalidation_rolls_back_source_and_mark(
    storage: Storage,
) -> None:
    paper = add_paper(storage, title="Shared title")
    peer = add_paper(storage, title="Shared title")
    for paper_id in (paper, peer):
        storage.queue_comparisons(paper_id, ())
    storage.retain_candidate(
        Candidate(paper_id=paper, source=SourceSnapshot("arxiv", {"version": "v1"}))
    )
    storage.queue_comparisons(paper, ())
    storage.record_distinct(paper, peer)
    before = list(storage._connection.iterdump())
    storage._connection.set_authorizer(
        lambda action, table, *_: (
            sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_DELETE and table == "paper_comparisons"
            else sqlite3.SQLITE_OK
        )
    )
    with pytest.raises(sqlite3.DatabaseError):
        storage.retain_candidate(
            Candidate(
                paper_id=paper, source=SourceSnapshot("openalex", {"version": "v2"})
            )
        )
    storage._connection.set_authorizer(None)
    assert list(storage._connection.iterdump()) == before
    assert are_distinct(storage, paper, peer)
    assert storage.pending_paper_ids() == ()
    [source] = storage.paper_sources(paper)
    assert source.snapshot.metadata == {"version": "v1"}


def test_retain_candidate_same_work_changes_invalidate_distinct(
    storage: Storage,
) -> None:
    paper = add_paper(
        storage,
        title="Shared title",
        identifiers=[Identifier("doi", "10.1000/paper")],
    )
    peer = add_paper(storage, title="Shared title")
    for paper_id in (paper, peer):
        storage.queue_comparisons(paper_id, ())
    storage.record_distinct(paper, peer)
    assert storage.retain_candidate(
        Candidate(identifiers=[Identifier("doi", "10.1000/paper")], abstract="   ")
    ) == CandidateResolution(paper, ())
    assert storage.pending_paper_ids() == ()
    assert are_distinct(storage, paper, peer)
    storage.retain_candidate(
        Candidate(
            identifiers=[Identifier("doi", "10.1000/paper")],
            abstract="Filled abstract",
        )
    )
    assert not are_distinct(storage, paper, peer)
    assert storage.pending_paper_ids() == (paper,)
    storage.queue_comparisons(paper, ())
    storage.record_distinct(paper, peer)
    storage.retain_candidate(
        Candidate(
            identifiers=[Identifier("doi", "10.1000/paper")],
            source=SourceSnapshot("arxiv", {"id": "2401"}),
        )
    )
    assert storage.pending_paper_ids() == (paper,)
    assert are_distinct(storage, paper, peer)
    storage.queue_comparisons(paper, ())
    storage.retain_candidate(
        Candidate(
            identifiers=[Identifier("doi", "10.1000/paper")],
            source=SourceSnapshot("openalex", {"version": "v1"}),
        )
    )
    assert not are_distinct(storage, paper, peer)
    assert storage.pending_paper_ids() == (paper,)


def test_unchanged_rediscovery_does_not_load_provider_metadata(
    storage: Storage,
) -> None:
    paper = add_paper(
        storage,
        title="Shared title",
        authors=["Ada Lovelace"],
        identifiers=[Identifier("doi", "10.1000/paper")],
        source=SourceSnapshot("arxiv", {"id": "2401", "version": "v1"}),
    )
    storage.queue_comparisons(paper, ())
    storage._connection.set_authorizer(
        lambda action, table, column, *_: (
            sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_READ
            and table == "paper_sources"
            and column == "metadata"
            else sqlite3.SQLITE_OK
        )
    )
    try:
        assert storage.retain_candidate(
            Candidate(
                identifiers=[Identifier("doi", "10.1000/paper")],
                title="Shared title",
                authors=["Ada Lovelace"],
                source=SourceSnapshot("arxiv", {"id": "2401", "version": "v1"}),
            )
        ) == CandidateResolution(paper, ())
    finally:
        storage._connection.set_authorizer(None)
    assert storage.pending_paper_ids() == ()


@pytest.mark.parametrize(
    "candidate_fields",
    [
        {"identifiers": [Identifier("doi", "10.1000/new")]},
        {"source": SourceSnapshot("arxiv", {"version": "v1"}, pdf_locations=["p1"])},
    ],
)
def test_retain_candidate_skips_metadata_and_author_reads_without_metadata(
    storage: Storage, candidate_fields: dict[str, object]
) -> None:
    paper = add_paper(
        storage,
        title="Existing",
        abstract="Existing abstract",
        authors=["Ada Lovelace"],
        published="2024",
    )
    storage.queue_comparisons(paper, ())
    storage._connection.set_authorizer(
        lambda action, table, column, *_: (
            sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_READ
            and (
                (table == "papers" and column in {"title", "abstract", "published"})
                or table == "paper_authors"
            )
            else sqlite3.SQLITE_OK
        )
    )
    try:
        assert storage.retain_candidate(
            Candidate(paper_id=paper, **candidate_fields)
        ) == CandidateResolution(paper, ())
    finally:
        storage._connection.set_authorizer(None)
    if "identifiers" in candidate_fields:
        assert storage.identifiers(paper) == (Identifier("doi", "10.1000/new"),)
        assert storage.pending_paper_ids() == ()
    else:
        [source] = storage.paper_sources(paper)
        assert source.snapshot == SourceSnapshot(
            "arxiv", {"version": "v1"}, pdf_locations=("p1",)
        )
        assert storage.pending_paper_ids() == (paper,)


def test_retain_candidate_skips_author_read_without_authors(
    storage: Storage,
) -> None:
    paper = add_paper(storage, authors=["Ada Lovelace"])
    storage.queue_comparisons(paper, ())
    storage._connection.set_authorizer(
        lambda action, table, *_: (
            sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_READ and table == "paper_authors"
            else sqlite3.SQLITE_OK
        )
    )
    try:
        assert storage.retain_candidate(
            Candidate(paper_id=paper, title="Filled title")
        ) == CandidateResolution(paper, ())
    finally:
        storage._connection.set_authorizer(None)
    retained = storage.get_paper(paper)
    assert retained is not None
    assert (retained.title, retained.authors) == ("Filled title", ("Ada Lovelace",))


def test_changed_input_removes_only_distinct_pairs_involving_paper(
    storage: Storage, tmp_path: Path
) -> None:
    path = tmp_path / "q0.md"
    path.write_text("# Question 0\n", encoding="utf-8")
    brief = load_question(path)
    storage.record_question(brief)
    question = brief.question_id
    paper = add_paper(storage, title="Shared title")
    peer = add_paper(storage, title="Shared title")
    unrelated = add_paper(storage, title="Shared title")
    pending_peer = add_paper(storage, title="Shared title")
    for paper_id in (paper, peer, unrelated, pending_peer):
        storage.queue_comparisons(paper_id, ())
    storage.record_screening(
        question, paper, True, model_id="flash", prompt_version="s1"
    )
    storage.record_assessment(
        question,
        paper,
        True,
        model_id="eval",
        prompt_version="a1",
        explanation="Retained.",
        pdf_filename="p.pdf",
    )
    storage.record_distinct(paper, peer)
    storage.record_distinct(unrelated, paper)
    storage.record_distinct(peer, unrelated)
    storage.queue_comparisons(paper, [duplicate_pair(paper, pending_peer)])
    assert storage.retain_candidate(
        Candidate(paper_id=paper, abstract="Changed abstract")
    ) == CandidateResolution(paper, ())
    assert not are_distinct(storage, paper, peer)
    assert not are_distinct(storage, unrelated, paper)
    assert are_distinct(storage, peer, unrelated)
    assert pending_peers(storage, paper) == (pending_peer,)
    assert storage.get_screening(question, paper) == ScreeningDecision(
        question, paper, True, "flash", "s1"
    )
    assert storage.get_assessment(question, paper) == AssessmentDecision(
        question, paper, True, "eval", "a1", "Retained.", "p.pdf"
    )


def test_retain_candidate_fills_gaps_and_sources_without_replacing(
    storage: Storage,
) -> None:
    paper = add_paper(
        storage,
        title="First",
        authors=["Ada"],
        identifiers=[Identifier("doi", "10.1000/first")],
        source=SourceSnapshot("openalex", {"owner": 1}, url="u1", pdf_locations=["p1"]),
    )
    storage.retain_candidate(
        Candidate(paper_id=paper, source=SourceSnapshot("openreview", {"f": 1}))
    )
    with closing(sqlite3.connect(storage.database_path)) as connection:
        connection.executemany(
            "UPDATE paper_sources SET retrieved_at = ? WHERE paper_id = ? AND provider = ?",
            [("t0", paper, "openalex"), ("t1", paper, "openreview")],
        )
        connection.commit()
    resolution = storage.retain_candidate(
        Candidate(
            identifiers=[Identifier("doi", "10.1000/first")],
            title="Second",
            abstract="Filled abstract",
            authors=["Grace Hopper"],
            published="2024",
            source=SourceSnapshot(
                "openalex", {"owner": 2}, url="u2", pdf_locations=["p1", "p2"]
            ),
        )
    )
    assert resolution == CandidateResolution(paper, ())
    retained = storage.get_paper(paper)
    assert retained == Paper(
        paper,
        "First",
        "Filled abstract",
        ("Ada",),
        "2024",
        EnrichmentLevel.DISCOVERY,
    )
    sources = {s.snapshot.provider: s for s in storage.paper_sources(paper)}
    assert sources["openalex"].snapshot.metadata == {"owner": 1}
    assert sources["openalex"].snapshot.url == "u1"
    assert sources["openalex"].snapshot.pdf_locations == ("p1",)
    assert sources["openalex"].retrieved_at == "t0"
    storage.retain_candidate(
        Candidate(
            identifiers=[Identifier("doi", "10.1000/first")],
            source=SourceSnapshot(
                "openreview", {"f": 2}, url="u-openreview", pdf_locations=["p3"]
            ),
        )
    )
    storage.retain_candidate(
        Candidate(
            identifiers=[Identifier("doi", "10.1000/first")],
            source=SourceSnapshot(
                "arxiv", {"id": 2}, url="u-arxiv", pdf_locations=["p4", "p5"]
            ),
        )
    )
    sources = {s.snapshot.provider: s for s in storage.paper_sources(paper)}
    assert sources["openreview"].snapshot.metadata == {"f": 1}
    assert sources["openreview"].snapshot.url is None
    assert sources["openreview"].snapshot.pdf_locations == ()
    assert sources["openreview"].retrieved_at == "t1"
    assert sources["arxiv"].snapshot.metadata == {"id": 2}
    assert sources["arxiv"].snapshot.url == "u-arxiv"
    assert sources["arxiv"].snapshot.pdf_locations == ("p4", "p5")
    before = list(storage._connection.iterdump())
    assert storage.retain_candidate(
        Candidate(
            identifiers=[Identifier("doi", "10.1000/first")],
            title="First",
            abstract="Filled abstract",
            authors=["Ada"],
            published="2024",
            source=SourceSnapshot(
                "openalex", {"owner": 2}, url="u2", pdf_locations=["p2", "p1"]
            ),
        )
    ) == CandidateResolution(paper, ())
    assert list(storage._connection.iterdump()) == before
    created = storage.retain_candidate(
        Candidate(
            identifiers=[Identifier("doi", "10.1000/new")],
            title="New paper",
            authors=["New Author"],
            source=SourceSnapshot("openalex", {"owner": 3}),
        )
    )
    assert created.absorbed == ()
    assert storage.find_paper_id(Identifier("doi", "10.1000/new")) == created.paper_id


def test_failed_identifier_insert_rolls_back_new_paper(storage: Storage) -> None:
    with closing(sqlite3.connect(storage.database_path)) as connection:
        connection.execute("""
            CREATE TRIGGER fail_new_identifier BEFORE INSERT ON external_identifiers
            WHEN NEW.namespace = 'openalex'
            BEGIN SELECT RAISE(ABORT, 'insert failed'); END
        """)
        connection.commit()
    before = list(storage._connection.iterdump())
    with pytest.raises(sqlite3.IntegrityError, match="insert failed"):
        storage.retain_candidate(
            Candidate(
                identifiers=[Identifier("openalex", "W123")],
                title="New paper",
                authors=["Ada Lovelace"],
                source=SourceSnapshot(
                    "arxiv", {"id": "2401"}, url="u1", pdf_locations=["p1"]
                ),
            )
        )
    assert list(storage._connection.iterdump()) == before


def test_queue_comparisons_is_idempotent_and_keeps_distinct(
    storage: Storage,
) -> None:
    target, peer, distinct_peer = (add_paper(storage) for _ in range(3))
    for paper_id in (target, peer, distinct_peer):
        storage.queue_comparisons(paper_id, ())
    storage.record_distinct(target, distinct_peer)
    storage.queue_comparisons(
        target,
        [
            duplicate_pair(target, peer),
            duplicate_pair(target, peer),
            duplicate_pair(target, distinct_peer),
        ],
    )
    assert pending_peers(storage, target) == (peer,)
    assert pending_peers(storage, peer) == (target,)
    assert are_distinct(storage, target, distinct_peer)
    assert pending_peers(storage, distinct_peer) == ()
    assert storage.pending_paper_ids() == ()
    with closing(sqlite3.connect(storage.database_path)) as connection:
        assert connection.execute(
            "SELECT first_id, second_id, status FROM paper_comparisons ORDER BY status"
        ).fetchall() == [
            (*sorted((target, distinct_peer)), "distinct"),
            (*sorted((target, peer)), "pending"),
        ]


def test_queue_comparisons_self_pair_rolls_back_and_keeps_mark(
    storage: Storage,
) -> None:
    target, peer = add_paper(storage), add_paper(storage)
    assert storage.pending_paper_ids() == (target, peer)
    with pytest.raises(sqlite3.IntegrityError):
        storage.queue_comparisons(
            target,
            [duplicate_pair(target, peer), duplicate_pair(target, target)],
        )
    assert pending_peers(storage, target) == ()
    assert pending_peers(storage, peer) == ()
    assert storage.pending_paper_ids() == (target, peer)


def test_peek_pending_comparison_orders_fifo_and_oldest_first(
    storage: Storage,
) -> None:
    oldest = add_paper(
        storage, title="Oldest title", authors=["Ada Lovelace"], published="2020"
    )
    middle = add_paper(storage, title="Middle title")
    newest = add_paper(
        storage, title="Newest title", authors=["Grace Hopper"], published="2021"
    )
    storage.queue_comparisons(newest, [duplicate_pair(newest, oldest)])
    storage.queue_comparisons(middle, [duplicate_pair(middle, newest)])
    assert storage.peek_pending_comparison() == (oldest, newest)
    assert storage.peek_pending_comparison() == (oldest, newest)
    storage.record_distinct(oldest, newest)
    assert storage.peek_pending_comparison() == (middle, newest)
    storage.record_distinct(middle, newest)
    assert storage.peek_pending_comparison() is None


def test_pending_comparison_queue_uses_partial_index(storage: Storage) -> None:
    with closing(sqlite3.connect(storage.database_path)) as connection:
        indexes = {
            row[1]: row
            for row in connection.execute("PRAGMA index_list('paper_comparisons')")
        }
        pending_columns = [
            row[2]
            for row in connection.execute(
                "PRAGMA index_info('paper_comparisons_pending')"
            )
        ]
        plan = [
            row[3]
            for row in connection.execute(
                f"EXPLAIN QUERY PLAN {_PEEK_PENDING_COMPARISON_QUERY}"
            )
        ]
    assert indexes["paper_comparisons_pending"][4] == 1
    assert pending_columns == ["status"]
    assert any("paper_comparisons_pending" in step for step in plan)


def title_index(storage: Storage, paper_id: str) -> tuple[str, int, list[str]]:
    with closing(sqlite3.connect(storage.database_path)) as connection:
        row = connection.execute(
            "SELECT title_tokens, title_word_count FROM papers WHERE paper_id = ?",
            (paper_id,),
        ).fetchone()
        assert row is not None
        words = [
            item[0]
            for item in connection.execute(
                "SELECT word FROM paper_title_words WHERE paper_id = ? ORDER BY word",
                (paper_id,),
            )
        ]
    return row[0], row[1], words


def test_title_index_schema_has_partial_and_word_indexes(storage: Storage) -> None:
    with closing(sqlite3.connect(storage.database_path)) as connection:
        paper_indexes = {
            row[1]: row for row in connection.execute("PRAGMA index_list('papers')")
        }
        word_indexes = {
            row[1]: row
            for row in connection.execute("PRAGMA index_list('paper_title_words')")
        }
        indexed_columns = [
            row[2]
            for row in connection.execute("PRAGMA index_info('paper_title_words_word')")
        ]
        foreign_keys = [
            (row[2], row[3], row[6])
            for row in connection.execute(
                "PRAGMA foreign_key_list('paper_title_words')"
            )
        ]
    assert paper_indexes["papers_pending"][4] == 1
    assert paper_indexes["papers_title_tokens"][4] == 1
    assert word_indexes["paper_title_words_word"][4] == 0
    assert indexed_columns == ["word", "paper_id"]
    assert foreign_keys == [("papers", "paper_id", "CASCADE")]


def test_title_index_tracks_insert_fill_and_empty_titles(storage: Storage) -> None:
    paper = add_paper(storage)
    assert title_index(storage, paper) == ("", 0, [])
    storage.retain_candidate(
        Candidate(paper_id=paper, title="Caf\u00e9: Routing Networks!")
    )
    assert title_index(storage, paper) == (
        "cafe routing networks",
        3,
        ["cafe", "networks", "routing"],
    )
    storage.retain_candidate(Candidate(paper_id=paper, title="Routing Routing"))
    assert title_index(storage, paper) == (
        "cafe routing networks",
        3,
        ["cafe", "networks", "routing"],
    )
    empty = add_paper(storage, title="")
    assert title_index(storage, empty) == ("", 0, [])
    blank = add_paper(storage, title="   ")
    assert title_index(storage, blank) == ("", 0, [])
    other = add_paper(storage, title="Insert Caf\u00e9")
    assert title_index(storage, other) == ("insert cafe", 2, ["cafe", "insert"])
    with closing(sqlite3.connect(storage.database_path)) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("DELETE FROM papers WHERE paper_id = ?", (other,))
        connection.commit()
    with closing(sqlite3.connect(storage.database_path)) as connection:
        assert (
            connection.execute(
                "SELECT COUNT(*) FROM paper_title_words WHERE paper_id = ?", (other,)
            ).fetchone()[0]
            == 0
        )


def test_merge_title_index_acquires_and_discards_absorbed_words(
    storage: Storage,
) -> None:
    first = add_paper(storage)
    second = add_paper(storage, title="Acquired Caf\u00e9")
    assert storage.merge_papers(first, second) == first
    assert title_index(storage, first) == ("acquired cafe", 2, ["acquired", "cafe"])
    with closing(sqlite3.connect(storage.database_path)) as connection:
        assert (
            connection.execute(
                "SELECT COUNT(*) FROM paper_title_words WHERE paper_id = ?", (second,)
            ).fetchone()[0]
            == 0
        )
    kept = add_paper(storage, title="Kept Title")
    absorbed = add_paper(storage, title="Discarded Words")
    assert storage.merge_papers(kept, absorbed) == kept
    assert title_index(storage, kept) == ("kept title", 2, ["kept", "title"])
    with closing(sqlite3.connect(storage.database_path)) as connection:
        assert (
            connection.execute(
                "SELECT COUNT(*) FROM paper_title_words WHERE paper_id = ?",
                (absorbed,),
            ).fetchone()[0]
            == 0
        )


def test_title_index_fill_and_merge_roll_back_on_failure(storage: Storage) -> None:
    paper = add_paper(storage, authors=["Ada"])
    storage.queue_comparisons(paper, ())
    with closing(sqlite3.connect(storage.database_path)) as connection:
        connection.execute("""
            CREATE TRIGGER fail_title_word BEFORE INSERT ON paper_title_words
            WHEN NEW.word = 'changed'
            BEGIN SELECT RAISE(ABORT, 'word insert failed'); END
        """)
        connection.commit()
    before = list(storage._connection.iterdump())
    with pytest.raises(sqlite3.IntegrityError, match="word insert failed"):
        storage.retain_candidate(Candidate(paper_id=paper, title="Changed"))
    assert list(storage._connection.iterdump()) == before
    assert title_index(storage, paper) == ("", 0, [])
    assert storage.get_paper(paper) == Paper(
        paper,
        None,
        None,
        ("Ada",),
        None,
        EnrichmentLevel.DISCOVERY,
    )
    first = add_paper(storage)
    second = add_paper(storage, title="Acquired")
    before_merge = list(storage._connection.iterdump())
    storage._connection.set_authorizer(
        lambda action, table, *_: (
            sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_DELETE and table == "papers"
            else sqlite3.SQLITE_OK
        )
    )
    with pytest.raises(sqlite3.DatabaseError):
        storage.merge_papers(first, second)
    storage._connection.set_authorizer(None)
    assert list(storage._connection.iterdump()) == before_merge
    assert title_index(storage, first) == ("", 0, [])
    assert title_index(storage, second) == ("acquired", 1, ["acquired"])
