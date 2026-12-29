import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from storage_helpers import add_paper, are_distinct, paper_ids, pending_peers

from researcher.question import load_question
from researcher.storage import (
    ArtefactRole,
    AssessmentDecision,
    Candidate,
    CandidateResolution,
    DecisionCounts,
    EnrichmentLevel,
    Identifier,
    LibraryError,
    Paper,
    ScreeningDecision,
    SourceSnapshot,
    Storage,
)

PDF = ArtefactRole.PDF
TEXT = ArtefactRole.EXTRACTED_TEXT
SUPP = ArtefactRole.SUPPLEMENTARY


@contextmanager
def connect(storage: Storage) -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(storage.database_path)
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
        connection.commit()
    finally:
        connection.close()


def dump(storage: Storage) -> list[str]:
    with connect(storage) as connection:
        return list(connection.iterdump())


def record_briefs(storage: Storage, directory: Path, count: int) -> list[str]:
    ids = []
    for index in range(count):
        path = directory / f"q{index}.md"
        path.write_text(f"# Question {index}\n", encoding="utf-8")
        question = load_question(path)
        storage.record_question(question)
        ids.append(question.question_id)
    return ids


def screen(
    storage: Storage, qid: str, pid: str, passed: bool, model: str, prompt: str
) -> None:
    storage.record_screening(qid, pid, passed, model_id=model, prompt_version=prompt)


def assess(
    storage: Storage,
    qid: str,
    pid: str,
    surface: bool,
    model: str,
    prompt: str,
    explanation: str | None = None,
    filename: str | None = None,
) -> None:
    storage.record_assessment(
        qid,
        pid,
        surface,
        model_id=model,
        prompt_version=prompt,
        explanation=explanation,
        pdf_filename=filename,
    )


def assert_merged_away(storage: Storage, paper_id: str) -> None:
    assert not any(
        (
            storage.get_paper(paper_id),
            storage.identifiers(paper_id),
            storage.paper_sources(paper_id),
            storage.paper_artefacts(paper_id),
            storage.citing_papers(paper_id),
            storage.cited_papers(paper_id),
        )
    )
    assert storage.decision_counts(paper_id) == DecisionCounts(0, 0, 0, 0)
    with connect(storage) as connection:
        assert not connection.execute(
            "SELECT 1 FROM papers WHERE paper_id = ?", (paper_id,)
        ).fetchone()
        assert not connection.execute(
            "SELECT 1 FROM paper_comparisons WHERE first_id = ? OR second_id = ?",
            (paper_id, paper_id),
        ).fetchone()
        assert not connection.execute("PRAGMA foreign_key_check").fetchall()


def record_pending(storage: Storage, first_id: str, second_id: str) -> None:
    first, second = sorted((first_id, second_id))
    with connect(storage) as connection:
        connection.execute(
            "INSERT INTO paper_comparisons (first_id, second_id, status)"
            " VALUES (?, ?, 'pending')",
            (first, second),
        )


def test_merge_requeues_only_when_bibliographic_fields_change(
    storage: Storage,
) -> None:
    first = add_paper(storage, title="First")
    second = add_paper(storage, title="Second")
    third = add_paper(storage, title="Third")
    fourth = add_paper(storage, title="Fourth", published="2024")
    for paper_id in (first, second, third, fourth):
        storage.queue_comparisons(paper_id, ())
    assert storage.pending_paper_ids() == ()
    assert storage.merge_papers(first, second) == first
    assert storage.pending_paper_ids() == ()
    assert storage.merge_papers(first, first) == first
    assert storage.pending_paper_ids() == ()
    assert storage.merge_papers(first, third) == first
    assert storage.pending_paper_ids() == ()
    assert storage.merge_papers(first, fourth) == first
    assert storage.pending_paper_ids() == (first,)


def test_papers_order_noops_missing_and_merge_keeps_requested_first(
    storage: Storage,
) -> None:
    oldest = add_paper(storage, title="Old", authors=["Grace Hopper", "Ada Lovelace"])
    middle = add_paper(storage, title="Middle")
    newest = add_paper(storage, title="New", authors=["New Author"])
    assert paper_ids(storage) == [oldest, middle, newest]
    for paper_id, expected_authors in (
        (oldest, ("Grace Hopper", "Ada Lovelace")),
        (middle, ()),
        (newest, ("New Author",)),
    ):
        paper = storage.get_paper(paper_id)
        assert paper is not None and paper.authors == expected_authors
    storage.promote(oldest, EnrichmentLevel.ASSESSMENT_READY)
    storage.promote(newest, EnrichmentLevel.READING_READY)
    storage.retain_candidate(
        Candidate(paper_id=oldest, identifiers=[Identifier("doi", "10.1000/old")])
    )
    storage.retain_candidate(
        Candidate(paper_id=newest, identifiers=[Identifier("arxiv", "2401.00001")])
    )
    before = dump(storage)
    assert storage.merge_papers(newest, newest) == newest
    assert storage.retain_candidate(Candidate(paper_id=newest)) == CandidateResolution(
        newest, ()
    )
    assert dump(storage) == before
    assert storage.merge_papers(newest, oldest) == newest
    retained = storage.get_paper(newest)
    assert retained is not None
    assert (retained.title, retained.authors, retained.enrichment_level) == (
        "New",
        ("New Author",),
        EnrichmentLevel.READING_READY,
    )
    assert storage.identifiers(newest) == (
        Identifier("arxiv", "2401.00001"),
        Identifier("doi", "10.1000/old"),
    )
    assert paper_ids(storage) == [middle, newest]
    for paper_id, expected_authors in (
        (middle, ()),
        (newest, ("New Author",)),
    ):
        paper = storage.get_paper(paper_id)
        assert paper is not None and paper.authors == expected_authors
    assert_merged_away(storage, oldest)
    before = dump(storage)
    for first_id, second_id in (
        ("missing", newest),
        (newest, "missing"),
        ("missing", "missing"),
    ):
        with pytest.raises(LibraryError, match="paper not found: missing"):
            storage.merge_papers(first_id, second_id)
    with pytest.raises(LibraryError, match="paper not found: missing"):
        storage.retain_candidate(
            Candidate(paper_id="missing", identifiers=[Identifier("doi", "10.1000/x")])
        )
    assert dump(storage) == before


def test_merge_keeps_first_conflicting_metadata_and_sources(storage: Storage) -> None:
    first = add_paper(
        storage,
        title="First title",
        abstract="First abstract",
        authors=["Ada Lovelace", "Alan Turing"],
        published="",
    )
    second = add_paper(
        storage,
        title="Second title",
        abstract="Second abstract",
        authors=["Grace Hopper"],
        published="2024-06-01",
    )
    storage.promote(first, EnrichmentLevel.SCREENING_READY)
    storage.promote(second, EnrichmentLevel.READING_READY)
    storage.retain_candidate(
        Candidate(paper_id=first, identifiers=[Identifier("arxiv", "2401.00001")])
    )
    storage.retain_candidate(
        Candidate(paper_id=second, identifiers=[Identifier("doi", "10.1000/second")])
    )
    storage.retain_candidate(
        Candidate(paper_id=second, identifiers=[Identifier("openreview", "forum-1")])
    )
    storage.retain_candidate(
        Candidate(
            paper_id=first,
            source=SourceSnapshot(
                "openalex", {"owner": 1}, pdf_locations=["p1"], url="u1"
            ),
        )
    )
    storage.retain_candidate(
        Candidate(
            paper_id=second,
            source=SourceSnapshot(
                "openalex", {"owner": 2}, pdf_locations=["p2"], url="u2"
            ),
        )
    )
    storage.retain_candidate(
        Candidate(
            paper_id=second,
            source=SourceSnapshot(
                "arxiv", {"v": 2}, pdf_locations=["p3", "p4"], url="u3"
            ),
        )
    )
    storage.retain_candidate(
        Candidate(
            paper_id=second, source=SourceSnapshot("openreview", {"f": 1}, url="u4")
        )
    )
    with connect(storage) as connection:
        connection.executemany(
            "UPDATE paper_sources SET retrieved_at = ? WHERE paper_id = ? AND provider = ?",
            [
                ("t1", first, "openalex"),
                ("t2", second, "openalex"),
                ("t3", second, "arxiv"),
                ("t4", second, "openreview"),
            ],
        )
    assert storage.merge_papers(first, second) == first
    assert storage.get_paper(first) == Paper(
        first,
        "First title",
        "First abstract",
        ("Ada Lovelace", "Alan Turing"),
        "2024-06-01",
        EnrichmentLevel.READING_READY,
    )
    assert storage.identifiers(first) == (
        Identifier("arxiv", "2401.00001"),
        Identifier("doi", "10.1000/second"),
        Identifier("openreview", "forum-1"),
    )
    assert [
        (
            s.snapshot.provider,
            s.snapshot.metadata,
            s.snapshot.pdf_locations,
            s.snapshot.url,
            s.retrieved_at,
        )
        for s in storage.paper_sources(first)
    ] == [
        ("arxiv", {"v": 2}, ("p3", "p4"), "u3", "t3"),
        ("openalex", {"owner": 1}, ("p1",), "u1", "t1"),
        ("openreview", {"f": 1}, (), "u4", "t4"),
    ]
    assert_merged_away(storage, second)


def test_merge_redirects_citations_and_discards_new_self_edges(
    storage: Storage,
) -> None:
    first, second, both_in, new_in, both_out, new_out, other = (
        add_paper(storage) for _ in range(7)
    )
    citations = [
        (both_in, first, "f-in", "1"),
        (both_in, second, "s-in", "2"),
        (new_in, second, "n-in", "3"),
        (first, both_out, "f-out", "4"),
        (second, both_out, "s-out", "5"),
        (second, new_out, "n-out", "6"),
        (first, second, "self1", "7"),
        (second, first, "self2", "8"),
        (other, new_in, "keep", "9"),
    ]
    for citing, cited, source, url in citations:
        storage.add_citation(citing, cited, source=source, url=url)
    with connect(storage) as connection:
        connection.executemany(
            "UPDATE citations SET discovered_at = ?"
            " WHERE citing_paper_id = ? AND cited_paper_id = ?",
            [(f"t{i}", c, d) for i, (c, d, *_rest) in enumerate(citations, 1)],
        )
    assert storage.merge_papers(first, second) == first
    assert storage.citing_papers(first) == tuple(sorted([both_in, new_in]))
    assert storage.cited_papers(first) == tuple(sorted([both_out, new_out]))
    with connect(storage) as connection:
        rows = {
            tuple(row[:2]): tuple(row[2:])
            for row in connection.execute(
                "SELECT citing_paper_id, cited_paper_id, source, url, discovered_at"
                " FROM citations"
            )
        }
    assert rows == {
        (both_in, first): ("f-in", "1", "t1"),
        (new_in, first): ("n-in", "3", "t3"),
        (first, both_out): ("f-out", "4", "t4"),
        (first, new_out): ("n-out", "6", "t6"),
        (other, new_in): ("keep", "9", "t9"),
    }
    assert_merged_away(storage, second)


def test_merge_preserves_artefacts_and_never_deletes_blob_files(
    storage: Storage,
) -> None:
    first, second = add_paper(storage), add_paper(storage)
    add = storage.add_artefact_bytes
    first_pdf = add(first, b"pdf1", role=PDF, source="first", url="u1")
    second_pdf = add(second, b"pdf2", role=PDF, source="second", url="u2")
    text = add(second, b"text", role=TEXT, source="second", url="u3")
    first_sup = add(first, b"sup1", role=SUPP, source="first", url="u4")
    second_sup = add(second, b"sup2", role=SUPP, source="second", url="u5")
    shared_first = add(first, b"shared", role=SUPP, source="sf", url="u6")
    shared_second = add(second, b"shared", role=SUPP, source="ss", url="u7")
    assert shared_first == shared_second
    with connect(storage) as connection:
        connection.executemany(
            "UPDATE paper_artefacts SET created_at = ? WHERE paper_id = ? AND artefact_id = ? AND role = ?",
            [
                ("t8", second, text, "extracted_text"),
                ("t9", second, second_sup, "supplementary"),
                ("t10", first, shared_first, "supplementary"),
                ("t11", second, shared_second, "supplementary"),
            ],
        )
        before = connection.execute(
            "SELECT * FROM artefacts ORDER BY artefact_id"
        ).fetchall()
    blob_ids = (first_pdf, second_pdf, text, first_sup, second_sup, shared_first)
    blobs = {i: storage.get_artefact(i).path.read_bytes() for i in blob_ids}
    files = sorted(p.name for p in (storage.root / "artefacts").iterdir())
    assert storage.merge_papers(first, second) == first
    links = {
        (x.artefact.artefact_id, x.role): x for x in storage.paper_artefacts(first)
    }
    assert {key: (link.source, link.url) for key, link in links.items()} == {
        (first_pdf, PDF): ("first", "u1"),
        (text, TEXT): ("second", "u3"),
        (first_sup, SUPP): ("first", "u4"),
        (second_sup, SUPP): ("second", "u5"),
        (shared_first, SUPP): ("sf", "u6"),
    }
    with connect(storage) as connection:
        created = dict(
            connection.execute(
                "SELECT artefact_id || ':' || role, created_at FROM paper_artefacts WHERE paper_id = ?",
                (first,),
            )
        )
        assert (
            connection.execute(
                "SELECT * FROM artefacts ORDER BY artefact_id"
            ).fetchall()
            == before
        )
    assert (
        created[f"{text}:extracted_text"],
        created[f"{second_sup}:supplementary"],
        created[f"{shared_first}:supplementary"],
    ) == ("t8", "t9", "t10")
    assert sorted(p.name for p in (storage.root / "artefacts").iterdir()) == files
    assert {i: storage.get_artefact(i).path.read_bytes() for i in blob_ids} == blobs
    assert storage.get_artefact(second_pdf) is not None
    assert_merged_away(storage, second)


def test_merge_preserves_decisions_first_wins_per_stage(
    storage: Storage, tmp_path: Path
) -> None:
    q1, q2, q3 = record_briefs(storage, tmp_path, 3)
    first, second = add_paper(storage), add_paper(storage)
    screen(storage, q1, first, True, "f1", "s1")
    assess(storage, q1, first, True, "f1", "a1", "First.", "f.pdf")
    screen(storage, q2, first, False, "f2", "s2")
    screen(storage, q1, second, False, "g1", "s3")
    assess(storage, q1, second, False, "g1", "a2")
    screen(storage, q2, second, True, "g2", "s4")
    assess(storage, q2, second, True, "g2", "a3", "Second.", "s.pdf")
    screen(storage, q3, second, False, "g3", "s5")
    assess(storage, q3, second, False, "g3", "a4")
    assert storage.merge_papers(first, second) == first
    assert storage.get_screening(q1, first) == ScreeningDecision(
        q1, first, True, "f1", "s1"
    )
    assert storage.get_assessment(q1, first) == AssessmentDecision(
        q1, first, True, "f1", "a1", "First.", "f.pdf"
    )
    assert storage.get_screening(q2, first) == ScreeningDecision(
        q2, first, False, "f2", "s2"
    )
    assert storage.get_assessment(q2, first) == AssessmentDecision(
        q2, first, True, "g2", "a3", "Second.", "s.pdf"
    )
    assert storage.get_screening(q3, first) == ScreeningDecision(
        q3, first, False, "g3", "s5"
    )
    assert storage.get_assessment(q3, first) == AssessmentDecision(
        q3, first, False, "g3", "a4", None, None
    )
    assert storage.decision_counts(first) == DecisionCounts(3, 1, 3, 2)
    assert storage.get_screening(q1, second) is None
    assert storage.get_assessment(q2, second) is None
    assert_merged_away(storage, second)


def test_merge_rolls_back_all_changes_when_deletion_fails(tmp_path: Path) -> None:
    with Storage(tmp_path / "library") as storage:
        question = record_briefs(storage, tmp_path, 1)[0]
        first, other = add_paper(storage), add_paper(storage, title="Other")
        second = add_paper(
            storage,
            title="Second",
            abstract="Abstract",
            authors=["Second Author"],
            published="2024",
        )
        storage.promote(second, EnrichmentLevel.READING_READY)
        storage.retain_candidate(
            Candidate(
                paper_id=second,
                identifiers=[Identifier("arxiv", "2401.00001")],
                source=SourceSnapshot(
                    "arxiv", {"id": "2401"}, pdf_locations=["p1"], url="u1"
                ),
            )
        )
        screen(storage, question, second, True, "flash", "s1")
        assess(storage, question, second, True, "eval", "a1", "Retained.")
        storage.add_artefact_bytes(second, b"sup", role=SUPP, source="openreview")
        storage.add_citation(other, second, source="in", url="u2")
        storage.add_citation(second, other, source="out", url="u3")
        peer = add_paper(storage, title="Peer")
        storage.record_distinct(first, peer)
        before = dump(storage)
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
        assert dump(storage) == before
        assert storage.merge_papers(first, second) == first
        assert (retained := storage.get_paper(first)) is not None
        assert (
            retained.title,
            retained.abstract,
            retained.published,
            retained.authors,
            retained.enrichment_level,
        ) == (
            "Second",
            "Abstract",
            "2024",
            ("Second Author",),
            EnrichmentLevel.READING_READY,
        )
        assert storage.identifiers(first) == (Identifier("arxiv", "2401.00001"),)
        assert storage.paper_sources(first)[0].snapshot.pdf_locations == ("p1",)
        assert len(storage.paper_artefacts(first)) == 1
        assert (storage.citing_papers(first), storage.cited_papers(first)) == (
            (other,),
            (other,),
        )
        assert not are_distinct(storage, first, peer)
        assert_merged_away(storage, second)


def test_retain_candidate_merges_distinct_owners_oldest_first(
    storage: Storage,
) -> None:
    oldest = add_paper(
        storage,
        title="Oldest",
        identifiers=[Identifier("doi", "10.1000/old")],
        source=SourceSnapshot("openalex", {"owner": 1}),
    )
    candidate = add_paper(
        storage,
        title="Candidate",
        authors=["Candidate Author"],
        source=SourceSnapshot("arxiv", {"owner": 2}, pdf_locations=["p1"]),
    )
    newest = add_paper(
        storage,
        title="Newest",
        identifiers=[Identifier("arxiv", "2401.00001")],
        source=SourceSnapshot("openreview", {"owner": 3}),
    )
    unrelated_a = add_paper(storage, title="Unrelated A")
    unrelated_b = add_paper(storage, title="Unrelated B")
    storage.record_distinct(candidate, newest)
    storage.record_distinct(unrelated_a, unrelated_b)
    ids = (
        Identifier("doi", "10.1000/old"),
        Identifier("arxiv", "2401.00001"),
        Identifier("openreview", "forum-1"),
        Identifier("doi", "10.1000/old"),
    )
    assert storage.retain_candidate(Candidate(paper_id=candidate, identifiers=ids)) == (
        CandidateResolution(oldest, (candidate, newest))
    )
    assert storage.identifiers(oldest) == (
        Identifier("arxiv", "2401.00001"),
        Identifier("doi", "10.1000/old"),
        Identifier("openreview", "forum-1"),
    )
    paper = storage.get_paper(oldest)
    assert paper is not None and (paper.title, paper.authors) == (
        "Oldest",
        ("Candidate Author",),
    )
    sources = {s.snapshot.provider: s for s in storage.paper_sources(oldest)}
    assert set(sources) == {"openalex", "arxiv", "openreview"}
    assert sources["arxiv"].snapshot.pdf_locations == ("p1",)
    assert are_distinct(storage, unrelated_a, unrelated_b)
    assert_merged_away(storage, candidate)
    assert_merged_away(storage, newest)
    before = dump(storage)
    assert storage.retain_candidate(Candidate(paper_id=oldest, identifiers=ids)) == (
        CandidateResolution(oldest, ())
    )
    assert dump(storage) == before


def test_retain_candidate_overrides_distinct_transferred_from_non_survivors(
    storage: Storage,
) -> None:
    oldest = add_paper(storage)
    middle = add_paper(storage)
    newest = add_paper(storage)
    storage.retain_candidate(
        Candidate(paper_id=oldest, identifiers=[Identifier("doi", "10.1000/old")])
    )
    storage.retain_candidate(
        Candidate(paper_id=newest, identifiers=[Identifier("arxiv", "2401.00001")])
    )
    storage.record_distinct(middle, newest)
    assert storage.retain_candidate(
        Candidate(
            paper_id=middle,
            identifiers=[
                Identifier("doi", "10.1000/old"),
                Identifier("arxiv", "2401.00001"),
            ],
        )
    ) == CandidateResolution(oldest, (middle, newest))
    assert paper_ids(storage) == [oldest]
    assert storage.identifiers(oldest) == (
        Identifier("arxiv", "2401.00001"),
        Identifier("doi", "10.1000/old"),
    )
    with connect(storage) as connection:
        assert connection.execute("SELECT * FROM paper_comparisons").fetchall() == []


def test_failed_identifier_insert_rolls_back_all_owner_merges(storage: Storage) -> None:
    first, second, incoming = (add_paper(storage) for _ in range(3))
    storage.retain_candidate(
        Candidate(paper_id=first, identifiers=[Identifier("doi", "10.1000/one")])
    )
    storage.retain_candidate(
        Candidate(paper_id=second, identifiers=[Identifier("arxiv", "2401.00002")])
    )
    storage.record_distinct(first, second)
    with connect(storage) as connection:
        connection.execute("""
            CREATE TRIGGER fail_new_identifier BEFORE INSERT ON external_identifiers
            WHEN NEW.namespace = 'openalex'
            BEGIN SELECT RAISE(ABORT, 'insert failed'); END
        """)
    before = dump(storage)
    identifiers = [
        Identifier("doi", "10.1000/one"),
        Identifier("arxiv", "2401.00002"),
        Identifier("openalex", "W123"),
    ]
    with pytest.raises(sqlite3.IntegrityError, match="insert failed"):
        storage.retain_candidate(Candidate(paper_id=incoming, identifiers=identifiers))
    assert dump(storage) == before
    assert are_distinct(storage, first, second)


def test_distinct_pairs_resist_merges_and_transfer_on_merge(storage: Storage) -> None:
    blocked_a, blocked_b = add_paper(storage), add_paper(storage)
    assert not (
        are_distinct(storage, blocked_a, blocked_b)
        or are_distinct(storage, blocked_a, blocked_a)
    )
    storage.record_distinct(blocked_b, blocked_a)
    assert are_distinct(storage, blocked_a, blocked_b)
    assert are_distinct(storage, blocked_b, blocked_a)
    before = dump(storage)
    storage.record_distinct(blocked_a, blocked_b)
    assert dump(storage) == before
    for first_id, second_id in ((blocked_a, blocked_b), (blocked_b, blocked_a)):
        with pytest.raises(LibraryError) as excinfo:
            storage.merge_papers(first_id, second_id)
        assert str(excinfo.value) == (
            f"papers recorded distinct: {first_id}, {second_id}"
        )
        assert dump(storage) == before
    with connect(storage) as connection:
        row = connection.execute(
            "SELECT first_id, second_id FROM paper_comparisons"
        ).fetchone()
        assert row is not None and row[0] < row[1]
        assert [
            i[2]
            for i in connection.execute("PRAGMA index_info('paper_comparisons_second')")
        ] == ["second_id"]
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO paper_comparisons (first_id, second_id, status)"
                " VALUES (?, ?, 'distinct')",
                (row[1], row[0]),
            )
    first, second, shared, unique, unrelated = (add_paper(storage) for _ in range(5))
    storage.record_distinct(first, shared)
    storage.record_distinct(second, shared)
    storage.record_distinct(second, unique)
    storage.record_distinct(shared, unrelated)
    assert storage.merge_papers(first, second) == first
    assert are_distinct(storage, first, shared) and are_distinct(storage, shared, first)
    assert are_distinct(storage, first, unique) and are_distinct(storage, unique, first)
    assert are_distinct(storage, shared, unrelated)
    assert not (
        are_distinct(storage, second, shared) or are_distinct(storage, second, unique)
    )
    with connect(storage) as connection:
        assert (
            connection.execute(
                "SELECT COUNT(*) FROM paper_comparisons"
                " WHERE first_id = ? OR second_id = ?",
                (second, second),
            ).fetchone()[0]
            == 0
        )
        assert (
            connection.execute("SELECT COUNT(*) FROM paper_comparisons").fetchone()[0]
            == 4
        )
        connection.execute("DELETE FROM papers WHERE paper_id = ?", (unrelated,))
    assert not are_distinct(storage, shared, unrelated)
    assert_merged_away(storage, second)


def test_merge_invalidates_distinct_on_side_whose_evidence_differs(
    storage: Storage,
) -> None:
    first = add_paper(storage, title="Shared title")
    second = add_paper(storage, title="Shared title", abstract="Second abstract")
    first_peer = add_paper(storage, title="First peer")
    second_peer = add_paper(storage, title="Second peer")
    for paper_id in (first, second, first_peer, second_peer):
        storage.queue_comparisons(paper_id, ())
    storage.record_distinct(first, first_peer)
    storage.record_distinct(second, second_peer)
    assert storage.merge_papers(first, second) == first
    assert not are_distinct(storage, first, first_peer)
    assert are_distinct(storage, first, second_peer)
    assert storage.pending_paper_ids() == (first,)
    storage.queue_comparisons(first, ())

    first = add_paper(storage, title="Shared title", abstract="First abstract")
    second = add_paper(storage, title="Shared title")
    first_peer = add_paper(storage, title="First peer")
    second_peer = add_paper(storage, title="Second peer")
    for paper_id in (first, second, first_peer, second_peer):
        storage.queue_comparisons(paper_id, ())
    storage.record_distinct(first, first_peer)
    storage.record_distinct(second, second_peer)
    assert storage.merge_papers(first, second) == first
    assert are_distinct(storage, first, first_peer)
    assert not are_distinct(storage, first, second_peer)
    assert storage.pending_paper_ids() == (first,)


def test_merge_version_evidence_retains_only_matching_side(
    storage: Storage,
) -> None:
    first = add_paper(storage, title="Shared title")
    second = add_paper(storage, title="Shared title")
    first_peer = add_paper(storage, title="First peer")
    second_peer = add_paper(storage, title="Second peer")
    storage.retain_candidate(
        Candidate(paper_id=first, source=SourceSnapshot("arxiv", {"version": "v1"}))
    )
    storage.retain_candidate(
        Candidate(paper_id=second, source=SourceSnapshot("arxiv", {"version": "v2"}))
    )
    for paper_id in (first, second, first_peer, second_peer):
        storage.queue_comparisons(paper_id, ())
    storage.record_distinct(first, first_peer)
    storage.record_distinct(second, second_peer)
    assert storage.merge_papers(first, second) == first
    assert are_distinct(storage, first, first_peer)
    assert not are_distinct(storage, first, second_peer)
    assert storage.pending_paper_ids() == (first,)
    storage.queue_comparisons(first, ())

    first = add_paper(storage, title="Shared title")
    second = add_paper(storage, title="Shared title")
    first_peer = add_paper(storage, title="First peer")
    second_peer = add_paper(storage, title="Second peer")
    storage.retain_candidate(
        Candidate(paper_id=first, source=SourceSnapshot("arxiv", {"version": "v1"}))
    )
    storage.retain_candidate(
        Candidate(paper_id=second, source=SourceSnapshot("openalex", {"version": "v1"}))
    )
    for paper_id in (first, second, first_peer, second_peer):
        storage.queue_comparisons(paper_id, ())
    storage.record_distinct(first, first_peer)
    storage.record_distinct(second, second_peer)
    assert storage.merge_papers(first, second) == first
    assert not are_distinct(storage, first, first_peer)
    assert not are_distinct(storage, first, second_peer)
    assert storage.pending_paper_ids() == (first,)
    storage.queue_comparisons(first, ())

    first = add_paper(storage, title="Shared title")
    second = add_paper(storage, title="Shared title")
    first_peer = add_paper(storage, title="First peer")
    second_peer = add_paper(storage, title="Second peer")
    storage.retain_candidate(
        Candidate(paper_id=first, source=SourceSnapshot("arxiv", {"version": "v1"}))
    )
    storage.retain_candidate(
        Candidate(paper_id=second, source=SourceSnapshot("arxiv", {"version": "v1"}))
    )
    for paper_id in (first, second, first_peer, second_peer):
        storage.queue_comparisons(paper_id, ())
    storage.record_distinct(first, first_peer)
    storage.record_distinct(second, second_peer)
    assert storage.merge_papers(first, second) == first
    assert are_distinct(storage, first, first_peer)
    assert are_distinct(storage, first, second_peer)
    assert storage.pending_paper_ids() == ()


def test_merge_drops_stale_distinct_before_transferring_pending(
    storage: Storage,
) -> None:
    first = add_paper(storage, title="Shared title")
    second = add_paper(storage, title="Different title")
    third = add_paper(storage, title="Third")
    for paper_id in (first, second, third):
        storage.queue_comparisons(paper_id, ())
    record_pending(storage, first, third)
    storage.record_distinct(second, third)
    assert storage.merge_papers(first, second) == first
    assert not are_distinct(storage, first, third)
    assert pending_peers(storage, first) == (third,)

    first = add_paper(storage)
    second = add_paper(storage, title="Shared title")
    third = add_paper(storage, title="Third")
    for paper_id in (first, second, third):
        storage.queue_comparisons(paper_id, ())
    storage.record_distinct(first, third)
    record_pending(storage, second, third)
    assert storage.merge_papers(first, second) == first
    assert not are_distinct(storage, first, third)
    assert pending_peers(storage, first) == (third,)

    first = add_paper(storage)
    second = add_paper(storage, title="Shared title")
    third = add_paper(storage, title="Third")
    for paper_id in (first, second, third):
        storage.queue_comparisons(paper_id, ())
    record_pending(storage, first, third)
    storage.record_distinct(second, third)
    assert storage.merge_papers(first, second) == first
    assert are_distinct(storage, first, third)
    assert pending_peers(storage, first) == ()


def test_merge_redirects_pending_comparisons_with_distinct_precedence(
    storage: Storage,
) -> None:
    first, second, shared, redirected, distinct_target, existing_distinct = (
        add_paper(storage) for _ in range(6)
    )
    record_pending(storage, first, second)
    record_pending(storage, first, shared)
    record_pending(storage, second, redirected)
    record_pending(storage, first, distinct_target)
    storage.record_distinct(second, distinct_target)
    storage.record_distinct(first, existing_distinct)
    record_pending(storage, second, existing_distinct)
    assert storage.merge_papers(first, second) == first
    assert are_distinct(storage, first, distinct_target)
    assert are_distinct(storage, first, existing_distinct)
    assert set(pending_peers(storage, first)) == {shared, redirected}
    assert pending_peers(storage, distinct_target) == ()
    assert pending_peers(storage, existing_distinct) == ()
    assert_merged_away(storage, second)


def test_retain_candidate_requeues_only_when_merge_needs_check(
    storage: Storage,
) -> None:
    survivor = add_paper(storage, title="Kept")
    clean_absorbed = add_paper(storage, title="Discarded clean")
    for paper_id in (survivor, clean_absorbed):
        storage.queue_comparisons(paper_id, ())
    storage.retain_candidate(
        Candidate(paper_id=survivor, identifiers=[Identifier("doi", "10.1000/kept")])
    )
    storage.retain_candidate(
        Candidate(
            paper_id=clean_absorbed, identifiers=[Identifier("doi", "10.1000/clean")]
        )
    )
    assert storage.retain_candidate(
        Candidate(
            identifiers=[
                Identifier("doi", "10.1000/kept"),
                Identifier("doi", "10.1000/clean"),
            ]
        )
    ) == CandidateResolution(survivor, (clean_absorbed,))
    assert storage.pending_paper_ids() == ()
    dirty_absorbed = add_paper(storage, title="Discarded dirty")
    storage.retain_candidate(
        Candidate(
            paper_id=dirty_absorbed, identifiers=[Identifier("doi", "10.1000/dirty")]
        )
    )
    assert storage.retain_candidate(
        Candidate(
            identifiers=[
                Identifier("doi", "10.1000/kept"),
                Identifier("doi", "10.1000/dirty"),
            ]
        )
    ) == CandidateResolution(survivor, (dirty_absorbed,))
    assert storage.pending_paper_ids() == (survivor,)


def test_merge_retains_distinct_over_inherited_pending_collision(
    storage: Storage,
) -> None:
    older = add_paper(storage, title="Shared title")
    middle = add_paper(storage, title="Shared title")
    third = add_paper(storage, title="Other title")
    for paper_id in (older, middle, third):
        storage.queue_comparisons(paper_id, ())
    storage.record_distinct(middle, third)
    record_pending(storage, older, third)
    assert storage.merge_papers(older, middle) == older
    assert are_distinct(storage, older, third)
    assert pending_peers(storage, older) == ()
    assert storage.pending_paper_ids() == ()
