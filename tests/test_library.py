import asyncio
import sqlite3
from collections.abc import Callable, Sequence
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest
from storage_helpers import (
    add_paper,
    are_distinct,
    duplicate_pair,
    paper_count,
    paper_ids,
    pending_peers,
)

from researcher.library import Library
from researcher.storage import (
    Candidate,
    DuplicatePair,
    EnrichmentLevel,
    Identifier,
    LibraryError,
    SourceSnapshot,
    Storage,
)


class FakeTasks:
    """Record same_work calls and return queued outcomes or raise queued errors."""

    def __init__(
        self,
        *outcomes: bool | BaseException,
        on_call: Callable[[str, str], None] | None = None,
    ) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[tuple[str, str]] = []
        self.on_call = on_call

    async def same_work(self, first_id: str, second_id: str) -> bool:
        self.calls.append((first_id, second_id))
        if self.on_call is not None:
            self.on_call(first_id, second_id)
        if not self.outcomes:
            raise AssertionError("unexpected same_work call")
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class FailingTasks:
    async def same_work(self, first_id: str, second_id: str) -> bool:
        raise AssertionError("model must not be called")


class CountingStorage(Storage):
    """Count fresh shortlist queries over durable storage."""

    def __init__(self, root: Path | None = None) -> None:
        super().__init__(root)
        self.duplicate_queries = 0

    def find_possible_duplicates(self, paper_id: str) -> tuple[DuplicatePair, ...]:
        self.duplicate_queries += 1
        return super().find_possible_duplicates(paper_id)


def ingest(
    storage: Storage,
    records: Sequence[Candidate],
    tasks: FakeTasks | None = None,
) -> tuple[str, ...]:
    return Library(storage, FakeTasks() if tasks is None else tasks).ingest(records)


def reconcile(storage: Storage, tasks: FakeTasks) -> dict[str, str]:
    return asyncio.run(Library(storage, tasks).reconcile())


def add_clean_paper(storage: Storage, **fields: object) -> str:
    paper_id = add_paper(storage, **fields)
    storage.queue_comparisons(paper_id, ())
    return paper_id


def retained(paper_id: str, *identifiers: Identifier) -> Candidate:
    return Candidate(paper_id=paper_id, identifiers=identifiers)


def test_ingest_never_calls_the_model(storage: Storage) -> None:
    library = Library(storage, FailingTasks())
    [paper_id] = library.ingest(
        [Candidate(title="Shared title", authors=("Ada Lovelace",))]
    )
    assert storage.get_paper(paper_id) is not None


def test_ingest_empty_sequence_returns_empty_tuple(storage: Storage) -> None:
    tasks = FakeTasks()
    assert ingest(storage, [], tasks) == ()
    assert paper_count(storage) == 0
    assert storage.pending_paper_ids() == ()
    assert tasks.calls == []


def test_ingest_returns_results_in_input_order(storage: Storage) -> None:
    first = add_paper(storage, title="First")
    storage.retain_candidate(
        Candidate(paper_id=first, identifiers=[Identifier("doi", "10.1000/first")])
    )
    second = add_paper(storage, title="Second")
    storage.retain_candidate(
        Candidate(paper_id=second, identifiers=[Identifier("doi", "10.1000/second")])
    )
    tasks = FakeTasks()
    result = ingest(
        storage,
        [
            Candidate(identifiers=[Identifier("doi", "10.1000/second")]),
            Candidate(identifiers=[Identifier("doi", "10.1000/first")]),
            Candidate(identifiers=[Identifier("doi", "10.1000/second")]),
        ],
        tasks,
    )
    assert result == (second, first, second)
    assert tasks.calls == []


def test_ingest_accepts_repeated_candidates(storage: Storage) -> None:
    candidate = Candidate(
        identifiers=[Identifier("doi", "10.1000/repeated")], title="Repeated"
    )
    tasks = FakeTasks()
    first, second = ingest(storage, [candidate, candidate], tasks)
    assert first == second
    assert paper_count(storage) == 1
    assert tasks.calls == []


def test_ingest_validates_all_identifiers_before_retaining(storage: Storage) -> None:
    with pytest.raises(ValueError, match="unrecognised DOI"):
        ingest(
            storage,
            [
                Candidate(
                    identifiers=[Identifier("doi", "10.1000/valid")],
                    title="Valid first",
                ),
                Candidate(identifiers=[Identifier("doi", "not-a-doi")]),
            ],
        )
    assert paper_count(storage) == 0


def test_ingest_merges_previously_distinct_doi_and_openalex_owners(
    storage: Storage,
) -> None:
    by_doi = add_paper(storage, title="DOI record")
    by_openalex = add_paper(storage, title="OpenAlex record")
    unrelated_a = add_paper(storage, title="Unrelated A")
    unrelated_b = add_paper(storage, title="Unrelated B")
    storage.retain_candidate(
        Candidate(paper_id=by_doi, identifiers=[Identifier("doi", "10.1000/shared")])
    )
    storage.retain_candidate(
        Candidate(paper_id=by_openalex, identifiers=[Identifier("openalex", "W42")])
    )
    storage.record_distinct(by_doi, by_openalex)
    storage.record_distinct(unrelated_a, unrelated_b)
    tasks = FakeTasks()
    result = ingest(
        storage,
        [
            Candidate(
                identifiers=[
                    Identifier("doi", "10.1000/shared"),
                    Identifier("openalex", "https://openalex.org/W42"),
                ],
                title="Incoming title",
            ),
            Candidate(identifiers=[Identifier("openalex", "W42")]),
            Candidate(identifiers=[Identifier("DOI", "doi:10.1000/SHARED")]),
        ],
        tasks,
    )
    assert result == (by_doi, by_doi, by_doi)
    assert tasks.calls == []
    assert paper_ids(storage) == [
        by_doi,
        unrelated_a,
        unrelated_b,
    ]
    assert set(storage.identifiers(by_doi)) == {
        Identifier("doi", "10.1000/shared"),
        Identifier("openalex", "W42"),
    }
    assert storage.get_paper(by_openalex) is None
    paper = storage.get_paper(by_doi)
    assert paper is not None and paper.title == "DOI record"
    assert are_distinct(storage, unrelated_a, unrelated_b)


def test_ingest_resolves_transitive_redirects(storage: Storage) -> None:
    oldest = add_paper(storage, title="Oldest")
    middle = add_paper(storage, title="Middle")
    storage.retain_candidate(
        Candidate(paper_id=oldest, identifiers=[Identifier("doi", "10.1000/oldest")])
    )
    storage.retain_candidate(
        Candidate(paper_id=middle, identifiers=[Identifier("doi", "10.1000/middle")])
    )
    tasks = FakeTasks()
    result = ingest(
        storage,
        [
            Candidate(identifiers=[Identifier("doi", "10.1000/new")], title="New"),
            Candidate(
                identifiers=[
                    Identifier("doi", "10.1000/new"),
                    Identifier("doi", "10.1000/middle"),
                ]
            ),
            Candidate(
                identifiers=[
                    Identifier("doi", "10.1000/middle"),
                    Identifier("doi", "10.1000/oldest"),
                ]
            ),
        ],
        tasks,
    )
    assert result == (oldest, oldest, oldest)
    assert tasks.calls == []
    assert paper_ids(storage) == [oldest]
    assert set(storage.identifiers(oldest)) == {
        Identifier("doi", "10.1000/oldest"),
        Identifier("doi", "10.1000/middle"),
        Identifier("doi", "10.1000/new"),
    }


def test_ingest_propagates_unrelated_library_errors(storage: Storage) -> None:
    tasks = FakeTasks()
    with pytest.raises(LibraryError, match="paper not found: missing"):
        ingest(
            storage,
            [
                Candidate(
                    identifiers=[Identifier("doi", "10.1000/valid")],
                    title="Valid first",
                ),
                retained("missing"),
            ],
            tasks,
        )
    assert paper_count(storage) == 1
    assert tasks.calls == []


def test_exact_matches_consolidate_before_reconciliation(storage: Storage) -> None:
    existing = add_clean_paper(storage, title="Existing title")
    storage.retain_candidate(
        Candidate(paper_id=existing, identifiers=[Identifier("doi", "10.1000/target")])
    )

    def check_exact_done(first_id: str, second_id: str) -> None:
        assert first_id == existing
        inserted = storage.get_paper(second_id)
        assert inserted is not None and inserted.title == "Existing title"
        paper = storage.get_paper(existing)
        assert paper is not None and paper.abstract == "Other abstract"
        assert Identifier("openalex", "W42") in storage.identifiers(existing)
        assert paper_ids(storage) == [existing, second_id]

    tasks = FakeTasks(True, on_call=check_exact_done)
    result = ingest(
        storage,
        [
            Candidate(title="Existing title"),
            Candidate(
                identifiers=[
                    Identifier("DOI", "doi:10.1000/TARGET"),
                    Identifier("openalex", "W42"),
                ],
                title="Other title",
            ),
            Candidate(
                identifiers=[Identifier("doi", "10.1000/target")],
                abstract="Other abstract",
            ),
        ],
        FakeTasks(),
    )
    inserted = result[0]
    assert inserted != existing
    assert result[1:] == (existing, existing)
    assert len(tasks.calls) == 0
    redirects = reconcile(storage, tasks)
    assert redirects == {inserted: existing}
    assert len(tasks.calls) == 1 and tasks.calls[0][0] == existing
    assert storage.get_paper(inserted) is None


def test_exact_hit_reuses_owner_without_inserting(storage: Storage) -> None:
    existing = add_paper(storage, title="Retained")
    storage.retain_candidate(
        Candidate(paper_id=existing, identifiers=[Identifier("doi", "10.1000/known")])
    )
    with closing(sqlite3.connect(storage.database_path)) as connection:
        connection.execute(
            "CREATE TRIGGER refuse_new_paper BEFORE INSERT ON papers "
            "BEGIN SELECT RAISE(ABORT, 'unexpected paper insert'); END"
        )
        connection.commit()
    tasks = FakeTasks()
    result = ingest(
        storage,
        [
            Candidate(
                identifiers=[Identifier("DOI", "https://doi.org/10.1000/KNOWN")],
                title="Incoming title",
                authors=("Grace Hopper",),
                abstract="Incoming abstract",
                published="2024",
                source=SourceSnapshot(
                    "openalex", {"id": "W1"}, url="u1", pdf_locations=("p1",)
                ),
            )
        ],
        tasks,
    )
    assert result == (existing,)
    assert tasks.calls == []
    assert paper_ids(storage) == [existing]
    paper = storage.get_paper(existing)
    assert paper is not None
    assert (paper.title, paper.abstract, paper.authors, paper.published) == (
        "Retained",
        "Incoming abstract",
        ("Grace Hopper",),
        "2024",
    )
    [source] = storage.paper_sources(existing)
    assert (
        source.snapshot.provider,
        source.snapshot.metadata,
        source.snapshot.url,
        source.snapshot.pdf_locations,
    ) == ("openalex", {"id": "W1"}, "u1", ("p1",))


def test_ingest_adds_new_provider_snapshots_without_replacing_existing(
    storage: Storage,
) -> None:
    existing = add_paper(
        storage,
        title="Sourced",
        identifiers=[Identifier("doi", "10.1000/sourced")],
        source=SourceSnapshot(
            "openalex", {"version": "v1"}, url="u1", pdf_locations=("p1",)
        ),
    )
    tasks = FakeTasks()
    assert reconcile(storage, tasks) == {}
    assert storage.pending_paper_ids() == ()
    result = ingest(
        storage,
        [
            Candidate(
                identifiers=[Identifier("doi", "10.1000/sourced")],
                source=SourceSnapshot(
                    "openalex", {"version": "v2"}, url="u2", pdf_locations=("p2",)
                ),
            )
        ],
        tasks,
    )
    assert result == (existing,)
    assert storage.pending_paper_ids() == ()
    [source] = storage.paper_sources(existing)
    assert (
        source.snapshot.metadata,
        source.snapshot.url,
        source.snapshot.pdf_locations,
    ) == (
        {"version": "v1"},
        "u1",
        ("p1",),
    )
    result = ingest(
        storage,
        [
            Candidate(
                identifiers=[Identifier("doi", "10.1000/sourced")],
                source=SourceSnapshot(
                    "arxiv", {"version": "v3"}, url="u3", pdf_locations=("p4", "p5")
                ),
            )
        ],
        tasks,
    )
    assert result == (existing,)
    sources = {
        source.snapshot.provider: source for source in storage.paper_sources(existing)
    }
    assert (
        sources["openalex"].snapshot.metadata,
        sources["openalex"].snapshot.pdf_locations,
    ) == (
        {"version": "v1"},
        ("p1",),
    )
    assert (sources["arxiv"].snapshot.metadata, sources["arxiv"].snapshot.url) == (
        {"version": "v3"},
        "u3",
    )
    assert sources["arxiv"].snapshot.pdf_locations == ("p4", "p5")
    assert storage.pending_paper_ids() == (existing,)
    assert tasks.calls == []


def test_external_hit_does_not_requeue_or_scan_clean_library(
    storage: Storage,
) -> None:
    owner = add_clean_paper(storage, title="Shared title")
    storage.retain_candidate(
        Candidate(paper_id=owner, identifiers=[Identifier("doi", "10.1000/hit")])
    )
    duplicate = add_clean_paper(storage, title="Shared title")
    tasks = FakeTasks()
    result = ingest(
        storage,
        [
            Candidate(
                identifiers=[Identifier("doi", "10.1000/hit")],
                title="Shared title",
            )
        ],
        tasks,
    )
    assert result == (owner,)
    assert tasks.calls == []
    assert storage.pending_paper_ids() == ()
    assert reconcile(storage, tasks) == {}
    assert tasks.calls == []
    assert storage.get_paper(duplicate) is not None
    assert not are_distinct(storage, owner, duplicate)


def test_within_batch_chains_and_identifier_aliases(storage: Storage) -> None:
    first = add_paper(storage)
    second = add_paper(storage)
    third = add_paper(storage)
    tasks = FakeTasks()
    result = ingest(
        storage,
        [
            retained(first, Identifier("DOI", "10.1000/Shared")),
            retained(
                second,
                Identifier("doi", "doi:10.1000/shared"),
                Identifier("arXiv", "2301.12345v2"),
            ),
            retained(third, Identifier("arxiv", "2301.12345")),
        ],
        tasks,
    )
    assert result == (first, first, first)
    assert tasks.calls == []
    assert paper_ids(storage) == [first]
    assert set(storage.identifiers(first)) == {
        Identifier("doi", "10.1000/shared"),
        Identifier("arxiv", "2301.12345"),
        Identifier("arxiv", "2301.12345v2"),
        Identifier("doi", "10.48550/arxiv.2301.12345"),
    }
    assert storage.get_paper(second) is None and storage.get_paper(third) is None


def test_new_discoveries_share_batch_identity(storage: Storage) -> None:
    tasks = FakeTasks()
    result = ingest(
        storage,
        [
            Candidate(
                identifiers=[Identifier("DOI", "10.1000/Shared")],
                title="Batch paper",
            ),
            Candidate(
                identifiers=[
                    Identifier("doi", "doi:10.1000/shared"),
                    Identifier("arXiv", "2301.12345v2"),
                ],
                abstract="Filled later",
            ),
            Candidate(identifiers=[Identifier("arxiv", "2301.12345")]),
        ],
        tasks,
    )
    survivor = result[0]
    assert result == (survivor, survivor, survivor)
    assert tasks.calls == []
    assert paper_ids(storage) == [survivor]
    paper = storage.get_paper(survivor)
    assert paper is not None and (paper.title, paper.abstract) == (
        "Batch paper",
        "Filled later",
    )
    assert set(storage.identifiers(survivor)) == {
        Identifier("doi", "10.1000/shared"),
        Identifier("arxiv", "2301.12345"),
        Identifier("arxiv", "2301.12345v2"),
        Identifier("doi", "10.48550/arxiv.2301.12345"),
    }


def test_absorbed_candidate_still_binds_its_identifiers(storage: Storage) -> None:
    first = add_paper(storage)
    second = add_paper(storage)
    storage.retain_candidate(
        Candidate(paper_id=second, identifiers=[Identifier("doi", "10.1000/owned")])
    )
    tasks = FakeTasks()
    result = ingest(
        storage,
        [
            retained(first, Identifier("doi", "10.1000/OWNED")),
            retained(second, Identifier("arxiv", "2301.00001")),
        ],
        tasks,
    )
    assert result == (first, first)
    assert tasks.calls == []
    assert set(storage.identifiers(first)) == {
        Identifier("doi", "10.1000/owned"),
        Identifier("arxiv", "2301.00001"),
        Identifier("doi", "10.48550/arxiv.2301.00001"),
    }
    assert storage.get_paper(second) is None


def test_multi_owner_bridge_redirects_later_inputs(storage: Storage) -> None:
    first = add_paper(storage)
    second = add_paper(storage)
    storage.retain_candidate(
        Candidate(paper_id=first, identifiers=[Identifier("doi", "10.1000/first")])
    )
    storage.retain_candidate(
        Candidate(paper_id=second, identifiers=[Identifier("doi", "10.1000/second")])
    )
    tasks = FakeTasks()
    result = ingest(
        storage,
        [
            Candidate(
                identifiers=[
                    Identifier("doi", "10.1000/first"),
                    Identifier("doi", "10.1000/second"),
                ]
            ),
            retained(second),
        ],
        tasks,
    )
    assert result == (first, first)
    assert tasks.calls == []
    assert set(storage.identifiers(first)) == {
        Identifier("doi", "10.1000/first"),
        Identifier("doi", "10.1000/second"),
    }
    assert storage.get_paper(second) is None
    assert paper_ids(storage) == [first]


def test_batch_correlation_resolves_after_later_merge(storage: Storage) -> None:
    older = add_paper(storage, title="Older")
    storage.retain_candidate(
        Candidate(paper_id=older, identifiers=[Identifier("doi", "10.1000/older")])
    )
    tasks = FakeTasks()
    result = ingest(
        storage,
        [
            Candidate(
                identifiers=[Identifier("doi", "10.1000/first")],
                title="First discovery",
            ),
            Candidate(
                identifiers=[
                    Identifier("doi", "10.1000/first"),
                    Identifier("doi", "10.1000/older"),
                ],
                title="Bridge discovery",
            ),
            Candidate(identifiers=[Identifier("doi", "10.1000/older")]),
        ],
        tasks,
    )
    assert result == (older, older, older)
    assert tasks.calls == []
    assert paper_ids(storage) == [older]
    paper = storage.get_paper(older)
    assert paper is not None and paper.title == "Older"
    assert set(storage.identifiers(older)) == {
        Identifier("doi", "10.1000/first"),
        Identifier("doi", "10.1000/older"),
    }


def test_ingest_matches_identifier_owner_without_touching_unrelated_paper(
    storage: Storage,
) -> None:
    unrelated = add_paper(storage, title="Unrelated")
    owner = add_paper(storage, title="Owner")
    storage.retain_candidate(
        Candidate(paper_id=owner, identifiers=[Identifier("doi", "10.1000/owner")])
    )
    tasks = FakeTasks()
    result = ingest(
        storage,
        [Candidate(identifiers=[Identifier("doi", "10.1000/owner")])],
        tasks,
    )
    assert result == (owner,)
    assert tasks.calls == []
    assert storage.get_paper(unrelated) is not None
    assert storage.get_paper(owner) is not None


def test_library_matching_title_uses_model_and_keeps_earliest(
    storage: Storage,
) -> None:
    existing = add_clean_paper(storage, title="Matching title")
    candidate = add_paper(storage, title="matching-title")
    tasks = FakeTasks(True)
    redirects = reconcile(storage, tasks)
    assert redirects == {candidate: existing}
    assert tasks.calls == [(existing, candidate)]
    assert storage.get_paper(candidate) is None


def test_missing_identifiers_insert_and_model_uses_retained_data(
    storage: Storage,
) -> None:
    existing = add_clean_paper(storage, title="Shared title")
    source = SourceSnapshot(
        "arxiv",
        {"id": "2401.00001"},
        url="https://arxiv.org/abs/2401.00001",
        pdf_locations=("https://arxiv.org/pdf/2401.00001",),
    )

    def check_retained(first_id: str, second_id: str) -> None:
        assert first_id == existing
        inserted = storage.get_paper(second_id)
        assert inserted is not None
        assert (
            inserted.title,
            inserted.abstract,
            inserted.authors,
            inserted.published,
        ) == (
            "Shared title",
            "Candidate abstract",
            ("Ada Lovelace",),
            "2024",
        )
        assert storage.identifiers(second_id) == ()
        [stored] = storage.paper_sources(second_id)
        assert (
            stored.snapshot.provider,
            stored.snapshot.metadata,
            stored.snapshot.url,
            stored.snapshot.pdf_locations,
        ) == (
            "arxiv",
            {"id": "2401.00001"},
            "https://arxiv.org/abs/2401.00001",
            ("https://arxiv.org/pdf/2401.00001",),
        )

    library = Library(storage, FakeTasks())
    result = library.ingest(
        [
            Candidate(
                title="Shared title",
                abstract="Candidate abstract",
                authors=("Ada Lovelace",),
                published="2024",
                source=source,
            )
        ]
    )
    inserted_id = result[0]
    assert inserted_id != existing
    tasks = FakeTasks(True, on_call=check_retained)
    redirects = reconcile(storage, tasks)
    assert redirects == {inserted_id: existing}
    assert tasks.calls[0][0] == existing and len(tasks.calls) == 1
    assert storage.get_paper(inserted_id) is None
    paper = storage.get_paper(existing)
    assert paper is not None
    assert (paper.abstract, paper.authors, paper.published) == (
        "Candidate abstract",
        ("Ada Lovelace",),
        "2024",
    )
    assert storage.identifiers(existing) == ()
    [stored] = storage.paper_sources(existing)
    assert stored.snapshot.provider == "arxiv" and stored.snapshot.metadata == {
        "id": "2401.00001"
    }


def test_unmatched_candidate_without_identifiers_is_inserted(
    storage: Storage,
) -> None:
    source = SourceSnapshot(
        "openalex",
        {"id": "W9"},
        url="https://openalex.org/W9",
        pdf_locations=("https://example.test/paper.pdf",),
    )
    tasks = FakeTasks()
    result = ingest(
        storage,
        [
            Candidate(
                title="Unique topic paper",
                authors=("Ada Lovelace",),
                abstract="Abstract text",
                published="2024",
                source=source,
            )
        ],
        tasks,
    )
    paper_id = result[0]
    assert tasks.calls == []
    paper = storage.get_paper(paper_id)
    assert paper is not None
    assert (
        paper.title,
        paper.abstract,
        paper.authors,
        paper.published,
    ) == ("Unique topic paper", "Abstract text", ("Ada Lovelace",), "2024")
    [stored] = storage.paper_sources(paper_id)
    assert (
        stored.snapshot.provider,
        stored.snapshot.metadata,
        stored.snapshot.url,
        stored.snapshot.pdf_locations,
    ) == (
        "openalex",
        {"id": "W9"},
        "https://openalex.org/W9",
        ("https://example.test/paper.pdf",),
    )


def test_distinct_decision_is_reused_for_unchanged_inputs(
    storage: Storage,
) -> None:
    existing = add_clean_paper(
        storage,
        title="Same title",
        source=SourceSnapshot("arxiv", {"version": "v1"}),
    )
    candidate = add_paper(storage, title="Same title")
    first_tasks = FakeTasks(False)
    assert reconcile(storage, first_tasks) == {}
    assert first_tasks.calls == [(existing, candidate)]
    assert are_distinct(storage, existing, candidate)
    storage.retain_candidate(
        Candidate(
            paper_id=candidate,
            identifiers=[Identifier("doi", "10.1000/candidate")],
        )
    )
    storage.retain_candidate(
        Candidate(paper_id=candidate, title="Same title", abstract="   ")
    )
    storage.retain_candidate(
        Candidate(
            paper_id=existing,
            source=SourceSnapshot(
                "arxiv",
                {"version": "v1", "revision": "  ", "id": "changed"},
                url="u2",
                pdf_locations=["p2"],
            ),
        )
    )
    assert storage.pending_paper_ids() == ()
    assert are_distinct(storage, existing, candidate)
    [source] = storage.paper_sources(existing)
    assert (
        source.snapshot.metadata,
        source.snapshot.url,
        source.snapshot.pdf_locations,
    ) == ({"version": "v1"}, None, ())
    second_tasks = FakeTasks()
    assert reconcile(storage, second_tasks) == {}
    assert second_tasks.calls == []
    assert storage.get_paper(candidate) is not None
    assert are_distinct(storage, existing, candidate)


def test_changed_same_work_input_reopens_distinct_decision(
    storage: Storage,
) -> None:
    existing = add_clean_paper(storage, title="Same title")
    candidate = add_paper(storage, title="Same title")
    assert reconcile(storage, FakeTasks(False)) == {}
    assert are_distinct(storage, existing, candidate)
    storage.retain_candidate(Candidate(paper_id=candidate, abstract="Changed abstract"))
    assert not are_distinct(storage, existing, candidate)
    assert storage.pending_paper_ids() == (candidate,)
    tasks = FakeTasks(True)
    assert reconcile(storage, tasks) == {candidate: existing}
    assert tasks.calls == [(existing, candidate)]
    assert storage.get_paper(candidate) is None


def test_filling_title_rechecks_plausibility_before_comparing(
    storage: Storage,
) -> None:
    existing = add_clean_paper(storage)
    candidate = add_clean_paper(storage, title="Shared title")
    storage.record_distinct(existing, candidate)
    assert are_distinct(storage, existing, candidate)
    storage.retain_candidate(
        Candidate(paper_id=existing, title="Unrelated marine biology")
    )
    assert not are_distinct(storage, existing, candidate)
    assert storage.pending_paper_ids() == (existing,)
    tasks = FakeTasks()
    assert reconcile(storage, tasks) == {}
    assert tasks.calls == []
    assert storage.pending_paper_ids() == ()
    assert storage.get_paper(candidate) is not None
    assert not are_distinct(storage, existing, candidate)


def test_cancellation_and_failure_are_uncached(storage: Storage) -> None:
    existing = add_clean_paper(storage, title="Same title")
    candidate = add_paper(storage, title="Same title")
    with pytest.raises(asyncio.CancelledError):
        reconcile(storage, FakeTasks(asyncio.CancelledError()))
    assert not are_distinct(storage, existing, candidate)
    assert storage.pending_paper_ids() == ()
    assert pending_peers(storage, existing) == (candidate,)
    with pytest.raises(RuntimeError, match="boom"):
        reconcile(storage, FakeTasks(RuntimeError("boom")))
    assert not are_distinct(storage, existing, candidate)
    assert storage.pending_paper_ids() == ()
    assert pending_peers(storage, candidate) == (existing,)
    final_tasks = FakeTasks(True)
    assert reconcile(storage, final_tasks) == {candidate: existing}
    assert final_tasks.calls == [(existing, candidate)]


def test_ordering_keeps_earliest_and_avoids_repeated_pairs(
    storage: Storage,
) -> None:
    first = add_clean_paper(storage, title="Same title")
    candidate = add_paper(storage, title="Same title")
    last = add_clean_paper(storage, title="Same title")
    tasks = FakeTasks(True, False)
    redirects = reconcile(storage, tasks)
    assert redirects == {candidate: first}
    assert tasks.calls == [(first, candidate), (first, last)]
    assert storage.get_paper(candidate) is None
    assert are_distinct(storage, first, last)


def test_reconciliation_order_follows_insertion_order(storage: Storage) -> None:
    existing = add_clean_paper(storage, title="Shared title")
    earlier = add_paper(storage, title="Shared title")
    later = add_paper(storage, title="Shared title")
    tasks = FakeTasks(True, True)
    redirects = reconcile(storage, tasks)
    assert redirects == {earlier: existing, later: existing}
    assert tasks.calls == [(existing, earlier), (existing, later)]
    assert paper_ids(storage) == [existing]


def test_merge_refreshes_survivor_and_rescans_prior_papers(
    storage: Storage,
) -> None:
    early = add_clean_paper(
        storage,
        title="Sparse routing networks language models scale",
        authors=("Ada Lovelace",),
        published="2023",
    )
    candidate = add_paper(storage, title="Sparse routing networks for language models")
    other = add_clean_paper(
        storage,
        title="Sparse routing networks for language models",
        authors=("Ada Lovelace",),
        published="2023",
    )
    tasks = FakeTasks(True, True)
    redirects = reconcile(storage, tasks)
    assert redirects == {other: early, candidate: early}
    assert tasks.calls == [(candidate, other), (early, candidate)]


def test_sparse_unrelated_papers_do_not_call_model(storage: Storage) -> None:
    add_clean_paper(
        storage,
        title="Noncandidate shared title",
        authors=("Ada Lovelace",),
        published="2023",
    )
    add_clean_paper(
        storage,
        title="Noncandidate shared title",
        authors=("Ada Lovelace",),
        published="2023",
    )
    for index in range(10):
        add_clean_paper(storage, title=f"Unrelated topic {index}")
    candidate = add_paper(storage, title="Totally different subject")
    tasks = FakeTasks()
    redirects = reconcile(storage, tasks)
    assert redirects == {}
    assert tasks.calls == []
    assert storage.get_paper(candidate) is not None
    assert storage.pending_paper_ids() == ()
    assert paper_count(storage) == 13


def test_new_batches_remain_pending_until_reconciliation(storage: Storage) -> None:
    first_batch = ingest(
        storage,
        [
            Candidate(
                identifiers=[Identifier("doi", "10.1000/batch")],
                title="Batch title",
            )
        ],
        FakeTasks(),
    )
    second_batch = ingest(storage, [Candidate(title="Batch title")], FakeTasks())
    first = first_batch[0]
    second = second_batch[0]
    assert first != second
    assert storage.pending_paper_ids() == (first, second)
    tasks = FakeTasks(True)
    assert reconcile(storage, tasks) == {second: first}
    assert tasks.calls == [(first, second)]
    assert storage.pending_paper_ids() == ()
    repeated = FakeTasks()
    assert reconcile(storage, repeated) == {}
    assert repeated.calls == []


def test_reconcile_without_pending_does_not_shortlist(tmp_path: Path) -> None:
    root = tmp_path / "library"
    with Storage(root) as storage:
        paper_id = add_paper(storage, title="Already checked")
        storage.queue_comparisons(paper_id, ())

    with Storage(root) as storage:
        with patch.object(
            storage,
            "find_possible_duplicates",
            wraps=storage.find_possible_duplicates,
        ) as find_possible_duplicates:
            tasks = FakeTasks()
            assert reconcile(storage, tasks) == {}
            assert tasks.calls == []
            find_possible_duplicates.assert_not_called()


def test_clean_pairs_are_not_reconciled(storage: Storage) -> None:
    first = add_clean_paper(storage, title="Shared title")
    second = add_clean_paper(storage, title="Shared title")
    tasks = FakeTasks()
    assert reconcile(storage, tasks) == {}
    assert tasks.calls == []
    assert not are_distinct(storage, first, second)
    assert storage.pending_paper_ids() == ()


def test_reconciliation_requeues_only_genuine_bibliographic_changes(
    storage: Storage,
) -> None:
    existing = add_clean_paper(storage, title="Shared title")
    duplicate = add_clean_paper(storage, title="Shared title")
    storage.retain_candidate(
        Candidate(
            paper_id=existing, identifiers=[Identifier("doi", "10.1000/existing")]
        )
    )
    storage.retain_candidate(
        Candidate(paper_id=existing, title="Shared title", authors=())
    )
    storage.promote(existing, EnrichmentLevel.SCREENING_READY)
    assert storage.pending_paper_ids() == ()
    tasks = FakeTasks()
    assert ingest(
        storage,
        [
            Candidate(
                identifiers=[Identifier("doi", "10.1000/existing")],
                title="Shared title",
            )
        ],
        tasks,
    ) == (existing,)
    assert tasks.calls == []
    assert storage.pending_paper_ids() == ()
    assert reconcile(storage, tasks) == {}
    assert tasks.calls == []

    ingest(
        storage,
        [
            Candidate(
                identifiers=[Identifier("doi", "10.1000/existing")],
                abstract="New abstract",
            )
        ],
        FakeTasks(),
    )
    assert storage.pending_paper_ids() == (existing,)
    tasks = FakeTasks(False)
    assert reconcile(storage, tasks) == {}
    assert tasks.calls == [(existing, duplicate)]
    assert are_distinct(storage, existing, duplicate)
    assert storage.pending_paper_ids() == ()

    storage.retain_candidate(
        Candidate(paper_id=existing, authors=["Ada Lovelace", "Grace Hopper"])
    )
    assert storage.pending_paper_ids() == (existing,)
    storage.queue_comparisons(existing, ())
    storage.retain_candidate(
        Candidate(paper_id=existing, authors=["Ada Lovelace", "Grace Hopper"])
    )
    assert storage.pending_paper_ids() == ()
    storage.retain_candidate(
        Candidate(paper_id=existing, authors=["Grace Hopper", "Ada Lovelace"])
    )
    assert storage.pending_paper_ids() == ()
    assert storage.get_paper(existing).authors == ("Ada Lovelace", "Grace Hopper")


@pytest.mark.parametrize("failure", [RuntimeError("boom"), asyncio.CancelledError()])
def test_partial_merge_survives_reopen_after_failure(
    tmp_path: Path, failure: BaseException
) -> None:
    root = tmp_path / "library"
    with Storage(root) as storage:
        early = add_clean_paper(
            storage, title="Sparse routing networks for language models"
        )
        candidate = add_paper(
            storage,
            title="Sparse routing networks for language models",
            authors=("Ada Lovelace",),
            published="2023",
        )
        other = add_clean_paper(
            storage,
            title="Sparse routing networks for language models at scale",
            authors=("Ada Lovelace",),
            published="2023",
        )
        tasks = FakeTasks(True, failure)
        with pytest.raises(type(failure)):
            reconcile(storage, tasks)
        assert tasks.calls == [(early, candidate), (early, other)]
        assert storage.get_paper(candidate) is None
        paper = storage.get_paper(early)
        assert paper is not None
        assert (paper.authors, paper.published) == (("Ada Lovelace",), "2023")
        assert storage.pending_paper_ids() == ()

    with Storage(root) as storage:
        tasks = FakeTasks(False)
        assert reconcile(storage, tasks) == {}
        assert tasks.calls == [(early, other)]
        assert are_distinct(storage, early, other)
        assert storage.pending_paper_ids() == ()
        assert reconcile(storage, FakeTasks()) == {}


def test_absorbed_pending_pair_runs_without_title_overlap(
    storage: Storage,
) -> None:
    older = add_clean_paper(
        storage,
        title="Sparse routing networks language models scale",
        published="2023",
    )
    middle = add_paper(
        storage, title="Sparse routing networks for language models", published="2023"
    )
    third = add_paper(
        storage, title="Routing networks for language models", published="2023"
    )
    assert third not in {
        pair.second.paper_id
        for pair in storage.find_possible_duplicates(older)
        if pair.first.paper_id == older
    }
    tasks = FakeTasks(True, False)
    assert reconcile(storage, tasks) == {middle: older}
    assert tasks.calls == [(older, middle), (older, third)]
    assert storage.pending_paper_ids() == ()
    assert are_distinct(storage, older, third)
    assert storage.get_paper(third) is not None
    with closing(sqlite3.connect(storage.database_path)) as connection:
        assert connection.execute(
            "SELECT first_id, second_id, status FROM paper_comparisons"
        ).fetchall() == [(*sorted((older, third)), "distinct")]


@pytest.mark.parametrize("failure", [RuntimeError("boom"), asyncio.CancelledError()])
def test_inherited_pending_comparison_survives_failure_and_reopen(
    tmp_path: Path, failure: BaseException
) -> None:
    root = tmp_path / "library"
    with Storage(root) as storage:
        older = add_clean_paper(
            storage,
            title="Sparse routing networks language models scale",
            published="2023",
        )
        middle = add_paper(
            storage,
            title="Sparse routing networks for language models",
            published="2023",
        )
        third = add_paper(
            storage, title="Routing networks for language models", published="2023"
        )
        tasks = FakeTasks(True, failure)
        with pytest.raises(type(failure)):
            reconcile(storage, tasks)
        assert tasks.calls == [(older, middle), (older, third)]
        assert storage.get_paper(middle) is None
        assert storage.pending_paper_ids() == ()
        assert pending_peers(storage, older) == (third,)
        assert pending_peers(storage, third) == (older,)

    with Storage(root) as storage:
        tasks = FakeTasks(False)
        assert reconcile(storage, tasks) == {}
        assert tasks.calls == [(older, third)]
        assert are_distinct(storage, older, third)
        assert storage.pending_paper_ids() == ()


def test_survivor_inherits_absorbed_peers_when_already_first(
    storage: Storage,
) -> None:
    survivor = add_paper(
        storage, title="Sparse routing networks language models scale", published="2023"
    )
    absorbed = add_paper(
        storage,
        title="Sparse routing networks for language models",
        published="2023",
    )
    third = add_clean_paper(
        storage,
        title="Routing networks for language models",
        published="2023",
    )
    tasks = FakeTasks(True, False)
    assert reconcile(storage, tasks) == {absorbed: survivor}
    assert tasks.calls == [(survivor, absorbed), (survivor, third)]
    assert storage.pending_paper_ids() == ()
    assert are_distinct(storage, survivor, third)
    assert storage.get_paper(third) is not None


def test_merge_drops_invalidated_distinct_instead_of_inheriting_peer(
    storage: Storage,
) -> None:
    older = add_clean_paper(
        storage,
        title="Sparse routing networks language models scale",
        published="2023",
    )
    middle = add_paper(
        storage, title="Sparse routing networks for language models", published="2023"
    )
    third = add_clean_paper(
        storage,
        title="Routing networks for language models",
        published="2023",
    )
    storage.record_distinct(middle, third)
    tasks = FakeTasks(True)
    assert reconcile(storage, tasks) == {middle: older}
    assert tasks.calls == [(older, middle)]
    assert storage.pending_paper_ids() == ()
    assert not are_distinct(storage, older, third)
    assert pending_peers(storage, older) == ()
    with closing(sqlite3.connect(storage.database_path)) as connection:
        assert (
            connection.execute(
                "SELECT COUNT(*) FROM paper_comparisons WHERE status = 'pending'"
            ).fetchone()[0]
            == 0
        )


def test_reconcile_shortlists_only_pending_paper(tmp_path: Path) -> None:
    root = tmp_path / "library"
    with Storage(root) as storage:
        existing = add_clean_paper(storage, title="Shared title")
        candidate = add_paper(storage, title="shared-title")

    with Storage(root) as storage:
        with patch.object(
            storage,
            "find_possible_duplicates",
            wraps=storage.find_possible_duplicates,
        ) as find_possible_duplicates:
            tasks = FakeTasks(True)
            assert reconcile(storage, tasks) == {candidate: existing}
            assert tasks.calls == [(existing, candidate)]
            find_possible_duplicates.assert_called_once_with(candidate)


def test_shortlisting_queues_all_pairs_before_first_model_call(
    storage: Storage,
) -> None:
    anchor = add_clean_paper(storage, title="Shared title")
    first = add_paper(storage, title="Shared title")
    second = add_paper(storage, title="Shared title")
    expected = {
        tuple(sorted((anchor, first))),
        tuple(sorted((anchor, second))),
        tuple(sorted((first, second))),
    }
    checked = False

    def check_queued(_first: str, _second: str) -> None:
        nonlocal checked
        if checked:
            return
        checked = True
        assert storage.pending_paper_ids() == ()
        with closing(sqlite3.connect(storage.database_path)) as connection:
            rows = connection.execute(
                "SELECT first_id, second_id FROM paper_comparisons"
                " WHERE status = 'pending'"
            ).fetchall()
        assert {tuple(row) for row in rows} == expected

    tasks = FakeTasks(False, False, False, on_call=check_queued)
    assert reconcile(storage, tasks) == {}
    assert checked
    assert tasks.calls == [(anchor, first), (first, second), (anchor, second)]
    assert storage.pending_paper_ids() == ()
    assert all(are_distinct(storage, *pair) for pair in expected)


def test_reconcile_drains_seeded_queue_without_shortlisting(storage: Storage) -> None:
    older = add_clean_paper(storage, title="Older distinct")
    newer = add_clean_paper(storage, title="Newer distinct")
    storage.queue_comparisons(newer, [duplicate_pair(newer, older)])
    counting = CountingStorage(storage.root)
    try:
        tasks = FakeTasks(False)
        assert asyncio.run(Library(counting, tasks).reconcile()) == {}
        assert counting.duplicate_queries == 0
        assert tasks.calls == [(older, newer)]
        assert are_distinct(storage, older, newer)
        assert storage.pending_paper_ids() == ()
    finally:
        counting.close()


@pytest.mark.parametrize("failure", [RuntimeError("boom"), asyncio.CancelledError()])
def test_resume_does_not_reshortlist(tmp_path: Path, failure: BaseException) -> None:
    root = tmp_path / "library"
    with CountingStorage(root) as storage:
        existing = add_clean_paper(storage, title="Shared title")
        candidate = add_paper(storage, title="Shared title")
        with pytest.raises(type(failure)):
            reconcile(storage, FakeTasks(failure))
        assert storage.duplicate_queries == 1
        assert storage.pending_paper_ids() == ()
        assert pending_peers(storage, candidate) == (existing,)

    with CountingStorage(root) as storage:
        tasks = FakeTasks(False)
        assert reconcile(storage, tasks) == {}
        assert storage.duplicate_queries == 0
        assert tasks.calls == [(existing, candidate)]
        assert are_distinct(storage, existing, candidate)
        assert storage.pending_paper_ids() == ()


def test_unchanged_merge_does_not_reshortlist(tmp_path: Path) -> None:
    root = tmp_path / "library"
    with CountingStorage(root) as storage:
        existing = add_clean_paper(storage, title="Shared title")
        candidate = add_paper(storage, title="Shared title")
        tasks = FakeTasks(True)
        assert reconcile(storage, tasks) == {candidate: existing}
        assert storage.duplicate_queries == 1
        assert tasks.calls == [(existing, candidate)]
        assert storage.pending_paper_ids() == ()
        assert storage.get_paper(candidate) is None


def test_queue_rollback_keeps_paper_pending_when_clear_fails(
    storage: Storage,
) -> None:
    first = add_clean_paper(storage, title="Shared title")
    candidate = add_paper(storage, title="Shared title")
    third = add_clean_paper(storage, title="Shared title")
    with closing(sqlite3.connect(storage.database_path)) as connection:
        connection.execute(
            "CREATE TRIGGER fail_queue_clear"
            " BEFORE UPDATE OF needs_reconciliation ON papers"
            " WHEN OLD.needs_reconciliation = 1 AND NEW.needs_reconciliation = 0"
            " BEGIN SELECT RAISE(ABORT, 'queue clear failed'); END"
        )
        connection.commit()
    with pytest.raises(sqlite3.IntegrityError, match="queue clear failed"):
        reconcile(storage, FakeTasks())
    assert storage.pending_paper_ids() == (candidate,)
    with closing(sqlite3.connect(storage.database_path)) as connection:
        assert (
            connection.execute("SELECT COUNT(*) FROM paper_comparisons").fetchone()[0]
            == 0
        )
        connection.execute("DROP TRIGGER fail_queue_clear")
        connection.commit()
    tasks = FakeTasks(False, False)
    assert reconcile(storage, tasks) == {}
    assert tasks.calls == [(first, candidate), (candidate, third)]
    assert storage.pending_paper_ids() == ()
    assert are_distinct(storage, first, candidate)
    assert are_distinct(storage, candidate, third)


def test_completed_distinct_decision_is_not_retried_after_failure(
    storage: Storage,
) -> None:
    first = add_clean_paper(storage, title="Shared title")
    candidate = add_paper(storage, title="Shared title")
    third = add_clean_paper(storage, title="Shared title")
    tasks = FakeTasks(False, RuntimeError("boom"))
    with pytest.raises(RuntimeError, match="boom"):
        reconcile(storage, tasks)
    assert tasks.calls == [(first, candidate), (candidate, third)]
    assert are_distinct(storage, first, candidate)
    assert not are_distinct(storage, candidate, third)
    assert storage.pending_paper_ids() == ()
    assert pending_peers(storage, candidate) == (third,)
    with closing(sqlite3.connect(storage.database_path)) as connection:
        assert [
            row[0]
            for row in connection.execute(
                "SELECT status FROM paper_comparisons ORDER BY rowid"
            )
        ] == ["distinct", "pending"]
    resumed = FakeTasks(False)
    assert reconcile(storage, resumed) == {}
    assert resumed.calls == [(candidate, third)]
    assert are_distinct(storage, candidate, third)
    assert storage.pending_paper_ids() == ()


@pytest.mark.parametrize("failure", [RuntimeError("boom"), asyncio.CancelledError()])
def test_changed_survivor_requeue_survives_failure_and_reopen(
    tmp_path: Path, failure: BaseException
) -> None:
    root = tmp_path / "library"
    with Storage(root) as storage:
        early = add_clean_paper(
            storage,
            title="Sparse routing networks language models scale",
            authors=("Ada Lovelace",),
            published="2023",
        )
        candidate = add_paper(
            storage, title="Sparse routing networks for language models"
        )
        other = add_clean_paper(
            storage,
            title="Sparse routing networks for language models",
            authors=("Ada Lovelace",),
            published="2023",
        )
        third = add_clean_paper(
            storage,
            title="Sparse routing networks for language models",
        )
        tasks = FakeTasks(True, failure)
        with pytest.raises(type(failure)):
            reconcile(storage, tasks)
        assert tasks.calls == [(candidate, other), (candidate, third)]
        assert storage.get_paper(other) is None
        paper = storage.get_paper(candidate)
        assert paper is not None
        assert (paper.authors, paper.published) == (("Ada Lovelace",), "2023")
        assert storage.pending_paper_ids() == ()
        assert set(pending_peers(storage, candidate)) == {third, early}

    with Storage(root) as storage:
        resumed = FakeTasks(False, False)
        assert reconcile(storage, resumed) == {}
        assert resumed.calls == [(candidate, third), (early, candidate)]
        assert are_distinct(storage, candidate, third)
        assert are_distinct(storage, early, candidate)
        assert storage.pending_paper_ids() == ()
