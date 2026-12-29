import asyncio
from unittest.mock import AsyncMock

import pytest
from storage_helpers import add_paper, are_distinct

from researcher import identity
from researcher.identity import metadata_matches, normalise_identifier
from researcher.library import Library
from researcher.storage import Candidate, Identifier, PaperSummary, Storage
from researcher.tasks import ModelTasks


@pytest.mark.parametrize(
    ("namespace", "value", "expected"),
    [
        (
            " DOI ",
            " 10.1000/\u00c4BC.Def; ",
            Identifier("doi", "10.1000/\u00c4bc.def;"),
        ),
        ("doi", "DOI: 10.1234.5678/ABC", Identifier("doi", "10.1234.5678/abc")),
        (
            "doi",
            " https://DX.DOI.ORG/10.1000/A%2Fb?download=1#frag ",
            Identifier("doi", "10.1000/a/b"),
        ),
        (
            "doi",
            "https://doi.org/10.1000/A+B?x=%41",
            Identifier("doi", "10.1000/a+b"),
        ),
        ("doi", "10.1000/A%2FB+", Identifier("doi", "10.1000/a%2fb+")),
        (
            "doi",
            "https://doi.org/10.1000/A%252FB",
            Identifier("doi", "10.1000/a%2fb"),
        ),
        (
            "doi",
            "doi: 10.1000/A%2FB?download=1#frag",
            Identifier("doi", "10.1000/a/b"),
        ),
        (
            "doi",
            "doi:10.1000/A%252FB",
            Identifier("doi", "10.1000/a%2fb"),
        ),
        (
            "doi",
            "https://doi.org/10.1000/%C3%84BC",
            Identifier("doi", "10.1000/\u00c4bc"),
        ),
        ("openalex", "W0123", Identifier("openalex", "W0123")),
        ("OpenAlex", "works/w0123", Identifier("openalex", "W0123")),
        (
            "openalex",
            "https://openalex.org/W42",
            Identifier("openalex", "W42"),
        ),
        (
            "openalex",
            "https://api.openalex.org/works/w42",
            Identifier("openalex", "W42"),
        ),
        (
            "openalex",
            "https://api.openalex.org/W42",
            Identifier("openalex", "W42"),
        ),
        (
            "arXiv",
            "arXiv:math.CA/0611800v2",
            Identifier("arxiv", "math/0611800v2"),
        ),
        (
            "arxiv",
            "Math.GT/0309136v2",
            Identifier("arxiv", "Math/0309136v2"),
        ),
        (
            "arxiv",
            "https://arxiv.org/abs/2301.12345v3",
            Identifier("arxiv", "2301.12345v3"),
        ),
        (
            "arxiv",
            "http://arxiv.org/abs/2301.1234",
            Identifier("arxiv", "2301.1234"),
        ),
        ("arxiv", "hep-th/9901001", Identifier("arxiv", "hep-th/9901001")),
        ("arxiv", "2301.12345", Identifier("arxiv", "2301.12345")),
        ("OpenReview", " Forum-XYZ ", Identifier("openreview", "Forum-XYZ")),
    ],
)
def test_normalise_identifier_rules(
    namespace: str, value: str, expected: Identifier
) -> None:
    assert normalise_identifier(namespace, value) == expected


@pytest.mark.parametrize(
    ("namespace", "value"),
    [
        (" ", "W1"),
        ("doi", "   "),
        ("openalex", ""),
        ("doi", "10.1000"),
        ("doi", "10.1000/   "),
        ("doi", "11.1000/abc"),
        ("doi", "10./abc"),
        ("doi", "https://doi.org/10.1000/%FF"),
        ("doi", "doi:10.1000/%FF"),
        ("doi", "10.\u0661\u0660\u0660\u0660/abc"),
        ("openalex", "http://openalex.org/W1"),
        ("openalex", "https://www.openalex.org/W1"),
        ("openalex", "works/W"),
        ("openalex", "https://openalex.org/works/W1/"),
        ("openalex", "https://api.openalex.org/authors/W1"),
        ("arxiv", "hep-th/12345"),
        ("arxiv", "2301.123"),
        ("arxiv", "2301.123456"),
        ("arxiv", "2413.12345"),
        ("arxiv", "https://export.arxiv.org/abs/2301.12345"),
        ("arxiv", "https://arxiv.org/pdf/2301.12345"),
        ("arxiv", "2301.12345v"),
        ("arxiv", "2301.12345v0"),
        ("arxiv", "hep-th/9901001v0"),
        ("arxiv", "2301.\u0661\u0662\u0663\u0664\u0665"),
        ("arxiv", "hep-th/\u0661\u0662\u0663\u0664\u0665\u0666\u0667"),
    ],
)
def test_normalise_identifier_rejects_unrecognised_forms(
    namespace: str, value: str
) -> None:
    with pytest.raises(ValueError):
        normalise_identifier(namespace, value)


def test_arxiv_doi_binds_article_identifier(storage: Storage) -> None:
    arxiv_paper = add_paper(storage)
    doi_paper = add_paper(storage)
    tasks = AsyncMock(spec_set=ModelTasks)
    result = Library(storage, tasks).ingest(
        [
            Candidate(
                paper_id=arxiv_paper,
                identifiers=[Identifier("arXiv", "2301.12345v2")],
            ),
            Candidate(
                paper_id=doi_paper,
                identifiers=[
                    Identifier("DOI", "https://doi.org/10.48550/arXiv.2301.12345")
                ],
            ),
        ]
    )
    assert result == (arxiv_paper, arxiv_paper)
    tasks.same_work.assert_not_awaited()
    assert Identifier("arxiv", "2301.12345") in storage.identifiers(arxiv_paper)
    assert Identifier("doi", "10.48550/arxiv.2301.12345") in storage.identifiers(
        arxiv_paper
    )


def test_arxiv_version_matches_a_retained_doi_only_record(storage: Storage) -> None:
    existing = add_paper(storage)
    storage.retain_candidate(
        Candidate(
            paper_id=existing,
            identifiers=[Identifier("doi", "10.48550/arxiv.2301.12345")],
        )
    )
    tasks = AsyncMock(spec_set=ModelTasks)
    result = Library(storage, tasks).ingest(
        [Candidate(identifiers=[Identifier("arxiv", "2301.12345v2")])]
    )
    assert result == (existing,)
    tasks.same_work.assert_not_awaited()
    assert set(storage.identifiers(existing)) == {
        Identifier("doi", "10.48550/arxiv.2301.12345"),
        Identifier("arxiv", "2301.12345v2"),
        Identifier("arxiv", "2301.12345"),
    }


@pytest.mark.parametrize(
    ("doi", "expected_identifiers"),
    [
        (
            "10.48550/arXiv.math/0309136",
            {
                Identifier("arxiv", "math/0309136"),
                Identifier("doi", "10.48550/arxiv.math/0309136"),
            },
        ),
        (
            "10.48550/arXiv.math.GT/0309136",
            {
                Identifier("arxiv", "math/0309136"),
                Identifier("doi", "10.48550/arxiv.math.gt/0309136"),
                Identifier("doi", "10.48550/arxiv.math/0309136"),
            },
        ),
    ],
)
@pytest.mark.parametrize("legacy_first", [True, False])
def test_legacy_arxiv_subject_matches_doi_in_either_ingest_order(
    storage: Storage,
    doi: str,
    expected_identifiers: set[Identifier],
    legacy_first: bool,
) -> None:
    legacy = Candidate(identifiers=[Identifier("arxiv", "math.GT/0309136")])
    doi_candidate = Candidate(identifiers=[Identifier("doi", doi)])
    records = (legacy, doi_candidate) if legacy_first else (doi_candidate, legacy)
    tasks = AsyncMock(spec_set=ModelTasks)
    library = Library(storage, tasks)
    first = library.ingest([records[0]])
    second = library.ingest([records[1]])
    assert first == second
    [paper_id] = first
    assert set(storage.identifiers(paper_id)) == expected_identifiers
    tasks.same_work.assert_not_awaited()


def test_versioned_legacy_arxiv_reverse_matches_canonical_doi_only(
    storage: Storage,
) -> None:
    canonical = add_paper(storage)
    storage.retain_candidate(
        Candidate(
            paper_id=canonical,
            identifiers=[Identifier("doi", "10.48550/arxiv.math/0611800")],
        )
    )
    noncanonical = add_paper(storage)
    storage.retain_candidate(
        Candidate(
            paper_id=noncanonical,
            identifiers=[Identifier("doi", "10.48550/arxiv.math.ca/0611800")],
        )
    )
    tasks = AsyncMock(spec_set=ModelTasks)
    result = Library(storage, tasks).ingest(
        [Candidate(identifiers=[Identifier("arxiv", "math.CA/0611800v2")])]
    )
    assert result == (canonical,)
    assert set(storage.identifiers(canonical)) == {
        Identifier("arxiv", "math/0611800v2"),
        Identifier("arxiv", "math/0611800"),
        Identifier("doi", "10.48550/arxiv.math/0611800"),
    }
    assert storage.identifiers(noncanonical) == (
        Identifier("doi", "10.48550/arxiv.math.ca/0611800"),
    )
    tasks.same_work.assert_not_awaited()


def test_arxiv_only_ingestion_stores_article_doi(storage: Storage) -> None:
    tasks = AsyncMock(spec_set=ModelTasks)
    library = Library(storage, tasks)
    [paper_id] = library.ingest(
        [Candidate(identifiers=[Identifier("arxiv", "2301.12345v2")])]
    )
    assert set(storage.identifiers(paper_id)) == {
        Identifier("arxiv", "2301.12345v2"),
        Identifier("arxiv", "2301.12345"),
        Identifier("doi", "10.48550/arxiv.2301.12345"),
    }
    assert (
        storage.find_paper_id(Identifier("doi", "10.48550/arxiv.2301.12345"))
        == paper_id
    )
    assert library.ingest(
        [Candidate(identifiers=[Identifier("doi", "10.48550/arxiv.2301.12345")])]
    ) == (paper_id,)
    tasks.same_work.assert_not_awaited()


def test_repeated_arxiv_versions_share_one_derived_doi(storage: Storage) -> None:
    tasks = AsyncMock(spec_set=ModelTasks)
    library = Library(storage, tasks)
    first = library.ingest(
        [Candidate(identifiers=[Identifier("arxiv", "2301.12345v1")])]
    )
    second = library.ingest(
        [Candidate(identifiers=[Identifier("arxiv", "2301.12345v2")])]
    )
    assert first == second
    [paper_id] = first
    assert set(storage.identifiers(paper_id)) == {
        Identifier("arxiv", "2301.12345v1"),
        Identifier("arxiv", "2301.12345v2"),
        Identifier("arxiv", "2301.12345"),
        Identifier("doi", "10.48550/arxiv.2301.12345"),
    }
    assert (
        storage.find_paper_id(Identifier("doi", "10.48550/arxiv.2301.12345"))
        == paper_id
    )
    tasks.same_work.assert_not_awaited()


def test_arxiv_aliases_preserve_independent_publisher_doi(storage: Storage) -> None:
    existing = add_paper(storage, title="Published")
    storage.retain_candidate(
        Candidate(
            paper_id=existing, identifiers=[Identifier("doi", "10.1000/publisher")]
        )
    )
    tasks = AsyncMock(spec_set=ModelTasks)
    result = Library(storage, tasks).ingest(
        [
            Candidate(
                identifiers=[
                    Identifier("arXiv", "2301.12345v2"),
                    Identifier("DOI", "https://doi.org/10.1000/PUBLISHER"),
                ]
            )
        ]
    )
    assert result == (existing,)
    assert set(storage.identifiers(existing)) == {
        Identifier("doi", "10.1000/publisher"),
        Identifier("arxiv", "2301.12345v2"),
        Identifier("arxiv", "2301.12345"),
        Identifier("doi", "10.48550/arxiv.2301.12345"),
    }
    assert storage.find_paper_id(Identifier("doi", "10.1000/publisher")) == existing
    tasks.same_work.assert_not_awaited()


@pytest.mark.parametrize(
    "doi",
    [
        "10.5555/arxiv.2301.12345",
        "10.48550/arxiv.2301.12345v2",
        "10.48550/arxiv.2301.123",
        "10.48550/arxiv.math/061180",
        "10.48550/arxiv.math.gt/0309136v2",
    ],
)
def test_only_arxiv_article_dois_generate_arxiv_ids(storage: Storage, doi: str) -> None:
    existing = add_paper(storage, identifiers=[Identifier("arxiv", "2301.12345")])
    supplied = Identifier("doi", doi)
    tasks = AsyncMock(spec_set=ModelTasks)
    result = Library(storage, tasks).ingest([Candidate(identifiers=[supplied])])
    assert result != (existing,)
    [new_id] = result
    assert storage.identifiers(new_id) == (supplied,)
    assert storage.identifiers(existing) == (Identifier("arxiv", "2301.12345"),)
    tasks.same_work.assert_not_awaited()


def test_expanded_identifiers_preserve_arxiv_case_and_deduplicate() -> None:
    identifier = Identifier("arxiv", "Math/0309136v2")
    assert identity.expanded_identifiers([identifier, identifier]) == (
        Identifier("arxiv", "Math/0309136v2"),
        Identifier("arxiv", "Math/0309136"),
        Identifier("doi", "10.48550/arxiv.math/0309136"),
    )


def test_metadata_matches_checks_year_before_author_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def reject(_: str) -> tuple[str, ...]:
        raise AssertionError("metadata_matches tokenised authors before years")

    monkeypatch.setattr(identity, "_author_tokens", reject)
    assert metadata_matches(
        PaperSummary("first", ("Ada Lovelace",), "2023"),
        PaperSummary("second", ("Grace Hopper",), "2024"),
    )


@pytest.mark.parametrize(
    (
        "first_title",
        "first_authors",
        "first_year",
        "second_title",
        "second_authors",
        "second_year",
        "called",
    ),
    [
        (
            "Caf\u00e9: Net Evaluation!",
            (),
            None,
            "cafe net evaluation",
            (),
            None,
            True,
        ),
        (
            "Sparse routing networks for language models",
            ("Ada Lovelace",),
            None,
            "Sparse routing networks for language models at scale",
            ("A. Lovelace",),
            None,
            True,
        ),
        (
            "Sparse routing networks for language models",
            ("Ada Lovelace",),
            "2023-01-01",
            "Sparse routing networks for language models at scale",
            ("Grace Hopper",),
            "2024-06-01",
            True,
        ),
        (
            "Sparse routing networks for language models",
            ("Ada Lovelace",),
            "2010",
            "Sparse routing networks for language models at scale",
            ("Grace Hopper",),
            "2024",
            False,
        ),
        (
            "Sparse routing networks for language models",
            ("Ada Lovelace",),
            "2023",
            "Sparse routing of vision systems",
            ("Ada Lovelace",),
            "2023",
            False,
        ),
        (
            "Machine Learning",
            (),
            "2023",
            "Machine Learning for Crop Disease Detection",
            (),
            "2023",
            False,
        ),
        ("Routing", (), "2023", "Routing Routing", (), "2023", False),
        ("", ("Ada Lovelace",), "2023", "   ", ("Ada Lovelace",), "2023", False),
    ],
)
def test_bibliographic_plausibility_rule(
    storage: Storage,
    first_title: str,
    first_authors: tuple[str, ...],
    first_year: str | None,
    second_title: str,
    second_authors: tuple[str, ...],
    second_year: str | None,
    called: bool,
) -> None:
    existing = add_paper(
        storage, title=first_title, authors=first_authors, published=first_year
    )
    storage.queue_comparisons(existing, ())
    candidate = add_paper(
        storage, title=second_title, authors=second_authors, published=second_year
    )
    tasks = AsyncMock(spec_set=ModelTasks)
    tasks.same_work.return_value = called
    redirects = asyncio.run(Library(storage, tasks).reconcile())
    if called:
        tasks.same_work.assert_awaited_once_with(existing, candidate)
        assert redirects == {candidate: existing}
    else:
        tasks.same_work.assert_not_awaited()
        assert redirects == {}
        assert storage.get_paper(candidate) is not None
        assert not are_distinct(storage, existing, candidate)


@pytest.mark.parametrize(
    ("first_authors", "second_authors", "called"),
    [
        (("Ada Lovelace",), ("A. Lovelace",), True),
        (("Ada Lovelace",), ("A Lovelace",), True),
        (("Ada Lovelace",), ("Lovelace, Ada",), True),
        (("Ada Lovelace",), ("Lovelace, A.",), True),
        (("Ada Byron Lovelace",), ("A. B. Lovelace",), True),
        (("Grace Hopper", "Ada Lovelace"), ("Lovelace, A.",), True),
        (("Ada Lovelace",), ("Alice Lovelace",), False),
        (("Ada Lovelace",), ("Alan Lovelace",), False),
        (("Ada Lovelace",), ("Ada Byron",), False),
        (("Ada Lovelace",), ("A. Byron",), False),
        (("Ada Lovelace",), ("Lovelace, Alice",), False),
        (("Ada Lovelace",), ("A.",), False),
        (("Ada Lovelace",), ("A. B.",), False),
        (("A. B.",), ("A. B.",), False),
        (("Ada Lovelace",), ("",), False),
        (("Ada Lovelace",), ("Ada",), False),
        (("Ada Lovelace",), ("Lovelace",), False),
        (("Grace Hopper", "Ada Lovelace"), ("Grace Lovelace",), False),
        (("Ada", "Lovelace"), ("Ada Lovelace",), False),
    ],
)
def test_partial_title_author_matching(
    storage: Storage,
    first_authors: tuple[str, ...],
    second_authors: tuple[str, ...],
    called: bool,
) -> None:
    existing = add_paper(
        storage,
        title="Sparse routing networks for language models",
        authors=first_authors,
    )
    storage.queue_comparisons(existing, ())
    candidate = add_paper(
        storage,
        title="Sparse routing networks for language models at scale",
        authors=second_authors,
    )
    tasks = AsyncMock(spec_set=ModelTasks)
    tasks.same_work.return_value = called
    redirects = asyncio.run(Library(storage, tasks).reconcile())
    if called:
        tasks.same_work.assert_awaited_once_with(existing, candidate)
        assert redirects == {candidate: existing}
    else:
        tasks.same_work.assert_not_awaited()
        assert redirects == {}
        assert storage.get_paper(candidate) is not None
        assert not are_distinct(storage, existing, candidate)


@pytest.mark.parametrize(
    ("first_title", "second_title"),
    [
        ("Routing Routing", "routing routing"),
        ("Caf\u00e9", "cafe"),
    ],
)
def test_exact_title_matches_ignore_empty_metadata(
    storage: Storage, first_title: str, second_title: str
) -> None:
    existing = add_paper(storage, title=first_title)
    storage.queue_comparisons(existing, ())
    candidate = add_paper(storage, title=second_title)
    tasks = AsyncMock(spec_set=ModelTasks)
    tasks.same_work.return_value = True
    assert asyncio.run(Library(storage, tasks).reconcile()) == {candidate: existing}
    tasks.same_work.assert_awaited_once_with(existing, candidate)


@pytest.mark.parametrize(
    (
        "first_title",
        "first_published",
        "second_title",
        "second_published",
        "called",
    ),
    [
        ("alpha beta", None, "alpha beta gamma", None, False),
        ("alpha beta", "2023", "alpha beta gamma", "2024", True),
        ("alpha beta", "2023", "alpha beta gamma delta", "2023", False),
        ("alpha beta gamma", "2023", "alpha beta delta", "2023", False),
    ],
)
def test_partial_title_threshold_and_metadata_gate(
    storage: Storage,
    first_title: str,
    first_published: str | None,
    second_title: str,
    second_published: str | None,
    called: bool,
) -> None:
    existing = add_paper(storage, title=first_title, published=first_published)
    storage.queue_comparisons(existing, ())
    candidate = add_paper(storage, title=second_title, published=second_published)
    tasks = AsyncMock(spec_set=ModelTasks)
    tasks.same_work.return_value = called
    redirects = asyncio.run(Library(storage, tasks).reconcile())
    if called:
        tasks.same_work.assert_awaited_once_with(existing, candidate)
        assert redirects == {candidate: existing}
    else:
        tasks.same_work.assert_not_awaited()
        assert redirects == {}
        assert storage.get_paper(candidate) is not None
        assert not are_distinct(storage, existing, candidate)
