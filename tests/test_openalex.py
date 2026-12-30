import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import FrozenInstanceError
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from researcher import http
from researcher.http import HTTPClient
from researcher.library import Library
from researcher.openalex import OpenAlex, OpenAlexError, WorkPage
from researcher.storage import Identifier, Storage
from researcher.tasks import ModelTasks

_REAL_SLEEP = asyncio.sleep

_SELECT = (
    "id,ids,doi,title,display_name,publication_date,publication_year,"
    "authorships,abstract_inverted_index,primary_location,best_oa_location,"
    "locations,referenced_works"
)


class MockClock:
    """Advance monotonic time by each requested delay instead of waiting."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    async def sleep(self, delay: float) -> None:
        self.sleeps.append(delay)
        self.now += delay
        await _REAL_SLEEP(0)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> MockClock:
    fake = MockClock()
    monkeypatch.setattr(http.time, "monotonic", fake.monotonic)
    monkeypatch.setattr(http.asyncio, "sleep", fake.sleep)
    return fake


@pytest.fixture
def jitter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(http.random, "uniform", lambda low, high: low)


def _work(
    work_id: str = "https://openalex.org/W100",
    **overrides: Any,
) -> dict[str, Any]:
    work: dict[str, Any] = {
        "id": work_id,
        "ids": {
            "openalex": work_id,
            "doi": "https://doi.org/10.1000/publisher",
        },
        "doi": "https://doi.org/10.1000/publisher",
        "title": "Graph methods",
        "display_name": "Graph methods",
        "publication_date": "2024-05-06",
        "publication_year": 2024,
        "authorships": [
            {
                "author": {"display_name": "Ada Lovelace"},
                "raw_author_name": "A. Lovelace",
            }
        ],
        "abstract_inverted_index": {"world": [1], "hello": [0]},
        "primary_location": {
            "is_oa": False,
            "pdf_url": "https://publisher.example/closed.pdf",
            "landing_page_url": "https://doi.org/10.1000/publisher",
            "doi": "https://doi.org/10.1000/publisher",
            "version": "publishedVersion",
            "is_published": True,
            "source": {"display_name": "Journal of Graphs"},
        },
        "best_oa_location": None,
        "locations": [],
        "referenced_works": [],
    }
    work.update(overrides)
    return work


def _rich_work() -> dict[str, Any]:
    return {
        "id": "https://openalex.org/W100",
        "ids": {
            "openalex": "https://openalex.org/W100",
            "doi": "https://doi.org/10.1000/publisher",
            "arxiv": "https://arxiv.org/abs/2301.12345",
            "pmid": "https://pubmed.ncbi.nlm.nih.gov/123",
        },
        "doi": "https://doi.org/10.1000/publisher",
        "title": "Graph methods",
        "display_name": "Graph methods display",
        "publication_date": "2024-05-06",
        "publication_year": 1999,
        "abstract_inverted_index": {
            "world": [1],
            "hello": [0, 2],
        },
        "authorships": [
            {
                "author": {"display_name": "Ada Lovelace"},
                "raw_author_name": "A. Lovelace",
            },
            {
                "author": {"display_name": "   "},
                "raw_author_name": "Grace Hopper",
            },
            {
                "author": {},
                "raw_author_name": "   ",
            },
            {"author": {"display_name": "Alan Turing"}},
        ],
        "primary_location": {
            "is_oa": False,
            "pdf_url": "https://publisher.example/article.pdf",
            "landing_page_url": "https://doi.org/10.1000/publisher",
            "doi": "https://doi.org/10.1000/publisher",
            "version": "publishedVersion",
            "is_published": True,
            "source": {"display_name": "Journal of Graphs"},
        },
        "best_oa_location": {
            "is_oa": True,
            "pdf_url": "https://repository.example/best.pdf",
            "landing_page_url": "https://repository.example/record",
            "doi": "https://doi.org/10.48550/arxiv.2301.12345",
            "version": "submittedVersion",
            "source": {"display_name": "arXiv"},
        },
        "locations": [
            {
                "is_oa": False,
                "pdf_url": "https://publisher.example/article.pdf",
                "doi": "https://doi.org/10.1000/publisher",
                "version": "publishedVersion",
                "source": {"display_name": "Journal of Graphs"},
            },
            {
                "is_oa": True,
                "pdf_url": "https://repository.example/best.pdf",
                "doi": "https://doi.org/10.48550/arxiv.2301.12345",
                "version": "acceptedVersion",
                "source": {"display_name": "arXiv"},
            },
            {
                "is_oa": True,
                "pdf_url": "https://repo.example/second.pdf",
                "doi": "https://doi.org/10.1000/repository",
                "version": "acceptedVersion",
                "source": {"display_name": "Repository"},
            },
            {
                "is_oa": True,
                "pdf_url": "https://repo.example/second.pdf",
                "doi": "https://doi.org/10.1000/repository",
                "version": "submittedVersion",
                "source": {"display_name": "Repository"},
            },
            {
                "is_oa": True,
                "pdf_url": "/relative/paper.pdf",
                "version": "submittedVersion",
            },
            {
                "is_oa": True,
                "pdf_url": "ftp://repo.example/paper.pdf",
                "version": "submittedVersion",
            },
            {
                "is_oa": True,
                "pdf_url": None,
                "landing_page_url": "https://repo.example/landing",
                "version": "submittedVersion",
            },
        ],
        "referenced_works": [
            "https://openalex.org/W200",
            "not-a-work",
            "w201",
            "https://openalex.org/W200",
        ],
        "open_access": {"oa_url": "https://landing.example/oa"},
        "content_urls": {"pdf": "https://api.openalex.org/content/W100.pdf"},
    }


def _page(
    works: list[dict[str, Any]],
    *,
    next_cursor: Any = None,
    timed_out: Any = None,
) -> dict[str, Any]:
    meta: dict[str, Any] = {"next_cursor": next_cursor}
    if timed_out is not None:
        meta["timed_out"] = timed_out
    return {"meta": meta, "results": works}


async def _call(
    handler: Callable[[httpx.Request], httpx.Response],
    action: Callable[[OpenAlex], Awaitable[Any]],
    *,
    max_attempts: int = 2,
) -> Any:
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        return await action(
            OpenAlex(
                HTTPClient(client, max_attempts=max_attempts),
                api_key="test-key",
            )
        )


@pytest.mark.parametrize(
    "api_key",
    ["", "   ", "secret key", "secret\nkey", "s\u00e9cret", None],
)
def test_invalid_api_key_is_rejected_without_leaking_it(api_key: Any) -> None:
    async def main() -> None:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: httpx.Response(200))
        ) as client:
            with pytest.raises(OpenAlexError) as excinfo:
                OpenAlex(HTTPClient(client), api_key=api_key)
            assert "secret" not in str(excinfo.value)

    asyncio.run(main())


def test_search_sends_auth_headers_select_and_query_params() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_page([_work()], next_cursor="next-token"))

    page = asyncio.run(_call(handler, lambda oa: oa.search("graph search")))
    assert len(seen) == 1
    request = seen[0]
    assert request.method == "GET"
    assert (
        request.url.scheme,
        request.url.host,
        request.url.port,
        request.url.path,
    ) == ("https", "api.openalex.org", None, "/works")
    params = request.url.params
    assert params["search"] == "graph search"
    assert params["cursor"] == "*"
    assert params["per_page"] == "100"
    assert params["select"] == _SELECT
    assert "api_key" not in params
    assert "api_key" not in str(request.url)
    assert "test-key" not in str(request.url)
    assert request.headers["authorization"] == "Bearer test-key"
    assert request.headers["accept"] == "application/json"
    assert request.headers["user-agent"].startswith("researcher/")
    assert page.next_cursor == "next-token"
    assert len(page.candidates) == 1


def test_search_title_uses_scoped_search_parameter() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_page([]))

    asyncio.run(_call(handler, lambda oa: oa.search_title("graph methods")))
    params = seen[0].url.params
    assert params["search.title"] == "graph methods"
    assert "search" not in params


@pytest.mark.parametrize("blank", ["", "   ", "\t\n"])
def test_blank_search_and_title_are_rejected_without_io(blank: str) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=_page([]))

    async def main() -> None:
        await _call(
            handler,
            lambda oa: _expect_openalex_error(oa.search(blank)),
        )
        await _call(
            handler,
            lambda oa: _expect_openalex_error(oa.search_title(blank)),
        )

    asyncio.run(main())
    assert calls == 0


async def _expect_openalex_error(awaitable: Awaitable[Any]) -> None:
    with pytest.raises(OpenAlexError):
        await awaitable


def test_citing_works_uses_cites_filter_and_validates_work_id() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_page([]))

    async def main() -> None:
        await _call(
            handler,
            lambda oa: oa.citing_works("https://openalex.org/W2741809807"),
        )
        await _call(
            handler,
            lambda oa: _expect_openalex_error(oa.citing_works("not-a-work")),
        )

    asyncio.run(main())
    assert len(seen) == 1
    assert seen[0].url.params["filter"] == "cites:W2741809807"


@pytest.mark.parametrize("per_page", [0, 101, True, "10"])
def test_invalid_per_page_is_rejected_without_io(per_page: Any) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=_page([]))

    with pytest.raises(OpenAlexError):
        asyncio.run(_call(handler, lambda oa: oa.search("graph", per_page=per_page)))
    assert calls == 0


def test_cursor_is_preserved_and_final_nonempty_page_keeps_its_results(
    clock: MockClock,
) -> None:
    seen: list[httpx.Request] = []
    opaque = "opaque+/= cursor"

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if len(seen) == 1:
            return httpx.Response(
                200,
                json=_page(
                    [_work(work_id="https://openalex.org/W1")],
                    next_cursor=opaque,
                ),
            )
        return httpx.Response(
            200,
            json=_page([_work(work_id="https://openalex.org/W2")], next_cursor=None),
        )

    async def main() -> tuple[WorkPage, WorkPage]:
        return await _call(
            handler,
            lambda oa: _two_pages(oa, seen),
        )

    first, second = asyncio.run(main())
    assert first.next_cursor == opaque
    assert [candidate.source.url for candidate in first.candidates] == [
        "https://openalex.org/W1"
    ]
    assert second.next_cursor is None
    assert [candidate.source.url for candidate in second.candidates] == [
        "https://openalex.org/W2"
    ]
    assert seen[1].url.params["cursor"] == opaque


async def _two_pages(
    openalex: OpenAlex, seen: list[httpx.Request]
) -> tuple[WorkPage, WorkPage]:
    first = await openalex.search("graph")
    assert len(seen) == 1  # the caller owns cursor iteration
    assert first.next_cursor is not None
    second = await openalex.search("graph", cursor=first.next_cursor)
    return first, second


@pytest.mark.parametrize(
    ("cursor", "expected"),
    [(None, None), ("next-token", "next-token")],
    ids=["final", "continuation"],
)
def test_empty_page_preserves_validated_cursor(
    cursor: str | None, expected: str | None
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_page([], next_cursor=cursor))

    page = asyncio.run(_call(handler, lambda oa: oa.search("graph")))
    assert page == WorkPage(candidates=(), next_cursor=expected)


def test_work_page_is_frozen() -> None:
    page = WorkPage(candidates=(), next_cursor=None)
    with pytest.raises(FrozenInstanceError):
        page.next_cursor = "x"  # type: ignore[misc]


@pytest.mark.parametrize(
    "body",
    [
        b"not json SECRET",
        {"meta": {"next_cursor": None}},
        {"results": []},
        {"meta": [], "results": []},
        {"meta": {"next_cursor": None}, "results": {}},
        {"meta": {}, "results": []},
        {"meta": {"next_cursor": 4}, "results": []},
        {"meta": {"next_cursor": ""}, "results": [_work()]},
        {"meta": {"next_cursor": None, "timed_out": "yes"}, "results": []},
        {"meta": {"next_cursor": None, "timed_out": True}, "results": [_work()]},
        {"meta": {"next_cursor": None}, "results": ["not a work"]},
        {"meta": {"next_cursor": None}, "results": [{"title": "no id"}]},
        {
            "meta": {"next_cursor": None},
            "results": [{"id": "https://openalex.org/works/W"}],
        },
    ],
)
def test_malformed_or_partial_page_is_rejected(body: Any) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if isinstance(body, bytes):
            return httpx.Response(200, content=body)
        return httpx.Response(200, json=body)

    with pytest.raises(OpenAlexError) as excinfo:
        asyncio.run(_call(handler, lambda oa: oa.search("graph")))
    assert calls == 1
    assert "SECRET" not in str(excinfo.value)


def test_timed_out_page_without_cursor_reports_incomplete() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"meta": {"timed_out": True}, "results": []})

    with pytest.raises(OpenAlexError) as excinfo:
        asyncio.run(_call(handler, lambda oa: oa.search("graph")))
    assert "incomplete" in str(excinfo.value)


@pytest.mark.parametrize(
    ("identifier", "expected_path"),
    [
        (Identifier("openalex", "W2741809807"), "/works/W2741809807"),
        (
            Identifier("openalex", "https://api.openalex.org/works/w2741809807"),
            "/works/W2741809807",
        ),
        (
            Identifier("doi", "10.1000/A+B?x=1#frag"),
            "/works/doi:10.1000/a%2Bb%3Fx%3D1%23frag",
        ),
        (
            Identifier("doi", "10.1000/A%2FB+"),
            "/works/doi:10.1000/a%252fb%2B",
        ),
        (
            Identifier("doi", "https://doi.org/10.1000/A%2Fb?download=1#frag"),
            "/works/doi:10.1000/a/b",
        ),
        (
            Identifier("arxiv", "math.CA/0611800v2"),
            "/works/arxiv:math/0611800v2",
        ),
        (
            Identifier("arxiv", "https://arxiv.org/abs/2301.12345v3"),
            "/works/arxiv:2301.12345v3",
        ),
        (
            Identifier("arxiv", "hep-th/9901001"),
            "/works/arxiv:hep-th/9901001",
        ),
        (
            Identifier("doi", "10.1000/\u00c4BC"),
            "/works/doi:10.1000/%C3%84bc",
        ),
        (
            Identifier("doi", "10.1000/./a/../b"),
            "/works/doi:10.1000/%2E/a/%2E%2E/b",
        ),
        (
            Identifier("doi", "10.1000/a.b/.."),
            "/works/doi:10.1000/a.b/%2E%2E",
        ),
    ],
)
def test_get_work_lookup_path_and_canonical_metadata_url(
    identifier: Identifier, expected_path: str
) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_work())

    candidate = asyncio.run(_call(handler, lambda oa: oa.get_work(identifier)))
    assert candidate is not None
    request = seen[0]
    assert request.url.raw_path.decode().partition("?")[0] == expected_path
    assert request.url.params["select"] == _SELECT
    assert candidate.paper_id is None
    assert candidate.source is not None
    assert candidate.source.url == "https://openalex.org/W100"


@pytest.mark.parametrize(
    "identifier",
    [
        Identifier("pmid", "123"),
        Identifier("openreview", "Forum-XYZ"),
        Identifier(" ", "x"),
        Identifier("doi", "10.1000"),
        Identifier("openalex", "bad"),
        Identifier("arxiv", "bad"),
    ],
)
def test_get_work_rejects_unsupported_or_invalid_identifiers_before_io(
    identifier: Identifier,
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=_work())

    with pytest.raises(OpenAlexError):
        asyncio.run(_call(handler, lambda oa: oa.get_work(identifier)))
    assert calls == 0


def test_get_work_404_is_none_but_list_404_is_an_error() -> None:
    attempts: list[httpx.Request] = []

    def not_found(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        return httpx.Response(404, content=b"SECRET missing")

    assert (
        asyncio.run(
            _call(
                not_found,
                lambda oa: oa.get_work(Identifier("openalex", "W9")),
            )
        )
        is None
    )
    assert len(attempts) == 1
    with pytest.raises(OpenAlexError) as excinfo:
        asyncio.run(_call(not_found, lambda oa: oa.search("graph")))
    assert "SECRET" not in str(excinfo.value)
    assert len(attempts) == 2


@pytest.mark.parametrize("status", [302, 400, 401, 403, 422])
def test_get_work_other_statuses_are_errors_without_response_leaks(
    status: int,
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            status,
            headers={"location": "https://elsewhere.example/"},
            content=b"SECRET https://internal.example/",
        )

    with pytest.raises(OpenAlexError) as excinfo:
        asyncio.run(
            _call(
                handler,
                lambda oa: oa.get_work(Identifier("openalex", "W9")),
            )
        )
    assert calls == 1
    message = str(excinfo.value)
    assert "SECRET" not in message
    assert "https://" not in message
    assert excinfo.value.__cause__ is None


def test_get_work_merged_id_keeps_queried_alias_and_canonical_url() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_work(
                work_id="https://openalex.org/W200",
                ids={
                    "openalex": "https://openalex.org/W200",
                    "doi": "https://doi.org/10.1000/publisher",
                },
            ),
        )

    candidate = asyncio.run(
        _call(
            handler,
            lambda oa: oa.get_work(Identifier("openalex", "W100")),
        )
    )
    assert candidate is not None
    assert candidate.source is not None
    assert candidate.source.url == "https://openalex.org/W200"
    assert Identifier("openalex", "W200") in candidate.identifiers
    assert Identifier("openalex", "W100") in candidate.identifiers


def test_lookup_aliases_come_only_from_returned_work_fields() -> None:
    work = _work(
        work_id="https://openalex.org/W300",
        ids={
            "openalex": "https://openalex.org/W300",
            "doi": "https://doi.org/10.1000/canonical",
            "arxiv": "https://arxiv.org/abs/2301.12345",
        },
        doi="https://doi.org/10.1000/canonical",
        primary_location={
            "is_oa": False,
            "is_published": True,
            "version": "publishedVersion",
            "doi": "https://doi.org/10.1000/publisher-location",
            "source": {"display_name": "Journal"},
        },
        locations=[
            {
                "is_oa": False,
                "doi": "https://doi.org/10.1000/location-two",
            }
        ],
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=work)

    async def main() -> tuple[Any, Any]:
        return await _call(
            handler,
            lambda oa: _lookup_doi_and_arxiv(oa),
        )

    by_doi, by_arxiv = asyncio.run(main())
    assert by_doi is not None and by_arxiv is not None
    assert Identifier("doi", "10.1000/requested.") not in by_doi.identifiers
    assert Identifier("doi", "10.1000/canonical") in by_doi.identifiers
    assert Identifier("doi", "10.1000/publisher-location") in by_doi.identifiers
    assert Identifier("doi", "10.1000/location-two") in by_doi.identifiers
    assert Identifier("arxiv", "2301.12345") in by_doi.identifiers
    assert Identifier("arxiv", "2301.12345v2") not in by_arxiv.identifiers
    assert Identifier("arxiv", "2301.12345") in by_arxiv.identifiers


def test_provider_reported_arxiv_version_is_preserved() -> None:
    work = _work(
        ids={
            "openalex": "https://openalex.org/W100",
            "doi": "https://doi.org/10.1000/publisher",
            "arxiv": "https://arxiv.org/abs/2301.12345v2",
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=work)

    candidate = asyncio.run(
        _call(handler, lambda oa: oa.get_work(Identifier("openalex", "W100")))
    )
    assert candidate is not None
    assert Identifier("arxiv", "2301.12345v2") in candidate.identifiers
    assert Identifier("arxiv", "2301.12345") not in candidate.identifiers


async def _lookup_doi_and_arxiv(openalex: OpenAlex) -> tuple[Any, Any]:
    by_doi = await openalex.get_work(Identifier("doi", "10.1000/requested."))
    by_arxiv = await openalex.get_work(Identifier("arxiv", "2301.12345v2"))
    return by_doi, by_arxiv


def test_rich_work_maps_metadata_identifiers_abstract_and_pdfs() -> None:
    work = _rich_work()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=work)

    candidate = asyncio.run(
        _call(handler, lambda oa: oa.get_work(Identifier("openalex", "W100")))
    )
    assert candidate is not None
    assert candidate.paper_id is None
    assert candidate.title == "Graph methods"
    assert candidate.authors == ("Ada Lovelace", "Grace Hopper", "Alan Turing")
    assert candidate.abstract == "hello world hello"
    assert candidate.published == "2024-05-06"
    assert set(candidate.identifiers) == {
        Identifier("openalex", "W100"),
        Identifier("doi", "10.1000/publisher"),
        Identifier("arxiv", "2301.12345"),
        Identifier("doi", "10.48550/arxiv.2301.12345"),
        Identifier("doi", "10.1000/repository"),
    }
    source = candidate.source
    assert source is not None
    assert source.provider == "openalex"
    assert source.url == "https://openalex.org/W100"
    assert source.pdf_locations == (
        "https://repository.example/best.pdf",
        "https://repo.example/second.pdf",
    )
    assert source.metadata == {
        "version": "publishedVersion",
        "publication_status": "published",
        "venue": "Journal of Graphs",
        "referenced_works": ["W200", "W201"],
        "pdf_versions": [
            {
                "url": "https://repository.example/best.pdf",
                "version": "submittedVersion",
            },
            {
                "url": "https://repo.example/second.pdf",
                "version": "acceptedVersion",
            },
        ],
    }
    assert "peer_review_status" not in source.metadata


def test_primary_open_access_pdf_is_kept_when_locations_are_empty() -> None:
    work = _work(
        primary_location={
            "is_oa": True,
            "pdf_url": "https://publisher.example/primary.pdf",
            "doi": "https://doi.org/10.1000/primary",
            "version": "publishedVersion",
            "is_published": True,
            "source": {"display_name": "Journal of Graphs"},
        },
        best_oa_location=None,
        locations=[],
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=work)

    candidate = asyncio.run(
        _call(handler, lambda oa: oa.get_work(Identifier("openalex", "W100")))
    )
    assert candidate is not None
    assert Identifier("doi", "10.1000/primary") in candidate.identifiers
    assert candidate.source is not None
    assert candidate.source.pdf_locations == ("https://publisher.example/primary.pdf",)
    assert candidate.source.metadata["pdf_versions"] == [
        {
            "url": "https://publisher.example/primary.pdf",
            "version": "publishedVersion",
        }
    ]


def test_pdf_urls_require_host_without_userinfo_and_exclude_openalex_content() -> None:
    work = _work(
        best_oa_location=None,
        locations=[
            {
                "is_oa": True,
                "pdf_url": "https://api.openalex.org/content/W100.pdf",
                "version": "publishedVersion",
            },
            {
                "is_oa": True,
                "pdf_url": "https://content.openalex.org/W100.pdf",
                "version": "publishedVersion",
            },
            {
                "is_oa": True,
                "pdf_url": "https://user:secret@repo.example/paper.pdf",
                "version": "acceptedVersion",
            },
            {
                "is_oa": True,
                "pdf_url": "https://:443/paper.pdf",
                "version": "acceptedVersion",
            },
            {
                "is_oa": True,
                "pdf_url": "https://repo.example/ok.pdf",
                "version": "acceptedVersion",
            },
        ],
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=work)

    candidate = asyncio.run(
        _call(handler, lambda oa: oa.get_work(Identifier("openalex", "W100")))
    )
    assert candidate is not None
    assert candidate.source is not None
    assert candidate.source.pdf_locations == ("https://repo.example/ok.pdf",)


def test_sparse_work_uses_display_name_year_and_omits_unknown_evidence() -> None:
    work = {
        "id": "https://openalex.org/W5",
        "ids": {"doi": "not-a-doi", "arxiv": "not-arxiv", "openalex": "??"},
        "doi": "not-a-doi",
        "display_name": "Sparse display title",
        "publication_date": None,
        "publication_year": 1999,
        "authorships": None,
        "abstract_inverted_index": None,
        "primary_location": {
            "version": "acceptedVersion",
            "is_published": False,
            "source": {"display_name": "Repository"},
        },
        "best_oa_location": None,
        "locations": [],
        "referenced_works": None,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=work)

    candidate = asyncio.run(
        _call(handler, lambda oa: oa.get_work(Identifier("openalex", "W5")))
    )
    assert candidate is not None
    assert candidate.title == "Sparse display title"
    assert candidate.authors == ()
    assert candidate.abstract is None
    assert candidate.published == "1999"
    assert candidate.identifiers == (Identifier("openalex", "W5"),)
    source = candidate.source
    assert source is not None
    assert source.url == "https://openalex.org/W5"
    assert source.pdf_locations == ()
    assert source.metadata == {
        "version": "acceptedVersion",
        "venue": "Repository",
    }


@pytest.mark.parametrize(
    "index",
    [
        {},
        [],
        "not an index",
        {"ok": [0], "bad": "0"},
        {"ok": [0], "bad": []},
        {"ok": [0], "bad": [True]},
        {"ok": [0], "bad": [-1]},
        {"ok": [0], "bad": [1.0]},
        {"ok": [0], "bad": [None]},
        {"ok": [0], "bad": [0]},
        {"": [0]},
        {"   ": [0]},
        {"ok": [0, 0]},
    ],
)
def test_malformed_abstract_index_is_omitted(index: Any) -> None:
    work = _work(abstract_inverted_index=index)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=work)

    candidate = asyncio.run(
        _call(handler, lambda oa: oa.get_work(Identifier("openalex", "W100")))
    )
    assert candidate is not None
    assert candidate.abstract is None


def test_abstract_sorts_sparse_positions_without_fabricating_words() -> None:
    work = _work(abstract_inverted_index={"third": [2], "first": [0]})

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=work)

    candidate = asyncio.run(
        _call(handler, lambda oa: oa.get_work(Identifier("openalex", "W100")))
    )
    assert candidate is not None
    assert candidate.abstract == "first third"


def test_500_is_retried_and_other_504_is_retried(
    clock: MockClock, jitter: None
) -> None:
    attempts: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        if len(attempts) == 1:
            return httpx.Response(500)
        if len(attempts) == 2:
            return httpx.Response(504, json={"reason": "api_slow"})
        return httpx.Response(200, json=_page([_work()]))

    page = asyncio.run(
        _call(
            handler,
            lambda oa: oa.search("graph"),
            max_attempts=3,
        )
    )
    assert len(attempts) == 3
    assert len(page.candidates) == 1


def test_500_exhausts_bounded_retries(clock: MockClock, jitter: None) -> None:
    attempts: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        return httpx.Response(500, content=b"SECRET")

    with pytest.raises(OpenAlexError) as excinfo:
        asyncio.run(_call(handler, lambda oa: oa.search("graph")))
    assert len(attempts) == 2
    assert "SECRET" not in str(excinfo.value)


def test_one_quota_paces_retries_and_later_requests(
    clock: MockClock, jitter: None
) -> None:
    starts: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        starts.append(clock.now)
        if len(starts) == 1:
            return httpx.Response(500)
        return httpx.Response(200, json=_page([_work()]))

    async def main() -> None:
        await _call(
            handler,
            lambda oa: _two_searches(oa),
        )

    asyncio.run(main())
    assert starts == pytest.approx([1000.0, 1000.5, 1001.0])


async def _two_searches(openalex: OpenAlex) -> None:
    await openalex.search("first")
    await openalex.search("second")


def test_query_timeout_504_is_not_replayed(clock: MockClock, jitter: None) -> None:
    attempts: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        return httpx.Response(
            504,
            json={"reason": "query_timeout", "message": "SECRET"},
        )

    with pytest.raises(OpenAlexError) as excinfo:
        asyncio.run(_call(handler, lambda oa: oa.search("graph")))
    assert len(attempts) == 1
    message = str(excinfo.value)
    assert "SECRET" not in message
    assert "narrow the query" in message


def test_requests_per_second_429_waits_and_retries(
    clock: MockClock, jitter: None
) -> None:
    starts: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        starts.append(clock.now)
        if len(starts) == 1:
            return httpx.Response(
                429,
                headers={"retry-after": "2"},
                json={"reason": "requests_per_second"},
            )
        return httpx.Response(200, json=_page([_work()]))

    page = asyncio.run(_call(handler, lambda oa: oa.search("graph")))
    assert len(page.candidates) == 1
    assert len(starts) == 2
    assert starts[1] - starts[0] == pytest.approx(2.0)


def test_daily_budget_429_is_not_replayed_and_shares_long_cooldown(
    clock: MockClock, jitter: None
) -> None:
    starts: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        starts.append(clock.now)
        if len(starts) == 1:
            return httpx.Response(
                429,
                headers={"retry-after": "86400"},
                json={"reason": "daily_budget", "message": "SECRET"},
            )
        return httpx.Response(200, json=_work(work_id="https://openalex.org/W7"))

    async def main() -> Any:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            openalex = OpenAlex(
                HTTPClient(client, max_attempts=3, total_timeout=120.0),
                api_key="test-key",
            )
            with pytest.raises(OpenAlexError) as excinfo:
                await openalex.search("graph")
            assert "SECRET" not in str(excinfo.value)
            assert "prepaid" in str(excinfo.value)
            assert len(starts) == 1
            return await openalex.get_work(Identifier("openalex", "W7"))

    candidate = asyncio.run(main())
    assert candidate is not None
    assert candidate.source is not None
    assert candidate.source.url == "https://openalex.org/W7"
    assert len(starts) == 2
    assert starts[1] - starts[0] == pytest.approx(86400.0)
    assert clock.sleeps == [86400.0]


@pytest.mark.parametrize(
    ("headers", "expected_delay"),
    [
        ({"retry-after": "2", "x-ratelimit-reset": "120"}, 2.0),
        ({"retry-after": "soon", "x-ratelimit-reset": "120"}, 120.0),
        ({"x-ratelimit-reset": "120"}, 120.0),
        ({"x-ratelimit-reset": "later"}, 0.5),
    ],
    ids=["valid-retry-after", "invalid-retry-after", "reset-only", "invalid-reset"],
)
def test_daily_budget_429_defers_shared_quota_to_reset_unless_retry_after_valid(
    clock: MockClock,
    jitter: None,
    headers: dict[str, str],
    expected_delay: float,
) -> None:
    starts: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        starts.append(clock.now)
        if len(starts) == 1:
            return httpx.Response(
                429,
                headers=headers,
                json={"reason": "daily_budget", "message": "SECRET"},
            )
        return httpx.Response(200, json=_work(work_id="https://openalex.org/W7"))

    async def main() -> Any:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            openalex = OpenAlex(
                HTTPClient(client, max_attempts=3, total_timeout=120.0),
                api_key="test-key",
            )
            with pytest.raises(OpenAlexError) as excinfo:
                await openalex.search("graph")
            assert "SECRET" not in str(excinfo.value)
            assert "daily budget" in str(excinfo.value).lower()
            assert len(starts) == 1
            return await openalex.get_work(Identifier("openalex", "W7"))

    candidate = asyncio.run(main())
    assert candidate is not None
    assert len(starts) == 2
    assert starts[1] - starts[0] == pytest.approx(expected_delay)
    assert clock.sleeps == [expected_delay]


def test_transport_errors_are_bounded_retried_and_hide_details(
    clock: MockClock, jitter: None
) -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ConnectError("SECRET https://internal.example/")

    with pytest.raises(OpenAlexError) as excinfo:
        asyncio.run(_call(handler, lambda oa: oa.search("graph")))
    assert attempts == 2
    message = str(excinfo.value)
    assert "ConnectError" in message
    assert "SECRET" not in message
    assert "https://" not in message
    assert excinfo.value.__cause__ is None


def test_cancellation_during_retry_wait_is_preserved() -> None:
    attempts: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        return httpx.Response(503, headers={"retry-after": "30"})

    async def main() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            openalex = OpenAlex(HTTPClient(client), api_key="test-key")
            task = asyncio.create_task(openalex.search("graph"))
            while not attempts:
                await _REAL_SLEEP(0.001)
            await _REAL_SLEEP(0.02)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await _REAL_SLEEP(0.02)
            assert len(attempts) == 1

    asyncio.run(main())


def test_library_ingest_keeps_normalised_aliases_and_separates_references(
    storage: Storage, clock: MockClock, jitter: None
) -> None:
    work = _rich_work()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_page([work]))

    page = asyncio.run(_call(handler, lambda oa: oa.search("graphs")))
    [candidate] = page.candidates
    tasks = AsyncMock(spec_set=ModelTasks)
    [paper_id] = Library(storage, tasks).ingest([candidate])
    tasks.same_work.assert_not_awaited()

    identifiers = set(storage.identifiers(paper_id))
    assert identifiers == {
        Identifier("openalex", "W100"),
        Identifier("doi", "10.1000/publisher"),
        Identifier("doi", "10.1000/repository"),
        Identifier("doi", "10.48550/arxiv.2301.12345"),
        Identifier("arxiv", "2301.12345"),
    }
    assert Identifier("openalex", "W200") not in identifiers
    assert Identifier("openalex", "W201") not in identifiers
    assert storage.find_paper_id(Identifier("openalex", "W200")) is None
    assert storage.find_paper_id(Identifier("openalex", "W201")) is None

    paper = storage.get_paper(paper_id)
    assert paper is not None
    assert paper.title == "Graph methods"
    assert paper.authors == ("Ada Lovelace", "Grace Hopper", "Alan Turing")
    assert paper.abstract == "hello world hello"
    assert paper.published == "2024-05-06"
    [source] = storage.paper_sources(paper_id)
    assert source.snapshot.provider == "openalex"
    assert source.snapshot.url == "https://openalex.org/W100"
    assert source.snapshot.pdf_locations == (
        "https://repository.example/best.pdf",
        "https://repo.example/second.pdf",
    )
    assert source.snapshot.metadata["referenced_works"] == ["W200", "W201"]
    assert source.snapshot.metadata["version"] == "publishedVersion"
