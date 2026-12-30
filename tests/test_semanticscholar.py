import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from researcher import http
from researcher.http import HTTPClient
from researcher.library import Library
from researcher.semanticscholar import SemanticScholar, SemanticScholarError
from researcher.storage import Candidate, Identifier, SourceSnapshot, Storage
from researcher.tasks import ModelTasks

_REAL_SLEEP = asyncio.sleep

_FIELDS = (
    "paperId,corpusId,externalIds,title,abstract,authors,year,publicationDate,"
    "venue,publicationVenue,journal,url"
)

_REAL_RESPONSE: dict[str, Any] = {
    "recommendedPapers": [
        {
            "paperId": "649def34f8be52c8b66281af98ae884c09aef38b",
            "corpusId": 29934048,
            "externalIds": {
                "MAG": "2765701594",
                "DBLP": "journals/corr/abs-1805-02262",
                "DOI": "10.18653/v1/N18-3011",
                "CorpusId": 29934048,
                "ArXiv": "1805.02262",
            },
            "title": "Construction of the Literature Graph in Semantic Scholar",
            "abstract": (
                "We describe a deployed scalable system for organizing published "
                "scientific literature into a heterogeneous graph."
            ),
            "authors": [
                {"authorId": "49116617", "name": "Waleed Ammar"},
                {"authorId": "1516817", "name": "Dirk Groeneveld"},
            ],
            "year": 2018,
            "publicationDate": "2018-05-01",
            "venue": (
                "Proceedings of the 2018 Conference of the North American "
                "Chapter of the Association for Computational Linguistics"
            ),
            "publicationVenue": {
                "id": "123",
                "name": "Proceedings of NAACL-HLT",
                "type": "conference",
            },
            "journal": {"name": "NAACL-HLT"},
            "url": (
                "https://www.semanticscholar.org/paper/"
                "649def34f8be52c8b66281af98ae884c09aef38b"
            ),
            "openAccessPdf": {"url": "https://pdfs.semanticscholar.org/secret.pdf"},
        }
    ]
}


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


def _paper(
    paper_id: str | None = "abc123",
    **overrides: Any,
) -> dict[str, Any]:
    paper: dict[str, Any] = {
        "paperId": paper_id,
        "corpusId": 123,
        "externalIds": {"DOI": "10.1000/Paper", "ArXiv": "2301.12345"},
        "title": "Graph methods",
        "abstract": "An abstract.",
        "authors": [{"name": "Ada Lovelace"}],
        "year": 2024,
        "publicationDate": "2024-05-06",
        "venue": "Venue fallback",
        "publicationVenue": {"name": "Proceedings of Graphs"},
        "journal": {"name": "Journal of Graphs"},
        "url": "https://www.semanticscholar.org/paper/abc123",
    }
    paper.update(overrides)
    return paper


def _rich_paper() -> dict[str, Any]:
    return _paper(
        paper_id="P1",
        corpusId=12345,
        externalIds={
            "DOI": "https://doi.org/10.1000/A%2Fb?download=1#frag",
            "ArXiv": "https://arxiv.org/abs/2301.12345v2",
            "CorpusId": 54321,
            "MAG": "999",
            "ACL": "acl-123",
            "PubMed": "pubmed-123",
        },
        title="Graph methods",
        abstract="An abstract.",
        authors=[
            {"name": "Ada Lovelace"},
            {"name": "   "},
            {"name": 42},
            "not a mapping",
            {},
            {"name": "Grace Hopper"},
            {"name": "Ada Lovelace"},
        ],
        year=1999,
        publicationDate="2024-05-06",
        venue="Fallback venue",
        publicationVenue={"name": "Proceedings of Graphs"},
        journal={"name": "Journal of Graphs"},
        url="https://www.semanticscholar.org/paper/P1",
        openAccessPdf={"url": "https://pdfs.semanticscholar.org/secret.pdf"},
    )


def _assert_rich_candidate(candidate: Candidate | None) -> None:
    assert candidate is not None
    assert candidate.paper_id is None
    assert candidate.identifiers == (
        Identifier("semanticscholar", "P1"),
        Identifier("corpusid", "12345"),
        Identifier("corpusid", "54321"),
        Identifier("doi", "10.1000/a/b"),
        Identifier("arxiv", "2301.12345v2"),
    )
    assert candidate.title == "Graph methods"
    assert candidate.abstract == "An abstract."
    assert candidate.authors == ("Ada Lovelace", "Grace Hopper", "Ada Lovelace")
    assert candidate.published == "2024-05-06"
    source = candidate.source
    assert source is not None
    assert source == SourceSnapshot(
        provider="semanticscholar",
        metadata={"venue": "Proceedings of Graphs"},
        url="https://www.semanticscholar.org/paper/P1",
        pdf_locations=(),
    )
    assert "publication_status" not in source.metadata
    assert "peer_review_status" not in source.metadata


async def _call(
    handler: Callable[[httpx.Request], Any],
    action: Callable[[SemanticScholar], Awaitable[Any]],
    *,
    api_key: str | None = "test-key",
    max_attempts: int = 2,
    total_timeout: float = 60.0,
) -> Any:
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        return await action(
            SemanticScholar(
                HTTPClient(
                    client, max_attempts=max_attempts, total_timeout=total_timeout
                ),
                api_key=api_key,
            )
        )


async def _expect_error(awaitable: Awaitable[Any]) -> SemanticScholarError:
    with pytest.raises(SemanticScholarError) as excinfo:
        await awaitable
    return excinfo.value


@pytest.mark.parametrize(
    "api_key",
    ["", "   ", "secret key", "secret\nkey", "s\u00e9cret", 123],
)
def test_invalid_api_key_is_rejected_without_leaking_it(api_key: Any) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200)

    async def main() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(SemanticScholarError) as excinfo:
                SemanticScholar(HTTPClient(client), api_key=api_key)
            message = str(excinfo.value)
            assert "secret" not in message
            if str(api_key).strip():
                assert str(api_key).strip() not in message

    asyncio.run(main())
    assert calls == 0


def test_recommend_sends_documented_request_with_optional_key() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"recommendedPapers": []})

    async def main() -> None:
        await _call(
            handler,
            lambda ss: ss.recommend(Identifier("semanticscholar", "abc")),
            api_key=None,
        )
        await _call(
            handler,
            lambda ss: ss.recommend(Identifier("semanticscholar", "abc")),
        )

    asyncio.run(main())
    plain, keyed = seen
    for request in (plain, keyed):
        assert request.method == "GET"
        assert (
            request.url.scheme,
            request.url.host,
            request.url.port,
            request.url.path,
        ) == (
            "https",
            "api.semanticscholar.org",
            None,
            "/recommendations/v1/papers/forpaper/abc",
        )
        assert set(request.url.params.keys()) == {"fields", "limit", "from"}
        assert request.url.params["fields"] == _FIELDS
        assert request.url.params["limit"] == "100"
        assert request.url.params["from"] == "all-cs"
        assert request.headers["accept"] == "application/json"
        assert request.headers["user-agent"].startswith("researcher/")
    assert "x-api-key" not in plain.headers
    assert keyed.headers["x-api-key"] == "test-key"
    assert "test-key" not in str(keyed.url)
    assert b"test-key" not in keyed.content


@pytest.mark.parametrize("limit", [1, 250, 500])
def test_recommend_sends_requested_limit(limit: int) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"recommendedPapers": []})

    asyncio.run(
        _call(
            handler,
            lambda ss: ss.recommend(Identifier("semanticscholar", "abc"), limit=limit),
        )
    )
    assert seen[0].url.params["limit"] == str(limit)


@pytest.mark.parametrize("limit", [0, 501, -1, True, False, "10", 10.0, None])
def test_invalid_recommend_limit_is_rejected_before_io(limit: Any) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"recommendedPapers": []})

    with pytest.raises(SemanticScholarError):
        asyncio.run(
            _call(
                handler,
                lambda ss: ss.recommend(
                    Identifier("semanticscholar", "abc"), limit=limit
                ),
            )
        )
    assert calls == 0


@pytest.mark.parametrize(
    ("identifier", "expected_path"),
    [
        (
            Identifier("semanticscholar", "abc123"),
            "/recommendations/v1/papers/forpaper/abc123",
        ),
        (
            Identifier("semanticscholar", "../secret"),
            "/recommendations/v1/papers/forpaper/%2E%2E/secret",
        ),
        (
            Identifier("semanticscholar", "a/./b/.."),
            "/recommendations/v1/papers/forpaper/a/%2E/b/%2E%2E",
        ),
        (
            Identifier("corpusid", "12345"),
            "/recommendations/v1/papers/forpaper/CorpusId:12345",
        ),
        (
            Identifier("corpusid", " 0042 "),
            "/recommendations/v1/papers/forpaper/CorpusId:42",
        ),
        (
            Identifier("doi", "10.1000/A+B?x=1#frag"),
            "/recommendations/v1/papers/forpaper/DOI:10.1000/a%2Bb%3Fx%3D1%23frag",
        ),
        (
            Identifier("doi", "https://doi.org/10.1000/A%2Fb?download=1#frag"),
            "/recommendations/v1/papers/forpaper/DOI:10.1000/a/b",
        ),
        (
            Identifier("doi", "10.1000/\u00c4BC"),
            "/recommendations/v1/papers/forpaper/DOI:10.1000/%C3%84bc",
        ),
        (
            Identifier("doi", "10.1000/./a/../b"),
            "/recommendations/v1/papers/forpaper/DOI:10.1000/%2E/a/%2E%2E/b",
        ),
        (
            Identifier("doi", "10.1000/a.b/.."),
            "/recommendations/v1/papers/forpaper/DOI:10.1000/a.b/%2E%2E",
        ),
        (
            Identifier("arxiv", "math.CA/0611800v2"),
            "/recommendations/v1/papers/forpaper/ARXIV:math/0611800v2",
        ),
        (
            Identifier("arxiv", "https://arxiv.org/abs/2301.12345v3"),
            "/recommendations/v1/papers/forpaper/ARXIV:2301.12345v3",
        ),
        (
            Identifier("arxiv", "hep-th/9901001"),
            "/recommendations/v1/papers/forpaper/ARXIV:hep-th/9901001",
        ),
    ],
)
def test_recommend_path_encoding_and_identifier_forms(
    identifier: Identifier, expected_path: str
) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"recommendedPapers": []})

    result = asyncio.run(_call(handler, lambda ss: ss.recommend(identifier)))
    assert result == ()
    assert seen[0].url.raw_path.decode().partition("?")[0] == expected_path
    assert seen[0].url.params["fields"] == _FIELDS


@pytest.mark.parametrize(
    "identifier",
    [
        Identifier("pmid", "123"),
        Identifier("openreview", "Forum-XYZ"),
        Identifier(" ", "x"),
        Identifier("doi", "10.1000"),
        Identifier("doi", ""),
        Identifier("arxiv", "bad"),
        Identifier("arxiv", "arXiv:"),
        Identifier("corpusid", ""),
        Identifier("corpusid", "   "),
        Identifier("corpusid", "12a"),
        Identifier("corpusid", "-12"),
        Identifier("corpusid", "1.2"),
        Identifier("corpusid", "12 3"),
        Identifier("corpusid", "0"),
        Identifier("corpusid", "\u0661\u0662\u0663"),
        Identifier("semanticscholar", ""),
        Identifier("semanticscholar", "   "),
    ],
)
def test_invalid_identifiers_are_rejected_before_io(
    identifier: Identifier,
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"recommendedPapers": []})

    async def main() -> None:
        await _expect_error(_call(handler, lambda ss: ss.recommend(identifier)))
        await _expect_error(
            _call(
                handler,
                lambda ss: ss.enrich([Identifier("semanticscholar", "ok"), identifier]),
            )
        )

    asyncio.run(main())
    assert calls == 0


def test_recommend_empty_list_returns_empty_tuple() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"recommendedPapers": []})

    result = asyncio.run(
        _call(
            handler,
            lambda ss: ss.recommend(Identifier("semanticscholar", "abc")),
        )
    )
    assert result == ()


def test_recommend_returns_candidates_in_provider_order_with_complete_mapping() -> None:
    rich = _rich_paper()
    second = _paper(
        paper_id="P2",
        corpusId=None,
        externalIds=None,
        title="Second paper",
        url=None,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"recommendedPapers": [rich, second]})

    candidates = asyncio.run(
        _call(
            handler,
            lambda ss: ss.recommend(Identifier("semanticscholar", "P1")),
        )
    )
    assert len(candidates) == 2
    _assert_rich_candidate(candidates[0])
    assert candidates[1].title == "Second paper"
    assert candidates[1].identifiers == (Identifier("semanticscholar", "P2"),)
    assert candidates[1].source == SourceSnapshot(
        provider="semanticscholar",
        metadata={"venue": "Proceedings of Graphs"},
        url=None,
        pdf_locations=(),
    )


def test_recommend_does_not_attach_requested_identifier_alias() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "recommendedPapers": [
                    _paper(
                        paper_id="actual",
                        corpusId=None,
                        externalIds=None,
                        url="https://www.semanticscholar.org/paper/actual",
                    )
                ]
            },
        )

    [candidate] = asyncio.run(
        _call(
            handler,
            lambda ss: ss.recommend(Identifier("corpusid", "999")),
        )
    )
    assert candidate.identifiers == (Identifier("semanticscholar", "actual"),)


@pytest.mark.parametrize(
    "body",
    [
        b"not json SECRET test-key",
        b"null",
        [],
        {},
        "text",
        {"recommendedPapers": None},
        {"recommendedPapers": {}},
        {"recommendedPapers": ["not a paper"]},
        {"recommendedPapers": [None]},
        {"recommendedPapers": [{}]},
        {"recommendedPapers": [{"paperId": "   "}]},
        {"recommendedPapers": [{"paperId": 123}]},
        {"recommendedPapers": [_paper(), 5]},
    ],
)
def test_malformed_recommendation_response_is_rejected(body: Any) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if isinstance(body, bytes):
            return httpx.Response(200, content=body)
        return httpx.Response(200, json=body)

    with pytest.raises(SemanticScholarError) as excinfo:
        asyncio.run(
            _call(
                handler,
                lambda ss: ss.recommend(Identifier("semanticscholar", "abc")),
            )
        )
    assert calls == 1
    assert "SECRET" not in str(excinfo.value)
    assert "test-key" not in str(excinfo.value)


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (
            "https://www.semanticscholar.org/paper/P1",
            "https://www.semanticscholar.org/paper/P1",
        ),
        (
            "https://semanticscholar.org/paper/P1",
            "https://semanticscholar.org/paper/P1",
        ),
        (
            "http://api.semanticscholar.org/paper/P1",
            "http://api.semanticscholar.org/paper/P1",
        ),
        (
            "https://www.semanticscholar.org/paper/",
            "https://www.semanticscholar.org/paper/",
        ),
        (None, None),
        ("", None),
        ("   ", None),
        (123, None),
        ("https://example.org/paper/P1", None),
        ("https://notsemanticscholar.org/paper/P1", None),
        ("https://semanticscholar.org.evil.org/paper/P1", None),
        ("https://user:secret@semanticscholar.org/paper/P1", None),
        ("https://www.semanticscholar.org:443/paper/P1", None),
        ("https://www.semanticscholar.org/paper/P1?x=1", None),
        ("https://www.semanticscholar.org/paper/P1#frag", None),
        ("https://www.semanticscholar.org/abs/P1", None),
        ("https://www.semanticscholar.org/paper", None),
        ("ftp://www.semanticscholar.org/paper/P1", None),
        ("/paper/P1", None),
    ],
)
def test_source_url_requires_semanticscholar_paper_url(
    url: Any, expected: str | None
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"recommendedPapers": [_paper(url=url)]})

    [candidate] = asyncio.run(
        _call(
            handler,
            lambda ss: ss.recommend(Identifier("semanticscholar", "abc")),
        )
    )
    assert candidate.source is not None
    assert candidate.source.url == expected


@pytest.mark.parametrize(
    ("overrides", "expected_metadata"),
    [
        (
            {
                "publicationVenue": {"name": "PV"},
                "journal": {"name": "J"},
                "venue": "V",
            },
            {"venue": "PV"},
        ),
        (
            {
                "publicationVenue": {"name": "  "},
                "journal": {"name": "J"},
                "venue": "V",
            },
            {"venue": "J"},
        ),
        (
            {"publicationVenue": None, "journal": {"name": ""}, "venue": "V"},
            {"venue": "V"},
        ),
        ({"publicationVenue": "PV", "journal": "J", "venue": 42}, {}),
        (
            {
                "publicationVenue": {"name": 123},
                "journal": {"name": "  "},
                "venue": "  ",
            },
            {},
        ),
        (
            {"publicationVenue": None, "journal": None, "venue": None},
            {},
        ),
    ],
)
def test_venue_priority_and_absent_metadata(
    overrides: dict[str, Any], expected_metadata: dict[str, object]
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"recommendedPapers": [_paper(**overrides)]})

    [candidate] = asyncio.run(
        _call(
            handler,
            lambda ss: ss.recommend(Identifier("semanticscholar", "abc")),
        )
    )
    assert candidate.source is not None
    assert candidate.source.provider == "semanticscholar"
    assert candidate.source.metadata == expected_metadata
    assert candidate.source.pdf_locations == ()


def test_sparse_paper_omits_unknown_fields_and_uses_year_fallback() -> None:
    paper = {
        "paperId": "S1",
        "corpusId": None,
        "externalIds": None,
        "title": "   ",
        "abstract": None,
        "authors": None,
        "year": 2019,
        "publicationDate": "  ",
        "venue": None,
        "publicationVenue": None,
        "journal": None,
        "url": None,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"recommendedPapers": [paper]})

    [candidate] = asyncio.run(
        _call(
            handler,
            lambda ss: ss.recommend(Identifier("semanticscholar", "S1")),
        )
    )
    assert candidate.identifiers == (Identifier("semanticscholar", "S1"),)
    assert candidate.title is None
    assert candidate.abstract is None
    assert candidate.authors == ()
    assert candidate.published == "2019"
    assert candidate.source is not None
    assert candidate.source.metadata == {}
    assert candidate.source.url is None
    assert candidate.source.pdf_locations == ()


@pytest.mark.parametrize(
    ("overrides", "expected_published"),
    [
        ({"publicationDate": "2024-05-06", "year": 1999}, "2024-05-06"),
        ({"publicationDate": "  ", "year": 2020}, "2020"),
        ({"publicationDate": None, "year": True}, None),
        ({"publicationDate": None, "year": 0}, None),
        ({"publicationDate": None, "year": -5}, None),
        ({"publicationDate": None, "year": "2020"}, None),
        ({"publicationDate": None, "year": 2020.0}, None),
    ],
)
def test_published_date_and_year_fallback(
    overrides: dict[str, Any], expected_published: str | None
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"recommendedPapers": [_paper(**overrides)]})

    [candidate] = asyncio.run(
        _call(
            handler,
            lambda ss: ss.recommend(Identifier("semanticscholar", "abc")),
        )
    )
    assert candidate.published == expected_published


@pytest.mark.parametrize(
    ("overrides", "expected_identifiers"),
    [
        (
            {
                "corpusId": 0,
                "externalIds": {
                    "CorpusId": "456",
                    "DOI": "not-a-doi",
                    "ArXiv": "bad",
                    "MAG": "1",
                },
            },
            (
                Identifier("semanticscholar", "P1"),
                Identifier("corpusid", "456"),
            ),
        ),
        (
            {
                "corpusId": 123,
                "externalIds": {
                    "CorpusId": 123,
                    "DOI": "10.1000/A",
                    "ArXiv": "2301.12345v2",
                },
            },
            (
                Identifier("semanticscholar", "P1"),
                Identifier("corpusid", "123"),
                Identifier("doi", "10.1000/a"),
                Identifier("arxiv", "2301.12345v2"),
            ),
        ),
        (
            {
                "corpusId": True,
                "externalIds": {"CorpusId": True, "DOI": "10.1000/B"},
            },
            (
                Identifier("semanticscholar", "P1"),
                Identifier("doi", "10.1000/b"),
            ),
        ),
        (
            {"corpusId": "123", "externalIds": {"CorpusId": "0456"}},
            (
                Identifier("semanticscholar", "P1"),
                Identifier("corpusid", "456"),
            ),
        ),
        (
            {"corpusId": -1, "externalIds": {"CorpusId": 0}},
            (Identifier("semanticscholar", "P1"),),
        ),
        (
            {"corpusId": 12.0, "externalIds": {"CorpusId": "12.3"}},
            (Identifier("semanticscholar", "P1"),),
        ),
        (
            {"corpusId": 9, "externalIds": []},
            (
                Identifier("semanticscholar", "P1"),
                Identifier("corpusid", "9"),
            ),
        ),
    ],
)
def test_identifiers_are_deduplicated_and_invalid_values_ignored(
    overrides: dict[str, Any],
    expected_identifiers: tuple[Identifier, ...],
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"recommendedPapers": [_paper(paper_id="P1", **overrides)]},
        )

    [candidate] = asyncio.run(
        _call(
            handler,
            lambda ss: ss.recommend(Identifier("semanticscholar", "P1")),
        )
    )
    assert candidate.identifiers == expected_identifiers


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_recommend_retries_eligible_statuses(
    status: int, clock: MockClock, jitter: None
) -> None:
    attempts: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        if len(attempts) == 1:
            return httpx.Response(status)
        return httpx.Response(200, json={"recommendedPapers": [_paper()]})

    candidates = asyncio.run(
        _call(
            handler,
            lambda ss: ss.recommend(Identifier("semanticscholar", "abc")),
        )
    )
    assert len(candidates) == 1
    assert len(attempts) == 2
    assert clock.now - 1000.0 == pytest.approx(1.0)


def test_recommend_honours_retry_after_on_429(clock: MockClock, jitter: None) -> None:
    starts: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        starts.append(clock.now)
        if len(starts) == 1:
            return httpx.Response(429, headers={"retry-after": "2"})
        return httpx.Response(200, json={"recommendedPapers": [_paper()]})

    candidates = asyncio.run(
        _call(
            handler,
            lambda ss: ss.recommend(Identifier("semanticscholar", "abc")),
        )
    )
    assert len(candidates) == 1
    assert starts == pytest.approx([1000.0, 1002.0])
    assert clock.sleeps == [2.0]


def test_recommend_retries_transient_transport_error(
    clock: MockClock, jitter: None
) -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ConnectError("SECRET test-key https://internal.example/")
        return httpx.Response(200, json={"recommendedPapers": [_paper()]})

    candidates = asyncio.run(
        _call(
            handler,
            lambda ss: ss.recommend(Identifier("semanticscholar", "abc")),
        )
    )
    assert len(candidates) == 1
    assert attempts == 2


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_recommend_non_retryable_statuses_are_errors_without_response_leaks(
    status: int,
) -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            status,
            headers={"location": "https://elsewhere.example/"},
            content=b"SECRET test-key https://internal.example/",
        )

    with pytest.raises(SemanticScholarError) as excinfo:
        asyncio.run(
            _call(
                handler,
                lambda ss: ss.recommend(Identifier("semanticscholar", "abc")),
            )
        )
    assert attempts == 1
    message = str(excinfo.value)
    assert message == f"Semantic Scholar request failed with HTTP status {status}"
    assert "SECRET" not in message
    assert "test-key" not in message
    assert "https://" not in message
    assert excinfo.value.__cause__ is None


def test_recommend_exhausted_retry_hides_response_body(
    clock: MockClock, jitter: None
) -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(503, content=b"SECRET test-key https://internal.example/")

    with pytest.raises(SemanticScholarError) as excinfo:
        asyncio.run(
            _call(
                handler,
                lambda ss: ss.recommend(Identifier("semanticscholar", "abc")),
            )
        )
    assert attempts == 2
    message = str(excinfo.value)
    assert message == "Semantic Scholar request failed with HTTP status 503"
    assert "SECRET" not in message
    assert "test-key" not in message
    assert "https://" not in message
    assert excinfo.value.__cause__ is None


def test_recommend_transport_error_exhausted_hides_details(
    clock: MockClock, jitter: None
) -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ConnectError("SECRET test-key https://internal.example/")

    with pytest.raises(SemanticScholarError) as excinfo:
        asyncio.run(
            _call(
                handler,
                lambda ss: ss.recommend(Identifier("semanticscholar", "abc")),
            )
        )
    assert attempts == 2
    message = str(excinfo.value)
    assert "ConnectError" in message
    assert "SECRET" not in message
    assert "test-key" not in message
    assert "https://" not in message
    assert excinfo.value.__cause__ is None


def test_recommend_timeout_maps_without_leaking() -> None:
    attempts = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        await _REAL_SLEEP(1.0)
        return httpx.Response(200, json={"recommendedPapers": []})

    async def main() -> None:
        await _call(
            handler,
            lambda ss: ss.recommend(Identifier("semanticscholar", "abc")),
            total_timeout=0.05,
        )

    with pytest.raises(SemanticScholarError) as excinfo:
        asyncio.run(main())
    assert attempts == 1
    message = str(excinfo.value)
    assert "timed out" in message.lower()
    assert "test-key" not in message
    assert excinfo.value.__cause__ is None


def test_one_quota_paces_recommend_retry_and_chunked_batch(
    clock: MockClock, jitter: None
) -> None:
    starts: list[float] = []
    get_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal get_calls
        starts.append(clock.now)
        if request.method == "GET":
            get_calls += 1
            if get_calls == 1:
                return httpx.Response(500)
            return httpx.Response(200, json={"recommendedPapers": []})
        ids = json.loads(request.content)["ids"]
        return httpx.Response(
            200,
            json=[
                _paper(paper_id=f"P{index}", corpusId=None, externalIds=None)
                for index in range(len(ids))
            ],
        )

    identifiers = [Identifier("semanticscholar", f"S{i}") for i in range(501)]

    async def main() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            semantic_scholar = SemanticScholar(HTTPClient(client), api_key="test-key")
            assert (
                await semantic_scholar.recommend(Identifier("semanticscholar", "seed"))
                == ()
            )
            enriched = await semantic_scholar.enrich(identifiers)
            assert len(enriched) == 501

    asyncio.run(main())
    assert starts == pytest.approx([1000.0, 1001.0, 1002.0, 1003.0])


def test_enrich_empty_sequence_returns_empty_without_io() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=[])

    result = asyncio.run(_call(handler, lambda ss: ss.enrich([])))
    assert result == ()
    assert calls == 0


def test_enrich_chunks_500_preserves_order_and_nulls() -> None:
    identifiers = [
        Identifier("doi", "10.1000/One"),
        Identifier("arxiv", "math.CA/0611800v2"),
        Identifier("corpusid", "42"),
        Identifier("semanticscholar", "abc123"),
    ] + [Identifier("semanticscholar", f"S{i}") for i in range(497)]
    seen: list[tuple[httpx.Request, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append((request, body))
        ids = body["ids"]
        if len(seen) == 1:
            return httpx.Response(
                200,
                json=[
                    None
                    if index == 1
                    else _paper(paper_id=f"R{index}", corpusId=None, externalIds=None)
                    for index in range(len(ids))
                ],
            )
        return httpx.Response(
            200,
            json=[_paper(paper_id="last", corpusId=None, externalIds=None)],
        )

    results = asyncio.run(_call(handler, lambda ss: ss.enrich(identifiers)))
    assert len(seen) == 2
    first_request, first_body = seen[0]
    second_request, second_body = seen[1]
    for request in (first_request, second_request):
        assert request.method == "POST"
        assert (
            request.url.scheme,
            request.url.host,
            request.url.port,
            request.url.path,
        ) == (
            "https",
            "api.semanticscholar.org",
            None,
            "/graph/v1/paper/batch",
        )
        assert set(request.url.params.keys()) == {"fields"}
        assert request.url.params["fields"] == _FIELDS
        assert request.headers["accept"] == "application/json"
        assert request.headers["x-api-key"] == "test-key"
        assert "test-key" not in request.content.decode()
    assert first_body == {
        "ids": [
            "DOI:10.1000/one",
            "ARXIV:math/0611800v2",
            "CorpusId:42",
            "abc123",
            *[f"S{i}" for i in range(496)],
        ]
    }
    assert second_body == {"ids": ["S496"]}
    assert len(results) == 501
    assert results[0] is not None
    assert results[0].identifiers == (Identifier("semanticscholar", "R0"),)
    assert results[1] is None
    assert results[2] is not None
    assert results[2].identifiers == (Identifier("semanticscholar", "R2"),)
    assert results[499] is not None
    assert results[499].identifiers == (Identifier("semanticscholar", "R499"),)
    assert results[500] is not None
    assert results[500].identifiers == (Identifier("semanticscholar", "last"),)


def test_enrich_maps_full_metadata_and_null_items() -> None:
    seen_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_bodies.append(json.loads(request.content))
        return httpx.Response(200, json=[_rich_paper(), None])

    results = asyncio.run(
        _call(
            handler,
            lambda ss: ss.enrich(
                [
                    Identifier("semanticscholar", "P1"),
                    Identifier("semanticscholar", "missing"),
                ]
            ),
        )
    )
    assert seen_bodies == [{"ids": ["P1", "missing"]}]
    _assert_rich_candidate(results[0])
    assert results[1] is None


def test_enrich_preserves_duplicate_inputs_without_merging() -> None:
    seen_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            json=[
                _paper(paper_id="first-result", corpusId=None, externalIds=None),
                None,
            ],
        )

    results = asyncio.run(
        _call(
            handler,
            lambda ss: ss.enrich(
                [
                    Identifier("semanticscholar", "dup"),
                    Identifier("semanticscholar", "dup"),
                ]
            ),
        )
    )
    assert seen_bodies == [{"ids": ["dup", "dup"]}]
    assert len(results) == 2
    assert results[0] is not None
    assert results[0].identifiers == (Identifier("semanticscholar", "first-result"),)
    assert results[1] is None


@pytest.mark.parametrize(
    "body",
    [
        b"not json SECRET test-key",
        b"null",
        {},
        "x",
        [],
        [_paper()],
        [_paper(), _paper(), _paper()],
        [123, None],
        [[], None],
        [True, None],
        ["x", None],
        [{"title": "no id"}, None],
        [{"paperId": "   "}, None],
        [{"paperId": 123}, None],
    ],
)
def test_malformed_batch_response_is_rejected(body: Any) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if isinstance(body, bytes):
            return httpx.Response(200, content=body)
        return httpx.Response(200, json=body)

    with pytest.raises(SemanticScholarError) as excinfo:
        asyncio.run(
            _call(
                handler,
                lambda ss: ss.enrich(
                    [
                        Identifier("semanticscholar", "A"),
                        Identifier("semanticscholar", "B"),
                    ]
                ),
            )
        )
    assert calls == 1
    assert "SECRET" not in str(excinfo.value)
    assert "test-key" not in str(excinfo.value)


def test_enrich_second_chunk_failure_raises_without_partial_result() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            ids = json.loads(request.content)["ids"]
            return httpx.Response(200, json=[None] * len(ids))
        return httpx.Response(400, content=b"SECRET test-key")

    identifiers = [Identifier("semanticscholar", f"S{i}") for i in range(501)]
    with pytest.raises(SemanticScholarError) as excinfo:
        asyncio.run(_call(handler, lambda ss: ss.enrich(identifiers)))
    assert calls == 2
    assert str(excinfo.value) == "Semantic Scholar request failed with HTTP status 400"
    assert "SECRET" not in str(excinfo.value)


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_batch_post_is_not_replayed_on_retryable_status(
    status: int, clock: MockClock, jitter: None
) -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            status,
            headers={"retry-after": "30"},
            content=b"SECRET test-key https://internal.example/",
        )

    with pytest.raises(SemanticScholarError) as excinfo:
        asyncio.run(
            _call(
                handler,
                lambda ss: ss.enrich([Identifier("semanticscholar", "A")]),
                max_attempts=3,
            )
        )
    assert attempts == 1
    message = str(excinfo.value)
    assert message == f"Semantic Scholar request failed with HTTP status {status}"
    assert "SECRET" not in message
    assert "test-key" not in message
    assert "https://" not in message
    assert excinfo.value.__cause__ is None


def test_batch_post_is_not_replayed_on_transport_error(
    clock: MockClock, jitter: None
) -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ConnectError("SECRET test-key https://internal.example/")

    with pytest.raises(SemanticScholarError) as excinfo:
        asyncio.run(
            _call(
                handler,
                lambda ss: ss.enrich([Identifier("semanticscholar", "A")]),
                max_attempts=3,
            )
        )
    assert attempts == 1
    message = str(excinfo.value)
    assert "ConnectError" in message
    assert "SECRET" not in message
    assert "test-key" not in message
    assert "https://" not in message
    assert excinfo.value.__cause__ is None


def test_batch_post_timeout_maps_and_does_not_replay() -> None:
    attempts = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        await _REAL_SLEEP(1.0)
        return httpx.Response(200, json=[])

    async def main() -> None:
        await _call(
            handler,
            lambda ss: ss.enrich([Identifier("semanticscholar", "A")]),
            max_attempts=3,
            total_timeout=0.05,
        )

    with pytest.raises(SemanticScholarError) as excinfo:
        asyncio.run(main())
    assert attempts == 1
    message = str(excinfo.value)
    assert "timed out" in message.lower()
    assert "test-key" not in message
    assert excinfo.value.__cause__ is None


def test_batch_429_retry_after_defers_shared_quota(
    clock: MockClock, jitter: None
) -> None:
    starts: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        starts.append(clock.now)
        if request.method == "POST":
            return httpx.Response(
                429,
                headers={"retry-after": "5"},
                content=b"SECRET test-key https://internal.example/",
            )
        return httpx.Response(200, json={"recommendedPapers": []})

    async def main() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            semantic_scholar = SemanticScholar(
                HTTPClient(client, max_attempts=3), api_key="test-key"
            )
            with pytest.raises(SemanticScholarError) as excinfo:
                await semantic_scholar.enrich([Identifier("semanticscholar", "A")])
            message = str(excinfo.value)
            assert message == ("Semantic Scholar request failed with HTTP status 429")
            assert "SECRET" not in message
            assert "test-key" not in message
            await semantic_scholar.recommend(Identifier("semanticscholar", "B"))

    asyncio.run(main())
    assert starts == pytest.approx([1000.0, 1005.0])
    assert clock.sleeps == [5.0]


def test_realistic_recommendation_response_maps_complete_candidate() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_REAL_RESPONSE)

    [candidate] = asyncio.run(
        _call(
            handler,
            lambda ss: ss.recommend(Identifier("doi", "10.18653/v1/N18-3011")),
        )
    )
    assert len(seen) == 1
    assert seen[0].url.raw_path.decode().partition("?")[0] == (
        "/recommendations/v1/papers/forpaper/DOI:10.18653/v1/n18-3011"
    )
    assert candidate.identifiers == (
        Identifier("semanticscholar", "649def34f8be52c8b66281af98ae884c09aef38b"),
        Identifier("corpusid", "29934048"),
        Identifier("doi", "10.18653/v1/n18-3011"),
        Identifier("arxiv", "1805.02262"),
    )
    assert candidate.title == (
        "Construction of the Literature Graph in Semantic Scholar"
    )
    assert candidate.abstract == (
        "We describe a deployed scalable system for organizing published "
        "scientific literature into a heterogeneous graph."
    )
    assert candidate.authors == ("Waleed Ammar", "Dirk Groeneveld")
    assert candidate.published == "2018-05-01"
    source = candidate.source
    assert source is not None
    assert source.provider == "semanticscholar"
    assert source.url == (
        "https://www.semanticscholar.org/paper/649def34f8be52c8b66281af98ae884c09aef38b"
    )
    assert source.pdf_locations == ()
    assert source.metadata == {"venue": "Proceedings of NAACL-HLT"}
    assert "publication_status" not in source.metadata
    assert "peer_review_status" not in source.metadata
    assert isinstance(candidate, Candidate)


def test_recommended_candidate_ingests_with_reported_identifiers(
    storage: Storage,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_REAL_RESPONSE)

    [candidate] = asyncio.run(
        _call(
            handler,
            lambda ss: ss.recommend(
                Identifier(
                    "semanticscholar",
                    "649def34f8be52c8b66281af98ae884c09aef38b",
                )
            ),
        )
    )
    tasks = AsyncMock(spec_set=ModelTasks)
    [paper_id] = Library(storage, tasks).ingest([candidate])
    assert tasks.mock_calls == []
    assert set(storage.identifiers(paper_id)) == {
        Identifier("semanticscholar", "649def34f8be52c8b66281af98ae884c09aef38b"),
        Identifier("corpusid", "29934048"),
        Identifier("doi", "10.18653/v1/n18-3011"),
        Identifier("arxiv", "1805.02262"),
        Identifier("doi", "10.48550/arxiv.1805.02262"),
    }
