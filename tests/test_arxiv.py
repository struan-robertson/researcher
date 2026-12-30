import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import FrozenInstanceError
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from researcher import http
from researcher.arxiv import ArXiv, ArXivError, ArXivPage
from researcher.http import HTTPClient
from researcher.library import Library
from researcher.storage import Identifier, Storage
from researcher.tasks import ModelTasks

_REAL_SLEEP = asyncio.sleep

_ATOM_NS = "http://www.w3.org/2005/Atom"
_OPENSEARCH_NS = "http://a9.com/-/spec/opensearch/1.1/"
_ARXIV_NS = "http://arxiv.org/schemas/atom"

_REAL_FEED = """<?xml version='1.0' encoding='UTF-8'?>
<feed xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/" xmlns:arxiv="http://arxiv.org/schemas/atom" xmlns="http://www.w3.org/2005/Atom">
  <id>https://arxiv.org/api/O+2bijSiXF5tyhBRCAFsb8AuMKE</id>
  <title>arXiv Query: search_query=&amp;id_list=0704.0001&amp;start=0&amp;max_results=1</title>
  <updated>2026-12-30T14:50:29Z</updated>
  <link href="https://arxiv.org/api/query?search_query=&amp;start=0&amp;max_results=1&amp;id_list=0704.0001" type="application/atom+xml"/>
  <opensearch:itemsPerPage>1</opensearch:itemsPerPage>
  <opensearch:totalResults>1</opensearch:totalResults>
  <opensearch:startIndex>0</opensearch:startIndex>
  <entry>
    <id>http://arxiv.org/abs/0704.0001v2</id>
    <title>Calculation of prompt diphoton production cross sections at Tevatron and LHC energies</title>
    <updated>2007-07-24T20:10:27Z</updated>
    <link href="https://arxiv.org/abs/0704.0001v2" rel="alternate" type="text/html"/>
    <link href="https://arxiv.org/pdf/0704.0001v2" rel="related" type="application/pdf" title="pdf"/>
    <summary>  A fully differential calculation in perturbative quantum chromodynamics is presented for the production of massive photon pairs at hadron colliders. All next-to-leading order perturbative contributions from quark-antiquark, gluon-(anti)quark, and gluon-gluon subprocesses are included, as well as all-orders resummation of initial-state gluon radiation valid at next-to-next-to-leading logarithmic accuracy. The region of phase space is specified in which the calculation is most reliable. Good agreement is demonstrated with data from the Fermilab Tevatron, and predictions are made for more detailed tests with CDF and DO data. Predictions are shown for distributions of diphoton pairs produced at the energy of the Large Hadron Collider (LHC). Distributions of the diphoton pairs from the decay of a Higgs boson are contrasted with those produced from QCD processes at the LHC, showing that enhanced sensitivity to the signal can be obtained with judicious selection of events.</summary>
    <category term="hep-ph" scheme="http://arxiv.org/schemas/atom"/>
    <published>2007-04-02T19:18:42Z</published>
    <arxiv:comment>37 pages, 15 figures; published version</arxiv:comment>
    <arxiv:primary_category term="hep-ph"/>
    <arxiv:journal_ref>Phys.Rev.D76:013009,2007</arxiv:journal_ref>
    <author>
      <name>C. Balázs</name>
    </author>
    <author>
      <name>E. L. Berger</name>
    </author>
    <author>
      <name>P. M. Nadolsky</name>
    </author>
    <author>
      <name>C. -P. Yuan</name>
    </author>
    <arxiv:doi>10.1103/PhysRevD.76.013009</arxiv:doi>
    <link rel="related" href="https://doi.org/10.1103/PhysRevD.76.013009" title="doi"/>
  </entry>
</feed>
"""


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


def _feed(
    entries: list[str] | tuple[str, ...] = (),
    *,
    total: int | None = None,
    start: int = 0,
    local_namespaces: bool = False,
    extra: str = "",
) -> str:
    count = len(entries) if total is None else total
    if local_namespaces:
        root_attrs = f'xmlns="{_ATOM_NS}"'
        counts = (
            f'<opensearch:totalResults xmlns:opensearch="{_OPENSEARCH_NS}">'
            f"{count}</opensearch:totalResults>"
            f'<opensearch:startIndex xmlns:opensearch="{_OPENSEARCH_NS}">'
            f"{start}</opensearch:startIndex>"
        )
    else:
        root_attrs = (
            f'xmlns="{_ATOM_NS}" xmlns:opensearch="{_OPENSEARCH_NS}" '
            f'xmlns:arxiv="{_ARXIV_NS}"'
        )
        counts = (
            f"<opensearch:totalResults>{count}</opensearch:totalResults>"
            f"<opensearch:startIndex>{start}</opensearch:startIndex>"
        )
    return (
        f"<feed {root_attrs}><title>arXiv Query</title>{counts}{extra}"
        f"{''.join(entries)}</feed>"
    )


def _entry(
    *,
    entry_id: str | None = "http://arxiv.org/abs/2301.12345v2",
    title: str | None = "Graph methods",
    summary: str | None = "An abstract.",
    authors: tuple[str | None, ...] | None = ("Ada Lovelace",),
    published: str | None = "2023-01-02T03:04:05Z",
    updated: str | None = "2024-02-03T04:05:06Z",
    doi: str | None = None,
    links: tuple[str, ...] = (),
    extra: str = "",
) -> str:
    parts: list[str] = []
    if entry_id is not None:
        parts.append(f"<id>{entry_id}</id>")
    if title is not None:
        parts.append(f"<title>{title}</title>")
    if updated is not None:
        parts.append(f"<updated>{updated}</updated>")
    parts.extend(links)
    if summary is not None:
        parts.append(f"<summary>{summary}</summary>")
    if published is not None:
        parts.append(f"<published>{published}</published>")
    if authors is not None:
        for name in authors:
            if name is None:
                parts.append("<author><affiliation>Somewhere</affiliation></author>")
            else:
                parts.append(f"<author><name>{name}</name></author>")
    if doi is not None:
        parts.append(f'<arxiv:doi xmlns:arxiv="{_ARXIV_NS}">{doi}</arxiv:doi>')
    if extra:
        parts.append(extra)
    return f"<entry>{''.join(parts)}</entry>"


def _link(
    href: str,
    *,
    rel: str | None = None,
    title: str | None = None,
    type_: str | None = None,
) -> str:
    attrs = [f'href="{href}"']
    if rel is not None:
        attrs.append(f'rel="{rel}"')
    if title is not None:
        attrs.append(f'title="{title}"')
    if type_ is not None:
        attrs.append(f'type="{type_}"')
    return f"<link {' '.join(attrs)}/>"


async def _call(
    handler: Callable[[httpx.Request], Any],
    action: Callable[[ArXiv], Awaitable[Any]],
    *,
    max_attempts: int = 2,
    total_timeout: float = 60.0,
) -> Any:
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        return await action(
            ArXiv(
                HTTPClient(
                    client, max_attempts=max_attempts, total_timeout=total_timeout
                )
            )
        )


async def _expect_arxiv_error(awaitable: Awaitable[Any]) -> None:
    with pytest.raises(ArXivError):
        await awaitable


def _empty_handler(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, content=_feed([], total=0, start=0).encode())


def test_search_sends_documented_get_headers_and_params() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=_feed([_entry()]).encode())

    page = asyncio.run(_call(handler, lambda arxiv: arxiv.search("graph-search")))
    assert len(seen) == 1
    request = seen[0]
    assert request.method == "GET"
    assert (
        request.url.scheme,
        request.url.host,
        request.url.port,
        request.url.path,
    ) == ("https", "export.arxiv.org", None, "/api/query")
    assert request.headers["accept"] == "application/atom+xml"
    assert request.headers["user-agent"].startswith("researcher/")
    assert "authorization" not in request.headers
    assert "mailto" not in request.url.params
    assert "api_key" not in request.url.params
    assert "key" not in request.url.params
    params = request.url.params
    assert params["search_query"] == 'all:"graph" AND all:"search"'
    assert params["start"] == "0"
    assert params["max_results"] == "100"
    raw_query = request.url.query.decode("ascii")
    assert "%22" in raw_query
    assert '"' not in raw_query
    assert page == ArXivPage(candidates=page.candidates, next_start=None)
    assert len(page.candidates) == 1


def test_search_title_uses_title_clauses() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=_feed([_entry()]).encode())

    asyncio.run(
        _call(handler, lambda arxiv: arxiv.search_title("Graph-based: methods!"))
    )
    params = seen[0].url.params
    assert params["search_query"] == 'ti:"Graph" AND ti:"based" AND ti:"methods"'
    assert params["start"] == "0"
    assert params["max_results"] == "100"


@pytest.mark.parametrize(
    ("query", "terms"),
    [
        ("graph-search", ("graph", "search")),
        ('"quoted" (parens) \\ slash', ("quoted", "parens", "slash")),
        ("AND OR ANDNOT", ("AND", "OR", "ANDNOT")),
        ("foo_bar", ("foo_bar",)),
        ("résumé café—naïve", ("résumé", "café", "naïve")),
    ],
)
def test_query_terms_are_word_extracted_and_quoted_with_explicit_and(
    query: str, terms: tuple[str, ...]
) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=_feed([], total=0, start=0).encode())

    asyncio.run(_call(handler, lambda arxiv: arxiv.search(query)))
    expected = " AND ".join(f'all:"{term}"' for term in terms)
    assert seen[0].url.params["search_query"] == expected
    assert '"' not in seen[0].url.query.decode("ascii")


@pytest.mark.parametrize(
    "value",
    ["", "   ", "\t\n", "---", '()"\\', "___", None, 7],
)
def test_blank_or_termless_search_and_title_are_rejected_without_io(
    value: Any,
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _empty_handler(request)

    async def main() -> None:
        await _call(handler, lambda arxiv: _expect_arxiv_error(arxiv.search(value)))
        await _call(
            handler, lambda arxiv: _expect_arxiv_error(arxiv.search_title(value))
        )

    asyncio.run(main())
    assert calls == 0


@pytest.mark.parametrize("start", [-1, True, False, 1.0, "0", None])
def test_invalid_start_is_rejected_without_io(start: Any) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _empty_handler(request)

    with pytest.raises(ArXivError):
        asyncio.run(_call(handler, lambda arxiv: arxiv.search("graph", start=start)))
    assert calls == 0


@pytest.mark.parametrize("per_page", [0, 101, 2000, True, False, 1.0, "10", None])
def test_invalid_per_page_is_rejected_without_io(per_page: Any) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _empty_handler(request)

    async def main() -> None:
        await _call(
            handler,
            lambda arxiv: _expect_arxiv_error(arxiv.search("graph", per_page=per_page)),
        )
        await _call(
            handler,
            lambda arxiv: _expect_arxiv_error(
                arxiv.search_title("graph", per_page=per_page)
            ),
        )

    asyncio.run(main())
    assert calls == 0


def test_documented_per_page_bounds_are_accepted() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _empty_handler(request)

    asyncio.run(_call(handler, lambda arxiv: arxiv.search("graph", per_page=1)))
    asyncio.run(_call(handler, lambda arxiv: arxiv.search("graph", per_page=100)))
    assert [request.url.params["max_results"] for request in seen] == ["1", "100"]


def test_pagination_first_middle_end_and_empty_page(clock: MockClock) -> None:
    starts: list[tuple[str, str]] = []
    entries_by_start = {
        0: [
            _entry(entry_id="http://arxiv.org/abs/2301.12345v1"),
            _entry(entry_id="http://arxiv.org/abs/2301.12346v1"),
        ],
        2: [
            _entry(entry_id="http://arxiv.org/abs/2301.12347v1"),
            _entry(entry_id="http://arxiv.org/abs/2301.12348v1"),
        ],
        4: [_entry(entry_id="http://arxiv.org/abs/2301.12349v1")],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        start = request.url.params["start"]
        starts.append((start, request.url.params["max_results"]))
        entries = entries_by_start[int(start)]
        return httpx.Response(
            200, content=_feed(entries, total=5, start=int(start)).encode()
        )

    async def main() -> tuple[ArXivPage, ArXivPage, ArXivPage]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            arxiv = ArXiv(HTTPClient(client))
            first = await arxiv.search("graph", start=0, per_page=2)
            middle = await arxiv.search("graph", start=2, per_page=2)
            end = await arxiv.search("graph", start=4, per_page=2)
            return first, middle, end

    first, middle, end = asyncio.run(main())
    assert starts == [("0", "2"), ("2", "2"), ("4", "2")]
    assert len(first.candidates) == 2 and first.next_start == 2
    assert len(middle.candidates) == 2 and middle.next_start == 4
    assert len(end.candidates) == 1 and end.next_start is None

    def empty_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_feed([], total=0, start=0).encode())

    empty_page = asyncio.run(_call(empty_handler, lambda arxiv: arxiv.search("graph")))
    assert empty_page == ArXivPage(candidates=(), next_start=None)


@pytest.mark.parametrize(
    ("start", "total", "expected"),
    [
        (0, 50000, 2),
        (29997, 50000, 29999),
        (29998, 50000, None),
        (29998, 30000, None),
        (29998, 30001, None),
    ],
)
def test_pagination_respects_total_and_documented_30000_ceiling(
    start: int, total: int, expected: int | None
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        entries = [
            _entry(entry_id="http://arxiv.org/abs/2301.12345v1"),
            _entry(entry_id="http://arxiv.org/abs/2301.12346v1"),
        ]
        return httpx.Response(
            200, content=_feed(entries, total=total, start=start).encode()
        )

    page = asyncio.run(
        _call(handler, lambda arxiv: arxiv.search("graph", start=start, per_page=2))
    )
    assert len(page.candidates) == 2
    assert page.next_start == expected


@pytest.mark.parametrize(
    "xml",
    [
        b"<feed SECRET",
        f'<not-feed xmlns="{_ATOM_NS}"/>'.encode(),
        (
            f'<feed xmlns="{_ATOM_NS}">'
            f'<opensearch:startIndex xmlns:opensearch="{_OPENSEARCH_NS}">0'
            "</opensearch:startIndex></feed>"
        ).encode(),
        (
            f'<feed xmlns="{_ATOM_NS}">'
            f'<opensearch:totalResults xmlns:opensearch="{_OPENSEARCH_NS}">0'
            "</opensearch:totalResults></feed>"
        ).encode(),
        _feed([], total=0, start=0)
        .replace(
            "<opensearch:totalResults>0</opensearch:totalResults>",
            "<opensearch:totalResults>abc</opensearch:totalResults>",
        )
        .encode(),
        _feed([], total=0, start=0)
        .replace(
            "<opensearch:totalResults>0</opensearch:totalResults>",
            "<opensearch:totalResults>-1</opensearch:totalResults>",
        )
        .encode(),
        _feed([], total=0, start=0)
        .replace(
            "<opensearch:startIndex>0</opensearch:startIndex>",
            "<opensearch:startIndex>bad</opensearch:startIndex>",
        )
        .encode(),
        _feed([_entry()], total=1, start=1).encode(),
        b"<?xml version='1.0' encoding='no-such-encoding'?><feed/>",
    ],
)
def test_malformed_feed_is_rejected_without_leaking_body(xml: bytes) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=xml)

    with pytest.raises(ArXivError) as excinfo:
        asyncio.run(_call(handler, lambda arxiv: arxiv.search("graph")))
    message = str(excinfo.value)
    assert "SECRET" not in message
    assert excinfo.value.__cause__ is None


def test_empty_page_before_known_total_is_rejected_as_incomplete() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_feed([], total=3, start=0).encode())

    with pytest.raises(ArXivError) as excinfo:
        asyncio.run(_call(handler, lambda arxiv: arxiv.search("graph")))
    assert "incomplete" in str(excinfo.value)


@pytest.mark.parametrize(("start", "total"), [(3, 3), (10, 3)])
def test_empty_page_at_or_beyond_known_total_returns_empty(
    start: int, total: int
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_feed([], total=total, start=start).encode())

    page = asyncio.run(_call(handler, lambda arxiv: arxiv.search("graph", start=start)))
    assert page == ArXivPage(candidates=(), next_start=None)


def test_short_page_before_total_continues_from_start_plus_entries() -> None:
    entries = [
        _entry(entry_id="http://arxiv.org/abs/2301.12345v1"),
        _entry(entry_id="http://arxiv.org/abs/2301.12346v1"),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_feed(entries, total=10, start=3).encode())

    page = asyncio.run(
        _call(handler, lambda arxiv: arxiv.search("graph", start=3, per_page=5))
    )
    assert len(page.candidates) == 2
    assert page.next_start == 5


def test_wrong_page_count_and_entries_beyond_total_are_rejected() -> None:
    entries = [
        _entry(entry_id="http://arxiv.org/abs/2301.12345v1"),
        _entry(entry_id="http://arxiv.org/abs/2301.12346v1"),
    ]

    def too_many(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_feed(entries, total=2, start=0).encode())

    with pytest.raises(ArXivError) as excinfo:
        asyncio.run(_call(too_many, lambda arxiv: arxiv.search("graph", per_page=1)))
    assert "malformed" in str(excinfo.value)

    def beyond_total(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_feed(entries, total=1, start=0).encode())

    with pytest.raises(ArXivError) as excinfo:
        asyncio.run(_call(beyond_total, lambda arxiv: arxiv.search("graph")))
    assert "malformed" in str(excinfo.value)


@pytest.mark.parametrize(
    "entry_xml",
    [
        (
            "<entry><id>http://arxiv.org/api/errors#incorrect_id_format_for_foo</id>"
            "<title>Error</title><summary>SECRET details</summary></entry>"
        ),
        (
            "<entry><id>http://arxiv.org/api/errors#busy</id>"
            "<title>Busy</title><summary>SECRET details</summary></entry>"
        ),
    ],
)
def test_atom_error_feed_is_rejected_with_fixed_actionable_message(
    entry_xml: str,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=f'<feed xmlns="{_ATOM_NS}">{entry_xml}</feed>'.encode()
        )

    with pytest.raises(ArXivError) as excinfo:
        asyncio.run(_call(handler, lambda arxiv: arxiv.search("graph")))
    message = str(excinfo.value)
    assert "error" in message.lower()
    assert "check" in message.lower()
    assert "SECRET" not in message
    assert excinfo.value.__cause__ is None


def test_legitimate_entry_titled_error_is_parsed_normally() -> None:
    entry = _entry(title="Error")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_feed([entry], total=1, start=0).encode())

    page = asyncio.run(_call(handler, lambda arxiv: arxiv.search("graph")))
    [candidate] = page.candidates
    assert candidate.title == "Error"


def test_real_captured_feed_maps_metadata_links_and_version() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_REAL_FEED.encode())

    page = asyncio.run(_call(handler, lambda arxiv: arxiv.search("prompt diphoton")))
    assert len(page.candidates) == 1
    assert page.next_start is None
    [candidate] = page.candidates
    assert candidate.paper_id is None
    assert candidate.identifiers == (
        Identifier("arxiv", "0704.0001v2"),
        Identifier("doi", "10.1103/physrevd.76.013009"),
    )
    assert candidate.title == (
        "Calculation of prompt diphoton production cross sections at Tevatron "
        "and LHC energies"
    )
    assert candidate.authors == (
        "C. Balázs",
        "E. L. Berger",
        "P. M. Nadolsky",
        "C. -P. Yuan",
    )
    assert candidate.abstract is not None
    assert candidate.abstract.startswith(
        "A fully differential calculation in perturbative quantum chromodynamics"
    )
    assert candidate.abstract.endswith("judicious selection of events.")
    assert "  " not in candidate.abstract and "\n" not in candidate.abstract
    assert candidate.published == "2007-04-02"
    source = candidate.source
    assert source is not None
    assert source.provider == "arxiv"
    assert source.url == "https://arxiv.org/abs/0704.0001v2"
    assert source.pdf_locations == ("https://arxiv.org/pdf/0704.0001v2",)
    assert source.metadata == {
        "version": "v2",
        "revision": "2007-07-24T20:10:27Z",
    }
    for key in (
        "publication_status",
        "peer_review_status",
        "venue",
        "comment",
        "journal_ref",
        "categories",
    ):
        assert key not in source.metadata


def test_rich_entry_maps_whitespace_doi_aliases_and_ignores_extra_fields() -> None:
    links = (
        _link("https://arxiv.org/abs/2301.12345v2", rel="alternate", type_="text/html"),
        _link(
            "https://arxiv.org/pdf/2301.12345v2",
            rel="related",
            title="pdf",
            type_="application/pdf",
        ),
        _link("https://doi.org/10.5555/Case", rel="related", title="doi"),
        _link("http://dx.doi.org/10.5555/Other_2", rel="related", title="doi"),
        _link("https://example.invalid/not-a-doi", rel="related", title="doi"),
    )
    extra = (
        '<category term="cs.CL" scheme="http://arxiv.org/schemas/atom"/>'
        f'<arxiv:journal_ref xmlns:arxiv="{_ARXIV_NS}">Journal</arxiv:journal_ref>'
        f'<arxiv:comment xmlns:arxiv="{_ARXIV_NS}">10 pages</arxiv:comment>'
    )
    entry = _entry(
        title="  Graph\n   methods\tfor search  ",
        summary="\n Abstract  line\n second ",
        authors=(" Ada\n Lovelace ", None, "Grace\tHopper", "  "),
        published="2023-01-02T03:04:05Z",
        updated=" 2024-02-03T04:05:06Z ",
        doi="10.5555/Case",
        links=links,
        extra=extra,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_feed([entry]).encode())

    page = asyncio.run(_call(handler, lambda arxiv: arxiv.search("graph")))
    [candidate] = page.candidates
    assert candidate.title == "Graph methods for search"
    assert candidate.authors == ("Ada Lovelace", "Grace Hopper")
    assert candidate.abstract == "Abstract line second"
    assert candidate.published == "2023-01-02"
    assert candidate.identifiers == (
        Identifier("arxiv", "2301.12345v2"),
        Identifier("doi", "10.5555/case"),
        Identifier("doi", "10.5555/other_2"),
    )
    source = candidate.source
    assert source is not None
    assert source.url == "https://arxiv.org/abs/2301.12345v2"
    assert source.pdf_locations == ("https://arxiv.org/pdf/2301.12345v2",)
    assert source.metadata == {
        "version": "v2",
        "revision": "2024-02-03T04:05:06Z",
    }


@pytest.mark.parametrize("local_namespaces", [False, True], ids=["root", "elements"])
def test_atom_namespaces_declared_on_root_or_elements(
    local_namespaces: bool,
) -> None:
    entry = _entry(
        doi="10.5555/Case",
        links=(
            _link("https://arxiv.org/abs/2301.12345v2", rel="alternate"),
            _link("https://arxiv.org/pdf/2301.12345v2", rel="related", title="pdf"),
        ),
    )
    content = _feed(
        [entry],
        total=1,
        start=0,
        local_namespaces=local_namespaces,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=content.encode())

    page = asyncio.run(_call(handler, lambda arxiv: arxiv.search("graph")))
    [candidate] = page.candidates
    assert Identifier("doi", "10.5555/case") in candidate.identifiers
    assert candidate.source is not None
    assert candidate.source.pdf_locations == ("https://arxiv.org/pdf/2301.12345v2",)


@pytest.mark.parametrize(
    ("raw_id", "expected"),
    [
        ("http://arxiv.org/abs/2301.12345", "2301.12345"),
        ("https://arxiv.org/abs/2301.12345v2", "2301.12345v2"),
        ("http://arxiv.org/abs/math.CA/0611800v2", "math/0611800v2"),
        ("https://arxiv.org/abs/hep-th/9901001", "hep-th/9901001"),
    ],
)
def test_valid_entry_id_forms_preserve_reported_version(
    raw_id: str, expected: str
) -> None:
    content = _feed([_entry(entry_id=raw_id, links=())], total=1, start=0)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=content.encode())

    page = asyncio.run(_call(handler, lambda arxiv: arxiv.search("graph")))
    [candidate] = page.candidates
    assert candidate.identifiers == (Identifier("arxiv", expected),)
    assert candidate.source is not None
    assert candidate.source.url is None
    assert candidate.source.pdf_locations == ()
    _, separator, suffix = expected.rpartition("v")
    if separator and suffix.isdigit():
        assert candidate.source.metadata["version"] == f"v{suffix}"
    else:
        assert "version" not in candidate.source.metadata


@pytest.mark.parametrize(
    "bad_id",
    [
        None,
        "",
        "https://evil.org/abs/2301.12345",
        "https://www.arxiv.org/abs/2301.12345",
        "https://arxiv.org/pdf/2301.12345",
        "https://arxiv.org/abs/not-an-id",
        "https://arxiv.org/abs/2301.12345v0",
        "https://arxiv.org/abs/2301.12345/extra",
        "https://user@arxiv.org/abs/2301.12345",
        "https://arxiv.org:443/abs/2301.12345",
        "ftp://arxiv.org/abs/2301.12345",
        "http://arxiv.org/abs/2301.12345?x=1",
        "http://arxiv.org/abs/2301.12345#frag",
    ],
)
def test_malformed_or_unexpected_entry_id_is_rejected(bad_id: str | None) -> None:
    content = _feed([_entry(entry_id=bad_id)], total=1, start=0)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=content.encode())

    with pytest.raises(ArXivError) as excinfo:
        asyncio.run(_call(handler, lambda arxiv: arxiv.search("graph")))
    assert "ID" in str(excinfo.value)
    assert excinfo.value.__cause__ is None


def test_sparse_entry_leaves_absent_fields_unknown_without_inventing_links() -> None:
    entry = _entry(
        entry_id="http://arxiv.org/abs/2301.12345",
        title=None,
        summary=None,
        authors=None,
        published=None,
        updated=None,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_feed([entry], total=1, start=0).encode())

    page = asyncio.run(_call(handler, lambda arxiv: arxiv.search("graph")))
    [candidate] = page.candidates
    assert candidate.identifiers == (Identifier("arxiv", "2301.12345"),)
    assert candidate.title is None
    assert candidate.authors == ()
    assert candidate.abstract is None
    assert candidate.published is None
    source = candidate.source
    assert source is not None
    assert source.provider == "arxiv"
    assert source.metadata == {}
    assert source.url is None
    assert source.pdf_locations == ()


def test_malformed_optional_entry_fields_are_ignored() -> None:
    entry = _entry(
        entry_id="http://arxiv.org/abs/2301.12345",
        title="   \n ",
        summary=" \t ",
        authors=("  ", None),
        published="2023-02-30T00:00:00Z",
        updated="not-a-timestamp",
        doi="not-a-doi",
        links=(
            _link("https://evil.org/abs/2301.12345", rel="alternate"),
            _link("ftp://arxiv.org/pdf/2301.12345", rel="related", title="pdf"),
            _link("https://example.invalid/not-a-doi", rel="related", title="doi"),
        ),
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_feed([entry], total=1, start=0).encode())

    page = asyncio.run(_call(handler, lambda arxiv: arxiv.search("graph")))
    [candidate] = page.candidates
    assert candidate.identifiers == (Identifier("arxiv", "2301.12345"),)
    assert candidate.title is None
    assert candidate.authors == ()
    assert candidate.abstract is None
    assert candidate.published is None
    source = candidate.source
    assert source is not None
    assert source.metadata == {}
    assert source.url is None
    assert source.pdf_locations == ()


def test_pdf_links_require_arxiv_host_http_no_credentials_and_exact_version() -> None:
    links = (
        _link("https://arxiv.org/pdf/2301.12345v1", rel="related", title="pdf"),
        _link("https://arxiv.org/pdf/2301.12345", rel="related", title="pdf"),
        _link("https://arxiv.org/pdf/2301.12345v2/", rel="related", title="pdf"),
        _link("https://evil.org/pdf/2301.12345v2", rel="related", title="pdf"),
        _link("https://notarxiv.org/pdf/2301.12345v2", rel="related", title="pdf"),
        _link(
            "https://arxiv.org.evil.org/pdf/2301.12345v2", rel="related", title="pdf"
        ),
        _link(
            "https://user:secret@arxiv.org/pdf/2301.12345v2", rel="related", title="pdf"
        ),
        _link("ftp://arxiv.org/pdf/2301.12345v2", rel="related", title="pdf"),
        _link("/pdf/2301.12345v2", rel="related", title="pdf"),
        _link("https://arxiv.org/abs/2301.12345v2", rel="related", title="pdf"),
        _link("https://arxiv.org/pdf/2301.12345v2", rel="related", title="other"),
        _link("https://arxiv.org/pdf/2301.12345v2", rel="related", title="pdf"),
        _link("https://export.arxiv.org/pdf/2301.12345v2", rel="related", title="pdf"),
        _link("https://arxiv.org/pdf/2301.12345v2?x=1", rel="related", title="pdf"),
        _link("https://arxiv.org/pdf/2301.12345v2#frag", rel="related", title="pdf"),
        _link(
            "http://www.arxiv.org/pdf/2301.12345v2.pdf",
            rel="related",
            title="pdf",
        ),
        _link("https://arxiv.org/pdf/2301.12345v2", rel="related", title="pdf"),
    )
    entry = _entry(entry_id="http://arxiv.org/abs/2301.12345v2", links=links)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_feed([entry], total=1, start=0).encode())

    page = asyncio.run(_call(handler, lambda arxiv: arxiv.search("graph")))
    [candidate] = page.candidates
    assert candidate.source is not None
    assert candidate.source.pdf_locations == (
        "https://arxiv.org/pdf/2301.12345v2",
        "https://export.arxiv.org/pdf/2301.12345v2",
        "http://www.arxiv.org/pdf/2301.12345v2.pdf",
    )


@pytest.mark.parametrize(
    "href",
    [
        "https://evil.org/abs/2301.12345v2",
        "https://arxiv.org/pdf/2301.12345v2",
        "https://arxiv.org/abs/not-an-id",
        "https://user:secret@arxiv.org/abs/2301.12345v2",
        "ftp://arxiv.org/abs/2301.12345v2",
        "/abs/2301.12345v2",
        "https://arxiv.org/abs/2301.12345v2?x=1",
        "https://arxiv.org/abs/2301.12345v2#frag",
    ],
)
def test_invalid_alternate_link_leaves_source_url_unknown(href: str) -> None:
    entry = _entry(links=(_link(href, rel="alternate"),))

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_feed([entry], total=1, start=0).encode())

    page = asyncio.run(_call(handler, lambda arxiv: arxiv.search("graph")))
    [candidate] = page.candidates
    assert candidate.source is not None
    assert candidate.source.url is None


def test_mismatched_alternate_link_leaves_source_url_unknown() -> None:
    entry = _entry(
        entry_id="http://arxiv.org/abs/2301.12345v2",
        links=(_link("https://arxiv.org/abs/2301.12346v2", rel="alternate"),),
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_feed([entry], total=1, start=0).encode())

    page = asyncio.run(_call(handler, lambda arxiv: arxiv.search("graph")))
    [candidate] = page.candidates
    assert candidate.source is not None
    assert candidate.source.url is None


@pytest.mark.parametrize(
    ("identifier", "expected"),
    [
        (Identifier("arxiv", "1706.03762v7"), "1706.03762v7"),
        (Identifier("arxiv", "1706.03762"), "1706.03762"),
        (Identifier("arxiv", "math.CA/0611800v2"), "math/0611800v2"),
        (
            Identifier("arxiv", "https://arxiv.org/abs/2301.12345v3"),
            "2301.12345v3",
        ),
        (Identifier("arxiv", "hep-th/9901001"), "hep-th/9901001"),
    ],
)
def test_get_work_normalises_identifiers_and_sends_id_list(
    identifier: Identifier, expected: str
) -> None:
    seen: list[httpx.Request] = []
    entry = _entry(entry_id=f"http://arxiv.org/abs/{expected}")

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=_feed([entry], total=1, start=0).encode())

    candidate = asyncio.run(_call(handler, lambda arxiv: arxiv.get_work(identifier)))
    assert candidate is not None
    request = seen[0]
    assert request.method == "GET"
    assert request.url.params["id_list"] == expected
    assert request.url.params["max_results"] == "1"
    assert candidate.identifiers == (Identifier("arxiv", expected),)
    assert candidate.source is not None
    _, separator, suffix = expected.rpartition("v")
    if separator and suffix.isdigit():
        assert candidate.source.metadata["version"] == f"v{suffix}"
    else:
        assert "version" not in candidate.source.metadata


def test_get_work_keeps_reported_version_for_unversioned_lookup() -> None:
    entry = _entry(entry_id="http://arxiv.org/abs/1706.03762v7")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_feed([entry], total=1, start=0).encode())

    candidate = asyncio.run(
        _call(handler, lambda arxiv: arxiv.get_work(Identifier("arxiv", "1706.03762")))
    )
    assert candidate is not None
    assert candidate.identifiers == (Identifier("arxiv", "1706.03762v7"),)
    assert candidate.source is not None
    assert candidate.source.metadata["version"] == "v7"


def test_get_work_empty_feed_returns_none_and_known_total_empty_is_error() -> None:
    def empty(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_feed([], total=0, start=0).encode())

    candidate = asyncio.run(
        _call(empty, lambda arxiv: arxiv.get_work(Identifier("arxiv", "1706.03762")))
    )
    assert candidate is None

    def incomplete(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_feed([], total=1, start=0).encode())

    with pytest.raises(ArXivError) as excinfo:
        asyncio.run(
            _call(
                incomplete,
                lambda arxiv: arxiv.get_work(Identifier("arxiv", "1706.03762")),
            )
        )
    assert "incomplete" in str(excinfo.value)


@pytest.mark.parametrize(
    "identifier",
    [
        Identifier("doi", "10.1000/x"),
        Identifier("openalex", "W1"),
        Identifier("pmid", "123"),
        Identifier(" ", "x"),
        Identifier("arxiv", "bad"),
        Identifier("arxiv", ""),
        Identifier("arxiv", "https://evil.org/abs/2301.12345"),
        Identifier("arxiv", 123),  # type: ignore[arg-type]
        None,
    ],
)
def test_get_work_rejects_unsupported_or_invalid_identifiers_before_io(
    identifier: Any,
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _empty_handler(request)

    with pytest.raises(ArXivError):
        asyncio.run(_call(handler, lambda arxiv: arxiv.get_work(identifier)))
    assert calls == 0


def test_get_work_rejects_error_feed_and_invalid_entry_id() -> None:
    error_feed = (
        f'<feed xmlns="{_ATOM_NS}"><entry>'
        "<id>http://arxiv.org/api/errors#not_found</id>"
        "<title>Error</title><summary>SECRET</summary></entry></feed>"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=error_feed.encode())

    with pytest.raises(ArXivError) as excinfo:
        asyncio.run(
            _call(
                handler, lambda arxiv: arxiv.get_work(Identifier("arxiv", "1234.5678"))
            )
        )
    assert "SECRET" not in str(excinfo.value)

    bad_id = _feed([_entry(entry_id="https://evil.org/abs/2301.12345")])

    def bad_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=bad_id.encode())

    with pytest.raises(ArXivError):
        asyncio.run(
            _call(
                bad_handler,
                lambda arxiv: arxiv.get_work(Identifier("arxiv", "2301.12345")),
            )
        )


def test_concurrent_requests_are_serialized_and_spaced_by_three_seconds(
    clock: MockClock,
) -> None:
    active = 0
    max_active = 0
    starts: list[float] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        starts.append(clock.now)
        for _ in range(10):
            await _REAL_SLEEP(0)
        active -= 1
        return httpx.Response(200, content=_feed([_entry()]).encode())

    async def main() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            arxiv = ArXiv(HTTPClient(client))
            pages = await asyncio.gather(
                arxiv.search("first"),
                arxiv.search("second"),
                arxiv.search("third"),
            )
            assert all(len(page.candidates) == 1 for page in pages)

    asyncio.run(main())
    assert max_active == 1
    assert starts == pytest.approx([1000.0, 1003.0, 1006.0])


def test_concurrent_call_waits_for_retry_and_spacing(
    clock: MockClock, jitter: None
) -> None:
    active = 0
    max_active = 0
    starts: list[float] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        starts.append(clock.now)
        for _ in range(10):
            await _REAL_SLEEP(0)
        active -= 1
        if len(starts) == 1:
            return httpx.Response(503)
        return httpx.Response(200, content=_feed([_entry()]).encode())

    async def main() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            arxiv = ArXiv(HTTPClient(client))
            pages = await asyncio.gather(
                arxiv.search("first"),
                arxiv.search("second"),
            )
            assert all(len(page.candidates) == 1 for page in pages)

    asyncio.run(main())
    assert max_active == 1
    assert starts == pytest.approx([1000.0, 1003.0, 1006.0])


def test_retries_and_later_requests_share_quota(clock: MockClock, jitter: None) -> None:
    starts: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        starts.append(clock.now)
        if len(starts) == 1:
            return httpx.Response(503)
        return httpx.Response(200, content=_feed([_entry()]).encode())

    async def main() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            arxiv = ArXiv(HTTPClient(client))
            await arxiv.search("first")
            await arxiv.search("second")

    asyncio.run(main())
    assert starts == pytest.approx([1000.0, 1003.0, 1006.0])


def test_server_retry_after_defers_shared_quota(clock: MockClock, jitter: None) -> None:
    starts: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        starts.append(clock.now)
        if len(starts) == 1:
            return httpx.Response(429, headers={"retry-after": "5"})
        return httpx.Response(200, content=_feed([_entry()]).encode())

    async def main() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            arxiv = ArXiv(HTTPClient(client))
            await arxiv.search("first")
            await arxiv.search("second")

    asyncio.run(main())
    assert starts == pytest.approx([1000.0, 1005.0, 1008.0])
    assert clock.sleeps == pytest.approx([5.0, 3.0])


def test_cancellation_during_retry_wait_is_preserved() -> None:
    attempts: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        return httpx.Response(503, headers={"retry-after": "30"})

    async def main() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            arxiv = ArXiv(HTTPClient(client))
            task = asyncio.create_task(arxiv.search("graph"))
            while not attempts:
                await _REAL_SLEEP(0.001)
            await _REAL_SLEEP(0.02)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await _REAL_SLEEP(0.02)
            assert len(attempts) == 1

    asyncio.run(main())


def test_cancellation_releases_the_single_flight_lock(clock: MockClock) -> None:
    started = asyncio.Event()
    attempts = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            started.set()
            await asyncio.Event().wait()
        return httpx.Response(200, content=_feed([_entry()]).encode())

    async def main() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            arxiv = ArXiv(HTTPClient(client))
            first = asyncio.create_task(arxiv.search("first"))
            await started.wait()
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            page = await asyncio.wait_for(arxiv.search("second"), timeout=1.0)
            assert len(page.candidates) == 1

    asyncio.run(main())
    assert attempts == 2


def test_request_timeout_is_bounded_and_hides_details() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        await _REAL_SLEEP(1.0)
        return httpx.Response(200, content=_feed([_entry()]).encode())

    async def main() -> None:
        await _call_slow(handler)

    with pytest.raises(ArXivError) as excinfo:
        asyncio.run(main())
    message = str(excinfo.value)
    assert "timed out" in message.lower()
    assert "SECRET" not in message
    assert excinfo.value.__cause__ is None


async def _call_slow(handler: Callable[[httpx.Request], Any]) -> None:
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        arxiv = ArXiv(HTTPClient(client, max_attempts=1, total_timeout=0.05))
        await arxiv.search("graph")


def test_transport_errors_are_bounded_retried_and_hide_details(
    clock: MockClock, jitter: None
) -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ConnectError("SECRET https://internal.example/")

    with pytest.raises(ArXivError) as excinfo:
        asyncio.run(_call(handler, lambda arxiv: arxiv.search("graph")))
    assert attempts == 2
    message = str(excinfo.value)
    assert "ConnectError" in message
    assert "SECRET" not in message
    assert "https://" not in message
    assert excinfo.value.__cause__ is None


@pytest.mark.parametrize("status", [400, 403, 404, 406, 422])
def test_non_retryable_http_statuses_hide_response_body(status: int) -> None:
    attempts: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        return httpx.Response(
            status,
            headers={"location": "https://elsewhere.example/"},
            content=b"SECRET https://internal.example/",
        )

    with pytest.raises(ArXivError) as excinfo:
        asyncio.run(_call(handler, lambda arxiv: arxiv.search("graph")))
    assert len(attempts) == 1
    message = str(excinfo.value)
    assert str(status) in message
    assert "SECRET" not in message
    assert "https://" not in message
    assert excinfo.value.__cause__ is None


@pytest.mark.parametrize("status", [429, 502, 503, 504])
def test_retryable_http_statuses_exhaust_bounded_retries_without_leaking_body(
    status: int, clock: MockClock, jitter: None
) -> None:
    attempts: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        return httpx.Response(status, content=b"SECRET https://internal.example/")

    with pytest.raises(ArXivError) as excinfo:
        asyncio.run(_call(handler, lambda arxiv: arxiv.search("graph")))
    assert len(attempts) == 2
    message = str(excinfo.value)
    assert "SECRET" not in message
    assert "https://" not in message
    assert excinfo.value.__cause__ is None


def test_library_ingest_retains_version_doi_aliases_and_source_metadata(
    storage: Storage,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_REAL_FEED.encode())

    page = asyncio.run(_call(handler, lambda arxiv: arxiv.search("prompt diphoton")))
    [candidate] = page.candidates
    tasks = AsyncMock(spec_set=ModelTasks)
    [paper_id] = Library(storage, tasks).ingest([candidate])
    assert tasks.mock_calls == []

    assert set(storage.identifiers(paper_id)) == {
        Identifier("arxiv", "0704.0001v2"),
        Identifier("arxiv", "0704.0001"),
        Identifier("doi", "10.48550/arxiv.0704.0001"),
        Identifier("doi", "10.1103/physrevd.76.013009"),
    }
    paper = storage.get_paper(paper_id)
    assert paper is not None
    assert paper.title == (
        "Calculation of prompt diphoton production cross sections at Tevatron "
        "and LHC energies"
    )
    assert paper.authors == (
        "C. Balázs",
        "E. L. Berger",
        "P. M. Nadolsky",
        "C. -P. Yuan",
    )
    assert paper.published == "2007-04-02"
    [source] = storage.paper_sources(paper_id)
    assert source.snapshot.provider == "arxiv"
    assert source.snapshot.url == "https://arxiv.org/abs/0704.0001v2"
    assert source.snapshot.pdf_locations == ("https://arxiv.org/pdf/0704.0001v2",)
    assert source.snapshot.metadata == {
        "version": "v2",
        "revision": "2007-07-24T20:10:27Z",
    }


def test_arxiv_page_is_frozen() -> None:
    page = ArXivPage(candidates=(), next_start=None)
    with pytest.raises(FrozenInstanceError):
        page.next_start = 1  # type: ignore[misc]
