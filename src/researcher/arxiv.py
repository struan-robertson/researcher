"""arXiv Atom API searches and single-work metadata lookups."""

import asyncio
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime
from urllib.parse import SplitResult, urlsplit

import httpx

from researcher.errors import UserError
from researcher.http import HTTPClient, Quota, checked_http_url
from researcher.identity import normalise_identifier
from researcher.storage import Candidate, Identifier, SourceSnapshot

QUERY_URL = "https://export.arxiv.org/api/query"

_QUOTA_INTERVAL = 3.0
_RESULT_CEILING = 30000
_WORD_PATTERN = re.compile(r"\w+")
_VERSION_SUFFIX = re.compile(r"v[1-9][0-9]*$")


class ArXivError(UserError):
    """An arXiv request or response could not be used."""


@dataclass(frozen=True)
class ArXivPage:
    """One page of arXiv entries and the next start offset for continuation."""

    candidates: tuple[Candidate, ...]
    next_start: int | None


class ArXiv:
    """arXiv Atom API client backed by a caller-owned HTTP client.

    The caller owns the HTTP client lifetime. One client instance holds the
    quota and in-flight lock required by arXiv's API terms and should be reused
    for all requests from the run so calls are serialised and spaced at least
    three seconds apart, including retries.
    """

    def __init__(self, http: HTTPClient) -> None:
        self._http = http
        self._quota = Quota(min_interval=_QUOTA_INTERVAL)
        self._lock = asyncio.Lock()
        self._headers = {"accept": "application/atom+xml"}

    async def search(
        self, query: str, *, start: int = 0, per_page: int = 100
    ) -> ArXivPage:
        """Return one page of entries matching a broad keyword search."""
        terms = _query_terms(query, "search query")
        return await self._search(terms, field="all", start=start, per_page=per_page)

    async def search_title(
        self, title: str, *, start: int = 0, per_page: int = 100
    ) -> ArXivPage:
        """Return one page of entries matching a title-only search."""
        terms = _query_terms(title, "title search")
        return await self._search(terms, field="ti", start=start, per_page=per_page)

    async def get_work(self, identifier: Identifier) -> Candidate | None:
        """Return one work by arXiv ID, or None when the valid feed is empty."""
        normalised = _lookup_identifier(identifier)
        content = await self._request({"id_list": normalised.value, "max_results": 1})
        page = _parse_page(content, start=0, per_page=1)
        return page.candidates[0] if page.candidates else None

    async def _search(
        self,
        terms: tuple[str, ...],
        *,
        field: str,
        start: int,
        per_page: int,
    ) -> ArXivPage:
        if isinstance(start, bool) or not isinstance(start, int) or start < 0:
            raise ArXivError("arXiv start must be a non-negative integer")
        if (
            isinstance(per_page, bool)
            or not isinstance(per_page, int)
            or not 1 <= per_page <= 100
        ):
            raise ArXivError("arXiv per_page must be an integer from 1 to 100")
        params: dict[str, str | int] = {
            "search_query": " AND ".join(f'{field}:"{term}"' for term in terms),
            "start": start,
            "max_results": per_page,
        }
        return _parse_page(await self._request(params), start=start, per_page=per_page)

    async def _request(self, params: dict[str, str | int]) -> bytes:
        try:
            async with self._lock:
                response = await self._http.request(
                    "GET",
                    QUERY_URL,
                    quota=self._quota,
                    params=params,
                    headers=self._headers,
                )
        except TimeoutError:
            raise ArXivError("arXiv request timed out") from None
        except (httpx.HTTPError, httpx.InvalidURL, UnicodeEncodeError) as exc:
            raise ArXivError(f"arXiv request failed: {type(exc).__name__}") from None
        if response.status_code != 200:
            raise ArXivError(
                f"arXiv request failed with HTTP status {response.status_code}"
            )
        return response.content


def _query_terms(value: object, label: str) -> tuple[str, ...]:
    if not isinstance(value, str):
        raise ArXivError(f"arXiv {label} must be a string")
    terms = tuple(
        term
        for term in _WORD_PATTERN.findall(value)
        if any(character.isalnum() for character in term)
    )
    if not terms:
        raise ArXivError(f"arXiv {label} must contain at least one searchable term")
    return terms


def _lookup_identifier(identifier: Identifier) -> Identifier:
    try:
        normalised = normalise_identifier(identifier.namespace, identifier.value)
    except ValueError, AttributeError, TypeError:
        raise ArXivError("arXiv lookup identifier is invalid") from None
    if normalised.namespace != "arxiv":
        raise ArXivError("arXiv lookups support only arXiv identifiers")
    return normalised


@dataclass(frozen=True)
class _AtomLink:
    rel: str | None
    title: str | None
    href: str | None


@dataclass(frozen=True)
class _AtomEntry:
    id: str | None
    title: str | None
    summary: str | None
    authors: tuple[str, ...]
    published: str | None
    updated: str | None
    doi: str | None
    links: tuple[_AtomLink, ...]


@dataclass(frozen=True)
class _AtomFeed:
    total: str | None
    start: str | None
    entries: tuple[_AtomEntry, ...]


def _parse_page(content: bytes, *, start: int, per_page: int) -> ArXivPage:
    feed = _read_feed(content)
    if any(
        entry.id is not None and "/api/errors#" in entry.id for entry in feed.entries
    ):
        raise ArXivError(
            "arXiv API returned an error; check the search query or identifier"
        )
    total = _required_count(feed.total, "totalResults")
    start_index = _required_count(feed.start, "startIndex")
    if start_index != start:
        raise ArXivError("arXiv response was malformed: unexpected startIndex")
    if len(feed.entries) > per_page:
        raise ArXivError(
            "arXiv response was malformed: page contains more entries than requested"
        )
    if feed.entries and start + len(feed.entries) > total:
        raise ArXivError(
            "arXiv response was malformed: page contains entries beyond the total"
        )
    if not feed.entries and total > start:
        raise ArXivError(
            "arXiv response was incomplete: no entries before the known total"
        )
    candidates = tuple(_parse_entry(entry) for entry in feed.entries)
    end = start + len(candidates)
    next_start = end if candidates and end < total and end < _RESULT_CEILING else None
    return ArXivPage(candidates=candidates, next_start=next_start)


def _required_count(value: str | None, name: str) -> int:
    if value is None:
        raise ArXivError(f"arXiv response was malformed: missing {name}")
    text = value.strip()
    if not text or not text.isascii() or not text.isdigit():
        raise ArXivError(f"arXiv response was malformed: invalid {name}")
    try:
        return int(text)
    except ValueError:
        raise ArXivError(f"arXiv response was malformed: invalid {name}") from None


def _read_feed(content: bytes) -> _AtomFeed:
    atom = "{http://www.w3.org/2005/Atom}"
    opensearch = "{http://a9.com/-/spec/opensearch/1.1/}"
    arxiv = "{http://arxiv.org/schemas/atom}"

    def raw_text(element: ET.Element | None) -> str | None:
        return None if element is None else "".join(element.itertext())

    def collapsed(element: ET.Element | None) -> str | None:
        raw = raw_text(element)
        if raw is None:
            return None
        text = " ".join(raw.split())
        return text or None

    def links(entry: ET.Element) -> tuple[_AtomLink, ...]:
        return tuple(
            _AtomLink(
                rel=link.get("rel"),
                title=link.get("title"),
                href=link.get("href"),
            )
            for link in entry.findall(f"{atom}link")
        )

    try:
        root = ET.fromstring(content)
    except ET.ParseError, ValueError, LookupError:
        raise ArXivError("arXiv response was malformed: invalid XML") from None
    if root.tag != f"{atom}feed":
        raise ArXivError("arXiv response was malformed: root is not an Atom feed")

    entries: list[_AtomEntry] = []
    for entry in root.findall(f"{atom}entry"):
        doi = entry.find(f"{arxiv}doi")
        entries.append(
            _AtomEntry(
                id=collapsed(entry.find(f"{atom}id")),
                title=collapsed(entry.find(f"{atom}title")),
                summary=collapsed(entry.find(f"{atom}summary")),
                authors=tuple(
                    name
                    for author in entry.findall(f"{atom}author")
                    if (name := collapsed(author.find(f"{atom}name"))) is not None
                ),
                published=collapsed(entry.find(f"{atom}published")),
                updated=collapsed(entry.find(f"{atom}updated")),
                doi=None if doi is None else "".join(doi.itertext()).strip(),
                links=links(entry),
            )
        )
    return _AtomFeed(
        total=raw_text(root.find(f"{opensearch}totalResults")),
        start=raw_text(root.find(f"{opensearch}startIndex")),
        entries=tuple(entries),
    )


def _parse_entry(entry: _AtomEntry) -> Candidate:
    identifier = _entry_identifier(entry)
    metadata: dict[str, object] = {}
    if (match := _VERSION_SUFFIX.search(identifier.value)) is not None:
        metadata["version"] = match.group(0)
    revision = _revision(entry.updated)
    if revision is not None:
        metadata["revision"] = revision
    return Candidate(
        identifiers=_identifiers(entry, identifier),
        title=entry.title,
        authors=entry.authors,
        abstract=entry.summary,
        published=_published(entry.published),
        source=SourceSnapshot(
            provider="arxiv",
            metadata=metadata,
            url=_alternate_url(entry.links, identifier.value),
            pdf_locations=_pdf_locations(entry.links, identifier),
        ),
    )


def _entry_identifier(entry: _AtomEntry) -> Identifier:
    raw = entry.id
    if raw is None:
        raise ArXivError("arXiv response was malformed: entry is missing an ID")
    checked = _checked_arxiv_url(raw)
    if checked is None:
        raise ArXivError("arXiv response was malformed: entry has an invalid ID")
    _, host, parsed = checked
    if (
        host != "arxiv.org"
        or parsed.query
        or parsed.fragment
        or not parsed.path.startswith("/abs/")
    ):
        raise ArXivError("arXiv response was malformed: entry has an invalid ID")
    body = parsed.path.removeprefix("/abs/")
    if not body:
        raise ArXivError("arXiv response was malformed: entry has an invalid ID")
    try:
        return normalise_identifier("arxiv", body)
    except ValueError:
        raise ArXivError(
            "arXiv response was malformed: entry has an invalid ID"
        ) from None


def _checked_arxiv_url(value: object) -> tuple[str, str, SplitResult] | None:
    checked = checked_http_url(value)
    if checked is None:
        return None
    url, host = checked
    try:
        parsed = urlsplit(url)
        if parsed.port is not None:
            return None
    except ValueError:
        return None
    return url, host, parsed


def _is_arxiv_host(host: str) -> bool:
    return host == "arxiv.org" or host.endswith(".arxiv.org")


def _parse_timestamp(raw: str | None) -> datetime | None:
    if raw is None or "T" not in raw.upper():
        return None
    try:
        return datetime.fromisoformat(raw)
    except ValueError:
        return None


def _published(raw: str | None) -> str | None:
    parsed = _parse_timestamp(raw)
    return parsed.date().isoformat() if parsed is not None else None


def _revision(raw: str | None) -> str | None:
    return raw if _parse_timestamp(raw) is not None else None


def _identifiers(
    entry: _AtomEntry, arxiv_identifier: Identifier
) -> tuple[Identifier, ...]:
    identifiers = [arxiv_identifier]
    seen = {arxiv_identifier}

    def add_doi(value: object) -> None:
        if not isinstance(value, str):
            return
        try:
            identifier = normalise_identifier("doi", value)
        except ValueError, AttributeError, TypeError:
            return
        if identifier not in seen:
            seen.add(identifier)
            identifiers.append(identifier)

    if entry.doi is not None:
        add_doi(entry.doi)
    for link in entry.links:
        if link.rel == "related" and link.title == "doi":
            add_doi(link.href)
    return tuple(identifiers)


def _alternate_url(links: tuple[_AtomLink, ...], arxiv_id: str) -> str | None:
    for link in links:
        if link.rel != "alternate":
            continue
        url = _arxiv_abs_url(link.href, arxiv_id)
        if url is not None:
            return url
    return None


def _arxiv_abs_url(value: object, arxiv_id: str) -> str | None:
    checked = _checked_arxiv_url(value)
    if checked is None:
        return None
    url, host, parsed = checked
    if not _is_arxiv_host(host) or parsed.query or parsed.fragment:
        return None
    if not parsed.path.startswith("/abs/"):
        return None
    try:
        target = normalise_identifier("arxiv", parsed.path.removeprefix("/abs/"))
    except ValueError:
        return None
    if target.value != arxiv_id:
        return None
    return url


def _pdf_locations(
    links: tuple[_AtomLink, ...], identifier: Identifier
) -> tuple[str, ...]:
    urls: list[str] = []
    seen: set[str] = set()
    for link in links:
        if link.rel != "related" or link.title != "pdf":
            continue
        url = _arxiv_pdf_url(link.href, identifier.value)
        if url is not None and url not in seen:
            seen.add(url)
            urls.append(url)
    return tuple(urls)


def _arxiv_pdf_url(value: object, arxiv_id: str) -> str | None:
    checked = _checked_arxiv_url(value)
    if checked is None:
        return None
    url, host, parsed = checked
    if (
        not _is_arxiv_host(host)
        or parsed.query
        or parsed.fragment
        or not parsed.path.startswith("/pdf/")
    ):
        return None
    suffix = parsed.path.removeprefix("/pdf/").removesuffix(".pdf")
    try:
        target = normalise_identifier("arxiv", suffix)
    except ValueError:
        return None
    if target.value != arxiv_id:
        return None
    return url
