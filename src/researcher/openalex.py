"""OpenAlex Works searches, citation lists and single-work metadata lookups."""

from collections.abc import Mapping
from dataclasses import dataclass
from importlib.metadata import version
from typing import Any
from urllib.parse import quote, urlsplit

import httpx
import msgspec

from researcher.errors import UserError
from researcher.http import HTTPClient, Quota, retry_after
from researcher.identity import normalise_identifier
from researcher.storage import Candidate, Identifier, SourceSnapshot
from researcher.text import nonblank

BASE_URL = "https://api.openalex.org"
WORKS_URL = f"{BASE_URL}/works"
USER_AGENT = f"researcher/{version('researcher')}"

_QUOTA_INTERVAL = 0.5
_SUPPORTED_NAMESPACES = frozenset({"openalex", "doi", "arxiv"})
_SELECT_FIELDS = (
    "id",
    "ids",
    "doi",
    "title",
    "display_name",
    "publication_date",
    "publication_year",
    "authorships",
    "abstract_inverted_index",
    "primary_location",
    "best_oa_location",
    "locations",
    "referenced_works",
)
_SELECT = ",".join(_SELECT_FIELDS)
_RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})
_BLOCKED_REASONS = {
    (429, "daily_budget"): (
        "OpenAlex daily budget exhausted; wait for the daily reset or add prepaid usage"
    ),
    (504, "query_timeout"): "OpenAlex query timed out; narrow the query and retry",
}


class OpenAlexError(UserError):
    """An OpenAlex request or response could not be used."""


@dataclass(frozen=True)
class WorkPage:
    """One provider-ordered page of OpenAlex works and its continuation cursor."""

    candidates: tuple[Candidate, ...]
    next_cursor: str | None


class OpenAlex:
    """OpenAlex Works API client backed by a caller-owned HTTP client.

    The caller owns the API key and HTTP client lifetime. One client instance
    holds the pacing quota for its key and should be reused for all requests
    made with that key during a run.
    """

    def __init__(self, http: HTTPClient, *, api_key: str) -> None:
        if (
            not isinstance(api_key, str)
            or not api_key
            or not all(0x21 <= ord(character) <= 0x7E for character in api_key)
        ):
            raise OpenAlexError(
                "OpenAlex API key must be a nonblank visible ASCII token"
            )
        self._http = http
        self._quota = Quota(min_interval=_QUOTA_INTERVAL)
        self._headers = {
            "authorization": f"Bearer {api_key}",
            "accept": "application/json",
            "user-agent": USER_AGENT,
        }

    async def search(
        self, query: str, *, cursor: str = "*", per_page: int = 100
    ) -> WorkPage:
        """Return one page of works matching a broad keyword search."""
        if not isinstance(query, str) or nonblank(query) is None:
            raise OpenAlexError("OpenAlex search query must not be blank")
        return await self._list({"search": query}, cursor=cursor, per_page=per_page)

    async def search_title(
        self, title: str, *, cursor: str = "*", per_page: int = 100
    ) -> WorkPage:
        """Return one page of works matching a title-only search."""
        if not isinstance(title, str) or nonblank(title) is None:
            raise OpenAlexError("OpenAlex title search must not be blank")
        return await self._list(
            {"search.title": title}, cursor=cursor, per_page=per_page
        )

    async def citing_works(
        self, work_id: str, *, cursor: str = "*", per_page: int = 100
    ) -> WorkPage:
        """Return one page of works citing one OpenAlex work."""
        identifier = _normalise_work_id(work_id)
        return await self._list(
            {"filter": f"cites:{identifier.value}"},
            cursor=cursor,
            per_page=per_page,
        )

    async def get_work(self, identifier: Identifier) -> Candidate | None:
        """Return one work by OpenAlex ID, DOI or arXiv ID, or None if missing."""
        normalised = _lookup_identifier(identifier)
        # Retain a queried ID merged upstream so later lookups match locally.
        extra = (normalised,) if normalised.namespace == "openalex" else ()
        response = await self._get(_lookup_url(normalised), {"select": _SELECT})
        if response.status_code == 404:
            return None
        return _parse_work(_response_payload(response), extra)

    async def _list(
        self,
        filters: Mapping[str, str],
        *,
        cursor: str,
        per_page: int,
    ) -> WorkPage:
        if (
            isinstance(per_page, bool)
            or not isinstance(per_page, int)
            or not 1 <= per_page <= 100
        ):
            raise OpenAlexError("OpenAlex per_page must be an integer from 1 to 100")
        if not isinstance(cursor, str) or not cursor:
            raise OpenAlexError("OpenAlex cursor must not be blank")
        params: dict[str, str | int] = {
            **filters,
            "cursor": cursor,
            "per_page": per_page,
            "select": _SELECT,
        }
        response = await self._get(WORKS_URL, params)
        return _parse_page(_response_payload(response))

    async def _get(self, url: str, params: Mapping[str, str | int]) -> httpx.Response:
        try:
            response = await self._http.request(
                "GET",
                url,
                quota=self._quota,
                params=params,
                headers=self._headers,
                should_retry=_should_retry,
            )
        except TimeoutError:
            raise OpenAlexError("OpenAlex request timed out") from None
        except (httpx.HTTPError, httpx.InvalidURL, UnicodeEncodeError) as exc:
            raise OpenAlexError(
                f"OpenAlex request failed: {type(exc).__name__}"
            ) from None
        if (
            _blocked_reason(response) == "daily_budget"
            and retry_after(response) is None
        ):
            reset = _reset_seconds(response)
            if reset is not None:
                self._quota.defer(reset)
        return response


def _should_retry(response: httpx.Response) -> bool:
    return (
        response.status_code in _RETRYABLE_STATUSES
        and _blocked_reason(response) is None
    )


def _blocked_reason(response: httpx.Response) -> str | None:
    reason = _error_reason(response)
    return reason if (response.status_code, reason) in _BLOCKED_REASONS else None


def _error_reason(response: httpx.Response) -> str | None:
    try:
        payload = msgspec.json.decode(response.content)
    except msgspec.DecodeError, UnicodeDecodeError:
        return None
    if not isinstance(payload, Mapping):
        return None
    reason = payload.get("reason")
    return reason if isinstance(reason, str) else None


def _reset_seconds(response: httpx.Response) -> float | None:
    value = response.headers.get("x-ratelimit-reset")
    if value is None:
        return None
    value = value.strip()
    if not value or not value.isascii() or not value.isdigit():
        return None
    return float(value)


def _normalise_work_id(value: str) -> Identifier:
    if not isinstance(value, str):
        raise OpenAlexError("OpenAlex citing work ID must be a string")
    try:
        return normalise_identifier("openalex", value)
    except ValueError:
        raise OpenAlexError("OpenAlex citing work ID is invalid") from None


def _lookup_identifier(identifier: Identifier) -> Identifier:
    try:
        normalised = normalise_identifier(identifier.namespace, identifier.value)
    except ValueError:
        raise OpenAlexError("OpenAlex lookup identifier is invalid") from None
    if normalised.namespace not in _SUPPORTED_NAMESPACES:
        raise OpenAlexError(
            "OpenAlex lookups support only OpenAlex, DOI and arXiv identifiers"
        )
    return normalised


def _lookup_url(identifier: Identifier) -> str:
    if identifier.namespace == "openalex":
        component = identifier.value
    elif identifier.namespace == "doi":
        component = f"doi:{identifier.value}"
    else:
        component = f"arxiv:{identifier.value}"
    quoted = quote(component, safe="/:")
    path = "/".join(
        "%2E" * len(segment) if segment in (".", "..") else segment
        for segment in quoted.split("/")
    )
    return f"{WORKS_URL}/{path}"


def _response_payload(response: httpx.Response) -> object:
    if response.status_code != 200:
        raise OpenAlexError(_status_error(response))
    try:
        return msgspec.json.decode(response.content)
    except msgspec.DecodeError, UnicodeDecodeError:
        raise OpenAlexError("OpenAlex response was not valid JSON") from None


def _status_error(response: httpx.Response) -> str:
    if (reason := _blocked_reason(response)) is not None:
        return _BLOCKED_REASONS[response.status_code, reason]
    return f"OpenAlex request failed with HTTP status {response.status_code}"


def _parse_page(payload: object) -> WorkPage:
    if not isinstance(payload, dict):
        raise OpenAlexError("OpenAlex response was malformed")
    meta = payload.get("meta")
    if not isinstance(meta, dict):
        raise OpenAlexError("OpenAlex response was malformed")
    timed_out = meta.get("timed_out")
    if timed_out is not None and not isinstance(timed_out, bool):
        raise OpenAlexError("OpenAlex response was malformed")
    if timed_out:
        raise OpenAlexError("OpenAlex response was incomplete: search timed out")
    if "next_cursor" not in meta:
        raise OpenAlexError("OpenAlex response was malformed")
    next_cursor = meta["next_cursor"]
    if next_cursor is not None and (
        not isinstance(next_cursor, str) or not next_cursor
    ):
        raise OpenAlexError("OpenAlex response was malformed")
    results = payload.get("results")
    if not isinstance(results, list):
        raise OpenAlexError("OpenAlex response was malformed")
    return WorkPage(
        candidates=tuple(_parse_work(work) for work in results),
        next_cursor=next_cursor,
    )


def _parse_work(
    work: object, extra_identifiers: tuple[Identifier, ...] = ()
) -> Candidate:
    if not isinstance(work, dict):
        raise OpenAlexError("OpenAlex response was malformed")
    return Candidate(
        identifiers=_identifiers(work, extra_identifiers),
        title=_title(work),
        authors=_authors(work),
        abstract=_abstract(work.get("abstract_inverted_index")),
        published=_published(work),
        source=_source(work),
    )


def _identifiers(
    work: Mapping[str, Any], extra_identifiers: tuple[Identifier, ...]
) -> tuple[Identifier, ...]:
    identifiers: list[Identifier] = []
    seen: set[Identifier] = set()

    def add(namespace: str, value: object) -> Identifier | None:
        if not isinstance(value, str):
            return None
        try:
            identifier = normalise_identifier(namespace, value)
        except ValueError:
            return None
        if identifier not in seen:
            seen.add(identifier)
            identifiers.append(identifier)
        return identifier

    if add("openalex", work.get("id")) is None:
        raise OpenAlexError("OpenAlex work is missing a valid ID")
    ids = work.get("ids")
    if isinstance(ids, Mapping):
        for namespace in ("openalex", "doi", "arxiv"):
            add(namespace, ids.get(namespace))
    add("doi", work.get("doi"))
    for location in _locations(work):
        add("doi", location.get("doi"))
    for extra in extra_identifiers:
        add(extra.namespace, extra.value)
    return tuple(identifiers)


def _locations(work: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    locations: list[Mapping[str, Any]] = []
    best = work.get("best_oa_location")
    if isinstance(best, dict):
        locations.append(best)
    raw_locations = work.get("locations")
    if isinstance(raw_locations, list):
        locations.extend(
            location for location in raw_locations if isinstance(location, dict)
        )
    primary = work.get("primary_location")
    if isinstance(primary, dict):
        locations.append(primary)
    return locations


def _text(value: object) -> str | None:
    return nonblank(value) if isinstance(value, str) else None


def _title(work: Mapping[str, Any]) -> str | None:
    return _text(work.get("title")) or _text(work.get("display_name"))


def _published(work: Mapping[str, Any]) -> str | None:
    date = _text(work.get("publication_date"))
    if date is not None:
        return date
    year = work.get("publication_year")
    if isinstance(year, int) and not isinstance(year, bool) and year > 0:
        return str(year)
    return None


def _authors(work: Mapping[str, Any]) -> tuple[str, ...]:
    authorships = work.get("authorships")
    if not isinstance(authorships, list):
        return ()
    authors: list[str] = []
    for authorship in authorships:
        if not isinstance(authorship, Mapping):
            continue
        author = authorship.get("author")
        name = (
            _text(author.get("display_name")) if isinstance(author, Mapping) else None
        )
        if name is None:
            name = _text(authorship.get("raw_author_name"))
        if name is not None:
            authors.append(name)
    return tuple(authors)


def _abstract(index: object) -> str | None:
    """Rebuild an abstract from sorted word positions without filling gaps."""
    if not isinstance(index, Mapping) or not index:
        return None
    positioned: dict[int, str] = {}
    for word, positions in index.items():
        if not isinstance(word, str) or nonblank(word) is None:
            return None
        if not isinstance(positions, list) or not positions:
            return None
        for position in positions:
            if (
                isinstance(position, bool)
                or not isinstance(position, int)
                or position < 0
                or position in positioned
            ):
                return None
            positioned[position] = word
    text = " ".join(word for _, word in sorted(positioned.items()))
    return nonblank(text)


def _source(work: Mapping[str, Any]) -> SourceSnapshot:
    primary = work.get("primary_location")
    primary = primary if isinstance(primary, Mapping) else None
    metadata: dict[str, object] = {}
    primary_version = _version(primary)
    if primary_version is not None:
        metadata["version"] = primary_version
    if primary is not None:
        is_published = primary.get("is_published")
        if is_published is True or (
            is_published is None and primary_version == "publishedVersion"
        ):
            metadata["publication_status"] = "published"
        source = primary.get("source")
        venue = (
            _text(source.get("display_name")) if isinstance(source, Mapping) else None
        )
        if venue is not None:
            metadata["venue"] = venue
    references = _referenced_works(work.get("referenced_works"))
    if references is not None:
        metadata["referenced_works"] = references
    pdf_locations, pdf_versions = _pdfs(work)
    if pdf_versions:
        metadata["pdf_versions"] = pdf_versions
    checked = _checked_http_url(work.get("id"))
    return SourceSnapshot(
        provider="openalex",
        metadata=metadata,
        url=checked[0] if checked is not None else None,
        pdf_locations=pdf_locations,
    )


def _version(location: Mapping[str, Any] | None) -> str | None:
    if location is None:
        return None
    return _text(location.get("version"))


def _referenced_works(value: object) -> list[str] | None:
    if not isinstance(value, list):
        return None
    references: list[str] = []
    seen: set[str] = set()
    for raw in value:
        if not isinstance(raw, str):
            continue
        try:
            identifier = normalise_identifier("openalex", raw)
        except ValueError:
            continue
        if identifier.value not in seen:
            seen.add(identifier.value)
            references.append(identifier.value)
    return references


def _pdfs(
    work: Mapping[str, Any],
) -> tuple[tuple[str, ...], list[dict[str, str | None]]]:
    urls: list[str] = []
    versions: list[dict[str, str | None]] = []
    seen: set[str] = set()
    for location in _locations(work):
        if location.get("is_oa") is not True:
            continue
        url = _direct_pdf_url(location.get("pdf_url"))
        if url is None or url in seen:
            continue
        seen.add(url)
        urls.append(url)
        versions.append({"url": url, "version": _version(location)})
    return tuple(urls), versions


def _direct_pdf_url(value: object) -> str | None:
    checked = _checked_http_url(value)
    if checked is None:
        return None
    url, host = checked
    if host == "openalex.org" or host.endswith(".openalex.org"):
        return None
    return url


def _checked_http_url(value: object) -> tuple[str, str] | None:
    """Return a usable HTTP(S) URL and its lowercase hostname."""
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or any(character.isspace() for character in value)
    ):
        return None
    try:
        parsed = urlsplit(value)
    except ValueError:
        return None
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    return value, parsed.hostname.lower()
