"""Semantic Scholar recommendations and batch paper metadata lookups."""

from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import SplitResult, quote, urlsplit

import httpx
import msgspec

from researcher.errors import UserError
from researcher.http import HTTPClient, Quota, checked_http_url
from researcher.identity import normalise_identifier
from researcher.storage import Candidate, Identifier, SourceSnapshot
from researcher.text import nonblank

GRAPH_BASE_URL = "https://api.semanticscholar.org/graph/v1"
BATCH_URL = f"{GRAPH_BASE_URL}/paper/batch"
RECOMMENDATIONS_BASE_URL = (
    "https://api.semanticscholar.org/recommendations/v1/papers/forpaper"
)

_QUOTA_INTERVAL = 1.0
_MAX_RECOMMENDATIONS = 500
_MAX_BATCH = 500
_SELECT_FIELDS = (
    "paperId",
    "corpusId",
    "externalIds",
    "title",
    "abstract",
    "authors",
    "year",
    "publicationDate",
    "venue",
    "publicationVenue",
    "journal",
    "url",
)
_FIELDS = ",".join(_SELECT_FIELDS)
_SUPPORTED_NAMESPACES = frozenset({"semanticscholar", "corpusid", "doi", "arxiv"})
_RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})


class SemanticScholarError(UserError):
    """A Semantic Scholar request or response could not be used."""


class SemanticScholar:
    """Semantic Scholar client backed by a caller-owned HTTP client.

    The caller owns the API key and HTTP client lifetime. One client instance
    holds the pacing quota shared by both APIs and should be reused for all
    requests made during a run, including retries.
    """

    def __init__(self, http: HTTPClient, *, api_key: str | None = None) -> None:
        headers = {"accept": "application/json"}
        if api_key is not None:
            if (
                not isinstance(api_key, str)
                or not api_key
                or not all(0x21 <= ord(character) <= 0x7E for character in api_key)
            ):
                raise SemanticScholarError(
                    "Semantic Scholar API key must be a nonblank visible ASCII token"
                )
            headers["x-api-key"] = api_key
        self._http = http
        self._quota = Quota(min_interval=_QUOTA_INTERVAL)
        self._headers = headers

    async def recommend(
        self, identifier: Identifier, *, limit: int = 100
    ) -> tuple[Candidate, ...]:
        """Return provider-ordered recommendations for one seed paper."""
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= _MAX_RECOMMENDATIONS
        ):
            raise SemanticScholarError(
                "Semantic Scholar limit must be an integer from 1 to 500"
            )
        url = _recommendations_url(identifier)
        payload = await self._request(
            "GET",
            url,
            params={"fields": _FIELDS, "limit": limit, "from": "all-cs"},
            replay_safe=True,
        )
        return _parse_recommendations(payload)

    async def enrich(
        self, identifiers: Sequence[Identifier]
    ) -> tuple[Candidate | None, ...]:
        """Return metadata for identifiers in input order, or None when absent."""
        components = tuple(_paper_identifier(identifier) for identifier in identifiers)
        results: list[Candidate | None] = []
        for start in range(0, len(components), _MAX_BATCH):
            chunk = components[start : start + _MAX_BATCH]
            payload = await self._request(
                "POST",
                BATCH_URL,
                params={"fields": _FIELDS},
                json={"ids": list(chunk)},
                replay_safe=False,
            )
            results.extend(_parse_batch(payload, len(chunk)))
        return tuple(results)

    async def _request(
        self,
        method: str,
        url: str,
        *,
        params: Mapping[str, str | int],
        replay_safe: bool,
        json: object | None = None,
    ) -> object:
        try:
            response = await self._http.request(
                method,
                url,
                quota=self._quota,
                replay_safe=replay_safe,
                should_retry=_should_retry,
                params=params,
                headers=self._headers,
                json=json,
            )
        except TimeoutError:
            raise SemanticScholarError("Semantic Scholar request timed out") from None
        except (httpx.HTTPError, httpx.InvalidURL, UnicodeEncodeError) as exc:
            raise SemanticScholarError(
                f"Semantic Scholar request failed: {type(exc).__name__}"
            ) from None
        if response.status_code != 200:
            raise SemanticScholarError(
                f"Semantic Scholar request failed with HTTP status "
                f"{response.status_code}"
            )
        try:
            return msgspec.json.decode(response.content)
        except msgspec.DecodeError, UnicodeDecodeError:
            raise SemanticScholarError(
                "Semantic Scholar response was not valid JSON"
            ) from None


def _should_retry(response: httpx.Response) -> bool:
    return response.status_code in _RETRYABLE_STATUSES


def _parse_recommendations(payload: object) -> tuple[Candidate, ...]:
    if not isinstance(payload, Mapping):
        raise SemanticScholarError("Semantic Scholar response was malformed")
    if "recommendedPapers" not in payload:
        raise SemanticScholarError("Semantic Scholar response was malformed")
    papers = payload["recommendedPapers"]
    if not isinstance(papers, list):
        raise SemanticScholarError("Semantic Scholar response was malformed")
    return tuple(_parse_paper(paper) for paper in papers)


def _parse_batch(payload: object, expected: int) -> list[Candidate | None]:
    if not isinstance(payload, list) or len(payload) != expected:
        raise SemanticScholarError("Semantic Scholar response was malformed")
    results: list[Candidate | None] = []
    for item in payload:
        if item is None:
            results.append(None)
        elif isinstance(item, Mapping):
            results.append(_parse_paper(item))
        else:
            raise SemanticScholarError("Semantic Scholar response was malformed")
    return results


def _parse_paper(paper: object) -> Candidate:
    if not isinstance(paper, Mapping):
        raise SemanticScholarError("Semantic Scholar response was malformed")
    primary = _primary_identifier(paper)
    return Candidate(
        identifiers=_identifiers(paper, primary),
        title=nonblank(paper.get("title")),
        authors=_authors(paper.get("authors")),
        abstract=nonblank(paper.get("abstract")),
        published=_published(paper),
        source=_source(paper),
    )


def _primary_identifier(paper: Mapping[str, Any]) -> Identifier:
    raw = paper.get("paperId")
    if not isinstance(raw, str) or nonblank(raw) is None:
        raise SemanticScholarError(
            "Semantic Scholar response was malformed: paper is missing a valid ID"
        )
    try:
        return normalise_identifier("semanticscholar", raw)
    except ValueError:
        raise SemanticScholarError(
            "Semantic Scholar response was malformed: paper is missing a valid ID"
        ) from None


def _identifiers(
    paper: Mapping[str, Any], primary: Identifier
) -> tuple[Identifier, ...]:
    identifiers = [primary]
    seen = {primary}

    def add(identifier: Identifier | None) -> None:
        if identifier is not None and identifier not in seen:
            seen.add(identifier)
            identifiers.append(identifier)

    def add_corpus(value: object, *, allow_string: bool) -> None:
        number = _corpus_number(value, allow_string=allow_string)
        if number is not None:
            add(Identifier("corpusid", str(number)))

    add_corpus(paper.get("corpusId"), allow_string=False)
    external = paper.get("externalIds")
    if isinstance(external, Mapping):
        add_corpus(external.get("CorpusId"), allow_string=True)
        add(_external_identifier("doi", external.get("DOI")))
        add(_external_identifier("arxiv", external.get("ArXiv")))
    return tuple(identifiers)


def _corpus_number(value: object, *, allow_string: bool) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        number = value
    elif allow_string and isinstance(value, str):
        text = value.strip()
        if not text or not text.isascii() or not text.isdigit():
            return None
        number = int(text)
    else:
        return None
    return number if number > 0 else None


def _external_identifier(namespace: str, value: object) -> Identifier | None:
    if not isinstance(value, str):
        return None
    try:
        return normalise_identifier(namespace, value)
    except ValueError:
        return None


def _authors(value: object) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    authors: list[str] = []
    for author in value:
        if not isinstance(author, Mapping):
            continue
        if (name := nonblank(author.get("name"))) is not None:
            authors.append(name)
    return tuple(authors)


def _published(paper: Mapping[str, Any]) -> str | None:
    date = nonblank(paper.get("publicationDate"))
    if date is not None:
        return date
    year = paper.get("year")
    if isinstance(year, int) and not isinstance(year, bool) and year > 0:
        return str(year)
    return None


def _source(paper: Mapping[str, Any]) -> SourceSnapshot:
    venue = None
    for field in ("publicationVenue", "journal"):
        container = paper.get(field)
        if isinstance(container, Mapping):
            venue = nonblank(container.get("name"))
            if venue is not None:
                break
    if venue is None:
        venue = nonblank(paper.get("venue"))
    metadata: dict[str, object] = {}
    if venue is not None:
        metadata["venue"] = venue
    return SourceSnapshot(
        provider="semanticscholar",
        metadata=metadata,
        url=_source_url(paper.get("url")),
        pdf_locations=(),
    )


def _source_url(value: object) -> str | None:
    checked = _checked_url(value)
    if checked is None:
        return None
    url, host, parsed = checked
    if not _is_semanticscholar_host(host):
        return None
    if parsed.query or parsed.fragment or not parsed.path.startswith("/paper/"):
        return None
    return url


def _checked_url(value: object) -> tuple[str, str, SplitResult] | None:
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


def _is_semanticscholar_host(host: str) -> bool:
    return host == "semanticscholar.org" or host.endswith(".semanticscholar.org")


def _recommendations_url(identifier: Identifier) -> str:
    component = _paper_identifier(identifier)
    quoted = quote(component, safe="/:")
    path = "/".join(
        "%2E" * len(segment) if segment in (".", "..") else segment
        for segment in quoted.split("/")
    )
    return f"{RECOMMENDATIONS_BASE_URL}/{path}"


def _paper_identifier(identifier: Identifier) -> str:
    try:
        normalised = normalise_identifier(identifier.namespace, identifier.value)
    except ValueError, AttributeError, TypeError:
        raise SemanticScholarError("Semantic Scholar identifier is invalid") from None
    if normalised.namespace not in _SUPPORTED_NAMESPACES:
        raise SemanticScholarError(
            "Semantic Scholar supports only Semantic Scholar, CorpusId, DOI "
            "and arXiv identifiers"
        )
    if normalised.namespace == "corpusid":
        number = _corpus_number(normalised.value, allow_string=True)
        if number is None:
            raise SemanticScholarError(
                "Semantic Scholar CorpusId identifier must be a positive integer"
            )
        return f"CorpusId:{number}"
    if normalised.namespace == "doi":
        return f"DOI:{normalised.value}"
    if normalised.namespace == "arxiv":
        return f"ARXIV:{normalised.value}"
    return normalised.value
