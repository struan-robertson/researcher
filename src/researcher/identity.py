"""Identifier normalisation and bibliographic matching rules."""

import re
import string
from collections.abc import Sequence
from urllib.parse import unquote

from researcher.storage import Identifier, PaperSummary
from researcher.text import tokenise

_ASCII_LOWER = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)
_DOI_URI = re.compile(
    r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)(.*)$", re.IGNORECASE | re.ASCII
)
_DOI_VALID = re.compile(r"10\.[0-9]+(?:\.[0-9]+)*/\S.*")
_ARXIV_PREFIX = re.compile(
    r"^(?:arxiv:\s*|https?://arxiv\.org/abs/)", re.IGNORECASE | re.ASCII
)
_ARXIV_OLD = r"[A-Za-z][A-Za-z-]*(?:\.[A-Za-z]{2})?/[0-9]{7}"
_ARXIV_NEW = r"[0-9]{2}(?:0[1-9]|1[0-2])\.[0-9]{4,5}"
_ARXIV_DOI_PREFIX = "10.48550/arxiv."
_ARXIV_ARTICLE = re.compile(rf"(?:{_ARXIV_OLD}|{_ARXIV_NEW})")
_ARXIV_VALID = re.compile(rf"(?:{_ARXIV_OLD}|{_ARXIV_NEW})(?:v[1-9][0-9]*)?")
_ARXIV_LEGACY_SUBJECT = re.compile(r"\.[A-Za-z]{2}/")
_ARXIV_VERSION = re.compile(r"v[1-9][0-9]*$")
_OPENALEX = re.compile(
    r"(?:https://(?:api\.)?openalex\.org/(?:works/)?|works/)?[Ww]([0-9]+)",
    re.IGNORECASE | re.ASCII,
)
_YEAR = re.compile(r"\b\d{4}\b")


def normalise_identifier(namespace: str, value: str) -> Identifier:
    """Return one normalised identifier or raise ValueError if it is unusable."""
    ns = namespace.strip().lower()
    raw = value.strip()
    if not ns or not raw:
        raise ValueError("identifier namespace and value must be nonblank")
    if ns == "doi":
        return Identifier("doi", _normalise_doi(raw))
    if ns == "arxiv":
        return Identifier("arxiv", _normalise_arxiv(raw))
    if ns == "openalex":
        return Identifier("openalex", _normalise_openalex(raw))
    return Identifier(ns, raw)


def _normalise_doi(value: str) -> str:
    match = _DOI_URI.fullmatch(value)
    if match is not None:
        name = match.group(1).partition("?")[0].partition("#")[0]
        try:
            name = unquote(name, encoding="utf-8", errors="strict")
        except UnicodeDecodeError:
            raise ValueError(f"DOI URI has invalid UTF-8 escapes: {value}") from None
    else:
        name = value
    folded = name.translate(_ASCII_LOWER)
    if _DOI_VALID.fullmatch(folded) is None:
        raise ValueError(f"unrecognised DOI: {value}")
    return folded


def _normalise_arxiv(value: str) -> str:
    match = _ARXIV_PREFIX.match(value)
    body = value[match.end() :] if match is not None else value
    if _ARXIV_VALID.fullmatch(body) is None:
        raise ValueError(f"unrecognised arXiv identifier: {value}")
    return _ARXIV_LEGACY_SUBJECT.sub("/", body)


def _normalise_openalex(value: str) -> str:
    match = _OPENALEX.fullmatch(value)
    if match is None:
        raise ValueError(f"unrecognised OpenAlex identifier: {value}")
    return f"W{match.group(1)}"


def expanded_identifiers(identifiers: Sequence[Identifier]) -> tuple[Identifier, ...]:
    """Return canonical identifiers and their aliases in first-seen order."""
    expanded: list[Identifier] = []
    seen: set[Identifier] = set()
    for supplied in identifiers:
        canonical = normalise_identifier(supplied.namespace, supplied.value)
        for alias in _identifier_aliases(canonical):
            if alias not in seen:
                seen.add(alias)
                expanded.append(alias)
    return tuple(expanded)


def _identifier_aliases(identifier: Identifier) -> tuple[Identifier, ...]:
    if identifier.namespace == "arxiv":
        article = _ARXIV_VERSION.sub("", identifier.value)
    elif identifier.namespace == "doi" and identifier.value.startswith(
        _ARXIV_DOI_PREFIX
    ):
        article = identifier.value.removeprefix(_ARXIV_DOI_PREFIX)
        if not _ARXIV_ARTICLE.fullmatch(article):
            return (identifier,)
        article = _ARXIV_LEGACY_SUBJECT.sub("/", article)
    else:
        return (identifier,)
    return (
        identifier,
        Identifier("arxiv", article),
        Identifier("doi", _ARXIV_DOI_PREFIX + article.lower()),
    )


def metadata_matches(first: PaperSummary, second: PaperSummary) -> bool:
    """Return whether years or any author names support a partial title match."""
    first_year = _year(first.published)
    second_year = _year(second.published)
    if (
        first_year is not None
        and second_year is not None
        and abs(first_year - second_year) <= 1
    ):
        return True
    first_authors = frozenset(
        tokens for author in first.authors if (tokens := _author_tokens(author))
    )
    second_authors = frozenset(
        tokens for author in second.authors if (tokens := _author_tokens(author))
    )
    return any(
        _author_matches(first_author, second_author)
        for first_author in first_authors
        for second_author in second_authors
    )


def _author_tokens(author: str) -> tuple[str, ...]:
    if author.count(",") == 1:
        family, given = author.split(",")
        author = f"{given} {family}"
    tokens = tokenise(author)
    return tokens if any(len(token) > 1 for token in tokens) else ()


def _year(published: str | None) -> int | None:
    if published is None:
        return None
    match = _YEAR.search(published)
    return int(match.group()) if match is not None else None


def _author_matches(first: tuple[str, ...], second: tuple[str, ...]) -> bool:
    if len(first) != len(second) or first[-1] != second[-1]:
        return False
    return all(
        left == right or _initial_matches(left, right)
        for left, right in zip(first[:-1], second[:-1], strict=True)
    )


def _initial_matches(left: str, right: str) -> bool:
    if len(left) == 1:
        return right.startswith(left)
    if len(right) == 1:
        return left.startswith(right)
    return False
