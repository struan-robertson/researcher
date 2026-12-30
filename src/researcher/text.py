"""Shared Unicode text normalisation for bibliographic matching."""

import re
import unicodedata

_WORD = re.compile(r"[^\W_]+")


def nonblank(value: object) -> str | None:
    """Return a string unchanged when it contains non-whitespace, else None."""
    return value if isinstance(value, str) and value.strip() else None


def tokenise(text: str | None) -> tuple[str, ...]:
    """Split text into NFKD-normalised, case-folded alphanumeric words."""
    if text is None:
        return ()
    decomposed = unicodedata.normalize("NFKD", text).casefold()
    without_marks = "".join(
        character
        for character in decomposed
        if not unicodedata.category(character).startswith("M")
    )
    return tuple(_WORD.findall(without_marks))
