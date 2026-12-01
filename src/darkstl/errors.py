"""Errors shared by every importer and the pipeline.

Every problem reading a file is a :class:`FormatError`. The few kinds the user can do something about have
a subclass of their own, so the app can say what to do and offer the button that does it (see
:func:`darkstl.app.service.error_info`):

- :class:`NeedsFile`: the game's own library or key is needed (``need``: ``oodle``, ``aes_key``, ``usmap``,
  ``file_list``), which the user can point Dark STL at.
- :class:`Encrypted`: the data is encrypted and no key Dark STL has opens it.
- :class:`Damaged`: the file is cut short or its parts don't add up (verify the game's files).
- :class:`NotSupportedYet`: a version or feature of the format Dark STL doesn't read yet.
"""

from __future__ import annotations

import re


class FormatError(ValueError):
    """Raised when a file does not match the format being parsed."""

    kind = "format"


class NeedsFile(FormatError):
    """Something of the game's own is needed to read the file: its Oodle library, an AES key, type mappings."""

    kind = "needs_file"

    def __init__(self, message: str, need: str):
        super().__init__(message)
        self.need = need


class Encrypted(FormatError):
    """The data is encrypted, and no key Dark STL has opens it."""

    kind = "encrypted"


class Damaged(FormatError):
    """The file is cut short or doesn't add up: damaged, or not fully downloaded."""

    kind = "damaged"


class NotSupportedYet(FormatError):
    """A version or a part of the format Dark STL doesn't read yet."""

    kind = "unsupported"


# what a plain FormatError's text says about its kind, for the many raised before the kinds existed
_GUESSES: tuple[tuple[str, str, str | None], ...] = (
    (r"\boodle\b|kraken", "needs_file", "oodle"),
    (r"\.usmap\b|type mappings", "needs_file", "usmap"),
    (r"\baes\b", "needs_file", "aes_key"),
    (r"encrypted", "encrypted", None),
    (r"cut short|truncated|larger than its file|past the end|does not match header size|ends early|"
     r"unexpected end|damaged|checksum", "damaged", None),
    (r"isn't supported|not supported|unsupported|unknown version|version \d+ isn't", "unsupported", None),
)


def classify(exc: BaseException) -> tuple[str, str | None]:
    """(kind, what's needed) of a problem reading a file: its class's, or guessed from its text."""
    if isinstance(exc, NeedsFile):
        return exc.kind, exc.need
    if type(exc) is not FormatError and isinstance(exc, FormatError):
        return exc.kind, None
    text = str(exc).lower()
    for pattern, kind, need in _GUESSES:
        if re.search(pattern, text):
            return kind, need
    return "format", None


__all__ = ["Damaged", "Encrypted", "FormatError", "NeedsFile", "NotSupportedYet", "classify"]
