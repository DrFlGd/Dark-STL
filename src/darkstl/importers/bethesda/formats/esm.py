"""Plugins (``.esm``, ``.esp``, ``.esl``) of Fallout 3, New Vegas, Skyrim and Fallout 4, read for the names they give
models, and the string tables localized plugins keep their names in.

A plugin is a header record (``TES4``) and groups (``GRUP``) of records. Records and groups have 24-byte headers:
a record's type, data size, flags, form id, version control info, version; a group's ``GRUP``, its whole size,
its label (for the top-level groups, the type of record it holds), its group type, version control info. A
record's data is a run of subrecords (type, a 2-byte size, data; an ``XXXX`` subrecord gives the next one's
size when it doesn't fit in 2 bytes). Flag 0x40000 marks a compressed record (its full size, then a zlib
stream). The header's flag 0x80 marks a localized plugin: its names (``FULL``) are string ids looked up in
``Strings/<plugin>_<language>.STRINGS`` (a count, the size of the text, then per string its id and where it
starts; the text is zero-ended strings; ``.DLSTRINGS``/``.ILSTRINGS`` put a 4-byte length before each).

Only the top-level groups of the record types asked for are read; all others are stepped over whole, so even
Skyrim.esm (about 250 MB) takes a few seconds.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, field
from typing import Iterator

from ....errors import FormatError

HEADER = 24
F_LOCALIZED = 0x80
F_COMPRESSED = 0x00040000
F_DELETED = 0x20


@dataclass
class Record:
    type: str
    formid: int
    flags: int
    fields: list[tuple[str, bytes]] = field(default_factory=list)

    def get(self, sub: str) -> bytes | None:
        for t, d in self.fields:
            if t == sub:
                return d
        return None

    def all(self, sub: str) -> list[bytes]:
        return [d for t, d in self.fields if t == sub]


def _fields(data: bytes) -> list[tuple[str, bytes]]:
    out = []
    p, n = 0, len(data)
    big = None
    while p + 6 <= n:
        t = data[p:p + 4].decode("ascii", "replace")
        (size,) = struct.unpack_from("<H", data, p + 4)
        p += 6
        if t == "XXXX":
            (big,) = struct.unpack_from("<I", data, p)
            p += size
            continue
        if big is not None:
            size, big = big, None
        out.append((t, data[p:p + size]))
        p += size
    return out


def zstring(data: bytes) -> str:
    return data.split(b"\0", 1)[0].decode("cp1252", "replace")


def zstring_list(data: bytes) -> list[str]:
    """Zero-separated strings (Fallout 3's ``NIFZ``)."""
    return [p.decode("cp1252", "replace") for p in data.split(b"\0") if p.strip()]


class Plugin:
    """A plugin file, opened for reading its records."""

    def __init__(self, data: bytes, name: str = ""):
        self.data = data
        self.name = name
        if len(data) < HEADER or data[:4] not in (b"TES4",):
            raise FormatError(f"{name or 'This file'} isn't a Fallout 3 / New Vegas / Skyrim / Fallout 4 plugin")
        _t, size, self.flags, _fid = struct.unpack_from("<4sIII", data, 0)
        self.header = Record("TES4", 0, self.flags, _fields(data[HEADER:HEADER + size]))
        self.masters = [zstring(d) for d in self.header.all("MAST")]
        self.localized = bool(self.flags & F_LOCALIZED)
        self.body = HEADER + size

    def groups(self) -> Iterator[tuple[str, int, int]]:
        """The top-level groups: (label, start of their records, end)."""
        p, n = self.body, len(self.data)
        while p + HEADER <= n:
            if self.data[p:p + 4] != b"GRUP":
                (size,) = struct.unpack_from("<I", self.data, p + 4)
                p += HEADER + size
                continue
            (size,) = struct.unpack_from("<I", self.data, p + 4)
            label = self.data[p + 8:p + 12].decode("ascii", "replace")
            yield label, p + HEADER, p + max(size, HEADER)
            p += max(size, HEADER)

    def records(self, types: set[str] | None = None) -> Iterator[Record]:
        """Every record of ``types`` (all when None), in the order the plugin keeps them."""
        for label, start, end in self.groups():
            if types is not None and label not in types:
                continue
            yield from self._walk(start, end, types)

    def _walk(self, p: int, end: int, types: set[str] | None) -> Iterator[Record]:
        d = self.data
        while p + HEADER <= end:
            t = d[p:p + 4]
            (size,) = struct.unpack_from("<I", d, p + 4)
            if t == b"GRUP":
                yield from self._walk(p + HEADER, p + max(size, HEADER), types)
                p += max(size, HEADER)
                continue
            ts = t.decode("ascii", "replace")
            flags, formid = struct.unpack_from("<II", d, p + 8)
            body = d[p + HEADER:p + HEADER + size]
            p += HEADER + size
            if types is not None and ts not in types:
                continue
            if flags & F_DELETED:
                continue
            if flags & F_COMPRESSED and len(body) >= 4:
                try:
                    body = zlib.decompress(body[4:])
                except zlib.error:
                    continue
            yield Record(ts, formid, flags, _fields(body))

    def owner(self, formid: int) -> str:
        """The plugin a form id belongs to (a master's, or this one)."""
        i = formid >> 24
        return self.masters[i] if i < len(self.masters) else self.name


def read_strings(data: bytes, kind: str = "strings") -> dict[int, str]:
    """A string table: id -> text. ``kind``: the file's extension (``strings``, ``dlstrings``, ``ilstrings``)."""
    if len(data) < 8:
        return {}
    count, size = struct.unpack_from("<II", data, 0)
    base = 8 + 8 * count
    if base > len(data):
        raise FormatError("String table is cut short")
    out = {}
    entries = struct.unpack_from(f"<{2 * count}I", data, 8)
    prefixed = kind.lower() != "strings"
    for k in range(count):
        sid, off = entries[2 * k], entries[2 * k + 1]
        at = base + off
        if at >= len(data):
            continue
        if prefixed:
            (n,) = struct.unpack_from("<I", data, at)
            text = data[at + 4:at + 4 + n]
        else:
            e = data.find(b"\0", at)
            text = data[at:e if e >= 0 else len(data)]
        out[sid] = text.split(b"\0", 1)[0].decode("utf-8" if _utf8(text) else "cp1252", "replace")
    return out


def _utf8(b: bytes) -> bool:
    try:
        b.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False
