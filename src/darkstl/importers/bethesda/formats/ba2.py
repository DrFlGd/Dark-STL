"""BA2 archives: Fallout 4 (versions 1, 7 and 8 of the ``BTDX`` format), general files and textures.

Layout: a 24-byte header (``BTDX``, version, type ``GNRL`` or ``DX10``, file count, offset of the name table),
then the file records, then the data, then the name table (per file a 2-byte length and the path).

* ``GNRL`` records (36 bytes): name hash, extension, folder hash, flags, offset (64-bit), packed size (0: kept
  as it is), full size, an alignment mark (0xBAADF00D). Packed files are zlib streams.
* ``DX10`` records (24 bytes): name hash, extension, folder hash, a byte, the number of chunks, the chunk record
  size, height, width, mip count, DXGI format, flags (1: cube map), tile mode; then per chunk (24 bytes):
  offset, packed size, full size, first and last mip, an alignment mark. The chunks hold the mips, largest
  first; the DDS header isn't kept, so it is written again here (with a DX10 header naming the same DXGI
  format).

Versions 2 and 3 (Starfield) add header fields and LZ4; they're read as far as they share the layout.
"""

from __future__ import annotations

import os
import struct
import threading
import zlib
from dataclasses import dataclass
from pathlib import Path

from ....errors import FormatError
from . import lz4

MAGIC = b"BTDX"
BAADFOOD = 0xBAADF00D



def _key(name: str) -> str:
    return name.replace("\\", "/").lstrip("/").lower()


@dataclass(frozen=True)
class Chunk:
    offset: int
    packed: int
    full: int
    first_mip: int
    last_mip: int


@dataclass(frozen=True)
class Record:
    name: str
    offset: int = 0
    packed: int = 0
    full: int = 0
    # textures
    width: int = 0
    height: int = 0
    mips: int = 0
    dxgi: int = 0
    cubemap: bool = False
    chunks: tuple[Chunk, ...] = ()


def dds_header(width: int, height: int, mips: int, dxgi: int, cubemap: bool = False) -> bytes:
    """A DDS header with a DX10 extension for ``dxgi``."""
    flags = 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000 | 0x80000
    caps = 0x1000 | (0x8 | 0x400000 if mips > 1 else 0) | (0x8 if cubemap else 0)
    caps2 = 0xFE00 if cubemap else 0
    head = bytearray(128)
    head[0:4] = b"DDS "
    struct.pack_into("<7I", head, 4, 124, flags, height, width, 0, 0, max(mips, 1))
    struct.pack_into("<II4s5I", head, 0x4C, 32, 0x4, b"DX10", 0, 0, 0, 0, 0)
    struct.pack_into("<4I", head, 0x6C, caps, caps2, 0, 0)
    return bytes(head) + struct.pack("<5I", dxgi, 3, 0x4 if cubemap else 0, 1, 0)


class Ba2Archive:
    kind = "BA2"

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._f = None
        with open(self.path, "rb") as f:
            head = f.read(24)
            if len(head) < 24 or head[:4] != MAGIC:
                raise FormatError(f"{self.path.name} isn't a BA2 archive")
            self.version, type_, count, names_at = struct.unpack_from("<I4sIQ", head, 4)
            self.type = type_.decode("ascii", "replace")
            self.lz4 = False
            if self.version in (2, 3):
                f.read(8)
                if self.version == 3:
                    (method,) = struct.unpack("<I", f.read(4))
                    self.lz4 = method == 3
            records = []
            if self.type == "GNRL":
                raw = f.read(36 * count)
                for i in range(count):
                    _nh, _ext, _dh, _fl, off, packed, full, _al = struct.unpack_from("<I4sIIQIII", raw, 36 * i)
                    records.append(dict(offset=off, packed=packed, full=full))
            elif self.type == "DX10":
                for _ in range(count):
                    rec = f.read(24)
                    (_nh, _ext, _dh, _u, n_chunks, _csize, height, width, mips, dxgi, flags,
                     _tile) = struct.unpack("<I4sIBBHHHBBBB", rec)
                    chunks = []
                    for _c in range(n_chunks):
                        off, packed, full, m0, m1, _al = struct.unpack("<QIIHHI", f.read(24))
                        chunks.append(Chunk(off, packed, full, m0, m1))
                    records.append(dict(width=width, height=height, mips=mips, dxgi=dxgi,
                                        cubemap=bool(flags & 1), chunks=tuple(chunks)))
            else:
                raise FormatError(f"{self.path.name}: BA2 archives of type {self.type} aren't read")
            names: list[str] = []
            if names_at:
                f.seek(names_at)
                blob = f.read()
                at = 0
                for _ in range(count):
                    if at + 2 > len(blob):
                        break
                    (n,) = struct.unpack_from("<H", blob, at)
                    names.append(blob[at + 2:at + 2 + n].decode("cp1252", "replace"))
                    at += 2 + n
        names += [f"file{i:06d}" for i in range(len(names), len(records))]
        self.records: dict[str, Record] = {}
        for name, rec in zip(names, records):
            key = name.replace("\\", "/").lower()
            self.records[key] = Record(key, **rec)

    def names(self) -> list[str]:
        return list(self.records)

    def has(self, name: str) -> bool:
        return _key(name) in self.records

    def size(self, name: str) -> int:
        r = self.records.get(_key(name))
        if r is None:
            return 0
        if r.chunks:
            return sum(c.packed or c.full for c in r.chunks) + 148
        return r.packed or r.full

    def _read_at(self, offset: int, size: int) -> bytes:
        with self._lock:
            if self._f is None:
                self._f = open(self.path, "rb")
            self._f.seek(offset)
            return self._f.read(size)

    def _unpack(self, raw: bytes, packed: int, full: int, name: str) -> bytes:
        if not packed:
            return raw
        try:
            out = lz4.decode_block(raw, full) if self.lz4 else zlib.decompress(raw)
        except (zlib.error, FormatError) as exc:
            raise FormatError(f"{name} in {self.path.name} doesn't decompress: {exc}") from None
        if len(out) != full:
            raise FormatError(f"{name} in {self.path.name} decompressed to the wrong size")
        return out

    def read(self, name: str) -> bytes:
        r = self.records.get(_key(name))
        if r is None:
            raise FormatError(f"{name} isn't in {self.path.name}")
        if self.type == "GNRL":
            return self._unpack(self._read_at(r.offset, r.packed or r.full), r.packed, r.full, name)
        parts = [dds_header(r.width, r.height, r.mips, r.dxgi, r.cubemap)]
        for c in r.chunks:
            parts.append(self._unpack(self._read_at(c.offset, c.packed or c.full), c.packed, c.full, name))
        return b"".join(parts)

    def close(self) -> None:
        with self._lock:
            if self._f is not None:
                self._f.close()
                self._f = None


def is_ba2(path: str | os.PathLike) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(4) == MAGIC
    except OSError:
        return False
