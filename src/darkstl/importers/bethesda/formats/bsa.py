"""BSA archives: Fallout 3, Fallout: New Vegas, Skyrim (version 104, zlib) and Skyrim Special Edition (105, LZ4).

Layout (UESP "BSA File Format"): a 36-byte header (``BSA\\0``, version, header size, archive flags, folder and
file counts, the lengths of the name blocks, content flags), the folder records (name hash, file count, offset:
16 bytes, 24 in version 105 where the offset is 64-bit), then per folder its name (a length byte and a
zero-ended string) and its file records (name hash, size, offset: 16 bytes), then every file name, zero-ended,
in the same order. Archive flags: 0x1 folder names kept, 0x2 file names kept, 0x4 files compressed unless
their size's bit 30 says otherwise (and the other way round), 0x100 each file's data starts with its full path
(a length byte and the path). A compressed file starts with its full size (4 bytes), then the zlib stream
(104) or an LZ4 frame (105).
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

MAGIC = b"BSA\0"
VERSIONS = (103, 104, 105)
F_DIR_NAMES, F_FILE_NAMES, F_COMPRESSED, F_EMBED_NAMES = 0x1, 0x2, 0x4, 0x100
SIZE_TOGGLE = 0x40000000
SIZE_MASK = 0x3FFFFFFF



def _key(name: str) -> str:
    return name.replace("\\", "/").lstrip("/").lower()


@dataclass(frozen=True)
class Record:
    name: str  # lower case, "/" between folders
    offset: int
    size: int  # as stored (with the name and the full size when kept)
    compressed: bool


class BsaArchive:
    kind = "BSA"

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._f = None
        with open(self.path, "rb") as f:
            head = f.read(36)
            if len(head) < 36 or head[:4] != MAGIC:
                raise FormatError(f"{self.path.name} isn't a BSA archive")
            (self.version, header_size, self.flags, folders, files, dir_names_len, file_names_len,
             self.content) = struct.unpack_from("<8I", head, 4)
            if self.version not in VERSIONS:
                raise FormatError(f"{self.path.name}: BSA version {self.version} isn't one Dark STL reads")
            f.seek(header_size)
            rec_size = 24 if self.version == 105 else 16
            folder_recs = []
            raw = f.read(rec_size * folders)
            for i in range(folders):
                if self.version == 105:
                    _h, count, _pad, _off = struct.unpack_from("<QIIQ", raw, i * rec_size)
                else:
                    _h, count, _off = struct.unpack_from("<QII", raw, i * rec_size)
                folder_recs.append(count)
            # the folders' names and file records follow, then the file names
            entries: list[tuple[str, int, int]] = []
            for count in folder_recs:
                folder = ""
                if self.flags & F_DIR_NAMES:
                    (n,) = struct.unpack("<B", f.read(1))
                    folder = f.read(n).split(b"\0", 1)[0].decode("cp1252", "replace")
                block = f.read(16 * count)
                for k in range(count):
                    _h, size, off = struct.unpack_from("<QII", block, 16 * k)
                    entries.append((folder, size, off))
            names: list[str] = []
            if self.flags & F_FILE_NAMES:
                blob = f.read(file_names_len)
                names = [n.decode("cp1252", "replace") for n in blob.split(b"\0")[:len(entries)]]
        if len(names) < len(entries):
            names += [f"file{i:06d}" for i in range(len(names), len(entries))]
        self.embed = bool(self.flags & F_EMBED_NAMES) and self.version >= 104
        compressed = bool(self.flags & F_COMPRESSED)
        self.records: dict[str, Record] = {}
        for (folder, size, off), name in zip(entries, names):
            full = (folder.replace("\\", "/").strip("/") + "/" + name if folder else name).lower()
            comp = compressed != bool(size & SIZE_TOGGLE)
            self.records[full] = Record(full, off, size & SIZE_MASK, comp)

    def names(self) -> list[str]:
        return list(self.records)

    def has(self, name: str) -> bool:
        return _key(name) in self.records

    def size(self, name: str) -> int:
        """The file's size as kept (compressed when it is): for estimates only."""
        r = self.records.get(_key(name))
        return r.size if r else 0

    def _read_at(self, offset: int, size: int) -> bytes:
        with self._lock:
            if self._f is None:
                self._f = open(self.path, "rb")
            self._f.seek(offset)
            return self._f.read(size)

    def read(self, name: str) -> bytes:
        r = self.records.get(_key(name))
        if r is None:
            raise FormatError(f"{name} isn't in {self.path.name}")
        data = self._read_at(r.offset, r.size)
        at = 0
        if self.embed:
            at = 1 + data[0]
        if not r.compressed:
            return data[at:]
        (full,) = struct.unpack_from("<I", data, at)
        body = data[at + 4:]
        try:
            if self.version == 105:
                return lz4.decode_frame(body, full)
            out = zlib.decompress(body)
        except (zlib.error, FormatError) as exc:
            raise FormatError(f"{name} in {self.path.name} doesn't decompress: {exc}") from None
        if len(out) != full:
            raise FormatError(f"{name} in {self.path.name} decompressed to the wrong size")
        return out

    def close(self) -> None:
        with self._lock:
            if self._f is not None:
                self._f.close()
                self._f = None


def is_bsa(path: str | os.PathLike) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(4) == MAGIC
    except OSError:
        return False


def version_of(path: str | os.PathLike) -> int | None:
    try:
        with open(path, "rb") as f:
            head = f.read(8)
    except OSError:
        return None
    return struct.unpack_from("<I", head, 4)[0] if len(head) == 8 and head[:4] == MAGIC else None
