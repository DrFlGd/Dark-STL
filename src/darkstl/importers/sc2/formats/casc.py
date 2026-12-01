"""CASC local storage, as a Battle.net install keeps it (StarCraft II: ``SC2Data/`` beside ``.build.info``).

How a file is found (see docs/PLAN.md, "Reading StarCraft II files"):

- ``.build.info`` (install root): a table, ``|`` between columns, the first line naming them (``Build Key!HEX:16``);
  the active row's *Build Key* names the build config.
- The build config (``SC2Data/config/<k[0:2]>/<k[2:4]>/<k>``, text, ``key = value``) gives the root file's content
  key (``root``) and the encoding file's content and encoded keys (``encoding``).
- Content keys (CKey, the MD5 of a file) become encoded keys (EKey) through the encoding file (BLTE; big-endian
  header ``EN``, version, key sizes, page sizes, page counts, ESpec block size; then the ESpec strings, a table of
  each CKey page's first key and MD5, and the pages: per file a key count, a 40-bit size, the CKey and the EKeys).
- Encoded keys are found in the local indexes, ``SC2Data/data/<bucket><version>.idx`` (the newest version of each
  of the 16 buckets): a header (16 bytes after a size and hash: version 7, bucket, sizes of the entry fields), the
  entries' size and hash at 0x20, then 18-byte entries: the EKey's first 9 bytes, a 40-bit big-endian location
  (archive number in the bits above ``offset bits``, 30) and a 32-bit little-endian size.
- ``SC2Data/data/data.###`` hold the files: a 30-byte header (the reversed EKey, the size with the header, flags,
  two checksums), then the file as BLTE.
"""

from __future__ import annotations

import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ....errors import FormatError
from . import blte

DATA_HEADER = 30  # the header in front of each file in data.###


# -- .build.info and configs ---------------------------------------------------------------------------------


def read_build_info(path: Path) -> list[dict[str, str]]:
    """The rows of ``.build.info``, as {column name: value} (a byte-order mark, Windows line ends and blank lines
    are allowed for; a short row's missing cells are empty)."""
    try:
        text = Path(path).read_text("utf-8-sig", "replace")
    except OSError:
        return []
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    if not lines:
        return []
    cols = [c.split("!", 1)[0].strip() for c in lines[0].lstrip("\ufeff").split("|")]
    rows = []
    for ln in lines[1:]:
        cells = [v.strip() for v in ln.split("|")]
        cells += [""] * (len(cols) - len(cells))
        rows.append(dict(zip(cols, cells)))
    return rows


def row_product(row: dict[str, str], products: tuple[str, ...] = ("s2",), cdn: tuple[str, ...] = ("sc2",)) -> str:
    """Whether a ``.build.info`` row is the game's: "mine" (its Product is one of ``products``, or its CDN path
    ends in one of ``cdn``: ``tpr/sc2``), "other" (another product or CDN path is named) or "unknown" (neither is
    given: StarCraft II's own installs leave Product empty)."""
    product = (row.get("Product") or "").strip().lower()
    path = (row.get("CDN Path") or "").strip().lower().rstrip("/")
    last = path.rsplit("/", 1)[-1] if path else ""
    if (product and product in products) or (last and last in cdn):
        return "mine"
    if product or last:
        return "other"
    return "unknown"


def active_build(rows: list[dict[str, str]], products: tuple[str, ...] = ("s2",),
                 cdn: tuple[str, ...] = ("sc2",)) -> dict[str, str] | None:
    """The row of the build the install runs: an active one of the game, else any of the game; rows that name
    no product at all count as the game's when none names it."""
    kinds = [row_product(r, products, cdn) for r in rows]
    mine = [r for r, k in zip(rows, kinds) if k == "mine"] or [r for r, k in zip(rows, kinds) if k == "unknown"]
    for r in mine:
        if r.get("Active", "1") in ("1", "") and r.get("Build Key"):
            return r
    return next((r for r in mine if r.get("Build Key")), None)


def read_config(path: Path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for line in Path(path).read_text("utf-8", "replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip().lower()] = v.split()
    return out


def config_path(data_dir: Path, key: str) -> Path | None:
    key = key.lower()
    for folder in ("config", "configs"):
        p = Path(data_dir) / folder / key[0:2] / key[2:4] / key
        if p.is_file():
            return p
    conf = Path(data_dir) / "config"
    if conf.is_dir():  # a layout this doesn't know: the file is found by its name
        for root, _dirs, files in os.walk(conf):
            if key in files:
                return Path(root) / key
    return None


# -- local indexes -------------------------------------------------------------------------------------------

_IDX_NAME = re.compile(r"^([0-9a-f]{2})([0-9a-f]{6,14})\.idx$", re.I)


def bucket_of(ekey: bytes) -> int:
    """The index bucket an encoded key is listed in (the XOR of its first 9 bytes, folded to 4 bits)."""
    x = 0
    for b in ekey[:9]:
        x ^= b
    return (x & 0xF) ^ (x >> 4)


def index_files(data: Path) -> list[Path]:
    """The newest ``.idx`` of each bucket in ``SC2Data/data``."""
    best: dict[int, tuple[int, Path]] = {}
    try:
        names = os.listdir(data)
    except OSError:
        return []
    for n in names:
        m = _IDX_NAME.match(n)
        if m:
            bucket, version = int(m.group(1), 16), int(m.group(2), 16)
            if bucket not in best or version > best[bucket][0]:
                best[bucket] = (version, Path(data) / n)
    return [p for _v, p in sorted(best.values(), key=lambda t: t[1].name)]


@dataclass
class IndexHeader:
    version: int
    bucket: int
    size_bytes: int
    offset_bytes: int
    key_bytes: int
    offset_bits: int
    entries_at: int
    entries_size: int


def read_index_header(data: bytes) -> IndexHeader:
    if len(data) < 0x28:
        raise FormatError("index file is cut short")
    head_size = int.from_bytes(data[0:4], "little")
    version = int.from_bytes(data[8:10], "little")
    bucket, _extra, size_b, off_b, key_b, off_bits = data[10:16]
    if version != 7 or not (1 <= key_b <= 16) or size_b != 4 or off_b > 8:
        raise FormatError(f"index version {version} isn't one Dark STL reads")
    at = 8 + head_size
    at += -at % 16  # the entries' size and hash start on 16 bytes
    entries_size = int.from_bytes(data[at:at + 4], "little")
    return IndexHeader(version, bucket, size_b, off_b, key_b, off_bits, at + 8, entries_size)


class LocalIndex:
    """Every encoded key the install holds: where its file is (archive, offset, size)."""

    def __init__(self, data_dir: Path):
        keys, locs, sizes = [], [], []
        self.files = 0
        self.key_bytes = 9
        self.offset_bits = 30
        for p in index_files(data_dir):
            raw = p.read_bytes()
            h = read_index_header(raw)
            self.files += 1
            self.key_bytes, self.offset_bits = h.key_bytes, h.offset_bits
            step = h.key_bytes + h.offset_bytes + h.size_bytes
            n = min(h.entries_size, len(raw) - h.entries_at) // step
            arr = np.frombuffer(raw, np.uint8, n * step, h.entries_at).reshape(n, step)
            keys.append(arr[:, :h.key_bytes].copy())
            loc = np.zeros(n, np.uint64)
            for i in range(h.offset_bytes):
                loc = (loc << np.uint64(8)) | arr[:, h.key_bytes + i].astype(np.uint64)
            locs.append(loc)
            sz = np.zeros(n, np.uint64)
            for i in range(h.size_bytes):
                sz |= arr[:, h.key_bytes + h.offset_bytes + i].astype(np.uint64) << np.uint64(8 * i)
            sizes.append(sz)
        if not keys:
            raise FormatError("the storage has no index files (SC2Data/data/*.idx)")
        k = np.concatenate(keys)
        kv = np.ascontiguousarray(k).view(f"S{self.key_bytes}").ravel()
        order = np.argsort(kv, kind="stable")
        self.keys = kv[order]
        self.locs = np.concatenate(locs)[order]
        self.sizes = np.concatenate(sizes)[order]

    def __len__(self) -> int:
        return len(self.keys)

    def find(self, ekey: bytes) -> tuple[int, int, int] | None:
        """(archive number, offset, size with the 30-byte header) of an encoded key."""
        k = np.array(ekey[:self.key_bytes], f"S{self.key_bytes}")
        i = int(np.searchsorted(self.keys, k))
        # the newest copy is listed last among equal keys (the index files are read in bucket order: one each)
        if i < len(self.keys) and self.keys[i] == k:
            loc = int(self.locs[i])
            mask = (1 << self.offset_bits) - 1
            return loc >> self.offset_bits, loc & mask, int(self.sizes[i])
        return None


# -- the encoding file ---------------------------------------------------------------------------------------


class Encoding:
    """Content keys -> encoded keys. Pages are read when a key in them is asked for."""

    def __init__(self, data: bytes):
        if data[:2] != b"EN":
            raise FormatError("not a CASC encoding file")
        self.data = data
        _version, self.ckey_size, self.ekey_size = data[2], data[3], data[4]
        self.page_size = int.from_bytes(data[5:7], "big") * 1024
        self.page_count = int.from_bytes(data[9:13], "big")
        espec = int.from_bytes(data[18:22], "big")
        table = 22 + espec
        step = self.ckey_size + 16
        self.first_keys = [bytes(data[table + i * step:table + i * step + self.ckey_size])
                           for i in range(self.page_count)]
        self.pages_at = table + self.page_count * step
        if self.pages_at + self.page_count * self.page_size > len(data):
            raise FormatError("the encoding file is cut short")
        self._pages: dict[int, dict[bytes, tuple[bytes, int]]] = {}
        self._lock = threading.Lock()

    def _page(self, i: int) -> dict[bytes, tuple[bytes, int]]:
        with self._lock:
            got = self._pages.get(i)
            if got is not None:
                return got
        d = self.data
        at = self.pages_at + i * self.page_size
        end = at + self.page_size
        out: dict[bytes, tuple[bytes, int]] = {}
        cs, es = self.ckey_size, self.ekey_size
        while at + 6 + cs <= end:
            count = d[at]
            if count == 0:
                break
            size = int.from_bytes(d[at + 1:at + 6], "big")
            ckey = bytes(d[at + 6:at + 6 + cs])
            ekey = bytes(d[at + 6 + cs:at + 6 + cs + es])
            out[ckey] = (ekey, size)
            at += 6 + cs + count * es
        with self._lock:
            self._pages[i] = out
        return out

    def find(self, ckey: bytes) -> tuple[bytes, int] | None:
        """(encoded key, full size) of a content key."""
        import bisect

        i = bisect.bisect_right(self.first_keys, ckey) - 1
        if i < 0:
            return None
        return self._page(i).get(ckey)


# -- the storage ---------------------------------------------------------------------------------------------


class Storage:
    """A CASC install: files read by content key or encoded key."""

    def __init__(self, install: Path, data_dir: Path, products: tuple[str, ...] = ("s2",),
                 cdn: tuple[str, ...] = ("sc2",), trail: list[str] | None = None):
        """``trail`` gathers what each step found, for the folder's notes and the log."""
        self.install, self.data_dir = Path(install), Path(data_dir)
        self.trail = trail if trail is not None else []
        rows = read_build_info(self.install / ".build.info")
        build = active_build(rows, products, cdn)
        if build is None:
            said = "; ".join(f"Product {r.get('Product') or '(empty)'}, CDN Path {r.get('CDN Path') or '(empty)'}, "
                             f"Active {r.get('Active') or '(empty)'}" for r in rows[:3])
            raise FormatError(f".build.info names no StarCraft II build ({len(rows)} rows: {said or 'none'})")
        self.build_key = build["Build Key"].lower()
        self.version = build.get("Version", "")
        self.trail.append(f".build.info: {len(rows)} row(s), build key {self.build_key[:8]}…, "
                          f"version {self.version or '?'}, product {build.get('Product') or '(empty)'}, "
                          f"CDN path {build.get('CDN Path') or '(empty)'}")
        conf = config_path(self.data_dir, self.build_key)
        if conf is None:
            raise FormatError(f"the build config {self.build_key} isn't in {self.data_dir.name}/config")
        self.config = read_config(conf)
        self.trail.append(f"build config {conf.relative_to(self.data_dir).as_posix()}: "
                          + ", ".join(sorted(k for k in self.config if k in ("root", "encoding", "vfs-root",
                                                                                 "install", "download"))))
        try:
            self.root_ckey = bytes.fromhex(self.config["root"][0])
            enc = self.config["encoding"]
            self.encoding_ekey = bytes.fromhex(enc[1] if len(enc) > 1 else enc[0])
        except (KeyError, IndexError, ValueError):
            raise FormatError("the build config names no root or encoding file") from None
        self.index = LocalIndex(self.data_dir / "data")
        self.trail.append(f"{len(self.index):,} index entries in {self.index.files} .idx files")
        self.encoding = Encoding(self.read_ekey(self.encoding_ekey))
        self.trail.append(f"encoding file: {self.encoding.page_count} pages")

    def _archive(self, n: int) -> Path:
        path = self.data_dir / "data" / f"data.{n:03d}"
        if not path.is_file():
            raise FormatError(f"{path.name} isn't in the storage")
        return path

    def close(self) -> None:
        """Nothing is held open (each read opens its archive, so the install can be moved or removed)."""

    def has_ekey(self, ekey: bytes) -> bool:
        return self.index.find(ekey) is not None

    def stored_ekey(self, ekey: bytes) -> bytes:
        """The BLTE stream of an encoded key, as kept in the archive."""
        got = self.index.find(ekey)
        if got is None:
            raise FormatError(f"encoded key {ekey.hex()} isn't in the local storage")
        archive, offset, size = got
        with open(self._archive(archive), "rb") as f:
            f.seek(offset)
            raw = f.read(size)
        if len(raw) < size:
            raise FormatError(f"data.{archive:03d} is cut short")
        body = raw[DATA_HEADER:]
        if body[:4] != blte.MAGIC:  # an older header size: the BLTE stream is found near the start
            at = raw.find(blte.MAGIC, 0, 64)
            if at < 0:
                raise FormatError(f"no BLTE stream at data.{archive:03d}:{offset}")
            body = raw[at:]
        return body

    def read_ekey(self, ekey: bytes) -> bytes:
        return blte.decode(self.stored_ekey(ekey))

    def ekey_of(self, ckey: bytes) -> tuple[bytes, int] | None:
        return self.encoding.find(ckey)

    def read_ckey(self, ckey: bytes) -> bytes:
        got = self.encoding.find(ckey)
        if got is None:
            raise FormatError(f"content key {ckey.hex()} isn't in the encoding file")
        return self.read_ekey(got[0])

    def root(self) -> bytes:
        return self.read_ckey(self.root_ckey)


def is_storage(data_dir: Path) -> bool:
    return bool(index_files(Path(data_dir) / "data"))
