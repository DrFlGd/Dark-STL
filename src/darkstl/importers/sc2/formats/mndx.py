"""The MNDX root file (StarCraft II, Heroes of the Storm): every file's name and content key.

Layout (little-endian): ``MNDX``, a header version (1 or 2) and a format version, two build numbers when the
header version is 2, then the offset, count (3) and size (20) of the MAR infos, the offset and count of the CKey
entries, the number of distinct names and the entry size (24). Each MAR info gives a MAR file's number, size and
offset (64-bit as two halves) in the root; a MAR file is ``MAR\\0`` and a name dictionary. MAR 0 holds the
*packages* (the folders files are grouped by: ``mods/liberty.sc2mod/base.sc2assets``), MAR 1 the names inside
a package ("stripped" names), MAR 2 the full names. Each CKey entry is 32-bit flags (the package number in the low
24 bits; 0x80000000 marks the last entry of a name), the content key and the full size; the entries of one
stripped name are together, one per package that holds a file of that name, in the order of the stripped
names' numbers. A file is found by its full name: the longest package that begins it (without regard to case,
separators after it taken off, as CascLib does), the rest looked up in MAR 1, and the entry of that package among
the name's entries; an entry no full name reaches is named by its package and its MAR 1 name.

The name dictionaries are LOUDS tries (the layout of the marisa-trie library, 0.2): a trie's nodes in
breadth-first order as bit vectors (``louds``: per node a 1 for each child, then a 0; ``terminal``: which nodes
end a name, its rank is the name's number; ``link``: which nodes' labels are longer than one byte), each
node's label byte (``bases``), the high bits of longer labels' link numbers (a packed integer array), a tail
(the longer labels as text, null-ended, or as bytes with an end-bit vector) or, when the tail is empty, another
trie whose paths are the longer labels backwards; then a lookup cache (ignored here), the count of the root's
children and a configuration word. Bit vectors are a vector of 32-bit words, the bit count, the count of ones
and three index vectors (ranks and select hints, worked out again here rather than read); vectors are a 64-bit
byte count, the bytes, padded to 8.

Worked out from CascLib's notes on the format (Ladislav Zezula) and the marisa-trie layout (Susumu Yata, BSD/LGPL);
no code is copied.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

from ....errors import FormatError

MAGIC = b"MNDX"
MAR_MAGIC = b"MAR\0"
MARISA_HEADER = b"We love Marisa.\0"
LAST_ENTRY = 0x80000000
PACKAGE_MASK = 0x00FFFFFF
CKEY_ENTRY = np.dtype([("flags", "<u4"), ("ckey", "S16"), ("size", "<u4")])


class _Stream:
    def __init__(self, data: bytes, pos: int = 0):
        self.data, self.pos = data, pos

    def take(self, n: int) -> bytes:
        if n < 0 or self.pos + n > len(self.data):
            raise FormatError("a MAR name dictionary is cut short")
        out = self.data[self.pos:self.pos + n]
        self.pos += n
        return out

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.take(8))[0]

    def vector(self) -> bytes:
        size = self.u64()
        if size > len(self.data):
            raise FormatError("a MAR vector is larger than its file")
        out = self.take(size)
        self.take(-size % 8)
        return out


class BitVector:
    def __init__(self, s: _Stream):
        units = s.vector()
        self.size = s.u32()
        self.num_ones = s.u32()
        s.vector()  # rank index
        s.vector()  # select-0 hints
        s.vector()  # select-1 hints
        if self.size > len(units) * 8:
            raise FormatError("a MAR bit vector is longer than its bits")
        bits = np.unpackbits(np.frombuffer(units, np.uint8), bitorder="little")[:self.size].astype(bool)
        self.bits = bits
        self.ones = np.flatnonzero(bits)
        self.zeros = np.flatnonzero(~bits)
        self.ranks = np.concatenate([[0], np.cumsum(bits, dtype=np.int64)])
        if len(self.ones) != self.num_ones:
            raise FormatError("a MAR bit vector's count of ones doesn't match its bits")

    def __len__(self) -> int:
        return self.size


class FlatVector:
    """Integers of ``value_size`` bits packed one after another."""

    def __init__(self, s: _Stream):
        units = s.vector()
        self.value_size = s.u32()
        self.mask = s.u32()
        self.size = s.u64()
        if self.value_size > 32 or self.size * self.value_size > len(units) * 8:
            raise FormatError("a MAR packed array is longer than its bits")
        if self.size and self.value_size:
            bits = np.unpackbits(np.frombuffer(units, np.uint8), bitorder="little")
            idx = np.arange(self.size, dtype=np.int64)[:, None] * self.value_size + np.arange(self.value_size)
            weights = (np.uint64(1) << np.arange(self.value_size, dtype=np.uint64))
            self.values = (bits[idx].astype(np.uint64) * weights).sum(axis=1).astype(np.int64).tolist()
        else:
            self.values = [0] * self.size


class Trie:
    """One LOUDS trie of a MAR name dictionary (and the trie of its longer labels, if it has one)."""

    def __init__(self, s: _Stream, depth: int = 0):
        if depth > 8:
            raise FormatError("MAR tries nest too deep")
        self.louds = BitVector(s)
        self.terminal = BitVector(s)
        self.link = BitVector(s)
        self.bases = s.vector()
        self.extras = FlatVector(s)
        self.tail = s.vector()
        self.tail_ends = BitVector(s)
        self.next: Trie | None = None
        if self.link.num_ones and not self.tail:
            self.next = Trie(s, depth + 1)
        s.vector()  # the lookup cache
        self.num_l1 = s.u32()
        self.config = s.u32()
        n = self.louds.num_ones
        if len(self.bases) < n or len(self.terminal) < n or len(self.link) < n or len(self.louds.zeros) < n + 1:
            raise FormatError("a MAR trie's tables don't cover its nodes")
        # per node, worked out at once: its first child and child count (LOUDS: a node's children are the 1 bits
        # after its 0, numbered in order), its parent, whether it ends a name and which, and its label
        zeros = self.louds.zeros.astype(np.int64)
        ids = np.arange(n, dtype=np.int64)
        self._first = (zeros[:n] - ids).tolist()
        self._count = (zeros[1:n + 1] - zeros[:n] - 1).tolist()
        self._parent = (self.louds.ones[:n].astype(np.int64) - ids - 1).tolist()
        term = self.terminal.bits[:n]
        self._term = np.where(term, self.terminal.ranks[:n], -1).tolist()
        link = self.link.bits[:n]
        bases = np.frombuffer(self.bases, np.uint8, n).astype(np.int64)
        extras = np.asarray(self.extras.values, np.int64) if self.extras.values else np.zeros(0, np.int64)
        ranks = self.link.ranks[:n]
        if link.any() and (len(extras) <= int(ranks[link].max())):
            raise FormatError("a MAR trie has more long labels than link numbers")
        link_ids = np.where(link, bases | (extras[np.minimum(ranks, max(len(extras) - 1, 0))] << 8)
                            if len(extras) else bases, -1)
        self._link = link_ids.tolist()
        self._bases = self.bases
        self._tail_ends = self.tail_ends.bits.tolist() if len(self.tail_ends) else []
        self._labels: dict[int, bytes] = {}

    def _label(self, node: int) -> bytes:
        link = self._link[node]
        if link < 0:
            return self._bases[node:node + 1]
        got = self._labels.get(link)
        if got is None:
            got = self.next.restore(link) if self.next is not None else self._tail(link)
            self._labels[link] = got
        return got

    def _tail(self, offset: int) -> bytes:
        if offset >= len(self.tail):
            raise FormatError("a MAR label points past its tail")
        if not self._tail_ends:
            end = self.tail.find(b"\0", offset)
            return self.tail[offset:end if end >= 0 else len(self.tail)]
        out = bytearray()
        while offset < len(self.tail):
            out.append(self.tail[offset])
            if self._tail_ends[offset]:
                break
            offset += 1
        return bytes(out)

    def restore(self, node: int) -> bytes:
        """The label a node of this (backwards) trie stands for: its path read from the node up to the root."""
        out = bytearray()
        for _ in range(1 << 20):
            if node <= 0 or node >= len(self._parent):
                raise FormatError("a MAR label points outside its trie")
            out += self._label(node)
            parent = self._parent[node]
            if parent <= 0:
                return bytes(out)
            node = parent
        raise FormatError("a MAR label doesn't end")

    def keys(self) -> list[tuple[int, bytes]]:
        """Every name the trie holds, with its number."""
        out: list[tuple[int, bytes]] = []
        stack: list[tuple[int, bytes]] = [(0, b"")]
        first, count, term, n = self._first, self._count, self._term, len(self._first)
        while stack:
            node, prefix = stack.pop()
            if term[node] >= 0:
                out.append((term[node], prefix))
            c0 = first[node]
            for child in range(c0, c0 + count[node]):
                if child >= n:
                    raise FormatError("a MAR trie's node points past its nodes")
                stack.append((child, prefix + self._label(child)))
        out.sort()
        return out


def read_mar(data: bytes) -> list[str]:
    """The names of a MAR file, by number."""
    if data[:4] != MAR_MAGIC:
        raise FormatError("not a MAR name dictionary")
    last: Exception | None = None
    starts = [4, 8]  # the dictionary follows the signature (a version word between them is allowed for)
    if data[4:20] == MARISA_HEADER:  # marisa's own file header kept after the signature
        starts.insert(0, 20)
    for start in starts:
        try:
            trie = Trie(_Stream(data, start))
            keys = trie.keys()
        except (FormatError, IndexError, ValueError, struct.error) as exc:
            last = exc
            continue
        names = [""] * (keys[-1][0] + 1 if keys else 0)
        for i, k in keys:
            names[i] = k.decode("utf-8", "replace")
        return names
    raise FormatError(f"the MAR name dictionary doesn't read: {last}")


@dataclass
class RootFile:
    name: str
    ckey: bytes
    size: int


def _split(name: str, packages: dict[str, int]) -> tuple[int, str] | None:
    """The longest package a full name begins with (compared without regard to case, as CascLib does) and the
    rest of the name with the separators after the package taken off."""
    low = name.lower()
    cuts = [i for i, c in enumerate(low) if c in "/\\"]
    for i in reversed(cuts):
        for end in (i + 1, i):  # a package written with its separator, or without
            p = packages.get(low[:end])
            if p is not None and end < len(low):
                return p, name[end:].lstrip("/\\")
    return None


def read_root(data: bytes, stats: dict | None = None) -> list[RootFile]:
    """Every file an MNDX root names. ``stats`` (when given) gets what was read, for the folder's notes."""
    stats = stats if stats is not None else {}
    stats["signature"] = bytes(data[:4]).decode("latin-1")
    if data[:4] != MAGIC:
        kind = "TVFS (a newer root layout)" if data[:4] == b"TVFS" else repr(bytes(data[:4]))
        raise FormatError(f"the root file isn't MNDX: it starts with {kind}")
    header_version, format_version = struct.unpack_from("<II", data, 4)
    stats["version"] = f"{header_version}.{format_version}"
    if header_version not in (1, 2) or not 1 <= format_version <= 2:
        raise FormatError(f"MNDX version {header_version}.{format_version} isn't one Dark STL reads")
    at = 12 + (8 if header_version == 2 else 0)
    (mar_off, mar_count, mar_size, ent_off, ent_count, name_count, ent_size) = struct.unpack_from("<7I", data, at)
    if mar_count != 3 or mar_size != 20 or ent_size != CKEY_ENTRY.itemsize:
        raise FormatError(f"the MNDX root's tables aren't laid out as expected ({mar_count} name dictionaries of "
                          f"{mar_size} bytes, entries of {ent_size})")
    mars: dict[int, list[str]] = {}
    order: list[list[str]] = []
    for i in range(mar_count):
        index, size_lo, size_hi, off_lo, off_hi = struct.unpack_from("<5I", data, mar_off + i * mar_size)
        size, off = size_lo | size_hi << 32, off_lo | off_hi << 32
        if off + size > len(data):
            raise FormatError("an MNDX name dictionary runs past the end of the root")
        names = read_mar(data[off:off + size])
        mars[index] = names
        order.append(names)
    if set(mars) != {0, 1, 2}:  # numbered otherwise: taken in the order they're listed
        mars = dict(enumerate(order))
    if ent_off + ent_count * ent_size > len(data):
        raise FormatError("the MNDX root's entries run past its end")
    entries = np.frombuffer(data, CKEY_ENTRY, ent_count, ent_off)
    flags = entries["flags"].astype(np.int64)
    starts = np.concatenate([[0], np.flatnonzero(flags & LAST_ENTRY) + 1])
    packages, stripped, full = mars[0], mars[1], mars[2]
    stats.update(packages=len(packages), stripped=len(stripped), full=len(full), entries=int(ent_count),
                 groups=len(starts) - 1, name_count=int(name_count), package_samples=[p for p in packages if p][:3],
                 full_samples=[n for n in full if n][:3])
    if len(starts) - 1 < name_count:
        raise FormatError(f"the MNDX root has fewer entry groups ({len(starts) - 1}) than names ({name_count})")
    stripped_index = {n: i for i, n in enumerate(stripped)}
    stripped_lower: dict[str, int] = {}
    for i, n in enumerate(stripped):
        stripped_lower.setdefault(n.lower(), i)
    package_index: dict[str, int] = {}
    for i, p in enumerate(packages):
        if p:
            package_index.setdefault(p.lower(), i)
    starts_l = starts.tolist()
    pkg_of = (flags & PACKAGE_MASK).tolist()
    used = np.zeros(ent_count, bool)

    def entry(name_i: int, package: int):
        if name_i >= len(starts_l) - 1:
            return None
        for e in range(starts_l[name_i], starts_l[name_i + 1]):
            if pkg_of[e] == package:
                return e
        return None

    def file(name: str, e: int) -> RootFile:
        used[e] = True
        return RootFile(name, bytes(entries["ckey"][e]).ljust(16, b"\0"), int(entries["size"][e]))

    out: list[RootFile] = []
    no_package = no_stripped = 0
    for name in full:  # each full name: its package and its name inside it (CascLib's FindMndxPackage)
        if not name:
            continue
        got = _split(name, package_index)
        if got is None:
            no_package += 1
            continue
        pkg, rest = got
        s = stripped_index.get(rest)
        if s is None:
            s = stripped_lower.get(rest.lower())
        e = entry(s, pkg) if s is not None else None
        if e is None:
            no_stripped += 1
            continue
        out.append(file(name, e))
    matched = len(out)
    # every entry no full name came to: its package and its name joined (no file the root lists is lost)
    for s, rest in enumerate(stripped):
        if s >= len(starts_l) - 1:
            break
        for e in range(starts_l[s], starts_l[s + 1]):
            if used[e]:
                continue
            p = pkg_of[e]
            if p < len(packages) and rest:
                pkg = packages[p].rstrip("/\\")
                out.append(file(f"{pkg}/{rest.lstrip('/')}" if pkg else rest, e))
    stats.update(matched=matched, joined=len(out) - matched, no_package=no_package, no_stripped=no_stripped)
    return out
