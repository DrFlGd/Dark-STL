"""BLTE: how CASC keeps each file, as one or more frames, each stored, zlib-compressed or encrypted.

``BLTE``, then the header size (big-endian, 0 when the file is a single frame without a table), then, when there
is a table, a flags byte (0x0F), the frame count (24 bits, big-endian) and per frame its stored size, its full
size (both 32-bit big-endian) and an MD5 of the stored frame (a 0x10 flags byte adds a 16-byte checksum of the
full frame). Each frame starts with its mode: ``N`` stored, ``Z`` zlib, ``F`` a BLTE file inside, ``E``
encrypted (with a key Blizzard ships separately: Dark STL doesn't read those and says so).
"""

from __future__ import annotations

import zlib

from ....errors import Encrypted, FormatError

MAGIC = b"BLTE"


class EncryptedError(Encrypted):
    """A frame is encrypted (``E``); StarCraft II hardly uses them, and Dark STL can't read them."""


def frames(data: bytes) -> list[tuple[int, int, bytes]]:
    """The frames of a BLTE file: (stored size, full size or -1 when unknown, stored bytes with the mode)."""
    if data[:4] != MAGIC:
        raise FormatError("not a BLTE file")
    head = int.from_bytes(data[4:8], "big")
    if head == 0:
        return [(len(data) - 8, -1, data[8:])]
    if head < 12 or head > len(data):
        raise FormatError("BLTE header is cut short")
    flags = data[8]
    count = int.from_bytes(data[9:12], "big")
    size = 40 if flags == 0x10 else 24
    if 12 + count * size > head:
        raise FormatError("BLTE frame table is cut short")
    out = []
    pos = head
    for i in range(count):
        at = 12 + i * size
        stored = int.from_bytes(data[at:at + 4], "big")
        full = int.from_bytes(data[at + 4:at + 8], "big")
        if pos + stored > len(data):
            raise FormatError("BLTE frame runs past the end of the file")
        out.append((stored, full, data[pos:pos + stored]))
        pos += stored
    return out


def decode_frame(frame: bytes, full: int = -1) -> bytes:
    if not frame:
        return b""
    mode = frame[:1]
    body = frame[1:]
    if mode == b"N":
        out = body
    elif mode == b"Z":
        try:
            out = zlib.decompress(body)
        except zlib.error as exc:
            raise FormatError(f"a zlib frame doesn't decompress: {exc}") from None
    elif mode == b"F":
        out = decode(body)
    elif mode == b"E":
        raise EncryptedError("the file is encrypted (a BLTE 'E' frame); Dark STL can't read encrypted files")
    else:
        raise FormatError(f"unknown BLTE frame mode {mode!r}")
    if full >= 0 and len(out) != full:
        raise FormatError(f"a BLTE frame decoded to {len(out)} bytes, not {full}")
    return out


def decode(data: bytes) -> bytes:
    """The file a BLTE stream holds."""
    return b"".join(decode_frame(f, full) for _stored, full, f in frames(data))


def encode(chunks: list[tuple[str, bytes]], table: bool = True) -> bytes:
    """A BLTE file of ``(mode, data)`` frames, modes ``N`` and ``Z`` (and ``E``: the data as given), for tests and
    for writing copies."""
    import hashlib

    stored = []
    for mode, data in chunks:
        body = zlib.compress(data) if mode == "Z" else data
        stored.append((mode.encode() + body, len(data)))
    if not table:
        if len(stored) != 1:
            raise ValueError("a BLTE file without a table holds one frame")
        return MAGIC + b"\0\0\0\0" + stored[0][0]
    head = 12 + 24 * len(stored)
    out = bytearray(MAGIC + head.to_bytes(4, "big") + b"\x0f" + len(stored).to_bytes(3, "big"))
    for frame, full in stored:
        out += len(frame).to_bytes(4, "big") + full.to_bytes(4, "big") + hashlib.md5(frame).digest()
    for frame, _ in stored:
        out += frame
    return bytes(out)
