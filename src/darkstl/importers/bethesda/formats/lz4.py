"""LZ4 decompression (Skyrim Special Edition's archives): frames and blocks.

The ``lz4`` package does it when installed (it ships with the app); otherwise a pure-Python decoder that follows
the LZ4 block and frame format descriptions (lz4.github.io/lz4) is used. It's slower but small files (models)
decode in a moment.
"""

from __future__ import annotations

import struct

from ....errors import FormatError

try:  # pragma: no cover - which one depends on the install
    import lz4.block as _lz4_block
    import lz4.frame as _lz4_frame
except ImportError:  # pragma: no cover
    _lz4_block = _lz4_frame = None

FRAME_MAGIC = 0x184D2204


def decode_block(src: bytes | memoryview, size: int | None = None, pure: bool = False) -> bytes:
    """One LZ4 block. ``size``: the decompressed size, when known."""
    if _lz4_block is not None and not pure and size is not None:
        try:
            return _lz4_block.decompress(bytes(src), uncompressed_size=size)
        except Exception as exc:  # noqa: BLE001 - said plainly
            raise FormatError(f"LZ4 block doesn't decompress: {exc}") from None
    out = _decode(bytes(src), b"")
    if size is not None and len(out) != size:
        raise FormatError(f"LZ4 block gave {len(out)} bytes, not {size}")
    return out


def decode_frame(src: bytes, size: int | None = None, pure: bool = False) -> bytes:
    """An LZ4 frame (magic 0x184D2204), its blocks one after another."""
    if _lz4_frame is not None and not pure:
        try:
            return _lz4_frame.decompress(src)
        except Exception as exc:  # noqa: BLE001
            raise FormatError(f"LZ4 frame doesn't decompress: {exc}") from None
    if len(src) < 7 or struct.unpack_from("<I", src, 0)[0] != FRAME_MAGIC:
        raise FormatError("Not an LZ4 frame")
    flg = src[4]
    if flg >> 6 != 1:
        raise FormatError("LZ4 frame of an unknown version")
    block_checksum = bool(flg & 0x10)
    content_size = bool(flg & 0x08)
    dict_id = bool(flg & 0x01)
    i = 6 + (8 if content_size else 0) + (4 if dict_id else 0) + 1  # + header checksum
    out = bytearray()
    while i + 4 <= len(src):
        (bsize,) = struct.unpack_from("<I", src, i)
        i += 4
        if bsize == 0:
            break  # end mark
        raw = bool(bsize & 0x80000000)
        bsize &= 0x7FFFFFFF
        block = src[i:i + bsize]
        i += bsize + (4 if block_checksum else 0)
        if raw:
            out += block
        else:
            # linked blocks may refer back into earlier ones: decode with what came before as the start
            out += _decode(bytes(block), bytes(out[-65536:]))
    if size is not None and len(out) != size:
        raise FormatError(f"LZ4 frame gave {len(out)} bytes, not {size}")
    return bytes(out)


def _decode(src: bytes, prefix: bytes) -> bytes:
    """A block, decoded after ``prefix`` (the window of the blocks before it, which it may copy from)."""
    out = bytearray(prefix)
    i, n = 0, len(src)
    while i < n:
        token = src[i]
        i += 1
        lit = token >> 4
        if lit == 15:
            while True:
                b = src[i]
                i += 1
                lit += b
                if b != 255:
                    break
        out += src[i:i + lit]
        i += lit
        if i >= n:
            break
        offset = src[i] | (src[i + 1] << 8)
        i += 2
        match = (token & 15) + 4
        if (token & 15) == 15:
            while True:
                b = src[i]
                i += 1
                match += b
                if b != 255:
                    break
        if offset == 0 or offset > len(out):
            raise FormatError("LZ4 block refers back past its start")
        start = len(out) - offset
        if match <= offset:
            out += out[start:start + match]
        else:
            chunk = bytes(out[start:])
            reps, rest = divmod(match, offset)
            out += chunk * reps + chunk[:rest]
    return bytes(out[len(prefix):])


def encode_frame_stored(data: bytes) -> bytes:
    """An LZ4 frame keeping ``data`` as one block of literals (what tests and small tools need; not compression)."""
    desc = bytes([0x40 | 0x20, 0x70])  # version 1, independent blocks, 4 MB blocks
    head = struct.pack("<I", FRAME_MAGIC) + desc + bytes([(xxh32(desc) >> 8) & 0xFF])
    return head + encode_block_literals(data, framed=True) + struct.pack("<I", 0)


def encode_block_literals(data: bytes, framed: bool = False) -> bytes:
    """``data`` as an LZ4 block of one literal run (``framed``: with the frame's block size before it)."""
    body = bytearray()
    n = len(data)
    if n >= 15:
        body.append(0xF0)
        rest = n - 15
        while rest >= 255:
            body.append(255)
            rest -= 255
        body.append(rest)
    else:
        body.append(n << 4)
    body += data
    return struct.pack("<I", len(body)) + bytes(body) if framed else bytes(body)


_P1, _P2, _P3, _P4, _P5 = 2654435761, 2246822519, 3266489917, 668265263, 374761393


def xxh32(data: bytes, seed: int = 0) -> int:
    """xxHash32 of a short input (an LZ4 frame's header checksum)."""
    m = 0xFFFFFFFF

    def rotl(x: int, r: int) -> int:
        return ((x << r) | (x >> (32 - r))) & m

    n, i = len(data), 0
    if n >= 16:
        v = [(seed + _P1 + _P2) & m, (seed + _P2) & m, seed & m, (seed - _P1) & m]
        while i + 16 <= n:
            for k in range(4):
                (w,) = struct.unpack_from("<I", data, i)
                v[k] = (rotl((v[k] + w * _P2) & m, 13) * _P1) & m
                i += 4
        h = (rotl(v[0], 1) + rotl(v[1], 7) + rotl(v[2], 12) + rotl(v[3], 18)) & m
    else:
        h = (seed + _P5) & m
    h = (h + n) & m
    while i + 4 <= n:
        (w,) = struct.unpack_from("<I", data, i)
        h = (rotl((h + w * _P3) & m, 17) * _P4) & m
        i += 4
    while i < n:
        h = (rotl((h + data[i] * _P5) & m, 11) * _P1) & m
        i += 1
    h ^= h >> 15
    h = (h * _P2) & m
    h ^= h >> 13
    h = (h * _P3) & m
    h ^= h >> 16
    return h
