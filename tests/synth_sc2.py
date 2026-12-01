"""Builders for synthetic StarCraft II files: MAR name dictionaries (marisa LOUDS tries), the MNDX root, a CASC
storage (``.build.info``, build config, encoding file, local indexes, ``data.000`` with BLTE frames, raw and
zlib), M3 models and ``.m3a`` animation files, textures and the game data that names units, written to the
layouts the readers follow (docs/PLAN.md, "Reading StarCraft II files")."""

from __future__ import annotations

import hashlib
import math
import struct
from pathlib import Path

import numpy as np

from darkstl.importers.sc2.formats import blte, casc
from darkstl.importers.sc2.formats import m3 as M
from darkstl.textures import dds

# ---------------------------------------------------------------------------
# MAR (marisa-trie LOUDS) dictionaries


def _vec(b: bytes) -> bytes:
    return struct.pack("<Q", len(b)) + b + b"\0" * (-len(b) % 8)


def _bitvec(bits: list[bool]) -> bytes:
    arr = np.packbits(np.array(bits, np.uint8), bitorder="little").tobytes() if bits else b""
    arr += b"\0" * (-len(arr) % 8)
    ranks = b"\0" * (12 * (len(bits) // 512 + 1)) if bits else b""  # rank index: skipped by the reader
    return _vec(arr) + struct.pack("<II", len(bits), sum(bits)) + _vec(ranks) + _vec(b"") + _vec(b"")


def _flat(values: list[int]) -> bytes:
    size = max((v.bit_length() for v in values), default=0)
    bits = [bool(v >> k & 1) for v in values for k in range(size)]
    units = np.packbits(np.array(bits, np.uint8), bitorder="little").tobytes() if bits else b""
    units += b"\0" * (-len(units) % 8)
    return _vec(units) + struct.pack("<IIQ", size, (1 << size) - 1, len(values))


class _Node:
    def __init__(self, label: bytes = b""):
        self.label = label
        self.children: dict[int, _Node] = {}
        self.terminal = False
        self.key: bytes | None = None


def _char_trie(keys: list[bytes]) -> _Node:
    root = _Node()
    for k in keys:
        n = root
        for c in k:
            n = n.children.setdefault(c, _Node(bytes([c])))
        n.terminal, n.key = True, k
    return root


def _compress(n: _Node) -> None:
    for c, child in list(n.children.items()):
        while len(child.children) == 1 and not child.terminal:
            (only,) = child.children.values()
            only.label = child.label + only.label
            child = only
        n.children[c] = child
        _compress(child)


def _bfs(root: _Node) -> list[_Node]:
    order = [root]
    for n in order:
        order.extend(n.children[c] for c in sorted(n.children))
    return order


def trie(keys: list[bytes], mode: str = "tail") -> tuple[bytes, dict[bytes, int], dict[bytes, int]]:
    """A LOUDS trie of ``keys`` (``mode``: ``tail`` longer labels in a text tail, ``next`` in a trie of their
    reversed text, ``plain`` one byte per node). Returns its bytes, each key's number and each key's node."""
    root = _char_trie(sorted(set(keys)))
    if mode != "plain":
        _compress(root)
    order = _bfs(root)
    ids = {id(n): i for i, n in enumerate(order)}
    louds = [True, False]
    for n in order:
        louds += [True] * len(n.children) + [False]
    terminal = [n.terminal for n in order]
    link = [len(n.label) > 1 for n in order]
    labels = [n.label for n in order if len(n.label) > 1]
    link_ids: dict[bytes, int] = {}
    tail = b""
    nxt = b""
    if mode == "tail":
        for lab in labels:
            if lab not in link_ids:
                link_ids[lab] = len(tail)
                tail += lab + b"\0"
    elif mode == "next" and labels:
        nxt, _num, nodes = trie([lab[::-1] for lab in labels], "plain")
        link_ids = {lab: nodes[lab[::-1]] for lab in labels}
    bases = bytearray()
    extras = []
    for n in order:
        if len(n.label) > 1:
            lid = link_ids[n.label]
            bases.append(lid & 0xFF)
            extras.append(lid >> 8)
        else:
            bases.append(n.label[0] if n.label else 0)
    out = _bitvec(louds) + _bitvec(terminal) + _bitvec(link) + _vec(bytes(bases)) + _flat(extras)
    out += _vec(tail) + _bitvec([])
    if mode == "next" and labels:
        out += nxt
    out += _vec(b"\0" * 12) + struct.pack("<II", len(root.children), 0)
    numbers, nodes, k = {}, {}, 0
    for n in order:
        if n.terminal:
            numbers[n.key] = k
            nodes[n.key] = ids[id(n)]
            k += 1
    return out, numbers, nodes


def mar(keys: list[str], mode: str = "tail") -> tuple[bytes, dict[str, int]]:
    data, numbers, _ = trie([k.encode() for k in keys], mode)
    return b"MAR\0" + data, {k.decode(): v for k, v in numbers.items()}


def package_of(name: str) -> str:
    return "/".join(name.split("/")[:3])


def mndx(files: list[tuple[str, bytes, int]], mode: str = "tail", header_version: int = 2,
         package_text=None, full_names=None, mar_base: int = 0) -> bytes:
    """An MNDX root naming ``(full name, content key, size)`` files. ``package_text`` writes MAR 0's package names
    otherwise (another case, a separator at the end); ``full_names`` picks MAR 2's names (some left out, say);
    ``mar_base`` numbers the MAR infos from it."""
    packages = sorted({package_of(n) for n, _c, _s in files})
    stripped = sorted({n[len(package_of(n)) + 1:] for n, _c, _s in files})
    shown = {p: (package_text(p) if package_text else p) for p in packages}
    m0, shown_ids = mar(list(shown.values()), mode)
    pkg_ids = {p: shown_ids[shown[p]] for p in packages}
    m1, str_ids = mar(stripped, mode)
    names = [n for n, _c, _s in files]
    m2, _ = mar(full_names(names) if full_names else names, mode)
    groups: dict[int, list[tuple[int, bytes, int]]] = {}
    for n, ckey, size in files:
        groups.setdefault(str_ids[n[len(package_of(n)) + 1:]], []).append((pkg_ids[package_of(n)], ckey, size))
    entries = b""
    for s in range(len(stripped)):
        g = groups[s]
        for i, (p, ckey, size) in enumerate(g):
            flags = p | (M_LAST if i == len(g) - 1 else 0)
            entries += struct.pack("<I16sI", flags, ckey, size)
    head = struct.pack("<4sII", b"MNDX", header_version, 2) + (struct.pack("<II", 90000, 90000)
                                                                if header_version == 2 else b"")
    at = len(head) + 28
    mar_info_at = at
    at += 3 * 20
    blobs, infos = b"", b""
    for i, blob in enumerate((m0, m1, m2)):
        infos += struct.pack("<5I", i + mar_base, len(blob), 0, at + len(blobs), 0)
        blobs += blob + b"\0" * (-len(blob) % 8)
    ent_at = at + len(blobs)
    head += struct.pack("<7I", mar_info_at, 3, 20, ent_at, len(entries) // 24, len(stripped), 24)
    return head + infos + blobs + entries


M_LAST = 0x80000000


# ---------------------------------------------------------------------------
# CASC storage


def _encoding(entries: list[tuple[bytes, bytes, int]], page_kb: int = 1) -> bytes:
    page_size = page_kb * 1024
    entries = sorted(entries)
    pages, cur = [], b""
    firsts = []
    for ckey, ekey, size in entries:
        rec = b"\x01" + size.to_bytes(5, "big") + ckey + ekey
        if len(cur) + len(rec) > page_size:
            pages.append(cur)
            cur = b""
        if not cur:
            firsts.append(ckey)
        cur += rec
    if cur:
        pages.append(cur)
    pages = [p + b"\0" * (page_size - len(p)) for p in pages]
    espec = b"z\0"
    head = b"EN" + bytes([1, 16, 16]) + page_kb.to_bytes(2, "big") + page_kb.to_bytes(2, "big") + \
        len(pages).to_bytes(4, "big") + (0).to_bytes(4, "big") + b"\0" + len(espec).to_bytes(4, "big")
    table = b"".join(f + hashlib.md5(p).digest() for f, p in zip(firsts, pages))
    return head + espec + table + b"".join(pages)


def _index_file(bucket: int, rows: list[tuple[bytes, int, int, int]]) -> bytes:
    head = struct.pack("<HBBBBBBQ", 7, bucket, 0, 4, 5, 9, 30, 1 << 30)
    body = b""
    for ekey, archive, offset, size in sorted(rows):
        body += ekey[:9] + ((archive << 30) | offset).to_bytes(5, "big") + struct.pack("<I", size)
    out = struct.pack("<II", len(head), 0) + head
    out += b"\0" * (-len(out) % 16)
    return out + struct.pack("<II", len(body), 0) + body


def casc_install(root: Path, files: dict[str, bytes], frames: dict[str, list[tuple[str, int]]] | None = None,
                 mode: str = "tail", product: str = "s2", build_info: str | None = None,
                 root_data: bytes | None = None) -> dict:
    """A Battle.net install of ``files`` (names below SC2Data): ``frames`` gives a file's BLTE frames as (mode,
    length) pieces (the default: one stored frame); ``build_info`` the text of ``.build.info`` (``{build_key}``
    and ``{version}`` filled in); ``root_data`` a root file of its own. Returns the keys written."""
    frames = frames or {}
    data_dir = root / "SC2Data"
    (data_dir / "data").mkdir(parents=True, exist_ok=True)
    stored: list[tuple[bytes, bytes]] = []  # (ekey, blte)
    enc_entries = []
    listed = []

    def put(content: bytes, pieces: list[tuple[str, int]] | None = None, table: bool = True) -> tuple[bytes, bytes]:
        chunks, at = [], 0
        for m, n in pieces or [("N", len(content))]:
            chunks.append((m, content[at:at + n]))
            at += n
        if at < len(content):
            chunks.append(("N", content[at:]))
        b = blte.encode(chunks, table=table or len(chunks) > 1)
        ckey, ekey = hashlib.md5(content).digest(), hashlib.md5(b).digest()
        stored.append((ekey, b))
        return ckey, ekey

    for i, (name, content) in enumerate(sorted(files.items())):
        ckey, ekey = put(content, frames.get(name), table=bool(i % 2))
        enc_entries.append((ckey, ekey, len(content)))
        listed.append((name, ckey, len(content)))
    if root_data is None:
        root_data = mndx(listed, mode)
    root_ckey, root_ekey = put(root_data, [("Z", len(root_data))])
    enc_entries.append((root_ckey, root_ekey, len(root_data)))
    enc = _encoding(enc_entries)
    enc_ckey, enc_ekey = put(enc, [("Z", 300), ("N", len(enc))])
    config = f"# Build Configuration\n\nroot = {root_ckey.hex()}\nencoding = {enc_ckey.hex()} {enc_ekey.hex()}\n"
    build_key = hashlib.md5(config.encode()).hexdigest()
    conf = data_dir / "config" / build_key[:2] / build_key[2:4] / build_key
    conf.parent.mkdir(parents=True, exist_ok=True)
    conf.write_text(config)
    blob = bytearray()
    buckets: dict[int, list] = {}
    for ekey, b in stored:
        offset = len(blob)
        size = casc.DATA_HEADER + len(b)
        blob += ekey[::-1] + struct.pack("<IHII", size, 0, 0, 0) + b
        buckets.setdefault(casc.bucket_of(ekey), []).append((ekey, 0, offset, size))
    (data_dir / "data" / "data.000").write_bytes(bytes(blob))
    for bucket, rows in buckets.items():
        (data_dir / "data" / f"{bucket:02x}00000001.idx").write_bytes(_index_file(bucket, rows))
        # an older version of the bucket, which the reader must pass over
        (data_dir / "data" / f"{bucket:02x}00000000.idx").write_bytes(_index_file(bucket, []))
    if build_info is None:
        build_info = ("Branch!STRING:0|Active!DEC:1|Build Key!HEX:16|CDN Key!HEX:16|Version!STRING:0|Product!STRING:0\n"
                      f"eu|1|{{build_key}}|{'0' * 32}|5.0.14.93272|{product}\n")
    with open(root / ".build.info", "w", encoding="utf-8", newline="") as f:
        f.write(build_info.replace("{build_key}", build_key))
    return {"build_key": build_key, "root": root_ckey, "files": {n: c for n, c, _s in listed}}


# ---------------------------------------------------------------------------
# M3


class M3Writer:
    def __init__(self):
        self.sections: list[tuple[str, int, bytes, int]] = [("MD34", 11, b"", 1)]

    def add(self, tag: str, version: int, data: bytes, count: int) -> M.Ref:
        if count == 0:
            return M.Ref(0, 0, 0)
        self.sections.append((tag, version, data, count))
        return M.Ref(count, len(self.sections) - 1, 0)

    def text(self, s: str) -> M.Ref:
        b = s.encode() + b"\0"
        return self.add("CHAR", 0, b, len(b))

    def array(self, tag: str, values) -> M.Ref:
        a = np.ascontiguousarray(values, M.PRIMITIVES[tag])
        return self.add(tag, 0, a.tobytes(), len(a))

    def structs(self, tag: str, version: int, items: list[dict]) -> M.Ref:
        return self.add(tag, version, b"".join(M.pack(tag, version, it) for it in items), len(items))

    def finish(self, model: M.Ref) -> bytes:
        body = bytearray(b"\0" * 24)
        body += b"\xaa" * (-len(body) % 16)
        offsets = [0]
        for _tag, _v, data, _n in self.sections[1:]:
            offsets.append(len(body))
            body += data
            body += b"\xaa" * (-len(body) % 16)
        index_at = len(body)
        for (tag, version, _data, count), off in zip(self.sections, offsets):
            body += tag.encode()[::-1] + struct.pack("<III", off, count, version)
        body[0:24] = b"43DM" + struct.pack("<II", index_at, len(self.sections)) + \
            struct.pack("<3I", model.entries, model.index, model.flags)
        return bytes(body)


def quat_z(angle: float) -> tuple[float, float, float, float]:
    return (0.0, 0.0, math.sin(angle / 2), math.cos(angle / 2))


def quat_x(angle: float) -> tuple[float, float, float, float]:
    return (math.sin(angle / 2), 0.0, 0.0, math.cos(angle / 2))


VERTEX_FLAGS = 0x1 | 0x20 | 0x40 | 0x800000 | 0x20000 | 0x1000000  # position, 4 weights, normal, uv0, tangent
ARM_ROT, ARM_LOC, ROOT_ROT = 0x5EED0001, 0x5EED0002, 0x5EED0003


def _sequences(w: M3Writer, seqs: list[tuple[str, int, list[tuple[int, str, list[int], list]]]]) -> dict:
    """SEQS, STC_ and STG_ for ``(name, length in ms, [(anim id, 'sd3v'|'sd4q', times, keys)])``."""
    seq_items, stc_items, stg_items = [], [], []
    for si, (name, length, tracks) in enumerate(seqs):
        ids, refs, sd3, sd4 = [], [], [], []
        for ident, kind, times, keys in tracks:
            frames = w.array("I32_", times)
            if kind == "sd3v":
                sd3.append({"frames": frames, "keys": w.array("VEC3", keys), "fend": times[-1]})
                refs.append((2 << 16) | (len(sd3) - 1))
            else:
                sd4.append({"frames": frames, "keys": w.array("QUAT", keys), "fend": times[-1]})
                refs.append((3 << 16) | (len(sd4) - 1))
            ids.append(ident)
        stc_items.append({"name": w.text(f"{name}_full"), "anim_ids": w.array("U32_", ids),
                          "anim_refs": w.array("U32_", refs), "sd3v": w.structs("SD3V", 0, sd3),
                          "sd4q": w.structs("SD4Q", 0, sd4)})
        stg_items.append({"name": w.text(name), "stc_indices": w.array("U32_", [si])})
        seq_items.append({"id": -1, "index": -1, "name": w.text(name), "anim_ms_start": 0, "anim_ms_end": length,
                          "bounding_sphere": (0, 0, 0, 1, 1, 1, 1)})
    return {"sequences": w.structs("SEQS", 2, seq_items), "stc": w.structs("STC_", 4, stc_items),
            "stg": w.structs("STG_", 0, stg_items)}


def _layer(w: M3Writer, path: str | None) -> M.Ref:
    if path is None:
        return M.Ref(0, 0, 0)
    return w.structs("LAYR", 25, [{"color_bitmap": w.text(path),
                                   "color_value": M.AnimRef(0, (255, 255, 255, 255))}])


def model_m3(scale: float = 1.0, skinned: bool = True, sequences: bool = True, name: str = "Marine",
             textures: dict | None = None) -> bytes:
    """A model: a 1 x 2 quad standing on the ground (two regions: a body of two triangles on the bones, and a
    visor triangle with a second material), two bones (Root; Arm one unit up), the material layers of
    ``textures``, and one sequence ("Stand": the Arm turns a quarter about Z over a second)."""
    textures = textures if textures is not None else {
        "diff": "Assets\\Textures\\Marine_Diffuse.dds", "norm": "Assets\\Textures\\Marine_Normal.dds",
        "spec": "Assets\\Textures\\Marine_Specular.tga"}
    w = M3Writer()
    pos = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 2], [0, 0, 2], [0.2, 0, 1.6], [0.8, 0, 1.6], [0.5, 0, 1.9]],
                   np.float32) * scale
    n = len(pos)
    rows = np.zeros(n, [("pos", "<f4", 3), ("w", "u1", 4), ("l", "u1", 4), ("n", "u1", 4), ("uv", "<i2", 2),
                        ("t", "u1", 4)])
    rows["pos"] = pos
    # the bottom vertices follow Root, the top ones the Arm (lookups into each region's slice of the bone lookup)
    weights = [[255, 0, 0, 0], [255, 0, 0, 0], [255, 0, 0, 0], [255, 0, 0, 0], [255, 0, 0, 0], [255, 0, 0, 0],
               [255, 0, 0, 0]]
    lookups = [[0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    rows["w"] = weights if skinned else 0
    rows["l"] = lookups if skinned else 0
    rows["n"] = [128, 0, 128, 255]  # facing -Y
    uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0], [0.2, 0.2], [0.8, 0.2], [0.5, 0.05]])
    rows["uv"] = np.round(uv * 2048).astype(np.int16)
    rows["t"] = [255, 128, 128, 255]
    faces = [0, 1, 2, 0, 2, 3, 0, 1, 2]  # body: two triangles; visor: one (relative to its first vertex)
    regions = [
        {"first_vertex_index": 0, "vertex_count": 4, "first_face_index": 0, "face_count": 6, "bone_count": 2,
         "first_bone_lookup_index": 0, "bone_lookup_count": 2, "vertex_lookups_used": 1, "unknown04": 1,
         "root_bone": 0, "uv_multiply": 16.0, "uv_offset": 0.0},
        {"first_vertex_index": 4, "vertex_count": 3, "first_face_index": 6, "face_count": 3, "bone_count": 1,
         "first_bone_lookup_index": 2, "bone_lookup_count": 1, "vertex_lookups_used": 1, "unknown04": 1,
         "root_bone": 1, "uv_multiply": 16.0, "uv_offset": 0.0},
    ]
    batches = [{"region_index": 0, "material_reference_index": 0, "bone": -1},
               {"region_index": 1, "material_reference_index": 1, "bone": -1}]
    div = {"faces": w.array("U16_", faces), "regions": w.structs("REGN", 5, regions),
           "batches": w.structs("BAT_", 1, batches), "instances": 1}
    bones = [
        {"id": -1, "name": w.text("Root"), "flags": 0x800 | 0x2000, "parent": -1,
         "location": M.AnimRef(0, (0.0, 0.0, 0.0)), "rotation": M.AnimRef(ROOT_ROT, (0.0, 0.0, 0.0, 1.0)),
         "scale": M.AnimRef(0, (1.0, 1.0, 1.0)), "batching": M.AnimRef(0, (1,))},
        {"id": -1, "name": w.text("Arm"), "flags": 0x800 | 0x2000 | 0x200, "parent": 0,
         "location": M.AnimRef(ARM_LOC, (0.0, 0.0, 1.0 * scale)), "rotation": M.AnimRef(ARM_ROT, (0, 0, 0, 1.0)),
         "scale": M.AnimRef(0, (1.0, 1.0, 1.0)), "batching": M.AnimRef(0, (1,))},
    ]
    irefs = [np.eye(4), np.eye(4)]
    irefs[1][2, 3] = -1.0 * scale  # the inverse of the Arm's place, one unit up
    std = [{"name": w.text(f"{name}_Body"), "blend_mode": 0, "layer_diff": _layer(w, textures.get("diff")),
            "layer_norm": _layer(w, textures.get("norm")), "layer_spec": _layer(w, textures.get("spec")),
            "layer_emis1": _layer(w, None)},
           {"name": w.text(f"{name}_Visor"), "blend_mode": 2,
            "layer_diff": _layer(w, textures.get("visor", "Assets\\Textures\\Visor.dds"))}]
    seq = {}
    if sequences and skinned:
        seq = _sequences(w, [("Stand", 1000, [(ARM_ROT, "sd4q", [0, 500, 1000],
                                                [quat_z(0), quat_z(math.pi / 4), quat_z(math.pi / 2)]),
                                               (ARM_LOC, "sd3v", [0, 1000], [(0, 0, 1.0 * scale)] * 2)])])
    modl = {
        "model_name": w.text(name), "flags": 0x80d53, "vertex_flags": VERTEX_FLAGS,
        "vertices": w.array("U8__", np.frombuffer(rows.tobytes(), np.uint8)),
        "divisions": w.structs("DIV_", 2, [div]), "bone_lookup": w.array("U16_", [0, 1, 1]),
        "bones": w.structs("BONE", 1, bones) if skinned else M.Ref(0, 0, 0),
        "bone_rests": w.structs("IREF", 0, [{"matrix": m} for m in irefs]) if skinned else M.Ref(0, 0, 0),
        "material_references": w.structs("MATM", 0, [{"type": 1, "material_index": 0},
                                                      {"type": 1, "material_index": 1}]),
        "materials_standard": w.structs("MAT_", 20, std), "boundings": (0, 0, 0, 1, 1, 2, 2),
        **seq,
    }
    return w.finish(w.structs("MODL", 23, [modl]))


def animation_m3a(ident: int = ARM_ROT, name: str = "Walk") -> bytes:
    """An .m3a: one sequence turning the bone keyed ``ident`` a quarter about X over half a second."""
    w = M3Writer()
    seq = _sequences(w, [(name, 500, [(ident, "sd4q", [0, 500], [quat_x(0), quat_x(math.pi / 2)])])])
    return w.finish(w.structs("MODL", 23, [{"model_name": w.text(name + "Anims"), **seq}]))


# ---------------------------------------------------------------------------
# textures and game data


def rgba_dds(px: np.ndarray) -> bytes:
    px = np.ascontiguousarray(px, np.uint8)
    return dds.build_dds("R8G8B8A8", px.shape[1], px.shape[0], px.tobytes())


def bc1_dds(colour: tuple[int, int, int], size: int = 4) -> bytes:
    r, g, b = (c * m // 255 for c, m in zip(colour, (31, 63, 31)))
    c565 = (r << 11) | (g << 5) | b
    block = struct.pack("<HHI", c565, c565, 0)
    return dds.build_dds("BC1", size, size, block * ((size // 4) ** 2))


def tga(px: np.ndarray) -> bytes:
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(px, np.uint8), "RGBA").save(buf, format="TGA")
    return buf.getvalue()


def diffuse() -> np.ndarray:
    """4x4: grey; the top half team-coloured (alpha 0)."""
    px = np.full((4, 4, 4), 200, np.uint8)
    px[..., 3] = 255
    px[:2, :, 3] = 0
    return px


def dxt5nm_flat() -> np.ndarray:
    """A flat normal map kept DXT5nm style: X in alpha, Y in green, red full."""
    px = np.zeros((4, 4, 4), np.uint8)
    px[..., 0], px[..., 1], px[..., 2], px[..., 3] = 255, 128, 0, 128
    return px


ASSETS = "base.sc2assets/Assets"
LIB, VOID, CORE, NOVA = "mods/liberty.sc2mod", "mods/void.sc2mod", "mods/core.sc2mod", "campaigns/novastoryassets.sc2campaign"
GAMESTRINGS = "Unit/Name/Marine=Space Marine\r\nUnit/Name/Barracks=Barracks\r\nButton/Name/Stim=Stimpack\r\n"
MODELDATA = ('<?xml version="1.0" encoding="utf-8"?>\n<Catalog>\n'
             '  <CModel id="MarineModel"><Model value="Assets\\Units\\Terran\\Marine\\Marine.m3"/></CModel>\n'
             '</Catalog>\n')
ACTORDATA = ('<?xml version="1.0" encoding="utf-8"?>\n<Catalog>\n'
             '  <CActorUnit id="Marine" unitName="Marine"><Model value="MarineModel"/></CActorUnit>\n'
             '  <CActorUnit id="Barracks" unitName="Barracks"/>\n'
             '</Catalog>\n')


def game_files() -> dict[str, bytes]:
    """The files of a small StarCraft II: names below SC2Data -> contents."""
    unit = f"{ASSETS}/Units/Terran/Marine"
    return {
        f"{LIB}/{unit}/Marine.m3": model_m3(),
        f"{VOID}/{unit}/Marine.m3": model_m3(scale=2.0),  # overrides liberty's: twice the size
        f"{VOID}/{unit}/Marine_Walk.m3a": animation_m3a(),
        f"{VOID}/{unit}/Other.m3a": animation_m3a(0x0BAD0BAD, "Dance"),  # keys no bone of the marine
        f"{LIB}/{ASSETS}/Portraits/Terran/MarinePortrait.m3": model_m3(skinned=False, name="MarinePortrait"),
        f"{LIB}/{ASSETS}/Buildings/Terran/Barracks/Barracks.m3": model_m3(skinned=False, name="Barracks"),
        f"{LIB}/{ASSETS}/Doodads/Agria_Rock/Agria_Rock.m3": model_m3(skinned=False, name="Agria_Rock"),
        f"{LIB}/{ASSETS}/Effects/Terran/Explosion/Explosion.m3": model_m3(skinned=False, name="Explosion"),
        f"{NOVA}/{ASSETS}/Units/Terran/Nova/Nova.m3": model_m3(name="Nova"),
        f"{LIB}/{ASSETS}/Textures/Marine_Diffuse.dds": rgba_dds(diffuse()),
        f"{LIB}/{ASSETS}/Textures/Marine_Normal.dds": rgba_dds(dxt5nm_flat()),
        f"{LIB}/{ASSETS}/Textures/Marine_Specular.tga": tga(np.full((4, 4, 4), 90, np.uint8)),
        f"{CORE}/{ASSETS}/Textures/Visor.dds": bc1_dds((0, 0, 255)),
        f"{VOID}/{ASSETS}/Textures/Visor.dds": bc1_dds((255, 0, 0)),  # what void's models see
        f"{LIB}/enus.sc2data/LocalizedData/GameStrings.txt": b"\xef\xbb\xbf" + GAMESTRINGS.encode(),
        f"{LIB}/base.sc2data/GameData/ModelData.xml": MODELDATA.encode(),
        f"{LIB}/base.sc2data/GameData/ActorData.xml": ACTORDATA.encode(),
        f"{LIB}/base.sc2data/GameData/UnitData.xml": b'<Catalog><CUnit id="Marine"/><CUnit id="Barracks"/></Catalog>',
    }


# The .build.info of a real StarCraft II install (5.0.17.98745), as Battle.net writes it: Windows line ends, a
# blank line at the end and the Product column EMPTY (its CDN Path, tpr/sc2, says which game it is). The build
# key is the synthetic storage's; the CDN servers are left out.
REAL_BUILD_INFO = (
    "Branch!STRING:0|Active!DEC:1|Build Key!HEX:16|CDN Key!HEX:16|Install Key!HEX:16|IM Size!DEC:4|"
    "CDN Path!STRING:0|CDN Hosts!STRING:0|CDN Servers!STRING:0|Tags!STRING:0|Armadillo!STRING:0|"
    "Last Activated!STRING:0|Version!STRING:0|KeyRing!HEX:16|Product!STRING:0\r\n"
    "us|1|{build_key}|de36748846d0782e2463277e452e8e1b|||tpr/sc2|level3.blizzard.com us.cdn.blizzard.com|"
    "http://cdn.example/?maxhosts=4 https://cdn.example/?fallback=1|Windows code US? acct-USA? geoip-US? enUS "
    "speech?:Windows code US? acct-USA? geoip-US? enUS text?|||5.0.17.98745||\r\n"
    "\r\n")


def install(root: Path, mode: str = "tail", build_info: str | None = None, **kw) -> dict[str, bytes]:
    """A StarCraft II install (CASC storage) of :func:`game_files`, some of them in several zlib and raw frames."""
    files = game_files()
    big = f"{LIB}/{ASSETS}/Units/Terran/Marine/Marine.m3"
    frames = {big: [("Z", 200), ("N", 100), ("Z", len(files[big]))],
              f"{VOID}/{ASSETS}/Units/Terran/Marine/Marine.m3": [("Z", 10 ** 9)]}
    casc_install(root, files, frames, mode, build_info=build_info, **kw)
    (root / "StarCraft II.exe").write_bytes(b"MZ")
    return files


def loose(root: Path) -> dict[str, bytes]:
    """The same files as a CascView extraction keeping the mod folders."""
    files = game_files()
    for name, data in files.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return files
