"""Builders for synthetic Bethesda game files: BSA (104 zlib, 105 LZ4) and BA2 (general and texture) archives, NIF
files for each Bethesda stream (34 Fallout 3 / New Vegas, 83 Skyrim, 100 Skyrim Special Edition, 130 Fallout 4)
with skinned and rigid shapes, ``.kf`` animations, Fallout 4 ``.bgsm`` material files, plugins with model
records (compressed and localized ones) and string tables, laid out as the readers expect (docs/PLAN.md,
"Reading Bethesda games' files"), and whole installs of each game made of them."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np
import synth_havok as H

from darkstl.importers.bethesda.formats import lz4
from darkstl.textures import dds

UNIT = 0.0142875

# ---------------------------------------------------------------------------
# Archives


def build_bsa(files: dict[str, bytes], version: int = 104, compress: bool = True, embed_names: bool = False,
              toggle: set[str] | None = None) -> bytes:
    """A BSA holding ``files`` (path -> bytes). Name hashes are left 0 (the reader doesn't use them). ``toggle``:
    files kept the other way from the archive's default (compressed or not)."""
    toggle = {t.lower() for t in (toggle or set())}
    folders: dict[str, list[tuple[str, bytes, str]]] = {}
    for path, data in files.items():
        p = path.replace("/", "\\").lower()
        folder, _, name = p.rpartition("\\")
        folders.setdefault(folder, []).append((name, data, path.replace("\\", "/").lower()))
    flags = 0x1 | 0x2 | (0x4 if compress else 0) | (0x100 if embed_names else 0)
    order = sorted(folders)
    file_names = b"".join(n.encode() + b"\0" for f in order for n, _d, _p in folders[f])
    dir_names_len = sum(len(f) + 1 for f in order)
    n_files = sum(len(v) for v in folders.values())
    rec_size = 24 if version == 105 else 16
    folder_block = 36 + rec_size * len(order)
    data_start = folder_block + sum(len(f) + 2 + 16 * len(folders[f]) for f in order) + len(file_names)
    payloads, recs, at = [], [], data_start
    for f in order:
        frecs = []
        for name, data, full in folders[f]:
            packed = compress != (full in toggle)
            body = data
            if packed:
                body = struct.pack("<I", len(data)) + (lz4.encode_frame_stored(data) if version == 105
                                                       else zlib.compress(data))
            if embed_names:
                fn = (f + "\\" + name).encode()
                body = bytes([len(fn)]) + fn + body
            size = len(body) | (0x40000000 if full in toggle else 0)
            frecs.append((size, at))
            payloads.append(body)
            at += len(body)
        recs.append(frecs)
    out = bytearray(struct.pack("<4s8I", b"BSA\0", version, 36, flags, len(order), n_files, dir_names_len,
                                len(file_names), 0))
    offset = folder_block
    for f, frecs in zip(order, recs):
        if version == 105:
            out += struct.pack("<QIIQ", 0, len(frecs), 0, offset + len(file_names))
        else:
            out += struct.pack("<QII", 0, len(frecs), offset + len(file_names))
        offset += len(f) + 2 + 16 * len(frecs)
    for f, frecs in zip(order, recs):
        out += bytes([len(f) + 1]) + f.encode() + b"\0"
        for size, off in frecs:
            out += struct.pack("<QII", 0, size, off)
    out += file_names
    assert len(out) == data_start
    for body in payloads:
        out += body
    return bytes(out)


def build_ba2_general(files: dict[str, bytes], compress: bool = True, version: int = 1) -> bytes:
    names = list(files)
    header = 24 + 36 * len(names)
    recs, body, at = [], bytearray(), header
    for n in names:
        data = files[n]
        stored = zlib.compress(data) if compress else data
        recs.append(struct.pack("<I4sIIQIII", 0, n.rsplit(".", 1)[-1][:4].encode().ljust(4, b"\0"), 0, 0x100100, at,
                                len(stored) if compress else 0, len(data), 0xBAADF00D))
        body += stored
        at += len(stored)
    table = b"".join(struct.pack("<H", len(n)) + n.replace("/", "\\").encode() for n in names)
    return (struct.pack("<4sI4sIQ", b"BTDX", version, b"GNRL", len(names), at) + b"".join(recs) + bytes(body)
            + table)


def build_ba2_textures(files: dict[str, bytes], version: int = 1) -> bytes:
    """A texture BA2 holding the DDS files ``files`` (each one chunk with every mip)."""
    names = list(files)
    infos = [dds.parse_dds(files[n]) for n in names]
    header = 24 + sum(24 + 24 for _ in names)
    recs, body, at = bytearray(), bytearray(), header
    for n, info in zip(names, infos):
        data = files[n]
        raw = data[info.data_offset:]
        dxgi = struct.unpack_from("<I", data, 128)[0] if data[0x54:0x58] == b"DX10" else \
            {"BC1": 71, "BC2": 74, "BC3": 77, "BC4": 80, "BC5": 83, "R8G8B8A8": 28, "MASK": 28}[info.codec]
        packed = zlib.compress(raw)
        recs += struct.pack("<I4sIBBHHHBBBB", 0, b"dds\0", 0, 0, 1, 24, info.height, info.width, info.mipmaps, dxgi,
                            0, 8)
        recs += struct.pack("<QIIHHI", at, len(packed), len(raw), 0, info.mipmaps - 1, 0xBAADF00D)
        body += packed
        at += len(packed)
    table = b"".join(struct.pack("<H", len(n)) + n.replace("/", "\\").encode() for n in names)
    return struct.pack("<4sI4sIQ", b"BTDX", version, b"DX10", len(names), at) + bytes(recs) + bytes(body) + table


# ---------------------------------------------------------------------------
# NIF files

USER = {34: 11, 83: 12, 100: 12, 130: 12}


def sized(s: str) -> bytes:
    b = s.encode("cp1252")
    return struct.pack("<I", len(b)) + b


class NifWriter:
    def __init__(self, bsver: int):
        self.bsver = bsver
        self.strings: list[str] = []
        self.blocks: list[tuple[str, bytes]] = []

    def s(self, text: str | None) -> bytes:
        if text is None or text == "":
            return struct.pack("<i", -1)
        if text not in self.strings:
            self.strings.append(text)
        return struct.pack("<i", self.strings.index(text))

    def reserve(self) -> int:
        self.blocks.append(("", b""))
        return len(self.blocks) - 1

    def put(self, i: int, type_: str, data: bytes) -> int:
        self.blocks[i] = (type_, bytes(data))
        return i

    def add(self, type_: str, data: bytes) -> int:
        self.blocks.append((type_, bytes(data)))
        return len(self.blocks) - 1

    def build(self, roots: list[int] | None = None) -> bytes:
        out = bytearray(b"Gamebryo File Format, Version 20.2.0.7\n")
        out += struct.pack("<IBII", 0x14020007, 1, USER.get(self.bsver, 12), len(self.blocks))
        out += struct.pack("<I", self.bsver)

        def es(text: str) -> bytes:
            b = text.encode() + b"\0"
            return bytes([len(b)]) + b

        out += es("Dark STL tests")
        if self.bsver > 130:
            out += struct.pack("<I", 0)
        if self.bsver < 131:
            out += es("")
        out += es("")
        if self.bsver >= 103:
            out += es("")
        types = list(dict.fromkeys(t for t, _ in self.blocks))
        out += struct.pack("<H", len(types)) + b"".join(sized(t) for t in types)
        out += b"".join(struct.pack("<H", types.index(t)) for t, _ in self.blocks)
        out += b"".join(struct.pack("<I", len(d)) for _, d in self.blocks)
        out += struct.pack("<II", len(self.strings), max((len(s) for s in self.strings), default=0))
        out += b"".join(sized(s) for s in self.strings)
        out += struct.pack("<I", 0)
        for _, d in self.blocks:
            out += d
        roots = roots if roots is not None else [0]
        out += struct.pack("<I", len(roots)) + b"".join(struct.pack("<i", r) for r in roots)
        return bytes(out)

    # -- block bodies --------------------------------------------------------------------------------------------

    def net(self, name: str | None, shader_type: int | None = None) -> bytes:
        pre = struct.pack("<I", shader_type) if shader_type is not None else b""
        return pre + self.s(name) + struct.pack("<Ii", 0, -1)

    def av(self, name: str, t=(0, 0, 0), r=None, scale: float = 1.0, props: list[int] | None = None) -> bytes:
        r = np.eye(3) if r is None else np.asarray(r)
        out = self.net(name)
        out += struct.pack("<I", 14) if self.bsver > 26 else struct.pack("<H", 14)
        out += struct.pack("<3f", *t) + struct.pack("<9f", *np.asarray(r, np.float64).reshape(-1)) + struct.pack("<f", scale)
        if self.bsver <= 34:
            props = props or []
            out += struct.pack("<I", len(props)) + b"".join(struct.pack("<i", p) for p in props)
        return out + struct.pack("<i", -1)

    def node(self, name: str, children: list[int], t=(0, 0, 0), r=None, type_: str = "NiNode",
             at: int | None = None) -> int:
        data = self.av(name, t, r) + struct.pack("<I", len(children)) + b"".join(struct.pack("<i", c) for c in children)
        if self.bsver < 130:
            data += struct.pack("<I", 0)
        return self.put(at, type_, data) if at is not None else self.add(type_, data)

    def tri_shape(self, name: str, data: int, skin: int = -1, shader: int = -1, props: list[int] | None = None,
                  t=(0, 0, 0)) -> int:
        out = self.av(name, t, props=props) + struct.pack("<ii", data, skin)
        out += struct.pack("<Iib", 0, -1, 0)
        if self.bsver > 34:
            out += struct.pack("<ii", shader, -1)
        return self.add("NiTriShape", out)

    def tri_data(self, positions, normals, uvs, tris) -> int:
        n = len(positions)
        out = struct.pack("<iHBBB", 0, n, 0, 0, 1) + np.asarray(positions, "<f4").tobytes()
        out += struct.pack("<H", 1 if uvs is not None else 0)
        if self.bsver > 34:
            out += struct.pack("<I", 0)
        out += struct.pack("<B", 1) + np.asarray(normals, "<f4").tobytes()
        out += struct.pack("<4f", 0, 0, 0, 1) + struct.pack("<B", 0)
        if uvs is not None:
            out += np.asarray(uvs, "<f4").tobytes()
        out += struct.pack("<Hi", 0, -1)
        tris = np.asarray(tris, "<u2")
        out += struct.pack("<HIB", len(tris), len(tris) * 3, 1) + tris.tobytes()
        out += struct.pack("<H", 0)
        return self.add("NiTriShapeData", out)

    def skin_instance(self, data: int, partition: int, root: int, bones: list[int],
                      type_: str = "NiSkinInstance") -> int:
        out = struct.pack("<iiiI", data, partition, root, len(bones)) + b"".join(struct.pack("<i", b) for b in bones)
        if type_ == "BSDismemberSkinInstance":
            out += struct.pack("<I", 1) + struct.pack("<HH", 257, 32)
        return self.add(type_, out)

    @staticmethod
    def transform(m: np.ndarray) -> bytes:
        return struct.pack("<9f", *m[:3, :3].reshape(-1)) + struct.pack("<3f", *m[:3, 3]) + struct.pack("<f", 1.0)

    def skin_data(self, bone_transforms: list[np.ndarray], weights: list[list[tuple[int, float]]] | None) -> int:
        out = self.transform(np.eye(4)) + struct.pack("<IB", len(bone_transforms), 1 if weights else 0)
        for i, m in enumerate(bone_transforms):
            out += self.transform(m) + struct.pack("<4f", 0, 0, 0, 1)
            ws = weights[i] if weights else []
            out += struct.pack("<H", len(ws)) + b"".join(struct.pack("<Hf", v, w) for v, w in ws)
        return self.add("NiSkinData", out)

    def sse_partition(self, vertex_data: bytes, desc: int, vsize: int, n_vert: int, tris, bones: list[int],
                      bone_idx, weights) -> int:
        tris = np.asarray(tris, "<u2")
        out = struct.pack("<IIIQ", 1, len(vertex_data), vsize, desc) + vertex_data
        out += struct.pack("<5H", n_vert, len(tris), len(bones), 0, 4) + np.asarray(bones, "<u2").tobytes()
        out += struct.pack("<B", 1) + np.arange(n_vert, dtype="<u2").tobytes()
        out += struct.pack("<B", 1) + np.asarray(weights, "<f4").tobytes()
        out += struct.pack("<B", 1) + tris.tobytes()
        out += struct.pack("<B", 1) + np.asarray(bone_idx, "u1").tobytes()
        out += struct.pack("<BB", 0, 0) + struct.pack("<Q", desc) + tris.tobytes()
        return self.add("NiSkinPartition", out)

    def bs_tri_shape(self, name: str, vertex_data: bytes, desc: int, n_vert: int, tris, skin: int = -1,
                     shader: int = -1, inline: bool = True, type_: str = "BSTriShape", t=(0, 0, 0)) -> int:
        tris = np.asarray(tris, "<u2")
        out = self.av(name, t) + struct.pack("<4f", 0, 0, 0, 1) + struct.pack("<iii", skin, shader, -1)
        out += struct.pack("<Q", desc)
        out += struct.pack("<I", len(tris)) if self.bsver >= 130 else struct.pack("<H", len(tris))
        size = len(vertex_data) + len(tris) * 6 if inline else 0
        out += struct.pack("<HI", n_vert, size)
        if inline:
            out += vertex_data + tris.tobytes()
        if self.bsver == 100:
            out += struct.pack("<I", 0)
        return self.add(type_, out)

    def bs_skin(self, root: int, bones: list[int], transforms: list[np.ndarray]) -> int:
        data = struct.pack("<I", len(transforms))
        for m in transforms:
            data += struct.pack("<4f", 0, 0, 0, 1) + struct.pack("<9f", *m[:3, :3].reshape(-1)) + \
                struct.pack("<3f", *m[:3, 3]) + struct.pack("<f", 1.0)
        bd = self.add("BSSkin::BoneData", data)
        inst = struct.pack("<iiI", root, bd, len(bones)) + b"".join(struct.pack("<i", b) for b in bones) + \
            struct.pack("<I", 0)
        return self.add("BSSkin::Instance", inst)

    def texture_set(self, textures: list[str]) -> int:
        return self.add("BSShaderTextureSet", struct.pack("<I", len(textures)) + b"".join(sized(t) for t in textures))

    def lighting_shader(self, texture_set: int, name: str = "", flags1: int = 0x82400301, root_material: str = "",
                        uv_scale=(1.0, 1.0)) -> int:
        out = self.net(name, shader_type=0) + struct.pack("<II", flags1, 0x8021)
        out += struct.pack("<4f", 0, 0, *uv_scale) + struct.pack("<i", texture_set) + struct.pack("<4f", 0, 0, 0, 1)
        if self.bsver >= 130:
            out += self.s(root_material)
        out += b"\0" * 40
        return self.add("BSLightingShaderProperty", out)

    def pp_lighting(self, texture_set: int) -> int:
        out = self.net("") + struct.pack("<HIIIf", 1, 1, 0x82000000, 1, 1.0) + struct.pack("<Ii", 3, texture_set)
        out += struct.pack("<fiff", 0, 0, 4, 1)
        return self.add("BSShaderPPLightingProperty", out)

    # -- animations ----------------------------------------------------------------------------------------------

    def sequence(self, name: str, tracks: list[tuple[str, int]], start: float, stop: float) -> int:
        out = self.s(name) + struct.pack("<II", len(tracks), 1)
        for node, interp in tracks:
            out += struct.pack("<iiB", interp, -1, 26) + self.s(node) + self.s("") + self.s("NiTransformController")
            out += self.s("") + self.s("")
        out += struct.pack("<fiIfffi", 1.0, -1, 0, 1.0, start, stop, -1) + self.s("Bip01")
        if self.bsver > 28:
            out += struct.pack("<H", 0)
        return self.add("NiControllerSequence", out)

    def transform_interp(self, data: int, t=(0, 0, 0), q=(1, 0, 0, 0)) -> int:
        return self.add("NiTransformInterpolator", struct.pack("<3f4ffi", *t, *q, 1.0, data))

    def transform_data(self, times: list[float], quats: list[tuple], trans: list[tuple] | None = None) -> int:
        out = struct.pack("<II", len(times), 1)
        for t, q in zip(times, quats):
            out += struct.pack("<5f", t, *q)
        if trans:
            out += struct.pack("<II", len(trans), 1) + b"".join(struct.pack("<4f", t, *v) for t, v in zip(times, trans))
        else:
            out += struct.pack("<I", 0)
        out += struct.pack("<I", 0)
        return self.add("NiTransformData", out)

    def bspline_interp(self, start: float, stop: float, points_t, points_q, t=(0, 0, 0)) -> int:
        """A compressed B-spline interpolator over control points of translation (n, 3) and rotation (n, 4)."""
        pt = np.asarray(points_t, np.float64)
        pq = np.asarray(points_q, np.float64)
        n = len(pq)
        t_off, t_half = 0.0, max(float(np.abs(pt).max()), 1e-6)
        r_off, r_half = 0.0, 1.0
        shorts = np.concatenate([np.round(pt.reshape(-1) / t_half * 32767), np.round(pq.reshape(-1) * 32767)])
        spline = self.add("NiBSplineData", struct.pack("<I", 0) + struct.pack("<I", len(shorts)) +
                          shorts.astype("<i2").tobytes())
        basis = self.add("NiBSplineBasisData", struct.pack("<I", n))
        out = struct.pack("<ffii", start, stop, spline, basis) + struct.pack("<3f4ff", *t, 1, 0, 0, 0, 1.0)
        out += struct.pack("<III", 0, n * 3, 0xFFFF) + struct.pack("<6f", t_off, t_half, r_off, r_half, 3.4e38, 3.4e38)
        return self.add("NiBSplineCompTransformInterpolator", out)


def pack_vertices(positions, uvs, normals, joints=None, weights=None, fo4: bool = True) -> tuple[bytes, int, int]:
    """Packed BSTriShape vertices and their BSVertexDesc: half-float positions for Fallout 4, floats for SSE."""
    n = len(positions)
    attrs = 0x1 | 0x2 | 0x8 | (0x40 if joints is not None else 0)
    rows = []
    pos_size = 8 if fo4 else 16
    uv_off = pos_size
    nrm_off = uv_off + 4
    skin_off = nrm_off + 4
    size = skin_off + (12 if joints is not None else 0)
    for i in range(n):
        p = positions[i]
        row = (np.array([*p, 0], "<f2").tobytes() if fo4 else np.array([*p, 0], "<f4").tobytes())
        row += np.array(uvs[i], "<f2").tobytes()
        nb = np.clip(np.round((np.asarray(normals[i]) + 1) / 2 * 255), 0, 255).astype("u1")
        row += nb.tobytes() + b"\x80"
        if joints is not None:
            row += np.array(weights[i], "<f2").tobytes() + np.array(joints[i], "u1").tobytes()
        rows.append(row)
    desc = (size // 4) | ((uv_off // 4) << 4) | ((nrm_off // 4) << 12) | \
        (((skin_off // 4) << 24) if joints is not None else 0) | (attrs << 44)
    return b"".join(rows), desc, size


# ---------------------------------------------------------------------------
# The models the tests use: a skinned strip with two bones and a rigid sword

STRIP = np.array([[0, 0, 0], [2, 0, 0], [0, 0, 2], [2, 0, 2], [0, 0, 4], [2, 0, 4]], np.float64) * 10
STRIP_UV = np.array([[0, 1], [1, 1], [0, 0.5], [1, 0.5], [0, 0], [1, 0]], np.float64)
STRIP_N = np.tile([0, -1, 0], (6, 1)).astype(np.float64)
STRIP_TRIS = [(0, 1, 3), (0, 3, 2), (2, 3, 5), (2, 5, 4)]
JOINTS = np.array([[0, 0, 0, 0]] * 4 + [[1, 0, 0, 0]] * 2)
WEIGHTS = np.array([[1, 0, 0, 0]] * 4 + [[1, 0, 0, 0]] * 2, np.float64)
ROOT_BONE, ARM_BONE = "NPC Root [Root]", "NPC Arm"
ARM_AT = np.array([0, 0, 20.0])


def _translate(t) -> np.ndarray:
    m = np.eye(4)
    m[:3, 3] = t
    return m


def skinned_model(bsver: int, texture_set: list[str], root_material: str = "", flags1: int = 0x82400303) -> bytes:
    """A NIF with the strip skinned to two bones (``NPC Root [Root]`` at the origin, ``NPC Arm`` 20 units up), as
    each game keeps it."""
    w = NifWriter(bsver)
    root = w.reserve()
    bone_root = w.node(ROOT_BONE, [], t=(0, 0, 0))
    arm = w.node(ARM_BONE, [], t=tuple(ARM_AT))
    inv = [np.eye(4), _translate(-ARM_AT)]
    ts = w.texture_set(texture_set)
    children = [bone_root, arm]
    if bsver == 34:
        shader = w.pp_lighting(ts)
        data = w.tri_data(STRIP, STRIP_N, STRIP_UV, STRIP_TRIS)
        sd = w.skin_data(inv, [[(i, 1.0) for i in range(4)], [(4, 1.0), (5, 1.0)]])
        inst = w.skin_instance(sd, -1, root, [bone_root, arm], "BSDismemberSkinInstance")
        shape = w.tri_shape("Body", data, inst, props=[shader])
    elif bsver == 83:
        shader = w.lighting_shader(ts, flags1=flags1)
        data = w.tri_data(STRIP, STRIP_N, STRIP_UV, STRIP_TRIS)
        sd = w.skin_data(inv, [[(i, 1.0) for i in range(4)], [(4, 1.0), (5, 1.0)]])
        inst = w.skin_instance(sd, -1, root, [bone_root, arm])
        shape = w.tri_shape("Body", data, inst, shader)
    elif bsver == 100:
        shader = w.lighting_shader(ts, flags1=flags1)
        vdata, desc, vsize = pack_vertices(STRIP, STRIP_UV, STRIP_N, JOINTS, WEIGHTS, fo4=False)
        sd = w.skin_data(inv, None)
        part = w.sse_partition(vdata, desc, vsize, len(STRIP), STRIP_TRIS, [0, 1], JOINTS, WEIGHTS)
        inst = w.skin_instance(sd, part, root, [bone_root, arm], "BSDismemberSkinInstance")
        shape = w.bs_tri_shape("Body", vdata, desc, len(STRIP), STRIP_TRIS, inst, shader, inline=False)
    else:
        shader = w.lighting_shader(ts, name=root_material, root_material="", flags1=0x80400201)
        vdata, desc, _ = pack_vertices(STRIP, STRIP_UV, STRIP_N, JOINTS, WEIGHTS, fo4=True)
        skin = w.bs_skin(root, [bone_root, arm], inv)
        shape = w.bs_tri_shape("Body", vdata, desc, len(STRIP), STRIP_TRIS, skin, shader, type_="BSSubIndexTriShape")
    children.append(shape)
    w.node("Scene Root", children, at=root, type_="BSFadeNode" if bsver > 34 else "NiNode")
    return w.build([root])


SWORD = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 10], [1, 0, 10]], np.float64)
SWORD_TRIS = [(0, 1, 3), (0, 3, 2)]


def rigid_model(bsver: int, texture_set: list[str], offset=(5, 0, 0)) -> bytes:
    """A sword: one rigid shape placed ``offset`` from the scene root, and an editor marker that isn't shown."""
    w = NifWriter(bsver)
    root = w.reserve()
    ts = w.texture_set(texture_set)
    uv = np.array([[0, 1], [1, 1], [0, 0], [1, 0]], np.float64)
    nrm = np.tile([0, -1, 0], (4, 1)).astype(np.float64)
    if bsver in (34, 83):
        data = w.tri_data(SWORD, nrm, uv, SWORD_TRIS)
        if bsver == 34:
            shape = w.tri_shape("Blade", data, props=[w.pp_lighting(ts)], t=offset)
        else:
            shape = w.tri_shape("Blade", data, shader=w.lighting_shader(ts), t=offset)
    else:
        vdata, desc, _ = pack_vertices(SWORD, uv, nrm, fo4=bsver >= 130)
        shader = w.lighting_shader(ts)
        shape = w.bs_tri_shape("Blade", vdata, desc, len(SWORD), SWORD_TRIS, -1, shader, t=offset)
    marker_data = w.tri_data(SWORD, nrm, uv, SWORD_TRIS) if bsver in (34, 83) else None
    kids = [shape]
    if marker_data is not None:
        kids.append(w.tri_shape("EditorMarker", marker_data))
    w.node("Scene Root", kids, at=root, type_="BSFadeNode" if bsver > 34 else "NiNode")
    return w.build([root])


def skeleton_nif(bsver: int) -> bytes:
    w = NifWriter(bsver)
    root = w.reserve()
    arm = w.node(ARM_BONE, [], t=tuple(ARM_AT))
    bone_root = w.node(ROOT_BONE, [arm])
    w.node("Skeleton", [bone_root], at=root)
    return w.build([root])


def kf_file(name: str = "SpecialIdle", spline: bool = False) -> bytes:
    """A Fallout 3 animation turning ``NPC Arm`` a quarter turn about Z over one second (30 frames)."""
    w = NifWriter(34)
    seq = w.reserve()
    q0 = (1, 0, 0, 0)
    q1 = (np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4))
    if spline:
        n = 4
        qs = [q0, q0, q1, q1]
        ts = [tuple(ARM_AT)] * n
        interp = w.bspline_interp(0.0, 1.0, ts, qs)
    else:
        data = w.transform_data([0.0, 1.0], [q0, q1], [tuple(ARM_AT), tuple(ARM_AT)])
        interp = w.transform_interp(data, tuple(ARM_AT))
    body = w.sequence(name, [(ARM_BONE, interp)], 0.0, 1.0)
    w.put(seq, "NiControllerSequence", w.blocks[body][1])
    w.blocks.pop()
    return w.build([seq])


def havok_files(pointer: int = 8, version: str = "hk_2010.2.0-r1", scale: float = 1.0) -> tuple[bytes, bytes]:
    """(skeleton.hkx, an animation turning ``NPC Arm`` a quarter about Z over 31 frames)."""
    bones = [H.HkBone(ROOT_BONE), H.HkBone(ARM_BONE, 0, tuple(ARM_AT * scale))]
    skel = H.build_hkx_packfile(H.HkScene(bones), pointer, version)
    frames = 31
    poses = np.zeros((frames, 1, 12))
    for f in range(frames):
        a = (np.pi / 2) * f / (frames - 1)
        poses[f, 0] = [*(ARM_AT * scale), 0, 0, 0, np.sin(a / 2), np.cos(a / 2), 1, 1, 1, 1]
    anim = H.spline_animation(poses, 1.0, [1], rotation_format=5)
    return skel, H.build_hkx_packfile(H.HkScene(animation=anim), pointer, version)


def bgsm(textures: list[str], version: int = 2) -> bytes:
    out = b"BGSM" + struct.pack("<II4ff", version, 3, 0, 0, 1, 1, 1.0) + struct.pack("<BIIBB", 0, 0, 0, 128, 0)
    out += bytes([1, 1, 0, 0, 0, 1, 0, 0])  # depth write, test, ..., two sided
    out += struct.pack("<BBf", 0, 0, 0)
    out += struct.pack("<Bf", 0, 1) if version < 10 else b"\0"
    out += b"\0"
    if version >= 6:
        out += b"\0"
    slots = 9
    for i in range(slots):
        t = textures[i] if i < len(textures) else ""
        b = t.encode() + b"\0" if t else b""
        out += struct.pack("<I", len(b)) + b
    return out + b"\0" * 64


def dds_rgba(colour, size: int = 4) -> bytes:
    img = np.zeros((size, size, 4), np.uint8)
    img[...] = colour
    return dds.build_dds("R8G8B8A8", size, size, img.tobytes())


def dds_bc5_flat(size: int = 4) -> bytes:
    """A two-channel (BC5) flat normal map: red and green at the middle."""
    block = bytes([128, 128, 0, 0, 0, 0, 0, 0])
    return dds.build_dds("BC5", size, size, block * 2 * ((size // 4) ** 2))


# ---------------------------------------------------------------------------
# Plugins


def subrecord(t: str, data: bytes) -> bytes:
    if len(data) > 0xFFFF:
        return b"XXXX" + struct.pack("<HI", 4, len(data)) + t.encode() + struct.pack("<H", 0) + data
    return t.encode() + struct.pack("<H", len(data)) + data


def zs(text: str) -> bytes:
    return text.encode("cp1252") + b"\0"


def record(t: str, formid: int, fields: list[tuple[str, bytes]], compress: bool = False) -> bytes:
    body = b"".join(subrecord(k, v) for k, v in fields)
    flags = 0
    if compress:
        body = struct.pack("<I", len(body)) + zlib.compress(body)
        flags |= 0x00040000
    return t.encode() + struct.pack("<IIIIHH", len(body), flags, formid, 0, 0, 0) + body


def group(label: str, records: list[bytes]) -> bytes:
    body = b"".join(records)
    return b"GRUP" + struct.pack("<I4siHHHH", 24 + len(body), label.encode(), 0, 0, 0, 0, 0) + body


def plugin(groups: dict[str, list[bytes]], masters: list[str] | None = None, localized: bool = False) -> bytes:
    fields = [("HEDR", struct.pack("<fiI", 1.7, 0, 0x800)), ("CNAM", zs("tests"))]
    for m in masters or []:
        fields += [("MAST", zs(m)), ("DATA", struct.pack("<Q", 0))]
    head = record("TES4", 0, fields)
    head = head[:8] + struct.pack("<I", 0x81 if localized else 0x1) + head[12:]
    return head + b"".join(group(k, v) for k, v in groups.items())


def strings_file(table: dict[int, str]) -> bytes:
    ids = list(table)
    data = bytearray()
    directory = bytearray()
    for i in ids:
        directory += struct.pack("<II", i, len(data))
        data += table[i].encode("utf-8") + b"\0"
    return struct.pack("<II", len(ids), len(data)) + bytes(directory) + bytes(data)


def full(text: str, localized: bool, sid: int) -> bytes:
    return struct.pack("<I", sid) if localized else zs(text)


# ---------------------------------------------------------------------------
# Whole installs

ALBEDO = (200, 100, 50, 255)


def install_skyrim(root: Path, special: bool = True) -> None:
    """Skyrim (Legendary: ``special`` False, BSA 104 with zlib and file names kept with the data; Special Edition:
    BSA 105 with LZ4) with a skinned cuirass, a sword, the people's skeleton and animations, a wolf with its own
    skeleton, a head named after its person, and a localized Skyrim.esm."""
    bsver = 100 if special else 83
    data = root / "Data"
    data.mkdir(parents=True)
    (root / ("SkyrimSE.exe" if special else "TESV.exe")).write_bytes(b"MZ")
    tex = ["textures\\armor\\iron\\cuirass.dds", "textures\\armor\\iron\\cuirass_n.dds"]
    skel, anim = havok_files(8 if special else 4)
    meshes = {
        "meshes/armor/iron/cuirass_1.nif": skinned_model(bsver, tex),
        "meshes/armor/iron/f/cuirass_1.nif": skinned_model(bsver, tex),
        "meshes/weapons/iron/longsword.nif": rigid_model(bsver, ["textures\\weapons\\iron\\sword.dds"]),
        "meshes/actors/character/character assets/skeleton.nif": skeleton_nif(bsver),
        "meshes/actors/character/character assets/skeleton.hkx": skel,
        "meshes/actors/character/animations/mt_idle.hkx": anim,
        "meshes/actors/wolf/character assets/wolf.nif": skinned_model(bsver, tex),
        "meshes/actors/wolf/character assets/skeleton.nif": skeleton_nif(bsver),
        "meshes/actors/wolf/character assets/skeleton.hkx": skel,
        "meshes/actors/wolf/animations/wolf_run.hkx": anim,
        "meshes/actors/wolf/behaviors/wolfbehavior.hkx": b"not an animation",
        "meshes/actors/character/facegendata/facegeom/skyrim.esm/00013bbd.nif": skinned_model(bsver, tex),
        "meshes/lod/ironcuirass_lod.nif": rigid_model(bsver, []),
    }
    textures = {
        "textures/armor/iron/cuirass.dds": dds_rgba(ALBEDO),
        "textures/armor/iron/cuirass_n.dds": dds_rgba((128, 128, 255, 255)),
        "textures/weapons/iron/sword.dds": dds_rgba((10, 20, 30, 255)),
    }
    version = 105 if special else 104
    if special:
        (data / "Skyrim - Meshes0.bsa").write_bytes(build_bsa(meshes, version))
        (data / "Skyrim - Textures0.bsa").write_bytes(build_bsa(textures, version, compress=False))
    else:
        (data / "Skyrim - Meshes.bsa").write_bytes(build_bsa(meshes, version, embed_names=True,
                                                             toggle={"meshes/lod/ironcuirass_lod.nif"}))
        (data / "Skyrim - Textures.bsa").write_bytes(build_bsa(textures, version, compress=False))
    # a patch archive replaces the sword's texture, and a loose file replaces the patch's
    patch = {"textures/weapons/iron/sword.dds": dds_rgba((0, 255, 0, 255))}
    (data / "Update.bsa").write_bytes(build_bsa(patch, version))
    loc = True
    recs = {
        "WEAP": [record("WEAP", 0x00012EB7, [("EDID", zs("IronSword")), ("FULL", full("Iron Sword", loc, 1)),
                                               ("MODL", zs("Weapons\\Iron\\LongSword.nif"))], compress=True)],
        "ARMO": [record("ARMO", 0x00012E49, [("EDID", zs("ArmorIronCuirass")), ("FULL", full("Iron Armor", loc, 2)),
                                               ("MODL", struct.pack("<I", 0x00012E4A))]),
                 record("ARMO", 0x0002A1B0, [("EDID", zs("SkinWolf")), ("MODL", struct.pack("<I", 0x0002A1B1))])],
        "ARMA": [record("ARMA", 0x00012E4A, [("EDID", zs("IronCuirassAA")),
                                               ("MOD2", zs("Armor\\Iron\\Cuirass_1.nif")),
                                               ("MOD3", zs("Armor\\Iron\\F\\Cuirass_1.nif"))]),
                 record("ARMA", 0x0002A1B1, [("MOD2", zs("Actors\\Wolf\\Character Assets\\wolf.nif"))])],
        "RACE": [record("RACE", 0x0001320A, [("FULL", full("Wolf", loc, 4)), ("WNAM", struct.pack("<I", 0x0002A1B0))])],
        "NPC_": [record("NPC_", 0x00013BBD, [("FULL", full("Ulfric Stormcloak", loc, 3))])],
    }
    (data / "Skyrim.esm").write_bytes(plugin(recs, localized=loc))
    strings = data / "Strings"
    strings.mkdir()
    (strings / "Skyrim_English.STRINGS").write_bytes(strings_file({1: "Iron Sword", 2: "Iron Armor",
                                                                   3: "Ulfric Stormcloak", 4: "Wolf"}))
    loose = data / "textures" / "weapons" / "iron"
    loose.mkdir(parents=True)
    (loose / "sword.dds").write_bytes(dds_rgba((255, 0, 0, 255)))


def install_fallout3(root: Path, new_vegas: bool = False) -> None:
    data = root / "Data"
    data.mkdir(parents=True)
    (root / ("FalloutNV.exe" if new_vegas else "Fallout3.exe")).write_bytes(b"MZ")
    tex = ["textures\\creatures\\dog\\dog.dds", "textures\\creatures\\dog\\dog_n.dds"]
    meshes = {
        "meshes/creatures/dog/skeleton.nif": skeleton_nif(34),
        "meshes/creatures/dog/dogbody.nif": skinned_model(34, tex),
        "meshes/creatures/dog/specialidle.kf": kf_file("SpecialIdle"),
        "meshes/creatures/dog/locomotion/forward.kf": kf_file("Forward", spline=True),
        "meshes/weapons/1handpistol/10mmpistol.nif": rigid_model(34, ["textures\\weapons\\10mm.dds"]),
        "meshes/characters/_male/skeleton.nif": skeleton_nif(34),
    }
    textures = {"textures/creatures/dog/dog.dds": dds_rgba(ALBEDO),
                "textures/creatures/dog/dog_n.dds": dds_rgba((128, 128, 255, 255)),
                "textures/weapons/10mm.dds": dds_rgba((1, 2, 3, 255))}
    (data / "Fallout - Meshes.bsa").write_bytes(build_bsa(meshes, 104))
    (data / "Fallout - Textures.bsa").write_bytes(build_bsa(textures, 104, compress=False))
    recs = {
        "WEAP": [record("WEAP", 0x0000434F, [("FULL", zs("10mm Pistol")),
                                               ("MODL", zs("Weapons\\1HandPistol\\10mmPistol.NIF"))])],
        "CREA": [record("CREA", 0x00012345, [("FULL", zs("Dogmeat")), ("MODL", zs("Creatures\\Dog\\Skeleton.nif")),
                                               ("NIFZ", zs("DogBody.nif") + b"\0")])],
    }
    (data / ("FalloutNV.esm" if new_vegas else "Fallout3.esm")).write_bytes(plugin(recs))


def install_fallout4(root: Path) -> None:
    data = root / "Data"
    data.mkdir(parents=True)
    (root / "Fallout4.exe").write_bytes(b"MZ")
    skel, anim = havok_files(8, "hk_2014.1.0-r1")
    meshes = {
        "meshes/armor/raider/raiderchest.nif": skinned_model(130, ["Armor\\Raider\\Old_d.dds"],
                                                             root_material="Armor\\Raider\\RaiderChest.BGSM"),
        "meshes/weapons/10mmpistol/10mmpistol.nif": rigid_model(130, ["Weapons\\10mm\\10mm_d.dds"]),
        "meshes/actors/character/characterassets/skeleton.nif": skeleton_nif(130),
        "meshes/actors/character/characterassets/skeleton.hkx": skel,
        "meshes/actors/character/animations/idle.hkx": anim,
    }
    textures = {"textures/armor/raider/raiderchest_d.dds": dds_rgba(ALBEDO),
                "textures/armor/raider/raiderchest_n.dds": dds_bc5_flat(),
                "textures/weapons/10mm/10mm_d.dds": dds_rgba((9, 9, 9, 255))}
    materials = {"materials/armor/raider/raiderchest.bgsm":
                 bgsm(["Armor\\Raider\\RaiderChest_d.dds", "Armor\\Raider\\RaiderChest_n.dds"])}
    (data / "Fallout4 - Meshes.ba2").write_bytes(build_ba2_general(meshes))
    (data / "Fallout4 - Materials.ba2").write_bytes(build_ba2_general(materials, compress=False))
    (data / "Fallout4 - Textures1.ba2").write_bytes(build_ba2_textures(textures))
    recs = {"WEAP": [record("WEAP", 0x0004822B, [("FULL", full("10mm", True, 7)),
                                                   ("MODL", zs("Weapons\\10mmPistol\\10mmPistol.nif"))])],
            "ARMO": [record("ARMO", 0x00100, [("FULL", full("Raider Chest Piece", True, 8)),
                                               ("INDX", struct.pack("<H", 0)), ("MODL", struct.pack("<I", 0x00101))])],
            "ARMA": [record("ARMA", 0x00101, [("MOD2", zs("Armor\\Raider\\RaiderChest.nif"))])]}
    (data / "Fallout4.esm").write_bytes(plugin(recs, localized=True))
    s = data / "Strings"
    s.mkdir()
    (s / "Fallout4_en.STRINGS").write_bytes(strings_file({7: "10mm Pistol", 8: "Raider Chest Piece"}))
