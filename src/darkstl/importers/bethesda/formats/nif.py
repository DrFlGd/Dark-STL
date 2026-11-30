"""NIF files as Bethesda's games keep them: Fallout 3 and New Vegas (Bethesda stream 34), Skyrim (83), Skyrim
Special Edition (100) and Fallout 4 (130), all NIF version 20.2.0.7.

The header names every block's type and gives its size, so each block is found without reading the ones before
it and blocks Dark STL doesn't need (collision, particles, controllers it doesn't play) are skipped. The layouts
follow the NifTools project's format description (nif.xml); nothing is copied from its tools.

Read here: the scene graph (``NiNode`` and the Bethesda node types: name, transform, children, and in
Fallout 3 / New Vegas the properties), triangle shapes (``NiTriShape``/``NiTriStrips`` with their data, and
``BSTriShape`` and its kinds with packed vertices: half floats, bytes for normals, 4 bone weights and indices
per vertex), skins (``NiSkinInstance``/``BSDismemberSkinInstance`` + ``NiSkinData`` + ``NiSkinPartition``,
Fallout 4's ``BSSkin::Instance`` + ``BSSkin::BoneData``), shader properties and their texture sets, and the
blocks of ``.kf`` animations (``NiControllerSequence``, transform and B-spline interpolators).

Matrices: a NIF ``Matrix33`` is read row by row and turns a column vector (``v' = R v``); a node's local matrix
is ``T · R · s``. A skin's bone transform carries a point of the shape into the bone's space, so in the pose the
file was made in ``world(bone) · skin(bone)`` is where the shape sits. (Checked against a skinned file of the
NifTools test set: every bone gives the same placement this way, and a different one each the other way.)
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

from ....errors import FormatError

HEADER_PREFIXES = (b"Gamebryo File Format, Version ", b"NetImmerse File Format, Version ")
V20_2_0_7 = 0x14020007

NODE_TYPES = {"NiNode", "BSFadeNode", "BSLeafAnimNode", "BSTreeNode", "BSMultiBoundNode", "BSOrderedNode",
              "BSValueNode", "NiBillboardNode", "NiSwitchNode", "NiLODNode", "BSRangeNode", "BSBlastNode",
              "BSDamageStage", "BSDebrisNode", "NiBone", "BSMasterParticleSystem", "NiBSAnimationNode",
              "NiBSParticleNode", "RootCollisionNode", "NiSortAdjustNode", "AvoidNode", "BSDistantObjectInstancedNode",
              "BSWeakReferenceNode", "NiCollisionSwitch"}
TRI_GEOM = {"NiTriShape", "NiTriStrips", "BSSegmentedTriShape", "BSLODTriShape"}
BS_TRI = {"BSTriShape", "BSSubIndexTriShape", "BSMeshLODTriShape", "BSDynamicTriShape"}
SKIP_NODES = {"RootCollisionNode"}  # collision geometry, not the model

# BSVertexDesc attribute flags
VA_POSITION, VA_UV, VA_UV2, VA_NORMAL, VA_TANGENT, VA_COLORS, VA_SKINNED = 0x1, 0x2, 0x4, 0x8, 0x10, 0x20, 0x40
VA_EYEDATA, VA_FULLPREC = 0x100, 0x400

# Skyrim / Fallout 4 lighting shader flags 1
SLSF1_SKINNED = 0x2
SLSF1_MODEL_SPACE_NORMALS = 0x1000


def transform(t, r, s) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = np.asarray(r, np.float64) * float(s)
    m[:3, 3] = t
    return m


@dataclass
class Block:
    index: int
    type: str


@dataclass
class AVObject(Block):
    name: str = ""
    extra: list[int] = field(default_factory=list)
    controller: int = -1
    flags: int = 0
    translation: np.ndarray = field(default_factory=lambda: np.zeros(3))
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    scale: float = 1.0
    properties: list[int] = field(default_factory=list)
    children: list[int] = field(default_factory=list)

    @property
    def local(self) -> np.ndarray:
        return transform(self.translation, self.rotation, self.scale)

    @property
    def hidden(self) -> bool:
        return bool(self.flags & 0x1)


@dataclass
class Shape(AVObject):
    data: int = -1  # NiTriShape: its NiTriShapeData / NiTriStripsData
    skin: int = -1
    shader: int = -1
    alpha: int = -1
    # read here for BSTriShape; from the data block for NiTriShape (see Nif.geometry)
    positions: np.ndarray | None = None
    normals: np.ndarray | None = None
    uvs: np.ndarray | None = None
    colors: np.ndarray | None = None
    triangles: np.ndarray | None = None
    joints: np.ndarray | None = None  # (n, 4) bone indices into the skin's bones (BSTriShape skins)
    weights: np.ndarray | None = None


@dataclass
class Geometry(Block):
    positions: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    normals: np.ndarray | None = None
    uvs: np.ndarray | None = None
    colors: np.ndarray | None = None
    triangles: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.int64))


@dataclass
class SkinInstance(Block):
    data: int = -1
    partition: int = -1
    root: int = -1
    bones: list[int] = field(default_factory=list)


@dataclass
class SkinData(Block):
    overall: np.ndarray = field(default_factory=lambda: np.eye(4))
    bone_transforms: list[np.ndarray] = field(default_factory=list)  # shape space -> bone space, per bone
    weights: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)  # (vertex indices, weights) per bone


@dataclass
class Partition:
    bones: np.ndarray
    vertex_map: np.ndarray | None
    weights: np.ndarray | None  # (nv, k)
    bone_indices: np.ndarray | None  # (nv, k), into ``bones``
    triangles: np.ndarray  # (m, 3) indices into the partition's vertices (or, with SSE's copy, the shape's)
    global_triangles: np.ndarray | None = None  # SSE: the shape's own vertex indices


@dataclass
class SkinPartition(Block):
    partitions: list[Partition] = field(default_factory=list)
    vertices: dict | None = None  # SSE: the shape's vertex data, unpacked (see _unpack_vertices)


@dataclass
class TextureSet(Block):
    textures: list[str] = field(default_factory=list)


@dataclass
class Shader(Block):
    """Any of the shader properties: what it names as textures, by slot."""

    name: str = ""
    shader_type: int = 0
    flags1: int = 0
    flags2: int = 0
    texture_set: int = -1
    textures: dict[str, str] = field(default_factory=dict)  # "albedo"/"normal"/"greyscale"... -> path (effects)
    root_material: str = ""
    uv_offset: tuple[float, float] = (0.0, 0.0)
    uv_scale: tuple[float, float] = (1.0, 1.0)


@dataclass
class Texturing(Block):
    base: int = -1  # NiSourceTexture
    normal: int = -1
    glow: int = -1


@dataclass
class SourceTexture(Block):
    file: str = ""


@dataclass
class AlphaProperty(Block):
    flags: int = 0
    threshold: int = 128


@dataclass
class BSSkinInstance(Block):
    root: int = -1
    data: int = -1
    bones: list[int] = field(default_factory=list)


@dataclass
class BSSkinBoneData(Block):
    bone_transforms: list[np.ndarray] = field(default_factory=list)


# -- animation blocks ------------------------------------------------------------------------------------------


@dataclass
class ControlledBlock:
    interpolator: int
    controller: int
    priority: int
    node: str
    property_type: str
    controller_type: str
    controller_id: str
    interpolator_id: str


@dataclass
class ControllerSequence(Block):
    name: str = ""
    blocks: list[ControlledBlock] = field(default_factory=list)
    weight: float = 1.0
    cycle: int = 0
    frequency: float = 1.0
    start: float = 0.0
    stop: float = 0.0
    accum_root: str = ""


@dataclass
class KeyGroup:
    interpolation: int
    times: np.ndarray
    values: np.ndarray  # (n, k)


@dataclass
class TransformInterpolator(Block):
    translation: np.ndarray | None = None  # None: not set (the float max the format uses)
    rotation: np.ndarray | None = None  # w, x, y, z
    scale: float | None = None
    data: int = -1


@dataclass
class TransformData(Block):
    rotation_type: int = 0
    rotations: KeyGroup | None = None  # quaternion keys, w x y z
    xyz: list[KeyGroup] = field(default_factory=list)  # Euler keys (type 4): x, y, z
    translations: KeyGroup | None = None
    scales: KeyGroup | None = None


@dataclass
class BSplineInterpolator(Block):
    start: float = 0.0
    stop: float = 0.0
    spline: int = -1
    basis: int = -1
    translation: np.ndarray | None = None
    rotation: np.ndarray | None = None
    scale: float | None = None
    handles: tuple[int, int, int] = (0xFFFF, 0xFFFF, 0xFFFF)  # translation, rotation, scale
    compact: tuple[float, ...] | None = None  # offset, half range: translation, rotation, scale


@dataclass
class BSplineData(Block):
    floats: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    shorts: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int16))


@dataclass
class BSplineBasis(Block):
    control_points: int = 0


FLT_MAX = 3.0e38


class _R:
    def __init__(self, nif: "Nif", start: int, end: int):
        self.nif, self.d, self.p, self.end = nif, nif.data, start, end

    def u8(self) -> int:
        v = self.d[self.p]
        self.p += 1
        return v

    def u16(self) -> int:
        (v,) = struct.unpack_from("<H", self.d, self.p)
        self.p += 2
        return v

    def u32(self) -> int:
        (v,) = struct.unpack_from("<I", self.d, self.p)
        self.p += 4
        return v

    def i32(self) -> int:
        (v,) = struct.unpack_from("<i", self.d, self.p)
        self.p += 4
        return v

    def u64(self) -> int:
        (v,) = struct.unpack_from("<Q", self.d, self.p)
        self.p += 8
        return v

    def f32(self) -> float:
        (v,) = struct.unpack_from("<f", self.d, self.p)
        self.p += 4
        return v

    def arr(self, dtype, n: int) -> np.ndarray:
        dt = np.dtype(dtype)
        if n < 0 or self.p + dt.itemsize * n > len(self.d):
            raise FormatError("NIF block runs past the end of the file")
        a = np.frombuffer(self.d, dt, n, self.p).copy()
        self.p += dt.itemsize * n
        return a

    def vec3(self) -> np.ndarray:
        return self.arr("<f4", 3).astype(np.float64)

    def mat33(self) -> np.ndarray:
        return self.arr("<f4", 9).astype(np.float64).reshape(3, 3)

    def string(self) -> str:
        """A string of the header's string table, by index (-1: none)."""
        i = self.i32()
        return self.nif.strings[i] if 0 <= i < len(self.nif.strings) else ""

    def sized(self) -> str:
        n = self.u32()
        if n > 1 << 20:
            raise FormatError("NIF string too long")
        s = self.d[self.p:self.p + n]
        self.p += n
        return s.split(b"\0", 1)[0].decode("cp1252", "replace")

    def refs(self) -> list[int]:
        n = self.u32()
        if n > 1 << 20:
            raise FormatError("NIF list too long")
        return [int(x) for x in self.arr("<i4", n)]


class Nif:
    """A NIF file: its header and its blocks, each read when first asked for."""

    def __init__(self, data: bytes, name: str = ""):
        self.data = data
        self.name = name
        if not data.startswith(HEADER_PREFIXES):
            raise FormatError(f"{name or 'This file'} isn't a NIF file")
        nl = data.find(b"\n", 0, 80)
        if nl < 0:
            raise FormatError(f"{name}: NIF header line not found")
        self.header_line = data[:nl].decode("ascii", "replace")
        p = nl + 1
        (self.version,) = struct.unpack_from("<I", data, p)
        p += 4
        if self.version != V20_2_0_7:
            v = ".".join(str((self.version >> s) & 0xFF) for s in (24, 16, 8, 0))
            raise FormatError(f"{name}: NIF version {v} isn't one of the Fallout 3 / New Vegas / Skyrim / Fallout 4 "
                              "versions (20.2.0.7)")
        self.little = data[p] == 1
        p += 1
        if not self.little:
            raise FormatError(f"{name}: big-endian NIF (a console file) isn't read")
        self.user_version, n_blocks = struct.unpack_from("<II", data, p)
        p += 8
        self.bsver = 0
        self.author = ""
        if self.user_version >= 3:
            (self.bsver,) = struct.unpack_from("<I", data, p)
            p += 4

            def export_string(p):
                n = data[p]
                return data[p + 1:p + 1 + n].split(b"\0", 1)[0].decode("cp1252", "replace"), p + 1 + n

            self.author, p = export_string(p)
            if self.bsver > 130:
                p += 4
            if self.bsver < 131:
                _, p = export_string(p)
            _, p = export_string(p)
            if self.bsver >= 103:
                _, p = export_string(p)
        (n_types,) = struct.unpack_from("<H", data, p)
        p += 2
        types = []
        for _ in range(n_types):
            (n,) = struct.unpack_from("<I", data, p)
            types.append(data[p + 4:p + 4 + n].decode("ascii", "replace"))
            p += 4 + n
        idx = np.frombuffer(data, "<u2", n_blocks, p)
        p += 2 * n_blocks
        sizes = np.frombuffer(data, "<u4", n_blocks, p)
        p += 4 * n_blocks
        (n_strings, _max_len) = struct.unpack_from("<II", data, p)
        p += 8
        self.strings: list[str] = []
        for _ in range(n_strings):
            (n,) = struct.unpack_from("<I", data, p)
            self.strings.append(data[p + 4:p + 4 + n].decode("cp1252", "replace"))
            p += 4 + n
        (n_groups,) = struct.unpack_from("<I", data, p)
        p += 4 + 4 * n_groups
        self.types: list[str] = []
        self.offsets: list[tuple[int, int]] = []
        for i in range(n_blocks):
            t = int(idx[i]) & 0x7FFF
            self.types.append(types[t] if t < len(types) else "?")
            self.offsets.append((p, int(sizes[i])))
            p += int(sizes[i])
        if p > len(data):
            raise FormatError(f"{name}: NIF file is cut short")
        self.roots: list[int] = []
        if p + 4 <= len(data):
            (n_roots,) = struct.unpack_from("<I", data, p)
            if n_roots <= n_blocks and p + 4 + 4 * n_roots <= len(data):
                self.roots = [int(r) for r in np.frombuffer(data, "<i4", n_roots, p + 4) if 0 <= r < n_blocks]
        if not self.roots and n_blocks:
            self.roots = [0]
        self._cache: dict[int, Block | None] = {}
        self.problems: list[str] = []

    # -- what kind of game made it ------------------------------------------------------------------------------

    @property
    def game_stream(self) -> str:
        """``fo3`` (Fallout 3 / New Vegas), ``skyrim``, ``sse`` or ``fo4`` from the Bethesda stream version."""
        if self.bsver >= 130:
            return "fo4"
        if self.bsver >= 100:
            return "sse"
        if self.bsver >= 83:
            return "skyrim"
        return "fo3"

    def __len__(self) -> int:
        return len(self.types)

    def block(self, i: int) -> Block | None:
        """Block ``i`` read (None when Dark STL doesn't read its type, or it doesn't read)."""
        if not (0 <= i < len(self.types)):
            return None
        if i in self._cache:
            return self._cache[i]
        t = self.types[i]
        start, size = self.offsets[i]
        r = _R(self, start, start + size)
        out = None
        try:
            reader = _READERS.get(t)
            if reader is None:
                if t in NODE_TYPES:
                    reader = _node
                elif t in TRI_GEOM:
                    reader = _tri_geom
                elif t in BS_TRI:
                    reader = _bs_tri
            if reader is not None:
                out = reader(r, i, t)
        except (struct.error, IndexError, ValueError, FormatError) as exc:
            self.problems.append(f"block {i} ({t}): {exc}")
            out = None
        self._cache[i] = out
        return out

    def of_type(self, *types: str) -> list[int]:
        return [i for i, t in enumerate(self.types) if t in types]

    def geometry(self, shape: Shape) -> Geometry | None:
        """A shape's vertices and triangles: its own (BSTriShape) or its data block's (NiTriShape), or for a
        Skyrim Special Edition skinned shape, its skin partition's."""
        if shape.positions is not None and len(shape.positions):
            return Geometry(shape.index, shape.type, shape.positions, shape.normals, shape.uvs, shape.colors,
                            shape.triangles if shape.triangles is not None else np.zeros((0, 3), np.int64))
        if shape.type in BS_TRI and shape.skin >= 0:
            inst = self.block(shape.skin)
            part = self.block(inst.partition) if isinstance(inst, SkinInstance) else None
            if isinstance(part, SkinPartition) and part.vertices is not None:
                v = part.vertices
                tris = [p.global_triangles for p in part.partitions if p.global_triangles is not None]
                tri = np.concatenate(tris) if tris else np.zeros((0, 3), np.int64)
                shape.joints, shape.weights = _sse_joints(part, len(v["positions"]))
                return Geometry(shape.index, shape.type, v["positions"], v.get("normals"), v.get("uvs"),
                                v.get("colors"), tri.astype(np.int64))
            return None
        data = self.block(shape.data)
        return data if isinstance(data, Geometry) else None

    def parents(self) -> dict[int, int]:
        out: dict[int, int] = {}
        for i, t in enumerate(self.types):
            if t in NODE_TYPES:
                b = self.block(i)
                if isinstance(b, AVObject):
                    for c in b.children:
                        if 0 <= c < len(self.types) and c not in out:
                            out[c] = i
        return out


def _sse_joints(part: SkinPartition, n: int) -> tuple[np.ndarray, np.ndarray]:
    joints = np.full((n, 4), -1, np.int32)
    weights = np.zeros((n, 4), np.float32)
    v = part.vertices or {}
    vj, vw = v.get("bone_indices"), v.get("bone_weights")
    for p in part.partitions:
        if p.vertex_map is None:
            continue
        vm = p.vertex_map.astype(np.int64)
        ok = vm < n
        vm = vm[ok]
        if p.bone_indices is not None and p.weights is not None:
            bi, w = p.bone_indices[ok], p.weights[ok]
        elif vj is not None and vw is not None:
            bi, w = vj[vm], vw[vm]
        else:
            continue
        k = min(4, bi.shape[1])
        bi = np.clip(bi[:, :k].astype(np.int64), 0, max(len(p.bones) - 1, 0))
        joints[vm, :k] = p.bones[bi] if len(p.bones) else -1
        weights[vm, :k] = w[:, :k]
    return joints, weights


# -- block readers ---------------------------------------------------------------------------------------------


def _net(r: _R, b: AVObject | Shader | Block, lighting_shader: bool = False) -> None:
    if lighting_shader and 83 <= r.nif.bsver <= 139:
        b.shader_type = r.u32()  # type: ignore[union-attr]
    name = r.string()
    extra = r.refs()
    controller = r.i32()
    if hasattr(b, "name"):
        b.name = name
    if isinstance(b, AVObject):
        b.extra, b.controller = extra, controller


def _av(r: _R, b: AVObject) -> None:
    _net(r, b)
    b.flags = r.u32() if r.nif.bsver > 26 else r.u16()
    b.translation = r.vec3()
    b.rotation = r.mat33()
    b.scale = r.f32()
    if r.nif.bsver <= 34:
        b.properties = r.refs()
    r.i32()  # collision object


def _node(r: _R, i: int, t: str) -> AVObject:
    b = AVObject(i, t)
    _av(r, b)
    b.children = r.refs()
    if r.nif.bsver < 130:
        r.refs()  # effects
    return b


def _material_data(r: _R) -> None:
    n = r.u32()
    r.p += 8 * n  # names, extra data
    r.i32()  # active material
    r.u8()  # needs update


def _tri_geom(r: _R, i: int, t: str) -> Shape:
    b = Shape(i, t)
    _av(r, b)
    b.data = r.i32()
    b.skin = r.i32()
    _material_data(r)
    if r.nif.bsver > 34:
        b.shader = r.i32()
        b.alpha = r.i32()
    return b


def _half(raw: np.ndarray) -> np.ndarray:
    return raw.view("<f2").astype(np.float32)


def _unpack_vertices(data: bytes, at: int, n: int, desc: int, bsver: int) -> dict:
    """``n`` packed vertices (a BSVertexDesc's layout) from ``data[at:]``."""
    size = (desc & 0xF) * 4
    attrs = desc >> 44
    if size <= 0 or n <= 0:
        return {"positions": np.zeros((0, 3), np.float32)}
    raw = np.frombuffer(data, np.uint8, size * n, at).reshape(n, size)
    out: dict = {}

    def col(offset: int, count: int) -> np.ndarray:
        return np.ascontiguousarray(raw[:, offset:offset + count])

    if attrs & VA_POSITION:
        if bsver == 100 or attrs & VA_FULLPREC:
            out["positions"] = col(0, 12).view("<f4").reshape(n, 3).astype(np.float32)
        else:
            out["positions"] = _half(col(0, 6)).reshape(n, 3)
    else:
        out["positions"] = np.zeros((n, 3), np.float32)
    if attrs & VA_UV:
        o = ((desc >> 4) & 0xF) * 4
        out["uvs"] = _half(col(o, 4)).reshape(n, 2)
    if attrs & VA_NORMAL:
        o = ((desc >> 12) & 0xF) * 4
        out["normals"] = col(o, 3).astype(np.float32) / 255.0 * 2.0 - 1.0
    if attrs & VA_COLORS:
        o = ((desc >> 20) & 0xF) * 4
        out["colors"] = col(o, 4).astype(np.float32) / 255.0
    if attrs & VA_SKINNED:
        o = ((desc >> 24) & 0xF) * 4
        out["bone_weights"] = _half(col(o, 8)).reshape(n, 4)
        out["bone_indices"] = col(o + 8, 4).astype(np.int64)
    return out


def _bs_tri(r: _R, i: int, t: str) -> Shape:
    b = Shape(i, t)
    _av(r, b)
    r.p += 16  # bounding sphere
    if r.nif.bsver >= 155:
        r.p += 24
    b.skin = r.i32()
    b.shader = r.i32()
    b.alpha = r.i32()
    desc = r.u64()
    n_tri = r.u32() if r.nif.bsver >= 130 else r.u16()
    n_vert = r.u16()
    data_size = r.u32()
    if data_size > 0 and n_vert:
        v = _unpack_vertices(r.d, r.p, n_vert, desc, r.nif.bsver)
        r.p += (desc & 0xF) * 4 * n_vert
        b.positions = v["positions"]
        b.uvs, b.normals, b.colors = v.get("uvs"), v.get("normals"), v.get("colors")
        if "bone_indices" in v:
            b.joints = v["bone_indices"].astype(np.int32)
            b.weights = v["bone_weights"]
        b.triangles = r.arr("<u2", n_tri * 3).reshape(-1, 3).astype(np.int64)
    if t == "BSDynamicTriShape":
        # after the base shape (and in SSE its particle data, normally none): the positions, 4 floats each
        if r.nif.bsver == 100 and r.u32():
            r.p += n_vert * 12 + n_tri * 6
        count = r.u32() // 16
        if count:
            b.positions = r.arr("<f4", count * 4).reshape(count, 4)[:, :3].astype(np.float32)
    return b


def _strips_to_triangles(strips: list[np.ndarray]) -> np.ndarray:
    tris = []
    for s in strips:
        s = np.asarray(s, np.int64)
        for k in range(len(s) - 2):
            a, b2, c = s[k], s[k + 1], s[k + 2]
            if a == b2 or b2 == c or a == c:
                continue
            tris.append((a, b2, c) if k % 2 == 0 else (a, c, b2))
    return np.array(tris, np.int64).reshape(-1, 3)


def _geom_data(r: _R, i: int, t: str) -> Geometry:
    g = Geometry(i, t)
    r.i32()  # group id
    n = r.u16()
    r.u8()
    r.u8()  # keep, compress flags
    if r.u8():
        g.positions = r.arr("<f4", n * 3).reshape(n, 3).astype(np.float32)
    else:
        g.positions = np.zeros((n, 3), np.float32)
    flags = r.u16()  # BS data flags (or data flags)
    if r.nif.bsver > 34:
        r.u32()  # material CRC
    if r.u8():
        g.normals = r.arr("<f4", n * 3).reshape(n, 3).astype(np.float32)
        if flags & 4096:
            r.p += 24 * n  # tangents, bitangents
    r.p += 16  # bounding sphere
    if r.u8():
        g.colors = r.arr("<f4", n * 4).reshape(n, 4).astype(np.float32)
    n_uv = (flags & 1) if r.nif.bsver > 0 else (flags & 63)
    if n_uv:
        g.uvs = r.arr("<f4", n * 2).reshape(n, 2).astype(np.float32)
        r.p += 8 * n * (n_uv - 1)
    r.u16()  # consistency
    r.i32()  # additional data
    n_tri = r.u16()
    if t == "NiTriShapeData":
        r.u32()  # number of triangle points
        if r.u8():
            g.triangles = r.arr("<u2", n_tri * 3).reshape(-1, 3).astype(np.int64)
    else:
        n_strips = r.u16()
        lengths = r.arr("<u2", n_strips)
        if r.u8():
            g.triangles = _strips_to_triangles([r.arr("<u2", int(k)) for k in lengths])
    return g


def _skin_instance(r: _R, i: int, t: str) -> SkinInstance:
    b = SkinInstance(i, t)
    b.data = r.i32()
    b.partition = r.i32()
    b.root = r.i32()
    b.bones = r.refs()
    return b


def _ni_transform(r: _R) -> np.ndarray:
    rot = r.mat33()
    tr = r.vec3()
    s = r.f32()
    return transform(tr, rot, s)


def _skin_data(r: _R, i: int, t: str) -> SkinData:
    b = SkinData(i, t)
    b.overall = _ni_transform(r)
    n = r.u32()
    has_weights = r.u8()
    for _ in range(n):
        b.bone_transforms.append(_ni_transform(r))
        r.p += 16  # bounding sphere
        nv = r.u16()
        if has_weights and nv:
            rec = r.arr(np.dtype([("i", "<u2"), ("w", "<f4")]), nv)
            b.weights.append((rec["i"].astype(np.int64), rec["w"].astype(np.float32)))
        else:
            b.weights.append((np.zeros(0, np.int64), np.zeros(0, np.float32)))
    return b


def _skin_partition(r: _R, i: int, t: str) -> SkinPartition:
    b = SkinPartition(i, t)
    n_parts = r.u32()
    if r.nif.bsver == 100:
        data_size = r.u32()
        vsize = r.u32()
        desc = r.u64()
        if data_size and vsize:
            nv = data_size // vsize
            b.vertices = _unpack_vertices(r.d, r.p, nv, (desc & ~0xF) | (vsize // 4), 100)
            r.p += data_size
    for _ in range(n_parts):
        nv, ntri, nb, ns, nw = (r.u16() for _ in range(5))
        bones = r.arr("<u2", nb).astype(np.int64)
        vmap = r.arr("<u2", nv).astype(np.int64) if r.u8() else None
        weights = r.arr("<f4", nv * nw).reshape(nv, nw) if r.u8() else None
        lengths = r.arr("<u2", ns)
        tris = np.zeros((0, 3), np.int64)
        if r.u8():
            if ns:
                tris = _strips_to_triangles([r.arr("<u2", int(k)) for k in lengths])
            else:
                tris = r.arr("<u2", ntri * 3).reshape(-1, 3).astype(np.int64)
        bidx = r.arr("u1", nv * nw).reshape(nv, nw) if r.u8() else None
        glob = None
        if r.nif.bsver > 34:
            r.u8()
            r.u8()  # LOD level, global buffer
        if r.nif.bsver == 100:
            r.u64()
            glob = r.arr("<u2", ntri * 3).reshape(-1, 3).astype(np.int64)
        b.partitions.append(Partition(bones, vmap, weights, bidx, tris, glob))
    return b


def _bs_skin_instance(r: _R, i: int, t: str) -> BSSkinInstance:
    b = BSSkinInstance(i, t)
    b.root = r.i32()
    b.data = r.i32()
    b.bones = r.refs()
    return b


def _bs_skin_bone_data(r: _R, i: int, t: str) -> BSSkinBoneData:
    b = BSSkinBoneData(i, t)
    n = r.u32()
    for _ in range(n):
        r.p += 16  # bounding sphere
        rot = r.mat33()
        tr = r.vec3()
        s = r.f32()
        b.bone_transforms.append(transform(tr, rot, s))
    return b


def _texture_set(r: _R, i: int, t: str) -> TextureSet:
    n = r.u32()
    return TextureSet(i, t, [r.sized() for _ in range(min(n, 64))])


def _lighting_shader(r: _R, i: int, t: str) -> Shader:
    b = Shader(i, t)
    _net(r, b, lighting_shader=True)
    bsver = r.nif.bsver
    if bsver < 132:
        b.flags1 = r.u32()
        b.flags2 = r.u32()
    else:  # Fallout 76 / Starfield: flag lists (not used)
        if bsver >= 155:
            b.shader_type = r.u32()
        n1 = r.u32()
        n2 = r.u32() if bsver >= 152 else 0
        r.p += 4 * (n1 + n2)
    b.uv_offset = (r.f32(), r.f32())
    b.uv_scale = (r.f32(), r.f32())
    b.texture_set = r.i32()
    r.p += 16  # emissive colour, multiple
    if bsver >= 130:
        b.root_material = r.string()
    return b


def _effect_shader(r: _R, i: int, t: str) -> Shader:
    b = Shader(i, t)
    _net(r, b)
    bsver = r.nif.bsver
    if bsver < 132:
        b.flags1 = r.u32()
        b.flags2 = r.u32()
    else:
        n1 = r.u32()
        n2 = r.u32() if bsver >= 152 else 0
        r.p += 4 * (n1 + n2)
    b.uv_offset = (r.f32(), r.f32())
    b.uv_scale = (r.f32(), r.f32())
    b.textures["albedo"] = r.sized()
    r.p += 4 + 16  # clamp, lighting influence, min LOD, unused; falloff angles and opacities
    if bsver == 155:
        r.p += 4
    r.p += 16 + 4 + 4  # base colour, its scale, soft falloff depth
    b.textures["greyscale"] = r.sized()
    if bsver >= 130:
        b.textures["environment"] = r.sized()
        b.textures["normal"] = r.sized()
        b.textures["environment mask"] = r.sized()
    return b


def _fo3_shader_prefix(r: _R, b: Shader) -> None:
    _net(r, b)
    r.u16()  # shade flags
    b.shader_type = r.u32()
    b.flags1 = r.u32()
    b.flags2 = r.u32()
    r.f32()  # environment map scale


def _pp_lighting(r: _R, i: int, t: str) -> Shader:
    b = Shader(i, t)
    _fo3_shader_prefix(r, b)
    r.u32()  # clamp mode
    b.texture_set = r.i32()
    return b


def _no_lighting(r: _R, i: int, t: str) -> Shader:
    b = Shader(i, t)
    _fo3_shader_prefix(r, b)
    r.u32()
    b.textures["albedo"] = r.sized()
    return b


def _file_shader(r: _R, i: int, t: str) -> Shader:
    """Sky and tall grass shaders (Fallout 3): one texture by name."""
    b = Shader(i, t)
    _fo3_shader_prefix(r, b)
    if t == "SkyShaderProperty":
        r.u32()
    b.textures["albedo"] = r.sized()
    return b


def _tex_desc(r: _R) -> int:
    src = r.i32()
    r.u16()  # flags
    if r.u8():  # texture transform
        r.p += 8 + 8 + 4 + 4 + 8
    return src


def _texturing(r: _R, i: int, t: str) -> Texturing:
    b = Texturing(i, t)
    _net(r, b)
    r.u16()
    count = r.u32()
    slots = ["base", "dark", "detail", "gloss", "glow"]
    found: dict[str, int] = {}
    for s in slots:
        if r.u8():
            found[s] = _tex_desc(r)
    if count > 5 and r.u8():  # bump map
        found["bump"] = _tex_desc(r)
        r.p += 8 + 16
    if count > 6 and r.u8():
        found["normal"] = _tex_desc(r)
    b.base, b.normal, b.glow = found.get("base", -1), found.get("normal", -1), found.get("glow", -1)
    return b


def _source_texture(r: _R, i: int, t: str) -> SourceTexture:
    b = SourceTexture(i, t)
    _net(r, b)
    if r.u8():  # use external
        b.file = r.string()
    return b


def _alpha(r: _R, i: int, t: str) -> AlphaProperty:
    b = AlphaProperty(i, t)
    _net(r, b)
    b.flags = r.u16()
    b.threshold = r.u8()
    return b


# -- animation -------------------------------------------------------------------------------------------------


def _key_group(r: _R, width: int) -> KeyGroup:
    n = r.u32()
    if n == 0:
        return KeyGroup(0, np.zeros(0, np.float32), np.zeros((0, width), np.float32))
    interp = r.u32()
    per = 1 + width + (2 * width if interp == 2 else 0) + (3 if interp == 3 else 0)
    raw = r.arr("<f4", n * per).reshape(n, per)
    return KeyGroup(interp, raw[:, 0].copy(), raw[:, 1:1 + width].copy())


def _transform_data(r: _R, i: int, t: str) -> TransformData:
    b = TransformData(i, t)
    n = r.u32()
    if n:
        b.rotation_type = r.u32()
        if b.rotation_type != 4:
            per = 5 + (3 if b.rotation_type == 3 else 0)
            raw = r.arr("<f4", n * per).reshape(n, per)
            b.rotations = KeyGroup(b.rotation_type, raw[:, 0].copy(), raw[:, 1:5].copy())
        else:
            b.xyz = [_key_group(r, 1) for _ in range(3)]
    b.translations = _key_group(r, 3)
    b.scales = _key_group(r, 1)
    return b


def _quat_transform(r: _R) -> tuple[np.ndarray | None, np.ndarray | None, float | None]:
    tr = r.vec3()
    q = r.arr("<f4", 4).astype(np.float64)
    s = r.f32()
    return (None if abs(tr[0]) > FLT_MAX else tr, None if abs(q[0]) > FLT_MAX else q,
            None if abs(s) > FLT_MAX else s)


def _transform_interp(r: _R, i: int, t: str) -> TransformInterpolator:
    b = TransformInterpolator(i, t)
    b.translation, b.rotation, b.scale = _quat_transform(r)
    b.data = r.i32()
    return b


def _bspline_interp(r: _R, i: int, t: str) -> BSplineInterpolator:
    b = BSplineInterpolator(i, t)
    b.start, b.stop = r.f32(), r.f32()
    b.spline, b.basis = r.i32(), r.i32()
    b.translation, b.rotation, b.scale = _quat_transform(r)
    b.handles = (r.u32(), r.u32(), r.u32())
    if t == "NiBSplineCompTransformInterpolator":
        b.compact = tuple(r.f32() for _ in range(6))
    return b


def _bspline_data(r: _R, i: int, t: str) -> BSplineData:
    b = BSplineData(i, t)
    n = r.u32()
    b.floats = r.arr("<f4", n)
    n = r.u32()
    b.shorts = r.arr("<i2", n)
    return b


def _bspline_basis(r: _R, i: int, t: str) -> BSplineBasis:
    return BSplineBasis(i, t, r.u32())


def _controller_sequence(r: _R, i: int, t: str) -> ControllerSequence:
    b = ControllerSequence(i, t)
    b.name = r.string()
    n = r.u32()
    r.u32()  # array grow by
    for _ in range(n):
        interp, ctrl = r.i32(), r.i32()
        prio = r.u8() if r.nif.bsver > 0 else 0
        names = [r.string() for _ in range(5)]
        b.blocks.append(ControlledBlock(interp, ctrl, prio, *names))
    b.weight = r.f32()
    r.i32()  # text keys
    b.cycle = r.u32()
    b.frequency = r.f32()
    b.start, b.stop = r.f32(), r.f32()
    r.i32()  # manager
    b.accum_root = r.string()
    return b


_READERS = {
    "NiTriShapeData": _geom_data, "NiTriStripsData": _geom_data,
    "NiSkinInstance": _skin_instance, "BSDismemberSkinInstance": _skin_instance,
    "NiSkinData": _skin_data, "NiSkinPartition": _skin_partition,
    "BSSkin::Instance": _bs_skin_instance, "BSSkin::BoneData": _bs_skin_bone_data,
    "BSShaderTextureSet": _texture_set,
    "BSLightingShaderProperty": _lighting_shader, "BSEffectShaderProperty": _effect_shader,
    "BSShaderPPLightingProperty": _pp_lighting, "Lighting30ShaderProperty": _pp_lighting,
    "BSShaderNoLightingProperty": _no_lighting, "SkyShaderProperty": _file_shader,
    "TallGrassShaderProperty": _file_shader,
    "NiTexturingProperty": _texturing, "NiSourceTexture": _source_texture, "NiAlphaProperty": _alpha,
    "NiTransformData": _transform_data, "NiKeyframeData": _transform_data,
    "NiTransformInterpolator": _transform_interp,
    "NiBSplineTransformInterpolator": _bspline_interp, "NiBSplineCompTransformInterpolator": _bspline_interp,
    "NiBSplineData": _bspline_data, "NiBSplineBasisData": _bspline_basis,
    "NiControllerSequence": _controller_sequence,
}


def read_nif(data: bytes, name: str = "") -> Nif:
    return Nif(data, name)


def stream_version(data: bytes) -> int | None:
    """The Bethesda stream version of a NIF file (34, 83, 100, 130...), from its first bytes, or None."""
    try:
        if not data.startswith(HEADER_PREFIXES):
            return None
        nl = data.find(b"\n", 0, 80)
        version, _endian, user = struct.unpack_from("<IBI", data, nl + 1)
        if version != V20_2_0_7 or user < 3:
            return None
        return struct.unpack_from("<I", data, nl + 1 + 13)[0]
    except (struct.error, ValueError):
        return None
