"""M3 models and ``.m3a`` animation files (StarCraft II, Heroes of the Storm).

An M3 file is an ``MD34`` header (the tag, the offset and length of the tag index, and a reference to the
model) and a tag index: per section its tag (four letters, stored backwards: ``LDOM`` for ``MODL``), offset,
count and the version of its structure. Every list in the file is a *reference* (count, section number, flags)
to a section; sections start on 16 bytes. The structures this reads, field by field, and the size each version
has, follow the community's description of the format (``structures.xml`` of m3addon / m3studio: Florian
Köberle, NiNtoxicated, Talv, Solstice245 and others); ``test_sc2`` checks every size against it.

What Dark STL reads: the model's vertices (the layout ``MODL.vertex_flags`` gives: position as three floats,
up to four bone weights and lookups as bytes, the normal and tangent as bytes scaled to -1..1, UVs as 16-bit
integers scaled by the region's ``uv_multiply / 32768`` (16, i.e. 1/2048, before region version 5) plus its
offset), the division's faces and regions (each region a part, with its vertex and face ranges and its slice of
the bone lookup), batches (which region uses which material reference), material references, standard and
composite materials and their layers' texture paths, bones (name, parent, default position, rotation and
scale, each an animation id), their rest matrices (``IREF``: the inverse of each bone's place in the bind pose,
stored as four columns), and the sequences: each ``SEQS`` (name, start and end in milliseconds) with its
``STG_`` (the collections ``STC_`` it plays), each collection mapping animation ids to key tracks (``SD3V``:
vectors, ``SD4Q``: quaternions; frame times in milliseconds).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

from ....errors import FormatError

MD34 = b"43DM"  # "MD34" as stored

# -- field types -------------------------------------------------------------------------------------------

_SIZES = {
    "u8": 1, "u16": 2, "i16": 2, "u32": 4, "i32": 4, "f32": 4,
    "ref": 12, "sref": 8, "vec2": 8, "vec3": 12, "vec4": 16, "quat": 16, "col": 4, "bnds": 28, "m44": 64,
    "a_vec2": 28, "a_vec3": 36, "a_quat": 44, "a_u32": 20, "a_u16": 16, "a_i16": 16, "a_f32": 20, "a_col": 20,
    "a_flag": 20, "a_bnds": 68, "ssgs": 108,
}
_FMT = {"u8": "<B", "u16": "<H", "i16": "<h", "u32": "<I", "i32": "<i", "f32": "<f"}


@dataclass(frozen=True)
class Ref:
    entries: int
    index: int
    flags: int = 0


@dataclass(frozen=True)
class AnimRef:
    """An animatable value: its animation id (what tracks key it by) and the value it has when not animated."""

    id: int
    default: tuple
    interpolation: int = 1
    flags: int = 0


# (name, type, since version, till version)
F = tuple[str, str, int, int]
_ANY = (0, 1 << 30)


def _f(name: str, type_: str, since: int = 0, till: int = 1 << 30) -> F:
    return (name, type_, since, till)


STRUCTS: dict[str, list[F]] = {
    "MD34": [_f("tag", "u32"), _f("index_offset", "u32"), _f("index_size", "u32"), _f("model", "ref")],
    "MODL": [
        _f("model_name", "ref"), _f("flags", "u32"), _f("sequences", "ref"), _f("stc", "ref"), _f("stg", "ref"),
        _f("bone_anim_sets", "ref"), _f("split_count", "u32"), _f("sts", "ref"), _f("bones", "ref"),
        _f("skin_bone_count", "u32"), _f("vertex_flags", "u32"), _f("vertices", "ref"), _f("divisions", "ref"),
        _f("bone_lookup", "ref"), _f("boundings", "bnds"), _f("collision_boundings", "bnds"),
        _f("collision_faces", "ref"), _f("collision_verts", "ref"), _f("collision_face_normals", "ref"),
        _f("attachment_points", "ref"), _f("attachment_points_addon", "ref"), _f("lights", "ref"),
        _f("shadow_boxes", "ref", 21), _f("cameras", "ref"), _f("cameras_addon", "ref"),
        _f("material_references", "ref"), _f("materials_standard", "ref"), _f("materials_displacement", "ref"),
        _f("materials_composite", "ref"), _f("materials_terrain", "ref"), _f("materials_volume", "ref"),
        _f("materials_hair", "ref"), _f("materials_creep", "ref"), _f("materials_volumenoise", "ref", 25),
        _f("materials_splatterrainbake", "ref", 26), _f("materials_reflection", "ref", 28),
        _f("materials_lensflare", "ref", 29), _f("materials_buffer", "ref", 30), _f("particle_systems", "ref"),
        _f("particle_copies", "ref"), _f("ribbons", "ref"), _f("projections", "ref"), _f("forces", "ref"),
        _f("warps", "ref"), _f("view_volumes", "ref"), _f("physics_rigidbodies", "ref"),
        _f("physics_constraints", "ref"), _f("physics_joints", "ref"), _f("physics_cloths", "ref", 28),
        _f("ik_two_joints", "ref"), _f("ik_ccd", "ref", 24), _f("ik_joints", "ref"), _f("one_bone_solvers", "ref"),
        _f("turret_parts", "ref"), _f("turrets", "ref"), _f("bone_rests", "ref"), _f("hittest_tight", "ssgs"),
        _f("hittests", "ref"), _f("attachment_volumes", "ref"), _f("attachment_volumes_addon0", "ref", 23),
        _f("attachment_volumes_addon1", "ref", 23), _f("billboards", "ref"), _f("tmd_data", "ref"),
        _f("m3a_hash", "u32"), _f("m3a_hashes", "ref"),
    ],
    "SEQS": [
        _f("id", "i32"), _f("index", "i32"), _f("name", "ref"), _f("anim_ms_start", "u32"),
        _f("anim_ms_end", "u32"), _f("movement_speed", "f32"), _f("flags", "u32"), _f("frequency", "u32"),
        _f("replay_start", "u32"), _f("replay_end", "u32"), _f("ms_blend", "u32"), _f("unknown05", "u32", 0, 1),
        _f("bounding_sphere", "bnds"), _f("anim_sets", "ref"),
    ],
    "STC_": [
        _f("name", "ref"), _f("concurrent", "u16"), _f("priority", "u16"), _f("sts_index", "u16"),
        _f("sts_index_fb", "u16"), _f("anim_ids", "ref"), _f("anim_refs", "ref"), _f("ref_count", "u32"),
        _f("sdev", "ref"), _f("sd2v", "ref"), _f("sd3v", "ref"), _f("sd4q", "ref"), _f("sdcc", "ref"),
        _f("sdr3", "ref"), _f("sdu8", "ref"), _f("sds6", "ref"), _f("sdu6", "ref"), _f("sds3", "ref"),
        _f("sdu3", "ref"), _f("sdfg", "ref"), _f("sdmb", "ref"),
    ],
    "STG_": [_f("name", "ref"), _f("stc_indices", "ref")],
    "SD3V": [_f("frames", "ref"), _f("flags", "u32"), _f("fend", "u32"), _f("keys", "ref")],
    "SD4Q": [_f("frames", "ref"), _f("flags", "u32"), _f("fend", "u32"), _f("keys", "ref")],
    "BONE": [
        _f("id", "i32"), _f("name", "ref"), _f("flags", "u32"), _f("parent", "i16"), _f("s1", "u16"),
        _f("location", "a_vec3"), _f("rotation", "a_quat"), _f("scale", "a_vec3"), _f("batching", "a_flag"),
    ],
    "IREF": [_f("matrix", "m44")],
    "REGN": [
        _f("id", "u32"), _f("unknown01", "u32", 3), _f("first_vertex_index", "u16", 0, 2),
        _f("vertex_count", "u16", 0, 2), _f("first_vertex_index", "u32", 3), _f("vertex_count", "u32", 3),
        _f("first_face_index", "u32"), _f("face_count", "u32"), _f("bone_count", "u16"),
        _f("first_bone_lookup_index", "u16"), _f("bone_lookup_count", "u16"), _f("unknown02", "u16"),
        _f("vertex_lookups_used", "u8"), _f("unknown04", "u8"), _f("root_bone", "u16"), _f("flags", "u32", 4),
        _f("uv_multiply", "f32", 5), _f("uv_offset", "f32", 5),
    ],
    "BAT_": [
        _f("flags", "u16"), _f("priority_plane", "u16"), _f("region_index", "u16"), _f("bounds_index", "u16"),
        _f("color_index", "u16"), _f("material_reference_index", "u16"), _f("bone", "i16"),
    ],
    "DIV_": [_f("faces", "ref"), _f("regions", "ref"), _f("batches", "ref"), _f("msec", "ref"),
             _f("instances", "u32")],
    "MATM": [_f("type", "u32"), _f("material_index", "u32")],
    "MAT_": [
        _f("name", "ref"), _f("additional_flags", "u32"), _f("flags", "u32"), _f("blend_mode", "u32"),
        _f("priority", "i32"), _f("rtt_channels_used", "u32"), _f("specularity", "f32"),
        _f("depth_blend_falloff", "f32"), _f("alpha_test_threshold", "u32"), _f("hdr_spec", "f32"),
        _f("hdr_emis", "f32"), _f("hdr_envi_const", "f32", 20), _f("hdr_envi_diff", "f32", 20),
        _f("hdr_envi_spec", "f32", 20), _f("layer_diff", "ref"), _f("layer_decal", "ref"), _f("layer_spec", "ref"),
        _f("layer_gloss", "ref", 16), _f("layer_emis1", "ref"), _f("layer_emis2", "ref"), _f("layer_envi", "ref"),
        _f("layer_envi_mask", "ref"), _f("layer_alpha1", "ref"), _f("layer_alpha2", "ref"), _f("layer_norm", "ref"),
        _f("layer_height", "ref"), _f("layer_light", "ref"), _f("layer_ao", "ref"),
        _f("layer_norm_blend1_mask", "ref", 19), _f("layer_norm_blend2_mask", "ref", 19),
        _f("layer_norm_blend1", "ref", 19), _f("layer_norm_blend2", "ref", 19), _f("material_class", "u32"),
        _f("blend_mode_layer", "u32"), _f("blend_mode_emis1", "u32"), _f("blend_mode_emis2", "u32"),
        _f("spec_mode", "u32"), _f("parallax_height", "a_f32"), _f("motion_blur", "a_f32"),
        _f("normal_blend_mask_factor", "ref", 19),
    ],
    "LAYR": [
        _f("id", "u32"), _f("color_bitmap", "ref"), _f("color_value", "a_col"), _f("flags", "u32"),
        _f("uv_source", "u32"), _f("color_channels", "u32"), _f("color_multiply", "a_f32"), _f("color_add", "a_f32"),
        _f("noise_type", "u32"), _f("noise_amplitude", "f32", 24), _f("noise_frequency", "f32", 24),
        _f("video_channel", "i32"), _f("video_frame_rate", "u32"), _f("video_frame_start", "u32"),
        _f("video_frame_end", "i32"), _f("video_mode", "u32"), _f("video_sync_timing", "u32"),
        _f("video_play", "a_u32"), _f("video_restart", "a_flag"), _f("uv_flipbook_rows", "u32"),
        _f("uv_flipbook_cols", "u32"), _f("uv_flipbook_frame", "a_u16"), _f("uv_offset", "a_vec2"),
        _f("uv_angle", "a_vec3"), _f("uv_tiling", "a_vec2"), _f("uv_w_translation", "a_f32"),
        _f("uv_w_scale", "a_f32"), _f("color_brightness", "a_f32"), _f("uv_triplanar_offset", "a_vec3", 23),
        _f("uv_triplanar_scale", "a_vec3", 23), _f("uv_source_related", "i32"), _f("fresnel_type", "u32"),
        _f("fresnel_exponent", "f32"), _f("fresnel_min", "f32"), _f("fresnel_max_offset", "f32"),
        _f("fresnel_translation", "vec3", 25), _f("fresnel_invert_mask", "vec3", 25), _f("fresnel_yaw", "f32", 25),
        _f("fresnel_pitch", "f32", 25), _f("uv_density", "f32", 0, 25),
    ],
    "CMP_": [_f("name", "ref"), _f("priority", "i32"), _f("sections", "ref")],
    "CMS_": [_f("material_reference_index", "u32"), _f("alpha_factor", "a_f32")],
}

# the sizes the format's description gives each version of the structures read (test_sc2 checks the table)
KNOWN_SIZES = {
    "MD34": {11: 24},
    "MODL": {20: 748, 21: 760, 23: 784, 24: 796, 25: 808, 26: 820, 28: 844, 29: 856, 30: 868},
    "SEQS": {1: 96, 2: 92}, "STC_": {4: 204}, "STG_": {0: 24}, "SD3V": {0: 32}, "SD4Q": {0: 32},
    "BONE": {1: 160}, "IREF": {0: 64}, "REGN": {2: 28, 3: 36, 4: 40, 5: 48}, "BAT_": {1: 14}, "DIV_": {2: 52},
    "MATM": {0: 8}, "MAT_": {15: 268, 16: 280, 17: 280, 18: 280, 19: 340, 20: 352},
    "LAYR": {20: 356, 21: 356, 22: 356, 23: 428, 24: 436, 25: 468, 26: 464}, "CMP_": {2: 28}, "CMS_": {0: 24},
}

# primitive sections: tag -> numpy dtype
PRIMITIVES = {
    "CHAR": np.dtype("u1"), "U8__": np.dtype("u1"), "U16_": np.dtype("<u2"), "I16_": np.dtype("<i2"),
    "U32_": np.dtype("<u4"), "I32_": np.dtype("<i4"), "FLAG": np.dtype("<u4"), "REAL": np.dtype("<f4"),
    "VEC2": np.dtype(("<f4", 2)), "VEC3": np.dtype(("<f4", 3)), "VEC4": np.dtype(("<f4", 4)),
    "QUAT": np.dtype(("<f4", 4)), "COL": np.dtype(("u1", 4)), "U64_": np.dtype("<u8"),
}

# the key track lists of an STC_, in the order an animation reference's type (its high 16 bits) numbers them
TRACK_KINDS = ("sdev", "sd2v", "sd3v", "sd4q", "sdcc", "sdr3", "sdu8", "sds6", "sdu6", "sds3", "sdu3", "sdfg", "sdmb")

# material reference types (MATM.type)
MAT_STANDARD, MAT_DISPLACEMENT, MAT_COMPOSITE = 1, 2, 3


def fields(tag: str, version: int) -> list[tuple[str, str, int]]:
    """(name, type, offset) of each field of ``tag``'s structure in ``version``."""
    out, at = [], 0
    for name, type_, since, till in STRUCTS[tag]:
        if since <= version <= till:
            out.append((name, type_, at))
            at += _SIZES[type_]
    return out


def size_of(tag: str, version: int) -> int:
    return sum(_SIZES[t] for _n, t, s, u in STRUCTS[tag] if s <= version <= u)


def _value(data: bytes, at: int, type_: str):
    if type_ in _FMT:
        return struct.unpack_from(_FMT[type_], data, at)[0]
    if type_ == "ref":
        return Ref(*struct.unpack_from("<3I", data, at))
    if type_ == "sref":
        return Ref(*struct.unpack_from("<2I", data, at))
    if type_ in ("vec2", "vec3", "vec4", "quat"):
        return struct.unpack_from(f"<{_SIZES[type_] // 4}f", data, at)
    if type_ == "bnds":
        return struct.unpack_from("<7f", data, at)
    if type_ == "m44":
        return np.frombuffer(data, "<f4", 16, at).reshape(4, 4).T.astype(np.float64)  # stored as four columns
    if type_ == "col":
        return struct.unpack_from("<4B", data, at)
    if type_.startswith("a_"):
        interp, flags, ident = struct.unpack_from("<HHI", data, at)
        inner = type_[2:]
        if inner in ("vec2", "vec3", "quat"):
            default = struct.unpack_from(f"<{_SIZES[inner] // 4}f", data, at + 8)
        elif inner == "f32":
            default = struct.unpack_from("<f", data, at + 8)
        elif inner in ("u32", "flag"):
            default = struct.unpack_from("<I", data, at + 8)
        elif inner == "u16":
            default = struct.unpack_from("<H", data, at + 8)
        elif inner == "i16":
            default = struct.unpack_from("<h", data, at + 8)
        elif inner == "col":
            default = struct.unpack_from("<4B", data, at + 8)
        else:
            default = ()
        return AnimRef(ident, default, interp, flags)
    return None  # inline structures not read (hit test shapes)


def pack_value(type_: str, value) -> bytes:
    """``value`` as a field of ``type_`` (for writing M3 files: tests and tools)."""
    if value is None:
        return b"\0" * _SIZES[type_]
    if type_ in _FMT:
        return struct.pack(_FMT[type_], value)
    if type_ == "ref":
        return struct.pack("<3I", value.entries, value.index, value.flags)
    if type_ in ("vec2", "vec3", "vec4", "quat", "bnds"):
        return struct.pack(f"<{_SIZES[type_] // 4}f", *value)
    if type_ == "m44":
        return np.asarray(value, "<f4").T.tobytes()
    if type_ == "col":
        return struct.pack("<4B", *value)
    if type_.startswith("a_"):
        inner = type_[2:]
        head = struct.pack("<HHI", value.interpolation, value.flags, value.id)
        if inner in ("vec2", "vec3", "quat", "f32"):
            body = struct.pack(f"<{len(value.default)}f", *value.default) * 2
        elif inner in ("u32", "flag"):
            body = struct.pack("<I", *value.default) * 2
        elif inner in ("u16", "i16"):
            body = struct.pack("<h" if inner == "i16" else "<H", *value.default) * 2
        elif inner == "col":
            body = struct.pack("<4B", *value.default) * 2
        else:
            body = b""
        out = head + body
        return out + b"\0" * (_SIZES[type_] - len(out))
    raise ValueError(type_)


def pack(tag: str, version: int, values: dict) -> bytes:
    """One structure of ``tag`` in ``version`` from ``values`` (fields left out are zero)."""
    return b"".join(pack_value(t, values.get(n)) for n, t, _at in fields(tag, version))


@dataclass
class Section:
    tag: str
    offset: int
    count: int
    version: int


class M3File:
    """An M3 (or ``.m3a``) file's tag index, with its sections read on demand."""

    def __init__(self, data: bytes, name: str = "model"):
        self.data, self.name = data, name
        if data[:4] != MD34:
            if data[:4] == b"33DM":
                raise FormatError(f"{name} is an M3 from the StarCraft II beta (MD33), which Dark STL doesn't read")
            raise FormatError(f"{name} isn't an M3 file")
        _tag, index_offset, index_size = struct.unpack_from("<III", data, 0)
        if index_offset + index_size * 16 > len(data):
            raise FormatError(f"{name}: its tag index runs past the end of the file")
        self.sections = []
        for i in range(index_size):
            raw_tag, off, count, version = struct.unpack_from("<4sIII", data, index_offset + i * 16)
            tag = raw_tag[::-1].decode("latin-1")
            self.sections.append(Section(tag, off, count, version))
        self.header = self._struct("MD34", 11, 0)

    def _struct(self, tag: str, version: int, at: int) -> dict:
        if at + size_of(tag, version) > len(self.data):
            raise FormatError(f"{self.name}: a {tag} runs past the end of the file")
        return {n: _value(self.data, at + o, t) for n, t, o in fields(tag, version)}

    def section(self, ref: Ref) -> Section | None:
        if ref is None or ref.entries == 0:
            return None
        if ref.index >= len(self.sections):
            raise FormatError(f"{self.name}: a reference points past the tag index")
        return self.sections[ref.index]

    def items(self, ref: Ref, tag: str | None = None) -> list[dict]:
        """The structures a reference names."""
        s = self.section(ref)
        if s is None:
            return []
        tag = tag or s.tag
        if tag not in STRUCTS:
            raise FormatError(f"{self.name}: {tag} isn't a structure Dark STL reads")
        if s.version not in KNOWN_SIZES.get(tag, {s.version: 0}):
            raise FormatError(f"{self.name}: {tag} version {s.version} isn't one Dark STL knows")
        size = size_of(tag, s.version)
        count = min(ref.entries, s.count)
        out = []
        for i in range(count):
            d = self._struct(tag, s.version, s.offset + i * size)
            d["_version"] = s.version
            out.append(d)
        return out

    def array(self, ref: Ref, dtype: np.dtype | str | None = None) -> np.ndarray:
        """A primitive section (indices, keys, frame times) as an array."""
        s = self.section(ref)
        if s is None:
            dt = np.dtype(dtype) if dtype is not None else np.dtype("u1")
            return np.zeros((0,) + dt.shape, dt.base)
        dt = np.dtype(dtype) if dtype is not None else PRIMITIVES.get(s.tag)
        if dt is None:
            raise FormatError(f"{self.name}: {s.tag} isn't a list of values")
        count = min(ref.entries, s.count)
        if s.offset + count * dt.itemsize > len(self.data):
            raise FormatError(f"{self.name}: a {s.tag} list runs past the end of the file")
        return np.frombuffer(self.data, dt, count, s.offset).copy()

    def raw(self, ref: Ref) -> bytes:
        s = self.section(ref)
        if s is None:
            return b""
        return self.data[s.offset:s.offset + min(ref.entries, s.count)]

    def text(self, ref: Ref) -> str:
        return self.raw(ref).split(b"\0", 1)[0].decode("utf-8", "replace")

    def model(self) -> dict:
        items = self.items(self.header["model"], "MODL")
        if not items:
            raise FormatError(f"{self.name} holds no model")
        return items[0]


# -- vertices ------------------------------------------------------------------------------------------------


def vertex_layout(flags: int) -> tuple[int, dict[str, tuple[int, str, int]]]:
    """(vertex size, {attribute: (offset, kind, count)}) of a vertex format, from ``MODL.vertex_flags``."""
    at = 0
    out: dict[str, tuple[int, str, int]] = {}

    def add(name: str, size: int, kind: str = "", count: int = 0):
        nonlocal at
        if name:
            out[name] = (at, kind, count)
        at += size

    if flags & 0x1:
        add("position", 12, "f4", 3)
    pairs = (2 if flags & 0x20 else 0) + (2 if flags & 0x40 else 0)
    if pairs:
        add("weights", pairs, "u1", pairs)
        add("lookups", pairs, "u1", pairs)
    if flags & 0x80:
        add("normal_f", 12, "f4", 3)
    if flags & 0x800000:
        add("normal", 4, "u1", 4)
    if flags & 0x100:
        add("", 4)
    if flags & 0x200:
        add("color", 4, "u1", 4)
    for bit in (0x400, 0x800, 0x1000):
        if flags & bit:
            add("", 4)
    for i, bit in enumerate((0x2000, 0x4000, 0x8000, 0x10000)):
        if flags & bit:
            add(f"fuv{i}", 8, "f4", 2)
    uvs = sum(1 for bit in (0x20000, 0x40000, 0x80000, 0x100000, 0x40000000) if flags & bit)
    for i in range(uvs):
        add(f"uv{i}", 4, "i2", 2)
    if flags & 0x200000:
        add("normal_f2", 12, "f4", 3)
    if flags & 0x400000:
        add("tangent_f", 12, "f4", 3)
    if flags & 0x1000000:
        add("tangent", 4, "u1", 4)
    for bit, size in ((0x2000000, 4), (0x4000000, 12), (0x8000000, 12), (0x10000000, 4), (0x20000000, 4)):
        if flags & bit:
            add("", size)
    return at, out


@dataclass
class Vertices:
    positions: np.ndarray  # (n, 3)
    normals: np.ndarray | None
    uvs: np.ndarray | None  # (n, 2) raw int16 (scaled per region) or floats
    uv_is_float: bool
    weights: np.ndarray | None  # (n, k) 0..255
    lookups: np.ndarray | None  # (n, k), into the region's slice of the bone lookup


def read_vertices(raw: bytes, flags: int, name: str = "model") -> Vertices:
    size, layout = vertex_layout(flags)
    if not size or "position" not in layout:
        raise FormatError(f"{name}: its vertex format {flags:#x} has no positions")
    if len(raw) % size:
        raise FormatError(f"{name}: its vertices ({len(raw)} bytes) don't divide into its vertex format "
                          f"{flags:#x} ({size} bytes each)")
    n = len(raw) // size
    rows = np.frombuffer(raw, np.uint8).reshape(n, size)

    def take(attr: str) -> np.ndarray | None:
        if attr not in layout:
            return None
        at, kind, count = layout[attr]
        width = np.dtype(kind).itemsize * count
        return np.ascontiguousarray(rows[:, at:at + width]).view(np.dtype(kind).newbyteorder("<")).reshape(n, count)

    pos = take("position").astype(np.float64)
    normals = None
    if "normal" in layout:
        normals = take("normal")[:, :3].astype(np.float64) / 255.0 * 2.0 - 1.0
    elif "normal_f" in layout:
        normals = take("normal_f").astype(np.float64)
    uvs, is_float = None, False
    if "uv0" in layout:
        uvs = take("uv0").astype(np.float64)
    elif "fuv0" in layout:
        uvs, is_float = take("fuv0").astype(np.float64), True
    return Vertices(pos, normals, uvs, is_float, take("weights"), take("lookups"))


# -- the model ---------------------------------------------------------------------------------------------


@dataclass
class Region:
    index: int
    first_vertex: int
    vertex_count: int
    first_face: int  # in indices (three per triangle)
    face_count: int
    first_lookup: int
    lookup_count: int
    lookups_used: int
    root_bone: int
    flags: int
    uv_multiply: float
    uv_offset: float
    version: int
    material_ref: int | None = None  # the material reference its first batch uses


@dataclass
class Layer:
    path: str
    flags: int
    uv_source: int
    color_channels: int


@dataclass
class StdMaterial:
    name: str
    blend_mode: int
    flags: int
    layers: dict[str, Layer] = field(default_factory=dict)  # role (diff, decal, spec, norm, emis1...) -> layer


@dataclass
class Bone:
    name: str
    parent: int
    flags: int
    location: AnimRef
    rotation: AnimRef
    scale: AnimRef


@dataclass
class Track:
    times: np.ndarray  # milliseconds
    keys: np.ndarray  # (k, 3) or (k, 4)


@dataclass
class Sequence:
    name: str
    start: int  # milliseconds
    end: int
    tracks: dict[int, Track] = field(default_factory=dict)  # animation id -> its keys
    flags: int = 0


def read_sequences(m: M3File, modl: dict) -> list[Sequence]:
    """The sequences of a model or ``.m3a``, each with the key tracks of its collections (by animation id)."""
    seqs = m.items(modl["sequences"], "SEQS")
    groups = m.items(modl["stg"], "STG_")
    collections = m.items(modl["stc"], "STC_")
    out = []
    for i, s in enumerate(seqs):
        seq = Sequence(m.text(s["name"]) or f"sequence {i}", int(s["anim_ms_start"]), int(s["anim_ms_end"]),
                       flags=int(s["flags"]))
        if i < len(groups):
            for ci in m.array(groups[i]["stc_indices"], "<u4").tolist():
                if ci >= len(collections):
                    continue
                c = collections[ci]
                ids = m.array(c["anim_ids"], "<u4").tolist()
                refs = m.array(c["anim_refs"], "<u4").tolist()
                lists: dict[str, list] = {}
                for ident, r in zip(ids, refs):
                    kind_i, idx = r >> 16, r & 0xFFFF
                    if kind_i >= len(TRACK_KINDS) or ident in seq.tracks:
                        continue  # the first collection that keys an id wins (later ones are variations)
                    kind = TRACK_KINDS[kind_i]
                    if kind not in ("sd3v", "sd4q"):
                        continue
                    if kind not in lists:
                        lists[kind] = m.items(c[kind], kind.upper())
                    blocks = lists[kind]
                    if idx >= len(blocks):
                        continue
                    b = blocks[idx]
                    times = m.array(b["frames"], "<i4").astype(np.int64)
                    keys = m.array(b["keys"], ("<f4", 3) if kind == "sd3v" else ("<f4", 4)).astype(np.float64)
                    n = min(len(times), len(keys))
                    if n:
                        seq.tracks[ident] = Track(times[:n], keys[:n])
        out.append(seq)
    return out


@dataclass
class M3Model:
    name: str
    version: int
    vertices: Vertices
    faces: np.ndarray  # (n,) indices, relative to each region's first vertex (absolute before region version 3)
    regions: list[Region]
    bone_lookup: np.ndarray
    bones: list[Bone]
    rests: list[np.ndarray]  # IREF: each bone's inverse bind matrix
    material_refs: list[tuple[int, int]]  # (type, index)
    standard: list[StdMaterial]
    composite: list[list[int]]  # per composite material: the material references of its sections
    sequences: list[Sequence]
    vertex_flags: int
    notes: list[str] = field(default_factory=list)  # what couldn't be read (the rest of the model still is)


LAYER_ROLES = ("diff", "decal", "spec", "gloss", "emis1", "emis2", "envi", "envi_mask", "alpha1", "alpha2", "norm",
               "height", "light", "ao", "norm_blend1_mask", "norm_blend2_mask", "norm_blend1", "norm_blend2")


def read_model(data: bytes, name: str = "model") -> M3Model:
    m = M3File(data, name)
    modl = m.model()
    version = int(modl["_version"])
    verts = read_vertices(m.raw(modl["vertices"]), int(modl["vertex_flags"]), name)
    divisions = m.items(modl["divisions"], "DIV_")
    faces = np.zeros(0, np.int64)
    regions: list[Region] = []
    if divisions:
        div = divisions[0]
        faces = m.array(div["faces"], "<u2").astype(np.int64)
        for i, r in enumerate(m.items(div["regions"], "REGN")):
            regions.append(Region(
                i, int(r["first_vertex_index"]), int(r["vertex_count"]), int(r["first_face_index"]),
                int(r["face_count"]), int(r["first_bone_lookup_index"]), int(r["bone_lookup_count"]),
                int(r["vertex_lookups_used"]), int(r["root_bone"]), int(r.get("flags") or 0),
                float(r.get("uv_multiply", 16.0)), float(r.get("uv_offset", 0.0)), int(r["_version"])))
        for b in m.items(div["batches"], "BAT_"):
            ri = int(b["region_index"])
            if ri < len(regions) and regions[ri].material_ref is None:
                regions[ri].material_ref = int(b["material_reference_index"])
    bones = [Bone(m.text(b["name"]), int(b["parent"]), int(b["flags"]), b["location"], b["rotation"], b["scale"])
             for b in m.items(modl["bones"], "BONE")]
    rests = [it["matrix"] for it in m.items(modl["bone_rests"], "IREF")]
    notes: list[str] = []
    matrefs: list[tuple[int, int]] = []
    standard: list[StdMaterial] = []
    composite: list[list[int]] = []
    try:
        matrefs = [(int(x["type"]), int(x["material_index"])) for x in m.items(modl["material_references"], "MATM")]
        for s in m.items(modl["materials_standard"], "MAT_"):
            mat = StdMaterial(m.text(s["name"]), int(s["blend_mode"]), int(s["flags"]))
            for role in LAYER_ROLES:
                ref = s.get(f"layer_{role}")
                if ref is None:
                    continue
                layers = m.items(ref, "LAYR")
                if layers:
                    lay = layers[0]
                    mat.layers[role] = Layer(m.text(lay["color_bitmap"]).replace("\\", "/"), int(lay["flags"]),
                                             int(lay["uv_source"]), int(lay["color_channels"]))
            standard.append(mat)
        composite = [[int(sec["material_reference_index"]) for sec in m.items(c["sections"], "CMS_")]
                     for c in m.items(modl["materials_composite"], "CMP_")]
    except FormatError as exc:
        notes.append(f"Its materials couldn't be read ({exc}), so it has no textures.")
    try:
        sequences = read_sequences(m, modl)
    except FormatError as exc:
        sequences = []
        notes.append(f"Its sequences couldn't be read ({exc}).")
    return M3Model(m.text(modl["model_name"]), version, verts, faces, regions, m.array(modl["bone_lookup"], "<u2"),
                   bones, rests, matrefs, standard, composite, sequences, int(modl["vertex_flags"]), notes)


def read_animation_file(data: bytes, name: str = "animations") -> tuple[list[Sequence], set[int]]:
    """An ``.m3a``'s sequences, and the animation ids its tracks key (which say which models it is for)."""
    m = M3File(data, name)
    modl = m.model()
    seqs = read_sequences(m, modl)
    ids = {i for s in seqs for i in s.tracks}
    return seqs, ids


def bone_anim_ids(model: M3Model) -> set[int]:
    return {i for b in model.bones for i in (b.location.id, b.rotation.id, b.scale.id) if i}
