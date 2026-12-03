"""Mesh and texture writers: STL, OBJ (+MTL), PLY, glTF binary (GLB), PNG.

Meshes arrive in the internal frame (right-handed, Z up, metres). STL and PLY
keep Z up, which is what slicers expect; OBJ and glTF are Y-up formats, so
they get a proper rotation (no mirroring) on the way out.
"""

from __future__ import annotations

import io
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .geometry.mesh import TriMesh

FORMATS = {
    ".stl": "STL (binary) - 3D printing",
    ".obj": "Wavefront OBJ with materials",
    ".ply": "PLY (binary)",
    ".glb": "glTF binary with textures",
}

# Painted 3MF (and making models watertight, and cutting them into pieces) moved to Model Workshop in 0.55.0
PAINTED_3MF_MOVED = ("Painted 3MF moved to Model Workshop: export a .glb and open it there "
                     "(github.com/DrFlGd/Model-Painter)")

Z_UP_TO_Y_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


@dataclass
class ExportOptions:
    scale: float = 1000.0  # metres -> millimetres
    ascii_stl: bool = False
    write_normals: bool = True
    textures: dict[int, np.ndarray] = field(default_factory=dict)  # material -> RGBA image (OBJ/GLB)
    material_names: list[str] = field(default_factory=list)
    progress: Callable[[float, str], None] | None = None
    # GLB: the model's skeleton in the pose the mesh is in, (bone names, parents, (B, 4, 4) world matrices in
    # metres, Z up), written as the glTF's nodes; with ``skin`` ((V, k) joints and weights per mesh vertex)
    # the mesh is bound to it, so the skeleton stands in the adjusted pose as its rest pose in Blender
    skeleton: tuple | None = None
    skin: tuple | None = None
    # GLB with a skin: the model's animations, as the glTF's animations of the skeleton's nodes (Model Workshop
    # poses a model with them), see :class:`GlbAnimation`
    animations: list[GlbAnimation] = field(default_factory=list)
    # GLB for Model Workshop, as its interchange format (docs/INTERCHANGE.md in DrFlGd/Model-Painter, version 1)
    # says: each material's normal, height and detail normal maps (see :class:`MaterialMaps`), and the format's
    # marker on the asset, with printSize when the Clean tab sized the model to print
    maps: dict[int, MaterialMaps] = field(default_factory=dict)
    interchange: bool = False
    print_size: bool = False
    generator: str = "Dark STL"
    # GLB for Model Workshop: the names of the model's parts (indexed by ``TriMesh.face_group``), so each part is
    # its own primitives (one per material it uses, each with its own range of the vertex lists) with its index
    # and name in the primitive's extras.modelWorkshop.part; None writes a primitive per material, sharing the
    # vertex lists, as a plain GLB has it
    part_names: list[str] | None = None
    # GLB for Model Workshop: every texture found for the model, (name, picture, role: "colour", "normal",
    # "detailNormal", "height" or "other"), listed in asset.extras.modelWorkshop.textures; normal maps already in
    # glTF's convention and height maps grey, as for :class:`MaterialMaps`. A picture a material already uses
    # (the same array) is written once
    listed_textures: list[tuple[str, np.ndarray, str]] = field(default_factory=list)


INTERCHANGE_VERSION = 1  # Model Workshop's interchange format the GLB for it is written to


@dataclass
class MaterialMaps:
    """A material's maps besides its colour, for a GLB: ``normal`` in glTF's convention already (see
    :func:`gltf_normal_map`), ``height`` grey (see :func:`height_picture`, ``height_mid`` the grey that stays
    on the surface), ``detail_normal`` (glTF's convention) repeated ``detail_repeat`` times across the UVs.
    The same picture given to several materials (the same array) is written once."""

    normal: np.ndarray | None = None
    normal_repeat: tuple[float, float] = (1.0, 1.0)
    height: np.ndarray | None = None
    height_mid: float = 0.5
    detail_normal: np.ndarray | None = None
    detail_repeat: tuple[float, float] = (1.0, 1.0)


def gltf_normal_map(rgba: np.ndarray, convention: str = "opengl") -> np.ndarray:
    """A tangent-space normal map as glTF has it, (H, W, 3) uint8: X right in red, Y up in green (a DirectX
    map's green turned over), and Z out of the surface rebuilt from them (a BC5 map has none, and games often
    keep something else in blue)."""
    f = np.asarray(rgba)
    f = f.astype(np.float32) / 255.0 if f.dtype == np.uint8 else f.astype(np.float32)
    if f.ndim == 2:
        f = np.stack([f, f, f], axis=-1)
    x = f[..., 0] * 2.0 - 1.0
    y = f[..., 1] * 2.0 - 1.0
    if convention == "directx":
        y = -y
    z = np.sqrt(np.clip(1.0 - x * x - y * y, 0.0, 1.0))
    out = np.stack([x, y, z], axis=-1) * 0.5 + 0.5
    return np.clip(np.rint(out * 255), 0, 255).astype(np.uint8)


def height_picture(img: np.ndarray) -> np.ndarray:
    """A height map as a grey picture: (H, W) uint8, or uint16 when it came as floating point; its red, or
    its brightness when the channels differ."""
    f = np.asarray(img)
    wide = f.dtype != np.uint8
    f = f.astype(np.float32) / 255.0 if f.dtype == np.uint8 else f.astype(np.float32)
    lum = f[..., 0] if f.ndim == 3 else f
    if f.ndim == 3 and f.shape[2] >= 3 and not np.allclose(f[..., 0], f[..., 1]):
        lum = 0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]
    lum = np.clip(lum, 0.0, 1.0)
    return (np.rint(lum * 65535).astype(np.uint16) if wide else np.rint(lum * 255).astype(np.uint8))


@dataclass
class GlbAnimation:
    """An animation for a GLB: every bone's local matrix at each frame, the bones in the order of
    ``ExportOptions.skeleton``'s names (each relative to its parent; a root's in the export frame, so moved as
    the skeleton is), in metres, Z up. ``times`` are the frames' times in seconds. :func:`bake_animation`
    turns the matrices into the glTF's keys at once, so many animations fit in memory."""

    name: str
    times: np.ndarray  # (F,)
    local: np.ndarray | None  # (F, B, 4, 4); None once baked
    extras: dict = field(default_factory=dict)  # kept as the animation's glTF extras (frame rate, source)
    # per path (translation, rotation, scale): (still (B,), first (B, k), moving (F, m, k)) in the glTF's frame
    baked: list | None = field(default=None, repr=False)
    scale: float = 1.0  # the glTF's units per metre the keys were baked for

    @property
    def nbytes(self) -> int:
        """Bytes its keys take in the GLB (baked)."""
        if self.baked is None:
            return 0
        return sum(moving.nbytes + int(still.sum()) * first.shape[1] * 4 for still, first, moving in self.baked)


def export_mesh(mesh: TriMesh, path: str | Path, options: ExportOptions | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    options = options or ExportOptions()
    ext = path.suffix.lower()
    if ext == ".stl":
        write_stl(mesh, path, options.scale, options.ascii_stl)
    elif ext == ".obj":
        write_obj(mesh, path, options)
    elif ext == ".ply":
        write_ply(mesh, path, options.scale)
    elif ext == ".glb":
        write_glb(mesh, path, options)
    elif ext == ".3mf":
        raise ValueError(PAINTED_3MF_MOVED)
    else:
        raise ValueError(f"Unsupported export format '{ext}' (choose from {', '.join(FORMATS)})")
    return path


# ---------------------------------------------------------------------------
# STL


def write_stl(mesh: TriMesh, path: Path, scale: float = 1000.0, ascii: bool = False) -> None:
    tri = (mesh.vertices * scale)[mesh.faces].astype(np.float32)
    normals = mesh.face_normals().astype(np.float32)
    if ascii:
        with open(path, "w", encoding="ascii") as fh:
            fh.write("solid darkstl\n")
            for n, t in zip(normals, tri):
                fh.write(f" facet normal {n[0]:e} {n[1]:e} {n[2]:e}\n  outer loop\n")
                for v in t:
                    fh.write(f"   vertex {v[0]:e} {v[1]:e} {v[2]:e}\n")
                fh.write("  endloop\n endfacet\n")
            fh.write("endsolid darkstl\n")
        return
    rec = np.zeros(len(tri), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    rec["n"] = normals
    rec["v"] = tri
    with open(path, "wb") as fh:
        fh.write(b"Dark STL export".ljust(80, b"\0"))
        fh.write(struct.pack("<I", len(tri)))
        fh.write(rec.tobytes())


def read_stl(path: str | Path) -> np.ndarray:
    """Read a binary STL into a (F, 3, 3) array (used by tests and previews)."""
    data = Path(path).read_bytes()
    (count,) = struct.unpack_from("<I", data, 80)
    rec = np.frombuffer(data, dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")], count=count, offset=84)
    return rec["v"].copy()


# ---------------------------------------------------------------------------
# PLY


def write_ply(mesh: TriMesh, path: Path, scale: float = 1000.0) -> None:
    v = (mesh.vertices * scale).astype("<f4")
    faces = np.zeros(mesh.n_faces, dtype=[("n", "u1"), ("i", "<i4", 3)])
    faces["n"] = 3
    faces["i"] = mesh.faces
    header = (
        "ply\nformat binary_little_endian 1.0\ncomment Dark STL export\n"
        f"element vertex {len(v)}\nproperty float x\nproperty float y\nproperty float z\n"
        f"element face {mesh.n_faces}\nproperty list uchar int vertex_indices\nend_header\n"
    )
    with open(path, "wb") as fh:
        fh.write(header.encode("ascii"))
        fh.write(v.tobytes())
        fh.write(faces.tobytes())


# ---------------------------------------------------------------------------
# OBJ


def _material_name(options: ExportOptions, mat: int) -> str:
    if mat < len(options.material_names) and options.material_names[mat]:
        name = options.material_names[mat]
    else:
        name = f"material_{mat}"
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)


def write_png(img: np.ndarray, path: Path) -> None:
    from PIL import Image

    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        if arr.ndim == 2:
            Image.fromarray(np.clip(arr * 65535, 0, 65535).astype(np.uint16)).save(path)
            return
        arr = np.clip(arr * 255, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path)


def write_obj(mesh: TriMesh, path: Path, options: ExportOptions) -> None:
    v = (mesh.vertices * options.scale) @ Z_UP_TO_Y_UP.T
    has_uv = mesh.corner_uvs is not None
    mtl_path = path.with_suffix(".mtl")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"# Dark STL export, {options.scale:g} units per metre\n")
        fh.write(f"mtllib {mtl_path.name}\n")
        np.savetxt(fh, v, fmt="v %.6f %.6f %.6f")
        if options.write_normals:
            np.savetxt(fh, mesh.vertex_normals() @ Z_UP_TO_Y_UP.T, fmt="vn %.5f %.5f %.5f")
        if has_uv:
            cuv = mesh.corner_uvs.reshape(-1, 2).astype(np.float64)
            keys = np.round(cuv * 1e6).astype(np.int64)
            uniq, inv = np.unique(keys, axis=0, return_inverse=True)
            vt = uniq / 1e6
            vt[:, 1] = 1.0 - vt[:, 1]  # OBJ's V points up
            np.savetxt(fh, vt, fmt="vt %.6f %.6f")
            vt_idx = inv.reshape(-1, 3) + 1
        vi = mesh.faces + 1
        for mat in np.unique(mesh.face_material):
            sel = mesh.face_material == mat
            fh.write(f"usemtl {_material_name(options, int(mat))}\n")
            if has_uv and options.write_normals:
                arr = np.stack([vi[sel], vt_idx[sel], vi[sel]], axis=2).reshape(-1, 9)
                np.savetxt(fh, arr, fmt="f %d/%d/%d %d/%d/%d %d/%d/%d")
            elif has_uv:
                arr = np.stack([vi[sel], vt_idx[sel]], axis=2).reshape(-1, 6)
                np.savetxt(fh, arr, fmt="f %d/%d %d/%d %d/%d")
            elif options.write_normals:
                arr = np.stack([vi[sel], vi[sel]], axis=2).reshape(-1, 6)
                np.savetxt(fh, arr, fmt="f %d//%d %d//%d %d//%d")
            else:
                np.savetxt(fh, vi[sel], fmt="f %d %d %d")
    with open(mtl_path, "w", encoding="utf-8") as fh:
        for mat in np.unique(mesh.face_material):
            name = _material_name(options, int(mat))
            fh.write(f"newmtl {name}\nKd 0.8 0.8 0.8\nKs 0 0 0\n")
            img = options.textures.get(int(mat))
            if img is not None:
                tex_path = path.with_name(f"{path.stem}_{name}.png")
                write_png(img, tex_path)
                fh.write(f"map_Kd {tex_path.name}\n")
            fh.write("\n")


# ---------------------------------------------------------------------------
# glTF binary


def write_glb(mesh: TriMesh, path: Path, options: ExportOptions) -> None:
    from PIL import Image

    scale = options.scale / 1000.0  # glTF is metric: keep metres unless the user scaled
    has_uv = mesh.corner_uvs is not None
    corner_v = mesh.faces.reshape(-1)
    if has_uv:
        cuv = mesh.corner_uvs.reshape(-1, 2)
        keys = np.column_stack([corner_v, np.round(cuv * 1e6).astype(np.int64)])
        uniq, first, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
        src_vertex = uniq[:, 0]
        uv = cuv[first].astype(np.float32)
    else:
        src_vertex, inv = np.unique(corner_v, return_inverse=True)
        uv = None
    inv = inv.reshape(-1, 3)
    face_material = np.asarray(mesh.face_material)
    # a primitive per material, or for Model Workshop per part and material, the part's index and name with it
    if options.part_names is not None:
        group = np.asarray(mesh.face_group, np.int64)
        order = np.lexsort((face_material, group))
        keys = np.stack([group[order], face_material[order]], axis=1)
        starts = np.flatnonzero(np.r_[True, np.any(keys[1:] != keys[:-1], axis=1)]) if len(order) else np.zeros(0, int)
        runs = [(order[a:b], int(keys[a, 0])) for a, b in zip(starts, list(starts[1:]) + [len(order)])]
    else:
        runs = [(np.flatnonzero(face_material == mat), None) for mat in np.unique(face_material)]
    # by part, each primitive has its own range of the vertex lists (a vertex where two meet is in both), so a
    # reader that takes a primitive's whole list takes only its vertices; otherwise the primitives share them
    spans = None
    if options.part_names is not None and len(runs) > 1:
        spans, local, picked, start = [], [], [], 0
        for faces, _part in runs:
            used, at = np.unique(inv[faces].reshape(-1), return_inverse=True)
            spans.append((start, len(used)))
            local.append(at.astype(np.uint32))
            picked.append(used)
            start += len(used)
        picked = np.concatenate(picked)
        src_vertex = src_vertex[picked]
        uv = uv[picked] if uv is not None else None
    else:
        local = [inv[faces].astype(np.uint32).reshape(-1) for faces, _part in runs]
    pos = ((mesh.vertices[src_vertex] * scale) @ Z_UP_TO_Y_UP.T).astype(np.float32)
    nrm = (mesh.vertex_normals()[src_vertex] @ Z_UP_TO_Y_UP.T).astype(np.float32)

    blob = bytearray()
    views, accessors = [], []

    def add_view(data: bytes, target: int | None = None) -> int:
        while len(blob) % 4:
            blob.append(0)
        view = {"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)}
        if target:
            view["target"] = target
        blob.extend(data)
        views.append(view)
        return len(views) - 1

    def add_accessor(arr: np.ndarray, gltf_type: str, component: int, target: int | None, minmax: bool = False) -> int:
        acc = {"bufferView": add_view(arr.tobytes(), target), "componentType": component,
               "count": int(arr.shape[0]), "type": gltf_type}
        if minmax:
            acc["min"] = arr.min(axis=0).tolist()
            acc["max"] = arr.max(axis=0).tolist()
        accessors.append(acc)
        return len(accessors) - 1

    def add_vertices(arr: np.ndarray, gltf_type: str, component: int, minmax: bool = False) -> list[int]:
        """A vertex attribute's accessor for each primitive: the same one for all, or each its own range."""
        if spans is None:
            return [add_accessor(arr, gltf_type, component, 34962, minmax)] * len(runs)
        arr = np.ascontiguousarray(arr)
        view = add_view(arr.tobytes(), 34962)
        stride = arr.itemsize * (arr.shape[1] if arr.ndim > 1 else 1)
        views[view]["byteStride"] = stride  # (several accessors read it: glTF asks for the stride then)
        out = []
        for start, count in spans:
            acc = {"bufferView": view, "byteOffset": start * stride, "componentType": component, "count": count,
                   "type": gltf_type}
            if minmax:
                acc["min"] = arr[start:start + count].min(axis=0).tolist()
                acc["max"] = arr[start:start + count].max(axis=0).tolist()
            accessors.append(acc)
            out.append(len(accessors) - 1)
        return out

    pos_acc = add_vertices(pos, "VEC3", 5126, minmax=True)
    nrm_acc = add_vertices(nrm, "VEC3", 5126)
    uv_acc = add_vertices(uv, "VEC2", 5126) if uv is not None else None

    images, textures, materials, primitives = [], [], [], []
    written: dict[int, tuple[np.ndarray, int]] = {}  # a picture (by identity) -> its texture, each written once
    extensions: set[str] = set()

    def add_texture(arr: np.ndarray) -> int:
        known = written.get(id(arr))
        if known is not None and known[0] is arr:
            return known[1]
        buf = io.BytesIO()
        pic = arr if arr.dtype in (np.uint8, np.uint16) else np.clip(arr * 255, 0, 255).astype(np.uint8)
        Image.fromarray(pic).save(buf, format="PNG")
        images.append({"bufferView": add_view(buf.getvalue()), "mimeType": "image/png"})
        textures.append({"source": len(images) - 1})
        written[id(arr)] = (arr, len(textures) - 1)
        return len(textures) - 1

    def repeated(info: dict, repeat) -> dict:
        u, v = (float(x) for x in repeat)
        if abs(u - 1) > 1e-9 or abs(v - 1) > 1e-9:
            info["extensions"] = {"KHR_texture_transform": {"scale": [u, v]}}
            extensions.add("KHR_texture_transform")
        return info

    material_of: dict[int, int] = {}  # a material of the mesh -> its glTF material

    def add_material(mat: int) -> int:
        known = material_of.get(mat)
        if known is not None:
            return known
        material = {"name": _material_name(options, int(mat)),
                    "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 1.0}}
        img = options.textures.get(int(mat))
        if img is not None and uv_acc is not None:
            material["pbrMetallicRoughness"]["baseColorTexture"] = {"index": add_texture(img), "texCoord": 0}
        maps = options.maps.get(int(mat))
        if maps is not None and uv_acc is not None:
            if maps.normal is not None:
                material["normalTexture"] = repeated({"index": add_texture(maps.normal), "texCoord": 0}, maps.normal_repeat)
            ours = {}
            if maps.height is not None:
                ours["height"] = {"index": add_texture(maps.height), "texCoord": 0, "midLevel": float(maps.height_mid),
                                  "repeat": [1, 1]}
            if maps.detail_normal is not None:
                ours["detailNormal"] = {"index": add_texture(maps.detail_normal), "texCoord": 0,
                                        "repeat": [float(x) for x in maps.detail_repeat], "strength": 1}
            if ours:
                material["extras"] = {"modelWorkshop": ours}
        materials.append(material)
        material_of[mat] = len(materials) - 1
        return material_of[mat]

    for mat in np.unique(face_material):  # the materials in the mesh's order, whatever order the parts use them in
        add_material(int(mat))
    for k, (faces, part) in enumerate(runs):
        attrs = {"POSITION": pos_acc[k], "NORMAL": nrm_acc[k]}
        if uv_acc is not None:
            attrs["TEXCOORD_0"] = uv_acc[k]
        prim = {"attributes": attrs, "indices": add_accessor(local[k], "SCALAR", 5125, 34963),
                "material": material_of[int(face_material[faces[0]])]}
        if part is not None:
            names = options.part_names
            name = names[part] if 0 <= part < len(names) and names[part] else f"Part {part + 1}"
            prim["extras"] = {"modelWorkshop": {"part": {"index": part, "name": str(name)}}}
        primitives.append(prim)
    # every texture found for the model, with its role (those a material uses written once)
    listed = []
    for name, img, role in options.listed_textures if options.interchange and uv_acc is not None else []:
        listed.append({"index": add_texture(img), "name": str(name), "role": str(role)})
        images[textures[listed[-1]["index"]]["source"]].setdefault("name", str(name))  # (the picture's name too)

    nodes = [{"mesh": 0, "name": path.stem}]
    scene_nodes = [0]
    animations = []
    if options.skeleton is not None and len(options.skeleton[0]):
        skin = _glb_skin(options, mesh, src_vertex, scale, nodes, scene_nodes, add_accessor, add_vertices)
        if skin is not None:
            joints_acc, weights_acc, skin_json = skin
            for k, prim in enumerate(primitives):
                prim["attributes"]["JOINTS_0"] = joints_acc[k]
                prim["attributes"]["WEIGHTS_0"] = weights_acc[k]
            nodes[0]["skin"] = 0
            if options.animations and not _cycles(_parents(options.skeleton)):
                animations = _glb_animations(options, skin_json["joints"], nodes, scale, add_view, accessors)
    asset = {"version": "2.0", "generator": options.generator}
    if options.interchange:
        asset["extras"] = {"modelWorkshop": {"version": INTERCHANGE_VERSION, **({"printSize": True} if options.print_size else {}),
                                             **({"textures": listed} if listed else {})}}
    gltf = {
        "asset": asset,
        "scene": 0,
        "scenes": [{"nodes": scene_nodes}],
        "nodes": nodes,
        "meshes": [{"primitives": primitives, "name": path.stem}],
        "materials": materials,
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(blob)}],
    }
    if options.skeleton is not None and nodes[0].get("skin") == 0:
        gltf["skins"] = [skin_json]
    if animations:
        gltf["animations"] = animations
    if images:
        gltf["images"] = images
        gltf["textures"] = textures
    if extensions:
        gltf["extensionsUsed"] = sorted(extensions)
    if len(blob) + 4096 >= 1 << 32:
        raise ValueError("The GLB would pass 4 GB, the most a GLB can hold: export fewer animations or smaller textures")
    js = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    js += b" " * ((-len(js)) % 4)
    while len(blob) % 4:
        blob.append(0)
    total = 12 + 8 + len(js) + 8 + len(blob)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<4sII", b"glTF", 2, total))
        fh.write(struct.pack("<I4s", len(js), b"JSON"))
        fh.write(js)
        fh.write(struct.pack("<I4s", len(blob), b"BIN\0"))
        fh.write(bytes(blob))


def _glb_skin(options: ExportOptions, mesh: TriMesh, src_vertex: np.ndarray, scale: float, nodes: list, scene_nodes: list,
              add_accessor, add_vertices) -> tuple | None:
    """The skeleton's nodes (added to ``nodes`` and the scene), and, when the mesh's weights are given, its
    joints and weights accessors (one for each primitive) and the skin (inverse bind matrices of the pose
    itself, so the mesh stays as it is)."""
    names, _parents_given, world = options.skeleton
    world = np.asarray(world, np.float64).reshape(-1, 4, 4)
    conv, conv_i = _glb_frame(scale)
    w = conv @ world @ conv_i  # the bones in the glTF's frame and units
    parents = _parents(options.skeleton)
    if _cycles(parents):
        parents = [-1] * len(names)
    first = len(nodes)
    for i, name in enumerate(names):
        local = w[i] if parents[i] < 0 else np.linalg.pinv(w[parents[i]]) @ w[i]
        nodes.append({"name": str(name), "matrix": [float(x) for x in local.T.reshape(-1)]})
    for i, p in enumerate(parents):
        if p >= 0:
            nodes[first + p].setdefault("children", []).append(first + i)
        else:
            scene_nodes.append(first + i)
    skin = options.skin
    if skin is None or len(skin[0]) != mesh.n_vertices:
        return None
    joints = np.asarray(skin[0], np.int64).reshape(mesh.n_vertices, -1)[src_vertex]
    weights = np.asarray(skin[1], np.float64).reshape(mesh.n_vertices, -1)[src_vertex]
    weights = np.where((joints >= 0) & (joints < len(names)), weights, 0.0)
    order = np.argsort(-weights, axis=1, kind="stable")[:, :4]  # glTF's one set: the four heaviest
    joints = np.take_along_axis(joints, order, axis=1)
    weights = np.take_along_axis(weights, order, axis=1)
    if joints.shape[1] < 4:
        pad = 4 - joints.shape[1]
        joints = np.pad(joints, ((0, 0), (0, pad)), constant_values=-1)
        weights = np.pad(weights, ((0, 0), (0, pad)))
    total = weights.sum(axis=1, keepdims=True)
    root = next((i for i, p in enumerate(parents) if p < 0), 0)
    none = total[:, 0] <= 0  # a vertex no bone holds goes with the skeleton's root
    weights = np.where(total > 0, weights / np.where(total > 0, total, 1), 0.0)
    joints = np.where(weights > 0, joints, 0)
    joints[none, 0], weights[none, 0] = root, 1.0
    component = 5123 if len(names) < 65535 else 5125
    joints_acc = add_vertices(joints.astype(np.uint16 if component == 5123 else np.uint32), "VEC4", component)
    weights_acc = add_vertices(weights.astype(np.float32), "VEC4", 5126)
    ibm = np.linalg.pinv(w)
    ibm[:, 3] = [0.0, 0.0, 0.0, 1.0]  # exactly affine, as glTF asks (pinv leaves crumbs of 1e-17 there)
    ibm_acc = add_accessor(np.ascontiguousarray(np.transpose(ibm, (0, 2, 1)).reshape(-1, 16)).astype(np.float32),
                           "MAT4", 5126, None)
    return joints_acc, weights_acc, {"joints": list(range(first, first + len(names))), "inverseBindMatrices": ibm_acc}


def _glb_frame(scale: float) -> tuple[np.ndarray, np.ndarray]:
    """The 4x4 matrix that carries the export frame (metres, Z up) into the glTF's (Y up, ``scale``), and back."""
    conv = np.eye(4)
    conv[:3, :3] = Z_UP_TO_Y_UP * scale
    return conv, np.linalg.inv(conv)


def _parents(skeleton: tuple) -> list[int]:
    names, parents, _world = skeleton
    return [int(p) if 0 <= int(p) < len(names) and int(p) != i else -1 for i, p in enumerate(parents)]


ANIMATION_PATHS = (("translation", "VEC3", 3), ("rotation", "VEC4", 4), ("scale", "VEC3", 3))


def bake_animation(anim: GlbAnimation, scale: float = 1.0) -> GlbAnimation:
    """``anim``'s matrices as the glTF's keys (in its frame, ``scale`` units per metre): per path, which bones
    hold still, each bone's first key, and every frame of the bones that move. Drops the matrices."""
    if anim.baked is not None:
        return anim
    conv, conv_i = _glb_frame(scale)
    local = np.asarray(anim.local, np.float64)
    local = local.reshape(len(local), -1, 4, 4)
    trs = _trs(conv @ local @ conv_i)
    trs[1] = _continuous(trs[1])
    baked = []
    for v in trs:
        v = v.astype(np.float32)
        still = np.all(np.abs(v - v[:1]) <= 1e-6, axis=(0, 2))
        baked.append((still, np.ascontiguousarray(v[0]), np.ascontiguousarray(v[:, ~still])))
    anim.baked, anim.local, anim.scale = baked, None, scale
    return anim


def _glb_animations(options: ExportOptions, joints: list[int], nodes: list, scale: float, add_view,
                    accessors: list) -> list[dict]:
    """The glTF animations of ``options.animations``: per bone, its translation, rotation and scale at each
    frame (LINEAR, as three.js's GLTFLoader reads them into clips). A track that holds still is one key; a
    bone's track that holds still at the rest pose in every animation is left out of them all."""
    n = len(joints)
    rest = np.stack([np.array(nodes[j]["matrix"], np.float64).reshape(4, 4).T for j in joints])
    rest_trs = _trs(rest[None])  # each (1, B, k)
    clips = []
    for anim in options.animations:
        if anim.baked is None:
            if anim.local is None or not len(anim.local):
                continue
            bake_animation(anim, scale)
        elif abs(anim.scale - scale) > 1e-9:
            raise ValueError(f"{anim.name} was baked for another scale")
        times = np.asarray(anim.times, np.float32).reshape(-1)
        if not len(times) or anim.baked[0][0].shape[0] != n or any(m.shape[1] and len(m) != len(times)
                                                                      for _s, _f, m in anim.baked):
            continue
        clips.append((anim, times))
    if not clips:
        return []
    # a track left out everywhere: still in every animation, where the rest pose has it
    keep = []
    for k in range(3):
        left = np.ones(n, bool)
        r = rest_trs[k][0]
        for anim, _t in clips:
            still, first, _m = anim.baked[k]
            same = np.all(np.abs(first - r) <= 1e-6, axis=1)
            if k == 1:
                same |= np.all(np.abs(first + r) <= 1e-6, axis=1)  # q and -q are the same turn
            left &= still & same
        keep.append(~left)
    out = []
    one_key = None
    for anim, times in clips:
        data = bytearray()
        outputs = []  # (bone, path, accessor type, byte offset in the animation's view, keys)
        column = [np.cumsum(~still) - 1 for still, _f, _m in anim.baked]  # a moving bone's place in ``moving``
        for b in range(n):
            for k, (path_name, kind, _w) in enumerate(ANIMATION_PATHS):
                if not keep[k][b]:
                    continue
                still, first, moving = anim.baked[k]
                values = first[b:b + 1] if still[b] or len(times) == 1 else moving[:, column[k][b]]
                outputs.append((b, path_name, kind, len(data), len(values)))
                data.extend(np.ascontiguousarray(values, np.float32).tobytes())
        if not outputs:
            continue
        view = add_view(bytes(data))
        if any(count == len(times) and count > 1 for *_x, count in outputs):
            accessors.append({"bufferView": add_view(times.tobytes()), "componentType": 5126, "count": len(times),
                              "type": "SCALAR", "min": [float(times.min())], "max": [float(times.max())]})
            all_keys = len(accessors) - 1
        else:
            all_keys = None
        samplers, channels = [], []
        for b, path_name, kind, offset, count in outputs:
            if count == 1:
                if one_key is None:
                    accessors.append({"bufferView": add_view(np.zeros(1, np.float32).tobytes()), "componentType": 5126,
                                      "count": 1, "type": "SCALAR", "min": [0.0], "max": [0.0]})
                    one_key = len(accessors) - 1
                times_acc = one_key
            else:
                times_acc = all_keys
            accessors.append({"bufferView": view, "byteOffset": offset, "componentType": 5126, "count": count,
                              "type": kind})
            samplers.append({"input": times_acc, "output": len(accessors) - 1, "interpolation": "LINEAR"})
            channels.append({"sampler": len(samplers) - 1, "target": {"node": joints[b], "path": path_name}})
        clip = {"name": str(anim.name), "samplers": samplers, "channels": channels}
        if anim.extras:
            clip["extras"] = dict(anim.extras)
        out.append(clip)
    if out:  # a node an animation moves has its rest pose as translation, rotation and scale (glTF has no matrix there)
        for b, j in enumerate(joints):
            del nodes[j]["matrix"]
            nodes[j]["translation"] = [float(x) for x in rest_trs[0][0, b]]
            nodes[j]["rotation"] = [float(x) for x in rest_trs[1][0, b]]
            nodes[j]["scale"] = [float(x) for x in rest_trs[2][0, b]]
    return out


def _trs(m: np.ndarray) -> list[np.ndarray]:
    """Translation (..., 3), rotation quaternion (x, y, z, w) (..., 4) and scale (..., 3) of 4x4 matrices: the
    rotation their polar factor, the scale what is left along its axes (one of them negative for a mirrored
    bone), any shear dropped."""
    m = np.asarray(m, np.float64)
    t = m[..., :3, 3]
    a = m[..., :3, :3]
    u, _s, vt = np.linalg.svd(a)
    r = u @ vt
    flip = np.linalg.det(r) < 0
    r = np.where(flip[..., None, None], r * np.array([1.0, 1.0, -1.0]), r)  # third column turned back
    s = np.einsum("...ji,...ji->...i", r, a)
    return [t, _quaternions(r), s]


def _quaternions(r: np.ndarray) -> np.ndarray:
    """Unit quaternions (x, y, z, w) of rotation matrices (..., 3, 3)."""
    shape = r.shape[:-2]
    r = r.reshape(-1, 3, 3)
    q = np.empty((len(r), 4))
    m00, m11, m22 = r[:, 0, 0], r[:, 1, 1], r[:, 2, 2]
    tr = m00 + m11 + m22
    case = np.argmax(np.stack([tr, m00, m11, m22], axis=1), axis=1)
    for c in range(4):
        i = case == c
        if not i.any():
            continue
        x = r[i]
        if c == 0:
            s = np.sqrt(np.maximum(tr[i] + 1.0, 1e-12)) * 2
            q[i] = np.stack([(x[:, 2, 1] - x[:, 1, 2]) / s, (x[:, 0, 2] - x[:, 2, 0]) / s,
                             (x[:, 1, 0] - x[:, 0, 1]) / s, 0.25 * s], axis=1)
        elif c == 1:
            s = np.sqrt(np.maximum(1.0 + x[:, 0, 0] - x[:, 1, 1] - x[:, 2, 2], 1e-12)) * 2
            q[i] = np.stack([0.25 * s, (x[:, 0, 1] + x[:, 1, 0]) / s, (x[:, 0, 2] + x[:, 2, 0]) / s,
                             (x[:, 2, 1] - x[:, 1, 2]) / s], axis=1)
        elif c == 2:
            s = np.sqrt(np.maximum(1.0 + x[:, 1, 1] - x[:, 0, 0] - x[:, 2, 2], 1e-12)) * 2
            q[i] = np.stack([(x[:, 0, 1] + x[:, 1, 0]) / s, 0.25 * s, (x[:, 1, 2] + x[:, 2, 1]) / s,
                             (x[:, 0, 2] - x[:, 2, 0]) / s], axis=1)
        else:
            s = np.sqrt(np.maximum(1.0 + x[:, 2, 2] - x[:, 0, 0] - x[:, 1, 1], 1e-12)) * 2
            q[i] = np.stack([(x[:, 0, 2] + x[:, 2, 0]) / s, (x[:, 1, 2] + x[:, 2, 1]) / s, 0.25 * s,
                             (x[:, 1, 0] - x[:, 0, 1]) / s], axis=1)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return q.reshape(*shape, 4)


def _continuous(q: np.ndarray) -> np.ndarray:
    """Quaternions (F, B, 4) frame to frame on the same side (q and -q are the same turn), so the turn between
    two keys is the short way round."""
    if len(q) < 2:
        return q
    flip = np.einsum("fbk,fbk->fb", q[1:], q[:-1]) < 0
    sign = np.cumprod(np.where(flip, -1.0, 1.0), axis=0)
    return np.concatenate([q[:1], q[1:] * sign[..., None]])


def _cycles(parents: list[int]) -> bool:
    for start in range(len(parents)):
        seen, i = set(), start
        while i >= 0:
            if i in seen:
                return True
            seen.add(i)
            i = parents[i]
    return False
