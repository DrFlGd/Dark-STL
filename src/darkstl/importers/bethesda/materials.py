"""Materials of the Bethesda games: which textures a shape uses, and the textures themselves.

* Fallout 3 / New Vegas: the shape's properties: ``BSShaderPPLightingProperty`` and its texture set (0 colour,
  1 normal with the specular strength in alpha, 2 glow, 3 parallax, 4 environment, 5 environment mask),
  ``BSShaderNoLightingProperty`` (one texture), or the older ``NiTexturingProperty`` (base and normal
  ``NiSourceTexture``).
* Skyrim and Skyrim Special Edition: the shape's ``BSLightingShaderProperty`` and its texture set (0 colour, 1
  normal, 2 glow / skin tint, 3 height, 4 environment, 5 environment mask, 6 face tint / inner layer, 7
  specular or back light), or ``BSEffectShaderProperty`` (its source texture).
* Fallout 4: the same shader property, whose name is a material file (``.bgsm``, ``.bgem`` below ``materials``)
  that lists the textures (diffuse, normal, smooth/spec...); the NIF's own texture set fills what the material
  file doesn't name, or stands in when it isn't there.

Normal maps made in model space (Skyrim's people, flag "model space normals", ``_msn``) give directions in the
model's frame, not the surface's, so they aren't used as normal maps (said in the material's details).
Two-channel normal maps (Fallout 4's BC5) get their blue worked out so they show as normal maps do.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

import numpy as np

from ...errors import FormatError
from ...model import Texture
from ...textures import dds
from .formats import bgsm, nif
from .store import Store

ROLE_SLOTS = {0: "albedo", 1: "normal", 2: "glow", 3: "height", 4: "environment", 5: "environment mask",
              6: "tint / inner layer", 7: "specular"}
FO3_SLOTS = {0: "albedo", 1: "normal", 2: "glow", 3: "parallax", 4: "environment", 5: "environment mask"}


class TexFile:
    """A texture file of the game, read when first used."""

    def __init__(self, store: Store, name: str):
        self.store, self.name = store, name
        self._data: bytes | None = None
        self._lock = threading.Lock()

    def data(self) -> bytes:
        with self._lock:
            if self._data is None:
                self._data = self.store.read(self.name)
            return self._data

    def decode(self) -> np.ndarray:
        data = self.data()
        if data[:4] == b"DDS ":
            return dds.decode_dds(data)
        import io

        from PIL import Image

        try:
            with Image.open(io.BytesIO(data)) as im:
                return np.asarray(im.convert("RGBA"), np.uint8)
        except Exception as exc:  # noqa: BLE001 - said plainly
            raise FormatError(f"{self.name} isn't a picture Dark STL reads: {exc}") from None

    def describe(self) -> str:
        data = self.data()
        if data[:4] == b"DDS ":
            info = dds.parse_dds(data)
            return f"{info.width} x {info.height}, {info.codec}, {info.mipmaps} mips"
        h, w = self.decode().shape[:2]
        return f"{w} x {h}"

    def raw(self) -> bytes | None:
        data = self.data()
        return data if data[:4] == b"DDS " else None


def display_name(name: str) -> str:
    """A texture's name as the game's materials name it: its path below ``textures``."""
    return name[len("textures/"):] if name.startswith("textures/") else name


def plain(store: Store, name: str) -> Texture:
    f = TexFile(store, name)
    return Texture(display_name(name), name, f.decode, f.describe, raw=f.raw)


def full_normal(img: np.ndarray) -> np.ndarray:
    """A normal map with its blue worked out when it keeps only red and green (BC5)."""
    if img.ndim != 3 or img.shape[2] < 3 or img.dtype != np.uint8 or img[..., 2].max() > 0:
        return img
    x = img[..., 0].astype(np.float32) / 127.5 - 1
    y = img[..., 1].astype(np.float32) / 127.5 - 1
    z = np.sqrt(np.clip(1 - x * x - y * y, 0, 1))
    out = img.copy()
    out[..., 2] = (z * 127.5 + 127.5 + 0.5).astype(np.uint8)
    return out


def normal_map(store: Store, name: str) -> Texture:
    f = TexFile(store, name)
    return Texture(display_name(name), name, lambda: full_normal(f.decode()), f.describe, raw=f.raw)


@dataclass
class MaterialInfo:
    name: str
    roles: dict[str, str] = field(default_factory=dict)  # albedo / normal / specular -> texture key
    textures: dict[str, Texture] = field(default_factory=dict)
    files: list[str] = field(default_factory=list)  # every file its textures and material file come from
    details: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    two_sided: bool = False
    alpha: bool = False

    def key(self) -> tuple:
        return (self.name, tuple(sorted(self.roles.items())))


def _clean(path: str) -> str:
    return path.replace("\\", "/").strip().strip("\0").lower()


def _shader_of(n: nif.Nif, shape: nif.Shape):
    if shape.shader >= 0:
        return n.block(shape.shader)
    for p in shape.properties:
        b = n.block(p)
        if isinstance(b, (nif.Shader, nif.Texturing)):
            return b
    return None


def material_file(store: Store, path: str) -> tuple[str | None, bgsm.MaterialFile | None]:
    p = _clean(path)
    if not p.endswith((".bgsm", ".bgem")):
        return None, None
    found = store.find(p if p.startswith("materials/") else "materials/" + p) or store.find(p)
    if found is None:
        return None, None
    try:
        return found, store.cached(f"material:{found}", lambda: bgsm.read(store.read(found), found))
    except (FormatError, OSError):
        return found, None


def slots_of(store: Store, n: nif.Nif, shape: nif.Shape) -> tuple[str, dict[str, str], list[str], dict]:
    """(material name, role -> texture path as the files name it, notes, flags) of a shape."""
    shader = _shader_of(n, shape)
    roles: dict[str, str] = {}
    notes: list[str] = []
    flags = {"model_space": False, "two_sided": False, "material_file": None}
    name = shape.name or f"shape {shape.index}"
    if isinstance(shader, nif.Texturing):
        for role, ref in (("albedo", shader.base), ("normal", shader.normal), ("glow", shader.glow)):
            src = n.block(ref)
            if isinstance(src, nif.SourceTexture) and src.file:
                roles[role] = src.file
        return name, roles, notes, flags
    if not isinstance(shader, nif.Shader):
        return name, roles, notes, flags
    if shader.name and not shader.name.lower().endswith((".bgsm", ".bgem")):
        name = shader.name
    slots = FO3_SLOTS if shader.type in ("BSShaderPPLightingProperty", "Lighting30ShaderProperty") else ROLE_SLOTS
    ts = n.block(shader.texture_set)
    if isinstance(ts, nif.TextureSet):
        for i, t in enumerate(ts.textures):
            if t.strip() and i in slots:
                roles.setdefault(slots[i], t)
    for role, t in shader.textures.items():
        if t.strip():
            roles.setdefault(role, t)
    if shader.type in ("BSLightingShaderProperty", "BSEffectShaderProperty"):
        if shader.flags1 & nif.SLSF1_MODEL_SPACE_NORMALS and n.bsver < 132:
            flags["model_space"] = True
        if shader.flags2 & 0x10:  # double sided
            flags["two_sided"] = True
    # Fallout 4: the material file names the textures
    for mat_name in (shader.name, shader.root_material):
        if not mat_name or not mat_name.lower().endswith((".bgsm", ".bgem")):
            continue
        found, mat = material_file(store, mat_name)
        if found is None:
            notes.append(f"material file {mat_name} isn't in the game's files")
            continue
        flags["material_file"] = found
        name = mat_name.replace("\\", "/").rsplit("/", 1)[-1]
        if mat is None:
            notes.append(f"material file {mat_name} couldn't be read")
            continue
        from_file = {"albedo": mat.textures.get("diffuse"), "normal": mat.textures.get("normal"),
                     "specular": mat.textures.get("smooth_spec"), "glow": mat.textures.get("glow"),
                     "greyscale": mat.textures.get("greyscale")}
        for role, t in from_file.items():
            if t:
                roles[role] = t  # the material file is what the game uses
        flags["two_sided"] = flags["two_sided"] or mat.two_sided
        break
    if roles.get("normal", "").lower().endswith("_msn.dds"):
        flags["model_space"] = True
    return name, roles, notes, flags


def resolve(store: Store, n: nif.Nif, shape: nif.Shape) -> MaterialInfo:
    name, paths, notes, flags = slots_of(store, n, shape)
    info = MaterialInfo(name, two_sided=flags["two_sided"])
    info.details += notes
    if flags["material_file"]:
        info.files.append(flags["material_file"])
        info.details.append(f"material file: {flags['material_file']}")
    for role, path in paths.items():
        found = store.find(_clean(path))
        info.details.append(f"{role}: {path}" + ("" if found else " (not found)"))
        if found is None:
            if role in ("albedo", "normal", "specular"):
                info.missing.append(path)
            continue
        info.files.append(found)
        if role == "albedo":
            tex = plain(store, found)
        elif role == "normal":
            if flags["model_space"]:
                info.details.append("the normal map is made in model space, so it isn't used as a surface normal map")
                continue
            tex = normal_map(store, found)
        elif role == "specular":
            tex = plain(store, found)
        else:
            continue
        info.roles[role] = tex.name
        info.textures[tex.name] = tex
    return info
