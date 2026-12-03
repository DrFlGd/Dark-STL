"""StarCraft II materials: an M3 standard material's layers -> texture roles, and the textures themselves.

Each layer of a standard material (``MAT_``) names a picture (``LAYR.color_bitmap``): ``diff`` is the albedo,
``norm`` the normal map, ``spec`` the specular map; ``emis1``/``emis2``, ``decal``, ``gloss``, ``ao``, ``envi``
and the rest are listed with the material. Composite materials (``CMP_``) take their first section's material.

Two things the game does in its shader are done to the picture instead, so the model shows as in the game:

- **Team colour.** An opaque material's albedo keeps the team-colour mask in its alpha (0: team colour,
  255: the picture). The profile's neutral team colour (``sc2.team_colour``) is mixed in where the mask says,
  shaded by the picture's own brightness, so those parts don't come out black or white.
- **Normal maps** are mostly kept "DXT5nm" style: X in alpha, Y in green, red and blue left flat. Such a map is
  turned into an ordinary one (X in red, Y in green, Z worked out into blue).

Textures changed this way are stored in model packages as pictures (PNG) under their own name
(``<path> (team colour)``, ``<path> (normal)``); the others as the game's DDS.
"""

from __future__ import annotations

import io
import threading
from dataclasses import dataclass, field

import numpy as np

from ...errors import FormatError
from ...model import Texture
from ...textures import dds
from .formats.m3 import M3Model, StdMaterial
from .games import profile
from .store import Store, asset_of

ROLE_NAMES = {"diff": "albedo", "norm": "normal", "spec": "specular", "decal": "decal", "emis1": "emissive",
              "emis2": "emissive 2", "gloss": "gloss", "ao": "ambient occlusion", "envi": "environment",
              "envi_mask": "environment mask", "alpha1": "alpha mask", "alpha2": "alpha mask 2", "height": "height",
              "light": "light map", "norm_blend1": "blended normal", "norm_blend2": "blended normal 2"}
TEAM = " (team colour)"
NORMAL = " (normal)"


class TexFile:
    """A texture file of the game, read and decoded on first use."""

    def __init__(self, store: Store, name: str):
        self.store, self.name = store, name
        self._data: bytes | None = None
        self._lock = threading.Lock()

    def data(self) -> bytes:
        with self._lock:
            if self._data is None:
                self._data = self.store.read(self.name)
            return self._data

    @property
    def is_dds(self) -> bool:
        return self.name.lower().endswith(".dds") or self.data()[:4] == b"DDS "

    def decode(self) -> np.ndarray:
        data = self.data()
        if data[:4] == b"DDS ":
            return dds.decode_dds(data)
        from PIL import Image

        try:
            with Image.open(io.BytesIO(data)) as im:
                return np.asarray(im.convert("RGBA"), np.uint8)
        except Exception as exc:  # noqa: BLE001 - said plainly
            raise FormatError(f"{self.name} isn't a picture Dark STL reads: {exc}") from None

    def codec(self) -> str:
        data = self.data()
        if data[:4] == b"DDS ":
            try:
                return dds.parse_dds(data).codec
            except Exception:  # noqa: BLE001
                return "DDS"
        return "TGA"

    def describe(self) -> str:
        data = self.data()
        if data[:4] == b"DDS ":
            info = dds.parse_dds(data)
            return f"{info.width} x {info.height}, {info.codec}, {info.mipmaps} mips"
        h, w = self.decode().shape[:2]
        return f"{w} x {h}, TGA"

    def dds(self) -> bytes | None:
        data = self.data()
        return data if data[:4] == b"DDS " else None


def display_name(store: Store, name: str) -> str:
    """A texture's name as the materials name it: its path in the mod's assets."""
    return asset_of(name) or name


def plain(store: Store, name: str) -> Texture:
    f = TexFile(store, name)
    return Texture(display_name(store, name), name, f.decode, f.describe, raw=f.dds)


def _to_float(img: np.ndarray) -> np.ndarray:
    return img.astype(np.float32) / (255.0 if img.dtype == np.uint8 else 1.0)


def team_coloured(img: np.ndarray, colour: tuple[int, int, int]) -> np.ndarray:
    """``img`` with the team colour mixed in where its alpha (the mask) is below full."""
    f = _to_float(img)
    if f.shape[2] < 4 or float(f[..., 3].min()) > 0.98:
        out = f.copy()
        out[..., 3] = 1.0
        return (out * 255 + 0.5).astype(np.uint8)
    a = f[..., 3:4]
    rgb = f[..., :3]
    lum = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    shade = np.clip(0.35 + lum * 1.3, 0.35, 1.0)[..., None]
    team = np.array(colour, np.float32) / 255.0
    mixed = rgb * a + team * shade * (1 - a)
    out = np.concatenate([mixed, np.ones_like(a)], axis=2)
    return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)


def _x_in_alpha(f: np.ndarray) -> bool:
    """Whether a normal map (floats 0..1) keeps X in alpha: the alpha isn't all opaque, and red holds nothing
    (flat) or blue can't be the normal's Z. Many of the game's maps keep a mask in red, so red alone doesn't
    tell; but an ordinary tangent-space map's blue is Z, which never points into the surface, so it stays
    above mid-grey, and these maps leave blue black."""
    if f.shape[2] < 4 or float(f[..., 3].min()) >= 0.98:
        return False
    return float(f[..., 0].std()) < 0.05 or float(np.median(f[..., 2])) < 0.4


def unswizzled_normal(img: np.ndarray) -> np.ndarray:
    """A DXT5nm-style normal map (X in alpha, Y in green) as an ordinary one; others as they are."""
    f = _to_float(img)
    if _x_in_alpha(f):
        x = f[..., 3] * 2 - 1
        y = f[..., 1] * 2 - 1
        z = np.sqrt(np.clip(1 - x * x - y * y, 0, 1))
        out = np.stack([f[..., 3], f[..., 1], z * 0.5 + 0.5, np.ones_like(x)], axis=2)
        return (out * 255 + 0.5).astype(np.uint8)
    out = f.copy()
    if out.shape[2] >= 4:
        out[..., 3] = 1.0
    return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)


def processed(store: Store, name: str, kind: str) -> Texture:
    f = TexFile(store, name)
    if kind == "team":
        colour = profile().team_colour

        def load():
            return team_coloured(f.decode(), colour)
        suffix = TEAM
    else:
        def load():
            return unswizzled_normal(f.decode())
        suffix = NORMAL
    return Texture(display_name(store, name) + suffix, name, load, f.describe, raw=None)


@dataclass
class MaterialInfo:
    name: str
    roles: dict[str, str] = field(default_factory=dict)  # albedo / normal / specular -> texture key
    textures: dict[str, Texture] = field(default_factory=dict)
    files: list[str] = field(default_factory=list)  # every texture file its layers name, found
    details: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)


def standard_of(model: M3Model, ref: int | None, depth: int = 0) -> StdMaterial | None:
    """The standard material a material reference names (a composite's first section's)."""
    if ref is None or ref >= len(model.material_refs) or depth > 4:
        return None
    type_, index = model.material_refs[ref]
    if type_ == 1 and index < len(model.standard):
        return model.standard[index]
    if type_ == 3 and index < len(model.composite) and model.composite[index]:
        return standard_of(model, model.composite[index][0], depth + 1)
    return None


def material_name(model: M3Model, ref: int | None) -> str:
    std = standard_of(model, ref)
    if std is not None and std.name:
        return std.name
    return f"material {ref}" if ref is not None else "no material"


def resolve(store: Store, model: M3Model, model_name: str, ref: int | None) -> MaterialInfo:
    info = MaterialInfo(material_name(model, ref))
    std = standard_of(model, ref)
    if std is None:
        if ref is not None and ref < len(model.material_refs):
            info.details.append(f"material type {model.material_refs[ref][0]} (not a standard one: no textures)")
        return info
    info.details.append(f"blend mode {std.blend_mode}")
    for role, layer in std.layers.items():
        if not layer.path:
            continue
        found = store.resolve(layer.path, model_name)
        info.details.append(f"{ROLE_NAMES.get(role, role)}: {layer.path}" + ("" if found else " (not found)"))
        if found is None:
            info.missing.append(layer.path)
            continue
        info.files.append(found)
        if role == "diff":
            tex = processed(store, found, "team") if std.blend_mode == 0 else plain(store, found)
            info.roles["albedo"] = tex.name
        elif role == "norm":
            tex = processed(store, found, "normal")
            info.roles["normal"] = tex.name
        elif role == "spec":
            tex = plain(store, found)
            info.roles["specular"] = tex.name
        else:
            continue
        info.textures[tex.name] = tex
    return info
