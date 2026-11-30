"""Fallout 4's material files: ``.bgsm`` (lit materials) and ``.bgem`` (effects), read as far as their textures.

Both start the same way (layout as the Material Editor by ousnius reads them; nothing copied): ``BGSM``/``BGEM``,
version, tiling flags, UV offset and scale, alpha, the alpha blend mode (a byte and two numbers), alpha test
reference and switch, eight switches (depth write and test, reflections, wetness reflections, decal, two
sided, decal without fade, non-occluder), refraction (two switches and a power), then before version 10 the
environment mapping switch and mask scale, from 10 a depth bias switch; the greyscale-to-palette switch; from
version 6 the mask writes byte. The texture paths follow, each a 4-byte length and the text: for a ``.bgsm``
diffuse, normal, smooth/spec, greyscale, then (version > 2) glow, wrinkles, specular, lighting, flow (and from
17 distance-field alpha), or (version <= 2) environment, glow, inner layer, wrinkles, displacement; for a
``.bgem`` base, greyscale, environment, normal, environment mask (and from 11 specular, lighting, glow).
Paths are below the game's ``textures`` folder. Later in a ``.bgsm`` comes the root material it builds on
(:func:`read` gives it when it can be found without reading everything else: it isn't needed here).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

from ....errors import FormatError

BGSM_SLOTS_NEW = ["diffuse", "normal", "smooth_spec", "greyscale", "glow", "wrinkles", "specular", "lighting", "flow"]
BGSM_SLOTS_OLD = ["diffuse", "normal", "smooth_spec", "greyscale", "environment", "glow", "inner_layer", "wrinkles",
                  "displacement"]
BGEM_SLOTS = ["diffuse", "greyscale", "environment", "normal", "environment_mask"]
BGEM_SLOTS_11 = BGEM_SLOTS + ["specular", "lighting", "glow"]


@dataclass
class MaterialFile:
    kind: str  # "BGSM" or "BGEM"
    version: int
    textures: dict[str, str] = field(default_factory=dict)  # slot -> path (empty slots left out)
    two_sided: bool = False
    alpha_test: bool = False
    uv_offset: tuple[float, float] = (0.0, 0.0)
    uv_scale: tuple[float, float] = (1.0, 1.0)


def read(data: bytes, name: str = "") -> MaterialFile:
    if len(data) < 8 or data[:4] not in (b"BGSM", b"BGEM"):
        raise FormatError(f"{name or 'This file'} isn't a Fallout 4 material file")
    kind = data[:4].decode()
    (version,) = struct.unpack_from("<I", data, 4)
    p = 8
    try:
        p += 4  # tiling
        uo, vo, us, vs = struct.unpack_from("<4f", data, p)
        p += 16
        p += 4  # alpha
        p += 1 + 4 + 4  # blend mode
        p += 1  # alpha test reference
        alpha_test = bool(data[p])
        p += 1
        flags = data[p:p + 8]
        p += 8
        p += 1 + 1 + 4  # refraction, falloff, power
        p += 1 + 4 if version < 10 else 1
        p += 1  # greyscale to palette
        if version >= 6:
            p += 1
        if kind == "BGSM":
            slots = BGSM_SLOTS_NEW if version > 2 else BGSM_SLOTS_OLD
            if version >= 17:
                slots = slots + ["distance_field_alpha"]
        else:
            slots = BGEM_SLOTS_11 if version >= 11 else BGEM_SLOTS
        out = MaterialFile(kind, version, two_sided=bool(flags[5]), alpha_test=alpha_test,
                           uv_offset=(uo, vo), uv_scale=(us or 1.0, vs or 1.0))
        for slot in slots:
            (n,) = struct.unpack_from("<I", data, p)
            if n > 1024:
                raise FormatError("texture path too long")
            text = data[p + 4:p + 4 + n].split(b"\0", 1)[0].decode("cp1252", "replace").strip()
            p += 4 + n
            if text:
                out.textures[slot] = text
    except (struct.error, IndexError) as exc:
        raise FormatError(f"{name or 'Material file'} is cut short: {exc}") from None
    return out
