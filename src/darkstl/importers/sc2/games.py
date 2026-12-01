"""StarCraft II's game profile: ``importers/profiles/starcraft2.json`` (engine ``sc2``), read by the shared
profile loader, so a file of the same name in the settings folder's ``profiles/`` folder replaces it.

It holds what is a choice rather than the format: the files that say a folder is the game
(``recognise``; ``products``: the ``.build.info`` product codes; ``cdn_paths``: its CDN paths, ``tpr/sc2``, as
the install leaves Product empty), the mods in the order they load (later ones
override earlier ones; mods it doesn't name come after, campaigns last), which mods give a model's group a
suffix (``groups``: campaign, Nova, Co-op), the language whose ``GameStrings.txt`` names models (``locale``),
the size (``sc2.unit``: metres per model unit), the neutral team colour baked into team-coloured areas
(``sc2.team_colour``) and which way normal maps' green points (``textures.normal_green``; empty: worked out
from each map).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .. import profiles as shared

ENGINE = "sc2"
GAME = "StarCraft II"


@dataclass(frozen=True)
class Profile:
    game: str = GAME
    badge: str = "SC2"
    recognise_files: tuple[str, ...] = ("SC2Data", "StarCraft II.exe")
    products: tuple[str, ...] = ("s2",)
    cdn: tuple[str, ...] = ("sc2",)  # .build.info's CDN Path's last part (tpr/sc2): the install leaves Product empty
    mods: tuple[str, ...] = ("core", "liberty", "libertymulti", "swarm", "swarmmulti", "void", "voidmulti")
    groups: dict = field(default_factory=dict)  # suffix -> mod names
    locale: str = "enus"
    unit: float = 1.0
    team_colour: tuple[int, int, int] = (140, 140, 150)
    normal_green: str | None = None

    def mod_group(self, mod: str) -> str | None:
        """The group suffix of a mod (``campaign``, ``Nova``...), if the profile gives it one."""
        low = mod.lower()
        for suffix, mods in self.groups.items():
            if low in mods:
                return suffix
        return None


_cache: dict = {}


def profile() -> Profile:
    """The profile, from the shipped JSON or the settings folder's file that replaces it."""
    found = shared.get(GAME, ENGINE)
    if found is not None and _cache.get("from") is found:
        return _cache["profile"]
    data = found.data if found is not None else {}
    rec = data.get("recognise") or {}
    own = data.get("sc2") if isinstance(data.get("sc2"), dict) else {}
    kw: dict = {}
    if data.get("short"):
        kw["badge"] = str(data["short"])
    if rec.get("files"):
        kw["recognise_files"] = tuple(str(f) for f in rec["files"] if str(f).strip())
    if rec.get("products"):
        kw["products"] = tuple(str(p).lower() for p in rec["products"])
    if rec.get("cdn_paths"):
        kw["cdn"] = tuple(str(p).lower().rstrip("/").rsplit("/", 1)[-1] for p in rec["cdn_paths"] if str(p).strip())
    if data.get("mods"):
        kw["mods"] = tuple(str(m).lower().split(".", 1)[0] for m in data["mods"])
    if isinstance(data.get("groups"), dict):
        kw["groups"] = {str(k): tuple(str(m).lower() for m in v or []) for k, v in data["groups"].items()}
    if data.get("locale"):
        kw["locale"] = str(data["locale"]).lower()
    try:
        if own.get("unit") is not None and float(own["unit"]) > 0:
            kw["unit"] = float(own["unit"])
    except (TypeError, ValueError):
        pass
    tc = own.get("team_colour")
    if isinstance(tc, (list, tuple)) and len(tc) >= 3:
        try:
            kw["team_colour"] = tuple(max(0, min(255, int(v))) for v in tc[:3])
        except (TypeError, ValueError):
            pass
    green = str((data.get("textures") or {}).get("normal_green") or "").lower()
    if green in ("directx", "opengl"):
        kw["normal_green"] = green
    p = Profile(**kw)
    _cache["from"], _cache["profile"] = found, p
    return p


def forget() -> None:
    _cache.clear()
