"""The Bethesda games' profiles: ``importers/profiles/{fallout3,falloutnv,skyrim,skyrimse,fallout4}.json`` (engine
``bethesda``), read by the shared profile loader, so a file of the same name in the settings folder's
``profiles/`` folder replaces one, and another file with engine ``bethesda`` adds a game (Enderal, Fallout
London, Skyrim VR...).

A profile holds what is a choice rather than the format: the files that say a folder is the game
(``recognise.files``), its plugins in load order (``plugins``: their archives load in that order, after the base
game's ``archives.base``), the archive type (``archives.type``), the language of its string tables
(``language``), and in ``bethesda``: the NIF stream version its models carry (``stream``, which tells an
extracted folder's game), metres per game unit (``unit``), where creatures keep their skeletons and animations
(``actors``, ``skeleton``, ``skeleton_female``, ``havok_skeleton``, ``animations``, ``animation_format``) and
the folder of the people's skeleton, which armour and clothes are posed with (``human``).
"""

from __future__ import annotations

from dataclasses import dataclass

from .. import profiles as shared

ENGINE = "bethesda"
FALLOUT3, FALLOUT_NV, SKYRIM, SKYRIM_SE, FALLOUT4 = ("Fallout 3", "Fallout: New Vegas", "Skyrim",
                                                     "Skyrim Special Edition", "Fallout 4")
GAMES = (FALLOUT3, FALLOUT_NV, SKYRIM, SKYRIM_SE, FALLOUT4)
UNIT = 0.0142875  # metres per game unit (70 units to the yard)


@dataclass(frozen=True)
class Profile:
    game: str
    badge: str = ""
    recognise_files: tuple[str, ...] = ()
    plugins: tuple[str, ...] = ()
    archive_type: str = "bsa"
    base_archives: tuple[str, ...] = ()
    language: str = "english"
    stream: int = 0
    unit: float = UNIT
    actors: tuple[str, ...] = ("meshes/actors",)
    skeleton: tuple[str, ...] = ()
    skeleton_female: tuple[str, ...] = ()
    havok_skeleton: tuple[str, ...] = ()
    animations: tuple[str, ...] = ("animations",)
    animation_format: str = "hkx"
    human: str = ""
    normal_green: str | None = None
    max_animations: int = 800

    @property
    def family(self) -> str:
        """``fo3`` (Fallout 3 and New Vegas), ``skyrim``, ``sse`` or ``fo4``: which layouts its files use."""
        if self.stream >= 130:
            return "fo4"
        if self.stream >= 100:
            return "sse"
        if self.stream >= 83:
            return "skyrim"
        return "fo3"


def _strs(v) -> tuple[str, ...]:
    if isinstance(v, str):
        return (v,)
    return tuple(str(x) for x in (v or []) if isinstance(x, (str, int, float)))


def _from(found) -> Profile:
    data = found.data
    rec = data.get("recognise") or {}
    arch = data.get("archives") if isinstance(data.get("archives"), dict) else {}
    own = data.get("bethesda") if isinstance(data.get("bethesda"), dict) else {}
    kw: dict = {"game": found.name, "badge": str(data.get("short") or "")}
    kw["recognise_files"] = _strs(rec.get("files"))
    kw["plugins"] = _strs(data.get("plugins"))
    if arch.get("type") in ("bsa", "ba2"):
        kw["archive_type"] = arch["type"]
    kw["base_archives"] = _strs(arch.get("base"))
    if data.get("language"):
        kw["language"] = str(data["language"]).lower()
    for key in ("actors", "skeleton", "skeleton_female", "havok_skeleton", "animations"):
        if key in own:
            kw[key] = tuple(s.replace("\\", "/").strip("/").lower() for s in _strs(own[key]))
    for key in ("animation_format", "human"):
        if own.get(key) is not None:
            kw[key] = str(own[key]).replace("\\", "/").strip("/").lower()
    try:
        if own.get("stream") is not None:
            kw["stream"] = int(own["stream"])
        if own.get("unit") is not None and float(own["unit"]) > 0:
            kw["unit"] = float(own["unit"])
        if own.get("max_animations") is not None:
            kw["max_animations"] = max(1, int(own["max_animations"]))
    except (TypeError, ValueError):
        pass
    green = str((data.get("textures") or {}).get("normal_green") or "").lower()
    if green in ("directx", "opengl"):
        kw["normal_green"] = green
    return Profile(**kw)


_cache: dict = {}


def all_profiles() -> list[Profile]:
    """Every Bethesda game's profile (shipped, replaced or added in the settings folder)."""
    found = shared.profiles(ENGINE)
    key = tuple(id(p) for p in found)
    if _cache.get("key") != key:
        _cache["key"] = key
        _cache["list"] = [_from(p) for p in found]
    return list(_cache["list"])


def profile(game: str | None) -> Profile:
    for p in all_profiles():
        if p.game == game:
            return p
    return Profile(game or "Bethesda game")


def names() -> tuple[str, ...]:
    return tuple(p.game for p in all_profiles()) or GAMES


def forget() -> None:
    _cache.clear()
