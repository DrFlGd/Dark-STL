"""Whether a folder is StarCraft II, and its models sorted into kinds and groups by their paths in the mods.

``Assets/Units/<Race>/...`` -> Characters, grouped by race (campaign, Nova and Co-op mods' heroes in groups of
their own); ``Assets/Buildings/<Race>/...`` -> Buildings; portraits (``*Portrait*.m3``, ``Assets/Portraits``)
-> Portraits (busts); ``Assets/Doodads/`` -> Props, by tileset (the doodad name's first word); ``Assets/Effects``
-> Effects; the rest -> Objects by folder. Low-detail and placeholder copies are hidden by default.
"""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath

from ...model import LOD_SUFFIX, CatalogEntry
from ..base import ScanProgress
from .formats import casc
from .games import GAME, profile
from .store import (Store, asset_of, child_ci, data_root, loose_asset_of, loose_root, loose_root_of, mod_of,
                    mod_stem, open_store, split_path)


def detect_game(folder: Path, loose: bool = True) -> str | None:
    """StarCraft II when ``.build.info`` names it (Product ``s2``, or CDN Path ``tpr/sc2``: the install leaves
    Product empty), when the folder has the files the profile recognises (``SC2Data``, ``StarCraft II.exe``),
    is an install's or an extraction's data or sits inside one, or (``loose``) holds ``.m3`` models anywhere below.
    A ``.build.info`` that names another product (and nothing of StarCraft II's beside it) is another game."""
    folder = Path(folder)
    prof = profile()
    info = folder / ".build.info"
    rows = casc.read_build_info(info) if info.is_file() else []
    kinds = {casc.row_product(r, prof.products, prof.cdn) for r in rows}
    if "mine" in kinds:
        return GAME
    for f in prof.recognise_files:
        p = folder
        for part in f.replace("\\", "/").split("/"):
            p = child_ci(p, part) if p is not None else None
        if p is not None and p.exists():
            return GAME
    if kinds == {"other"}:
        return None  # another Battle.net game
    if folder.name.lower() == "sc2data" and (casc.is_storage(folder) or data_root(folder) is not None):
        return GAME
    if data_root(folder) is not None:
        return GAME
    if loose and loose_root(folder) is not None:
        return GAME
    return None


def _title(word: str) -> str:
    word = word.replace("_", " ").strip()
    return word[:1].upper() + word[1:] if word else word


def classify(name: str) -> tuple[str, str]:
    """(kind, group) of a model from its name."""
    asset = asset_of(name) or loose_asset_of(name)
    parts = [p for p in asset.split("/") if p]
    stem = PurePosixPath(parts[-1]).stem if parts else name
    folders = parts[1:-1] if parts and parts[0].lower() == "assets" else parts[:-1]
    top = folders[0].lower() if folders else ""
    sub = _title(folders[1]) if len(folders) > 1 else ""
    suffix = profile().mod_group(mod_stem(mod_of(name))) if mod_of(name) else None

    def g(group: str) -> str:
        return f"{group} ({suffix})" if suffix and group else group

    if "portrait" in stem.lower() or top == "portraits":
        return "Portraits", g(sub if top in ("units", "portraits") and sub else "Portraits")
    if top == "units":
        return "Characters", g(sub or "Units")
    if top == "buildings":
        return "Buildings", g(sub or "Buildings")
    if top == "doodads":
        doodad = folders[1] if len(folders) > 1 else stem
        tileset = doodad.split("_", 1)[0] if "_" in doodad else "Doodads"
        return "Props", g(_title(tileset))
    if top == "effects":
        return "Effects", g(sub or "Effects")
    if top in ("cliffs", "terrain", "tilesets", "water", "roads"):
        return "Map Pieces", g(_title(folders[0]))
    return "Objects", g(_title(folders[0]) if folders else "Models")


def label_of(name: str) -> str:
    return PurePosixPath(name).stem


_LOW = re.compile(r"(_low|_lod\d*|_lowres|_placeholder)$", re.I)


def is_lod(name: str) -> bool:
    stem = label_of(name)
    return bool(LOD_SUFFIX.search(stem) or _LOW.search(stem) or "placeholder" in name.lower())


def store_for_folder(folder: Path, cache: Path | None, fresh: bool = False) -> Store | None:
    """The store of a folder added to the library: the game's layout (an install's ``SC2Data``, an extraction's
    mods) when it has it, else its loose files when ``.m3`` models are below it."""
    folder = Path(folder)
    root = data_root(folder)
    if root is not None:
        return open_store(root, cache, fresh=fresh)
    if loose_root(folder) is not None:
        return open_store(folder, cache, fresh=fresh, flat=True, deep=True)
    return None


def scan(folder: Path, game: str, progress: ScanProgress | None, cache: Path | None, importer: str) \
        -> list[CatalogEntry]:
    if progress:
        progress(-1, "Reading StarCraft II's file list")
    store = store_for_folder(folder, cache, fresh=True)
    if store is None:
        return []
    out = []
    folder = Path(folder)
    outside = 0
    for name in store.models():
        path = store.path_of(name)
        try:
            path.relative_to(folder)
        except ValueError:
            outside += 1
            continue
        kind, grp = classify(name)
        stem = label_of(name)
        out.append(CatalogEntry(game or GAME, kind, grp, stem, stem, path, importer, is_lod=is_lod(name),
                                packed=store.entry(name).loose is None))
    store.outside = outside
    if outside and not out:
        store.trail.append(f"all {outside:,} models are outside {folder.name} (the files are named from "
                           f"{store.root})")
    return out


def store_for(path: Path, cache: Path | None = None) -> tuple[Store, str]:
    """The store a model path belongs to, and the model's name in it (a model on its own: its folder)."""
    from ...errors import FormatError
    from .store import open_store as _open

    path = Path(path)
    sp = split_path(path)
    if sp is not None:
        store = _open(sp[0], cache)
        if store.has(sp[1]):
            return store, store.entry(sp[1]).name
    lr = loose_root_of(path)
    if lr is not None:  # a model of a library folder read as loose files: textures from all of the folder
        store = _open(lr, cache, flat=True, deep=True)
        got = store.name_of(path)
        if got is not None:
            return store, got
    if path.is_file():
        store = _open(path.parent, cache, flat=True)
        return store, store.entry(path.name).name
    raise FormatError(f"{path.name} isn't in StarCraft II's files")
