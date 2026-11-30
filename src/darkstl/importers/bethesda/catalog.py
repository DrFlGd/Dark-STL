"""Whether a folder is one of the Bethesda games, and its models sorted into kinds and groups by their paths.

Below ``meshes/``: ``weapons`` -> Weapons (by folder); ``armor``/``clothes`` -> Armor (by set); ``actors``
(Skyrim, Fallout 4), ``creatures`` and ``characters`` (Fallout 3, New Vegas) -> Characters by creature, people
as "People"; hair, heads and face geometry (``facegendata/facegeom/<plugin>/<id>.nif``, each a person's head)
-> Faces & Hair; ``architecture``, ``dungeons``, ``landscape``, ``plants``... -> Map Pieces; ``effects``,
``magic`` -> Effects; the rest -> Objects by folder. Low-detail copies (``lod``, ``_far``, ``_lod``), markers,
skeletons and collision-only files are hidden by default.
"""

from __future__ import annotations

import re
import threading
from pathlib import Path, PurePosixPath

from ...errors import FormatError
from ...model import CatalogEntry
from ..base import ScanProgress
from .store import Store, data_root, detect, open_store, split_path

MAP_PIECES = {"architecture", "dungeons", "landscape", "plants", "trees", "terrain", "water", "sky", "rocks", "cave",
              "caves", "interiors", "exteriors", "lod", "roads", "cliffs"}
EFFECTS = {"effects", "magic", "fx", "impacts", "projectiles"}
LOD = re.compile(r"(_lod(_?\d+)?|_far|lod\d*|_proxy|_shadow)$", re.I)
HIDDEN_DIRS = {"lod", "terrain", "markers", "marker", "_1stperson_lod", "precombined", "debris_lod"}

_detected: dict[str, str | None] = {}
_detect_lock = threading.Lock()


def detect_game(folder: Path) -> str | None:
    return detect(Path(folder))


def game_of(root: Path) -> str | None:
    key = str(Path(root).resolve())
    with _detect_lock:
        if key not in _detected:
            _detected[key] = detect(Path(root))
        return _detected[key]


def forget_games() -> None:
    with _detect_lock:
        _detected.clear()


def _title(word: str) -> str:
    word = word.replace("_", " ").strip()
    return word[:1].upper() + word[1:] if word else word


def classify(name: str) -> tuple[str, str]:
    """(kind, group) of a model from its name below ``Data`` (``meshes/...``)."""
    parts = [p for p in name.lower().split("/") if p]
    if parts and parts[0] == "meshes":
        parts = parts[1:]
    folders = parts[:-1]
    top = folders[0] if folders else ""
    sub = folders[1] if len(folders) > 1 else ""
    path = "/".join(folders)
    if "facegendata" in folders:
        i = folders.index("facegendata")
        plugin = folders[i + 2] if len(folders) > i + 2 else "Faces"
        return "Faces & Hair", plugin
    if any(f in ("hair", "hairline") for f in folders) or "/hair" in path:
        return "Faces & Hair", "Hair"
    if top in ("actors", "creatures", "characters"):
        if any(f in ("head", "heads", "headparts") for f in folders) or sub in ("head", "eyes", "beard", "brow"):
            return "Faces & Hair", "Heads"
        if top == "characters" or sub in ("character", "_male", "_female"):
            return "Characters", "People"
        return "Characters", _title(sub) if sub else "Creatures"
    if top == "weapons":
        return "Weapons", _title(sub) if sub and len(folders) > 1 else "Weapons"
    if top in ("armor", "armour"):
        return "Armor", _title(sub) if sub else "Armor"
    if top in ("clothes", "clothing"):
        return "Armor", f"Clothes: {_title(sub)}" if sub else "Clothes"
    if top in EFFECTS:
        return "Effects", _title(sub) if sub else _title(top)
    if top in MAP_PIECES:
        return "Map Pieces", _title(top) if not sub else f"{_title(top)}: {_title(sub)}"
    if top.startswith("dlc") and sub:  # Fallout 3 / New Vegas DLC folders: by what's inside
        kind, group = classify("/".join(parts[1:]))
        return kind, f"{group} ({top.upper()})" if group else top.upper()
    return "Objects", _title(top) if top else "Models"


def label_of(name: str) -> str:
    return PurePosixPath(name).stem


def is_hidden(name: str) -> bool:
    low = name.lower()
    stem = PurePosixPath(low).stem
    folders = low.split("/")[:-1]
    if any(f in HIDDEN_DIRS for f in folders):
        return True
    if stem.startswith(("skeleton", "marker", "xmarker")) or stem.endswith("marker"):
        return True
    return bool(LOD.search(stem))


def store_for_folder(folder: Path, fresh: bool = False) -> Store | None:
    root = data_root(Path(folder))
    if root is None:
        return None
    game = game_of(root) or detect(Path(folder))
    if game is None:
        return None
    return open_store(root, game, fresh=fresh)


def scan(folder: Path, game: str, progress: ScanProgress | None, importer: str) -> list[CatalogEntry]:
    if progress:
        progress(-1, f"Reading {game}'s archives")
    folder = Path(folder)
    root = data_root(folder)
    if root is None:
        return []
    store = open_store(root, game, fresh=True)
    with _detect_lock:
        _detected[str(root.resolve())] = game
    out = []
    for name in sorted(store.entries):
        if not name.startswith("meshes/") or not name.endswith(".nif"):
            continue
        path = store.path_of(name)
        try:
            path.relative_to(folder)
        except ValueError:
            continue
        kind, grp = classify(name)
        stem = label_of(name)
        out.append(CatalogEntry(game, kind, grp, stem, stem, path, importer, is_lod=is_hidden(name),
                                packed=store.entry(name).loose is None))
    return out


def store_for(path: Path) -> tuple[Store, str]:
    """The store a model path belongs to, and the model's name in it (a model on its own: its folder)."""
    path = Path(path)
    sp = split_path(path)
    if sp is not None:
        game = game_of(sp[0])
        if game is not None:
            store = open_store(sp[0], game)
            if store.has(sp[1]):
                return store, store.norm(sp[1])
    if path.is_file():
        from .formats import nif
        from .games import all_profiles

        with open(path, "rb") as f:
            stream = nif.stream_version(f.read(256))
        game = next((p.game for p in all_profiles() if p.stream == stream), None) or \
            next((p.game for p in all_profiles()), "Skyrim")
        store = open_store(path.parent, game, flat=True)
        return store, store.norm(path.name)
    raise FormatError(f"{path.name} isn't in the game's files")
