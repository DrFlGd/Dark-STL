"""A StarCraft II install's files by name: from its CASC storage, from loose extracted folders, or both.

Names are the game's own paths below ``SC2Data`` (``mods/liberty.sc2mod/base.sc2assets/Assets/Units/Terran/
Marine/Marine.m3``), the same whether a file comes from the storage, from a CascView / CASC Explorer extraction
that kept the mod folders, or from a folder Collect wrote. Loose files win over the storage's copies.

A model asks for its textures by their path inside a mod's assets (``Assets/Textures/Marine_Diffuse.dds``);
the mod that answers is the model's own, then the mods it builds on, newest first (``mods/void.sc2mod`` over
``swarm`` over ``liberty`` over ``core``), then any other; the profile names the order.
"""

from __future__ import annotations

import hashlib
import logging
import os
import pickle
import threading
from dataclasses import dataclass
from pathlib import Path

from ...errors import FormatError
from .formats import casc, mndx
from .games import profile

SC2DATA = "SC2Data"
MOD_FOLDERS = ("mods", "campaigns")
MOD_SUFFIXES = (".sc2mod", ".sc2campaign")
ASSETS = "base.sc2assets"
NAME_SUFFIX = ".darkstl-name.json"  # the name the game gives a collected model (see Sc2Importer.related_files)
ROOT_CACHE_VERSION = 1


@dataclass(frozen=True)
class Entry:
    name: str  # as the game spells it
    ckey: bytes | None = None  # in the CASC storage
    size: int = 0
    loose: Path | None = None  # a file on disk


def child_ci(folder: Path, name: str) -> Path | None:
    """``folder/name`` matched without regard to case."""
    p = Path(folder) / name
    if p.exists():
        return p
    try:
        for n in os.listdir(folder):
            if n.lower() == name.lower():
                return Path(folder) / n
    except OSError:
        return None
    return None


def _has_mods(folder: Path) -> bool:
    for top in MOD_FOLDERS:
        d = child_ci(folder, top)
        if d is not None and d.is_dir():
            try:
                if any(n.lower().endswith(MOD_SUFFIXES) for n in os.listdir(d)):
                    return True
            except OSError:
                pass
    return False


def split_path(path: Path) -> tuple[Path, str] | None:
    """A file's path -> (the folder game names are relative to, its name), when it sits in a mod folder."""
    parts = Path(path).parts
    for i in range(len(parts) - 1):
        if parts[i].lower() in MOD_FOLDERS and parts[i + 1].lower().endswith(MOD_SUFFIXES) and i > 0:
            return Path(*parts[:i]), "/".join(parts[i:])
    return None


def data_root(folder: Path) -> Path | None:
    """The folder names are relative to, for a folder the user added: ``SC2Data`` of an install (or of a folder
    Collect wrote), an extraction holding ``mods``/``campaigns``, or the one a folder inside a mod is in."""
    folder = Path(folder)
    d = child_ci(folder, SC2DATA)
    if d is not None and d.is_dir():
        return d
    if folder.name.lower() == SC2DATA.lower() and folder.is_dir():
        return folder
    if _has_mods(folder):
        return folder
    sp = split_path(folder / "_")
    return sp[0] if sp else None


def install_of(root: Path) -> Path | None:
    """The install folder (with ``.build.info``) of a data root, when it is an install's ``SC2Data``."""
    parent = Path(root).parent
    return parent if (parent / ".build.info").is_file() and casc.is_storage(root) else None


def mod_of(name: str) -> str:
    """The mod a name is in (``mods/liberty.sc2mod``), lower case; "" when it isn't in one."""
    parts = name.lower().split("/")
    if len(parts) > 2 and parts[0] in MOD_FOLDERS and parts[1].endswith(MOD_SUFFIXES):
        return f"{parts[0]}/{parts[1]}"
    return ""


def asset_of(name: str) -> str | None:
    """A name's path inside its mod's assets (``Assets/Units/...``), or None when it isn't an asset."""
    parts = name.split("/")
    if len(parts) > 3 and mod_of(name) and parts[2].lower() == ASSETS:
        return "/".join(parts[3:])
    return None


def mod_stem(mod: str) -> str:
    return mod.rsplit("/", 1)[-1].split(".", 1)[0]


class Store:
    def __init__(self, root: Path, cache: Path | None = None, flat: bool = False):
        self.root = Path(root)
        self.flat = flat  # a folder of loose files without mod folders (a model opened on its own)
        self.entries: dict[str, Entry] = {}
        self.notes: list[str] = []
        self.storage: casc.Storage | None = None
        self.install = install_of(self.root)
        self._lock = threading.Lock()
        self._loose()
        if self.install is not None:
            try:
                self._casc(cache)
            except Exception as exc:  # noqa: BLE001 - said in the folder's notes (and the log), loose files still read
                logging.getLogger(__name__).warning("StarCraft II storage in %s", self.root, exc_info=True)
                self.notes.append(f"The game's storage couldn't be read: {exc}")
        self._index()

    # -- indexing ------------------------------------------------------------

    def _add(self, e: Entry) -> None:
        self.entries.setdefault(e.name.lower(), e)

    def _loose(self) -> None:
        tops = [self.root] if self.flat else [d for d in (child_ci(self.root, t) for t in MOD_FOLDERS)
                                              if d is not None and d.is_dir()]
        for top in tops:
            depth0 = len(top.parts)
            for folder, dirs, files in os.walk(top):
                if self.flat and len(Path(folder).parts) - depth0 >= 3:
                    dirs[:] = []
                for f in files:
                    p = Path(folder) / f
                    rel = p.relative_to(self.root).as_posix()
                    self._add(Entry(rel, None, 0, p))

    def _casc(self, cache: Path | None) -> None:
        storage = casc.Storage(self.install, self.root, profile().products)
        self.storage = storage
        key = hashlib.sha1(f"{storage.build_key}|{storage.root_ckey.hex()}".encode()).hexdigest()[:20]
        kept = cache / f"root-{key}.pickle" if cache else None
        files = None
        if kept is not None and kept.is_file():
            try:
                with open(kept, "rb") as f:
                    data = pickle.load(f)
                if data.get("v") == ROOT_CACHE_VERSION:
                    files = data["files"]
            except Exception:  # noqa: BLE001 - read again
                files = None
        if files is None:
            files = [(r.name, r.ckey, r.size) for r in mndx.read_root(storage.root())]
            if kept is not None:
                try:
                    kept.parent.mkdir(parents=True, exist_ok=True)
                    tmp = kept.with_suffix(".tmp")
                    with open(tmp, "wb") as f:
                        pickle.dump({"v": ROOT_CACHE_VERSION, "files": files}, f)
                    tmp.replace(kept)
                except OSError:
                    pass
        for name, ckey, size in files:
            self._add(Entry(name.replace("\\", "/"), ckey, size))

    def _index(self) -> None:
        """Mods by priority, and every asset by its path inside the mods and by its file name."""
        prof = profile()
        mods = sorted({mod_of(n) for n in self.entries} - {""})
        known = {m: i for i, m in enumerate(prof.mods)}

        def rank(mod: str) -> tuple:
            stem = mod_stem(mod)
            return (mod.startswith("campaigns/"), known.get(stem, len(known)), stem)

        self.mods = sorted(mods, key=rank)
        self.priority = {m: i for i, m in enumerate(self.mods)}
        self.assets: dict[str, list[str]] = {}
        self.leaves: dict[str, list[str]] = {}
        self.m3a: dict[str, list[str]] = {}  # folder (lower case) -> the .m3a files in it
        for low, e in self.entries.items():
            if low.endswith(".m3a"):
                self.m3a.setdefault(low.rsplit("/", 1)[0], []).append(e.name)
            a = asset_of(e.name) if not self.flat else e.name
            if a is not None:
                self.assets.setdefault(a.lower(), []).append(low)
            self.leaves.setdefault(low.rsplit("/", 1)[-1], []).append(low)

    # -- reading -------------------------------------------------------------

    def has(self, name: str) -> bool:
        return name.lower() in self.entries

    def entry(self, name: str) -> Entry:
        try:
            return self.entries[name.lower()]
        except KeyError:
            raise FormatError(f"{name} isn't in the game's files") from None

    def names(self) -> list[str]:
        return [e.name for e in self.entries.values()]

    def read(self, name: str) -> bytes:
        e = self.entry(name)
        if e.loose is not None:
            return e.loose.read_bytes()
        if self.storage is None or e.ckey is None:
            raise FormatError(f"{name} isn't in the game's files")
        return self.storage.read_ckey(e.ckey)

    def size(self, name: str) -> int:
        e = self.entry(name)
        if e.loose is not None:
            try:
                return e.loose.stat().st_size
            except OSError:
                return 0
        return e.size

    def path_of(self, name: str) -> Path:
        """Where a file is, as the library lists it: on disk, or where it would be below ``SC2Data``."""
        e = self.entry(name)
        return e.loose if e.loose is not None else self.root / e.name

    def game_folder(self) -> Path:
        """The folder a game's files are below, as Collect keeps them: the install (or collected copy) holding
        ``SC2Data``, else the extraction itself."""
        return self.root.parent if self.root.name.lower() == SC2DATA.lower() and not self.flat else self.root

    def rel(self, name: str) -> str:
        """A file's path below :meth:`game_folder`."""
        e = self.entry(name)
        if self.root.name.lower() == SC2DATA.lower() and not self.flat:
            return f"{self.root.name}/{e.name}"
        return e.name

    def _rank_from(self, mod: str):
        own = self.priority.get(mod, -1)

        def rank(low: str) -> tuple:
            m = mod_of(low)
            p = self.priority.get(m, -1)
            if m == mod:
                return (0, 0)
            if p <= own or own < 0:
                return (1, -p)  # what the model's mod builds on, newest first
            return (2, -p)  # mods after it (other campaigns): only when nothing else has it
        return rank

    def resolve(self, path: str, from_name: str = "") -> str | None:
        """The file a model's reference (an asset path) names, from the model's mod and those it builds on."""
        p = path.replace("\\", "/").strip().lstrip("/")
        if not p:
            return None
        low = p.lower()
        if low in self.entries:
            return self.entries[low].name
        mod = mod_of(from_name)
        cands = self.assets.get(low)
        if not cands:
            cands = self.leaves.get(low.rsplit("/", 1)[-1])
            if cands and len(cands) > 1:  # by name only: those nearest the model first
                folder = from_name.lower().rsplit("/", 1)[0]
                near = [c for c in cands if c.startswith(folder)]
                cands = near or cands
        if not cands:
            if self.flat:
                stem = low.rsplit("/", 1)[-1].rsplit(".", 1)[0]
                for ext in (".dds", ".tga", ".png"):  # converted copies beside the model
                    got = self.leaves.get(stem + ext)
                    if got:
                        return self.entries[got[0]].name
            return None
        best = min(cands, key=self._rank_from(mod))
        return self.entries[best].name

    def models(self) -> list[str]:
        """Every model, each asset path once: the copy of the newest multiplayer mod (campaign mods give the
        models only they have)."""
        best: dict[str, tuple[tuple, str]] = {}
        for low, e in self.entries.items():
            if not low.endswith(".m3"):
                continue
            a = (asset_of(e.name) if not self.flat else e.name) or e.name
            m = mod_of(low)
            rank = (m.startswith("campaigns/") or profile().mod_group(mod_stem(m)) is not None,
                    -self.priority.get(m, -1))
            key = a.lower()
            if key not in best or rank < best[key][0]:
                best[key] = (rank, e.name)
        return sorted(n for _r, n in best.values())

    def textures(self) -> list[str]:
        """Every texture of the mods' assets, each asset path once (the newest mod's)."""
        out: dict[str, tuple[int, str]] = {}
        for low, e in self.entries.items():
            if not low.endswith((".dds", ".tga")):
                continue
            a = (asset_of(e.name) if not self.flat else e.name)
            if a is None:
                continue
            p = -self.priority.get(mod_of(low), -1)
            if a.lower() not in out or p < out[a.lower()][0]:
                out[a.lower()] = (p, e.name)
        return sorted(n for _p, n in out.values())

    def close(self) -> None:
        if self.storage is not None:
            self.storage.close()


_stores: dict[tuple[str, bool], Store] = {}
_stores_lock = threading.Lock()


def open_store(root: Path, cache: Path | None = None, fresh: bool = False, flat: bool = False) -> Store:
    key = (str(Path(root).resolve()), flat)
    with _stores_lock:
        s = None if fresh else _stores.get(key)
        if s is None:
            old = _stores.pop(key, None)
            if old is not None:
                old.close()
            s = Store(Path(root), cache, flat)
            _stores[key] = s
        return s


def forget(root: Path | None = None) -> None:
    """Let go of a folder's store (all of them without ``root``), closing the storage files it holds."""
    with _stores_lock:
        for key in list(_stores):
            if root is None or key[0] == str(Path(root).resolve()) or \
                    Path(key[0]).is_relative_to(Path(root).resolve()):
                _stores.pop(key).close()
