"""A Bethesda game's files by name: its ``Data`` folder's loose files and archives together.

Names are paths below ``Data``, lower case, with ``/`` (``meshes/armor/iron/cuirass_1.nif``), the same whether
a file is loose, in a BSA/BA2 archive, in a folder extracted from the archives, or in a folder Collect wrote.
Archives load in the game's order (the base game's, then each plugin's in the profile's plugin order, then the
rest by name), later ones replacing earlier ones' files, and loose files replace them all, as in the game.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path

from ...errors import FormatError
from .formats import ba2, bsa, nif
from .games import Profile, all_profiles, profile

DATA = "Data"
LOOSE_TOPS = ("meshes", "textures", "materials", "strings")
MARKER = "darkstl-game.json"  # beside a collected copy's Data folder: which game it is
NAME_SUFFIX = ".darkstl-name.json"  # beside a collected model: the name the game gives it
PLUGIN_EXTS = (".esm", ".esp", ".esl")

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Entry:
    name: str  # lower case, "/" between folders
    archive: object | None = None  # BsaArchive / Ba2Archive
    loose: Path | None = None


def child_ci(folder: Path, name: str) -> Path | None:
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


def find_ci(root: Path, rel: str) -> Path | None:
    p: Path | None = Path(root)
    for part in rel.replace("\\", "/").split("/"):
        if not part or p is None:
            continue
        p = child_ci(p, part)
    return p


def data_root(folder: Path) -> Path | None:
    """The folder names are relative to: the install's (or collected copy's) ``Data``, a ``Data`` folder itself,
    an extraction holding ``meshes``, or the one a folder inside ``meshes`` is in."""
    folder = Path(folder)
    d = child_ci(folder, DATA)
    if d is not None and d.is_dir():
        return d
    m = child_ci(folder, "meshes")
    if m is not None and m.is_dir():
        return folder
    if folder.name.lower() == "data" and folder.is_dir():
        return folder
    for anc in [folder, *folder.parents]:
        if anc.name.lower() == "meshes":
            return anc.parent
    return None


def split_path(path: Path) -> tuple[Path, str] | None:
    """A model's path -> (its data root, its name), when it sits below a ``meshes`` folder."""
    parts = Path(path).parts
    for i in range(len(parts) - 1, 0, -1):
        if parts[i].lower() == "meshes":
            return Path(*parts[:i]), "/".join(parts[i:]).lower()
    return None


def game_folder_of(root: Path) -> Path:
    return root.parent if root.name.lower() == "data" else root


def _first_nif_stream(folder: Path, limit: int = 200) -> int | None:
    seen = 0
    for d, _dirs, files in os.walk(folder):
        for f in files:
            if f.lower().endswith(".nif"):
                seen += 1
                try:
                    with open(Path(d) / f, "rb") as fh:
                        v = nif.stream_version(fh.read(256))
                except OSError:
                    v = None
                if v:
                    return v
                if seen >= limit:
                    return None
    return None


def detect(folder: Path) -> str | None:
    """Which Bethesda game a folder holds, by its files (an install, its ``Data``, an extraction, a collected
    copy)."""
    folder = Path(folder)
    marker = child_ci(folder, MARKER)
    if marker is None and folder.name.lower() == "data":
        marker = child_ci(folder.parent, MARKER)
    if marker is not None and marker.is_file():
        try:
            game = json.loads(marker.read_text("utf-8")).get("game")
            if game:
                return str(game)
        except (OSError, ValueError):
            pass
    profs = all_profiles()
    bases = [folder, folder.parent] if folder.name.lower() == "data" else [folder]
    for base in bases:
        best = None
        for p in profs:
            hits = sum(1 for f in p.recognise_files if find_ci(base, f) is not None)
            # an exe or a game's own archive tells it apart from the games sharing its files
            if hits and (best is None or hits > best[0]):
                best = (hits, p.game)
        if best is not None:
            return best[1]
    root = data_root(folder)
    if root is None:
        return None
    meshes = child_ci(root, "meshes")
    if meshes is None or not meshes.is_dir():
        return None
    stream = _first_nif_stream(meshes)
    if stream is None:
        return None
    nv = "vegas" in str(folder).lower() or "fnv" in str(folder).lower()
    cands = [p for p in profs if p.stream == stream]
    if not cands:
        cands = [p for p in profs if p.family == Profile("x", stream=stream).family]
    if nv:
        cands = [p for p in cands if "vegas" in p.game.lower()] or cands
    elif len(cands) > 1:
        cands = [p for p in cands if "vegas" not in p.game.lower()] or cands
    return cands[0].game if cands else None


class Store:
    def __init__(self, root: Path, game: str, flat: bool = False):
        self.root = Path(root)
        self.game = game
        self.flat = flat  # a folder of loose files that isn't laid out as Data (a model opened on its own)
        self.profile = profile(game)
        self.entries: dict[str, Entry] = {}
        self.notes: list[str] = []
        self.archives: list = []
        self._lock = threading.Lock()
        self._caches: dict = {}
        if flat:
            self._flat()
        else:
            self._open_archives()
            self._loose()
        self.leaves: dict[str, list[str]] = {}
        for n in self.entries:
            self.leaves.setdefault(n.rsplit("/", 1)[-1], []).append(n)

    # -- indexing ----------------------------------------------------------------------------------------------

    def archive_order(self, names: list[str]) -> list[str]:
        prof = self.profile
        low = {n.lower(): n for n in names}

        def rank(n: str) -> tuple:
            ln = n.lower()
            for i, b in enumerate(prof.base_archives):
                if ln.startswith(b.lower()):
                    return (0, i, ln)
            for i, pl in enumerate(prof.plugins):
                stem = pl.rsplit(".", 1)[0].lower()
                if ln == stem + ".bsa" or ln == stem + ".ba2" or ln.startswith(stem + " - "):
                    return (1, i, ln)
            return (2, 0, ln)

        return [low[n] for n in sorted(low, key=lambda n: rank(low[n]))]

    def _open_archives(self) -> None:
        try:
            files = [n for n in os.listdir(self.root) if n.lower().endswith((".bsa", ".ba2"))]
        except OSError:
            files = []
        for n in self.archive_order(files):
            p = self.root / n
            try:
                arc = bsa.BsaArchive(p) if n.lower().endswith(".bsa") else ba2.Ba2Archive(p)
            except (FormatError, OSError, ValueError) as exc:
                self.notes.append(f"{n} couldn't be read: {exc}")
                continue
            except Exception as exc:  # noqa: BLE001 - one broken archive doesn't stop the rest
                log.warning("Archive %s", p, exc_info=True)
                self.notes.append(f"{n} couldn't be read: {exc}")
                continue
            self.archives.append(arc)
            for name in arc.names():
                self.entries[name] = Entry(name, arc, None)

    def _loose(self) -> None:
        for top in LOOSE_TOPS:
            d = child_ci(self.root, top)
            if d is None or not d.is_dir():
                continue
            for folder, _dirs, files in os.walk(d):
                for f in files:
                    p = Path(folder) / f
                    name = p.relative_to(self.root).as_posix().lower()
                    self.entries[name] = Entry(name, None, p)

    def _flat(self) -> None:
        depth0 = len(self.root.parts)
        for folder, dirs, files in os.walk(self.root):
            if len(Path(folder).parts) - depth0 >= 3:
                dirs[:] = []
            for f in files:
                p = Path(folder) / f
                name = p.relative_to(self.root).as_posix().lower()
                self.entries[name] = Entry(name, None, p)

    # -- reading -----------------------------------------------------------------------------------------------

    @staticmethod
    def norm(name: str) -> str:
        n = name.replace("\\", "/").strip().lstrip("/").lower()
        while n.startswith("./"):
            n = n[2:]
        if n.startswith("data/"):
            n = n[5:]
        return n

    def has(self, name: str) -> bool:
        return self.norm(name) in self.entries

    def entry(self, name: str) -> Entry:
        try:
            return self.entries[self.norm(name)]
        except KeyError:
            raise FormatError(f"{name} isn't in {self.game}'s files") from None

    def read(self, name: str) -> bytes:
        e = self.entry(name)
        if e.loose is not None:
            return e.loose.read_bytes()
        return e.archive.read(e.name)  # type: ignore[union-attr]

    def size(self, name: str) -> int:
        e = self.entry(name)
        if e.loose is not None:
            try:
                return e.loose.stat().st_size
            except OSError:
                return 0
        return e.archive.size(e.name)  # type: ignore[union-attr]

    def path_of(self, name: str) -> Path:
        """Where a file is, as the library lists it: on disk, or where it would be below ``Data``."""
        e = self.entry(name)
        if e.loose is not None:
            return e.loose
        return self.root / Path(*e.name.split("/"))

    def game_folder(self) -> Path:
        return game_folder_of(self.root)

    def rel(self, name: str) -> str:
        """A file's path below :meth:`game_folder`, as Collect keeps it."""
        e = self.entry(name)
        if self.root.name.lower() == "data":
            return f"{self.root.name}/{e.name}"
        return e.name

    def archive_of(self, name: str) -> str | None:
        e = self.entries.get(self.norm(name))
        return e.archive.path.name if e is not None and e.archive is not None else None  # type: ignore[union-attr]

    def find(self, name: str) -> str | None:
        """A file named as a model or material names it (with or without ``textures/``, ``meshes/``...)."""
        n = self.norm(name)
        if not n:
            return None
        if n in self.entries:
            return n
        for top in ("textures/", "meshes/", "materials/"):
            if (top + n) in self.entries:
                return top + n
        if self.flat:  # by the file's name, those nearest first
            got = self.leaves.get(n.rsplit("/", 1)[-1])
            if got:
                return sorted(got, key=lambda c: (c.count("/"), c))[0]
        return None

    def names(self) -> list[str]:
        return list(self.entries)

    def plugins(self) -> list[Path]:
        """The plugins in ``Data``, in load order (the profile's first, masters before the others)."""
        try:
            found = [n for n in os.listdir(self.root) if n.lower().endswith(PLUGIN_EXTS)]
        except OSError:
            return []
        order = {p.lower(): i for i, p in enumerate(self.profile.plugins)}

        def rank(n: str) -> tuple:
            ln = n.lower()
            return (ln not in order, order.get(ln, 0), not ln.endswith((".esm", ".esl")), ln)

        return [self.root / n for n in sorted(found, key=rank)]

    def cached(self, key: str, make):
        with self._lock:
            if key not in self._caches:
                self._caches[key] = make()
            return self._caches[key]

    def close(self) -> None:
        for a in self.archives:
            try:
                a.close()
            except Exception:  # noqa: BLE001
                pass


_stores: dict[tuple[str, str, bool], Store] = {}
_stores_lock = threading.Lock()


def open_store(root: Path, game: str, fresh: bool = False, flat: bool = False) -> Store:
    key = (str(Path(root).resolve()), game, flat)
    with _stores_lock:
        s = None if fresh else _stores.get(key)
        if s is None:
            old = _stores.pop(key, None)
            if old is not None:
                old.close()
            s = Store(Path(root), game, flat)
            _stores[key] = s
        return s


def forget(root: Path | None = None) -> None:
    with _stores_lock:
        for key in list(_stores):
            if root is None or key[0] == str(Path(root).resolve()) or \
                    Path(key[0]).is_relative_to(Path(root).resolve()):
                _stores.pop(key).close()
