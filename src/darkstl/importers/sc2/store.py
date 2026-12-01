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
ROOT_CACHE_VERSION = 3  # 2: every CKey entry kept, packages matched without regard to case (0.57.2); 3: the MAR
# dictionaries as marisa writes them, taken in the order listed (0.58.1)
ROOT_REPORT = "sc2-root-{}.bin"  # a root file that didn't read, kept for the Dark STL team (see keep_root)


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


def _mods_folder(folder: Path) -> bool:
    """Whether a folder is an extraction's ``mods`` (or ``campaigns``) folder itself."""
    if folder.name.lower() not in MOD_FOLDERS:
        return False
    try:
        return any(n.lower().endswith(MOD_SUFFIXES) for n in os.listdir(folder))
    except OSError:
        return False


def _root_here(folder: Path) -> Path | None:
    d = child_ci(folder, SC2DATA)
    if d is not None and d.is_dir():
        return d
    if folder.name.lower() == SC2DATA.lower() and folder.is_dir():
        return folder
    if _has_mods(folder):
        return folder
    return None


NESTED_DEPTH = 2  # how far below the added folder an install's SC2Data or an extraction's mods are looked for
NESTED_FOLDERS = 64  # folders looked into below it, at most


def data_root(folder: Path) -> Path | None:
    """The folder names are relative to, for a folder the user added: ``SC2Data`` of an install (or of a folder
    Collect wrote), an extraction holding ``mods``/``campaigns``, the extraction a ``mods`` folder or a folder
    inside a mod is in, or one of those a level or two below (an extraction kept in a folder of its own)."""
    folder = Path(folder)
    got = _root_here(folder)
    if got is not None:
        return got
    if _mods_folder(folder):
        return folder.parent
    sp = split_path(folder / "_")
    if sp is not None:
        return sp[0]
    level, looked = [folder], 0
    for _ in range(NESTED_DEPTH):
        nxt = []
        for f in level:
            try:
                subs = sorted(e.path for e in os.scandir(f) if e.is_dir())
            except OSError:
                continue
            for sub in subs:
                looked += 1
                if looked > NESTED_FOLDERS:
                    return None
                got = _root_here(Path(sub))
                if got is not None:
                    return got
                nxt.append(Path(sub))
        level = nxt
    return None


def storage_around(folder: Path) -> Path | None:
    """The install a folder inside an install's ``SC2Data`` (``SC2Data/data``, say) belongs to."""
    p = Path(folder)
    for _ in range(4):
        if p.name.lower() == SC2DATA.lower() and (p.parent / ".build.info").is_file():
            return p.parent
        if p.parent == p:
            break
        p = p.parent
    return None


MODEL_LOOK_FILES = 20_000  # files looked through for a model, in a folder without the game's layout


def has_models(folder: Path) -> bool:
    """Whether ``.m3`` models are anywhere below a folder (a loose extraction without the mods' folders): from
    the scan's shared listing when there is one, else a walk that gives up after :data:`MODEL_LOOK_FILES`."""
    from ... import listing

    listed = listing.last_listing(folder)
    if listed is not None:
        return any(p.suffix.lower() == ".m3" for p in listed.files)
    seen = 0
    for _dir, dirs, files in os.walk(folder):
        dirs.sort()
        for f in files:
            if f.lower().endswith(".m3"):
                return True
        seen += len(files) + len(dirs)
        if seen > MODEL_LOOK_FILES:
            return False
    return False


def loose_root(folder: Path) -> Path | None:
    """The folder itself, when it isn't laid out as the game is but holds ``.m3`` models: its files are named by
    their paths below it."""
    folder = Path(folder)
    return folder if folder.is_dir() and has_models(folder) else None


def install_of(root: Path) -> Path | None:
    """The install folder (with ``.build.info``) of a data root, when it is an install's ``SC2Data``."""
    parent = Path(root).parent
    return parent if (parent / ".build.info").is_file() and casc.is_storage(root) else None


def peek(folder: Path, n: int = 8) -> str:
    try:
        names = sorted(os.listdir(folder))
    except OSError as exc:
        return f"can't be listed ({exc.strerror or exc})"
    more = f" and {len(names) - n} more" if len(names) > n else ""
    return (", ".join(names[:n]) + more) if names else "nothing"


def why_no_storage(root: Path) -> str:
    """What is missing for a data root to be read as an install's storage."""
    root = Path(root)
    parent = root.parent
    if not (parent / ".build.info").is_file():
        return f"there is no .build.info beside {root.name} (in {parent.name} there is {peek(parent)})"
    data = child_ci(root, "data")
    if data is None or not data.is_dir():
        return f"{root.name} has no data folder (it holds {peek(root)})"
    return f"{root.name}/{data.name} holds no .idx index files (it holds {peek(data)})"


def mod_of(name: str) -> str:
    """The mod a name is in (``mods/liberty.sc2mod``), lower case; "" when it isn't in one."""
    parts = name.lower().split("/")
    if len(parts) > 2 and parts[0] in MOD_FOLDERS and parts[1].endswith(MOD_SUFFIXES):
        return f"{parts[0]}/{parts[1]}"
    return ""


def loose_asset_of(name: str, root_name: str = "") -> str:
    """A loose file's path as models name it: from its last ``Assets`` folder (``x/Assets/Textures/a.dds`` ->
    ``Assets/Textures/a.dds``; below a folder named Assets, that folder put in front), else its path."""
    parts = name.split("/")
    for i in range(len(parts) - 2, -1, -1):
        if parts[i].lower() == "assets":
            return "/".join(parts[i:])
    if root_name.lower() == "assets":
        return f"{root_name}/{name}"
    return name


def asset_of(name: str) -> str | None:
    """A name's path inside its mod's assets (``Assets/Units/...``), or None when it isn't an asset."""
    parts = name.split("/")
    if len(parts) > 3 and mod_of(name) and parts[2].lower() == ASSETS:
        return "/".join(parts[3:])
    return None


def mod_stem(mod: str) -> str:
    return mod.rsplit("/", 1)[-1].split(".", 1)[0]


log = logging.getLogger(__name__)
TRAIL_SAMPLES = 3
_report_folder: Path | None = None  # where darkstl.log is (the app's cache folder); None: nothing kept


def set_report_folder(folder: str | os.PathLike | None) -> None:
    """Where a root file that doesn't read is kept for the Dark STL team: the folder the app keeps darkstl.log in
    (the app sets it; without it, nothing is written)."""
    global _report_folder
    _report_folder = Path(folder) if folder else None


def keep_root(build_key: str, data: bytes) -> Path | None:
    """Keep the decoded root file of a build whose file list didn't read, as ``sc2-root-<first 8 of the build
    key>.bin`` beside darkstl.log, so it can be sent to the Dark STL team. Written once per build key: when the
    file is there already it's left as it is. Returns where it is (None when there's nowhere to keep it)."""
    folder = _report_folder
    tag = "".join(c for c in (build_key or "").lower() if c.isalnum())[:8] or "unknown"
    if folder is None:
        return None
    path = folder / ROOT_REPORT.format(tag)
    if path.is_file():
        return path
    try:
        folder.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    except OSError:
        log.warning("couldn't keep the StarCraft II root file as %s", path, exc_info=True)
        return None
    log.warning("kept the StarCraft II root file that didn't read (%s bytes) as %s", f"{len(data):,}", path)
    return path


def send_root_note(path: Path) -> str:
    return (f"The game's root file (its list of files) was saved as {path}: please send that file to the Dark STL "
            "team along with this note.")


def root_summary(stats: dict, size: int) -> str:
    """One line on what the root file held (see :func:`mndx.read_root`)."""
    if not stats:
        return f"root file: {size:,} bytes, not read"
    out = f"root file: {size:,} bytes, {stats.get('signature', '?')!r}"
    if "version" in stats:
        out += f" version {stats['version']}"
    if "packages" in stats:
        out += (f"; name lists: {stats['packages']:,} packages (e.g. {', '.join(stats.get('package_samples', []))}), "
                f"{stats['stripped']:,} names in packages, {stats['full']:,} full names "
                f"(e.g. {', '.join(stats.get('full_samples', []))}); {stats['entries']:,} entries in "
                f"{stats['groups']:,} groups")
    if stats.get("full_error"):
        out += f"; full names not read, files named by package ({stats['full_error']})"
    if "matched" in stats:
        out += (f"; {stats['matched']:,} files by full name, {stats['joined']:,} joined from packages"
                + (f", {stats['no_package']:,} full names in no package" if stats.get("no_package") else "")
                + (f", {stats['no_stripped']:,} without an entry" if stats.get("no_stripped") else ""))
    return out


class Store:
    """``flat``: a folder of loose files named by their paths below it, without mod folders: a model opened on
    its own (``deep`` False: its folder and three below), or a folder added to the library (``deep``)."""

    def __init__(self, root: Path, cache: Path | None = None, flat: bool = False, deep: bool = False):
        self.root = Path(root)
        self.flat = flat
        self.deep = deep
        self.entries: dict[str, Entry] = {}
        self.notes: list[str] = []
        self.trail: list[str] = []  # what each step found: the folder's notes when no model is found, and the log
        self.outside = 0  # models a scan left out, as they aren't below the folder added (catalog.scan)
        self.failed = ""  # the step that stopped the storage being read
        self.saved_root: Path | None = None  # the root file kept for the Dark STL team when it didn't read
        self.storage: casc.Storage | None = None
        self.install = install_of(self.root)
        self._lock = threading.Lock()
        self._loose()
        if self.install is not None:
            try:
                self._casc(cache)
            except Exception as exc:  # noqa: BLE001 - said in the folder's notes (and the log), loose files still read
                log.warning("StarCraft II storage in %s", self.root, exc_info=True)
                self.failed = str(exc)
                self.trail.append(f"stopped: {exc}")
                self.notes.append(f"The game's storage couldn't be read: {exc}"
                                  + (f". {send_root_note(self.saved_root)}" if self.saved_root else ""))
        elif not flat and self.root.name.lower() == SC2DATA.lower():
            self.failed = why_no_storage(self.root)
            self.trail.append(f"not read as the game's storage: {self.failed}")
        self._index()
        models = self.models()
        self.model_count = len(models)
        self.trail.append(f"{len(self.entries):,} names, {sum(1 for k in self.entries if k.endswith('.m3')):,} "
                          f"ending in .m3, {len(models):,} models listed"
                          + (f"; e.g. {', '.join(self.sample_names())}" if self.entries else ""))
        (log.warning if not models else log.info)("StarCraft II files in %s: %s", self.root, " | ".join(self.trail))

    def sample_names(self, n: int = TRAIL_SAMPLES) -> list[str]:
        """A few names, spread through the list (models first)."""
        names = sorted(e.name for e in self.entries.values())
        m3 = [x for x in names if x.lower().endswith(".m3")]
        pick = m3 or names
        if len(pick) <= n:
            return pick
        return [pick[i * (len(pick) - 1) // (n - 1)] for i in range(n)]

    def empty_note(self) -> str:
        """What the folder's notes say when the store gives no model: the step that came up empty."""
        trail = "; ".join(self.trail)
        if self.model_count:
            return (f"This folder holds none of the game's models; the {self.model_count:,} found are elsewhere in "
                    f"{self.game_folder()}. Add that folder to list them.")
        if self.failed and self.install is not None:
            head = f"The game's storage couldn't be read: {self.failed}."
        elif self.failed:
            head = f"The game's storage wasn't found: {self.failed}."
        elif self.storage is not None and not self.entries:
            head = "The game's storage was read, but its file list came out empty."
        elif self.storage is not None:
            head = f"The game's storage was read, but none of its {len(self.entries):,} file names is a .m3 model."
        elif not self.entries:
            head = f"No files were found below {self.root.name}."
        else:
            head = f"None of the {len(self.entries):,} files below {self.root.name} is a .m3 model."
        if self.saved_root:
            head += f" {send_root_note(self.saved_root)}"
        return f"{head} Please send this note to the Dark STL team. Read: {trail}"

    # -- indexing ------------------------------------------------------------

    def _add(self, e: Entry) -> None:
        self.entries.setdefault(e.name.lower(), e)

    def _walk(self, top: Path, depth: int | None):
        """Every file below ``top`` (``depth``: folders below it at most): from the scan's shared listing when
        it covers the folder, else walked now. Folders that can't be listed are counted in the trail."""
        from ... import listing

        listed = listing.last_listing(top) if depth is None else None
        if listed is not None:
            yield from listed.files
            return
        errors: list[OSError] = []
        depth0 = len(top.parts)
        for folder, dirs, files in os.walk(top, onerror=errors.append):
            if depth is not None and len(Path(folder).parts) - depth0 >= depth:
                dirs[:] = []
            for f in files:
                yield Path(folder) / f
        if errors:
            self.trail.append(f"{len(errors)} folder(s) below {top.name} couldn't be listed ({errors[0]})")

    def _loose(self) -> None:
        if self.flat:
            tops = [self.root]
        else:
            tops = [d for d in (child_ci(self.root, t) for t in MOD_FOLDERS) if d is not None and d.is_dir()]
        count = 0
        for top in tops:
            for p in self._walk(top, None if (self.deep or not self.flat) else 3):
                try:
                    rel = p.relative_to(self.root).as_posix()
                except ValueError:
                    continue
                self._add(Entry(rel, None, 0, p))
                count += 1
        if count or not self.root.name.lower() == SC2DATA.lower():
            where = self.root.name if self.flat else " and ".join(t.name for t in tops) or "no mods or campaigns folder"
            self.trail.append(f"{count:,} loose files ({where})")

    def _casc(self, cache: Path | None) -> None:
        prof = profile()
        storage = casc.Storage(self.install, self.root, prof.products, prof.cdn, self.trail)
        self.storage = storage
        key = hashlib.sha1(f"{storage.build_key}|{storage.root_ckey.hex()}".encode()).hexdigest()[:20]
        kept = cache / f"root-{key}.pickle" if cache else None
        files = None
        if kept is not None and kept.is_file():
            try:
                with open(kept, "rb") as f:
                    data = pickle.load(f)
                if data.get("v") == ROOT_CACHE_VERSION and data.get("files"):
                    files = data["files"]
                    self.trail.append(f"file list from the cache: {len(files):,} files ({data.get('read', '')})")
            except Exception:  # noqa: BLE001 - read again
                files = None
        if files is None:
            root = storage.root()
            stats: dict = {}
            try:
                files = [(r.name, r.ckey, r.size) for r in mndx.read_root(root, stats)]
            except Exception:
                self.saved_root = keep_root(storage.build_key, root)
                raise
            finally:
                if files == [] and self.saved_root is None:  # read, but it named nothing
                    self.saved_root = keep_root(storage.build_key, root)
                self.trail.append(root_summary(stats, len(root))
                                  + (f"; saved as {self.saved_root}" if self.saved_root else ""))
            if kept is not None and files:
                try:
                    kept.parent.mkdir(parents=True, exist_ok=True)
                    tmp = kept.with_suffix(".tmp")
                    with open(tmp, "wb") as f:
                        pickle.dump({"v": ROOT_CACHE_VERSION, "files": files, "read": root_summary(stats, len(root))},
                                    f)
                    tmp.replace(kept)
                except OSError:
                    pass
        for name, ckey, size in files:
            name = name.replace("\\", "/").lstrip("/")
            if name:
                self._add(Entry(name, ckey, size))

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
            a = asset_of(e.name) if not self.flat else loose_asset_of(e.name, self.root.name)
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

    def name_of(self, path: Path) -> str | None:
        """The name of a file listed by its path (:meth:`path_of`), if it is one of the store's."""
        try:
            rel = Path(path).relative_to(self.root).as_posix()
        except ValueError:
            return None
        return self.entries[rel.lower()].name if rel.lower() in self.entries else None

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


_stores: dict[tuple[str, bool, bool], Store] = {}
_stores_lock = threading.Lock()
_loose_roots: set[str] = set()  # library folders read as loose files (see loose_root)


def _key(root: Path) -> str:
    return os.path.normcase(str(Path(root).resolve()))


def open_store(root: Path, cache: Path | None = None, fresh: bool = False, flat: bool = False,
               deep: bool = False) -> Store:
    key = (_key(root), flat, deep)
    with _stores_lock:
        s = None if fresh else _stores.get(key)
        if s is None:
            old = _stores.pop(key, None)
            if old is not None:
                old.close()
            s = Store(Path(root), cache, flat, deep)
            _stores[key] = s
        if flat and deep:
            _loose_roots.add(key[0])
        return s


def remember_loose(root: Path) -> None:
    """Models below ``root`` open from its loose store (a library folder read so, kept from an earlier scan)."""
    with _stores_lock:
        _loose_roots.add(_key(root))


def is_loose_root(folder: Path) -> bool:
    with _stores_lock:
        return _key(folder) in _loose_roots


def loose_root_of(path: Path) -> Path | None:
    """The library folder read as loose files that holds ``path``, the nearest if several do."""
    p = Path(path)
    with _stores_lock:
        roots = set(_loose_roots)
    for parent in p.parents:
        if _key(parent) in roots:
            return parent
    return None


def forget(root: Path | None = None) -> None:
    """Let go of a folder's store (all of them without ``root``), closing the storage files it holds."""
    with _stores_lock:
        for key in list(_stores):
            if root is None or key[0] == _key(root) or Path(key[0]).is_relative_to(_key(root)):
                _stores.pop(key).close()
        if root is None:
            _loose_roots.clear()
