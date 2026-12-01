"""What a game folder needs and why a scan of it found what it found.

:func:`diagnose` is the ladder shown when a folder gives no models (and saved in a folder report): is the folder
there, is it recognised as the game it was added as, does it hold the game's archives, did each importer's own
checks pass (:meth:`Importer.diagnose`: an archive that doesn't open, a missing Oodle library...), how many
models and names were found. :func:`game_setup` is the Game setup card: for one game, the rows of what it needs
from outside (the Oodle library, an AES key, type mappings, file lists), each with whether it's there and the
fix that adds it. Both only look: nothing is unpacked or opened beyond an archive's header.
"""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

ARCHIVE_TYPES = {
    ".bhd": "FromSoftware archive headers", ".bhd5": "FromSoftware archive headers", ".bdt": "FromSoftware archives",
    ".archive": "REDengine archives", ".pak": "pak archives", ".utoc": "Unreal IoStore containers",
    ".ucas": "Unreal IoStore data", ".rpf": "RAGE archives", ".img": ".img archives", ".bsa": "Bethesda archives",
    ".ba2": "Bethesda archives", ".resources": "id Tech resources", ".streamdb": "id Tech stream databases",
    ".upk": "Unreal 3 packages", ".xxx": "Unreal 3 packages", ".idx": "CASC indexes",
}
OODLE_GAMES = ("Sekiro", "Elden Ring", "Cyberpunk 2077", "DOOM Eternal", "DOOM: The Dark Ages")
OODLE_NAMES = ("oo2core", "oo2ext", "liboo2core", "kraken")
WALK_LIMIT = 40_000  # files looked at when counting a folder's archives


def step(label: str, ok: bool | None, detail: str = "", fix: dict | None = None) -> dict:
    """One rung of a ladder: ``ok`` True (fine), False (the problem), None (worth knowing)."""
    return {"label": label, "ok": ok, "detail": detail, "fix": fix}


def count_archives(root: Path, limit: int = WALK_LIMIT) -> tuple[Counter, int, bool]:
    """The archive files under ``root`` by type, how many files were looked at, and whether there were more."""
    found: Counter = Counter()
    seen = 0
    for dirpath, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d.lower() not in ("__pycache__", "saved", "logs", "crashes")]
        for f in files:
            seen += 1
            ext = os.path.splitext(f)[1].lower()
            if ext in ARCHIVE_TYPES:
                found[ext] += 1
            if seen >= limit:
                return found, seen, True
    return found, seen, False


def oodle_near(folders: list[Path]) -> Path | None:
    """An Oodle library in a game's folders (beside its executable, in bin/x64, in Game), if one is."""
    for root in folders:
        for d in (root, root / "Game", root / "bin" / "x64", root.parent, root.parent / "bin" / "x64"):
            try:
                for p in d.iterdir():
                    if p.is_file() and p.name.lower().startswith(OODLE_NAMES) and p.suffix.lower() in (".dll", ".so", ".dylib"):
                        return p
            except OSError:
                continue
    return None


def _oodle_row(game: str, folders: list[Path], notes: list[str]) -> dict:
    from .importers.fromsoft.formats import oodle

    near = oodle_near(folders)
    chosen = oodle.located()
    fix = {"action": "oodle", "label": "Choose the Oodle DLL…"}
    needed = any("oodle" in n.lower() for n in notes)
    if near is not None:
        return step("Oodle library", True, f"The game's own: {near}", None)
    if chosen is not None:
        return step("Oodle library", True, f"{chosen}", None)
    return step("Oodle library", False if needed else None,
                f"{game} compresses its files with Oodle. Dark STL uses the game's own copy (oo2core_*.dll in its "
                "folder); none was found, so choose one" + (": its models can't be read without it." if needed else "."), fix)


def _unreal_rows(game: str, folders: list[Path], notes: list[str]) -> list[dict]:
    from .importers.borderlands.ue4 import vfs
    from .importers.borderlands.ue4.usmap import find_mappings
    from .importers.unreal.profile import get

    prof = get(game)
    rows = []
    keys = vfs.known_keys(folders[0] if folders else None, game)
    aes_needed = any("aes" in n.lower() for n in notes)
    own = bool(prof and prof.aes_keys)
    rows.append(step("AES key", True if keys and not aes_needed else False if aes_needed else None,
                     ("It comes with Dark STL." if own and not aes_needed else
                      f"{len(keys)} key{'s' if len(keys) != 1 else ''} known." if keys and not aes_needed else
                      "Its paks are encrypted and no key known opens them: add the game's AES key." if aes_needed else
                      "Only needed when the game's paks are encrypted: Dark STL says so when it reads them."),
                     {"action": "aes", "label": "Add an AES key…"}))
    usmap_needed = any(".usmap" in n.lower() or "type mappings" in n.lower() for n in notes)
    try:
        maps = find_mappings(folders[0], game, _settings_dir()) if folders else None
    except Exception:  # noqa: BLE001 - one that doesn't read is as good as none
        maps = None
    rows.append(step("Type mappings (.usmap)", True if maps is not None else False if usmap_needed else None,
                     "Found." if maps is not None else
                     "Its packages are stored without property names: add the game's .usmap (UE4SS or Dumper-7 make one)."
                     if usmap_needed else "Only needed for games that store their packages without property names "
                     "(most Unreal 5 games): Dark STL says so when it reads one.",
                     {"action": "usmap", "label": "Add type mappings…"}))
    return rows


def _settings_dir():
    try:
        from .app.config import config_dir
    except Exception:  # noqa: BLE001
        return None
    return config_dir()


def _file_lists_row(game: str) -> dict | None:
    from .importers.fromsoft import unpack

    spec = unpack.archives_for(game)
    if spec is None:
        return None
    lists_dir = _settings_dir() / "filelists" if _settings_dir() else None
    status = next((s for s in unpack.lists_status(lists_dir) if s["game"] == game), None)
    have = (status or {}).get("bundled") or []
    newer = (status or {}).get("downloaded") or []
    return step("File lists", True if have or newer else False,
                (f"Newer lists downloaded {status['downloaded_at']}." if newer and status.get("downloaded_at") else
                 "The lists that come with Dark STL name the files in its archives. Newer ones name more."),
                {"action": "file_lists", "label": "Get file lists…"})


def is_unreal(game: str) -> bool:
    try:
        from .importers.unreal.profile import get
    except ImportError:
        return False
    try:
        return get(game) is not None
    except Exception:  # noqa: BLE001
        return False


def game_setup(game: str, folders: list[Path], notes: list[str] | None = None) -> list[dict]:
    """What ``game`` needs from outside its own folders, each with whether it's there and the fix that adds it:
    only the rows that apply to the game."""
    notes = list(notes or [])
    rows = []
    if game in OODLE_GAMES or any("oodle" in n.lower() for n in notes):
        rows.append(_oodle_row(game, folders, notes))
    if is_unreal(game):
        rows += _unreal_rows(game, folders, notes)
    fl = _file_lists_row(game)
    if fl is not None:
        rows.append(fl)
    return rows


def diagnose(root: Path, game: str, found: list, notes: list[str], names: int = 0) -> list[dict]:
    """Why a scan of ``root`` (added as ``game``) found what it found: a ladder of steps (see :func:`step`)."""
    from .importers import IMPORTERS
    from .installs import EXPECTED
    from .library import OTHER_MODELS, detect_game

    root = Path(root)
    out = []
    if not root.is_dir():
        return [step("The folder is there", False, f"There's no folder at {root}: was it moved, or is its drive "
                     "unplugged?", {"action": "rescan", "label": "Rescan", "path": str(root)})]
    try:
        top = sum(1 for _ in root.iterdir())
    except OSError as exc:
        return [step("The folder can be read", False, f"Windows wouldn't let Dark STL list it: {exc.strerror or exc}.")]
    out.append(step("The folder is there", True, f"{top:,} file{'s' if top != 1 else ''} and folder{'s' if top != 1 else ''} in it."))
    try:
        seen_as = detect_game(root)
    except Exception:  # noqa: BLE001
        seen_as = None
    if seen_as == game:
        out.append(step(f"Recognised as {game}", True))
    elif seen_as:
        out.append(step(f"Recognised as {game}", False, f"Its files look like {seen_as}'s, but it was added as {game}. "
                        "Change its game in the folder's menu."))
    elif game in EXPECTED:
        out.append(step(f"Recognised as {game}", False, f"Dark STL expected {EXPECTED[game]}."))
    elif game != OTHER_MODELS:
        out.append(step(f"Recognised as {game}", None, "No game's own files were found: read as a folder of model files."))
    archives, seen, more = count_archives(root)
    if archives:
        kinds = ", ".join(f"{n:,} {ext}" for ext, n in archives.most_common(6))
        out.append(step("The game's archives", True, f"{kinds}{' (and more: the folder is large)' if more else ''}."))
    else:
        from .importers.fromsoft import unpack

        among = f"None among {seen:,} file{'s' if seen != 1 else ''}{' (the first ones)' if more else ''}"
        if unpack.archives_for(game) is not None and not found:  # a game that ships its models packed
            out.append(step("The game's archives", False, f"{among}. {game} keeps its models in archives "
                            f"({', '.join(a + unpack.archives_for(game).header_ext for a in unpack.archives_for(game).archives[:3])}…): "
                            "choose the folder that holds them, or a folder its models were unpacked into."))
        else:
            out.append(step("The game's archives", None, f"{among}: only loose model files are read."))
    for imp in IMPORTERS:
        try:
            out += imp.diagnose(root, game)
        except Exception as exc:  # noqa: BLE001 - its checks couldn't run: said, not raised
            out.append(step(f"{imp.name}'s checks", None, f"Couldn't run: {exc}"))
    by: Counter = Counter()
    for e in found:
        by[e.importer] += 1
    names_of = {imp.key: imp.name for imp in IMPORTERS}
    if found:
        parts = ", ".join(f"{names_of.get(k, k)} {n:,}" for k, n in by.most_common())
        out.append(step("Models found", True, f"{len(found):,} ({parts})."))
    else:
        out.append(step("Models found", False, "None." + (f" {notes[0]}" if notes else "")))
    if found:
        out.append(step("In-game names", True if names else None,
                        f"{names:,} of the models have the name the game gives them." if names
                        else "None read: the models are listed by their file names."))
    for row in game_setup(game, [root], notes):
        if row["ok"] is not True:
            out.append(row)
    return out


__all__ = ["ARCHIVE_TYPES", "OODLE_GAMES", "count_archives", "diagnose", "game_setup", "oodle_near", "step"]
