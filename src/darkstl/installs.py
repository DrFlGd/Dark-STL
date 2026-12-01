"""Where the games Dark STL reads are installed on this computer, so adding a game's folder needn't start with
a hunt for it.

Looks where each store keeps its games: Steam (its own folder from the registry, every library in
``libraryfolders.vdf``, then each game's ``appmanifest_<id>.acf``), the Epic Games launcher (its ``.item``
manifests), GOG Galaxy and every other installer that registers an uninstall entry (Battle.net, Rockstar,
Ubisoft, EA), then the stores' usual folders on each drive (``Program Files (x86)\\StarCraft II``,
``XboxGames\\<game>\\Content``, ``GOG Games``...). Only folders that exist are suggested. Games that only exist
as extracted console files (Bloodborne) have none.

Nothing here is required: every source that can't be read (no registry off Windows, a missing launcher,
a malformed manifest) is skipped.
"""
from __future__ import annotations

import json
import os
import re
import string
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class GameInstall:
    """Where one game's install can be found: its Steam app ids, the names stores list it under, and the
    folder names it is installed in."""
    steam: tuple[int, ...] = ()
    names: tuple[str, ...] = ()  # names launchers and uninstall entries use (compared without case or punctuation)
    folders: tuple[str, ...] = ()  # folder names in steamapps/common, Epic Games, GOG Games, XboxGames...
    paths: tuple[str, ...] = ()  # fixed folders relative to a drive's root (e.g. Program Files (x86)/StarCraft II)


_PF = ("Program Files", "Program Files (x86)")


def _under(prefixes: Iterable[str], *names: str) -> tuple[str, ...]:
    return tuple(f"{p}/{n}" for p in prefixes for n in names)


GAMES: dict[str, GameInstall] = {
    "Elden Ring": GameInstall((1245620,), ("ELDEN RING",), ("ELDEN RING",)),
    "Sekiro": GameInstall((814380,), ("Sekiro: Shadows Die Twice", "Sekiro"), ("Sekiro",)),
    "Dark Souls III": GameInstall((374320,), ("DARK SOULS III",), ("DARK SOULS III",)),
    "Dark Souls II": GameInstall((335300, 236430), ("DARK SOULS II: Scholar of the First Sin", "Dark Souls II"),
                                 ("Dark Souls II Scholar of the First Sin", "Dark Souls II")),
    "Dark Souls Remastered": GameInstall((570940,), ("DARK SOULS: REMASTERED", "Dark Souls Remastered"),
                                         ("DARK SOULS REMASTERED",)),
    "Dark Souls": GameInstall((211420,), ("Dark Souls: Prepare to Die Edition",), ("Dark Souls Prepare to Die Edition",)),
    "Cyberpunk 2077": GameInstall((1091500,), ("Cyberpunk 2077",), ("Cyberpunk 2077", "Cyberpunk2077")),
    "DOOM Eternal": GameInstall((782330,), ("DOOM Eternal",), ("DOOMEternal", "DOOM Eternal")),
    "DOOM: The Dark Ages": GameInstall((3017860,), ("DOOM: The Dark Ages",), ("DOOMTheDarkAges", "DOOM The Dark Ages")),
    "StarCraft II": GameInstall((), ("StarCraft II",), ("StarCraft II",), _under(_PF, "StarCraft II")),
    "Fallout 3": GameInstall((22370, 22300), ("Fallout 3", "Fallout 3: Game of the Year Edition", "Fallout 3 GOTY"),
                             ("Fallout 3 goty", "Fallout 3", "Fallout 3 GOTY")),
    "Fallout 4": GameInstall((377160,), ("Fallout 4",), ("Fallout 4",)),
    "Fallout: New Vegas": GameInstall((22380,), ("Fallout: New Vegas", "Fallout New Vegas"), ("Fallout New Vegas",)),
    "Skyrim": GameInstall((72850,), ("The Elder Scrolls V: Skyrim", "Skyrim"), ("Skyrim",)),
    "Skyrim Special Edition": GameInstall((489830,), ("The Elder Scrolls V: Skyrim Special Edition",
                                                      "Skyrim Special Edition", "The Elder Scrolls V: Skyrim Anniversary Edition"),
                                          ("Skyrim Special Edition", "Skyrim Anniversary Edition")),
    "Resident Evil 2": GameInstall((883710,), ("RESIDENT EVIL 2 / BIOHAZARD RE:2", "Resident Evil 2"),
                                   ("RESIDENT EVIL 2  BIOHAZARD RE2",)),
    "Resident Evil 3": GameInstall((952060,), ("RESIDENT EVIL 3", "Resident Evil 3"), ("RE3",)),
    "Resident Evil 4": GameInstall((2050650,), ("Resident Evil 4",), ("RESIDENT EVIL 4  BIOHAZARD RE4",)),
    "Resident Evil 7": GameInstall((418370,), ("RESIDENT EVIL 7 biohazard / BIOHAZARD 7 resident evil", "Resident Evil 7 Biohazard"),
                                   ("RESIDENT EVIL 7 biohazard",)),
    "Resident Evil Village": GameInstall((1196590,), ("Resident Evil Village",), ("Resident Evil Village BIOHAZARD VILLAGE",)),
    "Devil May Cry 5": GameInstall((601150,), ("Devil May Cry 5",), ("Devil May Cry 5",)),
    "Grand Theft Auto III": GameInstall((12100,), ("Grand Theft Auto III",), ("Grand Theft Auto 3", "Grand Theft Auto III"),
                                        _under(("Program Files/Rockstar Games", "Program Files (x86)/Rockstar Games"),
                                               "Grand Theft Auto III", "GTAIII")),
    "Grand Theft Auto: Vice City": GameInstall((12110,), ("Grand Theft Auto: Vice City",), ("Grand Theft Auto Vice City",),
                                               _under(("Program Files/Rockstar Games", "Program Files (x86)/Rockstar Games"),
                                                      "Grand Theft Auto Vice City", "Vice City")),
    "Grand Theft Auto: San Andreas": GameInstall((12120,), ("Grand Theft Auto: San Andreas",), ("Grand Theft Auto San Andreas",),
                                                 _under(("Program Files/Rockstar Games", "Program Files (x86)/Rockstar Games"),
                                                        "GTA San Andreas", "Grand Theft Auto San Andreas")),
    "Grand Theft Auto IV": GameInstall((12210,), ("Grand Theft Auto IV", "Grand Theft Auto IV: The Complete Edition"),
                                       ("Grand Theft Auto IV",),
                                       _under(("Program Files/Rockstar Games", "Program Files (x86)/Rockstar Games"),
                                              "Grand Theft Auto IV")),
    "Grand Theft Auto V": GameInstall((271590, 3240220), ("Grand Theft Auto V", "Grand Theft Auto V Legacy",
                                                          "Grand Theft Auto V Enhanced"),
                                      ("Grand Theft Auto V", "Grand Theft Auto V Enhanced", "GTAV"),
                                      _under(("Program Files/Rockstar Games",), "Grand Theft Auto V",
                                             "Grand Theft Auto V Enhanced")),
    "Returnal": GameInstall((1649240,), ("Returnal",), ("Returnal",)),
    "Borderlands": GameInstall((729040, 8980), ("Borderlands Game of the Year Enhanced", "Borderlands Game of the Year",
                                                "Borderlands"), ("BorderlandsGOTYEnhanced", "Borderlands")),
    "Borderlands 2": GameInstall((49520,), ("Borderlands 2",), ("Borderlands 2",)),
    "Borderlands: The Pre-Sequel": GameInstall((261640,), ("Borderlands: The Pre-Sequel",),
                                               ("BorderlandsPreSequel", "Borderlands The Pre-Sequel")),
    "Borderlands 3": GameInstall((397540,), ("Borderlands 3",), ("Borderlands 3",)),
    "Tiny Tina's Wonderlands": GameInstall((1286680,), ("Tiny Tina's Wonderlands",), ("Tiny Tina's Wonderlands", "TinyTinasWonderlands")),
    "Borderlands 4": GameInstall((1285190,), ("Borderlands 4",), ("Borderlands 4", "Borderlands4")),
}


def _key(name: str) -> str:
    """A name compared without case, punctuation or spaces ("DARK SOULS III" == "Dark Souls III")."""
    return re.sub(r"[^0-9a-z]+", "", name.lower())


# ---- Steam -------------------------------------------------------------------------------------------------

_VDF_TOKEN = re.compile(r'"((?:[^"\\]|\\.)*)"|([{}])')


def parse_vdf(text: str) -> dict:
    """Valve's KeyValues text (``libraryfolders.vdf``, ``appmanifest_*.acf``) as nested dicts."""
    root: dict = {}
    stack = [root]
    key: str | None = None
    for m in _VDF_TOKEN.finditer(text):
        s, brace = m.group(1), m.group(2)
        if brace == "{":
            child: dict = {}
            if key is not None:
                stack[-1][key] = child
            stack.append(child)
            key = None
        elif brace == "}":
            if len(stack) > 1:
                stack.pop()
            key = None
        elif key is None:
            key = s.replace("\\\\", "\\")
        else:
            stack[-1][key] = s.replace("\\\\", "\\")
            key = None
    return root


def steam_libraries(steam_root: Path) -> list[Path]:
    """Every Steam library folder (each has a ``steamapps``): the Steam folder itself, then the ones in
    ``libraryfolders.vdf``."""
    found = [steam_root]
    for name in ("steamapps/libraryfolders.vdf", "config/libraryfolders.vdf"):
        try:
            data = parse_vdf((steam_root / name).read_text("utf-8", "replace"))
        except OSError:
            continue
        folders = data.get("libraryfolders") or data.get("LibraryFolders") or {}
        for k, v in folders.items():
            path = v.get("path") if isinstance(v, dict) else v if k.isdigit() else None
            if path:
                found.append(Path(path))
    out: list[Path] = []
    seen: set[str] = set()
    for p in found:
        k = os.path.normcase(os.path.normpath(str(p)))
        if k not in seen and (p / "steamapps").is_dir():
            seen.add(k)
            out.append(p)
    return out


def steam_apps(library: Path) -> list[tuple[int, str, Path]]:
    """(app id, name, install folder) of each game installed in a Steam library."""
    apps = library / "steamapps"
    out = []
    try:
        manifests = sorted(apps.glob("appmanifest_*.acf"))
    except OSError:
        return out
    for acf in manifests:
        try:
            state = parse_vdf(acf.read_text("utf-8", "replace")).get("AppState") or {}
            appid = int(state.get("appid") or acf.stem.split("_", 1)[1])
        except (OSError, ValueError):
            continue
        installdir = state.get("installdir")
        if installdir:
            out.append((appid, state.get("name") or "", apps / "common" / installdir))
    return out


# ---- What's on this computer --------------------------------------------------------------------------------

@dataclass
class Sources:
    """Where to look. Tests fill these in; :func:`this_computer` reads them from Windows (or the home folder)."""
    steam: list[Path] = field(default_factory=list)  # Steam's own folders
    entries: list[tuple[str, str, str]] = field(default_factory=list)  # (store, display name, install folder)
    drives: list[Path] = field(default_factory=list)  # roots to look for the stores' usual folders under


def _registry(read: Callable) -> None:
    if sys.platform != "win32":
        return
    try:
        import winreg  # noqa: F401
    except ImportError:
        return
    read()


def _reg_value(hive, path: str, name: str) -> str | None:
    import winreg

    for view in (winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY):
        try:
            with winreg.OpenKey(hive, path, 0, winreg.KEY_READ | view) as k:
                v, _ = winreg.QueryValueEx(k, name)
                if v:
                    return str(v)
        except OSError:
            continue
    return None


def _reg_subkeys(hive, path: str) -> list[dict]:
    """Each subkey's string values, from both registry views."""
    import winreg

    out = []
    for view in (winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY):
        try:
            root = winreg.OpenKey(hive, path, 0, winreg.KEY_READ | view)
        except OSError:
            continue
        with root:
            i = 0
            while True:
                try:
                    name = winreg.EnumKey(root, i)
                except OSError:
                    break
                i += 1
                try:
                    with winreg.OpenKey(root, name) as sub:
                        vals, j = {}, 0
                        while True:
                            try:
                                n, v, _t = winreg.EnumValue(sub, j)
                            except OSError:
                                break
                            j += 1
                            if isinstance(v, str):
                                vals[n] = v
                        out.append(vals)
                except OSError:
                    continue
    return out


def this_computer() -> Sources:
    src = Sources()
    steam: list[Path] = []
    entries: list[tuple[str, str, str]] = []

    def read() -> None:
        import winreg

        for hive, path, name in ((winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam", "SteamPath"),
                                 (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Valve\Steam", "InstallPath")):
            v = _reg_value(hive, path, name)
            if v:
                steam.append(Path(v))
        for vals in _reg_subkeys(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\GOG.com\Games"):
            if vals.get("gameName") and vals.get("path"):
                entries.append(("GOG", vals["gameName"], vals["path"]))
        for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
            for vals in _reg_subkeys(hive, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"):
                name, where = vals.get("DisplayName"), vals.get("InstallLocation")
                if name and where:
                    entries.append((_store(vals), name, where.strip().strip('"')))
        for name in ("Grand Theft Auto V", "Grand Theft Auto V Enhanced", "Grand Theft Auto IV"):
            v = _reg_value(winreg.HKEY_LOCAL_MACHINE, rf"SOFTWARE\Rockstar Games\{name}", "InstallFolder")
            if v:
                entries.append(("Rockstar Games Launcher", name, v))

    _registry(read)
    if sys.platform == "win32":
        program_data = Path(os.environ.get("PROGRAMDATA") or r"C:\ProgramData")
        entries += epic_entries(program_data / "Epic" / "EpicGamesLauncher" / "Data" / "Manifests")
        for pf in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles")):
            if pf:
                steam.append(Path(pf) / "Steam")
        src.drives = _fixed_drives()
    else:
        home = Path.home()
        steam += [home / ".steam" / "steam", home / ".local" / "share" / "Steam",
                  home / ".var" / "app" / "com.valvesoftware.Steam" / ".local" / "share" / "Steam",
                  home / "Library" / "Application Support" / "Steam"]
    src.steam = steam
    src.entries = entries
    return src


def _fixed_drives() -> list[Path]:
    """This computer's local drives (not network, CD or removable ones, which can be slow to answer)."""
    try:
        import ctypes

        kernel = ctypes.windll.kernel32
        mask = kernel.GetLogicalDrives()
        return [Path(f"{d}:\\") for i, d in enumerate(string.ascii_uppercase)
                if mask >> i & 1 and kernel.GetDriveTypeW(f"{d}:\\") == 3]  # DRIVE_FIXED
    except (AttributeError, OSError):
        return [Path("C:\\")]


def _store(vals: dict) -> str:
    text = " ".join(vals.get(k, "") for k in ("Publisher", "UninstallString", "InstallLocation")).lower()
    for needle, store in (("battle.net", "Battle.net"), ("blizzard", "Battle.net"), ("steam", "Steam"),
                          ("epic games", "Epic Games"), ("gog", "GOG"), ("ubisoft", "Ubisoft Connect"),
                          ("rockstar", "Rockstar Games Launcher"), ("electronic arts", "EA app")):
        if needle in text:
            return store
    return "Installed program"


def epic_entries(manifests: Path) -> list[tuple[str, str, str]]:
    out = []
    try:
        items = sorted(manifests.glob("*.item"))
    except OSError:
        return out
    for item in items:
        try:
            data = json.loads(item.read_text("utf-8", "replace"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and data.get("DisplayName") and data.get("InstallLocation"):
            out.append(("Epic Games", str(data["DisplayName"]), str(data["InstallLocation"])))
    return out


# ---- Matching ------------------------------------------------------------------------------------------------

_STORE_FOLDERS = ("Epic Games", "Program Files/Epic Games", "GOG Games", "Program Files (x86)/GOG Galaxy/Games",
                  "Games", "SteamLibrary/steamapps/common", "Steam/steamapps/common",
                  "Program Files (x86)/Steam/steamapps/common", "Program Files/Steam/steamapps/common")


def find(games: Iterable[str] | None = None, sources: Sources | None = None) -> list[dict]:
    """Where each game is installed: ``[{"game", "path", "store"}]``, the games in the order given (every one
    Dark STL reads when none are), each folder once. Only folders that exist."""
    src = sources if sources is not None else this_computer()
    wanted = list(games) if games is not None else list(GAMES)
    want_keys = {g: {_key(g)} | {_key(n) for n in GAMES.get(g, GameInstall()).names} for g in wanted}
    by_id = {i: g for g in wanted for i in GAMES.get(g, GameInstall()).steam}
    found: dict[str, list[tuple[str, Path]]] = {g: [] for g in wanted}

    def add(game: str, store: str, path: Path) -> None:
        if path.is_dir():
            found[game].append((store, path))

    for steam_root in src.steam:
        try:
            libraries = steam_libraries(steam_root)
        except OSError:
            continue
        for lib in libraries:
            for appid, name, path in steam_apps(lib):
                game = by_id.get(appid) or next((g for g, ks in want_keys.items() if _key(name) in ks), None)
                if game:
                    add(game, "Steam", path)
            common = lib / "steamapps" / "common"
            for g in wanted:
                for folder in GAMES.get(g, GameInstall()).folders or (g,):
                    add(g, "Steam", common / folder)
    for store, name, where in src.entries:
        k = _key(name)
        game = next((g for g, ks in want_keys.items() if k in ks), None)
        if game:
            add(game, store, Path(where))
    for drive in src.drives:
        for g in wanted:
            spec = GAMES.get(g, GameInstall())
            for rel in spec.paths:
                add(g, "Battle.net" if "StarCraft" in rel else "Rockstar Games Launcher" if "Rockstar" in rel else "", drive / rel)
            for folder in spec.folders or (g,):
                for parent in _STORE_FOLDERS:
                    add(g, _store_of(parent), drive / parent / folder)
                add(g, "Xbox app", drive / "XboxGames" / folder / "Content")

    out = []
    for g in wanted:
        seen: set[str] = set()
        for store, path in found[g]:
            try:
                real = path.resolve()
            except OSError:
                real = path
            k = os.path.normcase(str(real))
            if k in seen:
                continue
            seen.add(k)
            out.append({"game": g, "path": str(real), "store": store or "Installed"})
    return out


def _store_of(parent: str) -> str:
    p = parent.lower()
    return "Epic Games" if "epic" in p else "GOG" if "gog" in p else "Steam" if "steam" in p else ""


_cache: tuple[float, tuple, list[dict]] | None = None


def find_cached(games: Iterable[str], max_age: float = 30.0) -> list[dict]:
    """:func:`find`, remembered for a little while (the add-folder dialog asks each time it opens)."""
    global _cache
    key = tuple(games)
    now = time.monotonic()
    if _cache is not None and _cache[1] == key and now - _cache[0] < max_age:
        return _cache[2]
    result = find(key)
    _cache = (now, key, result)
    return result


# What a game's install folder holds, as the add-folder dialog says it when a folder doesn't look like the game
# chosen ("Dark STL expected ..."). Words for people, not a check.
EXPECTED: dict[str, str] = {
    "Elden Ring": "the Game folder, with eldenring.exe and Data0.bhd",
    "Sekiro": "sekiro.exe and Data1.bhd",
    "Dark Souls III": "the Game folder, with DarkSoulsIII.exe and Data1.bhd",
    "Dark Souls II": "the Game folder, with DarkSoulsII.exe and GameDataEbl.bhd",
    "Dark Souls Remastered": "DarkSoulsRemastered.exe and its chr, obj and parts folders",
    "Dark Souls": "DARKSOULS.exe and dvdbnd0.bhd5 (or the folders UDSFM unpacked)",
    "Cyberpunk 2077": "the bin and archive folders (archive\\pc\\content)",
    "DOOM Eternal": "DOOMEternalx64vk.exe and the base folder",
    "DOOM: The Dark Ages": "DOOMTheDarkAges.exe and the base folder",
    "StarCraft II": ".build.info and the SC2Data folder",
    "Fallout 3": "Fallout3.exe and the Data folder with its .bsa archives",
    "Fallout: New Vegas": "FalloutNV.exe and the Data folder with its .bsa archives",
    "Fallout 4": "Fallout4.exe and the Data folder with its .ba2 archives",
    "Skyrim": "TESV.exe and the Data folder with its .bsa archives",
    "Skyrim Special Edition": "SkyrimSE.exe and the Data folder with its .bsa archives",
    "Resident Evil 2": "re2.exe and re_chunk_000.pak",
    "Resident Evil 3": "re3.exe and re_chunk_000.pak",
    "Resident Evil 4": "re4.exe and re_chunk_000.pak",
    "Resident Evil 7": "re7.exe and re_chunk_000.pak",
    "Resident Evil Village": "re8.exe and re_chunk_000.pak",
    "Devil May Cry 5": "DevilMayCry5.exe and re_chunk_000.pak",
    "Grand Theft Auto III": "gta3.exe and the models folder (gta3.img)",
    "Grand Theft Auto: Vice City": "gta-vc.exe and the models folder (gta3.img)",
    "Grand Theft Auto: San Andreas": "gta_sa.exe and the models folder (gta3.img)",
    "Grand Theft Auto IV": "GTAIV.exe and the pc folder",
    "Grand Theft Auto V": "GTA5.exe (or GTA5_Enhanced.exe) and its .rpf archives",
    "Returnal": "the Returnal folder, with Content\\Paks inside",
    "Borderlands": "the Binaries and WillowGame folders",
    "Borderlands 2": "the Binaries and WillowGame folders",
    "Borderlands: The Pre-Sequel": "the Binaries and WillowGame folders",
    "Borderlands 3": "the OakGame folder, with Content\\Paks inside",
    "Tiny Tina's Wonderlands": "the Wonderlands folder, with Content\\Paks inside",
    "Borderlands 4": "the OakGame folder, with Content\\Paks inside",
}

# folder names that hold many games' folders: a library of games, not one game
LIBRARIES = {"common", "steamapps", "steamlibrary", "games", "epic games", "gog games", "xboxgames", "rockstar games",
             "program files", "program files (x86)"}


def games_below(folder: Path, detect: Callable[[Path], str | None], skip: Iterable[Path] = (),
                limit: int = 300) -> list[dict]:
    """The games' folders inside ``folder`` (one or two levels down: a Steam library's steamapps\\common, a
    Games folder), as ``[{"path", "game"}]``, for a folder chosen that holds several games. ``detect``
    names a folder's game; folders in ``skip`` (already in the library) are left out."""
    folder = Path(folder)
    skip = {Path(p) for p in skip}
    try:
        children = sorted((p for p in folder.iterdir() if p.is_dir()), key=lambda p: p.name.lower())
    except OSError:
        return []
    look: list[Path] = []
    for c in children:
        if c.name.lower() == "steamapps" and (c / "common").is_dir():
            try:
                look += sorted((p for p in (c / "common").iterdir() if p.is_dir()), key=lambda p: p.name.lower())
            except OSError:
                pass
        elif c.name.lower() in LIBRARIES:
            try:
                look += sorted((p for p in c.iterdir() if p.is_dir()), key=lambda p: p.name.lower())
            except OSError:
                pass
        else:
            look.append(c)
    out = []
    for p in look[:limit]:
        if p in skip:
            continue
        try:
            game = detect(p)
        except Exception:  # noqa: BLE001 - a folder that can't be read is no game
            game = None
        if game:
            out.append({"path": str(p), "game": game})
    return out
