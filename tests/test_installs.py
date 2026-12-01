"""Finding where games are installed: Steam libraries and manifests, launcher entries, the stores' usual folders."""
from pathlib import Path

from darkstl import installs
from darkstl.installs import Sources, find, parse_vdf, steam_libraries


def _steam(root: Path, libs: list[Path]) -> None:
    (root / "steamapps").mkdir(parents=True)
    body = "".join(f'\t"{i}"\n\t{{\n\t\t"path"\t\t"{str(p).replace(chr(92), chr(92) * 2)}"\n\t\t"apps"\n\t\t{{\n\t\t}}\n\t}}\n'
                   for i, p in enumerate([root, *libs]))
    (root / "steamapps" / "libraryfolders.vdf").write_text(f'"libraryfolders"\n{{\n{body}}}\n')


def _app(lib: Path, appid: int, name: str, installdir: str) -> Path:
    apps = lib / "steamapps"
    (apps / "common" / installdir).mkdir(parents=True)
    (apps / f"appmanifest_{appid}.acf").write_text(
        f'"AppState"\n{{\n\t"appid"\t\t"{appid}"\n\t"name"\t\t"{name}"\n\t"installdir"\t\t"{installdir}"\n}}\n')
    return apps / "common" / installdir


def test_parse_vdf_nested_and_escaped():
    d = parse_vdf('"a"\n{\n "path" "D:\\\\Games\\\\Steam"\n "b" { "c" "1" }\n}\n')
    assert d == {"a": {"path": "D:\\Games\\Steam", "b": {"c": "1"}}}


def test_steam_libraries_and_apps(tmp_path):
    steam, lib2 = tmp_path / "Steam", tmp_path / "SteamLibrary"
    _steam(steam, [lib2, tmp_path / "gone"])
    (lib2 / "steamapps").mkdir(parents=True)
    assert steam_libraries(steam) == [steam, lib2]  # a library that's gone is left out
    er = _app(lib2, 1245620, "ELDEN RING", "ELDEN RING")
    ds3 = _app(steam, 374320, "DARK SOULS™ III", "DARK SOULS III")
    renamed = _app(steam, 22380, "Fallout: New Vegas", "FNV here")  # found by its app id, whatever the folder
    other = _app(steam, 999, "Some game", "Some game")
    found = find(None, Sources(steam=[steam]))
    got = {(f["game"], Path(f["path"])) for f in found}
    assert ("Elden Ring", er.resolve()) in got
    assert ("Dark Souls III", ds3.resolve()) in got
    assert ("Fallout: New Vegas", renamed.resolve()) in got
    assert not any(Path(f["path"]) == other.resolve() for f in found)
    assert all(f["store"] == "Steam" for f in found)
    assert len(found) == len(got)  # each folder once (manifest + folder name both match DS3)
    # the order follows the games asked for
    assert [f["game"] for f in find(["Elden Ring", "Dark Souls III"], Sources(steam=[steam]))] == ["Elden Ring", "Dark Souls III"]


def test_steam_name_match_for_profile_games(tmp_path):
    steam = tmp_path / "Steam"
    _steam(steam, [])
    p = _app(steam, 123456, "My Unreal Game", "MUG")
    assert [f["path"] for f in find(["My Unreal Game"], Sources(steam=[steam]))] == [str(p.resolve())]


def test_launcher_entries_and_drive_folders(tmp_path):
    sc2 = tmp_path / "Program Files (x86)" / "StarCraft II"
    sc2.mkdir(parents=True)
    gta = tmp_path / "Rockstar" / "GTAV"
    gta.mkdir(parents=True)
    cp = tmp_path / "GOG Games" / "Cyberpunk 2077"
    cp.mkdir(parents=True)
    xbox = tmp_path / "XboxGames" / "Fallout 4" / "Content"
    xbox.mkdir(parents=True)
    src = Sources(entries=[("Rockstar Games Launcher", "Grand Theft Auto V", str(gta)),
                           ("Epic Games", "Borderlands 3", str(tmp_path / "missing"))],  # not there: not suggested
                  drives=[tmp_path])
    found = {f["game"]: f for f in find(None, src)}
    assert found["StarCraft II"]["path"] == str(sc2.resolve()) and found["StarCraft II"]["store"] == "Battle.net"
    assert found["Grand Theft Auto V"]["store"] == "Rockstar Games Launcher"
    assert found["Cyberpunk 2077"]["store"] == "GOG"
    assert found["Fallout 4"]["store"] == "Xbox app"
    assert "Borderlands 3" not in found and "Bloodborne" not in found


def test_names_compare_without_punctuation(tmp_path):
    d = tmp_path / "x"
    d.mkdir()
    found = find(None, Sources(entries=[("GOG", "DARK SOULS: REMASTERED", str(d)), ("Ubisoft Connect", "Dark Souls III", str(d))]))
    assert [(f["game"], f["store"]) for f in found] == [("Dark Souls III", "Ubisoft Connect"), ("Dark Souls Remastered", "GOG")]


def test_every_known_game_is_listed():
    from darkstl.library import known_games

    missing = [g for g in known_games() if g not in installs.GAMES and g not in ("Bloodborne", "Other models")]
    assert missing == []


def test_app_command(tmp_path, monkeypatch):
    from darkstl.app.config import Config
    from darkstl.app.service import Service

    steam = tmp_path / "Steam"
    _steam(steam, [])
    er = _app(steam, 1245620, "ELDEN RING", "ELDEN RING")
    monkeypatch.setattr(installs, "this_computer", lambda: Sources(steam=[steam]))
    monkeypatch.setattr(installs, "_cache", None)
    monkeypatch.setenv("DARKSTL_HOME", str(tmp_path / "home"))
    svc = Service(Config.load(), tmp_path / "home" / "cache")
    r = svc.call("game_installs", {})
    assert r["installs"] == [{"game": "Elden Ring", "path": str(er.resolve()), "store": "Steam", "added": False}]
