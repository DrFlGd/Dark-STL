"""What the app says when something goes wrong, and what it offers to do about it: error kinds and their fixes,
the log and problem reports, folders that hold several games or none, the wrong game chosen, models read from
inside archives shown in their folder, and model files opened on their own (remembered, with their game)."""

import json
import logging
import zipfile
from pathlib import Path

import pytest

from darkstl.app import logs, report
from darkstl.app.config import Config
from darkstl.app.service import AppError, Service, error_info
from darkstl.errors import Damaged, Encrypted, FormatError, NeedsFile, NotSupportedYet, classify

from test_app import home, make_service, wait  # noqa: F401 - fixture
from test_pipeline import weapon_dir  # noqa: F401 - fixture


def test_error_kinds_say_what_to_do():
    assert classify(NeedsFile("x", "oodle")) == ("needs_file", "oodle")
    assert classify(Encrypted("x")) == ("encrypted", None)
    assert classify(Damaged("x")) == ("damaged", None)
    assert classify(NotSupportedYet("x")) == ("unsupported", None)
    # the many plain FormatErrors raised before the kinds existed: guessed from their words
    assert classify(FormatError("This file uses Oodle (Kraken) compression")) == ("needs_file", "oodle")
    assert classify(FormatError("pak.pak: none of the AES keys opens its index")) == ("needs_file", "aes_key")
    assert classify(FormatError("needs the game's type mappings: a .usmap file")) == ("needs_file", "usmap")
    assert classify(FormatError("the file is encrypted (a BLTE 'E' frame)")) == ("encrypted", None)
    assert classify(FormatError("a MAR vector is larger than its file")) == ("damaged", None)
    assert classify(FormatError("not a FLVER model")) == ("format", None)

    info = error_info(NeedsFile("needs Oodle", "oodle"))
    assert info["kind"] == "needs_file" and info["fix"]["action"] == "oodle" and info["error"] == "Needs Oodle."
    info = error_info(Damaged("cut short"))
    assert info["kind"] == "damaged" and "verify the game's files" in info["error"]
    assert error_info(AppError("Choose a folder first.")) == {"error": "Choose a folder first.", "kind": "app", "fix": None}
    missing = error_info(FileNotFoundError(2, "No such file", "C:/x.dcx"))
    assert missing["kind"] == "missing" and "C:/x.dcx" in missing["error"]


def test_an_error_in_dark_stl_itself_is_logged_with_a_ref(caplog):
    with caplog.at_level(logging.ERROR):
        info = error_info(KeyError("Mesh"))
    assert info["kind"] == "internal" and info["fix"]["action"] == "report"
    assert "KeyError" not in info["error"] and info["ref"] in info["error"]  # no Python names in the message...
    assert info["detail"] == "KeyError: 'Mesh'"  # ...but kept for the report
    assert any(info["ref"] in r.getMessage() and r.exc_info for r in caplog.records)


def test_a_failed_job_says_why_with_its_kind(home):  # noqa: F811
    s = make_service(home)
    job = s.jobs.start("Reading", lambda j: (_ for _ in ()).throw(NeedsFile("needs Oodle", "oodle")))
    job.finished.wait(5)
    j = s.call("job", {"id": job.id})
    assert j["state"] == "failed" and j["error"] == "Needs Oodle." and j["error_info"]["fix"]["action"] == "oodle"


def test_the_engine_sends_an_errors_kind_and_fix(home):  # noqa: F811
    from darkstl.app.engine import answer

    s = make_service(home)
    header, _ = answer(s, {"id": 1, "cmd": "nope"})
    assert header == {"id": 1, "error": "Unknown command 'nope'", "status": 400}  # words only
    s.cmd_boom = lambda args: (_ for _ in ()).throw(Encrypted("it's encrypted"))
    header, _ = answer(s, {"id": 2, "cmd": "boom"})
    assert header["kind"] == "encrypted" and header["status"] == 500 and header["error"] == "It's encrypted."


def test_the_log_and_a_problem_report(home, weapon_dir, tmp_path):  # noqa: F811
    s = make_service(home)
    wait(s, s.call("folder_add", {"path": str(weapon_dir)})["job"])
    logging.getLogger("darkstl.test").warning("a warning for the log")
    d = s.call("diagnostics", {})
    assert "Dark STL" in d["text"] and "Dark Souls III" in d["text"] and str(weapon_dir) in d["text"]
    s.config.export_dir = str(tmp_path / "out")
    r = s.call("report_save", {"about": "testing", "activity": [{"text": "Something failed", "level": "error"}]})
    with zipfile.ZipFile(r["path"]) as z:
        names = z.namelist()
        assert "diagnostics.txt" in names and "activity.json" in names and "settings.json" in names
        assert any(n.startswith("folders/") for n in names)
        assert "About: testing" in z.read("diagnostics.txt").decode()
        listing = z.read(next(n for n in names if n.startswith("folders/"))).decode()
        assert ".dcx" in listing and "parts/" in listing  # its layout, names and sizes only


def test_log_setup_writes_times_and_keeps_old_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(logs, "_folder", None)
    root = logging.getLogger()
    before = list(root.handlers)
    try:
        where = logs.setup(tmp_path / "cache")
        logging.getLogger("darkstl.x").info("hello from the test")
        for h in root.handlers:
            h.flush()
        text = (where / logs.FILE).read_text("utf-8")
        assert "hello from the test" in text and "Dark STL" in text
        assert text.split()[0].count("-") == 2  # a date first: 2026-12-01 12:00:00,000
        assert (where / logs.CRASH).is_file()
        assert any("hello from the test" in line for line in logs.tail())
    finally:
        for h in root.handlers[:]:
            if h not in before:
                root.removeHandler(h)
                h.close()
        import faulthandler
        faulthandler.disable()
        monkeypatch.setattr(logs, "_folder", None)


def _game(folder: Path, exe: str) -> Path:
    folder.mkdir(parents=True)
    (folder / exe).write_bytes(b"")
    return folder


def test_a_folder_of_several_games_is_added_as_each_game(home, tmp_path):  # noqa: F811
    lib = tmp_path / "SteamLibrary"
    _game(lib / "steamapps" / "common" / "DARK SOULS III" / "Game", "DarkSoulsIII.exe")
    _game(lib / "steamapps" / "common" / "Sekiro", "sekiro.exe")
    s = make_service(home)
    common = lib / "steamapps" / "common"
    c = s.call("folder_check", {"path": str(common)})
    assert sorted(b["game"] for b in c["below"]) == ["Dark Souls III", "Sekiro"] and c["game"] is None
    assert s.call("folder_check", {"path": str(lib)})["below"]  # a Steam library's own folder too
    r = wait(s, s.call("folder_add", {"path": str(common), "split": True})["job"])
    assert sorted(r["games"]) == ["Dark Souls III", "Sekiro"]
    assert sorted(f["game"] for f in s.config.game_folders) == ["Dark Souls III", "Sekiro"]


def test_one_game_inside_is_offered_and_one_games_own_folders_are_not_split(home, weapon_dir):  # noqa: F811
    s = make_service(home)
    outer = weapon_dir.parent  # DARK SOULS III, holding Game
    c = s.call("folder_check", {"path": str(outer)})
    assert c["game"] == "Dark Souls III" or [b["game"] for b in c["below"]] == ["Dark Souls III"]
    assert len(c["below"]) <= 1
    inner = s.call("folder_check", {"path": str(weapon_dir)})  # Game itself, with its parts folder
    assert inner["game"] == "Dark Souls III" and inner["below"] == []


def test_the_wrong_game_chosen_is_said(home, weapon_dir, tmp_path):  # noqa: F811
    s = make_service(home)
    c = s.call("folder_check", {"path": str(weapon_dir), "game": "Elden Ring"})
    assert c["mismatch"] == "This folder looks like Dark Souls III, not Elden Ring."
    junk = tmp_path / "Random stuff"
    junk.mkdir()
    (junk / "readme.txt").write_text("hi")
    c = s.call("folder_check", {"path": str(junk), "game": "Elden Ring"})
    assert "eldenring.exe" in c["mismatch"] and "Data0.bhd" in c["mismatch"]
    r = wait(s, s.call("folder_add", {"path": str(junk), "game": "Elden Ring"})["job"])
    assert r["count"] == 0 and r["notes"][0].startswith("No Elden Ring models were found in this folder. It holds one file")


def test_show_in_folder_of_a_model_inside_the_games_archives(home, weapon_dir):  # noqa: F811
    opened = []
    s = make_service(home)
    s.host.open_path = opened.append
    wait(s, s.call("folder_add", {"path": str(weapon_dir)})["job"])
    member = weapon_dir / "data0" / "chr" / "c1000.chrbnd.dcx"  # read from inside an archive: no such file
    r = s.call("open_path", {"path": str(member)})
    assert r["inside"] and opened == [str(weapon_dir)]
    with pytest.raises(AppError, match="isn't there any more"):
        s.call("open_path", {"path": str(weapon_dir.parent.parent / "elsewhere" / "x.dcx")})


def test_a_model_file_opened_on_its_own_is_remembered_with_its_game(home, weapon_dir):  # noqa: F811
    s = make_service(home)
    path = next(weapon_dir.rglob("*.partsbnd.dcx"))
    m = s.call("model_open", {"path": str(path)})
    assert m["entry"] is None and m["opened_game"] == "Dark Souls III"
    assert s.call("models_get", {"ids": [m["id"]]})["items"][0]["game"] == "Dark Souls III"
    again = Service(Config.load(), home / "cache")  # after a restart: still in Recent, still opens
    assert again.call("models_get", {"ids": [m["id"]]})["items"][0]["file"] == str(path)
    assert again.call("model_open", {"id": m["id"]})["id"] == m["id"]
    saved = json.loads((Path(again.config.path)).read_text())["opened"]
    assert saved == [{"path": str(path), "game": "Dark Souls III"}]
    # a file of a folder in the library opens as that library model
    wait(again, again.call("folder_add", {"path": str(weapon_dir)})["job"])
    lib = again.call("model_open", {"path": str(path)})
    assert lib["entry"] is not None and lib["entry"]["game"] == "Dark Souls III"


def test_the_app_started_with_a_model_file_opens_it_once(home, weapon_dir):  # noqa: F811
    s = make_service(home)
    path = str(next(weapon_dir.rglob("*.partsbnd.dcx")))
    s.start_file = path
    assert s.call("app_info", {})["start_file"] == path
    assert s.call("app_info", {})["start_file"] is None


def test_models_that_cant_be_read_can_be_found(home, weapon_dir):  # noqa: F811
    s = make_service(home)
    wait(s, s.call("folder_add", {"path": str(weapon_dir)})["job"])
    e = next(x for x in s.library.entries if not s.library.hides(x))
    s._note_problem(e, error="Weapon couldn't be read")
    found = s.call("models_query", {"game": "Dark Souls III", "broken": True})["items"]
    assert [m["id"] for m in found] == [e.id] and found[0]["stats"]["error"] == "Weapon couldn't be read"
    assert e.id not in [m["id"] for m in s.call("models_query", {"game": "Dark Souls III", "broken": False})["items"]]


def test_report_folder_listing_of_a_missing_folder(tmp_path):
    assert "not there" in report.folder_listing(tmp_path / "gone")


def test_a_folders_checks_say_why_it_found_nothing(home, tmp_path):  # noqa: F811
    s = make_service(home)
    junk = tmp_path / "Random stuff"
    junk.mkdir()
    (junk / "readme.txt").write_text("hi")
    wait(s, s.call("folder_add", {"path": str(junk), "game": "Elden Ring"})["job"])
    d = s.call("folder_diagnose", {"path": str(junk)})
    by = {x["label"]: x for x in d["steps"]}
    assert by["The folder is there"]["ok"] is True
    assert by["Recognised as Elden Ring"]["ok"] is False and "eldenring.exe" in by["Recognised as Elden Ring"]["detail"]
    assert by["Models found"]["ok"] is False
    assert by["The game's archives"]["ok"] is False and "Data0.bhd" in by["The game's archives"]["detail"]
    assert any(x["label"] == "Oodle library" and x["fix"]["action"] == "oodle" for x in d["steps"])


def test_a_packed_game_folder_says_its_models_are_in_its_archives(home, weapon_dir, tmp_path):  # noqa: F811
    s = make_service(home)
    wait(s, s.call("folder_add", {"path": str(weapon_dir)})["job"])
    (weapon_dir / "Data1.bhd").write_bytes(b"BHD5")
    (weapon_dir / "Data1.bdt").write_bytes(b"BDF4")
    steps = s.call("folder_diagnose", {"path": str(weapon_dir)})["steps"]
    labels = [x["label"] for x in steps]
    assert "Packed archives" in labels and "Models found" in labels
    assert next(x for x in steps if x["label"] == "The game's archives")["ok"] is True
    s.config.export_dir = str(tmp_path / "out")
    r = s.call("folder_report", {"path": str(weapon_dir)})
    with zipfile.ZipFile(r["path"]) as z:
        names = z.namelist()
        assert {"checks.txt", "archives.txt", "scan log.txt", "diagnostics.txt"} <= set(names)
        assert "Data1.bhd" in z.read("archives.txt").decode() and "42 48 44 35" in z.read("archives.txt").decode()
        assert "Packed archives" in z.read("checks.txt").decode()
    assert r["name"].startswith("Dark STL folder report")


def test_the_game_setup_card_lists_what_a_game_needs(home, tmp_path, monkeypatch):  # noqa: F811
    from darkstl import checks
    from darkstl.importers.fromsoft.formats import oodle

    monkeypatch.setattr(oodle, "located", lambda: None)
    s = make_service(home)
    er = tmp_path / "ELDEN RING" / "Game"
    er.mkdir(parents=True)
    (er / "eldenring.exe").write_bytes(b"")
    wait(s, s.call("folder_add", {"path": str(er), "game": "Elden Ring"})["job"])
    rows = {r["label"]: r for r in s.call("game_setup", {"game": "Elden Ring"})["rows"]}
    assert rows["Oodle library"]["ok"] is None and rows["Oodle library"]["fix"]["action"] == "oodle"
    assert "File lists" in rows and "AES key" not in rows
    (er / "oo2core_6_win64.dll").write_bytes(b"")
    rows = {r["label"]: r for r in s.call("game_setup", {"game": "Elden Ring"})["rows"]}
    assert rows["Oodle library"]["ok"] is True
    assert [r["label"] for r in checks.game_setup("Borderlands 3", [])][:2] == ["AES key", "Type mappings (.usmap)"]
    assert checks.game_setup("Dark Souls Remastered", []) == []
