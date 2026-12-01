"""Opening one model from a game without adding the game (Open one model › From a game): the game's list read
into a library of its own, searched, a model opened with the game behind it and remembered after a restart, the
game added afterwards from what was read, and a packed FromSoftware game's model unpacked on its own."""

import pytest

from darkstl.app.config import Config
from darkstl.app.service import AppError, Service
from darkstl.importers.fromsoft import unpack

from test_app import home, make_service, wait  # noqa: F401 - fixture
from test_pipeline import weapon_dir  # noqa: F401 - fixture
from test_unpack import keypair, packed_ds3  # noqa: F401 - fixtures


def test_a_model_opens_from_a_game_that_isnt_in_the_library(home, weapon_dir):  # noqa: F811
    s = make_service(home)
    start = s.call("peek_start", {"path": str(weapon_dir), "game": "Dark Souls III"})
    assert start["job"] and start["game"] == "Dark Souls III"
    done = wait(s, start["job"])
    assert done["count"] > 0
    found = s.call("peek_search", {"peek": start["peek"], "q": "0300"})
    assert found["items"] and all("0300" in (m["stem"] + m["label"]) for m in found["items"])
    assert any(c["name"] == "Weapons" for c in found["categories"])
    weapons = s.call("peek_search", {"peek": start["peek"], "category": "Weapons"})
    assert weapons["items"] and all(m["category"] == "Weapons" for m in weapons["items"])
    none = s.call("peek_search", {"peek": start["peek"], "q": "Weapn 0300"})
    assert none["total"] == 0 and "closest" in none
    model = found["items"][0]
    opened = s.call("model_open", {"id": model["id"]})
    assert opened["entry"]["game"] == "Dark Souls III" and opened["peek"]["game"] == "Dark Souls III"
    assert s.call("overview", {})["games"] == []  # nothing joined the library
    assert s.call("thumb", {"id": model["id"]})  # its preview draws
    # the second time the list is there at once
    assert s.call("peek_start", {"path": str(weapon_dir), "game": "Dark Souls III"})["job"] is None
    # after a restart it's still in Recent and opens with the game behind it
    again = Service(Config.load(), home / "cache")
    got = again.call("models_get", {"ids": [model["id"]]})["items"]
    assert got and got[0]["game"] == "Dark Souls III"
    assert again.call("model_open", {"id": model["id"]})["entry"]["id"] == model["id"]
    # Add the game: from what was read, the same models
    added = wait(again, again.call("peek_add", {"id": model["id"]})["job"])
    assert added["count"] == done["count"]
    assert again.call("model_open", {"id": model["id"]})["peek"] is None  # a library model now


def test_a_game_in_the_library_is_searched_there(home, weapon_dir):  # noqa: F811
    s = make_service(home)
    wait(s, s.call("folder_add", {"path": str(weapon_dir)})["job"])
    start = s.call("peek_start", {"path": str(weapon_dir)})
    assert start["library"] and start["peek"] == "lib:Dark Souls III" and start["job"] is None
    assert s.call("peek_search", {"peek": start["peek"], "q": "0300"})["items"]


def test_a_folder_no_game_is_recognised_in_says_so(home, tmp_path):  # noqa: F811
    s = make_service(home)
    junk = tmp_path / "junk"
    junk.mkdir()
    with pytest.raises(AppError, match="doesn't recognise"):
        s.call("peek_start", {"path": str(junk)})
    with pytest.raises(AppError, match="There is no folder"):
        s.call("peek_start", {"path": str(tmp_path / "gone")})


def test_a_packed_game_unpacks_only_the_model_opened(packed_ds3, tmp_path, monkeypatch):  # noqa: F811
    game, lists = packed_ds3
    monkeypatch.setattr("darkstl.app.service.filelists_dir", lambda: lists)
    s = Service(Config(library_dir=str(tmp_path / "library")), tmp_path / "cache")
    start = s.call("peek_start", {"path": str(game.parent), "game": "Dark Souls III"})
    done = wait(s, start["job"])
    assert done["count"] >= 4
    rows = s.call("peek_search", {"peek": start["peek"], "q": "c1100"})["items"]
    assert rows and rows[0]["packed_game"]
    single = tmp_path / "cache" / "single" / "Dark Souls III"
    assert not (single / "chr" / "c1100.chrbnd.dcx").exists()
    opened = s.call("model_open", {"id": rows[0]["id"]})
    assert opened["peek"]["packed"] and opened["parts"]
    assert (single / "chr" / "c1100.chrbnd.dcx").is_file() and (single / "chr" / "c1100.texbnd.dcx").is_file()
    assert not (single / "parts").exists()  # nothing else was unpacked
    assert s.call("overview", {})["games"] == []


def test_companions_are_the_files_of_the_same_model():
    class F:
        def __init__(self, path):
            self.path = path

    class P:
        files = [F(p) for p in ("/chr/c2010.chrbnd.dcx", "/chr/c2010.texbnd.dcx", "/chr/c2010_h.texbnd.dcx",
                                "/chr/c2010.anibnd.dcx", "/chr/c2011.chrbnd.dcx", "/parts/wp_a_0300.partsbnd.dcx",
                                "/parts/wp_a_0300_l.partsbnd.dcx", "/parts/common_body.tpf.dcx")]

    from darkstl.app.peek import companions

    assert sorted(companions(P, "/chr/c2010.chrbnd.dcx")) == ["/chr/c2010.anibnd.dcx", "/chr/c2010.chrbnd.dcx",
                                                              "/chr/c2010.texbnd.dcx", "/chr/c2010_h.texbnd.dcx"]
    assert sorted(companions(P, "/parts/wp_a_0300.partsbnd.dcx")) == [
        "/parts/common_body.tpf.dcx", "/parts/wp_a_0300.partsbnd.dcx", "/parts/wp_a_0300_l.partsbnd.dcx"]
    assert unpack.run_files  # (used to write them)


def test_recent_lists_a_model_of_an_archive_read_from_a_game(home, weapon_dir, monkeypatch):  # noqa: F811
    """A model inside a game's archives (no file of its own) opened from a game is still in Recent after a restart."""
    s = make_service(home)
    start = s.call("peek_start", {"path": str(weapon_dir), "game": "Dark Souls III"})
    wait(s, start["job"])
    model = s.call("peek_search", {"peek": start["peek"], "q": "0300"})["items"][0]
    s.call("model_open", {"id": model["id"]})
    again = Service(Config.load(), home / "cache")
    monkeypatch.setattr(type(again.opened[model["id"]]), "is_file", lambda self: False)  # as an archive member
    got = again.call("models_get", {"ids": [model["id"]]})["items"]
    assert got and got[0]["id"] == model["id"] and got[0]["category"] == "Weapons"
