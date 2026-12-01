"""Check this game: a sample of each kind (or every model) opened in a stoppable job, what happened kept per game,
shown as a table, and saved in a report zip."""

import zipfile

from darkstl.app import gamecheck
from darkstl.app.config import Config
from darkstl.app.service import Service

from test_app import home, make_service, wait  # noqa: F401 - fixture
from test_pipeline import weapon_dir  # noqa: F401 - fixture


def test_checking_a_game_opens_its_models_and_keeps_what_happened(home, weapon_dir):  # noqa: F811
    s = make_service(home)
    wait(s, s.call("folder_add", {"path": str(weapon_dir)})["job"])
    entries = [e for e in s.library.entries if not s.library.hides(e) and e.config is None]
    broken = entries[0]
    broken.path.write_bytes(b"not a model")  # one that can't be read
    assert s.call("game_check_result", {"game": "Dark Souls III"})["result"] is None
    start = s.call("game_check", {"game": "Dark Souls III", "every": True})
    assert start["total"] == len(entries)
    done = wait(s, start["job"])
    assert done["done"] == len(entries) and not done["stopped"]
    assert done["failed"] == 1 and done["failures"][0]["id"] == broken.id and done["failures"][0]["error_kind"]
    assert sum(k["checked"] for k in done["summary"]["kinds"]) == len(entries)
    # what it found is on the game's Problems and the models' stats
    groups = {g["id"]: g for g in s.call("problems", {"game": "Dark Souls III"})["groups"]}
    assert groups["unreadable"]["count"] == 1
    ok = next(e for e in entries if e is not broken)
    assert (s.index.stats("Dark Souls III", ok.id) or {}).get("vertices")
    # kept after a restart, and saved as a report
    again = Service(Config.load(), home / "cache")
    kept = again.call("game_check_result", {"game": "Dark Souls III"})["result"]
    assert kept["done"] == len(entries) and kept["failed"] == 1
    report = again.call("game_check_report", {"game": "Dark Souls III"})
    with zipfile.ZipFile(report["path"]) as z:
        names = z.namelist()
        assert "game check.txt" in names and "game check.json" in names
        assert broken.path.name in z.read("game check.txt").decode()


def test_a_sample_takes_some_of_each_kind():
    class E:
        def __init__(self, kind, i):
            self.category, self.group, self.label, self.path = kind, "", f"{kind}{i}", f"/{kind}/{i}"

    rows = [E("Weapons", i) for i in range(30)] + [E("Armour", i) for i in range(3)]
    chosen = gamecheck.pick(rows, False, per_kind=5)
    assert sum(e.category == "Weapons" for e in chosen) == 5 and sum(e.category == "Armour" for e in chosen) == 3
    assert len(gamecheck.pick(rows, True)) == 33
    table = gamecheck.summarise([{"kind": "Weapons", "seconds": 6.0, "error": "x", "error_kind": "damaged"},
                                 {"kind": "Weapons", "seconds": 1.0}])
    assert table["kinds"][0]["failed"] == 1 and table["kinds"][0]["slow"] == 1 and table["errors"] == {"damaged": 1}
