"""The daily look for a newer release: asked at most once a day, kept, and quiet when offline."""

from darkstl.app import update
from darkstl.app.config import Config
from darkstl.app.service import Service

from test_app import home  # noqa: F401 - fixture


def test_a_newer_release_is_found_once_a_day(tmp_path):
    kept = tmp_path / "update.json"
    asked = []

    def fetch():
        asked.append(1)
        return {"tag": "v0.62.0", "url": "https://github.com/DrFlGd/Dark-STL/releases/tag/v0.62.0", "name": "", "published": ""}

    r = update.check(kept, "0.61.0", fetch=fetch, now=1000.0)
    assert r["newer"] and r["latest"] == "0.62.0" and r["url"].endswith("v0.62.0")
    assert update.check(kept, "0.61.0", fetch=fetch, now=2000.0)["newer"] and len(asked) == 1  # kept for the day
    update.check(kept, "0.61.0", fetch=fetch, now=1000.0 + update.EVERY)
    assert len(asked) == 2
    assert not update.check(kept, "0.62.0", fetch=fetch, now=3000.0 + update.EVERY)["newer"]
    assert update.version_tuple("v0.10.0") > update.version_tuple("0.9.9")


def test_offline_says_nothing_and_it_can_be_turned_off(home, tmp_path):  # noqa: F811
    def fail():
        raise OSError("no network")

    r = update.check(tmp_path / "u.json", "0.61.0", fetch=fail)
    assert not r["newer"] and r["error"]
    s = Service(Config.load(), home / "cache")
    assert not s.call("update_check", {})["newer"]
    s.call("settings_set", {"check_updates": False})
    assert s.call("update_check", {})["off"]
    assert Config.load().check_updates is False
