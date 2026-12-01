"""Open one model › From a game, in Chromium (as test_page.py): the game's models listed and searched, one opened
with the banner that keeps it or adds the game."""

import os

import pytest

from test_page import app, browser, page  # noqa: F401 - fixtures
from test_pipeline import weapon_dir  # noqa: F401 - fixture

pytest.importorskip("playwright.sync_api")


def shot(page, name):
    if os.environ.get("DARKSTL_SCREENSHOTS"):
        page.screenshot(path=os.path.join(os.environ["DARKSTL_SCREENSHOTS"], f"{name}.png"))


def test_open_one_model_from_a_game(page, app, weapon_dir):  # noqa: F811
    page.click("#first-open-file")
    page.wait_for_selector("#from-game")
    page.select_option("#peek-game", "Dark Souls III")
    page.fill("#peek-path", str(weapon_dir))
    page.click("#peek-read")
    page.wait_for_selector("#peek-rows li[data-model]", timeout=30000)
    page.fill("#peek-q", "0300")
    page.wait_for_function("[...document.querySelectorAll('#peek-rows li[data-model]')].every((li) => li.textContent.includes('0300'))")
    page.click("#peek-rows li[data-model] >> nth=0")
    page.wait_for_selector("#peek-chosen")
    shot(page, "open-from-game")
    page.click("#open-file-dialog-ok")
    page.wait_for_selector("#peek-banner", timeout=30000)
    page.wait_for_function("document.querySelector('#mp-name').textContent.toLowerCase().includes('0300')")
    assert "isn't in your library" in page.inner_text("#peek-banner")
    shot(page, "peek-banner")
    page.click("#peek-add-game")
    page.wait_for_function("async () => (await window.__darkstl.platform.api('overview')).games.length === 1", timeout=30000)


def test_export_stl_from_a_cards_menu(page, app, weapon_dir, tmp_path):  # noqa: F811
    out = tmp_path / "exports"
    page.wait_for_selector("#first-add-folder")
    page.evaluate(f"() => window.__darkstl.platform.api('settings_set', {{ export_dir: {str(out)!r} }})")
    page.click("#first-add-folder")
    page.fill("#folder-path", str(weapon_dir))
    page.wait_for_selector("text=Recognised as Dark Souls III.")
    page.click("#add-folder-dialog-ok")
    page.click('#kind-tiles [data-sub="Weapons"]')
    first = page.locator(".results [data-model]").first
    first.click(button="right")
    page.click('[data-action="card-stl"]')
    page.wait_for_selector("text=/Exported .*\\.stl/", timeout=30000)
    assert list(out.glob("*.stl"))
    first.click()
    page.wait_for_selector("#summary-export-stl")


def test_a_folders_checks_and_the_game_setup_card(page, app, tmp_path):  # noqa: F811
    er = tmp_path / "ELDEN RING" / "Game"
    er.mkdir(parents=True)
    (er / "eldenring.exe").write_bytes(b"")
    page.click("#first-add-folder")
    page.fill("#folder-path", str(er))
    page.wait_for_selector("text=Recognised as Elden Ring.")
    page.click("#add-folder-dialog-ok")
    page.wait_for_selector("#folder-empty-dialog", timeout=20000)
    page.click("#folder-empty-dialog-cancel")  # keep it anyway: its page
    page.wait_for_selector("#game-setup")
    assert "Oodle library" in page.inner_text("#game-setup") and "File lists" in page.inner_text("#game-setup")
    page.click("#game-folders .folder-check")
    page.wait_for_selector("#folder-check-dialog #folder-checks li")
    shot(page, "folder-check")
    assert "Models found" in page.inner_text("#folder-checks")


def test_work_started_before_a_reload_is_shown_again_with_its_stop(page, app):  # noqa: F811
    import threading

    gate = threading.Event()

    def slow(job):
        while not gate.wait(0.05):
            job.report(0.5, "Half way")

    job = app.service.jobs.start("Slow work", slow, stoppable=True)
    try:
        page.reload()
        page.wait_for_selector("#status-job")
        assert "Slow work" in page.inner_text("#status-job")
        page.click("#status-stop")
        page.wait_for_function(f"async () => (await window.__darkstl.platform.api('job', {{ id: '{job.id}' }})).state !== 'running'")
    finally:
        gate.set()
