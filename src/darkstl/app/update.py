"""Is there a newer Dark STL? Asked of GitHub's releases at most once a day (Settings › General can turn it off).

Only the public release list is read (``api.github.com/repos/DrFlGd/Dark-STL/releases/latest``): nothing about the
user or their library is sent, and the request names only the app and its version. What it said is kept in the
settings folder (``update.json``), so a day's starts ask once, and an offline start says nothing.
"""

from __future__ import annotations

import json
import logging
import re
import time
import urllib.request
from pathlib import Path
from typing import Callable

from .. import __version__

log = logging.getLogger(__name__)

LATEST = "https://api.github.com/repos/DrFlGd/Dark-STL/releases/latest"
RELEASES = "https://github.com/DrFlGd/Dark-STL/releases"
EVERY = 24 * 3600  # seconds between looks
TIMEOUT = 6


def version_tuple(text: str) -> tuple[int, ...]:
    """``v0.61.0`` (or ``0.61.0-beta``) as (0, 61, 0); () when it isn't a version."""
    m = re.match(r"v?(\d+(?:\.\d+)*)", str(text or "").strip())
    return tuple(int(p) for p in m.group(1).split(".")) if m else ()


def fetch_latest(url: str = LATEST) -> dict:
    """The latest release as GitHub gives it: {"tag", "url", "name", "published"}."""
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json",
                                               "User-Agent": f"Dark-STL/{__version__}"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:  # noqa: S310 - a fixed https URL
        data = json.loads(r.read().decode("utf-8"))
    return {"tag": str(data.get("tag_name") or ""), "url": str(data.get("html_url") or RELEASES),
            "name": str(data.get("name") or ""), "published": str(data.get("published_at") or "")}


def check(kept: Path, current: str = __version__, force: bool = False,
          fetch: Callable[[], dict] = fetch_latest, now: float | None = None) -> dict:
    """Whether a newer release than ``current`` is out: {"current", "latest", "newer", "url", "checked", "error"}.
    GitHub is asked when what's kept in ``kept`` is a day old (or ``force``); otherwise the kept answer is used."""
    now = time.time() if now is None else now
    try:
        known = json.loads(kept.read_text("utf-8"))
    except (OSError, ValueError):
        known = {}
    error = None
    if force or not known.get("checked") or now - float(known.get("checked") or 0) >= EVERY:
        try:
            known = {**fetch(), "checked": now}
            kept.parent.mkdir(parents=True, exist_ok=True)
            kept.write_text(json.dumps(known), "utf-8")
        except Exception as exc:  # noqa: BLE001 - offline, or GitHub said no: nothing to tell
            log.info("Couldn't look for a newer release: %s", exc)
            error = "Couldn't reach GitHub to look for a newer release."
            if not known.get("tag"):
                return {"current": current, "latest": None, "newer": False, "url": RELEASES, "checked": None,
                        "error": error}
    latest = str(known.get("tag") or "")
    newer = bool(version_tuple(latest)) and version_tuple(latest) > version_tuple(current)
    return {"current": current, "latest": latest.lstrip("v") or None, "newer": newer, "url": known.get("url") or RELEASES,
            "name": known.get("name") or "", "checked": known.get("checked"), "error": error}


__all__ = ["LATEST", "RELEASES", "check", "fetch_latest", "version_tuple"]
