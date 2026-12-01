"""Dark STL's own log, kept so that a problem on a real game install can be reported after the app was
restarted: ``<cache>/logs/darkstl.log`` with times, rolled over at 5 MB and kept five deep, plus
``crash.log`` for the engine's own crashes (Python's faulthandler: an Oodle or onnxruntime fault leaves
where each thread was).

What goes in: each start (version, Python, system), every folder scanned (game, models, notes, time), every
job's end, every command that failed (an error in Dark STL with its traceback) and warnings. The importers'
own INFO lines go in too (what a StarCraft II storage held, step by step).
"""

from __future__ import annotations

import faulthandler
import logging
import logging.handlers
import platform
import sys
import threading
import time
from pathlib import Path

from .. import __version__

FILE = "darkstl.log"
CRASH = "crash.log"
KEEP = 4  # older files: darkstl.log.1 ... .4
SIZE = 5 * 1024 * 1024
FORMAT = "%(asctime)s %(levelname)s [%(threadName)s] %(name)s: %(message)s"

_lock = threading.Lock()
_folder: Path | None = None
_crash_file = None


def folder(cache: Path | None = None) -> Path:
    """Where the logs are (``<cache>/logs``)."""
    if cache is not None:
        return Path(cache) / "logs"
    if _folder is not None:
        return _folder
    from .config import cache_dir

    return cache_dir() / "logs"


def setup(cache: Path, stderr_level: int = logging.WARNING) -> Path:
    """Log to ``<cache>/logs/darkstl.log`` (and warnings to stderr, as before). Once per process; returns the
    folder."""
    global _folder, _crash_file
    with _lock:
        where = folder(cache)
        if _folder is not None:
            return _folder
        root = logging.getLogger()
        if not any(isinstance(h, logging.StreamHandler) and getattr(h, "stream", None) is sys.stderr
                   for h in root.handlers):
            err = logging.StreamHandler(sys.stderr)
            err.setLevel(stderr_level)
            err.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
            root.addHandler(err)
        try:
            where.mkdir(parents=True, exist_ok=True)
            handler = logging.handlers.RotatingFileHandler(where / FILE, maxBytes=SIZE, backupCount=KEEP,
                                                           encoding="utf-8", delay=False)
        except OSError:
            return where  # no log file then (a read-only folder): the app still works
        handler.setLevel(logging.INFO)
        handler.setFormatter(logging.Formatter(FORMAT))
        root.addHandler(handler)
        if root.level > logging.INFO or root.level == logging.NOTSET:
            root.setLevel(logging.INFO)
        for noisy in ("PIL", "urllib3", "asyncio", "matplotlib", "numba"):
            logging.getLogger(noisy).setLevel(logging.WARNING)
        try:
            _crash_file = open(where / CRASH, "a", encoding="utf-8")  # noqa: SIM115 - open for the process
            _crash_file.write(f"\n--- {time.strftime('%Y-%m-%d %H:%M:%S')} Dark STL {__version__} started\n")
            _crash_file.flush()
            faulthandler.enable(file=_crash_file, all_threads=True)
        except OSError:
            _crash_file = None
        _folder = where
    logging.getLogger("darkstl").info("Dark STL %s started (Python %s, %s %s)", __version__,
                                       platform.python_version(), platform.system(), platform.release())
    return where


def tail(lines: int = 200) -> list[str]:
    """The last ``lines`` lines of the log (across the newest two files)."""
    where = folder()
    out: list[str] = []
    for name in (FILE + ".1", FILE):
        try:
            out += (where / name).read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
    return out[-lines:]


def files() -> list[Path]:
    """Every log file there is, newest first: the log, its older parts, the crash log, and the window's own
    (``darkstl.log`` in the cache folder, what the engine printed; ``darkstl.crash.log``: what it printed before it
    stopped unexpectedly and the window started it again)."""
    where = folder()
    found = [where / FILE] + [where / f"{FILE}.{i}" for i in range(1, KEEP + 1)] + [where / CRASH]
    window = where.parent / "darkstl.log"
    found += [window, where.parent / "darkstl.previous.log", where.parent / "darkstl.crash.log"]
    return [p for p in found if p.is_file()]


__all__ = ["CRASH", "FILE", "files", "folder", "setup", "tail"]
