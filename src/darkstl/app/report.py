"""What to send when something goes wrong: the app's diagnostics as text (About > Diagnostics, Copy) and a problem
report zip (the diagnostics, the logs, what the page's Activity holds, and a look at each game folder: its
layout and file types, no game data).
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

from .. import __version__
from . import logs

LISTED = 400  # files and folders named per game folder in a report


def _module_version(name: str) -> str | None:
    try:
        mod = __import__(name)
    except Exception:  # noqa: BLE001 - not installed, or broken: said so
        return None
    return str(getattr(mod, "__version__", "?"))


def _oodle() -> str | None:
    try:
        from ..importers.fromsoft.formats import oodle

        found = oodle.located()
        return str(found) if found else None
    except Exception:  # noqa: BLE001
        return None


def _providers() -> list[str]:
    try:
        import onnxruntime

        return list(onnxruntime.get_available_providers())
    except Exception:  # noqa: BLE001
        return []


def diagnostics(service: Any) -> str:
    """The app, this computer and the library, as lines of text."""
    cfg = service.config
    lines = [f"Dark STL {__version__}", f"Time: {time.strftime('%Y-%m-%d %H:%M:%S %z')}",
             f"System: {platform.system()} {platform.release()} ({platform.version()}), {platform.machine()}",
             f"Python: {platform.python_version()}{' (frozen app)' if getattr(sys, 'frozen', False) else ''}"]
    mods = {m: _module_version(m) for m in ("numpy", "scipy", "PIL", "pyamg", "pyacvd", "onnxruntime", "zstandard",
                                             "lz4", "cryptography")}
    lines.append("Modules: " + ", ".join(f"{m} {v}" if v else f"{m} missing" for m, v in mods.items()))
    providers = _providers()
    if providers:
        lines.append("AI providers: " + ", ".join(providers))
    lines.append(f"Oodle: {_oodle() or 'not found'}{f' (Settings: {cfg.oodle})' if cfg.oodle else ''}")
    lines.append(f"Exports: {cfg.export_folder}")
    lines.append(f"App library: {cfg.library_folder}")
    if cfg.texture_dirs:
        lines.append("Texture folders: " + "; ".join(cfg.texture_dirs))
    lines.append(f"Logs: {logs.folder()}")
    with service.lock:
        games = service.library.overview(False)
    lines.append("")
    lines.append(f"Game folders ({sum(len(g['folders']) for g in games)}):")
    for g in games:
        for f in g["folders"]:
            state = "missing" if f.get("missing") else f"{f['count']:,} models"
            lines.append(f"- {g['name']}: {f['path']} ({state})")
            for n in f.get("notes") or []:
                lines.append(f"    note: {n}")
    return "\n".join(lines)


def folder_listing(root: Path, limit: int = LISTED) -> str:
    """A game folder's layout: its folders two levels down, and how many files of each type it holds with their
    sizes (no file is read)."""
    root = Path(root)
    if not root.is_dir():
        return f"{root}: not there\n"
    kinds: dict[str, list[int]] = {}
    named: list[str] = []
    for dirpath, dirs, files in os.walk(root):
        here = Path(dirpath)
        depth = len(here.relative_to(root).parts)
        if depth >= 2:
            dirs[:] = []
        dirs.sort()
        for d in dirs:
            if len(named) < limit:
                named.append(f"{(here / d).relative_to(root).as_posix()}/")
        for f in sorted(files):
            try:
                size = (here / f).stat().st_size
            except OSError:
                size = 0
            ext = Path(f).suffix.lower() or "(none)"
            k = kinds.setdefault(ext, [0, 0])
            k[0] += 1
            k[1] += size
            if len(named) < limit:
                named.append(f"{(here / f).relative_to(root).as_posix()}  {size:,} bytes")
    out = [f"{root}", "", "File types (top two levels):"]
    for ext, (n, size) in sorted(kinds.items(), key=lambda kv: -kv[1][1])[:40]:
        out.append(f"  {ext}: {n:,} files, {size / 1048576:,.1f} MB")
    out += ["", "Folders and files:"] + [f"  {n}" for n in named]
    if len(named) >= limit:
        out.append("  …")
    return "\n".join(out) + "\n"


def save(service: Any, about: str = "", activity: list | None = None, folders: list[str] | None = None,
         dest: Path | None = None, extra: dict[str, str] | None = None, title: str = "report") -> Path:
    """A problem report zip in ``dest`` (the export folder): diagnostics.txt, the page's Activity, the logs and
    each game folder's layout (``folders``: only those; default: every game folder of the library)."""
    dest = Path(dest or service.config.export_folder)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / time.strftime(f"Dark STL {title} %Y-%m-%d %H%M%S.zip")
    text = diagnostics(service)
    if about:
        text = f"About: {about}\n\n{text}"
    with service.lock:
        roots = list(service.library.roots.items())
    wanted = [Path(f) for f in folders] if folders else [p for p, _g in roots]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("diagnostics.txt", text)
        if activity:
            z.writestr("activity.json", json.dumps(activity, indent=2, default=str))
        for f in logs.files():
            try:
                z.write(f, f"logs/{f.name}")
            except OSError:
                continue
        for i, root in enumerate(wanted[:20]):
            try:
                listing = folder_listing(root)
            except OSError as exc:
                listing = f"{root}: couldn't be listed ({exc})\n"
            z.writestr(f"folders/{i + 1:02d} {_safe(root.name)}.txt", listing)
        for name, text in (extra or {}).items():
            z.writestr(name, text)
        settings = {k: v for k, v in vars(service.config).items() if k not in ("path", "prefs")}
        z.writestr("settings.json", json.dumps(settings, indent=2, default=str))
    return path


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in " -_." else "_" for c in name)[:60] or "folder"


def archive_headers(root: Path, limit: int = 40) -> str:
    """The first 32 bytes of each archive in a game folder (up to ``limit``), which say their kind and version: no
    game data beyond them."""
    from ..checks import ARCHIVE_TYPES

    out = []
    for dirpath, _dirs, files in os.walk(root):
        for f in sorted(files):
            if os.path.splitext(f)[1].lower() not in ARCHIVE_TYPES:
                continue
            p = Path(dirpath) / f
            try:
                with open(p, "rb") as fh:
                    head = fh.read(32)
                size = p.stat().st_size
            except OSError as exc:
                out.append(f"{p.relative_to(root).as_posix()}: couldn't be read ({exc})")
                continue
            out.append(f"{p.relative_to(root).as_posix()}  {size:,} bytes  {head.hex(' ')}")
            if len(out) >= limit:
                return "\n".join(out + ["…"]) + "\n"
    return "\n".join(out or ["(no archives)"]) + "\n"


def ladder_text(steps: list[dict]) -> str:
    marks = {True: "ok ", False: "NO ", None: " - "}
    return "\n".join(f"[{marks[s['ok']]}] {s['label']}" + (f": {s['detail']}" if s.get("detail") else "") for s in steps) + "\n"


__all__ = ["archive_headers", "diagnostics", "folder_listing", "ladder_text", "save"]
