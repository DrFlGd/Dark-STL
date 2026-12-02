"""Model Workshop (github.com/DrFlGd/Model-Painter; called Model Painter before its 0.9.0), the app models go to
for painting and print finishing: where it is, and opening a model in it.

The Export tab's *For Model Workshop* writes a GLB (textures and materials, Y up) and *Open in Model Workshop*
starts Model Workshop with the file, which it opens as the model it was started with. Where the program is
comes from Settings, or is found by itself: the installer's folder (for the user, or for everyone), or the
portable app's folder beside Dark STL's own or in Downloads. Installs from before the rename are found too: its
installer puts model-workshop.exe in %LOCALAPPDATA%\Model Workshop (model-painter.exe in ...\Model Painter before),
and its portable zip unpacks to Model Workshop\Model Workshop.exe (Model Painter\Model Painter.exe before).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

# the program's names (the portable app's, then the installer's: cargo's), new first, then from before the rename
NAMES = ("Model Workshop.exe", "model-workshop.exe", "Model Painter.exe", "model-painter.exe")
FOLDERS = ("Model Workshop", "ModelWorkshop", "Model Painter", "ModelPainter")
ZIPS = ("ModelWorkshop*", "ModelPainter*")  # the portable zips unzipped into a folder of their own name


def candidates() -> list[Path]:
    """Where Model Workshop may be, the likeliest first."""
    out: list[Path] = []
    env = lambda k: os.environ.get(k) or ""  # noqa: E731
    roots: list[Path] = []
    if env("LOCALAPPDATA"):  # Windows: the installer puts it for the user under one of these
        local = Path(env("LOCALAPPDATA"))
        for name in ("Model Workshop", "Model Painter"):
            roots += [local / "Programs" / name, local / name]
    for k in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"):
        if env(k):
            roots += [Path(env(k)) / "Model Workshop", Path(env(k)) / "Model Painter"]
    for root in roots:
        out += [root / n for n in NAMES]
    # the portable app (a "Model Workshop" folder, as its zip unpacks), beside Dark STL's own folder or in Downloads
    near: list[Path] = []
    if getattr(sys, "frozen", False):  # the app's engine: <app>\engine\darkstl.exe
        app = Path(sys.executable).resolve().parent.parent
        near += [app.parent, app]
    near.append(Path.home() / "Downloads")
    for folder in near:
        out += portable_in(folder)
    if sys.platform == "darwin":
        for name in ("Model Workshop.app", "Model Painter.app"):
            out += [Path("/Applications") / name, Path.home() / "Applications" / name]
    return out


def portable_in(folder: Path) -> list[Path]:
    """The portable Model Workshop's program in ``folder``: unzipped there as it is, or into a folder named after
    the zip."""
    out = [folder / f / n for f in FOLDERS for n in NAMES]
    try:
        unzipped = [p for z in ZIPS for p in sorted((p for p in folder.glob(z) if p.is_dir()), key=lambda p: p.name,
                                                    reverse=True)]
    except OSError:
        unzipped = []
    for d in unzipped:  # ModelWorkshop_0.9.0_x64-portable\Model Workshop\Model Workshop.exe, the newest first
        out += [d / f / n for f in FOLDERS for n in NAMES] + [d / n for n in NAMES]
    return out


def found(path: Path) -> bool:
    return path.is_file() or (path.suffix == ".app" and path.is_dir())


def find(configured: str = "") -> Path | None:
    """Model Workshop's program: the one set in Settings when it's there, else the first found where it's put."""
    if configured:
        p = Path(configured.strip().strip('"'))
        return p if found(p) else None
    for p in candidates():
        try:
            if found(p):
                return p
        except OSError:
            continue
    return None


def launch(program: str | Path, path: str | Path) -> None:
    """Start ``program`` with ``path`` on its own: it doesn't hold up Dark STL or close with it."""
    program, path = str(program), str(path)
    if program.endswith(".app"):  # a macOS app bundle
        subprocess.Popen(["open", "-a", program, path], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
        return
    extra: dict = {}
    if sys.platform == "win32":
        extra["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        extra["start_new_session"] = True
    subprocess.Popen([program, path], cwd=str(Path(program).parent), stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True, **extra)
