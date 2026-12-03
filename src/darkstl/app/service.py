"""The app's commands: everything the page asks the Python side to do.

Each command takes a dict of arguments and returns what JSON can carry, or
bytes for meshes and pictures. The HTTP server (server.py) only routes
requests here, so the commands can be tested without a browser. Long work
(scanning a game folder, enhancing, exporting) runs as a job the page follows.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import io
import json
import logging
import os
import re
import stat
import subprocess
import sys
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .. import __version__
from .. import attach
from .. import clean as cleanup
from .. import collect
from .. import configs
from .. import overlay
from .. import package
from .. import posing
from .. import retired
from .. import variations
from ..errors import FormatError
from ..export import (FORMATS, PAINTED_3MF_MOVED, ExportOptions, GlbAnimation, MaterialMaps, bake_animation, export_mesh,
                      gltf_normal_map, height_picture)
from ..geometry.mesh import TriMesh
from ..library import OTHER_MODELS, Library, Snapshot, detect_game, folder_relation, known_games
from ..library_collections import Collections
from ..library_index import LibraryIndex, clean_stats, longest, model_stats
from ..model import CatalogEntry, MeshOptions, SourceModel, path_id
from ..thumbnails import ThumbnailCache
from . import painter, report
from .bulk import QueueCommands
from .organise import OrganiseCommands
from .peek import PeekCommands
from .gamecheck import GameCheckCommands
from .config import Config, config_dir, filelists_dir, models_dir
from .meshpack import pack_mesh

log = logging.getLogger(__name__)

UNITS = {"mm": 1000.0, "m": 1.0, "cm": 100.0, "in": 39.3701}


class AppError(Exception):
    """A problem to show the user as it is (no traceback). ``kind`` and ``fix`` (see :func:`error_info`) let the
    page offer the button that deals with it."""

    def __init__(self, message: str = "", kind: str = "app", fix: dict | None = None):
        super().__init__(message)
        self.kind = kind
        self.fix = fix


# what the page offers for each thing a file may need (the page knows each action: web/ui/fixes.js)
FIXES = {
    "oodle": {"action": "oodle", "label": "Choose the Oodle DLL…"},
    "usmap": {"action": "usmap", "label": "Add type mappings…"},
    "aes_key": {"action": "aes", "label": "Add an AES key…"},
    "file_list": {"action": "file_lists", "label": "Get file lists…"},
}
REPORT_FIX = {"action": "report", "label": "Save a problem report…"}


def error_info(exc: BaseException) -> dict:
    """What the page is told about a problem: ``error`` (the message, in words a user reads), ``kind`` (app,
    format, needs_file, encrypted, damaged, unsupported, missing, internal), ``fix`` (the button that deals
    with it, when there is one) and, for an error in Dark STL itself, ``ref`` (finds it in the log) and
    ``detail`` (the exception, for a report). Internal errors are logged here with their traceback."""
    from ..errors import classify

    if isinstance(exc, AppError):
        return {"error": str(exc), "kind": exc.kind, "fix": exc.fix}
    if isinstance(exc, FormatError):
        kind, need = classify(exc)
        out = {"error": _sentence(str(exc)), "kind": kind, "fix": FIXES.get(need or "")}
        if kind == "damaged" and "verify" not in out["error"].lower():
            out["error"] += " The file may be damaged or not fully downloaded: verify the game's files, then Rescan."
        return out
    if isinstance(exc, FileNotFoundError):
        return {"error": f"A file isn't there any more: {exc.filename or exc}. Was it moved, or the game updated? "
                         "Rescan the game's folder.", "kind": "missing", "fix": None}
    if isinstance(exc, PermissionError):
        return {"error": f"Windows wouldn't let Dark STL open {exc.filename or 'a file'} (no permission). Is it "
                         "open in another program?", "kind": "app", "fix": None}
    ref = uuid.uuid4().hex[:4].upper()
    detail = f"{type(exc).__name__}: {exc}".strip()
    log.error("Internal error, ref %s: %s", ref, detail, exc_info=(type(exc), exc, exc.__traceback__))
    return {"error": f"Something went wrong inside Dark STL (ref {ref}). This looks like a problem in Dark STL, not in "
                     "your files: save a problem report and send it to get it fixed.",
            "kind": "internal", "fix": REPORT_FIX, "ref": ref, "detail": detail[:500]}


def _sentence(text: str) -> str:
    """An importer's message as a sentence: capitalised, ending with a stop."""
    text = text.strip()
    if not text:
        return "This file couldn't be read."
    text = text[0].upper() + text[1:]
    return text if text[-1] in ".!?)" else text + "."


class Host:
    """What the window around the page can do: native dialogs, showing files, starting another app with a file.
    Overridden by desktop.py. (The desktop app's window answers the dialogs and starts Model Workshop itself:
    desktop/src/main.rs.)"""

    dialogs = False

    def pick_folder(self, title: str, start: str | None = None) -> str | None:
        return None

    def pick_file(self, title: str, patterns: list[str], start: str | None = None) -> str | None:
        return None

    def open_path(self, path: str) -> None:
        reveal(path)

    def open_with(self, program: str, path: str) -> None:
        """Start another app (Model Workshop) with a file, on its own."""
        painter.launch(program, path)


def reveal(path: str) -> None:
    """Show a file in its folder (or open a folder) in the system's file manager."""
    p = Path(path)
    if sys.platform == "win32":
        if p.is_file():
            subprocess.Popen(["explorer", "/select,", str(p)])
        else:
            os.startfile(str(p))  # noqa: S606 - a folder the user asked to see
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(p)] if p.is_file() else ["open", str(p)])
    else:
        subprocess.Popen(["xdg-open", str(p.parent if p.is_file() else p)])


# --------------------------------------------------------------------- jobs

class Stopped(BaseException):
    """Raised in a job's thread at its next progress report once the user has stopped it. Not an
    Exception, so that nothing on the way catches it as a failure."""


@dataclass
class Job:
    id: str
    label: str
    state: str = "running"  # running | done | failed | stopped
    progress: float = 0.0
    message: str = ""
    result: Any = None
    error: str | None = None
    error_info: dict | None = None  # error_info() of what went wrong
    started: float = field(default_factory=time.time)
    stoppable: bool = False
    stopping: bool = False
    finished: threading.Event = field(default_factory=threading.Event, repr=False)  # set once it has ended

    def report(self, frac: float, message: str = "") -> None:
        self.check()
        self.progress = float(min(max(frac, 0.0), 1.0))
        if message:
            self.message = message

    def check(self) -> None:
        """Stop here if the user has asked to (call before keeping a result)."""
        if self.stopping:
            raise Stopped()

    def eta(self) -> float | None:
        """Seconds left, from how far it has got in the time it has run (once that says something: 4 s in, 3% done)."""
        if self.state != "running" or self.stopping:
            return None
        elapsed = time.time() - self.started
        if elapsed < 4 or not 0.03 <= self.progress < 1:
            return None
        return round(elapsed * (1 - self.progress) / self.progress, 1)

    def as_json(self) -> dict:
        return {"id": self.id, "label": self.label, "state": self.state, "progress": round(self.progress, 4),
                "message": self.message, "result": self.result, "error": self.error, "error_info": self.error_info,
                "started": self.started, "eta": self.eta(),
                "stoppable": self.stoppable and self.state == "running", "stopping": self.stopping}


class Jobs:
    def __init__(self, keep: int = 64):
        self._jobs: OrderedDict[str, Job] = OrderedDict()
        self._lock = threading.Lock()
        self._keep = keep

    def start(self, label: str, fn: Callable[[Job], Any], stoppable: bool = False) -> Job:
        """Run ``fn`` in a thread of its own. A ``stoppable`` job can be stopped (:meth:`stop`): it ends
        at its next progress report, and what it was making is dropped."""
        job = Job(uuid.uuid4().hex[:12], label, stoppable=stoppable)
        with self._lock:
            self._jobs[job.id] = job
            while len(self._jobs) > self._keep:
                oldest = next(iter(self._jobs.values()))
                if oldest.state == "running":
                    break
                self._jobs.popitem(last=False)

        def run():
            try:
                job.result = fn(job)
                job.progress = 1.0
                job.state = "done"
            except Stopped:
                job.error, job.state = "Stopped", "stopped"
            except Exception as exc:  # noqa: BLE001 - reported to the page
                job.error_info = error_info(exc)
                job.error, job.state = job.error_info["error"], "failed"
                log.info("Job %r failed after %.1f s: %s", label, time.time() - job.started, job.error)
            else:
                log.info("Job %r done in %.1f s", label, time.time() - job.started)
            finally:
                job.finished.set()

        threading.Thread(target=run, name=f"job-{label}", daemon=True).start()
        return job

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def stop(self, job_id: str) -> Job | None:
        job = self._jobs.get(job_id)
        if job is not None and job.stoppable and job.state == "running":
            job.stopping = True
            job.message = "Stopping…"
        return job

    def running(self) -> list[Job]:
        return [j for j in list(self._jobs.values()) if j.state == "running"]


# ------------------------------------------------------------------ models

@dataclass
class Session:
    """A model open on a page: the file, the last mesh built from it and the enhanced model shown."""

    sid: str
    model: SourceModel
    entry: CatalogEntry | None
    result: Any = None  # EnhanceResult
    result_id: str = ""  # names the result for the page, which keeps the meshes it has shown
    mesh_key: tuple | None = None
    mesh: TriMesh | None = None
    used_bones: Any = None  # the bones whose turns move the mesh (and their parents), once worked out
    raw: TriMesh | None = None  # the last mesh built, before its clean-up
    raw_key: tuple | None = None
    cleaned_now: Any = None  # clean.Cleaned: the last mesh built with its clean-up done (``mesh`` is its mesh)
    graph: tuple | None = None  # (mesh_key, clean.FaceGraph of that mesh): to grow selections clicked in the 3D view
    lock: threading.Lock = field(default_factory=threading.Lock)
    thick: dict = field(default_factory=dict)  # which -> (the mesh, its thickness per vertex in mm), for the 3D view

    def thickness(self, which: str, mesh: TriMesh) -> np.ndarray:
        """The thickness behind every vertex of ``mesh`` (mm), as the 3D view's Thickness shading shows it;
        worked out once per mesh shown."""
        from ..geometry.room import thickness

        with self.lock:
            kept = self.thick.get(which)
        if kept is not None and kept[0] is mesh:
            return kept[1]
        values = thickness(mesh) * 1000.0
        with self.lock:
            self.thick[which] = (mesh, values)
        return values

    def build(self, options: MeshOptions) -> TriMesh:
        return self.cleaned(options).mesh

    def cleaned(self, options: MeshOptions):
        """The model built with ``options`` and its clean-up done (a clean.Cleaned: the mesh, each face's stable
        id, what each operation did). The mesh before the clean-up is kept too, so changing the list only cleans."""
        key = _options_key(options)
        with self.lock:
            if self.cleaned_now is None or self.mesh_key != key:
                rkey = _options_key(dataclasses.replace(options, clean=None))
                if self.raw is None or self.raw_key != rkey:
                    self.raw, self.raw_key = self.model.build_raw(options), rkey
                self.cleaned_now = cleanup.apply(self.raw, options.clean)
                self.mesh, self.mesh_key = self.cleaned_now.mesh, key
            return self.cleaned_now

    def face_graph(self, options: MeshOptions):
        c = self.cleaned(options)
        with self.lock:
            if self.graph is None or self.graph[0] != self.mesh_key or self.graph[1] is not c:
                self.graph = (self.mesh_key, c, cleanup.FaceGraph(c.mesh))
            return self.graph[2]


def _options_key(options: MeshOptions) -> tuple:
    return (None if options.parts is None else tuple(sorted(options.parts)), tuple(sorted(options.flags.items())),
            options.pose, tuple(sorted((options.bones or {}).items())) or None, attach.places_key(options.attach),
            options.clean.key if options.clean else None)


def generated_key(session: Session, options: MeshOptions, settings: dict) -> tuple:
    """What a generated model depends on: the model file as it is now, its parts and options, and every
    setting the page sent (all of them, so settings added later count without being listed here)."""
    settings_key = json.dumps(settings, sort_keys=True, default=str)
    imported = tuple(_file_id(Path(p)) for _k, p in sorted((settings.get("imported_maps") or {}).items()) if p)
    return session.sid, _file_id(session.model.path), _options_key(options), settings_key, imported


def mesh_key(session: Session, options: MeshOptions, settings) -> tuple:
    """What step 1's evened-out mesh depends on: the model file, its parts, options and pose, and the
    step-1 settings (pipeline.MESH_SETTINGS) alone."""
    from ..pipeline import MESH_SETTINGS

    return (session.sid, _file_id(session.model.path), _options_key(options),
            tuple(getattr(settings, k) for k in MESH_SETTINGS))


def _file_id(path: Path) -> tuple:
    try:
        st = Path(path).stat()
    except OSError:
        return (str(path),)
    return str(path), st.st_size, st.st_mtime_ns


def mesh_options(args: dict) -> MeshOptions:
    parts = args.get("parts")
    flags = args.get("flags") or {}
    return MeshOptions(None if parts is None else {int(p) for p in parts}, {str(k): bool(v) for k, v in flags.items()},
                       parse_pose(args.get("pose")), parse_bones(args.get("bones")), parse_places(args.get("attach")),
                       clean_list(args))


def _json_value(value, what: str):
    """A value the page sends as JSON in a command, or as JSON text in a URL (blank when there is none: the
    desktop app's engine:// requests keep blank parameters)."""
    if isinstance(value, str):
        if not value.strip():
            return None
        try:
            return json.loads(value)
        except ValueError:
            raise AppError(f"{what} couldn't be read.") from None
    return value


def parse_bones(value) -> dict[str, tuple[float, float, float]] | None:
    """Bone adjustments as the page sends them: ``{"L_Hand": [0, 0, 30]}`` (degrees), JSON or JSON text."""
    value = _json_value(value, "The bone adjustments")
    if value in (None, "", {}, []):
        return None
    if not isinstance(value, dict):
        raise AppError("Bone adjustments are sent as {bone: [x, y, z]} in degrees.")
    try:
        return posing.clean_bones(value) or None
    except FormatError as exc:
        raise AppError(str(exc)) from None


def parse_places(value) -> dict | None:
    """Where the attached models sit, as the page sends it: ``{id: {bone, offset_mm, rotate, scale}}``."""
    value = _json_value(value, "The attached models' places")
    try:
        return attach.parse_places(value if value not in ("", []) else None)
    except FormatError as exc:
        raise AppError(str(exc)) from None


_CLEAN_LISTS: OrderedDict[str, Any] = OrderedDict()  # clean-up lists the page sent, by the name it gives them
_CLEAN_LOCK = threading.Lock()
KEEP_CLEAN_LISTS = 64
UNKNOWN_CLEAN = "The clean-up list isn't known here yet"


def clean_list(args: dict):
    """The clean-up list (Clean tab) ``args`` give, or None: the operations themselves (``clean``, a list, kept
    under the page's name for them, ``clean_id``, for the addresses of meshes and pictures), or the name of a
    list sent before (in an address)."""
    value = args.get("clean")
    if value is None or value == "" or value == []:
        return None
    if isinstance(value, (list, tuple)):
        try:
            found = cleanup.CleanList.of(list(value))
        except ValueError as exc:
            raise AppError(f"The clean-up list can't be used: {exc}") from None
        name = str(args.get("clean_id") or found.key)
        with _CLEAN_LOCK:
            _CLEAN_LISTS[name] = found
            _CLEAN_LISTS.move_to_end(name)
            while len(_CLEAN_LISTS) > KEEP_CLEAN_LISTS:
                _CLEAN_LISTS.popitem(last=False)
        return found or None
    with _CLEAN_LOCK:
        found = _CLEAN_LISTS.get(str(value))
    if found is None:
        raise AppError(f"{UNKNOWN_CLEAN} (send it to clean_check first).")
    return found or None


def parse_pose(value) -> tuple[str, int] | None:
    """A pose as the page sends it: ``["a000_003000", 12]`` in JSON or ``a000_003000@12`` in a URL."""
    if value is None or value == "" or value == []:
        return None
    if isinstance(value, str):
        name, _, frame = value.rpartition("@")
        if not name:
            raise AppError("A pose is written as animation@frame.")
        value = [name, frame]
    try:
        name, frame = value
        return str(name), int(frame)
    except (TypeError, ValueError):
        raise AppError("A pose is an animation name and a frame number.") from None


def _places_json(places: dict | None) -> dict | None:
    return None if places is None else {k: attach.place_json(v) for k, v in places.items()}


def entry_json(e: CatalogEntry) -> dict:
    out = {"id": e.id, "label": e.label, "stem": e.stem, "game": e.game, "category": e.category, "group": e.group,
           "packed": e.packed, "lod": e.is_lod, "importer": e.importer, "file": str(e.path), "name": e.path.name}
    if e.config is not None:
        out["configurable"] = {"slots": len(e.config.slots), "options": sum(len(s.options) for s in e.config.slots),
                               "guessed": e.config.guessed}
    original = e.__dict__.get("_original")
    game_name = e.__dict__.get("_game_name")
    if game_name:
        out["game_name"] = game_name
    if original:
        out["file_label"] = original[2]
    named = e.__dict__.get("_user_named")
    if original and (named or original[:2] != (e.category, e.group)):  # renamed or moved by the user
        out["original"] = {"category": original[0], "group": original[1], "label": game_name or original[2]}
    return out


def model_json(m: SourceModel, mesh: TriMesh) -> dict:
    return {
        "name": m.name, "file": str(m.path), "game": m.game, "importer": m.importer,
        "variant": m.variant, "variants": m.variants,
        "parts": [{"name": p.name, "material": p.material, "vertices": p.vertices, "triangles": p.triangles}
                  for p in m.parts],
        "options": [{"key": o.key, "label": o.label, "default": o.default, "tooltip": o.tooltip} for o in m.options],
        "materials": [{"name": x.name, "albedo": x.albedo, "normal": x.normal, "height": x.height,
                       "specular": x.specular, "detail_normal": x.detail_normal,
                       "guessed": x.guessed, "details": x.details} for x in m.materials],
        "textures": [{"key": k, "name": t.name, "source": t.source} for k, t in sorted(m.textures.items())],
        "info": m.info, "notes": m.notes, "stats": mesh_stats(mesh), "animated": m.animations is not None,
        "missing_textures": list(getattr(m, "missing_textures", None) or [])[:50],
        "configuration": m.configuration,
        # bones the Pose tab can adjust (a model with a skeleton, animated or not), and what is attached to it
        "posable": _posable(m, mesh), "bones": len(m.rig.names) if m.rig is not None else 0,
        "sockets": sorted(m.sockets), "attachments": list(m.attachments),
    }


def _posable(m: SourceModel, mesh: TriMesh) -> bool:
    """Whether the Pose tab has something to do: animations, or bones whose turns move the mesh."""
    if m.animations is not None:
        return True
    if m.rig is None or len(m.rig.names) < 2:
        return False
    skin = mesh.metadata.get("skin")
    if skin is None:
        return m.adjusts_bones
    joints, weights = skin
    return bool(((np.asarray(joints) >= 0) & (np.asarray(weights) > 0)).any())


def _clean_json(cleaned) -> dict:
    """What a model's clean-up did, for the Clean tab: a row per operation, the scale its transform gave, and the
    model's size before it (game millimetres)."""
    return {"rows": cleaned.rows, "scale": cleaned.scale, "game_size_mm": cleaned.game_size_mm}


def _shown_order(mesh: TriMesh) -> np.ndarray:
    """For each face of ``mesh``, its triangle in the mesh as the 3D view gets it (meshpack sorts them by material)."""
    order = np.argsort(mesh.face_material, kind="stable")
    shown = np.empty(len(order), np.int64)
    shown[order] = np.arange(len(order))
    return shown


def mesh_stats(mesh: TriMesh) -> dict:
    lo, hi = mesh.bounds() if mesh.n_vertices else (np.zeros(3), np.zeros(3))
    return {"vertices": mesh.n_vertices, "triangles": mesh.n_faces, "area_m2": float(mesh.surface_area()),
            "size_mm": ((hi - lo) * 1000).round(2).tolist()}


# ------------------------------------------------------------------ service

class Service(OrganiseCommands, QueueCommands, PeekCommands, GameCheckCommands):
    BYTES = {"model_mesh", "texture", "thumb", "texture_crop", "texture_preview", "variation_thumb"}
    # opening a model and what its page shows first: library previews pause while these run
    FOREGROUND = {"model_open", "model_mesh", "model_stats", "model_animations", "texture", "texture_info",
                  "texture_maps", "texture_crop"}
    KEEP_GENERATED = 3  # enhanced models kept, so generating one again with the same settings is instant
    KEEP_MESHES = 2  # evened-out meshes kept, so other displacement settings are tried without making them again
    KEEP_UPSCALED = 8  # normal maps made ready (cleaned up, upsampled) kept, within KEEP_UPSCALED_BYTES
    KEEP_UPSCALED_BYTES = 768 << 20

    def __init__(self, config: Config, cache: Path, host: Host | None = None):
        self.config = config
        self.host = host or Host()
        self.library = Library()
        self.jobs = Jobs()
        self.thumbs = ThumbnailCache(Path(cache) / "previews")
        from ..importers import set_cache_folder

        set_cache_folder(Path(cache) / "scans")  # the texture index of each game folder, so rescans are quick
        from ..importers.sc2.store import set_report_folder

        set_report_folder(cache)  # beside darkstl.log: a StarCraft II root file that doesn't read is kept there
        self.sessions: OrderedDict[str, Session] = OrderedDict()
        self.opened: dict[str, Path] = {}  # model files opened on their own, by id (kept in the settings)
        self.opened_game: dict[str, str] = {}  # the game each of those is from, when its folders tell
        self._restore_opened()
        self.lock = threading.RLock()
        self.scanning = 0
        self.textures_png: OrderedDict[tuple, bytes] = OrderedDict()
        self.generated: OrderedDict[tuple, Any] = OrderedDict()  # EnhanceResult by generated_key(), newest last
        self.meshes: OrderedDict[tuple, Any] = OrderedDict()  # step 1's evened-out meshes (Resampled) by mesh_key()
        self.upscaled: OrderedDict[tuple, Any] = OrderedDict()  # normal maps made ready (UpscaledMap) by _upscale_key()
        self.cache = Path(cache)
        self.snapshots = Path(cache) / "library"  # what each folder's last scan found (library.Snapshot)
        self.collect_plans: OrderedDict[str, tuple[float, collect.Plan]] = OrderedDict()  # by _plan_key()
        self.originals_info: dict[str, tuple[float, dict]] = {}  # see _originals_summary
        self.unpack_plans: dict[tuple, Any] = {}  # unpack.Plan by (game folder, destination), the last few
        self.part_models: OrderedDict[tuple, SourceModel] = OrderedDict()  # models opened to assemble configurations
        configs.set_user_folder((config.path.parent if config.path else config_dir()) / "configurations")
        self.overlays: dict[str, overlay.Overlay] = {}  # each game's library overlay, by game
        self.library.arrange = self._arrange  # models filed under the user's own names and folders
        self.texture_lists: dict[str, tuple[float, list]] = {}  # each game's textures for the picker, by game
        self.index = LibraryIndex(self.snapshots)  # each game's library index: names, places, sizes and counts
        self.thumbs.on_model = self._learnt_from_preview
        self._stats_thread: threading.Thread | None = None
        self._stats_again = False
        self._stats_tried: set[str] = set()  # models the quick look couldn't read: not tried again this run
        self._index_dirty: dict[str, float] = {}  # games whose index has stats not written yet: since when
        # the user's collections, tags and stars, for the whole library (see darkstl.library_collections)
        self.marks = Collections((config.path.parent if config.path else config_dir()) / "library" / "collections.json")
        self.library.mark = self._mark
        self._queue_init()  # bulk actions, run one after another (see bulk.py)
        self._peek_init()  # games read to open one model from (see peek.py)
        if config.oodle:
            self._use_oodle(config.oodle)

    # ------------------------------------------------------------ routing

    def call(self, cmd: str, args: dict | None = None) -> Any:
        fn = getattr(self, f"cmd_{cmd}", None)
        if fn is None:
            raise AppError(f"Unknown command '{cmd}'")
        if cmd in self.FOREGROUND:
            with self.thumbs.foreground():
                return fn(args or {})
        return fn(args or {})

    # ------------------------------------------------------------ the app

    start_file: str | None = None  # a model file the app was started with (engine.py), opened by the page once

    def _take_start_file(self) -> str | None:
        path, self.start_file = self.start_file, None
        return path

    def cmd_app_info(self, args: dict) -> dict:
        from ..geometry.remesh import acvd_available

        return {
            "version": __version__,
            "games": known_games(),
            "formats": [{"ext": ext, "label": label} for ext, label in FORMATS.items()],
            "methods": [{"id": "subdivide", "label": "Adaptive subdivision (exact UVs, keeps sharp edges)",
                         "available": True},
                        {"id": "isotropic", "label": "Isotropic remesh (exact count, uniform triangles)",
                         "available": acvd_available(), "missing": "needs pyacvd"}],
            "open_patterns": _dialog_patterns(),
            "start_file": self._take_start_file(),
            "fast_solver": _importable("pyamg"),
            "ai_runtime": _importable("onnxruntime"),
            "first_run": not self.config.game_folders,
            "dialogs": bool(self.host.dialogs),
            "platform": sys.platform,
        }

    def cmd_prefs_get(self, args: dict) -> dict:
        return dict(self.config.prefs)

    def cmd_prefs_set(self, args: dict) -> dict:
        self.config.prefs = retired.prefs(args.get("prefs") or {})
        self.config.save()
        return {}

    def cmd_settings_get(self, args: dict) -> dict:
        from ..importers.fromsoft.formats import oodle

        found = oodle.located()
        lib = self.config.library_folder
        files, size = collect.folder_size(lib) if lib.is_dir() else (0, 0)
        return {"texture_dirs": list(self.config.texture_dirs), "oodle": self.config.oodle,
                "oodle_found": str(found) if found else None, "export_dir": str(self.config.export_folder),
                "library_dir": str(lib), "library_files": files, "library_bytes": size,
                "previews": str(self.thumbs.folder), "settings_file": str(self.config.path or ""),
                "posed_previews": bool(self.config.posed_previews),
                "check_updates": bool(self.config.check_updates),
                **self._painter_settings(), **self._unreal_settings(), "profiles": self._profiles_settings()}

    def _profiles_settings(self) -> dict:
        """The game profiles: the settings folder they're added or changed in, the shipped ones (and whether a file
        there replaces each), the user's own, and files that couldn't be read."""
        from ..importers import profiles

        folder = profiles.settings_folder()
        mine = [p for p in profiles.all_profiles() if not p.shipped]
        shipped = profiles.shipped_profiles()
        my_names = {p.name.lower() for p in mine}
        my_files = {p.source.name.lower() for p in mine if p.source}
        shipped_names = {p.name.lower() for p in shipped}
        shipped_files = {p.source.name.lower() for p in shipped if p.source}

        def row(p) -> dict:
            return {"name": p.name, "engine": p.engine, "file": p.source.name if p.source else "",
                    "path": str(p.source) if p.source else "", "defaults": p.defaults}

        return {"dir": str(folder) if folder else "",
                "shipped": [{**row(p), "replaced": p.name.lower() in my_names
                             or bool(p.source and p.source.name.lower() in my_files)} for p in shipped],
                "user": [{**row(p), "replaces": p.name.lower() in shipped_names
                          or bool(p.source and p.source.name.lower() in shipped_files)} for p in mine],
                "problems": profiles.problems()}

    def cmd_profile_copy(self, args: dict) -> dict:
        """Copy a shipped game profile into the settings folder to change it there (the copy replaces it), and
        show it. A copy that's there already is shown as it is."""
        import shutil

        from ..importers import profiles

        name = str(args.get("name") or "")
        prof = next((p for p in profiles.all_profiles() if p.name == name), None)
        if prof is None or (args.get("shipped") and not prof.shipped):
            prof = next((p for p in profiles.shipped_profiles() if p.name == name), prof)
        folder = profiles.settings_folder()
        if prof is None or prof.source is None or folder is None:
            raise AppError(f"There is no game profile called {name}.")
        target = folder / prof.source.name
        if prof.shipped:
            folder.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copyfile(prof.source, target)
            profiles.forget()
        else:
            target = prof.source
        if args.get("show"):
            self.host.open_path(str(target))
        return {"path": str(target), "profiles": self._profiles_settings()}

    def cmd_profiles_open(self, args: dict) -> dict:
        """Show the settings folder's game profiles folder (made if it isn't there)."""
        from ..importers import profiles

        folder = profiles.settings_folder()
        if folder is None:
            raise AppError("Dark STL's settings folder isn't known.")
        folder.mkdir(parents=True, exist_ok=True)
        self.host.open_path(str(folder))
        return {"path": str(folder)}

    def _painter_settings(self) -> dict:
        """Where Model Workshop is: as set in Settings, and as found (the one set, else where it's installed)."""
        set_to = self.config.model_painter
        found = painter.find(set_to)
        return {"model_painter": set_to, "model_painter_found": str(found) if found else None,
                "model_painter_missing": bool(set_to) and found is None}

    def _unreal_settings(self) -> dict:
        """The AES keys and type mappings (.usmap) the Unreal games' importer reads from the settings folder."""
        from ..importers.borderlands.ue4 import vfs
        from .config import config_dir

        d = config_dir()
        f = d / vfs.KEY_FILE
        try:
            keys = f.read_text("utf-8", "replace") if f.is_file() else ""
        except OSError:
            keys = ""
        maps = sorted(p.name for p in d.glob("*.usmap")) if d.is_dir() else []
        return {"unreal_keys": keys, "unreal_keys_file": str(f), "usmaps": maps, "settings_dir": str(d)}

    def _forget_unreal(self) -> None:
        from ..importers.borderlands.ue4 import unversioned, vfs

        with vfs._OPEN_LOCK:
            vfs._OPEN.clear()
        unversioned.forget_mappings()
        self._forget_models()

    def _set_unreal(self, args: dict) -> None:
        import shutil

        from ..importers.borderlands.ue4 import pak, usmap, vfs
        from .config import config_dir

        d = config_dir()
        if "unreal_keys" in args:
            text = str(args["unreal_keys"] or "")
            for line in text.splitlines():
                t = line.split("#", 1)[0].strip()
                if t:
                    try:
                        pak.parse_key(t)
                    except FormatError as e:
                        raise AppError(f"{t[:20]}…: {e}") from e
            d.mkdir(parents=True, exist_ok=True)
            (d / vfs.KEY_FILE).write_text(text.strip() + "\n" if text.strip() else "", "utf-8")
            self._forget_unreal()
        if args.get("usmap_add"):
            src = Path(str(args["usmap_add"]).strip().strip('"'))
            if not src.is_file():
                raise AppError(f"There is no file at {src}")
            try:
                usmap.parse(src.read_bytes(), src.name)
            except (FormatError, ValueError) as e:
                raise AppError(f"{src.name} isn't a type mappings file Dark STL can read: {e}") from e
            d.mkdir(parents=True, exist_ok=True)
            dest, n = d / (src.stem + ".usmap"), 2
            while dest.is_file() and dest.read_bytes() != src.read_bytes():  # another game's Mappings.usmap
                dest, n = d / f"{src.stem}-{n}.usmap", n + 1
            shutil.copyfile(src, dest)
            self._forget_unreal()
        if args.get("usmap_remove"):
            target = d / Path(str(args["usmap_remove"])).name
            if target.suffix.lower() == ".usmap" and target.is_file():
                target.unlink()
            self._forget_unreal()

    def cmd_settings_set(self, args: dict) -> dict:
        if "texture_dirs" in args:
            self.config.texture_dirs = [str(Path(d)) for d in args["texture_dirs"] if str(d).strip()]
            self._forget_models()
        if "oodle" in args:
            path = str(args["oodle"] or "").strip()
            if path and not Path(path).exists():
                raise AppError(f"There is no file or folder at {path}")
            self.config.oodle = path
            if path:
                self._use_oodle(path)
                self.thumbs.clear(only_failed=True)  # models that needed it can be drawn now
        if "export_dir" in args:
            self.config.export_dir = str(args["export_dir"] or "").strip()
        if "library_dir" in args:
            self.config.library_dir = str(args["library_dir"] or "").strip()
        if "model_painter" in args:
            path = str(args["model_painter"] or "").strip().strip('"')
            if path and painter.find(path) is None:
                raise AppError(f"There is no program at {path}: choose Model Workshop.exe where Model Workshop is "
                               "installed.")
            self.config.model_painter = path
        if "check_updates" in args:  # the daily look for a newer release (update.py)
            self.config.check_updates = bool(args["check_updates"])
        if "posed_previews" in args:  # characters' previews drawn again posed (or not) when next shown
            self.config.posed_previews = bool(args["posed_previews"])
        self._set_unreal(args)
        self.config.save()
        return self.cmd_settings_get({})

    def cmd_update_check(self, args: dict) -> dict:
        """Whether a newer Dark STL is out (GitHub's releases, asked at most once a day: see update.py). ``force``:
        ask now (About's Check now), even with the daily look turned off in Settings."""
        from . import update
        from .config import config_dir

        force = bool(args.get("force"))
        if not force and not self.config.check_updates:
            return {"off": True, "current": __version__, "newer": False}
        kept = (self.config.path.parent if self.config.path else config_dir()) / "update.json"
        if os.environ.get("DARKSTL_OFFLINE"):  # (the tests)
            def fetch():
                raise OSError("offline")
            return update.check(kept, force=force, fetch=fetch)
        return update.check(kept, force=force)

    def _use_oodle(self, path: str) -> None:
        from ..importers.fromsoft.formats import oodle

        oodle.add_search_dir(path)

    def cmd_pick_folder(self, args: dict) -> dict:
        return {"path": self.host.pick_folder(args.get("title") or "Choose a folder", args.get("start"))}

    def cmd_pick_file(self, args: dict) -> dict:
        return {"path": self.host.pick_file(args.get("title") or "Choose a file", list(args.get("patterns") or []),
                                            args.get("start"))}

    def cmd_ai_models(self, args: dict) -> dict:
        """The AI models the user has put in the models folder (made on first ask, so it can be opened)."""
        from ..textures import upscale

        folder = models_dir()
        folder.mkdir(parents=True, exist_ok=True)
        bundled = [{"name": m["name"], "description": m.get("description", ""), "codecs": m.get("codecs", [])}
                   for m in upscale.bundled_models()]
        return {"folder": str(folder), "models": upscale.list_models(folder), "bundled": bundled,
                "available": upscale.available()}

    def cmd_ai_model_add(self, args: dict) -> dict:
        """Copy a picked .onnx model into the models folder."""
        import shutil

        src = Path(str(args.get("path") or ""))
        if src.suffix.lower() != ".onnx" or not src.is_file():
            raise AppError("Choose an .onnx model file (convert .pth models with chaiNNer first).")
        folder = models_dir()
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, folder / src.name)
        return self.cmd_ai_models({})

    def cmd_open_path(self, args: dict) -> dict:
        """Show a file or folder in the file manager. A model read from inside a game's archives (a path below a
        game folder that no file is at) shows the nearest folder or archive there is: ``inside`` says so."""
        path = str(args.get("path") or "")
        if path and not Path(path).exists():
            with self.lock:
                roots = list(self.library.roots)
            p = Path(path)
            if any(r == p or r in p.parents for r in roots) or p.parent.is_file():
                q = p.parent
                while not q.exists() and q != q.parent:
                    q = q.parent
                if q.exists():
                    self.host.open_path(str(q))
                    return {"shown": str(q), "inside": True}
        if not path or not Path(path).exists():
            raise AppError(f"{path or 'That file'} isn't there any more. Was it moved, or the game updated? Rescan its "
                           "folder to list what's there now.", kind="missing")
        self.host.open_path(path)
        return {}

    # ------------------------------------------------------------ diagnostics

    def cmd_diagnostics(self, args: dict) -> dict:
        """The app, this computer and the library as text (About > Diagnostics), the log's last lines and where
        the logs are."""
        from . import logs, report

        return {"text": report.diagnostics(self), "log": logs.tail(int(args.get("lines") or 200)),
                "log_folder": str(logs.folder())}

    def cmd_report_save(self, args: dict) -> dict:
        """A problem report zip in the export folder: diagnostics, logs, the page's Activity (``activity``), each
        game folder's layout (``folders``: only those). ``about``: what the user was doing."""
        from . import report

        folders = [str(f) for f in args.get("folders") or []] or None
        activity = args.get("activity") if isinstance(args.get("activity"), list) else None
        try:
            path = report.save(self, str(args.get("about") or ""), activity, folders)
        except OSError as exc:
            raise AppError(f"The report couldn't be saved in {self.config.export_folder} ({exc}). Choose another "
                           "export folder in Settings.") from exc
        log.info("Problem report saved: %s", path)
        return {"path": str(path), "name": path.name}

    def _folder_facts(self, path: Path) -> tuple[str, list[CatalogEntry], list[str], int]:
        """A library folder's game, the models its scan found, its notes and how many have their in-game name."""
        with self.lock:
            game = self.library.roots.get(path)
            if game is None:
                raise AppError(f"{path} isn't one of the game folders.")
            found = [e for e in self.library.entries if self.library.root_of(e) == path]
            notes = list(self.library.notes.get(path, []))
        named = sum(1 for e in found if e.__dict__.get("_game_name"))
        return game, found, notes, named

    def cmd_folder_diagnose(self, args: dict) -> dict:
        """Why a game folder's scan found what it found: the ladder of checks (see darkstl.checks.diagnose)."""
        from .. import checks

        path = Path(str(args.get("path") or ""))
        game, found, notes, named = self._folder_facts(path)
        steps = checks.diagnose(path, game, found, notes, named)
        log.info("Checked %s (%s): %s", path, game, "; ".join(f"{s['label']}={s['ok']}" for s in steps))
        return {"path": str(path), "game": game, "steps": steps}

    def cmd_folder_report(self, args: dict) -> dict:
        """A folder report zip (in the export folder): what the folder was recognised as, its layout and file types,
        its archives' first bytes, the ladder of checks, its notes and the log lines about it. No game data beyond
        the archives' headers."""
        from .. import checks
        from . import logs

        path = Path(str(args.get("path") or ""))
        game, found, notes, named = self._folder_facts(path)
        steps = checks.diagnose(path, game, found, notes, named)
        about = f"Folder report: {path} ({game})"
        lines = [line for line in logs.tail(2000) if path.name in line or str(path) in line]
        extra = {"checks.txt": f"{about}\n\n" + report.ladder_text(steps) + "\nNotes:\n" + "\n".join(notes or ["(none)"]) + "\n",
                 "archives.txt": report.archive_headers(path) if path.is_dir() else "(the folder isn't there)\n",
                 "scan log.txt": "\n".join(lines[-400:]) + "\n"}
        saved = report.save(self, about, args.get("activity") or [], [str(path)], extra=extra, title="folder report")
        return {"path": str(saved), "name": saved.name}

    def cmd_game_setup(self, args: dict) -> dict:
        """What a game needs from outside its folders (the Oodle library, an AES key, type mappings, file lists):
        the rows that apply to it, each with whether it's there and its fix."""
        from .. import checks

        game = str(args.get("game") or "")
        with self.lock:
            folders = [r for r, g in self.library.roots.items() if g == game and not self._is_collection(r)]
            notes = [n for r in folders for n in self.library.notes.get(r, [])]
        return {"game": game, "rows": checks.game_setup(game, folders, notes)}

    def cmd_logs_open(self, args: dict) -> dict:
        """Show the logs' folder."""
        from . import logs

        where = logs.folder()
        where.mkdir(parents=True, exist_ok=True)
        self.host.open_path(str(where))
        return {"path": str(where)}

    def cmd_painter_target(self, args: dict) -> dict:
        """The program and file for Open in Model Workshop: Model Workshop where Settings says (or where it's
        installed) and the exported file, checked. The desktop app's window starts it (desktop/src/main.rs)."""
        path = Path(str(args.get("path") or ""))
        if not str(path) or not path.is_file():
            raise AppError(f"{path.name or 'That file'} isn't there any more: export it again.")
        exe = painter.find(self.config.model_painter)
        if exe is None:
            raise AppError("Model Workshop wasn't found. Install it (github.com/DrFlGd/Model-Painter), or say where it "
                           "is in Settings › Model Workshop.")
        return {"exe": str(exe), "path": str(path)}

    def cmd_painter_open(self, args: dict) -> dict:
        """Open an exported model in Model Workshop (``darkstl gui`` and the local server; the desktop app's window
        answers this itself)."""
        target = self.cmd_painter_target(args)
        try:
            self.host.open_with(target["exe"], target["path"])
        except OSError as exc:
            raise AppError(f"Model Workshop didn't start ({target['exe']}: {exc}).") from None
        return target

    def cmd_job(self, args: dict) -> dict:
        job = self.jobs.get(str(args.get("id")))
        if job is None:
            raise AppError("That job is no longer known (the app was restarted?)")
        return job.as_json()

    def cmd_jobs(self, args: dict) -> list:
        return [j.as_json() for j in self.jobs.running()]

    def cmd_job_stop(self, args: dict) -> dict:
        """Stop a job (generating, exporting, scanning, collecting): it ends at its next step."""
        job = self.jobs.get(str(args.get("id")))
        if job is None:
            raise AppError("That job is no longer known (the app was restarted?)")
        if not job.stoppable:
            raise AppError(f"{job.label} can't be stopped.")
        return self.jobs.stop(job.id).as_json()

    # ------------------------------------------------------------ library

    def load_folders(self) -> Job | None:
        """Read every saved game folder (at start-up). Each folder's last scan is kept on disk, so the library
        is listed at once. Then each folder is checked: one that hasn't changed since (no file added, removed
        or renamed, no archive changed: see listing.Fingerprint) gets back what its scan readied for opening
        models (such as the texture index); any other is scanned again behind the listing, replacing it
        when done. Rescan scans a folder whatever its fingerprint says."""
        folders = [(Path(f["path"]), f.get("game") or None) for f in self.config.game_folders]
        if not folders:
            return None

        def run(job: Job):
            lib = Library()
            snaps: dict[Path, Snapshot] = {}
            for path, game in folders:
                if not path.is_dir():
                    lib.roots[path] = game or path.name
                    lib.notes[path] = [f"This folder isn't there any more: {path}"]
                    continue
                snap = Snapshot.load(self.snapshots, path, game, __version__)
                if snap is not None:
                    snaps[path] = snap
                    lib.add_scanned(path, snap.game, snap.found, snap.notes, snap.configs)
                else:
                    lib.roots[path] = game or path.name  # listed in order, filled in when scanned below
            with self.lock:
                self.library.merge(lib)  # keeps a folder added while this ran
            scanned = []
            for i, (path, game) in enumerate(folders):
                if not path.is_dir():
                    continue
                snap = snaps.get(path)
                job.report(i / len(folders), f"Checking {path.name}")
                if snap is not None and snap.unchanged():
                    job.report(i / len(folders), f"Getting {path.name} ready")
                    snap.kept.restore(path)  # listed already: nothing to scan
                    if not self.index.file(snap.game).is_file():
                        scanned.append(snap.game)
                else:
                    job.report(i / len(folders), f"Reading {path.name}")
                    one = Library()
                    self._scan_folder(one, path, game, job)
                    with self.lock:
                        self.library.merge(one)
                    scanned.append(one.roots.get(path, game or path.name))
                if _is_under(path, self.config.library_folder) and collect.read_manifest(path) is None:
                    collect.write_manifest(path, game or path.name)  # collected before version 0.5.1
            job.report(0.99, "Writing the library index")
            self._write_indexes(scanned)  # a game's index follows its folders, written when one was scanned
            self._start_stats()
            with self.lock:
                self.collect_plans.clear()
                return {"games": len(self.library.games()), "models": len(self.library.entries)}

        return self._scan_job("Reading game folders", run, stoppable=False)  # the library would be left half read

    def _scan_folder(self, lib: Library, path: Path, game: str | None, job: Job | None = None,
                     reuse: bool = False) -> None:
        """Scan one folder into ``lib``, and keep what was found for the next start. ``reuse``: when the folder
        hasn't changed since its last scan was kept (a game read to open one model from, then added), use that."""
        if reuse:
            snap = Snapshot.load(self.snapshots, path, game, __version__)
            if snap is not None and snap.unchanged():
                snap.kept.restore(path)
                lib.add_scanned(path, snap.game, snap.found, snap.notes, snap.configs)
                lib.kept[path] = snap.kept
                return
        report = (lambda i, name: job.report(job.progress, name if i < 0 else f"{i:,} files: {name}")) if job else None
        found = lib.add_root(path, game, report)
        g = lib.roots[path]
        kept = lib.kept.get(path)
        if kept is not None and kept.names:
            self._keep_game_names(g, kept.names)
        Snapshot(path, g, found, lib.notes.get(path, []), lib.found_configs.get(path, []), __version__,
                 lib.kept.get(path)).save(self.snapshots)

    def _scan_job(self, label: str, fn: Callable[[Job], Any], stoppable: bool = True) -> Job:
        with self.lock:
            self.scanning += 1

        def run(job: Job):
            try:
                return fn(job)
            finally:
                with self.lock:
                    self.scanning -= 1

        return self.jobs.start(label, run, stoppable)

    def cmd_overview(self, args: dict) -> dict:
        with self.lock:
            games = self.library.overview(bool(args.get("lod")))
        for g in games:
            for f in g["folders"]:
                f["collected"] = self._is_collection(Path(f["path"]))
                f["packed"] = self._packed(Path(f["path"]), g["name"]) if not f["collected"] else None
            originals = self._originals_summary(g["name"])
            if originals is not None:
                g["originals"] = originals
        return {"scanning": self.scanning > 0, "games": games, "total": sum(g["count"] for g in games)}

    def cmd_game_installs(self, args: dict) -> dict:
        """Where the games Dark STL reads are installed on this computer (Steam, Epic, GOG, Battle.net,
        Rockstar, Xbox...), for the add-folder dialog to suggest. Only folders that exist; ``added`` marks
        ones already in the library."""
        from .. import installs

        games = [g for g in known_games() if g != OTHER_MODELS]
        with self.lock:
            roots = dict(self.library.roots)
        out = []
        for found in installs.find_cached(games):
            path = Path(found["path"])
            outer, _inner = folder_relation(path, roots)
            out.append({**found, "added": path in roots or outer is not None})
        return {"installs": out}

    def cmd_folder_check(self, args: dict) -> dict:
        raw = str(args.get("path") or "").strip().strip('"')
        if not raw:
            raise AppError("Choose a folder first.")
        path = Path(os.path.abspath(os.path.expanduser(raw)))
        with self.lock:
            roots = dict(self.library.roots)
        outer, inner = folder_relation(path, roots)
        found = collect.collections_in(path) if path.is_dir() else []
        own = next((data for p, data in found if p == path), None)  # a game's folder of collected files
        game = own["game"] if own else detect_game(path) if path.is_dir() and not found else None
        below = []
        if path.is_dir() and not found and not outer and not own:  # a folder of several games (steamapps\common)
            from ..installs import games_below

            below = games_below(path, detect_game, skip=roots)
            if len({b["game"] for b in below}) < 2 and not (len(below) == 1 and not game):
                below = []  # one game's own folders (chr, parts...), not several games
        if below and len(below) > 1:
            game = None  # several games, whatever the first one's files make the whole folder look like
        unreal = None
        if path.is_dir() and not found and not game and not outer and len(below) < 2:  # an Unreal game no profile names
            from ..importers.unreal.catalog import probe
            try:
                unreal = probe(path)
            except OSError:
                unreal = None
        chosen = str(args.get("game") or "").strip()
        from ..installs import EXPECTED

        mismatch = None
        if chosen and path.is_dir() and not found and len(below) < 2 and chosen != game:
            if game:
                mismatch = f"This folder looks like {game}, not {chosen}."
            elif chosen in EXPECTED and not (len(below) == 1 and below[0]["game"] == chosen):
                mismatch = (f"This doesn't look like {chosen}'s folder: Dark STL expected {EXPECTED[chosen]}. "
                            "Check the folder, or add it anyway if it holds files you extracted.")
        return {"path": str(path), "exists": path.is_dir(), "game": game, "unreal": unreal,
                "below": below, "mismatch": mismatch, "expected": EXPECTED.get(chosen or game or ""),
                "games": known_games(), "added": path in roots, "inside": str(outer) if outer else None,
                "inside_game": roots.get(outer) if outer else None, "contains": [str(p) for p in inner],
                "collection": _collection_json(path, own) if own else None,
                "collections": [] if own else [_collection_json(p, d) for p, d in found],  # a whole library folder
                "collection_root": str(path.parent if own else path) if found else None,  # its library folder
                "library_dir": str(self.config.library_folder),
                "library_has_files": bool(collect.collections_in(self.config.library_folder))}

    def cmd_folder_add(self, args: dict) -> dict:
        check = self.cmd_folder_check(args)
        path = Path(check["path"])
        if not check["exists"]:
            raise AppError(f"There is no folder at {path}")
        if check["inside"]:
            raise AppError(f"That folder is already in the library, as part of {check['inside_game']} "
                           f"({check['inside']}).")
        if args.get("library"):  # collect into this library folder from now on
            self.config.library_dir = str(path.parent if check["collection"] else path)
            self.config.save()
        if check["collections"]:  # a whole library folder: each game's folder in it
            with self.lock:
                added = dict(self.library.roots)
            todo = [(Path(c["path"]), c["game"]) for c in check["collections"]
                    if Path(c["path"]) not in added and not folder_relation(Path(c["path"]), added)[0]]
            if not todo:
                raise AppError("Every game in that folder is in the library already.")
            return {"job": self._scan(todo, None, f"Reading collected files in {path.name}").id}
        if args.get("split") and len(check["below"]) > 1:  # several games: each its own
            todo = [(Path(b["path"]), b["game"]) for b in check["below"]]
            return {"job": self._scan(todo, None, f"Scanning {len(todo)} games in {path.name}").id}
        game = str(args.get("game") or check["game"] or path.name).strip()
        written = self._add_unreal_profile(game, check["unreal"]) if check.get("unreal") and not check["game"] else None
        if written is None:
            return {"job": self._scan([(path, game)], None, f"Scanning {path.name}").id}

        def scan_kept_if_found(job: Job) -> dict:
            """The scan, with the profile written for it kept only when it found models (a scan that failed, was
            stopped or found nothing takes it away again, so a wrong guess doesn't stay in the settings folder)."""
            try:
                out = self._scan_into(job, [(path, game)])
            except BaseException:
                self._drop_made_profile(game)
                raise
            with self.lock:
                found = any(e.game == game for e in self.library.entries)
            if not found:
                self._drop_made_profile(game)
            return out

        return {"job": self._scan_job(f"Scanning {path.name}", scan_kept_if_found).id}

    def _add_unreal_profile(self, game: str, info: dict) -> Path | None:
        """A game profile in the settings folder for an Unreal game no profile named, added as ``game``, so its
        folder is recognised from now on (and its sorting can be changed in the file); its path. Nothing when a
        profile names the game already (or another importer reads it)."""
        from ..importers import profiles
        from ..importers.unreal.catalog import new_profile

        if game in known_games() or profiles.get(game) is not None:
            return None
        try:
            return profiles.write_user_profile(new_profile(game, info))
        except OSError:
            logging.getLogger(__name__).warning("Couldn't write a game profile for %s", game, exc_info=True)
            return None

    def _drop_made_profile(self, game: str) -> None:
        """Take away the profile Dark STL wrote for ``game`` when its folder was added (one the user wrote or
        changed by hand is kept: it no longer says Dark STL made it)."""
        from ..importers import profiles

        prof = profiles.get(game)
        if prof is None or prof.shipped or prof.source is None or not prof.data.get("made_by_dark_stl"):
            return
        try:
            prof.source.unlink()
            log.info("Removed the game profile made for %s (%s)", game, prof.source)
        except OSError:
            log.warning("Couldn't remove the game profile %s", prof.source, exc_info=True)
        profiles.forget()

    def cmd_folder_rescan(self, args: dict) -> dict:
        path = Path(str(args.get("path") or ""))
        with self.lock:
            game = self.library.roots.get(path)
        if game is None:
            raise AppError(f"{path} isn't one of the game folders.")
        if not path.is_dir():
            raise AppError(f"This folder isn't there any more: {path}")
        return {"job": self._scan([(path, game)], None, f"Rescanning {path.name}", redraw=True).id}

    def _scan(self, folders: list[tuple[Path, str]], replace: list[Path] | None, label: str,
              redraw: bool = False) -> Job:
        """Scan folders (each with its game) into the library; ``replace``: folders they take the place of
        (moved); ``redraw`` (a rescan) draws their models' previews again."""
        return self._scan_job(label, lambda job: self._scan_into(job, folders, replace, redraw))

    def _scan_into(self, job: Job, folders: list[tuple[Path, str]], replace: list[Path] | None = None,
                   redraw: bool = False) -> dict:
        """The work of a scan job (see _scan), in ``job``."""
        lib = Library()
        for path, game in folders:
            self._scan_folder(lib, path, game, job, reuse=not redraw and not replace)
        job.check()
        if redraw:
            with self.lock:
                old = [e for e in self.library.entries if any(_is_under(e.path, p) for p, _g in folders)]
            self.thumbs.forget({e.path for e in old} | {e.path for e in lib.entries})
            for e in old + lib.entries:  # sizes and counts are read again too
                self.index.forget(e.game, [e.id])
                self._stats_tried.discard(e.id)
        with self.lock:
            self.collect_plans.clear()
            for old in replace or []:
                self.library.remove_root(old)
            for path, _game in folders:
                for inner in folder_relation(path, self.library.roots)[1]:  # now part of this folder
                    self.library.remove_root(inner)
            self.library.merge(lib)
            self._save_folders()
        self._write_indexes([g for _p, g in folders] + list(lib.roots.values()))
        self._start_stats()
        count = sum(1 for e in lib.entries if not lib.hides(e))  # as the library lists them
        path, game = folders[0]
        return {"game": game, "games": list(dict.fromkeys(g for _p, g in folders)), "path": str(path),
                "count": count, "notes": lib.notes.get(path, []),
                "packed": None if self._is_collection(path) else self._packed(path, game)}

    def cmd_folder_remove(self, args: dict) -> dict:
        path = Path(str(args.get("path") or ""))
        with self.lock:
            if path not in self.library.roots:
                raise AppError(f"{path} isn't one of the game folders.")
            game = self.library.roots[path]
            self.library.remove_root(path)
            self._save_folders()
            others = game in self.library.roots.values()
        if not others:
            self._drop_made_profile(game)  # (a game profile made when its folder was added goes with it)
        from ..importers.borderlands.ue4 import vfs

        vfs.forget(path)  # the containers it kept open, so the game can be uninstalled with the app running
        return {}

    def cmd_folder_set_game(self, args: dict) -> dict:
        path = Path(str(args.get("path") or ""))
        game = str(args.get("game") or "").strip()
        if not game:
            raise AppError("Choose a game.")
        with self.lock:
            if path not in self.library.roots:
                raise AppError(f"{path} isn't one of the game folders.")
            self.library.set_game(path, game)
            self._save_folders()
        return {}

    def _is_collection(self, folder: Path) -> bool:
        """Whether a folder holds copies Dark STL collected (in the library folder, or brought from elsewhere)."""
        return _is_under(folder, self.config.library_folder) or (folder / collect.MANIFEST).is_file()

    def cmd_library_move(self, args: dict) -> dict:
        """Keep collected files in another folder: move what's collected so far there (``move``, the
        default), and list the games from their new place."""
        target = Path(os.path.abspath(os.path.expanduser(str(args.get("path") or "").strip().strip('"'))))
        if not str(args.get("path") or "").strip():
            raise AppError("Choose a folder first.")
        old = self.config.library_folder
        if target == old:
            return {"job": None, "library_dir": str(old)}
        if _is_under(target, old):
            raise AppError(f"Choose a folder outside the one it's in now ({old}).")
        with self.lock:
            moving = [(r, g) for r, g in self.library.roots.items() if _is_under(r, old) and r.is_dir()]
        try:  # the original files kept beside packages (not listed in the library) go with them
            originals = [p for p in old.iterdir() if p.is_dir() and collect.read_originals(p) is not None]
        except OSError:
            originals = []
        if not args.get("move", True) or not (moving or originals):
            self.config.library_dir = str(target)
            self.config.save()
            return {"job": None, "library_dir": str(target)}

        def run(job: Job):
            moved = []
            for i, (root, game) in enumerate(moving):
                job.report(i / len(moving), f"Moving {game}")
                dest = target / root.relative_to(old)
                if not (root / collect.MANIFEST).is_file():
                    collect.write_manifest(root, game)
                collect.move_folder(root, dest)
                moved.append((dest, game))
            for i, folder in enumerate(originals):
                job.report(i / len(originals), f"Moving {folder.name}")
                collect.move_originals(folder, target / folder.name)
            with self.lock:
                self.originals_info.clear()
            self.config.library_dir = str(target)
            self.config.save()
            return self._scan_into(job, moved, [r for r, _g in moving])

        job = self._scan_job(f"Moving collected files to {target.name}", run, stoppable=False)  # half moved: no
        return {"job": job.id, "library_dir": str(target)}

    def _save_folders(self) -> None:
        self.config.game_folders = [{"path": str(p), "game": g} for p, g in self.library.roots.items()]
        self.config.save()

    # ------------------------------------------------------------ unpacking game archives

    @staticmethod
    def _packed(folder: Path, game: str | None) -> dict | None:
        """{"game": ...} when ``folder`` holds a game's packed archives Dark STL can unpack."""
        from ..importers.fromsoft import unpack

        try:
            games = unpack.packed_games(folder)
        except OSError:
            return None
        if not games:
            return None
        return {"game": game if game in games else games[0]}

    def _unpack_args(self, args: dict) -> tuple[Path, str | None, Path]:
        raw = str(args.get("path") or "").strip().strip('"')
        if not raw:
            raise AppError("Choose the game's folder first.")
        path = Path(os.path.abspath(os.path.expanduser(raw)))
        if not path.is_dir():
            raise AppError(f"There is no folder at {path}")
        with self.lock:
            game = self.library.roots.get(path) or str(args.get("game") or "").strip() or None
        packed = self._packed(path, game)
        if packed is None:
            raise AppError(f"There are no game archives to unpack in {path} (Data0.bhd, Data1.bhd, GameDataEbl.bhd, "
                           "dvdbnd0.bhd5 ...). Choose the game's install folder.")
        game = packed["game"]
        dest_raw = str(args.get("dest") or "").strip().strip('"')
        dest = Path(os.path.abspath(os.path.expanduser(dest_raw))) if dest_raw else \
            self.config.library_folder / collect._folder_name(game)
        if _is_under(dest, path):
            raise AppError("Choose a folder outside the game's folder: Dark STL doesn't change the game's files.")
        return path, game, dest

    def _unpack_plan(self, path: Path, game: str | None, dest: Path, job: Job):
        from ..importers.fromsoft import unpack

        try:
            plan = unpack.plan(path, dest, game, self.cache / "archives", filelists_dir(), job.report)
        except FormatError as exc:
            raise AppError(str(exc)) from None
        with self.lock:
            self.unpack_plans[(path, dest)] = plan
            while len(self.unpack_plans) > 3:
                self.unpack_plans.pop(next(iter(self.unpack_plans)))
        return plan

    def cmd_unpack_plan(self, args: dict) -> dict:
        """What unpacking a game folder's archives would write, by group (a job: the first time, reading the
        archives' encrypted headers takes a while)."""
        path, game, dest = self._unpack_args(args)

        def run(job: Job):
            out = self._unpack_plan(path, game, dest, job).summary()
            out["path"] = str(path)
            out["default_dest"] = str(self.config.library_folder / collect._folder_name(out["game"]))
            return out

        return {"job": self.jobs.start(f"Reading {game}'s archives", run, stoppable=True).id}

    def cmd_unpack_run(self, args: dict) -> dict:
        """Unpack the chosen groups of a game folder's archives into ``dest`` (the app's library by default)
        and list the models from there."""
        from ..importers.fromsoft import unpack

        path, game, dest = self._unpack_args(args)
        known = {g.id for g in unpack.GROUPS}
        groups = [str(g) for g in args.get("groups") or [] if str(g) in known]
        if not groups:
            raise AppError("Choose what to unpack: characters, weapons and armour, objects or map pieces.")
        with self.lock:
            plan = self.unpack_plans.get((path, dest))

        def run(job: Job):
            p = plan or self._unpack_plan(path, game, dest, job)
            result = unpack.run(p, groups, job.report)
            collect.write_manifest(dest, p.game, sources=[str(path)])
            job.report(1.0, f"Reading {dest.name}")
            lib = Library()
            lib.add_root(dest, p.game)
            self.thumbs.forget({e.path for e in lib.entries})
            with self.lock:
                for inner in folder_relation(dest, self.library.roots)[1]:
                    self.library.remove_root(inner)
                self.library.merge(lib)
                self._save_folders()
                self.unpack_plans.pop((path, dest), None)
            result["count"] = sum(1 for e in lib.entries if not lib.hides(e))
            return result

        return {"job": self._scan_job(f"Unpacking {game}", run).id}

    def cmd_filelists(self, args: dict) -> dict:
        """The file lists unpacking names files with: bundled ones and those downloaded from Settings."""
        from ..importers.fromsoft import unpack

        return {"folder": str(filelists_dir()), "games": unpack.lists_status(filelists_dir()),
                "source": unpack.DOWNLOAD_PAGE}

    def cmd_filelists_download(self, args: dict) -> dict:
        """Download UXM Selective Unpacker's newer file lists (all games, or ``games``) into the settings folder."""
        from ..importers.fromsoft import unpack

        games = [str(g) for g in args.get("games") or []] or None

        def run(job: Job):
            out = unpack.download_lists(filelists_dir(), games, job.report)
            if not out["downloaded"]:
                raise AppError("Couldn't download the file lists: " + "; ".join(out["failed"][:3]))
            with self.lock:
                self.unpack_plans.clear()
            return out

        return {"job": self.jobs.start("Downloading file lists", run, stoppable=False).id}

    # ------------------------------------------------------------ collecting into the app's library

    COLLECT_ARGS = ("ids", "game", "category", "group", "q", "lod", "textures", "animations", "player_animations",
                    "lod_copies", "extras", "packages", "originals")
    KEEP_PLAN_SECONDS = 600  # a plan worked out for the Collect dialog is used by its Copy button

    def _plan_key(self, args: dict) -> str:
        return json.dumps({k: args.get(k) for k in self.COLLECT_ARGS}, sort_keys=True, default=str)

    def _collect_plan(self, args: dict, job: Job | None = None) -> collect.Plan:
        """What collecting the chosen models (``ids``, ``paths``, or a game/category/group/search) would copy.
        Reading every model of a game for the textures it takes from elsewhere takes a while, so a plan is
        kept for a few minutes, and ``job`` reports how far it has got (and can stop it)."""
        key = self._plan_key(args)
        with self.lock:
            kept = self.collect_plans.get(key)
        if kept is not None and time.time() - kept[0] < self.KEEP_PLAN_SECONDS:
            return kept[1]
        with self.thumbs.foreground():  # previews wait: this is what the user is waiting for
            plan = self._make_collect_plan(args, job)
        with self.lock:
            self.collect_plans[key] = (time.time(), plan)
            while len(self.collect_plans) > 4:
                self.collect_plans.popitem(last=False)
        return plan

    def _chosen_entries(self, args: dict) -> tuple[list[CatalogEntry], list[Path]]:
        """The models Collect is asked for (``ids``, or a game/category/group/search), leaving out those that
        are copies already, and every game folder in the library."""
        from ..importers import importer_for
        from ..importers.fromsoft.files import file_stem

        with self.lock:
            entries: list[CatalogEntry] = []
            for model_id in args.get("ids") or []:
                e = self._entry(str(model_id))
                if e is None and str(model_id) in self.opened:
                    p = self.opened[str(model_id)]
                    e = CatalogEntry(str(args.get("game") or self.opened_game.get(str(model_id)) or detect_game(p.parent)
                                         or "Other models"), "Models", "",
                                     file_stem(p.name), p.name, p, importer_for(p).key, packed=True)
                if e is not None:
                    entries.append(e)
            if not args.get("ids") and args.get("game"):
                # keeping the original files: the game's own copy of each model, whether written as a package or not
                originals = bool(args.get("keep_originals") or args.get("originals"))
                entries = self.library.query(str(args["game"]), args.get("category") or None, args.get("group") or None,
                                             str(args.get("q") or ""), bool(args.get("lod")), copies=not originals)
            roots = [r for r, g in self.library.roots.items()]
        entries = [e for e in entries if not self._is_collection(self.library.root_of(e) or e.path.parent)]
        return entries, roots

    def _make_collect_plan(self, args: dict, job: Job | None) -> collect.Plan:
        from ..importers import importer_for

        entries, roots = self._chosen_entries(args)
        found_configs = [e.config for e in entries if e.config is not None]
        entries, variants = self._expand_configs(entries)
        if not entries:
            raise AppError("Nothing to collect: choose a model, a kind or a game.")
        games = sorted({e.game for e in entries})
        if len(games) > 1:
            raise AppError("Collect one game at a time.")
        options = collect.CollectOptions(textures=bool(args.get("textures", True)),
                                         animations=bool(args.get("animations", True)),
                                         player_animations=bool(args.get("player_animations", False)),
                                         lod=bool(args.get("lod_copies", False)), extras=bool(args.get("extras", True)))
        importers = {e.importer or importer_for(e.path).key for e in entries}
        from ..importers import IMPORTERS

        by_key = {imp.key: imp for imp in IMPORTERS}

        def related(e: CatalogEntry) -> list[collect.RelatedFile]:
            imp = by_key.get(e.importer) or importer_for(e.path)
            out = list(imp.related_files(e.path, options.textures, options.animations, options.lod))
            if imp.record_reads:
                out += self._reads(imp, e.path, variants.get(e.path, {None}), options)
            return out

        def extras(root: Path) -> list[collect.RelatedFile]:
            return [f for key in importers for f in by_key[key].shared_files(root, games[0], options.player_animations)]

        game_roots = [r for r in roots if self.library.roots.get(r) == games[0]]
        for e in entries:  # a model opened from a game that isn't in the library: its folder there
            peek_lib = self._peek_lib_of(e) if self.library.find(e.id) is None else None
            game_roots += [r for r in (peek_lib.roots if peek_lib else ()) if r not in game_roots]
        progress = None
        if job is not None:
            n = len(entries)
            progress = lambda i, name: job.report(i / max(n, 1), f"Reading model {i + 1:,} of {n:,}: {name}")  # noqa: E731
        folder = collect.originals_folder(self.config.library_folder, games[0]) if args.get("originals") else None
        return collect.plan(self.config.library_folder, games[0], entries, game_roots, options, related, extras,
                            progress, found_configs, folder)

    def _expand_configs(self, entries: list[CatalogEntry]) -> tuple[list[CatalogEntry], dict[Path, set]]:
        """A configurable model stands for its base and every part that fits it. Also returns, for each file,
        the variants to open it as (a gun skin is a variant of its part definitions' package)."""
        import dataclasses

        with self.lock:
            by_path = {e.path: e for e in self.library.entries}
        out: dict[Path, CatalogEntry] = {}
        variants: dict[Path, set] = {}
        for e in entries:
            if e.config is None:
                out.setdefault(e.path, e)
                variants.setdefault(e.path, set()).add(None)
                continue
            refs = [e.config.base] + [o.model for s in e.config.slots for o in s.options]
            for r in refs:
                p = Path(r.file)
                out.setdefault(p, by_path.get(p) or dataclasses.replace(e, stem=p.stem, label=p.stem, path=p, config=None))
                variants.setdefault(p, set()).add(r.variant or None)
        return list(out.values()), variants

    MAX_RECORDED_VARIANTS = 64

    def _reads(self, imp, path: Path, variants: set, options: collect.CollectOptions) -> list[collect.RelatedFile]:
        """What opening the model at ``path`` (as each of ``variants``, and each model the file holds) reads:
        every file and archive piece, so that a collected copy works without the game (see darkstl.access)."""
        from .. import access

        want = set(variants)
        if None in want:
            try:
                want |= set(imp.variants(path)[:self.MAX_RECORDED_VARIANTS])
            except Exception:  # noqa: BLE001 - a file that can't be listed is opened as it is
                pass
        rec = access.Recorder()
        with access.recording(rec):
            for v in sorted(want, key=lambda v: (v is not None, str(v))):
                try:
                    imp.load(path, v, tuple(self.config.texture_dirs))
                except Exception:  # noqa: BLE001 - a model that doesn't open still has its own files copied
                    log.debug("Collect: %s (%s) didn't open", path, v, exc_info=True)
        out = [collect.RelatedFile(p, kind) for p, kind in rec.files.items()
               if p.is_file() and (options.textures or kind != "texture")]
        out += [collect.RelatedFile(m.source, m.kind, m.save_as, m.extract, m.size) for m in rec.members.values()
                if options.textures or m.kind != "texture"]
        return out

    def cmd_collect_plan(self, args: dict) -> dict:
        """What collecting would copy. With ``job``, worked out in a job (stoppable, with progress), whose
        result is the summary: the page asks this way, as a whole game can take minutes. With ``packages``,
        what importing the models as model packages would write instead."""
        if args.get("packages"):
            summary = self._package_plan(args)
            if args.get("all_textures") or args.get("keep_originals"):
                def plan(job: Job | None) -> dict:
                    out = dict(summary)
                    if args.get("keep_originals") and summary["models"]:  # the original files to keep beside them
                        out["originals"] = self._collect_plan(self._originals_args(args), job).summary()
                    if args.get("all_textures"):  # and every texture of the game: listed, and a sample measured
                        out["textures"] = self._texture_plan(summary["game"], job)
                    return out

                if not args.get("job"):
                    return plan(None)
                label = (f"Listing the textures of {summary['game']}" if args.get("all_textures")
                         else f"Working out which original files of {summary['game']} to keep")
                return {"job": self.jobs.start(label, plan, stoppable=True).id}
            if not args.get("job"):
                return summary
            return {"job": self.jobs.start("Listing the models to import", lambda job: summary).id}
        if not args.get("job"):
            return self._collect_plan(args).summary()
        label = f"Working out what to copy from {args.get('game') or 'the game'}"
        return {"job": self.jobs.start(label, lambda job: self._collect_plan(args, job).summary(), stoppable=True).id}

    def cmd_collect_run(self, args: dict) -> dict:
        """Copy the chosen models' files into the app's library and list them from there (with ``packages``,
        write each as a model package instead)."""
        if args.get("packages"):
            return self._package_run(args)
        plan = self._collect_plan(args)

        def run(job: Job):
            with self.lock:
                self.collect_plans.clear()  # what is there now has changed
            result = collect.run(plan, job.report)
            folder = plan.folder
            if folder.is_dir():
                job.report(1.0, f"Reading {folder.name}")
                lib = Library()
                lib.add_root(folder, plan.game)
                with self.lock:
                    self.library.merge(lib)
                    self._save_folders()
                result["count"] = len(lib.entries)
            return result

        return {"job": self._scan_job(f"Collecting {len(plan.models)} model{'s' if len(plan.models) != 1 else ''} "
                                      f"from {plan.game}", run).id}

    # ------------------------------------------------------------ one model's files, for review

    def _review_entry(self, args: dict) -> CatalogEntry:
        """The model whose files are exported for review: a library model, or a file opened on its own."""
        from ..importers import importer_for
        from ..importers.fromsoft.files import file_stem

        model_id = str(args.get("id") or "")
        e = self._entry(model_id)
        if e is None and model_id in self.opened:
            p = self.opened[model_id]
            e = CatalogEntry(detect_game(p.parent) or "Other models", "Models", "", file_stem(p.name), p.name, p,
                             importer_for(p).key, packed=True)
        if e is None:
            raise AppError("That model isn't in the library any more.")
        return e

    def _review_roots(self, entry: CatalogEntry) -> list[Path]:
        """The game folders a model's files are laid out below (its game's, and the one it is in)."""
        with self.lock:
            roots = [r for r, g in self.library.roots.items() if g == entry.game]
            own = self.library.root_of(entry)
        if own is not None and own not in roots:
            roots.append(own)
        return roots

    def _review_plan(self, args: dict, job: Job | None = None) -> tuple[collect.Plan, CatalogEntry]:
        """The files exporting a model for review puts in the zip: what Collect would copy for it (textures and
        animations as asked), without game-wide libraries."""
        import tempfile
        import uuid

        from .. import review
        from ..importers import IMPORTERS, importer_for

        entry = self._review_entry(args)
        entries, variants = self._expand_configs([entry])
        options = collect.CollectOptions(textures=bool(args.get("textures", True)),
                                         animations=bool(args.get("animations", True)), extras=True)
        by_key = {imp.key: imp for imp in IMPORTERS}
        importers = {e.importer or importer_for(e.path).key for e in entries}

        def related(e: CatalogEntry) -> list[collect.RelatedFile]:
            imp = by_key.get(e.importer) or importer_for(e.path)
            out = list(imp.related_files(e.path, options.textures, options.animations, options.lod))
            if imp.record_reads:
                out += self._reads(imp, e.path, variants.get(e.path, {None}), options)
            return [f for f in out if review.keep(f)]

        def extras(root: Path) -> list[collect.RelatedFile]:
            return [f for key in importers if key in by_key for f in by_key[key].shared_files(root, entry.game)
                    if review.keep(f)]

        roots = self._review_roots(entry)
        progress = (lambda i, name: job.report(0.0, f"Reading {name}")) if job is not None else None  # noqa: E731
        nowhere = Path(tempfile.gettempdir()) / f"darkstl-review-{uuid.uuid4().hex}"  # never written: nothing is there
        with self.thumbs.foreground():
            plan = collect.plan(nowhere, entry.game, entries, roots, options, related, extras, progress)
        return plan, entry

    def cmd_model_files_plan(self, args: dict) -> dict:
        """What exporting a model's files for review would put in the zip (worked out in a job with ``job``)."""
        def summary(job: Job | None) -> dict:
            plan, entry = self._review_plan(args, job)
            s = plan.summary()
            name = f"{_safe_name(entry.label or entry.stem)} - model files.zip"
            return {**s, "name": name, "dest": str(Path(self.config.export_folder) / name),
                    "configurable": entry.config is not None}

        if not args.get("job"):
            return summary(None)
        return {"job": self.jobs.start("Working out which files to export", summary, stoppable=True).id}

    def cmd_model_files_export(self, args: dict) -> dict:
        """Write a model's files into a zip in the export folder, to send for review: with ``game_files`` (the
        default) the game's own files it is read from, with ``package`` the model package Dark STL imports it
        as; either way a report of what Dark STL made of it and what it logged."""
        import shutil
        import tempfile

        from .. import review
        from ..importers import IMPORTERS, importer_for

        entry = self._review_entry(args)
        variant = str(args["variant"]) if args.get("variant") else None
        game_files = bool(args.get("game_files", True))
        as_package = bool(args.get("package", False))
        if not game_files and not as_package:
            raise AppError("Choose the game's files, the model package, or both.")
        folder = Path(args.get("folder") or self.config.export_folder)
        dest = _free_name(folder / f"{_safe_name(entry.label or entry.stem)} - model files.zip")

        def run(job: Job):
            job.report(0.0, "Opening the model")
            imp = next((i for i in IMPORTERS if i.key == entry.importer), None) or importer_for(entry.path)
            work = Path(tempfile.mkdtemp(prefix="darkstl-review-"))
            folders: list[tuple[Path, str]] = []
            out = {"export": review.header(entry_json(entry), variant)}
            try:
                with review.capture_log() as lines:
                    try:
                        model = imp.load(entry.path, variant, tuple(self.config.texture_dirs))
                        out["model"] = review.model_report(model)
                    except Exception as exc:  # noqa: BLE001 - a model that doesn't open is what's to be reviewed
                        log.warning("Review: %s didn't open", entry.path, exc_info=True)
                        out["model"] = review.model_report(None, f"{type(exc).__name__}: {exc}")
                    plan = None
                    if game_files:
                        job.report(0.05, "Working out which files to add")
                        plan, _ = self._review_plan(args, job)
                    try:
                        listed = [f.target.relative_to(plan.folder).as_posix() for f in plan.files] if plan else []
                        out["game"] = imp.review_info(entry.path, listed)
                    except Exception as exc:  # noqa: BLE001 - only for the report
                        out["game"] = {"error": f"{type(exc).__name__}: {exc}"}
                    if as_package:
                        job.check()
                        job.report(0.1, "Writing the model package")
                        out["package"] = self._review_package(entry, imp, work, bool(args.get("animations", True)), job)
                        if out["package"].get("folder"):
                            folders.append((Path(out["package"]["folder"]), Path(out["package"]["folder"]).name))
                return review.write(plan, dest, out, lines, lambda f, m: job.report(0.3 + 0.7 * f, m), folders)
            finally:
                shutil.rmtree(work, ignore_errors=True)

        return {"job": self.jobs.start(f"Exporting {entry.label or entry.stem}'s files", run, stoppable=True).id}

    def _review_package(self, entry: CatalogEntry, imp, work: Path, animations: bool, job: Job) -> dict:
        """Write ``entry`` as the model package Dark STL imports it as, into a packages folder below ``work``."""
        if entry.config is not None:
            return {"error": "A configurable model is kept as its parts' packages: export one of its parts instead."}
        root = work / collect.packages_folder(Path("."), entry.game).name
        try:
            store = package.AssetStore(root)
            variants = imp.variants(entry.path)[:self.MAX_PACKAGE_VARIANTS] or [None]
            models = []
            for v in variants:
                job.check()
                models.append(imp.load(entry.path, v, tuple(self.config.texture_dirs)))
            rel = collect.relative_path(entry.path, self._review_roots(entry)).as_posix()
            options = package.WriteOptions(animations=animations,
                                           progress=lambda m: job.report(0.2, f"Writing the model package: {m}"))
            package.write_package(root, entry, rel, models, store, options)
            store.save()
            collect.write_manifest(root, entry.game, [entry.stem], packages=True)
            return {"folder": str(root), "models": len(models)}
        except Stopped:
            raise
        except Exception as exc:  # noqa: BLE001 - the game's files and the report are still worth sending
            log.warning("Review: %s couldn't be written as a package", entry.path, exc_info=True)
            return {"error": f"{type(exc).__name__}: {exc}"}

    # ------------------------------------------------------------ importing as model packages

    MAX_PACKAGE_VARIANTS = 64

    def _package_choice(self, args: dict) -> tuple[str, list[CatalogEntry], list[CatalogEntry], list[Path], Path]:
        """The game, the models to write as packages, the configurable models (collected as game files, as
        packages don't hold configurations yet), the game's folders and where its packages go."""
        entries, roots = self._chosen_entries(args)
        if not entries and args.get("game") and not args.get("ids"):  # every model of it imported (or collected)
            game = str(args["game"])
            with self.lock:
                roots = [r for r, g in self.library.roots.items() if g == game]
            if roots:  # (its textures may still be kept: all_textures)
                return game, [], [], roots, collect.packages_folder(self.config.library_folder, game)
        if not entries:
            raise AppError("Nothing to collect: choose a model, a kind or a game.")
        games = sorted({e.game for e in entries})
        if len(games) > 1:
            raise AppError("Import one game at a time.")
        game = games[0]
        plain = [e for e in entries if e.config is None]
        configurable = [e for e in entries if e.config is not None]
        with self.lock:
            game_roots = [r for r in roots if self.library.roots.get(r) == game]
        return game, plain, configurable, game_roots, collect.packages_folder(self.config.library_folder, game)

    @staticmethod
    def _package_present(root: Path, rel: str, source: Path, version: int = 1) -> bool:
        """Whether the game file's package is written, since the file last changed, by an importer as new as
        ``version`` (see Importer.package_version)."""
        index = package.package_folder(root, rel) / package.INDEX
        changed = _changed_at(source)
        try:
            if changed is None or index.stat().st_mtime < changed:
                return False
        except OSError:
            return False
        if version <= 1:
            return True
        try:
            return int(package.read_index(index).get("importer_version") or 1) >= version
        except (FormatError, ValueError, TypeError):
            return False

    @staticmethod
    def _package_version(e: CatalogEntry) -> int:
        return package.importer_version(e.importer)

    def _package_plan(self, args: dict) -> dict:
        game, plain, configurable, roots, root = self._package_choice(args)
        present = sum(1 for e in plain if self._package_present(root, collect.relative_path(e.path, roots).as_posix(),
                                                                  e.path, self._package_version(e)))
        return {"game": game, "folder": str(root), "packages": True, "models": len(plain) + len(configurable),
                "to_write": len(plain) - present, "present": present, "configurable": len(configurable),
                "files": 0, "bytes": 0, "to_copy": len(plain) - present, "kinds": {}}

    def _texture_roots(self, game: str) -> list[Path]:
        """The folders of ``game`` whose importers list its textures: not its model packages' (their textures
        are the asset store's)."""
        store = self._store_root(game)
        with self.lock:
            return [r for r, g in self.library.roots.items() if g == game and not _is_under(r, store)]

    def _texture_plan(self, game: str, job: Job | None) -> dict:
        """What keeping every texture of ``game`` in its asset store would add: the textures its folders hold,
        those stored already, and the size of the rest, estimated from a sample."""
        from .. import game_textures
        from ..importers import IMPORTERS

        if job is not None:
            job.report(0.0, f"Listing the textures of {game}")
        found = game_textures.listed(self._texture_roots(game), list(IMPORTERS))
        todo = game_textures.missing(package.AssetStore(self._store_root(game)), found)
        if job is not None:
            job.check()
            job.report(0.5, f"Measuring a sample of the {len(todo):,} textures to keep")
        size = game_textures.estimate(todo, job.check if job is not None else None)
        return {"listed": len(found), "present": len(found) - len(todo), "to_store": len(todo), **size}

    def _keep_textures(self, game: str, store: "package.AssetStore", job: Job) -> dict:
        """Store every texture of ``game`` that isn't in its asset store yet."""
        from .. import game_textures
        from ..importers import IMPORTERS

        job.report(0.0, f"Listing the textures of {game}")
        found = game_textures.listed(self._texture_roots(game), list(IMPORTERS))
        todo = game_textures.missing(store, found)
        n = len(todo)

        def report(i: int, name: str) -> None:
            job.report(i / max(n, 1), f"Keeping the textures of {game} ({i:,} of {n:,}): {name}")

        try:
            stored, failed = game_textures.keep(store, todo, report, job.check)
        finally:
            with self.lock:
                self.texture_lists.pop(game, None)  # the picker lists them as stored now
        return {"listed": len(found), "stored": stored, "present": len(found) - n, "failed": failed[:20],
                "failures": len(failed)}

    @staticmethod
    def _config_refs(config) -> list:
        return [config.base] + [o.model for s in config.slots for o in s.options]

    def _package_configurable(self, configurable: list[CatalogEntry], roots: list[Path], root: Path,
                              store: "package.AssetStore", options: "package.WriteOptions", job: "Job",
                              done: set[Path], again: bool, failed: list[str],
                              rel_of: Callable[[Path], str] | None = None,
                              listed: dict | None = None) -> tuple[list, list, int]:
        """Import configurable models as packages: their base, every part and every paint written as a package
        (with the models of the file the configurations name), and the configurations kept in the packages'
        folder (``collected.darkstl-configs.json``, naming each file by its path in the game). A paint mixed
        for each part it goes on (a Borderlands 2 skin) is kept as how it mixes (its PaintRecipe), the parts
        with what it's mixed from. One whose paint can't be kept so, or whose files don't open, is left out,
        to be collected as game files. Returns the configurable models imported, those left out, and the
        number of packages written."""
        import dataclasses

        from ..importers import IMPORTERS, importer_for

        by_key = {imp.key: imp for imp in IMPORTERS}
        if rel_of is None:
            rel_of = lambda path: collect.relative_path(path, roots).as_posix()  # noqa: E731
        if listed is not None:
            entries = listed
        else:
            with self.lock:
                entries = {e.path: e for e in self.library.entries}
        # per file, the models the configurations name: the name each is kept under in the file's package ->
        # the variant to load it as (a Borderlands 2 skin's says which game file holds it: ``...|<file>``,
        # which the package doesn't need)
        wanted: dict[Path, dict] = {}
        for e in configurable:
            for r in self._config_refs(e.config):
                if not package.is_package_index(Path(r.file)):  # a package already (a combined model's part)
                    wanted.setdefault(Path(r.file), {}).setdefault(self._kept_variant(r.variant), r.variant or None)
        loaded: dict[Path, list[SourceModel]] = {}
        own: dict[Path, set] = {}  # the models each file lists itself (a plain model's package holds those)
        unusable: set[Path] = set()  # a paint that can't be kept, or a file that doesn't open
        n = len(wanted)
        for i, (path, variants) in enumerate(wanted.items()):
            job.check()
            job.report(i / max(n, 1), f"Collecting the configurable models' parts ({i + 1:,} of {n:,})")
            entry = entries.get(path)
            imp = (by_key.get(entry.importer) if entry is not None else None) or importer_for(path)
            try:
                listed = list(imp.variants(path)[:self.MAX_PACKAGE_VARIANTS]) or [None]
                own[path] = set(listed) | {None}
                models = []
                extra = sorted(k for k in variants if k is not None and k not in listed)
                for kept, load_as in [(v, v) for v in listed] + [(k, variants[k]) for k in extra]:
                    job.check()
                    m = imp.load(path, load_as, tuple(self.config.texture_dirs))
                    if m.paint_for is not None and m.paint is None:
                        unusable.add(path)
                        break
                    models.append(m if kept is None or m.variant == kept else dataclasses.replace(m, variant=kept))
                loaded[path] = models
            except Stopped:
                raise
            except Exception as exc:  # noqa: BLE001 - its configurations are collected as game files
                log.debug("Import: %s failed", path, exc_info=True)
                failed.append(f"{path.name}: {exc}")
                unusable.add(path)
        packed, raw = [], []
        for e in configurable:
            files = {Path(r.file) for r in self._config_refs(e.config)}
            (raw if files & unusable else packed).append(e)
        written = 0
        need = {Path(r.file): e for e in packed for r in self._config_refs(e.config) if Path(r.file) in wanted}
        for path, owner in need.items():
            rel = rel_of(path)
            entry = entries.get(path)
            version = self._package_version(entry) if entry is not None else 1
            if set(wanted[path]) <= own[path] and (path in done or not again and
                                                   self._package_present(root, rel, path, version)):
                continue  # its package (written with the plain models) holds every model the configurations name
            entry = entry or dataclasses.replace(owner, stem=path.name.split(".")[0], label=path.stem, path=path,
                                                 config=None)
            try:
                package.write_package(root, entry, rel, loaded[path], store, options, set(wanted[path]) - own[path])
                written += 1
            except Stopped:
                raise
            except Exception as exc:  # noqa: BLE001 - one model that won't write doesn't stop the rest
                log.debug("Import: %s failed", path, exc_info=True)
                failed.append(f"{entry.label}: {exc}")
            finally:
                store.save(every=10.0)
        if packed:
            game = packed[0].game
            in_game = {Path(r.file): rel_of(Path(r.file)) for e in packed for r in self._config_refs(e.config)
                       if not package.is_package_index(Path(r.file))}
            kept = [collect.moved_config(self._kept_variants(e.config), in_game, roots, root) for e in packed]
            collect.write_configurations(root, game, kept)
        return packed, raw, written

    @staticmethod
    def _kept_variant(variant: str | None) -> str | None:
        """The name a model a configuration names is kept under in its file's package: a Borderlands 2 skin's
        variant without the game file it's read from (``skin:<package>:<part>|<file>``)."""
        return variant.partition("|")[0] if variant else None

    def _kept_variants(self, config):
        """``config`` naming the models as their packages keep them (see :meth:`_kept_variant`)."""
        import dataclasses

        def ref(r: configs.ModelRef) -> configs.ModelRef:
            return dataclasses.replace(r, variant=self._kept_variant(r.variant))

        slots = [dataclasses.replace(s, options=[dataclasses.replace(o, model=ref(o.model)) for o in s.options])
                 for s in config.slots]
        return dataclasses.replace(config, base=ref(config.base), slots=slots)

    def _list_collected(self, folders: list[tuple[Path, str]]) -> int:
        """Add folders of collected copies or packages (and the game each is of) to the library; the models listed."""
        lib = Library()
        for folder, g in folders:
            if folder.is_dir():
                lib.add_root(folder, g)
        with self.lock:
            self.library.merge(lib)
            self._save_folders()
        return len(lib.entries)

    IMPORT_THREADS = 4

    def _import_each(self, todo: list[tuple], write: Callable, finished: Callable) -> None:
        """``write(entry, rel, importer)`` each of ``todo``, then ``finished(entry, the exception or None)``
        (in this thread). The models of an importer that allows it are written several at once (see
        :attr:`Importer.parallel`): loading leaves Python now and then (decompressing, numpy), and while
        one model waits on its files another is worked on."""
        from concurrent.futures import ThreadPoolExecutor, as_completed

        threads = min(self.IMPORT_THREADS, os.cpu_count() or 1)
        together = [t for t in todo if t[2].parallel] if threads > 1 else []
        alone = [t for t in todo if not (threads > 1 and t[2].parallel)]
        if together:
            with ThreadPoolExecutor(threads, thread_name_prefix="import") as pool:
                futures = {pool.submit(write, *t): t[0] for t in together}
                try:
                    for future in as_completed(futures):
                        exc = future.exception()
                        if isinstance(exc, Stopped):
                            raise exc
                        finished(futures[future], exc)
                except BaseException:
                    for future in futures:
                        future.cancel()
                    raise
        for t in alone:
            try:
                write(*t)
            except Stopped:
                raise
            except Exception as exc:  # noqa: BLE001 - reported by finished
                finished(t[0], exc)
            else:
                finished(t[0], None)

    def _package_run(self, args: dict) -> dict:
        game, plain, configurable, roots, root = self._package_choice(args)
        all_textures = bool(args.get("all_textures"))
        keep_originals = bool(args.get("keep_originals"))
        originals_args = self._originals_args(args)
        with self.lock:  # the plan of the original files to keep, worked out for the dialog (it's cleared next)
            kept_plan = self.collect_plans.get(self._plan_key(originals_args)) if keep_originals else None

        def run(job: Job):
            result = self._write_packages(job, game, plain, configurable, roots, root, args)
            if keep_originals and (plain or configurable):
                plan = None
                if kept_plan is not None and time.time() - kept_plan[0] < self.KEEP_PLAN_SECONDS:
                    plan = kept_plan[1]
                result["originals"] = self._keep_originals(job, game, plain, configurable, roots, originals_args, plan)
            return result

        count = len(plain) + len(configurable)
        label = f"Collecting {count:,} model{'s' if count != 1 else ''} from {game}"
        if all_textures:
            label = f"{label} and its textures" if count else f"Keeping the textures of {game}"
        return {"job": self._scan_job(label, run).id}

    def _write_packages(self, job: Job, game: str, plain: list[CatalogEntry], configurable: list[CatalogEntry],
                        roots: list[Path], root: Path, args: dict, rel_of: Callable[[Path], str] | None = None,
                        listed: dict | None = None, again: bool | None = None, copy_raw: bool = True) -> dict:
        """Write ``plain`` and ``configurable`` (models of ``game``, in its folders ``roots``) as packages below
        ``root``, and list them. ``rel_of(path)``: a model file's path in the game, which names its package (by
        default its path below the folder it's in). ``listed``: the library's entries by file, when the models
        aren't the library's (rebuilding from the original files kept). ``copy_raw``: configurable models that
        can't be packages are collected as game files."""
        from ..importers import IMPORTERS, importer_for

        by_key = {imp.key: imp for imp in IMPORTERS}
        again = bool(args.get("again")) if again is None else again
        all_textures = bool(args.get("all_textures"))
        options = package.WriteOptions(animations=bool(args.get("animations", True)))
        if rel_of is None:
            rel_of = lambda path: collect.relative_path(path, roots).as_posix()  # noqa: E731

        with self.lock:
            self.collect_plans.clear()
        store = package.AssetStore(root)
        size_before = collect.folder_size(root)[1] if root.is_dir() else 0
        written, kept, failed = 0, 0, []
        textures = None  # with all_textures: what keeping every texture of the game did
        done: set[Path] = set()  # files written as packages now
        n = len(plain)
        todo = []
        for e in plain:
            job.check()
            rel = rel_of(e.path)
            if not again and self._package_present(root, rel, e.path, self._package_version(e)):
                kept += 1
            else:
                todo.append((e, rel, by_key.get(e.importer) or importer_for(e.path)))
        seen = [kept]  # models looked at so far, for the progress shown

        def write(e: CatalogEntry, rel: str, imp) -> None:
            job.check()
            job.report(seen[0] / max(n, 1), f"Collecting {e.label} ({seen[0] + 1:,} of {n:,})")
            these = dataclasses.replace(
                options, progress=lambda m: job.report(seen[0] / max(n, 1), f"Collecting {e.label}: {m}"))
            variants = imp.variants(e.path)[:self.MAX_PACKAGE_VARIANTS] or [None]
            models = []
            for v in variants:
                job.check()
                models.append(imp.load(e.path, v, tuple(self.config.texture_dirs)))
            package.write_package(root, e, rel, models, store, these)

        def finished(e: CatalogEntry, exc: BaseException | None) -> None:
            nonlocal written
            seen[0] += 1
            if exc is None:
                written += 1
                done.add(e.path)
            else:  # one model that won't open doesn't stop the rest
                log.debug("Import: %s failed", e.path, exc_info=exc)
                failed.append(f"{e.label}: {exc}")
            store.save(every=10.0)

        with self.thumbs.foreground(), contextlib.ExitStack() as bulk:
            for imp in IMPORTERS:
                bulk.enter_context(imp.bulk())
            try:
                try:
                    self._import_each(todo, write, finished)
                except Stopped:  # what was written so far is kept and listed; importing again carries on
                    if done:
                        collect.write_manifest(root, game, sorted({e.stem for e in plain if e.path in done}),
                                               sorted({str(r) for r in roots}), packages=True)
                        self._list_collected([(root, game)])
                    raise
                collect.write_manifest(root, game, [e.stem for e in plain], sorted({str(r) for r in roots}),
                                       packages=True)
                packed, raw = [], list(configurable)
                if configurable:
                    packed, raw, more = self._package_configurable(configurable, roots, root, store, options, job,
                                                                   done, again, failed, rel_of, listed)
                    written += more
                if all_textures:
                    try:
                        textures = self._keep_textures(game, store, job)
                    except Stopped:  # the models are imported, and the textures kept so far stay
                        self._list_collected([(root, game)])
                        raise
            finally:
                store.save()
        result = {"game": game, "folder": str(root), "models": n, "written": written, "present": kept,
                  "failed": failed[:20], "failures": len(failed),
                  "bytes": max(collect.folder_size(root)[1] - size_before, 0),
                  "copied": written, "configurable": len(configurable), "configurable_packed": len(packed),
                  "textures": textures}
        scanned = [(root, game)]
        if raw and copy_raw:  # a paint that couldn't be kept, or a file that didn't open: copied as game files
            job.report(1.0, "Collecting the configurable models that couldn't be imported")
            plan = self._make_collect_plan({**args, "ids": [e.id for e in raw], "packages": False}, None)
            result["collected"] = collect.run(plan)
            scanned.append((plan.folder, game))
        elif raw:
            result["not_packed"] = [e.label for e in raw][:20]
        job.report(1.0, f"Reading {root.name}")
        result["count"] = self._list_collected(scanned)
        return result

    # ------------------------------------------------------------ the original files kept beside packages

    @staticmethod
    def _originals_args(args: dict) -> dict:
        """The Collect arguments that plan copying the chosen models' original files beside their packages."""
        return {**args, "packages": False, "originals": True, "textures": True, "lod_copies": bool(args.get("lod")),
                "extras": True, "all_textures": None, "keep_originals": None, "again": None, "job": None}

    def _keep_originals(self, job: Job, game: str, plain: list[CatalogEntry], configurable: list[CatalogEntry],
                        roots: list[Path], args: dict, plan: collect.Plan | None) -> dict:
        """Copy the original game files the models just written as packages are read from (everything opening
        them reads, as Collect's Game files does) into the game's originals folder, not listed in the library,
        so its packages can be written again (by a newer importer) once the game is uninstalled. Notes which
        copy each package's game file is."""
        job.report(0.0, "Working out which original game files to keep")
        if plan is None:
            plan = self._make_collect_plan(args, job)
        job.report(0.0, "Keeping the original game files")
        done = collect.run(plan, lambda f, m: job.report(f, f"Keeping the original game files: {m}"), manifest=False,
                           check=job.check)
        files = {}
        for e in plain:
            files[collect.relative_path(e.path, roots).as_posix()] = collect.collected_path(
                e.path, plan.moved, plan.roots, plan.folder)
        for e in configurable:
            for r in self._config_refs(e.config):
                p = Path(r.file)
                if not package.is_package_index(p):
                    files[collect.relative_path(p, roots).as_posix()] = collect.collected_path(
                        p, plan.moved, plan.roots, plan.folder)
        data = collect.write_originals(plan.folder, game, files, sorted({str(r) for r in plan.roots}))
        with self.lock:
            self.originals_info.pop(str(plan.folder), None)
        return {"folder": str(plan.folder), "copied": done["copied"], "bytes": done["bytes"], "present": done["present"],
                "total_bytes": data["bytes"]}

    def _originals_summary(self, game: str) -> dict | None:
        """What is kept of ``game``'s original files beside its packages: {folder, files, bytes, models,
        updated}, or None. Kept per folder until its note changes (the page asks often)."""
        folder = collect.originals_folder(self.config.library_folder, game)
        note = folder / collect.ORIGINALS
        try:
            changed = note.stat().st_mtime
        except OSError:
            return None
        with self.lock:
            known = self.originals_info.get(str(folder))
        if known is not None and known[0] == changed:
            return known[1]
        data = collect.read_originals(folder)
        if data is None:
            return None
        out = {"folder": str(folder), "files": int(data.get("count") or 0), "bytes": int(data.get("bytes") or 0),
               "models": len(data.get("files") or {}), "updated": data.get("updated")}
        with self.lock:
            self.originals_info[str(folder)] = (changed, out)
        return out

    def cmd_originals_info(self, args: dict) -> dict:
        """What is kept of a game's original files beside its packages (``kept`` false when nothing is)."""
        game = str(args.get("game") or "")
        info = self._originals_summary(game)
        return {"game": game, "kept": info is not None, **(info or {}),
                "packages": str(collect.packages_folder(self.config.library_folder, game))}

    def cmd_originals_delete(self, args: dict) -> dict:
        """Delete the original files kept beside a game's packages (once its packages are trusted): the
        packages stay, but can't be written again without the game."""
        game = str(args.get("game") or "")
        folder = collect.originals_folder(self.config.library_folder, game)
        if collect.read_originals(folder) is None:
            raise AppError(f"No original files of {game} are kept.")
        files, size = collect.folder_size(folder)
        import shutil

        shutil.rmtree(folder, ignore_errors=True)
        with self.lock:
            self.originals_info.pop(str(folder), None)
        if folder.exists():
            raise AppError(f"Some of the files in {folder} couldn't be deleted (open in another program?).")
        return {"game": game, "files": files, "bytes": size}

    def _folder_bytes(self, folder: Path, note: str) -> int:
        """The size of a folder of Dark STL's own (a game's packages or copies), kept until its note changes."""
        try:
            changed = (folder / note).stat().st_mtime
        except OSError:
            return 0
        key = f"size:{folder}"
        with self.lock:
            known = self.originals_info.get(key)
        if known is not None and known[0] == changed:
            return known[1]
        size = collect.folder_size(folder)[1]
        with self.lock:
            self.originals_info[key] = (changed, size)
        return size

    def cmd_games_status(self, args: dict) -> dict:
        """Each game's conversion, for Settings: its own folders (installed or not), how many of their models
        are written as packages, the packages' size, the game-file copies collected, and the original files kept
        beside the packages."""
        lib = self.config.library_folder
        with self.lock:
            roots = dict(self.library.roots)
            names = list(self.library.games())
            entries = list(self.library.entries)
        try:  # a game whose original files are all that's left of it (its packages' folder removed)
            for p in lib.iterdir():
                data = collect.read_originals(p) if p.is_dir() else None
                if data is not None and data["game"] not in names:
                    names.append(data["game"])
        except OSError:
            pass
        packaged: dict[str, set] = {}
        for e in entries:
            if e.importer == "package":
                packaged.setdefault(e.game, set()).add(e.stem.lower())
        out = []
        for game in names:
            store = collect.packages_folder(lib, game)
            own = [r for r, g in roots.items() if g == game and not self._is_collection(r)]
            copies = [r for r, g in roots.items() if g == game and self._is_collection(r) and not _is_under(r, store)]
            in_game = [e for e in entries if e.game == game and e.importer != "package" and not e.is_lod
                       and any(_is_under(e.path, r) for r in own)]
            done = packaged.get(game, set())
            packages = None
            if (store / collect.MANIFEST).is_file():
                packages = {"folder": str(store), "models": len(done), "bytes": self._folder_bytes(store, collect.MANIFEST)}
            out.append({
                "game": game,
                "folders": [{"path": str(r), "present": r.is_dir()} for r in own],
                "installed": any(r.is_dir() for r in own),
                "models": len(in_game), "converted": sum(1 for e in in_game if e.stem.lower() in done),
                "packages": packages,
                "game_files": [{"path": str(r), "bytes": self._folder_bytes(r, collect.MANIFEST)} for r in copies],
                "originals": self._originals_summary(game),
            })
        return {"games": out, "library_dir": str(lib)}

    def _originals_entries(self, game: str, folder: Path, data: dict, root: Path
                           ) -> tuple[list[CatalogEntry], list[CatalogEntry], Callable[[Path], str], dict]:
        """The models of a game's originals folder to write as packages again: those whose packages it was
        kept for (each named, listed and grouped as its package was), and the configurable models; how each
        copy's path in the game is worked out; and the entries by file."""
        lib = Library()
        lib.add_root(folder, game)
        kept = {str(k).lower(): str(v) for k, v in (data.get("files") or {}).items()}
        in_game = {v.lower(): k for k, v in (data.get("files") or {}).items()}  # copy -> path in the game

        def below(path: Path) -> str:
            try:
                return Path(path).relative_to(folder).as_posix()
            except ValueError:
                return collect.relative_path(Path(path), [folder]).as_posix()

        def rel_of(path: Path) -> str:
            own = below(path)
            return in_game.get(own.lower(), own)

        plain, configurable = [], []
        for e in lib.all_entries():
            if e.config is not None:
                configurable.append(e)
                continue
            rel = rel_of(e.path)
            if rel.lower() not in kept:
                continue  # a file kept for what a model reads (another model's textures), not a model packaged
            index = package.package_folder(root, rel) / package.INDEX
            if index.is_file():  # named, listed and grouped as before
                try:
                    old = package.read_index(index)
                except FormatError:
                    old = {}
                e = dataclasses.replace(e, category=old.get("category") or e.category, group=old.get("group", e.group),
                                        stem=old.get("stem") or e.stem, label=old.get("label") or e.label,
                                        is_lod=bool(old.get("is_lod", e.is_lod)))
                if old.get("game_name"):
                    e.__dict__["_game_name"] = old["game_name"]
            plain.append(e)
        return plain, configurable, rel_of, {e.path: e for e in lib.entries if e.config is None}

    def cmd_originals_rebuild(self, args: dict) -> dict:
        """Write a game's packages again from the original files kept beside them (after an update improved
        its importer), without the game installed. Every package kept for is written again."""
        game = str(args.get("game") or "")
        folder = collect.originals_folder(self.config.library_folder, game)
        data = collect.read_originals(folder)
        if data is None:
            raise AppError(f"No original files of {game} are kept: collect it as model packages with "
                           "\"Keep the original game files too\" first.")
        root = collect.packages_folder(self.config.library_folder, game)

        def run(job: Job):
            job.report(0.0, f"Reading the original files of {game}")
            plain, configurable, rel_of, listed = self._originals_entries(game, folder, data, root)
            if not plain and not configurable:
                raise AppError(f"None of the models in {folder} could be listed.")
            result = self._write_packages(job, game, plain, configurable, [folder], root,
                                          {"animations": args.get("animations", True)}, rel_of, listed,
                                          again=not args.get("only_missing"), copy_raw=False)
            result["originals"] = str(folder)
            return result

        return {"job": self._scan_job(f"Writing {game}'s packages again from its original files", run).id}

    SORTS = ("kind", "file", "name", "game", "size", "vertices", "triangles", "parts", "textures", "animated",
             "collected", "collection")

    def cmd_models_query(self, args: dict) -> dict:
        """The library's models, as a page lists them: of a game (``game``; every game without one), a kind
        (``category``) and group in it, whose names, in-game names, file names or tags hold every word of ``q``.
        Filters: ``games`` and ``kinds`` (lists), ``animated`` and ``textured`` (true or false), ``tri_min`` /
        ``tri_max``, ``collected`` (true or false); a filter on a size or count leaves out models whose sizes
        and counts aren't known yet. ``sort``: one of SORTS (``kind``, the library's order, by default), ``desc``
        to reverse it (models not known yet stay last); ``by_game`` keeps each game's models together. With
        ``facets``, also how many models each game and kind has among those found."""
        games = [str(g) for g in args.get("games") or [] if g]
        kinds = [str(k) for k in args.get("kinds") or [] if k]
        tags = [t.lower() for t in (str(x).strip() for x in args.get("tags") or []) if t]
        tri_min, tri_max = _number(args.get("tri_min")), _number(args.get("tri_max"))
        flags = {k: _flag(args.get(k)) for k in ("animated", "textured", "collected", "starred", "broken")}
        missing = None
        if args.get("collection"):  # a collection's models, in its order
            members, missing = self._collection_items(str(args["collection"]))
            words = str(args.get("q") or "").lower().split()
            from ..library import _haystack

            with self.lock:
                items = [e for e in members if all(w in _haystack(e) for w in words)]
        with self.lock:
            if missing is None:
                items = self.library.query(args.get("game") or None, args.get("category") or None,
                                           args.get("group") if args.get("group") is not None else None,
                                           str(args.get("q") or ""), bool(args.get("lod")))
            collected = self._collected_roots()
            stats = {e.id: self._entry_stats(e) for e in items}
            order = {g: i for i, g in enumerate(self.library.games())}

            def keep(e: CatalogEntry) -> bool:
                st = stats.get(e.id)
                if flags["collected"] is not None and self._is_collected(e, collected) != flags["collected"]:
                    return False
                if flags["starred"] is not None and bool(e.__dict__.get("_starred")) != flags["starred"]:
                    return False
                if flags["animated"] is not None and (st is None or "animated" not in st or st["animated"] != flags["animated"]):
                    return False
                if flags["textured"] is not None and (st is None or "textures" not in st or (st["textures"] > 0) != flags["textured"]):
                    return False
                if flags["broken"] is not None and bool((st or {}).get("error")) != flags["broken"]:
                    return False
                if tri_min is not None or tri_max is not None:
                    t = (st or {}).get("triangles")
                    if t is None or (tri_min is not None and t < tri_min) or (tri_max is not None and t > tri_max):
                        return False
                return True

            items = [e for e in items if keep(e)]

            def tagged(e: CatalogEntry) -> bool:
                have = {t.lower() for t in e.__dict__.get("_tags") or ()}
                return all(t in have for t in tags)

            facets = None
            if args.get("facets"):
                by_game: dict[str, int] = {}
                by_kind: dict[str, int] = {}
                by_tag: dict[str, list] = {}
                for e in items:
                    if not tagged(e):
                        continue
                    if not kinds or e.category in kinds:
                        by_game[e.game] = by_game.get(e.game, 0) + 1
                    if not games or e.game in games:
                        by_kind[e.category] = by_kind.get(e.category, 0) + 1
                    if (not games or e.game in games) and (not kinds or e.category in kinds):
                        for t in e.__dict__.get("_tags") or ():
                            by_tag.setdefault(t.lower(), [t, 0])[1] += 1
                facets = {"games": [{"name": g, "count": by_game[g]} for g in sorted(by_game, key=lambda g: order.get(g, 1e9))],
                          "kinds": [{"name": k, "count": n} for k, n in sorted(by_kind.items(), key=lambda kv: (-kv[1], kv[0]))],
                          "tags": [{"name": t, "count": n} for t, n in sorted(by_tag.values(), key=lambda tn: (-tn[1], tn[0].lower()))]}
            items = [e for e in items if (not games or e.game in games) and (not kinds or e.category in kinds) and tagged(e)]
            sort = str(args.get("sort") or "kind")
            if missing is not None and sort == "kind":
                sort = "collection"  # a collection keeps its own order
            items = self._sorted(items, sort if sort in self.SORTS else "kind", bool(args.get("desc")), stats, collected,
                                 order if args.get("by_game") else None)
            offset = max(int(args.get("offset") or 0), 0)
            limit = int(args.get("limit") or 500)
            page = [self._entry_json(e, collected) for e in items[offset:offset + limit]]
        if args.get("related", True):
            for row, e in zip(page, items[offset:offset + limit]):
                n = len(self._related(e))
                if n:
                    row["related"] = n
        out = {"total": len(items), "items": page}
        if missing is not None:
            out["missing"] = missing
        if facets is not None:
            out["facets"] = facets
            out["unknown"] = sum(1 for e in items if stats.get(e.id) is None and e.config is None)
        return out

    def _sorted(self, items: list[CatalogEntry], sort: str, desc: bool, stats: dict, collected: dict,
                game_order: dict | None) -> list[CatalogEntry]:
        """``items`` in the order ``sort`` names (see cmd_models_query); models whose value isn't known last."""
        if sort in ("kind", "collection") and not desc and game_order is None:
            return items  # the library's own order (or the collection's)
        if sort == "collection":
            return list(reversed(items)) if desc else items
        def value(e: CatalogEntry):
            st = stats.get(e.id) or {}
            if sort == "file":
                return e.path.name.lower()
            if sort == "name":
                return e.label.lower()
            if sort == "game":
                return e.game.lower()
            if sort == "kind":
                return e.sort_key[1:]
            if sort == "size":
                return longest(st)
            if sort == "collected":
                return self._is_collected(e, collected)
            if sort == "animated":
                return st.get("animated")
            return st.get(sort)

        known = [(value(e), e) for e in items]
        have = [(v, e) for v, e in known if v is not None]
        missing = [e for v, e in known if v is None]
        have.sort(key=lambda ve: (ve[0], ve[1].sort_key), reverse=desc)
        out = [e for _v, e in have] + missing
        if game_order is not None:  # each game's models together, the games in the library's order
            rank = {e.id: i for i, e in enumerate(out)}
            out.sort(key=lambda e: (game_order.get(e.game, 1e9), rank[e.id]))
        return out

    def cmd_models_get(self, args: dict) -> dict:
        """The library models ``ids`` (the ones still there, in that order), and model files opened on their own:
        for the Home page's Recent row."""
        with self.lock:
            collected = self._collected_roots()
            items = []
            for i in args.get("ids") or []:
                e = self.library.find(str(i)) or self._entry(str(i))  # (or a model opened from a game)
                if e is not None:
                    items.append(self._entry_json(e, collected))
                elif str(i) in self.opened and self.opened[str(i)].is_file():
                    items.append(self._opened_json(str(i)))
            return {"items": items}

    def _opened_json(self, model_id: str) -> dict:
        """A model file opened on its own, as the page shows a model."""
        path = self.opened[model_id]
        game = self.opened_game.get(model_id)
        return {"id": model_id, "label": path.name, "stem": path.stem, "game": game or "Opened files",
                "category": "Models", "group": None, "packed": False, "lod": False, "importer": "", "file": str(path),
                "name": path.name, "opened": True, "game_known": bool(game)}

    def cmd_opened_list(self, args: dict) -> dict:
        """The model files opened on their own (newest first) that are still there."""
        with self.lock:
            ids = [path_id(Path(str(o.get("path")))) for o in self.config.opened]
            return {"items": [self._opened_json(i) for i in ids if i in self.opened and self.opened[i].is_file()]}

    def cmd_opened_forget(self, args: dict) -> dict:
        """Take model files off the opened list (``ids``; all without)."""
        ids = {str(i) for i in args.get("ids") or []}
        with self.lock:
            keep = [o for o in self.config.opened if ids and path_id(Path(str(o.get("path")))) not in ids]
            self.config.opened = keep
            self.config.save()
        return {}

    def cmd_model_entry(self, args: dict) -> dict:
        entry = self._entry(str(args.get("id") or ""))
        if entry is None:
            path = self.opened.get(str(args.get("id") or ""))
            if path is None:
                raise AppError("That model isn't in the library any more.")
            return {**self._opened_json(str(args.get("id") or "")), "game": self.opened_game.get(str(args.get("id") or "")),
                    "category": None}
        return self._entry_json(entry)

    def _entry(self, entry_id: str) -> CatalogEntry | None:
        """A library model, or one of a game read to open one model from (see peek.py)."""
        with self.lock:
            e = self.library.find(entry_id)
        if e is not None:
            return e
        found = self._peek_entry(entry_id)
        if found is not None:
            return found[0]
        return self._peek_remembered(entry_id) if entry_id else None

    # ------------------------------------------------------------ models

    def _restore_opened(self) -> None:
        """The model files opened on their own before (kept in the settings), so Recent still opens them."""
        for o in reversed(self.config.opened):
            p = Path(str(o.get("path")))
            self.opened[path_id(p)] = p
            if o.get("game"):
                self.opened_game[path_id(p)] = str(o["game"])

    def _remember_opened(self, path: Path, game: str | None) -> None:
        from .config import OPENED

        model_id = path_id(path)
        self.opened[model_id] = path
        if game:
            self.opened_game[model_id] = game
        rest = [o for o in self.config.opened if Path(str(o.get("path"))) != path]
        self.config.opened = ([{"path": str(path), "game": game or ""}] + rest)[:OPENED]
        try:
            self.config.save()
        except OSError:
            log.warning("Couldn't save the opened files list", exc_info=True)

    def _file_game(self, path: Path) -> str | None:
        """The game a model file opened on its own comes from: a library folder it's in, or the first folder above
        it an importer recognises (four levels up at most)."""
        with self.lock:
            for root, game in self.library.roots.items():
                if root == path or root in path.parents:
                    return game
        for folder in list(path.parents)[:4]:
            try:
                game = detect_game(folder)
            except Exception:  # noqa: BLE001 - a folder that can't be read tells nothing
                game = None
            if game:
                return game
        return None

    def cmd_model_open(self, args: dict) -> dict:
        """Open a library model (``id``) or any model file (``path``); ``variant`` picks a model inside it. A file
        that's listed in the library opens as that library model (with its names, textures and related models);
        any other is remembered (Recent) with the game its folders tell."""
        from ..importers import open_model

        entry = None
        if args.get("path"):
            path = Path(os.path.abspath(os.path.expanduser(str(args["path"]).strip().strip('"'))))
            if not path.is_file():
                raise AppError(f"There is no file at {path}. Check the path, or choose the file with Browse.",
                               kind="missing")
            with self.lock:
                listed = [e for e in self.library.with_path(path) if e.config is None]
            if listed:
                entry = listed[0]
                model_id = entry.id
            else:
                model_id = path_id(path)
                self._remember_opened(path, self._file_game(path))
        else:
            model_id = str(args.get("id") or "")
            entry = self._entry(model_id)
            path = entry.path if entry else self.opened.get(model_id)
            if path is None:
                raise AppError("That model isn't in the library any more (was its folder removed?)")
        peeked = None if entry is None or self.library.find(entry.id) is not None else self._peek_entry(entry.id)
        if peeked is not None:  # opened from a game that isn't in the library
            self._peek_ready(entry)  # (a packed game's model unpacked first)
            if peeked[1].plan is not None:
                self._remember_opened(entry.path, peeked[1].game)
            else:
                self._remember_peeked(entry, peeked[1])
        variant = args.get("variant") or None
        config = entry.config if entry is not None else None
        rel = self._overlay_rel(entry) if entry is not None and config is None else None
        if config is not None:
            chosen = config.choose(args.get("choices") if isinstance(args.get("choices"), dict) else None)
            sid = f"{model_id}|config|{configs.choices_key(chosen)}"
        else:
            sid = f"{model_id}|{variant or ''}"
            changed = self._overlay(entry.game).signature_of_file(rel) if rel is not None else ""
            if changed:  # what the overlay says is part of what is open (and of every result made from it)
                sid += "|o:" + hashlib.sha1(changed.encode("utf-8")).hexdigest()[:12]
        with self.lock:
            session = self.sessions.get(sid)
        if session is None:
            if config is not None:
                try:
                    model = configs.assemble(config, chosen, self._part_model)
                except FormatError as exc:
                    raise AppError(f"{config.label} couldn't be put together: {exc}") from exc
            else:
                try:
                    model = open_model(path, variant, tuple(self.config.texture_dirs))
                except Exception as exc:  # noqa: BLE001 - kept for the game's Problems, then shown as it was
                    if variant is None:
                        self._note_problem(entry, error=_problem_text(exc))
                    raise
                if rel is not None:
                    key = overlay.model_key(rel, model.variant if model.variants else None)
                    model = overlay.apply(model, self._overlay(entry.game).textures(key), self._store_root(entry.game))
                    model = self._with_attachments(entry, model, self._overlay(entry.game).attachments(key))
            session = Session(sid, model, entry)
            self._show_kept(session)
            with self.lock:
                self.sessions[sid] = session
                while len(self.sessions) > 6:
                    self.sessions.popitem(last=False)
        else:
            with self.lock:
                self.sessions.move_to_end(sid)
        mesh = session.build(MeshOptions())
        out = model_json(session.model, mesh)
        if entry is not None and entry.config is None and variant is None:
            try:
                self._learn([entry], model_stats(session.model, mesh))
            except Exception:  # noqa: BLE001 - only the stats lost
                log.debug("stats of %s", entry.path, exc_info=True)
        out.update({"sid": sid, "id": model_id, "entry": self._entry_json(entry) if entry else None,
                    "opened_game": self.opened_game.get(model_id) if entry is None else None,
                    "peek": {"id": peeked[1].id, "game": peeked[1].game, "root": str(peeked[1].root),
                             "packed": peeked[1].plan is not None} if peeked is not None else None,
                    "enhanced": self._result_json(session) if session.result is not None else None,
                    "configurable_as": self._configurable_as(path) if config is None else [],
                    "assigned": self._assigned_json(session)})
        return out

    def _with_attachments(self, entry: CatalogEntry, model: SourceModel, items: list[dict]) -> SourceModel:
        """``model`` with the models the overlay attaches to it (those found in the library)."""
        if not items:
            return model
        held, notes = [], []
        for raw in items[:attach.MAX_ATTACHMENTS]:
            try:
                spec = attach.parse_attachment(raw)
            except FormatError:
                continue
            path = self._find_model(entry.game, spec.file)
            if path is None:
                notes.append(f"{spec.label or spec.file} is attached to this model, but it isn't in the library now.")
                continue
            try:
                held.append((spec, self._part_model(str(path), spec.variant)))
            except (FormatError, OSError) as exc:
                notes.append(f"{spec.label or spec.file} couldn't be opened to attach it: {exc}")
        if not held and not notes:
            return model
        return attach.attached(model, held, notes)

    def _find_model(self, game: str, file: str) -> Path | None:
        """A model file a configuration or an attachment names (its path in the game, or a whole path),
        among the game's models: the game's file, a collected copy or its package."""
        p = Path(file)
        if p.is_absolute() and p.is_file():
            return p
        with self.lock:
            roots = [r for r, g in self.library.roots.items() if g == game]
            entries = [e for e in self.library.entries if e.game == game]
        return configs.Resolver(entries, roots).find(configs.ModelRef(file))

    def _assigned_json(self, session: Session) -> dict:
        """The textures the overlay assigns to the open model's materials: {material: {role: name}}."""
        try:
            ov, key = self._overlay_key(session)
        except AppError:
            return {}
        return {i: {r: t.get("name") for r, t in roles.items()} for i, roles in ov.textures(key).items()}

    # ------------------------------------------------------------ the library overlay and the texture picker

    def _overlay(self, game: str) -> overlay.Overlay:
        with self.lock:
            ov = self.overlays.get(game)
            if ov is None:
                folder = (self.config.path.parent if self.config.path else config_dir()) / "overlays"
                ov = overlay.Overlay(folder / f"{collect._folder_name(game)}.json", game)
                self.overlays[game] = ov
            return ov

    def _store_root(self, game: str) -> Path:
        """The game's asset store (beside its model packages)."""
        return collect.packages_folder(self.config.library_folder, game)

    def _overlay_rel(self, entry: CatalogEntry, lib: Library | None = None) -> str | None:
        """The model's path in the game, which the overlay files it under: the same for the game's file, a
        collected copy and the package made from it."""
        if entry.importer == "package":
            if entry.__dict__.get("_source_rel"):  # read from its index when it was scanned
                return str(entry.__dict__["_source_rel"])
            try:
                return str(package.read_index(entry.path).get("source") or "") or None
            except FormatError:
                return None
        with self.lock:
            root = (lib or self.library).root_of(entry)
        if root is None and lib is None:  # a model of a game read to open one model from
            peek_lib = self._peek_lib_of(entry)
            root = peek_lib.root_of(entry) if peek_lib is not None else None
        if root is None:
            return None
        try:
            return entry.path.relative_to(root).as_posix()
        except ValueError:
            return None

    def _arrange(self, lib: Library, e: CatalogEntry) -> None:
        """File a model of ``lib`` by the user's own name and folder for it, if the overlay gives any."""
        from ..library import original_place, place_entry

        ov = self._overlay(e.game)
        if ov.is_empty():
            e.__dict__.pop("_game_name", None)
            e.__dict__.pop("_user_named", None)
            if "_original" in e.__dict__:
                place_entry(e, None, None, None)
            return
        rel = e.__dict__.get("_overlay_rel")
        if rel is None:
            rel = self._overlay_rel(e, lib) or ""
            e.__dict__["_overlay_rel"] = rel
        category, group, _label = original_place(e)
        key = overlay.model_key(rel) if rel else ""
        e.__dict__["_game_name"] = ov.game_name(key) if key else None
        e.__dict__["_user_named"] = bool(key and ov.model(key).get("name"))
        place_entry(e, *ov.place(key, category, group))

    def _keep_game_names(self, game: str, names: dict[str, str]) -> int:
        """Keep the names the game gives its models in its library overlay (see Importer.names)."""
        ov = self._overlay(game)
        with self.lock:
            changed = ov.set_game_names(names)
            if changed:
                ov.save()
        return changed

    def cmd_names_read(self, args: dict) -> dict:
        """Read the names a game gives its models from its files again (its text and item tables), for every
        folder of the game, and file its models under them (a job)."""
        game = str(args.get("game") or "")
        with self.lock:
            roots = [r for r, g in self.library.roots.items() if g == game and r.is_dir()]
        if not roots:
            raise AppError(f"{game} has no folder to read names from." if game else "Choose a game first.")
        from ..library import folder_names

        def run(job: Job):
            named = changed = 0
            for i, root in enumerate(roots):
                job.report(i / len(roots), f"Reading names in {root.name}")
                with self.lock:
                    found = [e for e in self.library.entries if self.library.root_of(e) == root]
                names = folder_names(root, game, found, fresh=True)
                named += len(names)
                changed += self._keep_game_names(game, names)
            with self.lock:
                self.library.rearrange()
            self._write_index(game)
            return {"game": game, "named": named, "changed": changed}

        return {"job": self.jobs.start(f"Reading {game}'s names", run).id}

    # ------------------------------------------------------------ the library index: search, filters, columns

    def _entry_stats(self, e: CatalogEntry) -> dict | None:
        if e.config is not None:
            return None
        return self.index.stats(e.game, e.id) or clean_stats(e.stats)

    def _collected_roots(self) -> dict:
        """{game folder: whether it holds copies collected into the app}."""
        return {r: self._is_collection(r) for r in list(self.library.roots)}

    def _is_collected(self, e: CatalogEntry, collected: dict | None = None) -> bool:
        root = self.library.root_of(e)
        return bool((collected if collected is not None else self._collected_roots()).get(root)) if root else False

    def _entry_json(self, e: CatalogEntry, collected: dict | None = None) -> dict:
        """What the page shows of a library model: entry_json, with its size and counts once known, and whether
        it's a copy collected into the app."""
        out = entry_json(e)
        st = self._entry_stats(e)
        if st:
            out["stats"] = st
        out["collected"] = self._is_collected(e, collected)
        out.update(self._entry_marks(e))
        return out

    def _index_rows(self, game: str) -> list[dict]:
        with self.lock:
            collected = self._collected_roots()
            entries = [e for e in self.library.entries if e.game == game and e.config is None]
            rows = []
            for e in entries:
                if e.stats and not self.index.stats(game, e.id):  # what the importer knew when it listed it
                    self.index.put(game, e.id, e.stats)
                original = e.__dict__.get("_original")
                rows.append({"id": e.id, "label": e.label, "game_name": e.__dict__.get("_game_name") or None,
                             "file_label": original[2] if original else e.label, "kind": e.category, "group": e.group,
                             "file": e.path.name, "stem": e.stem, "lod": e.is_lod,
                             "collected": self._is_collected(e, collected),
                             **{k: v for k, v in self._entry_marks(e).items()}})
        return rows

    def _write_index(self, game: str) -> None:
        """Write a game's library index (at each scan; and as sizes and counts are learnt)."""
        self.index.write(game, self._index_rows(game))
        self._index_dirty.pop(game, None)

    def _write_indexes(self, games) -> None:
        for g in dict.fromkeys(games):
            try:
                self._write_index(g)
            except Exception:  # noqa: BLE001 - only the index file lost: written again next scan
                log.warning("The library index of %s couldn't be written", g, exc_info=True)

    def _learn(self, entries: list[CatalogEntry], stats: dict) -> None:
        """Keep what was learnt of these models' size and counts (opened, or drawn for a preview)."""
        stats = dict(stats, **{"from": "model"})
        for e in entries:
            if e.config is None:
                known = self.index.stats(e.game, e.id) or {}
                mine = dict(stats)
                if known.get("anim_error") and "anim_error" not in mine:  # cleared once they're read
                    mine["anim_error"] = known["anim_error"]
                if self.index.put(e.game, e.id, mine):
                    self._index_dirty.setdefault(e.game, time.monotonic())

    def _learnt_from_preview(self, path: Path, variant, model, mesh) -> None:
        if variant:
            return
        with self.lock:
            entries = self.library.with_path(path)
        if entries:
            try:
                self._learn(entries, model_stats(model, mesh))
            except Exception:  # noqa: BLE001 - only the stats lost
                log.debug("stats of %s", path, exc_info=True)
            self._flush_index(10.0)

    def _flush_index(self, after: float) -> None:
        """Write the indexes holding stats learnt more than ``after`` seconds ago."""
        now = time.monotonic()
        due = [g for g, since in list(self._index_dirty.items()) if now - since >= after]
        if due:
            self._write_indexes(due)

    def _start_stats(self) -> None:
        """Fill in, in the background, the sizes and counts of the library's models not known yet, from a quick
        look at each file where its importer can do that (see Importer.stats). Holds back while the user
        waits on something (as previews do)."""
        with self.lock:
            self._stats_again = True
            if self._stats_thread is not None and self._stats_thread.is_alive():
                return
            self._stats_thread = threading.Thread(target=self._stats_pass, name="library-stats", daemon=True)
            self._stats_thread.start()

    def _stats_pass(self) -> None:
        from ..importers import IMPORTERS
        from ..importers.base import Importer

        quick = {imp.key: imp for imp in IMPORTERS if type(imp).stats is not Importer.stats}
        while True:
            with self.lock:
                self._stats_again = False
                todo = [e for e in self.library.entries if e.config is None and e.importer in quick
                        and e.id not in self._stats_tried and not self.library.hides(e)]
            last = time.monotonic()
            for e in todo:
                if self.index.stats(e.game, e.id) is not None:
                    continue
                if e.stats:
                    if self.index.put(e.game, e.id, e.stats):
                        self._index_dirty.setdefault(e.game, time.monotonic())
                    continue
                self.thumbs.wait_idle()
                try:
                    st = quick[e.importer].stats(e.path)
                except Exception:  # noqa: BLE001 - learnt when it's opened or its preview drawn instead
                    st = None
                if st:
                    if self.index.put(e.game, e.id, dict(st, **{"from": "file"})):
                        self._index_dirty.setdefault(e.game, time.monotonic())
                else:
                    self._stats_tried.add(e.id)
                if time.monotonic() - last > 5.0:
                    last = time.monotonic()
                    self._flush_index(0.0)
            self._flush_index(0.0)
            with self.lock:
                if not self._stats_again:
                    self._stats_thread = None
                    return

    def _overlay_key(self, session: Session) -> tuple[overlay.Overlay, str]:
        entry = session.entry
        rel = self._overlay_rel(entry) if entry is not None and entry.config is None else None
        if rel is None:
            raise AppError("Textures can be chosen for models in the library (not files opened on their own or "
                           "configurable models) for now.")
        m = session.model
        return self._overlay(entry.game), overlay.model_key(rel, m.variant if m.variants else None)

    def _game_textures(self, game: str) -> list[dict]:
        """Every texture of ``game`` the picker offers, by name: those in its asset store, then those its
        folders hold (listed by their importers), one per name."""
        from ..importers import IMPORTERS

        with self.lock:
            kept = self.texture_lists.get(game)
            if kept is not None and time.time() - kept[0] < 120:
                return kept[1]
        roots = self._texture_roots(game)
        out: dict[str, dict] = {}
        store = self._store_root(game)
        for file in sorted(package.AssetStore(store).stored_textures()):
            name = package.stored_texture_name(file)
            out.setdefault(_texture_key(name), {"ref": json.dumps(["store", file]), "name": name,
                                                "where": "asset store", "stored": True})
        for root in roots:
            for imp in IMPORTERS:
                try:
                    listed = imp.list_textures(root)
                except Exception:  # noqa: BLE001 - one importer's listing failing leaves the others
                    log.debug("Texture list of %s by %s failed", root, imp.key, exc_info=True)
                    continue
                for name, ref in listed:
                    where = _texture_where(ref)
                    out.setdefault(_texture_key(name), {"ref": json.dumps(["game", str(root), imp.key, ref]),
                                                        "name": name, "where": where, "stored": False})
        found = sorted(out.values(), key=lambda t: t["name"].lower())
        with self.lock:
            self.texture_lists[game] = (time.time(), found)
        return found

    def _picked_texture(self, game: str, ref: str):
        """(the texture a picker reference names, its file in the asset store if it is stored)."""
        from ..importers import IMPORTERS
        from ..model import Texture

        try:
            kind, *rest = json.loads(ref)
        except (ValueError, TypeError) as exc:
            raise AppError("That texture can't be found any more.") from exc
        if kind == "store":
            path = self._store_root(game) / rest[0]
            if not path.is_file():
                raise AppError(f"{rest[0]} isn't in the asset store any more.")
            return Texture(package.stored_texture_name(rest[0]), rest[0],
                           load=lambda: package._decode_image(path)), rest[0]
        root, key, iref = rest
        with self.lock:
            if Path(root) not in self.library.roots:
                raise AppError("That texture's game folder isn't in the library any more.")
        imp = next((i for i in IMPORTERS if i.key == key), None)
        if imp is None:
            raise AppError("That texture can't be found any more.")
        try:
            return imp.open_texture(Path(root), iref), None
        except FormatError as exc:
            raise AppError(str(exc)) from exc

    def cmd_model_arrange(self, args: dict) -> dict:
        """Name a library model (``name``) and file it in a folder of the user's own (``folder``,
        ``Kind/Group``); "" for either goes back to the game's own. Kept in the game's library overlay."""
        entry = self._entry(str(args.get("id") or ""))
        if entry is None or entry.config is not None:
            raise AppError("Only models in the library can be renamed or moved (configurable ones are named in "
                           "the Configure tab).")
        rel = self._overlay_rel(entry)
        if rel is None:
            raise AppError("That model isn't in one of the game's folders.")
        ov = self._overlay(entry.game)
        key = overlay.model_key(rel)
        current = ov.model(key)
        name = args["name"] if "name" in args else current.get("name")
        folder = args["folder"] if "folder" in args else current.get("folder")
        with self.lock:
            ov.set_place(key, name, folder)
            ov.save()
            self.library.rearrange()
            self._index_dirty.setdefault(entry.game, 0.0)
        return {"entry": self._entry_json(entry)}

    def cmd_folder_arrange(self, args: dict) -> dict:
        """Rename or move one of a game's kinds (``category``) or a group in it (``group``) as a whole, to
        ``to`` (``Kind`` or ``Kind/Group``); "" undoes it. Models filed elsewhere by hand stay there."""
        game = str(args.get("game") or "")
        category = str(args.get("category") or "")
        if not game or not category:
            raise AppError("Choose a kind of model first.")
        group = str(args.get("group") or "")
        from ..library import original_place

        with self.lock:
            # the place as the game has it: the user's folder names lead back to the game's ones
            shown = [e for e in self.library.entries if e.game == game and e.category == category
                     and (not group or e.group == group)]
        if not shown:
            raise AppError(f"There's no {category}{f' / {group}' if group else ''} in {game}.")
        ov = self._overlay(game)
        to = overlay.clean_folder(args.get("to"))
        by_hand, olds = [], set()
        for e in shown:
            key = overlay.model_key(e.__dict__.get("_overlay_rel") or self._overlay_rel(e) or "")
            if ov.model(key).get("folder"):  # filed here by hand: it moves with the folder
                by_hand.append((key, f"{to}/{e.group}" if to and not group and e.group else to))
            else:
                olds.add((original_place(e)[0], original_place(e)[1] if group else ""))
        with self.lock:
            for key, folder in by_hand:
                ov.set_place(key, ov.model(key).get("name"), folder)
            for cat, grp in olds:
                ov.rename_folder(f"{cat}/{grp}" if grp else cat, to)
            ov.save()
            self.library.rearrange()
        return {"renamed": len(olds) + len(by_hand), "to": to}

    def cmd_textures_search(self, args: dict) -> dict:
        """The game's textures whose names hold ``q`` (all words, any case), best matches first."""
        session = self._session(args) if args.get("sid") else None
        game = str(args.get("game") or (session.entry.game if session and session.entry else "") or "")
        if not game:
            raise AppError("Choose a game first.")
        words = [w for w in str(args.get("q") or "").lower().split() if w]
        found = [t for t in self._game_textures(game) if all(w in t["name"].lower() for w in words)]
        if words:
            found.sort(key=lambda t: (not t["name"].lower().startswith(words[0]), len(t["name"]), t["name"].lower()))
        limit = max(1, min(int(args.get("limit") or 60), 500))
        offset = max(0, int(args.get("offset") or 0))
        return {"game": game, "total": len(found), "items": found[offset:offset + limit],
                "listed": len(self._game_textures(game))}

    def cmd_texture_preview(self, args: dict) -> bytes:
        game = str(args.get("game") or "")
        ref = str(args.get("ref") or "")
        size = int(args.get("max") or 128)
        cache_key = ("picker", game, ref, size)
        with self.lock:
            if cache_key in self.textures_png:
                return self.textures_png[cache_key]
        tex, _file = self._picked_texture(game, ref)
        try:
            data = texture_png(tex.decode(), size)
        except Exception as exc:  # noqa: BLE001 - a texture that can't be decoded says so
            raise AppError(f"{tex.name} couldn't be read: {exc}") from exc
        with self.lock:
            self.textures_png[cache_key] = data
            while len(self.textures_png) > 48:
                self.textures_png.popitem(last=False)
        return data

    def cmd_texture_assign(self, args: dict) -> dict:
        """Use a texture the picker found (``ref``) for ``role`` of material ``material`` of the open model, or
        (no ``ref``) go back to the model's own. The texture is kept in the game's asset store, and the choice
        in the game's library overlay; the model is opened again with it (a new ``sid``)."""
        session = self._session(args)
        ov, key = self._overlay_key(session)
        game = session.entry.game
        role = str(args.get("role") or "")
        if role not in overlay.ROLES:
            raise AppError("Choose colour, normal or height map.")
        try:
            material = int(args.get("material"))
        except (TypeError, ValueError) as exc:
            raise AppError("Choose a material.") from exc
        if not 0 <= material < len(session.model.materials):
            raise AppError("That material isn't in this model.")
        ref = args.get("ref")
        picked = None
        if ref:
            tex, file = self._picked_texture(game, str(ref))
            if file is None:
                root = self._store_root(game)
                store = package.AssetStore(root)
                try:
                    file = store.add_texture(tex)
                except Exception as exc:  # noqa: BLE001 - a texture that can't be decoded isn't assigned
                    raise AppError(f"{tex.name} couldn't be read: {exc}") from exc
                store.save()
                if collect.read_manifest(root) is None:
                    collect.write_manifest(root, game, packages=True)
                with self.lock:
                    self.texture_lists.pop(game, None)
            picked = {"file": file, "name": tex.name}
        with self.lock:
            ov.assign(key, material, role, picked)
            ov.save()
            stale = [sid for sid in self.sessions if sid.split("|", 1)[0] == session.sid.split("|", 1)[0]]
            for sid in stale:
                self.sessions.pop(sid, None)
        return {"key": key, "material": material, "role": role, "texture": picked}

    def _configurable_as(self, path: Path) -> list[dict]:
        """The configurable models this model is the base or a part of (a gun part -> the gun to configure)."""
        with self.lock:
            found = [e for e in self.library.configurations if e.config is not None
                     and (Path(e.path) == Path(path) or any(Path(o.model.file) == Path(path)
                                                            for s in e.config.slots if s.kind == "parts"
                                                            for o in s.options))]
        return [{"id": e.id, "label": e.label, "slots": len(e.config.slots)} for e in found]

    def _part_model(self, path: str, variant: str | None) -> SourceModel:
        """A model a configuration is made of, kept open for the next choice of parts."""
        from ..importers import open_model

        key = (path, variant, _file_id(Path(path)))
        with self.lock:
            model = self.part_models.get(key)
            if model is not None:
                self.part_models.move_to_end(key)
                return model
        model = open_model(path, variant, tuple(self.config.texture_dirs))
        with self.lock:
            self.part_models[key] = model
            while len(self.part_models) > 24:
                self.part_models.popitem(last=False)
        return model

    # ------------------------------------------------------------ configurations

    def cmd_configs(self, args: dict) -> dict:
        """The configurable models of a game (or all), and the parts of their lists that weren't found."""
        game = args.get("game") or None
        with self.lock:
            items = [e for e in self.library.configurations if not game or e.game == game]
            notes = {g: n for g, n in self.library.config_notes.items() if not game or g == game}
        return {"items": [entry_json(e) for e in items], "missing": notes,
                "folder": str(configs.USER_DIRS[0]) if configs.USER_DIRS else None}

    def _relative(self, path: str) -> str:
        """A model file as a configuration list names it: below its game folder when it's in one (a model
        package by the game's file it was made from, so the list holds for the game and its packages)."""
        p = Path(path)
        with self.lock:
            root = next((r for r in self.library.roots if _is_under(p, r)), None)
        if root is None:
            return str(p)
        if package.is_package_index(p):
            p = p.parent.with_name(p.parent.name[:-len(package.SUFFIX)])
        return p.relative_to(root).as_posix()

    def cmd_config_save(self, args: dict) -> dict:
        """Keep a configuration in the user's own list (in place of one of the same id, whichever list
        that came from). ``configuration`` is as the page shows it; ``base_id`` names the base model's
        library entry for a new one."""
        raw = args.get("configuration")
        if not isinstance(raw, dict):
            raise AppError("No configuration was sent.")
        raw = json.loads(json.dumps(raw))
        base_entry = self._entry(str(args.get("base_id") or "")) if args.get("base_id") else None
        if base_entry is not None:
            raw["base"] = {"file": str(base_entry.path)}
            raw.setdefault("game", base_entry.game)
            raw.setdefault("category", base_entry.category)
            raw.setdefault("group", base_entry.group)
        if isinstance(raw.get("base"), str):
            raw["base"] = {"file": raw["base"]}
        game = str(raw.get("game") or "")
        if not game:
            raise AppError("A configuration belongs to a game.")
        for s in raw.get("slots") or []:
            for o in s.get("options") or []:
                if not o.get("model") and o.get("path"):
                    o["model"] = {"file": o["path"], "variant": o.get("variant"), "parts": o.get("parts")}
                o.pop("path", None)
                o.pop("file", None)
                o.pop("variant", None)
                o.pop("parts", None)
                if o.get("model"):
                    o["model"]["file"] = self._relative(o["model"]["file"])
                    o["model"] = {k: v for k, v in o["model"].items() if v is not None}
                if isinstance(o.get("attach"), dict) and configs.parse_attach(o["attach"]).is_identity():
                    o.pop("attach", None)
        raw["base"]["file"] = self._relative(raw["base"]["file"])
        presets = raw.get("presets")
        if isinstance(presets, list):  # as the page shows them
            raw["presets"] = {p["name"]: p.get("choices") or {} for p in presets if p.get("name")}
        if not raw.get("id"):  # a new one: an id no configuration of the game has yet
            with self.lock:
                taken = {e.config.id for e in self.library.configurations if e.game == game}
            stem = "my:" + Path(raw["base"]["file"]).name.split(".")[0].lower()
            raw["id"], n = stem, 2
            while raw["id"] in taken:
                raw["id"], n = f"{stem}-{n}", n + 1
        for k in ("chosen", "defaults", "source", "guessed", "base_name"):
            raw.pop(k, None)
        try:
            config = configs.parse({"configurations": [raw]}, game, configs.USER_SOURCE)[0]
            path = configs.save_user(config)
        except FormatError as exc:
            raise AppError(str(exc)) from exc
        with self.lock:
            self.library.configs_changed()
            entry = next((e for e in self.library.configurations if e.game == game and e.config.id == config.id), None)
            for sid in [k for k in self.sessions if entry is not None and k.startswith(entry.id + "|")]:
                del self.sessions[sid]
        if entry is None:
            raise AppError("It was saved, but its base model isn't in the library, so it isn't listed.")
        return {"id": entry.id, "file": str(path), "entry": entry_json(entry)}

    def cmd_config_delete(self, args: dict) -> dict:
        """Remove a configuration from the user's own list (one from another list shows again)."""
        entry = self._entry(str(args.get("id") or ""))
        if entry is None or entry.config is None:
            raise AppError("That isn't a configurable model.")
        removed = configs.delete_user(entry.game, entry.config.id)
        with self.lock:
            self.library.configs_changed()
            for sid in [k for k in self.sessions if k.startswith(entry.id + "|")]:
                del self.sessions[sid]
            still = self.library.find(entry.id)
        return {"removed": removed, "still_listed": still is not None}

    def _session(self, args: dict) -> Session:
        sid = str(args.get("sid") or "")
        with self.lock:
            session = self.sessions.get(sid)
        if session is None:
            raise AppError("This model was closed; open it again.")
        return session

    def cmd_model_stats(self, args: dict) -> dict:
        """The model's size and counts with these parts, options, pose and clean-up; with a clean-up, what each of its
        operations did (``clean``)."""
        session = self._session(args)
        options = mesh_options(args)
        cleaned = session.cleaned(options)
        out = mesh_stats(cleaned.mesh)
        if options.clean:
            out["clean"] = _clean_json(cleaned)
        return out

    def cmd_clean_check(self, args: dict) -> dict:
        """The clean-up list sent (``clean``, named ``clean_id``) done on the model: what each operation did, and the
        model's size after it. The list is kept under its name, for the addresses of the meshes shown."""
        return self.cmd_model_stats(args)

    # ------------------------------------------------------------ the Clean tab's finders

    def cmd_clean_find(self, args: dict) -> dict:
        """Find what to clean on the model as it is cleaned so far (a job): ``find`` is ``hidden_parts``,
        ``hidden_faces`` (``depth_mm``) or ``sheets`` (``thickness_mm``). Faces are given as stable ids (to record
        in an operation) and as the triangles of the mesh shown (``shown``, to highlight). Millimetres are those of
        the model shown: print millimetres once a print height is set."""
        session = self._session(args)
        options = mesh_options(args)
        what = str(args.get("find") or "")
        if what not in ("hidden_parts", "hidden_faces", "sheets"):
            raise AppError("Find hidden_parts, hidden_faces or sheets.")
        depth = max(float(args.get("depth_mm") or 0.0), 0.0)
        thickness = max(float(args.get("thickness_mm") or 0.5), 0.001)

        def run(job: Job):
            job.report(0.02, "Building the model")
            cleaned = session.cleaned(options)
            mesh = cleaned.mesh
            shown = _shown_order(mesh)
            progress = lambda f, m: (job.check(), job.report(0.05 + 0.9 * f, m))  # noqa: E731
            if what == "hidden_parts":
                found = cleanup.find_hidden_parts(mesh, progress)
                faces = np.concatenate(found) if found else np.zeros(0, np.int64)
                return {"find": what, "faces": cleanup.encode_ids(cleaned.ids[faces]), "count": int(len(faces)),
                        "parts": len(found), "shown": shown[faces].tolist()}
            if what == "hidden_faces":
                faces = cleanup.find_hidden_faces(mesh, depth / 1000, progress)
                return {"find": what, "faces": cleanup.encode_ids(cleaned.ids[faces]), "count": int(len(faces)),
                        "depth_mm": depth, "shown": shown[faces].tolist()}
            regions, more = cleanup.find_sheets(mesh, thickness / 1000, progress)
            return {"find": what, "thickness_mm": thickness, "more": more, "regions": [
                {**r.as_dict(), "index": i, "faces_ids": cleanup.encode_ids(cleaned.ids[r.faces]),
                 "shown": np.sort(shown[r.faces]).tolist()} for i, r in enumerate(regions)]}

        label = {"hidden_parts": "Looking for parts hidden inside others", "hidden_faces": "Looking for hidden faces",
                 "sheets": "Looking for thin sheets"}[what]
        return {"job": self.jobs.start(label, run, stoppable=True).id}

    def cmd_clean_select(self, args: dict) -> dict:
        """The faces a click on triangle ``face`` of the mesh shown selects: those reached across edges where the
        surface bends less than ``angle`` degrees (as triangles of the mesh shown)."""
        session = self._session(args)
        options = mesh_options(args)
        mesh = session.build(options)
        try:
            face = int(args.get("face"))
        except (TypeError, ValueError):
            raise AppError("Say which triangle was clicked.") from None
        if not 0 <= face < mesh.n_faces:
            raise AppError("That triangle isn't on the model shown.")
        order = np.argsort(mesh.face_material, kind="stable")
        faces = session.face_graph(options).flood(int(order[face]), float(args.get("angle", 30)))
        shown = _shown_order(mesh)
        return {"shown": np.sort(shown[faces]).tolist(), "count": int(len(faces))}

    def cmd_clean_ids(self, args: dict) -> dict:
        """Triangles of the mesh shown (``shown``) as the stable ids an operation records them by."""
        session = self._session(args)
        cleaned = session.cleaned(mesh_options(args))
        try:
            shown = np.asarray([int(i) for i in (args.get("shown") or [])], np.int64)
        except (TypeError, ValueError):
            raise AppError("Name the triangles by their numbers.") from None
        shown = shown[(shown >= 0) & (shown < cleaned.mesh.n_faces)]
        order = np.argsort(cleaned.mesh.face_material, kind="stable")
        faces = order[shown]
        return {"faces": cleanup.encode_ids(cleaned.ids[faces]), "count": int(len(np.unique(faces)))}

    def cmd_model_animations(self, args: dict) -> dict:
        """The animations that can pose the model: name, frames, duration and frame rate of each."""
        session = self._session(args)
        anims = session.model.animations
        if anims is None:
            rig = getattr(session.model, "rig", None)
            return {"animations": [], "bones": len(rig.names) if rig is not None else 0,
                    "note": getattr(session.model, "pose_note", None)}
        try:
            infos = anims.list()
            bones = len(anims.skeleton)
        except Exception as exc:  # noqa: BLE001 - a broken archive is reported, not fatal
            if session.model.variant is None or not session.model.variants:
                self._note_problem(getattr(session, "entry", None), anim_error=_problem_text(exc))
            raise AppError(f"The animations couldn't be read: {exc}") from exc
        entry = getattr(session, "entry", None)
        if entry is not None and entry.config is None and (self.index.stats(entry.game, entry.id) or {}).get("anim_error"):
            known = dict(self.index.stats(entry.game, entry.id))
            known.pop("anim_error", None)
            self.index.put(entry.game, entry.id, known)  # read now: off the game's Problems
            self._index_dirty.setdefault(entry.game, time.monotonic())
        return {"animations": [i.as_dict() for i in infos], "bones": bones, "note": getattr(anims, "note", None)}

    # ------------------------------------------------------------ bones, saved poses, attached models

    def _used_bones(self, session: Session) -> set[int] | None:
        """The bones the model's vertices are weighted to, and their parents (whose turns move them too)."""
        if session.used_bones is None:
            rig = session.model.rig
            used: set[int] | None = None
            skin = session.build(MeshOptions()).metadata.get("skin")
            if skin is not None and rig is not None:
                joints, weights = (np.asarray(a) for a in skin)
                found = {int(b) for b in np.unique(joints[(weights > 0) & (joints >= 0)])}
                used = set()
                for b in found:
                    while 0 <= b < len(rig.names) and b not in used:
                        used.add(b)
                        b = int(rig.parents[b])
            session.used_bones = used if used is not None else set(range(len(rig.names) if rig else 0))
        return session.used_bones

    def cmd_model_bones(self, args: dict) -> dict:
        """The model's bones in the pose shown (``pose`` and ``bones`` as the mesh commands take them): each
        one's name, parent, depth in the tree, place (millimetres) and axes (a quaternion), its partner on the
        other side of the body, and whether turning it moves the mesh."""
        session = self._session(args)
        rig = session.model.rig
        if rig is None:
            return {"bones": [], "skeleton": None,
                    "why": session.model.pose_note or "This model has no skeleton whose bones can be turned."}
        options = mesh_options(_parse_lists(args))
        try:
            world = posing.bone_world(rig, options.pose, options.bones)
        except FormatError as exc:
            raise AppError(str(exc)) from exc
        world = self._cleaned_frame(session, options, world)
        used = self._used_bones(session)
        names = list(rig.names)
        known = set(names)
        parents = [int(p) if 0 <= int(p) < len(names) and int(p) != i else -1 for i, p in enumerate(rig.parents)]
        depth = [0] * len(names)
        for i in range(len(names)):
            d, j, seen = 0, parents[i], set()
            while j >= 0 and j not in seen and d < 256:
                seen.add(j)
                d, j = d + 1, parents[j]
            depth[i] = d
        out = []
        for i, name in enumerate(names):
            q, flip = posing.quaternion(world[i])
            out.append({"name": name, "parent": parents[i], "depth": depth[i],
                        "pos": [round(float(x) * 1000, 3) for x in world[i][:3, 3]], "quat": q, "flip": flip,
                        "used": i in used, "partner": posing.mirror_name(name, known),
                        "side": posing.side_of(name, known)})
        return {"bones": out, "skeleton": posing.skeleton_signature(names),
                "adjusted": {k: list(v) for k, v in (options.bones or {}).items()}}

    def cmd_pose_mirror(self, args: dict) -> dict:
        """The bone adjustments ``bones`` with those of ``names`` (or of every bone on one ``side``, "left" or
        "right") copied, mirrored, onto their partners on the other side."""
        session = self._session(args)
        rig = session.model.rig
        if rig is None:
            raise AppError("This model has no skeleton.")
        bones = parse_bones(args.get("bones")) or {}
        side = str(args.get("side") or "")
        if side:
            known = set(rig.names)
            names = [n for n in rig.names if posing.side_of(n, known) == side]
        else:
            names = [str(n) for n in args.get("names") or []]
        if not any(posing.mirror_name(n, set(rig.names)) for n in names):
            raise AppError("No bone with a partner on the other side was chosen (bones pair up by their names: "
                           "L_ and R_, _l and _r, Left and Right).")
        return {"bones": {k: list(v) for k, v in posing.mirror_bones(rig, bones, names).items()}}

    def _model_place(self, session: Session, what: str) -> tuple[overlay.Overlay, str]:
        """The overlay and key the open model's own things (saved poses, attached models) are kept under."""
        entry = session.entry
        if entry is None:
            raise AppError(f"{what} are kept for models in the library (not for files opened on their own).")
        if entry.config is not None:
            return self._overlay(entry.game), f"config:{entry.config.id}"
        rel = self._overlay_rel(entry)
        if rel is None:
            raise AppError("That model isn't in one of the game's folders.")
        m = session.model
        return self._overlay(entry.game), overlay.model_key(rel, m.variant if m.variants else None)

    def _poses_json(self, session: Session) -> dict:
        try:
            ov, key = self._model_place(session, "Saved poses")
        except AppError as exc:
            return {"own": [], "shared": [], "why": str(exc)}
        rig = session.model.rig
        sig = posing.skeleton_signature(rig.names) if rig is not None else None
        names = set(rig.names) if rig is not None else set()

        def row(name: str, p: dict, **extra) -> dict:
            bones = {k: v for k, v in (p.get("bones") or {}).items() if k in names}
            return {"name": name, "animation": p.get("animation"), "frame": int(p.get("frame") or 0),
                    "bones": bones, "saved": p.get("saved"), **extra}

        own = [row(n, p) for n, p in ov.poses(key).items()]
        shared = []
        if sig:
            for other, name, p in ov.poses_like(sig, but=key):
                shared.append(row(name, p, model=p.get("label") or other.split("|")[0].rsplit("/", 1)[-1], key=other))
        return {"own": own, "shared": shared, "skeleton": sig}

    def cmd_poses(self, args: dict) -> dict:
        """The model's saved poses, and those saved on other models of the game with the same skeleton."""
        return self._poses_json(self._session(args))

    def cmd_pose_save(self, args: dict) -> dict:
        """Keep the pose shown (``pose``: animation and frame, ``bones``: adjustments) as ``name``."""
        session = self._session(args)
        ov, key = self._model_place(session, "Saved poses")
        options = mesh_options(_parse_lists(args))
        rig = session.model.rig
        if options.pose is None and not options.bones:
            raise AppError("Choose an animation's frame or turn a bone first: the bind pose needs no saving.")
        label = session.entry.label if session.entry is not None else session.model.name
        pose = {"animation": options.pose[0] if options.pose else None, "frame": options.pose[1] if options.pose else 0,
                "bones": {k: list(v) for k, v in (options.bones or {}).items()},
                "skeleton": posing.skeleton_signature(rig.names) if rig is not None else None,
                "label": label, "saved": time.strftime("%Y-%m-%d %H:%M")}
        try:
            name = ov.save_pose(key, str(args.get("name") or ""), pose)
        except ValueError as exc:
            raise AppError(str(exc)) from None
        ov.save()
        return {**self._poses_json(session), "saved": name}

    def cmd_pose_rename(self, args: dict) -> dict:
        session = self._session(args)
        ov, key = self._model_place(session, "Saved poses")
        try:
            name = ov.rename_pose(key, str(args.get("name") or ""), str(args.get("to") or ""))
        except KeyError:
            raise AppError("That pose isn't saved any more.") from None
        except ValueError as exc:
            raise AppError(str(exc)) from None
        ov.save()
        return {**self._poses_json(session), "renamed": name}

    def cmd_pose_delete(self, args: dict) -> dict:
        session = self._session(args)
        ov, key = self._model_place(session, "Saved poses")
        ov.delete_pose(key, str(args.get("name") or ""))
        ov.save()
        return self._poses_json(session)

    def cmd_attach_save(self, args: dict) -> dict:
        """Keep the models attached to the open model: ``items`` [{id (none for a new one), file, variant,
        label, place}]. ``reopen`` says the set changed, so the page opens the model again to show it."""
        session = self._session(args)
        entry = session.entry
        if entry is None or entry.config is not None:
            raise AppError("Models can be attached to models in the library (not to files opened on their own or "
                           "configurable models) for now.")
        ov, key = self._model_place(session, "Attached models")
        raw = args.get("items")
        if not isinstance(raw, list):
            raise AppError("No attached models were sent.")
        if len(raw) > attach.MAX_ATTACHMENTS:
            raise AppError(f"At most {attach.MAX_ATTACHMENTS} models can be attached to one.")
        before = [[a.get("id"), a.get("file"), a.get("variant"), a.get("label")] for a in ov.attachments(key)]
        items = []
        for r in raw:
            if not isinstance(r, dict) or not r.get("file"):
                raise AppError("Each attached model names its file.")
            file = str(r["file"])
            if Path(file).is_absolute():
                file = self._relative(file)
            try:
                place = attach.parse_place(r.get("place") or {})
            except FormatError as exc:
                raise AppError(str(exc)) from None
            spec = attach.Attachment(str(r.get("id") or uuid.uuid4().hex[:8]), file, str(r.get("variant") or "") or None,
                                     str(r.get("label") or "").strip()[:120], place)
            items.append(attach.attachment_json(spec))
        if any(a["file"] == self._relative(str(entry.path)) for a in items):
            raise AppError("A model can't be attached to itself.")
        with self.lock:
            ov.set_attachments(key, items)
            ov.save()
        after = [[a.get("id"), a.get("file"), a.get("variant"), a.get("label")] for a in items]
        return {"items": items, "reopen": after != before}

    def cmd_model_mesh(self, args: dict) -> bytes:
        """A mesh for the 3D view (``which``: original or enhanced); ``thickness=1`` sends the thickness behind
        each vertex along, for the Thickness shading."""
        session = self._session(args)
        uv = str(args.get("uv", "1")) not in ("0", "false", "")
        thick = str(args.get("thickness", "0")) not in ("0", "false", "")
        which = str(args.get("which") or "original")

        def pack(mesh: TriMesh, with_uv: bool, extra: dict) -> bytes:
            scalar = ("thickness", session.thickness(which, mesh)) if thick else None
            return pack_mesh(mesh, with_uv, extra=extra, scalar=scalar)

        if which == "enhanced":
            if session.result is None:
                raise AppError("This model hasn't been generated yet.")
            return pack(session.result.displaced, uv, {"which": "enhanced"})
        _shown_kind(which)
        return pack(session.build(mesh_options(_parse_lists(args))), uv, {"which": "original"})

    def cmd_texture(self, args: dict) -> bytes:
        session = self._session(args)
        key = str(args.get("key") or "")
        tex = session.model.textures.get(key)
        if tex is None:
            raise AppError(f"No texture '{key}' in this model.")
        size = int(args.get("max") or 2048)
        cache_key = (session.sid, key, size)
        with self.lock:
            if cache_key in self.textures_png:
                return self.textures_png[cache_key]
        data = texture_png(tex.decode(), size)
        with self.lock:
            self.textures_png[cache_key] = data
            while len(self.textures_png) > 48:
                self.textures_png.popitem(last=False)
        return data

    def cmd_texture_info(self, args: dict) -> dict:
        session = self._session(args)
        tex = session.model.textures.get(str(args.get("key") or ""))
        if tex is None:
            raise AppError("No such texture in this model.")
        try:
            return {"name": tex.name, "source": tex.source, "info": tex.describe()}
        except Exception as exc:  # noqa: BLE001 - shown next to the texture
            return {"name": tex.name, "source": tex.source, "info": f"can't be read: {exc}"}

    def cmd_texture_save(self, args: dict) -> dict:
        from ..export import write_png

        session = self._session(args)
        tex = session.model.textures.get(str(args.get("key") or ""))
        if tex is None:
            raise AppError("No such texture in this model.")
        folder = Path(args.get("folder") or self.config.export_folder)
        path = _free_name(folder / f"{Path(tex.name).stem}.png")
        folder.mkdir(parents=True, exist_ok=True)
        write_png(tex.decode(), path)
        return {"path": str(path)}

    def cmd_thumb(self, args: dict) -> bytes | None:
        model_id = str(args.get("id") or "")
        entry = self._entry(model_id)
        path = entry.path if entry else self.opened.get(model_id)
        if path is None:
            return None
        draw = str(args.get("cached") or "") not in ("1", "true")
        if draw and entry is not None and not path.is_file():
            try:
                self._peek_ready(entry)  # a packed game's model, chosen in Open one model: unpacked first
            except Exception as exc:  # noqa: BLE001 - no preview
                log.debug("Unpacking %s for its preview failed: %s", path, exc)
        posed = self._posed_preview(entry)
        try:
            # cached=1: only a preview drawn already (b"" when it isn't), so the page can show those at once.
            # turn=1: the turntable strip (8 views round the model, side by side) shown while the card is hovered
            if str(args.get("turn") or "") in ("1", "true"):
                return self.thumbs.get_turn(path, None, tuple(self.config.texture_dirs), draw=draw, posed=posed)
            return self.thumbs.get(path, None, tuple(self.config.texture_dirs), draw=draw, posed=posed)
        except Exception as exc:  # noqa: BLE001 - a model that can't be drawn just has no preview
            self._note_problem(entry, error=_problem_text(exc))  # (listed on the game's Problems)
            return None

    def _posed_preview(self, entry) -> bool:
        """Whether a model's preview is drawn posed: a character (as the game files it), with Settings › Previews'
        "Pose characters" on. Only those with an idle-like animation are drawn posed (others as before)."""
        from ..library import original_place

        return bool(self.config.posed_previews and entry is not None and original_place(entry)[0] == "Characters")

    def cmd_thumbs_clear(self, args: dict) -> dict:
        return {"removed": self.thumbs.clear()}

    def cmd_thumbs_redraw(self, args: dict) -> dict:
        """Forget the previews of some models, so they're drawn again the next time they're shown: the models
        ``ids``, or every model of a place (``game``, and ``category`` and ``group`` in it), low-detail copies too.
        For previews drawn by an older version (without their textures, say) that the file's date can't tell apart."""
        with self.lock:
            if args.get("ids"):
                entries = [e for e in (self.library.find(str(i)) for i in args["ids"]) if e is not None]
                paths = {e.path for e in entries}
                paths |= {self.opened[str(i)] for i in args["ids"] if str(i) in self.opened}
                count = len(args["ids"])
            elif args.get("game"):
                entries = self.library.query(str(args["game"]), args.get("category") or None,
                                             args.get("group") if args.get("group") is not None else None, "", True)
                paths = {e.path for e in entries}
                count = len(entries)
            else:
                raise AppError("Say which models' previews to draw again.")
        removed = self.thumbs.forget(paths)
        return {"removed": removed, "models": count}

    # ------------------------------------------------------------ enhance and export

    @staticmethod
    def _enhance_settings(s: dict, options: MeshOptions):
        from ..pipeline import EnhanceSettings

        defaults = EnhanceSettings()
        settings = EnhanceSettings(
            target_vertices=int(s.get("target_vertices", 1_000_000)),
            method=str(s.get("method", "subdivide")),
            smooth=0.5 if s.get("smooth", True) else 0.0,
            source=str(s.get("source", "normal")),
            strength=float(s.get("strength", 1.0)),
            height_range_mm=float(s.get("height_range_mm", 1.0)),
            green=str(s.get("green", "auto")),
            detail_fraction=float(s.get("detail_fraction", 1 / 16)),
            max_displacement_mm=float(s["max_displacement_mm"]) if s.get("max_displacement_mm") else None,
            texture_overrides={int(k): str(v or "") for k, v in (s.get("texture_overrides") or {}).items()},
            mesh_options=options,
            integration=str(s.get("integration", defaults.integration)),
            edge_keeping=min(max(float(s.get("edge_keeping", defaults.edge_keeping)), 0.0), 1.0),
            deblock=str(s.get("deblock", defaults.deblock)),
            edge_smoothing=min(max(float(s.get("edge_smoothing", defaults.edge_smoothing)), 0.0), 1.0),
            upsample=str(s.get("upsample", defaults.upsample)),
            ai_model=str(s.get("ai_model") or ""),
            deblock_model=str(s.get("deblock_model") or ""),
            upsample_factor=_factor(s.get("upsample_factor")),
            imported_maps={str(k): str(v) for k, v in (s.get("imported_maps") or {}).items() if v},
            models_dir=models_dir(),
            material_strength={int(k): float(v) for k, v in (s.get("material_strength") or {}).items()
                               if v is not None and v != ""},
            edge_hints=bool(s.get("edge_hints", defaults.edge_hints)),
            albedo_detail_mm=float(s.get("albedo_detail_mm") or 0.0),
            detail_normals=bool(s.get("detail_normals", defaults.detail_normals)),
            detail_strength=float(s.get("detail_strength", defaults.detail_strength)),
            thin_parts=bool(s.get("thin_parts", defaults.thin_parts)),
            thin_room=min(max(float(s.get("thin_room", defaults.thin_room)), 0.05), 1.0),
        )
        if settings.target_vertices < 1000:
            raise AppError("Choose at least 1,000 vertices.")
        return settings

    def cmd_enhance(self, args: dict) -> dict:
        """Generate: step 1 (even out the vertices) then step 2 (displace them), starting from step 1's
        mesh when it's kept. ``step: "mesh"`` runs step 1 alone: the evened-out model, not displaced."""
        from dataclasses import replace

        from ..pipeline import MESH_SETTINGS, SOURCE_NONE, enhance

        session = self._session(args)
        options = mesh_options(args)
        s = args.get("settings") or {}
        settings = self._enhance_settings(s, options)
        only_mesh = args.get("step") == "mesh"
        if session.entry is not None and s and not args.get("bulk"):  # for Enhance with the current settings
            self.config.last_enhance = {**(self.config.last_enhance or {}), session.entry.game: retired.settings(s)}
            self.config.save()
        if only_mesh:  # what step 1 depends on alone, so step-2 settings don't make it again
            s = {**{k: s[k] for k in MESH_SETTINGS if k in s}, "step": "mesh"}
            settings = replace(settings, source=SOURCE_NONE)
        key = generated_key(session, options, s)
        mkey = mesh_key(session, options, settings)
        with self.lock:
            kept = self.generated.get(key)
            mesh = self.meshes.get(mkey)

        def keep_mesh(made) -> None:  # kept as soon as it's made, so stopping step 2 doesn't lose it
            with self.lock:
                self.meshes[mkey] = made
                self.meshes.move_to_end(mkey)
                while len(self.meshes) > self.KEEP_MESHES:
                    self.meshes.popitem(last=False)

        def run(job: Job):
            result = kept
            if result is None:
                # the normal maps as the texture settings make them (the Textures tab's step), made now if not yet
                _maps, prepared, made = self._prepared_maps(session, options, settings, job) if not only_mesh else ([], {}, False)
                progress = (lambda f, m: job.report(0.2 + 0.8 * f, m)) if made else job.report
                result = enhance(session.model, settings, progress, mesh=mesh, on_mesh=keep_mesh, prepared=prepared)
            job.check()  # stopped in its last step: not kept
            if getattr(result, "made_with", None) is None:  # what it was made with, kept with it as a variation
                result.made_with = {"settings": dict(args.get("settings") or {}), "step": args.get("step") or "both",
                                    "parts": args.get("parts"), "flags": args.get("flags") or {}, "pose": args.get("pose"),
                                    "bones": {k: list(v) for k, v in (options.bones or {}).items()} or None,
                                    "attach": _places_json(options.attach),
                                    "clean": args.get("clean") if isinstance(args.get("clean"), list) and options.clean else None}
            self._keep(key, result)
            session.result, session.result_id = result, _key_id(key)
            return {**self._result_json(session), "kept": kept is not None, "mesh_reused": mesh is not None}

        name = session.model.variant or session.model.name
        label = f"Evening out {name}" if only_mesh else f"Enhancing {name}"
        return {"job": self.jobs.start(label, run, stoppable=True).id}

    def cmd_enhance_mesh(self, args: dict) -> dict:
        """Whether the evened-out mesh for these parts, pose and step-1 settings is kept from an earlier
        Generate (so generating with other displacement settings starts from it)."""
        session = self._session(args)
        options = mesh_options(args)
        settings = self._enhance_settings(args.get("settings") or {}, options)
        with self.lock:
            mesh = self.meshes.get(mesh_key(session, options, settings))
        return {"kept": mesh is not None, "vertices": mesh.resampled.n_vertices if mesh else 0,
                "triangles": mesh.resampled.n_faces if mesh else 0}

    # ------------------------------------------------------------ textures made ready for displacement

    def _detail_maps(self, session: Session, options: MeshOptions, settings):
        """The normal maps displacement would read, and the vertex spacing the mesh settings give."""
        from ..geometry.subdivide import edge_length_for_vertex_count
        from ..pipeline import detail_maps

        source = session.build(options)
        maps = detail_maps(session.model, source, session.model.materials, settings)
        return maps, edge_length_for_vertex_count(source.surface_area(), max(int(settings.target_vertices), 4))

    def _upscale_key(self, session: Session, options: MeshOptions, settings, dm, spacing: float, h: int, w: int) -> tuple:
        """What a normal map made ready depends on: the model file, its parts and pose (the UVs covered),
        the texture, the texture settings, and the factor and model those give it here."""
        from ..pipeline import UPSCALE_SETTINGS, plan_upscale

        imported = settings.imported_maps.get(dm.key)
        if imported:  # a file upscaled elsewhere: the other texture settings don't come into it
            return (session.sid, _file_id(session.model.path), dm.key, _options_key(options), dm.green,
                    "imported", _file_id(Path(imported)))
        factor, model = plan_upscale(settings, dm.texel, spacing, dm.codec, h, w)
        return (session.sid, _file_id(session.model.path), dm.key, _options_key(options), dm.green,
                tuple(getattr(settings, k) for k in UPSCALE_SETTINGS), factor, str(model.path) if model else "")

    def _prepared_maps(self, session: Session, options: MeshOptions, settings, job: Job | None = None,
                       keys: list[str] | None = None, make: bool = True):
        """The normal maps displacement with these settings reads, each made ready (cleaned up and upsampled as
        the texture settings ask) and kept, so Displace and the Textures tab share them. ``make`` False only
        says which are ready. Returns (what the page shows of each, the maps ready by key, whether any was made)."""
        from ..pipeline import upscale_normal_map

        maps, spacing = self._detail_maps(session, options, settings)
        if keys is not None:
            maps = [dm for dm in maps if dm.key in keys]
        model = session.model
        shown, found, made = [], {}, False
        for i, dm in enumerate(maps):
            tex = model.textures[dm.key]
            img = tex.decode()
            h, w = img.shape[:2]
            k = self._upscale_key(session, options, settings, dm, spacing, h, w)
            with self.lock:
                up = self.upscaled.get(k)
                if up is not None:
                    self.upscaled.move_to_end(k)
            if up is None and make:
                if job is not None:
                    job.report(0.2 * i / len(maps), f"Making {tex.name} ready ({i + 1} of {len(maps)})")
                info = model.materials[dm.materials[0]] if dm.materials[0] < len(model.materials) else None
                progress = (lambda f, m, i=i, name=tex.name: job.report(0.2 * (i + f) / len(maps), f"{name}: {m}")) if job else None
                up = upscale_normal_map(model, info, img, dm.all_uv, dm.green, dm.texel, spacing, settings, dm.key,
                                        dm.codec, progress)
                if job is not None:
                    job.check()
                self._keep_upscaled(k, up)
                made = True
            if up is not None:
                found[dm.key] = up
            shown.append({"key": dm.key, "name": tex.name, "size": [w, h], "texel_mm": dm.texel * 1000,
                          "materials": [model.materials[m].name if m < len(model.materials) else str(m) for m in dm.materials],
                          "ready": up is not None, "factor": up.factor if up else None,
                          "imported": settings.imported_maps.get(dm.key) or None,
                          "up_size": [w * up.factor, h * up.factor] if up else None,
                          "steps": list(up.steps) if up else [], "warnings": list(up.warnings) if up else []})
        return shown, found, made

    def _keep_upscaled(self, key: tuple, up: Any) -> None:
        with self.lock:
            self.upscaled[key] = up
            self.upscaled.move_to_end(key)
            while len(self.upscaled) > 1 and (len(self.upscaled) > self.KEEP_UPSCALED
                                              or sum(u.nbytes for u in self.upscaled.values()) > self.KEEP_UPSCALED_BYTES):
                self.upscaled.popitem(last=False)

    def cmd_texture_maps(self, args: dict) -> dict:
        """The normal maps Displace will read with these settings, and whether each is ready (made with the
        texture settings as they are, for the vertex spacing the mesh settings give)."""
        session = self._session(args)
        options = mesh_options(args)
        settings = self._enhance_settings(args.get("settings") or {}, options)
        shown, _found, _made = self._prepared_maps(session, options, settings, make=False)
        _maps, spacing = self._detail_maps(session, options, settings)
        return {"maps": shown, "spacing_mm": spacing * 1000}

    def cmd_texture_upscale(self, args: dict) -> dict:
        """Make the normal maps ready (the Textures tab's step): ``keys`` chooses some, else all of them."""
        session = self._session(args)
        options = mesh_options(args)
        settings = self._enhance_settings(args.get("settings") or {}, options)
        keys = args.get("keys")
        if isinstance(keys, str):
            keys = [k for k in keys.split(",") if k]

        def run(job: Job):
            shown, _found, _made = self._prepared_maps(session, options, settings, job, keys)
            job.check()
            return {"maps": shown}

        name = session.model.variant or session.model.name
        return {"job": self.jobs.start(f"Upscaling {name}'s textures", run, stoppable=True).id}

    def cmd_texture_crop(self, args: dict) -> bytes:
        """A piece of a normal map made ready, before (``which=before``) or after the texture settings, drawn at
        ``w`` x ``h``: the part ``x0..x1`` by ``y0..y1`` of it (fractions; outside the texture is grey). The
        page's before/after view asks for these as it pans and zooms, so texels stay crisp however far in."""
        session = self._session(args)
        key = str(args.get("key") or "")
        options = mesh_options(_parse_lists(args))
        settings = self._enhance_settings(_json_arg(args.get("settings")) or {}, options)
        _shown, found, _made = self._prepared_maps(session, options, settings, make=False, keys=[key])
        up = found.get(key)
        if up is None:
            raise AppError("This texture hasn't been upscaled with these settings yet.")
        rect = tuple(float(args.get(k, d)) for k, d in (("x0", 0), ("y0", 0), ("x1", 1), ("y1", 1)))
        size = tuple(min(max(int(args.get(k, 512)), 16), 4096) for k in ("w", "h"))
        return crop_png(up, str(args.get("which", "after")) != "before", rect, size)

    def _keep(self, key: tuple, result: Any) -> None:
        with self.lock:
            self.generated[key] = result
            self.generated.move_to_end(key)
            while len(self.generated) > self.KEEP_GENERATED:
                self.generated.popitem(last=False)

    def _show_kept(self, session: Session) -> None:
        """A model opened again shows the enhanced model last generated from it, if that's still kept."""
        file = _file_id(session.model.path)
        with self.lock:
            kept = list(self.generated.items())
        for key, result in reversed(kept):
            if key[:2] == (session.sid, file):
                session.result, session.result_id = result, _key_id(key)
                break

    def _result_json(self, session: Session) -> dict:
        r = session.result
        saved = getattr(r, "saved", None)
        if saved:  # a kept variation: as it was shown when it was made
            return {"id": session.result_id, "stats": {**r.stats(), **(saved.get("stats") or {})},
                    "size_mm": ((r.displaced.bounds()[1] - r.displaced.bounds()[0]) * 1000).round(2).tolist(),
                    "fields": list(saved.get("fields") or []), "warnings": list(r.warnings),
                    "displaced": r.displaced_by_textures, "variation": r.variation}
        st = r.stats()
        model = session.model
        return {"id": session.result_id, "stats": st, "variation": getattr(r, "variation", None),
                "size_mm": ((r.displaced.bounds()[1] - r.displaced.bounds()[0]) * 1000).round(2).tolist(),
                "fields": [{"material": model.materials[m].name if m < len(model.materials) else str(m),
                            "texture": model.textures[f.texture].name if f.texture in model.textures else f.texture,
                            "convention": f.field.convention, "texel_mm": f.texel_size * 1000, "steps": f.steps}
                           for m, f in r.fields.items()],
                "warnings": list(r.warnings), "displaced": r.displaced_by_textures}

    # ------------------------------------------------------------ saved variations

    def _variations_place(self, args: dict) -> tuple[Path, str | None, Session | None]:
        """Where the variations of the model open as ``sid`` (or of the library model ``model``, file model
        ``variant``) are kept, which model of the file they belong to, and the open model if any."""
        session = self._session(args) if args.get("sid") else None
        if session is not None:
            entry = session.entry
            variant = session.model.variant if session.model.variants else None
        else:
            entry = self._entry(str(args.get("model") or ""))
            variant = str(args.get("variant") or "") or None
        if entry is None or entry.config is not None:
            raise AppError("Variations are kept for models in the library (not for configurable ones yet).")
        if entry.importer == "package":
            folder = entry.path.parent
        else:
            rel = self._overlay_rel(entry)
            if rel is None:
                raise AppError("That model isn't in one of the game's folders.")
            folder = package.package_folder(self._store_root(entry.game), rel)
        return variations.folder_of(folder), variant, session

    def _variations_json(self, folder: Path, variant: str | None) -> list[dict]:
        return variations.listed(folder, variant)

    def cmd_variations(self, args: dict) -> dict:
        """The variations kept of a model, newest first."""
        try:
            folder, variant, _session = self._variations_place(args)
        except AppError as exc:
            return {"items": [], "folder": None, "why": str(exc)}
        return {"items": self._variations_json(folder, variant), "folder": str(folder)}

    def cmd_variation_save(self, args: dict) -> dict:
        """Keep the enhanced model shown as a variation named ``name`` (a job), with the settings, parts,
        options and pose it was made with."""
        from ..thumbnails import albedo_textures, png_bytes, render

        folder, variant, session = self._variations_place(args)
        if session is None or session.result is None:
            raise AppError("Enhance the model first (Mesh or Displace tab).")
        result, shown = session.result, self._result_json(session)
        name = str(args.get("name") or "").strip() or f"{shown['stats']['vertices']:,} vertices"
        made = getattr(result, "made_with", None) or {}
        info = {"variant": variant, "model": {"label": session.entry.label, "stem": session.entry.stem},
                "settings": made.get("settings") or {}, "step": made.get("step") or "both",
                "mesh": {"parts": made.get("parts"), "flags": made.get("flags") or {}, "pose": made.get("pose"),
                         **{k: made[k] for k in ("bones", "attach") if made.get(k)}, "clean": made.get("clean") or None},
                "result": {k: shown[k] for k in ("stats", "size_mm", "fields", "warnings", "displaced")},
                "from": getattr(result, "variation", None)}

        def run(job: Job):
            job.report(0.1, "Drawing its picture")
            try:
                thumb = png_bytes(render(result.displaced, albedo_textures(session.model, result.displaced), 256))
            except Exception:  # noqa: BLE001 - a variation without a picture is still kept
                thumb = None
            job.report(0.4, "Writing the mesh")
            try:
                row = variations.save(folder, name, result.displaced, info, thumb)
            except (OSError, FormatError) as exc:
                raise AppError(f"The variation couldn't be saved: {exc}") from exc
            session.result.variation = row["id"]
            return {"variation": row, "items": self._variations_json(folder, variant)}

        return {"job": self.jobs.start(f"Saving {name}", run).id}

    def cmd_variation_open(self, args: dict) -> dict:
        """Show a kept variation as the model's enhanced model (to view or export it)."""
        from ..pipeline import EnhanceResult

        folder, _variant, session = self._variations_place(args)
        if session is None:
            raise AppError("This model was closed; open it again.")
        vid = str(args.get("id") or "")
        try:
            row = variations.read(folder, vid)
            mesh = variations.mesh_of(folder, vid)
        except FormatError as exc:
            raise AppError(str(exc)) from exc
        made = row.get("result") or {}
        result = EnhanceResult(mesh, mesh, mesh, {}, list(session.model.materials), list(made.get("warnings") or []),
                               bool(made.get("displaced", True)))
        result.saved, result.variation = made, vid
        result.made_with = {"settings": row.get("settings") or {}, "step": row.get("step") or "both",
                            **{k: (row.get("mesh") or {}).get(k) for k in ("parts", "flags", "pose", "bones", "attach", "clean")}}
        session.result, session.result_id = result, f"var-{vid}"
        return {**self._result_json(session), "saved": row}

    def cmd_variation_rename(self, args: dict) -> dict:
        folder, variant, _session = self._variations_place(args)
        try:
            row = variations.rename(folder, str(args.get("id") or ""), str(args.get("name") or ""))
        except (OSError, ValueError, FormatError) as exc:
            raise AppError(f"It couldn't be renamed: {exc}") from exc
        return {"variation": row, "items": self._variations_json(folder, variant)}

    def cmd_variation_delete(self, args: dict) -> dict:
        folder, variant, session = self._variations_place(args)
        vid = str(args.get("id") or "")
        try:
            variations.delete(folder, vid)
        except (OSError, FormatError) as exc:
            raise AppError(f"It couldn't be deleted: {exc}") from exc
        if session is not None and getattr(session.result, "variation", None) == vid:
            session.result.variation = None  # still shown, but kept no more
        return {"items": self._variations_json(folder, variant)}

    def cmd_variation_thumb(self, args: dict) -> bytes | None:
        try:
            folder, _variant, _session = self._variations_place(args)
        except AppError:
            return None
        return variations.thumb_of(folder, str(args.get("id") or ""))

    PRESETS = {"painter": "For Model Workshop"}  # one-click exports: what each writes is set in cmd_export
    # what a GLB keeps of a model's animations at most: every one, up to this many bytes of keys (after the
    # tracks that hold still are cut down to one key), the animation posed first, then the rest in the game's
    # order; a GLB can't pass 4 GB, and Model Workshop reads it whole into memory
    ANIMATION_BYTES = 1 << 30

    def cmd_export(self, args: dict) -> dict:
        """Export the model shown (``which``: original or enhanced) in a ``format`` and ``units``, or as a
        ``preset``: "painter" writes a GLB with the textures and materials (Y up, in metres as glTF is), named
        ``<name>_for_workshop.glb``, for Model Workshop, which makes it watertight, cuts it and paints it. Its
        skeleton comes with it, and the model's animations (``animations``: false leaves them out; a plain GLB
        takes them when it's true), so Model Workshop can pose it: only the original model, whose mesh is weighted
        to its bones, can take them."""
        session = self._session(args)
        which = str(args.get("which") or "enhanced")
        preset = str(args.get("preset") or "")
        if preset and preset not in self.PRESETS:
            raise AppError(f"There's no export preset '{preset}'.")
        _shown_kind(which)
        if preset == "painter":
            # (mm: a GLB is written in metres, glTF's own unit, unless asked for other units)
            args = {**args, "format": ".glb", "units": "mm", "textures": True}
        if which == "enhanced":
            if session.result is None:
                raise AppError("Enhance the model first, or export the original.")
            mesh = session.result.displaced
        else:
            mesh = session.build(mesh_options(args))
        if mesh.n_faces == 0:
            raise AppError("There's nothing to export: no parts are switched on.")
        ext = str(args.get("format") or ".stl").lower()
        if ext in retired.FORMATS:
            raise AppError(PAINTED_3MF_MOVED)
        if ext not in FORMATS:
            raise AppError(f"Can't export {ext} files.")
        scale = UNITS.get(str(args.get("units") or "mm"), 1000.0)
        folder = Path(args.get("folder") or self.config.export_folder)
        base = _safe_name(str(args.get("name") or Path(session.model.variant or session.model.name).stem))
        if preset == "painter":
            base += "_for_workshop"
        model = session.model
        with_animations = ext == ".glb" and bool(args.get("animations", preset == "painter"))

        def run(job: Job):
            opts = ExportOptions(scale=scale, material_names=[m.name for m in model.materials], progress=job.report)
            pictures = _Pictures(model)  # each texture made once, so it's written once
            if args.get("textures", True) and ext in (".obj", ".glb"):
                opts.textures = _albedo(model, mesh, pictures)
            if preset == "painter":  # Model Workshop's interchange format: every texture role, and its marker
                job.report(0.05, "Normal and height maps")
                opts.maps = _material_maps(model, mesh, pictures)
                opts.interchange, opts.generator = True, f"Dark STL {__version__}"
                opts.print_size = _print_sized(session, which, args)
                # its parts by name, to leave any out in Model Workshop, and every texture found, with its role
                opts.part_names = [p.name for p in model.parts] if model.parts else None
                job.report(0.1, "Every texture")
                opts.listed_textures = _listed_textures(model, pictures)
            out_mesh = mesh
            out = {}
            if ext == ".glb":  # the skeleton too, standing in the pose the mesh is in
                out_mesh, opts.skeleton, opts.skin, affine = self._export_skeleton(session, which, args, mesh)
                if with_animations and opts.skin is not None:
                    opts.animations, left_out = self._export_animations(session, args, affine, job, scale / 1000.0)
                    out = {"animations": len(opts.animations), "animations_left_out": left_out}
                elif with_animations and model.animations is not None:
                    out = {"animations": 0, "animations_note": "The enhanced model's vertices are new, so they aren't "
                           "weighted to its bones: export the original to pose it with the game's animations."
                           if which == "enhanced" else "Its mesh isn't weighted to its bones, so it can't take the "
                           "animations."}
            job.report(0.8, "Writing")
            path = export_mesh(out_mesh, _free_name(folder / f"{base}{ext}"), opts)
            return {"path": str(path), "bytes": path.stat().st_size, **out}

        return {"job": self.jobs.start(f"Exporting {base}{ext}", run, stoppable=True).id}

    def _cleaned_frame(self, session: Session, options: MeshOptions, world: np.ndarray) -> np.ndarray:
        """Bone matrices ``world`` moved, turned and scaled as the Clean tab's transform moves the model."""
        if not options.clean or not options.clean.transform():
            return world
        affine = session.cleaned(options).affine
        return world if affine is None else affine @ world

    def _export_skeleton(self, session: Session, which: str, args: dict, mesh: TriMesh):
        """(mesh, skeleton, skin, affine) for a GLB: the model's bones in the pose the mesh shows, and for the
        original model its weights, so the glTF's skeleton stands in that pose with the mesh bound to it, and the
        Clean tab's transform that moved them (or None). An enhanced model's vertices are new, so it gets the
        skeleton without weights."""
        model = session.model
        rig = model.rig
        if rig is None or which not in ("original", "enhanced"):
            return mesh, None, None, None
        if which == "enhanced":
            made = getattr(session.result, "made_with", None) or {}
            if any(isinstance(op, dict) and op.get("op") == "transform" for op in made.get("clean") or []):
                return mesh, None, None, None
            try:
                world = posing.bone_world(rig, parse_pose(made.get("pose")), parse_bones(made.get("bones")))
            except (FormatError, AppError):
                return mesh, None, None, None
            return mesh, (list(rig.names), rig.parents, world), None, None
        options = mesh_options(_parse_lists(args))
        affine = session.cleaned(options).affine if options.clean else None
        if "pose" not in mesh.metadata and mesh.metadata.get("skin") is None and not model.adjusts_bones:
            try:  # posed by its importer: the same pose from its skeleton, which keeps the weights
                posed = posing.pose_adjusted(model, dataclasses.replace(options, flags={
                    **{o.key: o.default for o in model.options}, **options.flags}))
            except FormatError:
                return mesh, None, None, None
            mesh = cleanup.apply(posed, options.clean).mesh if options.clean else posed
        world = mesh.metadata.get("pose")
        if world is None:
            world = rig.bind_world if options.pose is None and not options.bones else \
                posing.bone_world(rig, options.pose, options.bones)
        if affine is not None:  # moved, turned or sized on the Clean tab: the bones with it
            world = affine @ world
        skin = mesh.metadata.get("skin")
        return mesh, (list(rig.names), rig.parents, world), skin, affine

    def _export_animations(self, session: Session, args: dict, affine: np.ndarray | None,
                           job: Job, scale: float = 1.0) -> tuple[list[GlbAnimation], int]:
        """The model's animations for a GLB, every bone's local matrix at each frame (bones an animation doesn't
        move keep their bind pose, as the Pose tab poses them), the roots moved by the Clean tab's ``affine`` as the
        skeleton is, baked into the GLB's keys (``scale``: its units per metre) as each is read; and how many were
        left out: past :attr:`ANIMATION_BYTES`, or unreadable. The animation
        the model is posed in comes first."""
        model = session.model
        rig, anims = model.rig, model.animations
        if rig is None or anims is None:
            return [], 0
        try:
            infos = [i for i in anims.list() if int(getattr(i, "frames", 0) or 0) > 0]
        except Exception:  # noqa: BLE001 - a broken animation archive leaves the GLB without them
            return [], 0
        pose = parse_pose(args.get("pose"))
        if pose is not None:
            infos.sort(key=lambda i: i.name != pose[0])
        bones = len(rig.names)
        index = {n: i for i, n in enumerate(rig.names)}
        roots = np.array([int(p) < 0 or int(p) >= bones or int(p) == i for i, p in enumerate(rig.parents)], bool)
        bind = np.asarray(rig.bind_local, np.float64).reshape(-1, 4, 4)
        out, left_out, budget = [], 0, self.ANIMATION_BYTES
        for n, info in enumerate(infos):
            job.report(0.2 + 0.6 * n / len(infos), f"Animation {n + 1:,} of {len(infos):,} ({info.name})")
            frames = int(info.frames)
            try:
                if rig.pose_all is not None:
                    names, local = rig.pose_all(info.name)
                else:
                    sampled = [rig.pose_locals(info.name, f) for f in range(frames)]
                    names, local = sampled[0][0], np.stack([f[1] for f in sampled])
            except Exception:  # noqa: BLE001 - an animation that can't be read is left out
                left_out += 1
                continue
            local = np.asarray(local, np.float64).reshape(len(local), -1, 4, 4)
            full = np.repeat(bind[None], len(local), axis=0)
            for j, name in enumerate(names):
                i = index.get(name)
                if i is not None and j < local.shape[1]:
                    full[:, i] = local[:, j]
            if affine is not None:  # moved, turned or sized on the Clean tab: the skeleton's roots with it
                full[:, roots] = affine @ full[:, roots]
            fps = float(getattr(info, "fps", 0) or 0)
            duration = float(getattr(info, "duration", 0) or 0)
            if fps <= 0:
                fps = (len(full) - 1) / duration if duration > 0 and len(full) > 1 else 30.0
            extras = {"fps": round(fps, 3)}
            if getattr(info, "source", ""):
                extras["source"] = str(info.source)
            anim = bake_animation(GlbAnimation(str(info.name), np.arange(len(full)) / fps, full, extras), scale)
            if anim.nbytes > budget:
                left_out += 1
                continue
            budget -= anim.nbytes
            out.append(anim)
        return out, left_out

    def _forget_models(self) -> None:
        with self.lock:
            self.sessions.clear()
            self.part_models.clear()
            self.textures_png.clear()
            self.generated.clear()
            self.meshes.clear()
            self.upscaled.clear()


def _problem_text(exc: BaseException) -> str:
    """What went wrong, in one line, for the game's Problems list (an error in Dark STL itself with what it was,
    for a report)."""
    if not isinstance(exc, (AppError, FormatError, OSError)):
        text = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
        return f"Dark STL couldn't read it (a problem in Dark STL: {type(exc).__name__}{': ' + text if text else ''})"[:300]
    info = error_info(exc)
    return info["error"].strip().splitlines()[0][:300]


def _collection_json(path: Path, data: dict) -> dict:
    return {"path": str(path), "game": str(data["game"]), "models": len(data.get("models") or []),
            "updated": data.get("updated"), "sources": data.get("sources") or []}


def _texture_where(ref: str) -> str:
    """Where a texture an importer listed is, for the picker: the file that holds it (from its reference:
    ``<file>|<name>``, ``<package>|<object>``, ``ue4|<asset>``, ``archive|<archive>|<hash>|<name>``...)."""
    parts = ref.split("|")
    if parts[0] in ("ue4", "archive", "loose"):
        parts = parts[1:]
    if len(parts) > 1:
        return parts[0]
    return parts[0].replace("\\", "/").rpartition("/")[0] if ref.startswith(("ue4|", "loose|")) else parts[0]


def _texture_key(name: str) -> str:
    """A texture's name, the same however its folders are written (a Cyberpunk depot path)."""
    return name.lower().replace("\\", "/")


def _is_under(path: Path, root: Path) -> bool:
    try:
        Path(path).relative_to(root)
        return True
    except ValueError:
        return False


def _number(value) -> float | None:
    try:
        return None if value is None or value == "" else float(value)
    except (TypeError, ValueError):
        return None


def _flag(value) -> bool | None:
    """A filter that's on (True), off (False) or not set (None), as the page sends it."""
    if value is None or value == "":
        return None
    if isinstance(value, str):
        return value.lower() in ("1", "true", "yes")
    return bool(value)


def _key_id(key: tuple) -> str:
    return hashlib.sha1(repr(key).encode("utf-8")).hexdigest()[:12]


def _importable(name: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(name) is not None


def _dialog_patterns() -> list[str]:
    """The importers' file filters as the window's open dialog takes them: "Name (*.a;*.b)"."""
    from ..importers import IMPORTERS

    out = []
    for imp in IMPORTERS:
        name, _, globs = imp.file_filter.partition("(")
        if globs:
            out.append(f"{name.strip()} ({';'.join(globs.rstrip(')').split())})")
    return out + ["All files (*.*)"]


def _parse_lists(args: dict) -> dict:
    """Mesh options as they come in a URL: parts=0,2 and flags=bones:1,mm:0."""
    out = dict(args)
    if isinstance(args.get("parts"), str):
        out["parts"] = [int(p) for p in args["parts"].split(",") if p != ""] if args["parts"] != "all" else None
    if isinstance(args.get("flags"), str):
        out["flags"] = {k: v == "1" for k, _, v in (f.partition(":") for f in args["flags"].split(",") if f)}
    return out


def _shown_kind(which: str) -> None:
    """Refuses a model the 3D view no longer shows: the Finished model and the Pieces went with Finish and Cut
    (moved to Model Workshop in 0.55.0)."""
    if which in ("finished", "pieces"):
        raise AppError("Finish and Cut moved to Model Workshop: export the Original or Enhanced model for Model "
                       "Workshop (Export tab) to make it watertight or cut it there.")
    if which not in ("original", "enhanced"):
        raise AppError(f"There's no '{which}' model: show the Original or Enhanced model.")


class _Pictures:
    """A model's textures as an export writes them, each made once, so a GLB writes the same array once
    however many materials or lists name it: as decoded (colour), as a normal map in glTF's convention (a
    DirectX map's green turned over, Z rebuilt; the convention the importer says or else the one the map's
    slopes show, as Enhance finds it), or as a grey height map. None when it can't be read."""

    def __init__(self, model: SourceModel):
        self.model = model
        self.made: dict[tuple, np.ndarray | None] = {}

    def _make(self, key: str | None, kind: str, make) -> np.ndarray | None:
        if not key or key not in self.model.textures:
            return None
        if (key, kind) not in self.made:
            try:
                self.made[(key, kind)] = make(self.model.textures[key].decode())
            except Exception:  # noqa: BLE001 - exported without that texture
                self.made[(key, kind)] = None
        return self.made[(key, kind)]

    def colour(self, key: str | None) -> np.ndarray | None:
        return self._make(key, "c", lambda img: img)

    def normal(self, key: str | None, green: str | None) -> np.ndarray | None:
        from ..textures import heightmap as hm

        def make(img):
            convention = green or None
            if convention not in ("directx", "opengl"):
                step = max(1, max(img.shape[:2]) // 2048)  # big maps: every other texel shows it as well
                convention = hm.detect_convention(img[::step, ::step])[0]
            return gltf_normal_map(img, convention)

        return self._make(key, "n", make)

    def height(self, key: str | None) -> np.ndarray | None:
        return self._make(key, "h", height_picture)


def _material_maps(model: SourceModel, mesh: TriMesh, pictures: _Pictures | None = None) -> dict[int, MaterialMaps]:
    """Each material's normal, height and detail normal maps for Model Workshop's GLB, as its interchange format
    has them (see :class:`_Pictures`): normal maps in glTF's convention, height maps grey. A texture several
    materials use is made once."""
    pictures = pictures or _Pictures(model)
    normal, height = pictures.normal, pictures.height

    out = {}
    for m in np.unique(mesh.face_material):
        m = int(m)
        if m >= len(model.materials):
            continue
        info = model.materials[m]
        maps = MaterialMaps(normal=normal(info.normal, info.normal_green), normal_repeat=tuple(info.normal_scale),
                            height=height(info.height),
                            detail_normal=normal(info.detail_normal, info.normal_green),
                            detail_repeat=tuple(info.detail_scale))
        if maps.normal is not None or maps.height is not None or maps.detail_normal is not None:
            out[m] = maps
    return out


def _print_sized(session, which: str, args: dict) -> bool:
    """Whether the Clean tab sized the model exported to print (a print height or a scale): Model Workshop
    then keeps its size."""
    steps = (getattr(session.result, "made_with", None) or {}).get("clean") if which == "enhanced" else args.get("clean")
    if isinstance(steps, str):
        try:
            steps = json.loads(steps)
        except ValueError:
            steps = None
    for step in steps or []:
        if isinstance(step, dict) and step.get("op") == "transform":
            if float(step.get("height_mm") or 0) > 0 or float(step.get("scale") or 1) != 1:
                return True
    return False


def _albedo(model: SourceModel, mesh: TriMesh, pictures: _Pictures | None = None) -> dict[int, np.ndarray]:
    pictures = pictures or _Pictures(model)
    out = {}
    for m in np.unique(mesh.face_material):
        m = int(m)
        if m < len(model.materials) and model.materials[m].albedo in model.textures:
            img = pictures.colour(model.materials[m].albedo)
            if img is not None:
                out[m] = img
    return out


def texture_role(name: str) -> str:
    """A texture's role by its name, as the importers' rules have it: the suffix FromSoftware's textures end
    in (``_a`` colour, ``_n`` normal...), else the words Gearbox's and most tools' names carry (``_Dif``, ``_Nrm``,
    ``_BaseColor``, ``_Spec``...). "albedo", "normal", "height", "specular", or "other" when the name doesn't
    say."""
    from ..importers.borderlands import materials as named
    from ..importers.fromsoft import materials as suffixed

    stem = re.sub(r"\.[A-Za-z0-9]{2,4}$", "", str(name).replace("\\", "/").rsplit("/", 1)[-1])
    role = suffixed.role_from_name(stem)
    if role == suffixed.ROLE_DETAIL_NORMAL:
        return "normal"
    return role if role != suffixed.ROLE_OTHER else named.role_from_name(stem)


def _listed_textures(model: SourceModel, pictures: _Pictures) -> list[tuple[str, np.ndarray, str]]:
    """Every texture found for the model, (name, picture, role), in the Textures tab's order, for Model
    Workshop's list of them (docs/INTERCHANGE.md §4.5). The role is what a material uses it for (its colour,
    "colour"; its normal map, "normal"; its detail normal map, "detailNormal"; its height map, "height"; its
    specular mask, "other"), else what its name says (the importers' rules, :func:`texture_role`), else
    "normal" when it looks like a normal map, else "other". Normal and detail normal maps are written in
    glTF's convention and height maps grey, as the materials' own are (the same arrays, so each is written
    once); a texture that can't be read is left out."""
    from ..importers.wavefront import looks_like_normal_map

    uses: dict[str, tuple[str, str | None]] = {}  # a texture -> its role and, for a normal map, its convention
    for m in model.materials:
        for key, role in ((m.albedo, "colour"), (m.normal, "normal"), (m.detail_normal, "detailNormal"),
                          (m.height, "height"), (m.specular, "other")):
            if key and key not in uses:  # (the first material and role that names it)
                uses[key] = (role, m.normal_green)
    greens = {m.normal_green for m in model.materials if m.normal and m.normal_green}
    model_green = greens.pop() if len(greens) == 1 else None  # how the model's normal maps are made, when one way
    out = []
    for key in sorted(model.textures):
        name = model.textures[key].name or key
        role, green = uses.get(key, (None, model_green))
        if role is None:
            role = {"albedo": "colour", "normal": "normal", "height": "height"}.get(texture_role(name), "other")
            if role == "other" and texture_role(name) == "other":
                img = pictures.colour(key)
                if img is not None and img.ndim == 3 and img.shape[2] >= 3:
                    step = max(1, max(img.shape[:2]) // 256)  # (a sample tells)
                    if looks_like_normal_map(img[::step, ::step]):
                        role = "normal"
        if role in ("normal", "detailNormal"):
            img = pictures.normal(key, green)
        elif role == "height":
            img = pictures.height(key)
        else:
            img = pictures.colour(key)
        if img is not None:
            out.append((name, img, role))
    return out


def _json_arg(value):
    """An argument the page sends as JSON in a URL (binary commands take their arguments as query strings)."""
    return json.loads(value) if isinstance(value, str) else value


def _factor(value) -> int:
    """The upsampling factor setting: 0 (automatic), 2 or 4."""
    try:
        n = int(value or 0)
    except (TypeError, ValueError):
        return 0
    return n if n in (2, 4) else 0


def crop_png(up, upscaled: bool, rect: tuple, size: tuple) -> bytes:
    """``rect`` = (x0, y0, x1, y1) of a map made ready (fractions of it), drawn at ``size`` = (w, h) px:
    texels are blocks when magnified and averaged when there are more than pixels."""
    from PIL import Image

    H, W = (up.p if upscaled else up.p0).shape
    x0, y0, x1, y1 = rect
    w, h = size
    if x1 <= x0 or y1 <= y0:
        raise AppError("Nothing to show: the view is empty.")
    canvas = Image.new("RGBA", (w, h), (52, 52, 56, 255))
    px0, px1 = max(int(np.floor(x0 * W)), 0), min(int(np.ceil(x1 * W)), W)
    py0, py1 = max(int(np.floor(y0 * H)), 0), min(int(np.ceil(y1 * H)), H)
    if px1 > px0 and py1 > py0:
        sx, sy = w / ((x1 - x0) * W), h / ((y1 - y0) * H)  # output pixels per texel
        step = max(int(1 / min(sx, sy)) // 2, 1) if min(sx, sy) < 0.5 else 1  # far out: every nth texel will do
        rgba = up.normal_map(upscaled, (py0, py1, px0, px1))[::step, ::step]
        piece = Image.fromarray(np.ascontiguousarray(rgba))
        pw, ph = max(int(round((px1 - px0) * sx)), 1), max(int(round((py1 - py0) * sy)), 1)
        piece = piece.resize((pw, ph), Image.NEAREST if min(sx, sy) >= 1 else Image.BOX)
        canvas.paste(piece, (int(round((px0 - x0 * W) * sx)), int(round((py0 - y0 * H) * sy))))
    buf = io.BytesIO()
    canvas.save(buf, "PNG", compress_level=1)
    return buf.getvalue()


def texture_png(img: np.ndarray, max_size: int) -> bytes:
    from PIL import Image

    arr = img if img.dtype == np.uint8 else np.clip(img * 255, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.dstack([arr, arr, arr])
    pil = Image.fromarray(np.ascontiguousarray(arr[..., :4] if arr.shape[2] >= 4 else arr[..., :3]))
    if max(pil.size) > max_size:
        pil.thumbnail((max_size, max_size))
    buf = io.BytesIO()
    pil.save(buf, "PNG", compress_level=1)
    return buf.getvalue()


def _safe_name(name: str) -> str:
    cleaned = "".join("-" if c in '<>:"/\\|?*' else c for c in name).strip().rstrip(". ")
    return cleaned or "model"


def _free_name(path: Path) -> Path:
    """``path``, or ``name (2).ext`` and so on if that file exists already."""
    if not path.exists():
        return path
    for n in range(2, 1000):
        candidate = path.with_name(f"{path.stem} ({n}){path.suffix}")
        if not candidate.exists():
            return candidate
    return path


def _changed_at(source: Path) -> float | None:
    """When a game file last changed: a file kept inside an archive or package (a Borderlands package's
    object, a file in a pak or archive) changes with it. None when it isn't there."""
    for p in (source, *source.parents):
        try:
            st = p.stat()
        except OSError:
            continue
        if p == source or stat.S_ISREG(st.st_mode):
            return st.st_mtime
        return None  # a folder: the file isn't in it
    return None
