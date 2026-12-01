"""Open one model from a game without adding the game (Open one model › From a game).

A mixin of :class:`darkstl.app.service.Service`. ``peek_start`` reads a game folder's models into a library of
their own that isn't merged into the app's (a job: the first time a game's archives are read through once; the
scan is kept, as an added folder's is, so the next time and *Add the game* afterwards are instant).
``peek_search`` lists them by name, name in the game, file or kind, and a model of that list opens on the normal
model page with the game behind it (its names, textures, related models and animations): :meth:`_entry` finds
it in the peek after the library. Nothing joins the library until the user keeps the model (Collect, for that one
model) or adds the game.

The FromSoftware games that keep their models packed (Elden Ring, Dark Souls III, Sekiro, Dark Souls II and the
Prepare to Die Edition) are listed from their archives' file lists, and a model is unpacked when it's opened,
with the files that go with it (its textures, animations, variants), into a folder of the app's cache.
"""

from __future__ import annotations

import difflib
import hashlib
import logging
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import __version__, collect
from ..library import Library, Snapshot, detect_game, folder_relation
from ..model import LOD_SUFFIX, CatalogEntry

log = logging.getLogger(__name__)

KEEP_PEEKS = 4  # games read this way kept at once
SEARCH_LIMIT = 200
_MODEL_GROUPS = ("characters", "parts", "objects", "maps")


@dataclass
class Peek:
    id: str
    root: Path  # the game folder chosen
    game: str
    lib: Library
    plan: Any = None  # a packed FromSoftware game's unpack.Plan: its models are unpacked when opened
    dest: Path | None = None  # where those go (in the app's cache)
    job: str | None = None
    ready: bool = False
    notes: list[str] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)


def peek_id(root: Path) -> str:
    return "p" + hashlib.sha1(os.path.normcase(os.path.abspath(root)).encode("utf-8")).hexdigest()[:10]


def companions(plan, path: str) -> list[str]:
    """The files of a packed FromSoftware game that go with the model at ``path`` (in the game:
    ``/chr/c2010.chrbnd.dcx``): itself, and the files of the same model beside it (its texture packs,
    animations, variants and low-detail copy: ``c2010.texbnd.dcx``, ``c2010_h.texbnd.dcx``,
    ``c2010.anibnd.dcx``), with the parts' shared textures for armour and weapons."""
    folder, _, name = path.lower().rpartition("/")
    stem = LOD_SUFFIX.sub("", name.split(".", 1)[0])
    out = []
    for f in plan.files:
        d, _, n = f.path.lower().rpartition("/")
        if d != folder:
            continue
        if n.startswith((stem + ".", stem + "_")) or (folder.endswith("/parts") and n.startswith("common")):
            out.append(f.path)
    return out or [path]


class PeekCommands:
    """Commands for opening one model from a game (see the module's text)."""

    def _peek_init(self) -> None:
        self.peeks: OrderedDict[str, Peek] = OrderedDict()

    # ------------------------------------------------------------ reading a game's list

    def cmd_peek_start(self, args: dict) -> dict:
        """Read a game folder's models to choose one from (a job), or say the game is in the library already
        (its models are searched there: ``library``)."""
        from .service import AppError

        raw = str(args.get("path") or "").strip().strip('"')
        if not raw:
            raise AppError("Choose the game's folder first.")
        path = Path(os.path.abspath(os.path.expanduser(raw)))
        if not path.is_dir():
            raise AppError(f"There is no folder at {path}. Choose the game's install folder.", kind="missing")
        with self.lock:
            roots = dict(self.library.roots)
        outer, _inner = folder_relation(path, roots)
        held = path if path in roots else outer
        if held is not None:
            return {"peek": f"lib:{roots[held]}", "game": roots[held], "library": True, "job": None}
        game = str(args.get("game") or "").strip() or detect_game(path)
        if not game:
            from ..installs import EXPECTED

            raise AppError("Dark STL doesn't recognise this folder as one of the games it reads. Choose the game in "
                           "the list, then its install folder" + (f" ({EXPECTED.get(str(args.get('game')))})"
                                                                  if args.get("game") in EXPECTED else "") + ".")
        pid = peek_id(path)
        with self.lock:
            kept = self.peeks.get(pid)
            if kept is not None and kept.game == game:
                running = self.jobs.get(kept.job) if kept.job else None
                if kept.ready or (running is not None and running.state == "running"):
                    self.peeks.move_to_end(pid)
                    return {"peek": pid, "game": game, "job": None if kept.ready else kept.job,
                            "count": self._peek_count(kept) if kept.ready else None}
            peek = Peek(pid, path, game, Library())
            peek.lib.arrange = self._arrange
            peek.lib.mark = self._mark
            self.peeks[pid] = peek
            while len(self.peeks) > KEEP_PEEKS:
                self.peeks.popitem(last=False)
        job = self.jobs.start(f"Reading {game}'s models", lambda j: self._peek_read(peek, j), stoppable=True)
        peek.job = job.id
        return {"peek": pid, "game": game, "job": job.id}

    def _peek_read(self, peek: Peek, job) -> dict:
        from ..importers.fromsoft import unpack

        root, game = peek.root, peek.game
        snap = Snapshot.load(self.snapshots, root, game, __version__)
        if snap is not None and snap.unchanged():
            job.report(0.5, f"Getting {root.name} ready")
            snap.kept.restore(root)
            peek.lib.add_scanned(root, snap.game, snap.found, snap.notes, snap.configs)
        else:
            self._scan_folder(peek.lib, root, game, job)  # kept, so Add the game afterwards is instant
        fromsoft = [e for e in peek.lib.entries if e.importer == "fromsoft"]
        if unpack.archives_for(game) is not None and len(fromsoft) < 50 and self._packed(root, game):
            self._peek_packed(peek, job)
        peek.notes = [n for r in peek.lib.roots for n in peek.lib.notes.get(r, [])]
        peek.lib.rearrange()  # with the names the game gives them, kept by the scan
        peek.ready = True
        return {"peek": peek.id, "game": game, "count": self._peek_count(peek), "notes": peek.notes}

    def _peek_packed(self, peek: Peek, job) -> None:
        """List a packed FromSoftware game's models from its archives' file lists (nothing unpacked but the
        game's item text and tables, for the models' names in the game)."""
        from ..importers.fromsoft import catalog, unpack
        from ..library import folder_names
        from ..errors import FormatError
        from .service import AppError, filelists_dir

        dest = self.cache / "single" / collect._folder_name(peek.game)
        try:
            plan = unpack.plan(peek.root, dest, peek.game, self.cache / "archives", filelists_dir(),
                               lambda f, m: job.report(0.9 * f, m))
        except FormatError as exc:
            raise AppError(str(exc)) from None
        job.report(0.92, "Reading the names the game gives its models")
        try:
            unpack.run_files(plan, [f.path for f in plan.files if f.group == "names"])
        except OSError:
            log.warning("Couldn't unpack %s's names", peek.game, exc_info=True)
        models = [dest / f.path.lstrip("/") for f in plan.files
                  if f.group in _MODEL_GROUPS and catalog.MODEL_FILE_RX.search(f.path.rsplit("/", 1)[-1])]
        found = catalog.scan(dest, peek.game, None, models)
        peek.lib = Library(arrange=self._arrange, mark=self._mark)
        peek.lib.add_scanned(dest, peek.game, found, [], [])
        try:
            names = folder_names(dest, peek.game, found)
        except Exception:  # noqa: BLE001 - listed by their file names
            names = {}
        if names:
            self._keep_game_names(peek.game, names)
        peek.plan, peek.dest = plan, dest

    def _peek_count(self, peek: Peek) -> int:
        return sum(1 for e in peek.lib.entries if not peek.lib.hides(e))

    # ------------------------------------------------------------ choosing a model

    def _peek_of(self, pid: str) -> tuple[Library, str, Peek | None]:
        from .service import AppError

        if pid.startswith("lib:"):
            return self.library, pid[4:], None
        with self.lock:
            peek = self.peeks.get(pid)
        if peek is None:
            raise AppError("That game's list isn't open any more: choose the game again.")
        return peek.lib, peek.game, peek

    def cmd_peek_search(self, args: dict) -> dict:
        """The models of a game read with peek_start (or in the library, ``lib:<game>``) whose name, name in the game
        or file holds every word of ``q``, of the kind ``category``: rows to choose one from, the kinds with
        how many each, and, when nothing matches, the names closest to ``q``."""
        lib, game, peek = self._peek_of(str(args.get("peek") or ""))
        if peek is not None and not peek.ready:
            return {"items": [], "total": 0, "categories": [], "ready": False}
        q = str(args.get("q") or "").strip()
        category = str(args.get("category") or "") or None
        offset = max(0, int(args.get("offset") or 0))
        limit = min(SEARCH_LIMIT, max(1, int(args.get("limit") or 60)))
        with self.lock:
            every = lib.query(game, None, None, q)
            kinds: dict[str, int] = {}
            for e in every:
                kinds[e.category] = kinds.get(e.category, 0) + 1
            items = [e for e in every if not category or e.category == category]
            rows = [self._peek_row(e, peek) for e in items[offset:offset + limit]]
        out = {"items": rows, "total": len(items), "ready": True, "game": game,
               "categories": [{"name": k, "count": n} for k, n in kinds.items()],
               "notes": list(peek.notes) if peek else []}
        if q and not items:
            with self.lock:
                labels = {(e.__dict__.get("_game_name") or e.label): None for e in lib.query(game)}
            out["closest"] = difflib.get_close_matches(q, list(labels), n=5, cutoff=0.5)
        return out

    def _peek_row(self, e: CatalogEntry, peek: Peek | None) -> dict:
        from .service import entry_json

        row = entry_json(e)
        if peek is not None:
            row["peek"] = peek.id
            row["packed_game"] = peek.plan is not None and not e.path.is_file()
        return row

    def _peek_entry(self, entry_id: str) -> tuple[CatalogEntry, Peek] | None:
        """A model of a game read with peek_start, and that peek."""
        with self.lock:
            for peek in reversed(self.peeks.values()):
                e = peek.lib.find(entry_id) if peek.ready else None
                if e is not None:
                    return e, peek
        return None

    def _peek_lib_of(self, entry: CatalogEntry) -> Library | None:
        found = self._peek_entry(entry.id)
        return found[1].lib if found else None

    def _peek_ready(self, entry: CatalogEntry | None) -> None:
        """Unpack a packed game's model, with the files that go with it, before it's opened (once)."""
        if entry is None or entry.path.is_file():
            return
        found = self._peek_entry(entry.id)
        if found is None or found[1].plan is None:
            return
        peek = found[1]
        from ..importers import IMPORTERS
        from ..importers.fromsoft import unpack

        rel = "/" + entry.path.relative_to(peek.dest).as_posix()
        with peek.lock:
            if entry.path.is_file():
                return
            unpack.run_files(peek.plan, companions(peek.plan, rel))
            imp = next(i for i in IMPORTERS if i.key == "fromsoft")
            imp.scan(peek.dest, peek.game)  # where its textures are, for those it takes from elsewhere

    def _peek_remembered(self, entry_id: str) -> CatalogEntry | None:
        """A model opened from a game before (in Recent), after a restart: its game's list read back from what its
        scan kept, when the folder hasn't changed since."""
        o = next((o for o in self.config.opened if o.get("id") == entry_id and o.get("root")), None)
        if o is None:
            return None
        root, game = Path(str(o["root"])), str(o.get("game") or "")
        snap = Snapshot.load(self.snapshots, root, game or None, __version__)
        if snap is None or not snap.unchanged():
            return None
        pid = peek_id(root)
        peek = Peek(pid, root, snap.game, Library(arrange=self._arrange, mark=self._mark))
        snap.kept.restore(root)
        peek.lib.add_scanned(root, snap.game, snap.found, snap.notes, snap.configs)
        peek.ready = True
        with self.lock:
            self.peeks[pid] = peek
            while len(self.peeks) > KEEP_PEEKS:
                self.peeks.popitem(last=False)
        return peek.lib.find(entry_id)

    def _remember_peeked(self, entry: CatalogEntry, peek: Peek) -> None:
        """Keep a model opened from a game in the opened list (Recent), with the game folder it's read from."""
        from .config import OPENED

        item = {"path": str(entry.path), "game": peek.game, "id": entry.id, "root": str(peek.root)}
        rest = [o for o in self.config.opened if o.get("id") != entry.id]
        self.config.opened = ([item] + rest)[:OPENED]
        try:
            self.config.save()
        except OSError:
            log.warning("Couldn't save the opened files list", exc_info=True)

    def cmd_peek_add(self, args: dict) -> dict:
        """Add the game a model was opened from to the library (its scan is kept: instant)."""
        from .service import AppError

        pid = str(args.get("peek") or "")
        found = self._peek_entry(str(args.get("id") or "")) if args.get("id") else None
        with self.lock:
            peek = found[1] if found else self.peeks.get(pid)
        if peek is None:
            raise AppError("Choose the game's folder again: its list isn't open any more.")
        return self.cmd_folder_add({"path": str(peek.root), "game": peek.game})
