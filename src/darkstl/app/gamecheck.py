"""Check this game: open a sample of a game's models (or all of them) one after another and keep what happened.

A stoppable job (``game_check``) opens models of each kind of the game, builds their mesh and reads their
animations, timing each, and keeps for each model what went wrong (its error and the kind of error: see
:func:`darkstl.app.service.error_info`). What a model's opening finds is learnt as when it's opened by hand (its
size and counts, its problems on the game's Problems list). The findings are kept per game (``<settings>/checks``)
and shown on the game's page (``game_check_result``) with a report zip to send (``game_check_report``).
"""

from __future__ import annotations

import json
import logging
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

from ..library import original_place
from ..model import MeshOptions

log = logging.getLogger(__name__)

PER_KIND = 8  # models opened of each kind for a sample
SLOW_SECONDS = 5.0  # a model that took longer to open is listed as slow
LISTED = 60  # failures kept in what the page is given (all are in the report)


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in " -_." else "_" for c in name)[:80] or "game"


def pick(entries: list, every: bool, per_kind: int = PER_KIND, seed: int = 0) -> list:
    """The models to open: every one, or up to ``per_kind`` of each kind (the game's own kinds, spread through
    each kind rather than its first ones)."""
    if every:
        return list(entries)
    by: dict[str, list] = defaultdict(list)
    for e in entries:
        by[original_place(e)[0]].append(e)
    rng = random.Random(seed)
    out = []
    for kind in sorted(by):
        rows = sorted(by[kind], key=lambda e: str(e.path))
        out += rows if len(rows) <= per_kind else rng.sample(rows, per_kind)
    return out


def summarise(rows: list[dict]) -> dict:
    """Per kind: how many were opened, failed, were slow, and the average and longest time; and how many failed
    for each kind of error."""
    kinds: dict[str, dict] = {}
    for r in rows:
        k = kinds.setdefault(r["kind"], {"kind": r["kind"], "checked": 0, "failed": 0, "slow": 0, "anim_failed": 0,
                                         "seconds": 0.0, "longest": 0.0})
        k["checked"] += 1
        k["failed"] += 1 if r.get("error") else 0
        k["anim_failed"] += 1 if r.get("anim_error") else 0
        k["slow"] += 1 if r["seconds"] >= SLOW_SECONDS else 0
        k["seconds"] += r["seconds"]
        k["longest"] = max(k["longest"], r["seconds"])
    table = []
    for k in sorted(kinds.values(), key=lambda k: k["kind"]):
        table.append({**k, "average": round(k["seconds"] / max(k["checked"], 1), 2), "seconds": round(k["seconds"], 1),
                      "longest": round(k["longest"], 2)})
    errors = Counter(r.get("error_kind") or "other" for r in rows if r.get("error"))
    return {"kinds": table, "errors": dict(errors.most_common())}


def text_table(result: dict) -> str:
    """The findings as text, for the report."""
    lines = [f"Check of {result['game']} ({'every model' if result['every'] else 'a sample of each kind'}), "
             f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(result['when']))}: {result['done']:,} of "
             f"{result['total']:,} opened in {result['seconds']:.0f} s{' (stopped)' if result.get('stopped') else ''}.", ""]
    lines.append(f"{'Kind':<28}{'Opened':>8}{'Failed':>8}{'Anims':>7}{'Slow':>6}{'Avg s':>8}{'Max s':>8}")
    for k in result["summary"]["kinds"]:
        lines.append(f"{k['kind'][:27]:<28}{k['checked']:>8}{k['failed']:>8}{k['anim_failed']:>7}{k['slow']:>6}"
                     f"{k['average']:>8.2f}{k['longest']:>8.2f}")
    if result["summary"]["errors"]:
        lines += ["", "Failures by kind of error: " + ", ".join(f"{k} {n}" for k, n in result["summary"]["errors"].items())]
    lines += ["", "Each model:"]
    for r in result["rows"]:
        what = r.get("error") or r.get("anim_error") or ""
        lines.append(f"{r['seconds']:7.2f} s  {r['kind'][:20]:<20} {r['path']}"
                     + (f"  [{r.get('error_kind') or 'animations'}] {what}" if what else ""))
    return "\n".join(lines) + "\n"


class GameCheckCommands:
    """Check this game: see the module doc."""

    def _checks_dir(self) -> Path:
        from .config import config_dir

        return (self.config.path.parent if self.config.path else config_dir()) / "checks"

    def _check_file(self, game: str) -> Path:
        return self._checks_dir() / f"{_safe(game)}.json"

    def _check_kept(self, game: str) -> dict | None:
        try:
            data = json.loads(self._check_file(game).read_text("utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) and data.get("game") == game else None

    def cmd_game_check(self, args: dict) -> dict:
        """Start checking a game (``game``): a sample of each kind of its models, or ``every`` one. A job."""
        from .service import AppError

        game = str(args.get("game") or "")
        every = bool(args.get("every"))
        with self.lock:
            entries = [e for e in self.library.entries if e.game == game and e.config is None
                       and not self.library.hides(e)]
        if not entries:
            raise AppError(f"{game or 'That game'} has no models in the library to check.")
        chosen = pick(entries, every)
        label = f"Checking {game}" + (" (every model)" if every else "")
        job = self.jobs.start(label, lambda job: self._run_check(job, game, chosen, every), stoppable=True)
        return {"job": job.id, "total": len(chosen)}

    def _run_check(self, job, game: str, chosen: list, every: bool) -> dict:
        from ..importers import open_model
        from ..library_index import model_stats
        from .service import Stopped, _problem_text, error_info

        rows: list[dict] = []
        started = time.monotonic()
        stopped = False
        dirs = tuple(self.config.texture_dirs)
        for i, e in enumerate(chosen):
            try:
                job.report(i / len(chosen), f"{i:,} of {len(chosen):,}: {e.label}")
            except Stopped:
                stopped = True
                break
            row = {"id": e.id, "name": e.label, "kind": original_place(e)[0], "path": str(e.path), "seconds": 0.0}
            t0 = time.monotonic()
            model = None
            try:
                model = open_model(e.path, None, dirs)
                mesh = model.build_raw(MeshOptions())
                st = model_stats(model, mesh)
                row.update({k: st[k] for k in ("vertices", "triangles", "textures") if k in st})
                if st.get("missing_textures"):
                    row["missing_textures"] = st["missing_textures"]
                self._learn([e], st)
            except Exception as exc:  # noqa: BLE001 - what went wrong is the finding
                info = error_info(exc)
                row.update({"error": _problem_text(exc), "error_kind": info.get("kind") or "other"})
                self._note_problem(e, error=row["error"])
            if model is not None and model.animations is not None:
                try:
                    row["animations"] = len(model.animations.list())
                except Exception as exc:  # noqa: BLE001
                    row["anim_error"] = _problem_text(exc)
                    self._note_problem(e, anim_error=row["anim_error"])
            row["seconds"] = round(time.monotonic() - t0, 3)
            rows.append(row)
            del model
        result = {"game": game, "every": every, "when": time.time(), "done": len(rows), "total": len(chosen),
                  "stopped": stopped, "seconds": round(time.monotonic() - started, 1), "rows": rows,
                  "summary": summarise(rows)}
        try:
            self._checks_dir().mkdir(parents=True, exist_ok=True)
            self._check_file(game).write_text(json.dumps(result), "utf-8")
        except OSError:
            log.warning("The check of %s couldn't be kept", game, exc_info=True)
        failed = sum(1 for r in rows if r.get("error"))
        log.info("Checked %s: %d of %d opened, %d failed, %.1f s", game, len(rows), len(chosen), failed, result["seconds"])
        self._write_indexes([game])
        return self._check_json(result)

    def _check_json(self, result: dict) -> dict:
        rows = result["rows"]
        failed = [r for r in rows if r.get("error") or r.get("anim_error")]
        slowest = sorted(rows, key=lambda r: -r["seconds"])[:8]
        return {k: result[k] for k in ("game", "every", "when", "done", "total", "stopped", "seconds", "summary")} | {
            "failed": len([r for r in rows if r.get("error")]), "failures": failed[:LISTED], "more": max(0, len(failed) - LISTED),
            "slowest": [r for r in slowest if r["seconds"] >= SLOW_SECONDS]}

    def cmd_game_check_result(self, args: dict) -> dict:
        """The last check of a game (``game``), or ``{"result": None}``."""
        kept = self._check_kept(str(args.get("game") or ""))
        return {"result": self._check_json(kept) if kept else None}

    def cmd_game_check_report(self, args: dict) -> dict:
        """A report zip of a game's last check (in the export folder): its table, every model opened with what went
        wrong, and the logs (no game files)."""
        from . import report
        from .service import AppError

        game = str(args.get("game") or "")
        kept = self._check_kept(game)
        if kept is None:
            raise AppError(f"{game} hasn't been checked yet: Check this game first.")
        with self.lock:
            folders = [str(p) for p, g in self.library.roots.items() if g == game]
        extra = {"game check.txt": text_table(kept), "game check.json": json.dumps(kept, indent=1)}
        try:
            saved = report.save(self, f"Check of {game}", args.get("activity") or [], folders, extra=extra,
                                title="game check")
        except OSError as exc:
            raise AppError(f"The report couldn't be saved in {self.config.export_folder} ({exc}). Choose another "
                           "export folder in Settings.") from exc
        return {"path": str(saved), "name": saved.name}


__all__ = ["GameCheckCommands", "pick", "summarise", "text_table"]
