"""The names the Bethesda games give their models, from the plugins' records.

A record that has a model names it with its ``FULL`` name: weapons, armour, clothes, ingredients, books, keys,
furniture, containers, doors, activators... (``MODL``, and ``MOD2``-``MOD5`` for armour's other models: in
Fallout 3 / New Vegas male and female, worn and on the ground; in Skyrim and Fallout 4 the ground models, while
the worn ones are on the armour addons (``ARMA``) the armour lists by form id). Fallout 3's creatures list their
body parts (``NIFZ``) beside their skeleton. A person's head (``facegendata/facegeom/<plugin>/<form id>.nif``)
takes the name of the person (``NPC_``) of that form id, and a creature's body (its skin, ``WNAM``: an armour and
its addons) the name of its race or of the first person wearing it.

Plugins are read in load order; a later plugin's name for a model replaces an earlier one's (as the game would
show it), within a plugin the first record wins, and direct names win over those found through other records.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path, PurePosixPath

from ...errors import FormatError
from .formats import esm
from .store import NAME_SUFFIX, Store

log = logging.getLogger(__name__)
CACHE_VERSION = 1
MODEL_TYPES = {"WEAP", "ARMO", "ARMA", "MISC", "BOOK", "ALCH", "INGR", "KEYM", "AMMO", "ACTI", "CONT", "DOOR",
               "FURN", "LIGH", "MSTT", "FLOR", "TREE", "SCRL", "SLGM", "APPA", "NOTE", "STAT", "CREA", "NPC_",
               "RACE", "IMOD", "TERM", "MOVS", "HDPT", "CMNY", "CCRD", "CHIP", "IDLM", "TACT", "SCOL", "PROJ"}
MODEL_SUBS = ("MODL", "MOD2", "MOD3", "MOD4", "MOD5")
# priorities: a record's own model > armour addons through their armour > heads > creature skins
DIRECT, ADDON, HEAD, SKIN = 3, 2, 1, 0


def _model_path(raw: bytes) -> str | None:
    text = esm.zstring(raw).replace("\\", "/").strip().lower()
    if not text.endswith(".nif"):
        return None
    if text.startswith("data/"):
        text = text[5:]
    return text if text.startswith("meshes/") else "meshes/" + text


def _suffix(rtype: str, sub: str, family: str) -> str:
    if rtype == "ARMO":
        if family == "fo3":
            return {"MOD2": " (on the ground)", "MOD3": " (female)", "MOD4": " (female, on the ground)"}.get(sub, "")
        return {"MOD2": " (on the ground)", "MOD4": " (female, on the ground)"}.get(sub, "")
    if rtype == "ARMA":
        return {"MOD3": " (female)", "MOD4": " (first person)", "MOD5": " (female, first person)"}.get(sub, "")
    return ""


class _Strings:
    def __init__(self, store: Store, language: str):
        self.store, self.language = store, language
        self.tables: dict[str, dict[int, str]] = {}

    def table(self, plugin: str) -> dict[int, str]:
        stem = PurePosixPath(plugin.lower()).stem
        if stem not in self.tables:
            found: dict[int, str] = {}
            for kind in ("strings",):
                name = self.store.find(f"strings/{stem}_{self.language}.{kind}")
                if name is None:
                    continue
                try:
                    found.update(esm.read_strings(self.store.read(name), kind))
                except (FormatError, OSError) as exc:
                    log.info("String table %s: %s", name, exc)
            self.tables[stem] = found
        return self.tables[stem]


def _full(rec: esm.Record, plugin: esm.Plugin, strings: _Strings) -> str:
    raw = rec.get("FULL")
    if not raw:
        return ""
    if plugin.localized and len(raw) == 4:
        sid = int.from_bytes(raw, "little")
        return strings.table(plugin.name).get(sid, "") if sid else ""
    return esm.zstring(raw).strip()


def read_names(store: Store, plugins: list[tuple[str, bytes]]) -> dict[str, str]:
    """Model name (``meshes/...``, lower case) -> the game's name for it, from ``plugins`` ((file name, bytes),
    in load order)."""
    strings = _Strings(store, store.profile.language)
    family = store.profile.family
    found: dict[str, tuple[int, int, str]] = {}  # model -> (priority, plugin index, name)

    def put(model: str | None, label: str, prio: int, pi: int) -> None:
        if not model or not label:
            return
        old = found.get(model)
        if old is None or prio > old[0] or (prio == old[0] and pi > old[1]):
            found[model] = (prio, pi, label)

    addons: dict[int, list[tuple[str, str]]] = {}  # ARMA form (load-order independent key) -> its models
    armours: dict[int, tuple[str, list[int], int]] = {}  # ARMO -> (name, its addons, plugin index)
    skins: list[tuple[str, int, int]] = []  # (name, skin armour, plugin index)

    def key(plugin: esm.Plugin, formid: int) -> int:
        owner = plugin.owner(formid).lower()
        return (int(hashlib.sha1(owner.encode()).hexdigest()[:8], 16) << 24) | (formid & 0xFFFFFF)

    for pi, (pname, data) in enumerate(plugins):
        try:
            plugin = esm.Plugin(data, pname)
        except FormatError as exc:
            log.info("Plugin %s: %s", pname, exc)
            continue
        try:
            for rec in plugin.records(MODEL_TYPES):
                label = _full(rec, plugin, strings)
                t = rec.type
                if t == "NPC_":
                    owner = plugin.owner(rec.formid)
                    local = rec.formid & 0xFFFFFF
                    put(f"meshes/actors/character/facegendata/facegeom/{owner.lower()}/{local:08x}.nif", label, HEAD, pi)
                    wnam = rec.get("WNAM")
                    if label and wnam and len(wnam) == 4:
                        skins.append((label, key(plugin, int.from_bytes(wnam, "little")), pi))
                    continue
                if t == "RACE":
                    wnam = rec.get("WNAM")
                    if label and wnam and len(wnam) == 4:
                        skins.append((label, key(plugin, int.from_bytes(wnam, "little")), pi + len(plugins)))
                    continue
                if t == "ARMA":
                    models = []
                    for sub in MODEL_SUBS:
                        raw = rec.get(sub)
                        if raw and len(raw) > 4:
                            models.append((sub, _model_path(raw)))
                    addons[key(plugin, rec.formid)] = [(s, m) for s, m in models if m]
                    for sub, m in models:
                        put(m, label + _suffix("ARMA", sub, family) if label else "", DIRECT, pi)
                    continue
                if t == "ARMO" and family != "fo3":
                    links = [int.from_bytes(d, "little") for d in rec.all("MODL") if len(d) == 4]
                    if links:
                        armours[key(plugin, rec.formid)] = (label, [key(plugin, f) for f in links], pi)
                for sub in MODEL_SUBS:
                    raw = rec.get(sub)
                    if not raw or len(raw) == 4 and t == "ARMO" and family != "fo3" or t == "CREA" and sub == "MODL":
                        continue  # (an armour's addon, by form id; a creature's skeleton)
                    put(_model_path(raw), label + _suffix(t, sub, family) if label else "", DIRECT, pi)
                if t == "CREA":
                    skel = _model_path(rec.get("MODL") or b"")
                    folder = skel.rsplit("/", 1)[0] if skel else ""
                    for part in esm.zstring_list(rec.get("NIFZ") or b""):
                        put(f"{folder}/{part.replace(chr(92), '/').lower()}" if folder else None, label, DIRECT, pi)
        except Exception as exc:  # noqa: BLE001 - a broken plugin gives what it gave so far
            log.warning("Plugin %s stopped early: %s", pname, exc)
    for _k, (label, links, pi) in armours.items():
        for link in links:
            for sub, m in addons.get(link, []):
                put(m, label + _suffix("ARMA", sub, family) if label else "", ADDON, pi)
    for label, skin, pi in skins:
        arm = armours.get(skin)
        if arm is None:
            continue
        for link in arm[1]:
            for sub, m in addons.get(link, []):
                if sub in ("MOD2", "MODL"):
                    put(m, label, SKIN, pi)
    return {m: v[2] for m, v in found.items()}


def _stamp(store: Store) -> str:
    parts = []
    for p in store.plugins():
        try:
            st = p.stat()
            parts.append(f"{p.name.lower()}|{st.st_size}|{int(st.st_mtime)}")
        except OSError:
            continue
    return hashlib.sha1("\n".join(parts).encode()).hexdigest()[:20]


def game_names(store: Store, cache: Path | None = None, fresh: bool = False) -> dict[str, str]:
    """Every model's name the game's plugins give (kept in ``cache`` until the plugins change)."""
    stamp = _stamp(store)
    kept = cache / f"names-{stamp}.json" if cache is not None and stamp else None
    if kept is not None and kept.is_file() and not fresh:
        try:
            data = json.loads(kept.read_text("utf-8"))
            if data.get("v") == CACHE_VERSION:
                return dict(data["names"])
        except (OSError, ValueError, KeyError):
            pass

    def make():
        plugins = []
        for p in store.plugins():
            try:
                plugins.append((p.name, p.read_bytes()))
            except OSError:
                continue
        return read_names(store, plugins)

    out = make() if fresh else store.cached("names", make)
    if kept is not None:
        try:
            kept.parent.mkdir(parents=True, exist_ok=True)
            kept.write_text(json.dumps({"v": CACHE_VERSION, "names": out}), "utf-8")
        except OSError:
            pass
    return out


def kept_name(store: Store, name: str) -> str | None:
    """The name Collect kept beside a model (``<model>.darkstl-name.json``)."""
    side = store.find(name + NAME_SUFFIX)
    if side is None:
        return None
    try:
        return json.loads(store.read(side)).get("name")
    except (OSError, ValueError, FormatError):
        return None
