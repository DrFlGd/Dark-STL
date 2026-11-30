"""The names StarCraft II gives its models: unit names from ``GameStrings.txt``, joined to models through the
game data.

Each mod (and campaign) keeps ``<locale>.sc2data/LocalizedData/GameStrings.txt`` (``Unit/Name/Marine=Marine``)
and ``base.sc2data/GameData/`` XML catalogs: ``ModelData.xml`` (``<CModel id="Marine"><Model value="Assets\\
Units\\Terran\\Marine\\Marine.m3"/>``: model ids and their files), ``ActorData.xml`` (``<CActorUnit id="Marine"
unitName="Marine"><Model value="Marine"/>``: which unit shows which model) and ``UnitData.xml`` (the units).
A model's name is its unit's: file -> model id (the ``Model`` path, or the file's name) -> unit actors showing
that model -> their unit -> ``Unit/Name/<unit>``. Portraits (``MarinePortrait.m3``) take the unit's name with
"(portrait)". Mods are read in load order, later ones overriding earlier ones. Models the chain doesn't reach
keep their file names.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import PurePosixPath

from .games import profile
from .store import NAME_SUFFIX, Store, asset_of


def game_strings(store: Store, locale: str | None = None) -> dict[str, str]:
    locale = (locale or profile().locale).lower()
    out: dict[str, str] = {}
    for mod in store.mods:
        name = f"{mod}/{locale}.sc2data/LocalizedData/GameStrings.txt"
        if not store.has(name):
            continue
        try:
            text = store.read(name).decode("utf-8-sig", "replace")
        except Exception:  # noqa: BLE001 - a mod whose text can't be read names nothing
            continue
        for line in text.splitlines():
            k, sep, v = line.partition("=")
            if sep and k.strip():
                out[k.strip()] = v.strip()
    return out


def _catalog(store: Store, file: str):
    """The elements of a GameData catalog of every mod, in load order."""
    for mod in store.mods:
        name = f"{mod}/base.sc2data/GameData/{file}"
        if not store.has(name):
            continue
        try:
            root = ET.fromstring(store.read(name))
        except Exception:  # noqa: BLE001 - a broken catalog names nothing
            continue
        yield from root


def _value(el: ET.Element, child: str) -> str | None:
    for c in el:
        if c.tag == child and c.get("value"):
            return c.get("value")
    return None


def _chain(store: Store) -> tuple[dict, dict, dict, dict]:
    """(unit names, model ids by asset path, units by model id, units by portrait model id), read once per store."""
    kept = getattr(store, "_sc2_names", None)
    if kept is not None:
        return kept
    strings = game_strings(store)
    unit_names = {k[len("Unit/Name/"):]: v for k, v in strings.items() if k.startswith("Unit/Name/") and v}
    by_path: dict[str, list[str]] = {}  # asset path (lower) -> model ids
    shows: dict[str, list[str]] = {}  # model id -> units whose actors show it
    portraits: dict[str, list[str]] = {}
    if unit_names:
        for el in _catalog(store, "ModelData.xml"):
            ident, path = el.get("id"), _value(el, "Model")
            if ident and path:
                by_path.setdefault(path.replace("\\", "/").lower(), []).append(ident)
        for el in _catalog(store, "ActorData.xml"):
            if not el.tag.startswith("CActorUnit"):
                continue
            unit = el.get("unitName") or el.get("id")
            if not unit:
                continue
            model = _value(el, "Model") or el.get("id")
            shows.setdefault(model, []).append(unit)
            portrait = _value(el, "Portrait")
            if portrait:
                portraits.setdefault(portrait, []).append(unit)
    kept = (unit_names, by_path, shows, portraits)
    store._sc2_names = kept  # type: ignore[attr-defined]
    return kept


def model_names(store: Store, models: list[str]) -> dict[str, str]:
    """{model name in the store: the name the game gives it} for the models the chain reaches."""
    unit_names, by_path, shows, portraits = _chain(store)
    if not unit_names:
        return {}

    def unit_name(model_id: str) -> str | None:
        for unit in shows.get(model_id, []) + [model_id]:
            if unit in unit_names:
                return unit_names[unit]
        return None

    out: dict[str, str] = {}
    for name in models:
        asset = (asset_of(name) or name).lower()
        stem = PurePosixPath(name).stem
        ids = by_path.get(asset, []) + [stem]
        found = next((n for n in (unit_name(i) for i in ids) if n), None)
        if found is None:
            for i in ids:
                for unit in portraits.get(i, []):
                    if unit in unit_names:
                        found = f"{unit_names[unit]} (portrait)"
                        break
                if found:
                    break
        if found is None and stem.lower().endswith("portrait") and len(stem) > 8:
            base = unit_name(stem[:-8])
            found = f"{base} (portrait)" if base else None
        if found:
            out[name] = found
    return out


def kept_name(store: Store, name: str) -> str | None:
    """The name a collected model's sidecar keeps (Collect writes it beside the model)."""
    side = name + NAME_SUFFIX
    if not store.has(side):
        return None
    try:
        return str(json.loads(store.read(side).decode("utf-8")).get("name") or "") or None
    except (ValueError, OSError, AttributeError):
        return None
