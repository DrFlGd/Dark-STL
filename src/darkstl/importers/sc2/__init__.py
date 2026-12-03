"""Importer for StarCraft II: models, textures and animations read straight from the game's CASC storage.

The install's ``SC2Data`` storage (``.build.info``, build config, encoding file, local indexes, ``data.###``
archives, BLTE frames and the MNDX root that names every file) is read in :mod:`.formats.casc`,
:mod:`.formats.blte` and :mod:`.formats.mndx`; folders extracted by CascView or CASC Explorer (keeping the
``mods/...`` paths) and folders Collect wrote are read the same way through :mod:`.store`. Models are M3 files
(:mod:`.formats.m3`): each region a part, materials from their layers (:mod:`.materials`), bones and skin
weights, sequences of the model and of the ``.m3a`` files beside it for the Pose tab (:mod:`.animation`). Names
come from the game's ``GameStrings.txt`` and data catalogs (:mod:`.names`). See docs/PLAN.md, "Reading
StarCraft II files".
"""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath

import numpy as np

from ...collect import RelatedFile
from ...errors import FormatError
from ...geometry.mesh import TriMesh, weld
from ...model import CatalogEntry, Material, MeshOptions, Part, Rig, SourceModel, Texture
from ..base import Importer, ScanProgress
from . import catalog, games, materials, names
from .animation import Sc2Animations
from .formats import m3
from .store import (NAME_SUFFIX, Store, is_loose_root, open_store, peek, remember_loose, split_path,
                    storage_around)

M3A_LOOK_UP = 1  # .m3a files are looked for in the model's folder and this many folders above


class _Loaded:
    """A model read from its store, with the ``.m3a`` sequences that are for it."""

    def __init__(self, store: Store, name: str, with_animations: bool = True):
        self.store, self.name = store, name
        self.model = m3.read_model(store.read(name), PurePosixPath(name).name)
        self.m3a: list[tuple[str, list[m3.Sequence]]] = []
        if with_animations and self.model.bones:
            self.m3a = animation_files(store, name, self.model)


def animation_files(store: Store, name: str, model: m3.M3Model) -> list[tuple[str, list[m3.Sequence]]]:
    """The ``.m3a`` files near a model whose tracks key its bones."""
    ids = m3.bone_anim_ids(model)
    if not ids:
        return []
    low = name.lower()
    folders = [low.rsplit("/", 1)[0]]
    for _ in range(M3A_LOOK_UP):
        if "/" in folders[-1]:
            folders.append(folders[-1].rsplit("/", 1)[0])
    out = []
    for cand in sorted(n for f in dict.fromkeys(folders) for n in store.m3a.get(f, [])):
        try:
            seqs, keyed = m3.read_animation_file(store.read(cand), PurePosixPath(cand).name)
        except (FormatError, OSError, ValueError):
            continue
        if keyed & ids:
            out.append((cand, seqs))
    return out


def _part_name(model: m3.M3Model, region: m3.Region) -> str:
    return f"Region {region.index} ({materials.material_name(model, region.material_ref)})"


class Sc2Importer(Importer):
    key = "sc2"
    name = "StarCraft II"
    file_filter = "StarCraft II models (*.m3)"
    games = (games.GAME,)
    record_reads = False  # related_files names every file a model reads
    package_version = 2  # normal maps keeping a mask in red read with X from alpha (0.63.1)

    def detect_game(self, folder: Path) -> str | None:
        return catalog.detect_game(Path(folder))

    def scan(self, folder: Path, game: str, progress: ScanProgress | None = None) -> list[CatalogEntry]:
        if game != games.GAME and catalog.detect_game(Path(folder)) is None:
            return []
        return catalog.scan(Path(folder), games.GAME, progress, self.cache, self.key)

    def names(self, folder: Path, game: str, entries: list[CatalogEntry], fresh: bool = False) -> dict[str, str]:
        """Unit names from the game's ``GameStrings.txt`` and data catalogs (see :mod:`.names`); a collected copy's
        from the names Collect kept beside its models."""
        if not entries:
            return {}
        folder = Path(folder)
        try:
            store, _ = self._open(entries[0].path)
        except FormatError:
            return {}
        by_name: dict[str, CatalogEntry] = {}
        for e in entries:
            sp = split_path(e.path)
            if sp is not None and store.has(sp[1]):
                by_name[store.entry(sp[1]).name] = e
            elif store.flat:
                got = store.name_of(e.path)
                if got is not None:
                    by_name[got] = e
        found = names.model_names(store, list(by_name))
        for n in by_name:
            if n not in found:
                kept = names.kept_name(store, n)
                if kept:
                    found[n] = kept
        out = {}
        for n, label in found.items():
            try:
                out[by_name[n].path.relative_to(folder).as_posix()] = label
            except ValueError:
                continue
        return out

    def folder_notes(self, folder: Path, found: list[CatalogEntry]) -> list[str]:
        """The storage's problems when models were found; when none were, what was read, step by step, so the
        note says which step came up empty (and the log has it all)."""
        folder = Path(folder)
        ours = [e for e in found if e.importer == self.key]
        if ours:
            try:
                store, _ = self._open(ours[0].path)
            except FormatError:
                return []
            return [f"StarCraft II: {n}" for n in store.notes[:3]]
        if catalog.detect_game(folder) == games.GAME:
            try:
                store = catalog.store_for_folder(folder, self.cache)
            except Exception as exc:  # noqa: BLE001 - said in the note
                return [f"StarCraft II: this looks like the game's folder, but its files couldn't be listed: {exc}"]
            if store is None:
                return ["StarCraft II: this looks like the game's folder, but it has no SC2Data folder (the game's "
                        "storage), no mods or campaigns folder (an extraction) and no .m3 models. It holds "
                        f"{peek(folder)}. Please send this note to the Dark STL team."]
            return [f"StarCraft II: {store.empty_note()}"]
        install = storage_around(folder)
        if install is not None:
            return [f"StarCraft II: this folder is part of the game's storage. Add the game's folder, {install}, "
                    "instead."]
        return []

    def scan_state(self, folder: Path):
        return {"loose": True} if is_loose_root(Path(folder)) else None

    def restore_state(self, folder: Path, state) -> None:
        if isinstance(state, dict) and state.get("loose"):
            remember_loose(Path(folder))

    def can_open(self, path: Path) -> bool:
        path = Path(path)
        return path.suffix.lower() == ".m3" and (split_path(path) is not None or path.is_file())

    def _open(self, path: Path) -> tuple[Store, str]:
        return catalog.store_for(Path(path), self.cache)

    def load(self, path: Path, variant: str | None = None, texture_dirs: tuple[str, ...] = ()) -> SourceModel:
        store, name = self._open(path)
        loaded = _Loaded(store, name)
        model = loaded.model
        prof = games.profile()
        unit = prof.unit
        notes: list[str] = list(model.notes)
        regions = [r for r in model.regions if not (r.flags & 0x2)]  # placeholder regions left out
        if not regions:
            raise FormatError(f"{PurePosixPath(name).name} has no geometry")
        refs = list(dict.fromkeys(r.material_ref for r in regions))
        infos = {ref: materials.resolve(store, model, name, ref) for ref in refs}
        mats, textures, missing = [], {}, []
        for ref in refs:
            info = infos[ref]
            textures.update(info.textures)
            mats.append(Material(info.name, info.roles.get("albedo"), info.roles.get("normal"), None,
                                 details=info.details, normal_green=prof.normal_green,
                                 specular=info.roles.get("specular")))
            missing += info.missing
            if info.missing:
                notes.append(f"Material {info.name}: {', '.join(info.missing[:3])} isn't in the game's files.")
        mat_index = {ref: i for i, ref in enumerate(refs)}
        verts = model.vertices
        n_vert = len(verts.positions)
        parts = []
        for r in regions:
            parts.append(Part(_part_name(model, r), mat_index[r.material_ref], r.vertex_count, r.face_count // 3))
        anims = None
        if model.bones:
            anims = Sc2Animations(model, loaded.m3a, unit)
        joints_all, weights_all = _skin(model)

        def build(options: MeshOptions) -> TriMesh:
            chosen = [(i, r) for i, r in enumerate(regions) if options.parts is None or i in options.parts]
            if not chosen:
                return TriMesh(np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros((0, 3, 2), np.float32))
            skin = None
            if options.pose is not None:
                if anims is None or not len(anims):
                    raise FormatError(f"{PurePosixPath(name).name} has no animations to pose it with")
                anim, frame = options.pose
                skin = anims.skin_matrices(anim, anims.clamp(anim, frame))
            pos, nor, faces, uvs, fm, fg, js, ws = [], [], [], [], [], [], [], []
            offset = 0
            for i, r in chosen:
                lo, hi = r.first_vertex, min(r.first_vertex + r.vertex_count, n_vert)
                p = verts.positions[lo:hi] * unit
                n = verts.normals[lo:hi] if verts.normals is not None else np.zeros_like(p)
                j, w = joints_all[lo:hi], weights_all[lo:hi]
                if skin is not None:
                    from ...posing import blend

                    mtx, _ = blend(j, w, skin)
                    p = np.einsum("nij,nj->ni", mtx[:, :3, :3], p) + mtx[:, :3, 3]
                    n = np.einsum("nij,nj->ni", mtx[:, :3, :3], n)
                idx = model.faces[r.first_face:r.first_face + r.face_count]
                if r.version <= 2:
                    idx = idx - r.first_vertex
                idx = idx[:len(idx) // 3 * 3].reshape(-1, 3)
                idx = idx[(idx >= 0).all(axis=1) & (idx < hi - lo).all(axis=1)]
                pos.append(p)
                nor.append(n)
                faces.append(idx + offset)
                if verts.uvs is not None:
                    uv = verts.uvs[lo:hi]
                    if not verts.uv_is_float:
                        uv = uv * (r.uv_multiply / 32768.0) + r.uv_offset
                else:
                    uv = np.zeros((hi - lo, 2))
                uvs.append(uv[idx].astype(np.float32))
                fm.append(np.full(len(idx), mat_index[r.material_ref], np.int32))
                fg.append(np.full(len(idx), i, np.int32))
                js.append(j)
                ws.append(w)
                offset += hi - lo
            p = np.concatenate(pos)
            nn = np.concatenate(nor)
            f = np.concatenate(faces).astype(np.int64)
            length = np.linalg.norm(nn, axis=1, keepdims=True)
            nn = nn / np.where(length > 0, length, 1)
            out = TriMesh(p, f, np.concatenate(uvs), np.concatenate(fm), np.concatenate(fg),
                          corner_normals=nn[f].astype(np.float32))
            if skin is None and anims is not None:
                out.metadata["skin"] = (np.concatenate(js).astype(np.int32), np.concatenate(ws).astype(np.float32))
            if len(f) and verts.normals is not None:
                flip = np.einsum("ij,ij->i", out.face_cross(), out.corner_normals.sum(axis=1)) < 0
                if flip.mean() > 0.5:  # most faces disagree with their normals: the winding is the other way
                    out.faces = out.faces[:, [0, 2, 1]]
                    out.corner_uvs = out.corner_uvs[:, [0, 2, 1]]
                    out.corner_normals = out.corner_normals[:, [0, 2, 1]]
            return weld(out)

        info = [f"StarCraft II model (M3, MODL version {model.version}), {len(regions)} regions, "
                f"{n_vert:,} vertices, {len(model.bones)} bones",
                f"{name}"]
        if store.storage is not None and store.entry(name).loose is None:
            info.append(f"in the game's storage (build {store.storage.version or store.storage.build_key[:8]})")
        if loaded.m3a:
            info.append("animations from " + ", ".join(PurePosixPath(s).name for s, _ in loaded.m3a))
        notes += store.notes[:2]
        rig = _rig(anims) if anims is not None else None
        pose_note = None
        if anims is None:
            pose_note = "This model has no bones, so it can't be posed."
        elif not len(anims):
            pose_note = "This model's bones have no sequences here (none in the model or the .m3a files beside it)."
        return SourceModel(
            name=catalog.label_of(name), path=Path(path), importer=self.key, build=build, game=games.GAME,
            parts=parts, materials=mats, textures=textures, info=info, notes=notes,
            animations=anims if anims is not None and len(anims) else None, rig=rig, pose_note=pose_note,
            missing_textures=missing,
        )

    def related_files(self, path: Path, textures: bool = True, animations: bool = True,
                      lod: bool = False) -> list[RelatedFile]:
        store, name = self._open(Path(path))
        loaded = _Loaded(store, name, with_animations=animations)
        wanted: list[tuple[str, str]] = [(name, "model")]
        if textures:
            refs = dict.fromkeys(r.material_ref for r in loaded.model.regions)
            for ref in refs:
                info = materials.resolve(store, loaded.model, name, ref)
                wanted += [(f, "texture") for f in info.files]
        if animations:
            wanted += [(s, "animation") for s, _ in loaded.m3a]
        out: list[RelatedFile] = []
        for n, kind in dict.fromkeys(wanted):
            if not store.has(n):
                continue
            rel = store.rel(n)
            out.append(RelatedFile(store.path_of(n), kind, rel, lambda n=n: store.read(n), store.size(n)))
        try:
            label = names.model_names(store, [name]).get(name) or names.kept_name(store, name)
        except Exception:  # noqa: BLE001 - the copy keeps its file name
            label = None
        if label:
            data = json.dumps({"name": label}).encode()
            out.append(RelatedFile(Path(str(store.path_of(name)) + NAME_SUFFIX), "other", store.rel(name) + NAME_SUFFIX,
                                   lambda b=data: b, len(data)))
        return out

    def list_textures(self, folder: Path, deep: bool = False) -> list[tuple[str, str]]:
        if catalog.detect_game(Path(folder)) is None:
            return []
        store = catalog.store_for_folder(Path(folder), self.cache)
        if store is None:
            return []
        return [(materials.display_name(store, n), n) for n in store.textures()]

    def open_texture(self, folder: Path, ref: str) -> Texture:
        store = catalog.store_for_folder(Path(folder), self.cache)
        if store is None or not store.has(ref):
            raise FormatError(f"{ref} isn't in StarCraft II's files")
        return materials.plain(store, store.entry(ref).name)


def _skin(model: m3.M3Model) -> tuple[np.ndarray, np.ndarray]:
    """Each vertex's four bones (indices into the model's bones, -1: none) and weights."""
    n = len(model.vertices.positions)
    joints = np.full((n, 4), -1, np.int32)
    weights = np.zeros((n, 4), np.float32)
    if not model.bones:
        return joints, weights
    lookup = model.bone_lookup.astype(np.int64)
    v = model.vertices
    for r in model.regions:
        lo, hi = r.first_vertex, min(r.first_vertex + r.vertex_count, n)
        if hi <= lo:
            continue
        if v.lookups is not None and v.weights is not None and r.lookup_count:
            k = min(v.lookups.shape[1], 4, max(r.lookups_used, 1))
            li = v.lookups[lo:hi, :k].astype(np.int64) + r.first_lookup
            w = v.weights[lo:hi, :k].astype(np.float32) / 255.0
            ok = (li < len(lookup)) & (w > 0)
            bones = np.where(ok, lookup[np.clip(li, 0, max(len(lookup) - 1, 0))], -1)
            joints[lo:hi, :k] = bones
            weights[lo:hi, :k] = np.where(ok, w, 0)
        else:  # rigid: the region follows its first bone
            b = int(lookup[r.first_lookup]) if r.lookup_count and r.first_lookup < len(lookup) else r.root_bone
            joints[lo:hi, 0] = b if 0 <= b < len(model.bones) else -1
            weights[lo:hi, 0] = 1.0
    total = weights.sum(axis=1, keepdims=True)
    weights = np.where(total > 0, weights / np.where(total > 0, total, 1), 0).astype(np.float32)
    return joints, weights


def _rig(anims: Sc2Animations) -> Rig:
    def pose_locals(anim: str, frame: int):
        return list(anims.names_), anims.local_pose(anim, anims.clamp(anim, frame))

    return Rig(list(anims.names_), anims.parents.copy(), anims.local.copy(), anims.bind_world.copy(), pose_locals)


__all__ = ["Sc2Importer"]
