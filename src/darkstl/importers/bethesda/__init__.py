"""Importer for Fallout 3, Fallout: New Vegas, Skyrim (Legendary and Special Edition) and Fallout 4: models, textures
and animations read straight from the game's ``Data`` folder (its loose files and its BSA / BA2 archives).

Archives are read in :mod:`.formats.bsa` and :mod:`.formats.ba2`, models in :mod:`.formats.nif` (each shape a
part, with its skin and shader), materials in :mod:`.materials` (texture sets, Fallout 4's ``.bgsm`` files),
skeletons and animations in :mod:`.animation` (``.kf`` files for Fallout 3 and New Vegas, Havok ``.hkx`` for
Skyrim and Fallout 4) and the game's names for its models in :mod:`.names` (the plugins' records). Folders
extracted from the archives (keeping ``meshes``, ``textures``...) and folders Collect wrote are read the same
way. See docs/PLAN.md, "Reading Bethesda games' files".
"""

from __future__ import annotations

import json
import re
from pathlib import Path, PurePosixPath

import numpy as np

from ...collect import RelatedFile
from ...errors import FormatError
from ...geometry.mesh import TriMesh, weld
from ...model import CatalogEntry, Material, MeshOptions, Part, Rig, SourceModel, Texture
from ..base import Importer, ScanProgress
from . import catalog, games, materials, names
from .animation import BethesdaAnimations, ClipSource, Skeleton, skeleton_from_nif
from .formats import nif as nifmod
from .store import MARKER, NAME_SUFFIX, Store, data_root, open_store, split_path

FEMALE = re.compile(r"(female|(^|[_/\\])f[_.\d]|_f$)", re.I)
HIDDEN_NAMES = ("editormarker", "collision", "proxy")


class _Loaded:
    """A model's NIF read from its store, its shapes, and where each node of it sits."""

    def __init__(self, store: Store, name: str):
        self.store, self.name = store, name
        self.nif = nifmod.read_nif(store.read(name), PurePosixPath(name).name)
        self.parent = self.nif.parents()
        self._world: dict[int, np.ndarray] = {}
        self.shapes: list[nifmod.Shape] = []
        seen: set[int] = set()

        def visit(i: int, hidden: bool) -> None:
            if i in seen:
                return
            seen.add(i)
            b = self.nif.block(i)
            if not isinstance(b, nifmod.AVObject):
                return
            low = (b.name or "").lower()
            if b.type in nifmod.SKIP_NODES or any(h in low for h in HIDDEN_NAMES):
                return
            if isinstance(b, nifmod.Shape):
                if not hidden:
                    self.shapes.append(b)
                return
            for c in b.children:
                visit(c, hidden)

        for r in self.nif.roots:
            visit(r, False)
        self.node_names = {}
        for i, t in enumerate(self.nif.types):
            if t in nifmod.NODE_TYPES:
                b = self.nif.block(i)
                if isinstance(b, nifmod.AVObject) and b.name:
                    self.node_names.setdefault(b.name, i)

    def world(self, i: int) -> np.ndarray:
        if i in self._world:
            return self._world[i]
        b = self.nif.block(i)
        local = b.local if isinstance(b, nifmod.AVObject) else np.eye(4)
        p = self.parent.get(i)
        w = self.world(p) @ local if p is not None and p != i else local
        self._world[i] = w
        return w

    def skin(self, shape: nifmod.Shape, n_vert: int):
        """(bone node indices, shape -> bone matrices, joints (n, 4) into those bones, weights) or None."""
        inst = self.nif.block(shape.skin) if shape.skin >= 0 else None
        if isinstance(inst, nifmod.SkinInstance):
            data = self.nif.block(inst.data)
            if not isinstance(data, nifmod.SkinData):
                return None
            bones = inst.bones
            mats = data.bone_transforms
            joints = np.full((n_vert, 4), -1, np.int32)
            weights = np.zeros((n_vert, 4), np.float32)
            have = any(len(w[0]) for w in data.weights)
            if have:
                count = np.zeros(n_vert, np.int64)
                for b, (vi, w) in enumerate(data.weights):
                    ok = vi < n_vert
                    for v, ww in zip(vi[ok], w[ok]):
                        k = count[v]
                        if k < 4:
                            joints[v, k], weights[v, k] = b, ww
                            count[v] += 1
                        else:  # keep the four strongest
                            m = int(np.argmin(weights[v]))
                            if ww > weights[v, m]:
                                joints[v, m], weights[v, m] = b, ww
            elif shape.joints is not None and len(shape.joints) == n_vert:  # SSE: from the partition's vertices
                joints, weights = shape.joints.astype(np.int32), shape.weights.astype(np.float32)
            else:
                part = self.nif.block(inst.partition)
                if isinstance(part, nifmod.SkinPartition):
                    from .formats.nif import _sse_joints

                    joints, weights = _sse_joints(part, n_vert)
            return bones, mats, joints, weights
        if isinstance(inst, nifmod.BSSkinInstance):
            data = self.nif.block(inst.data)
            if not isinstance(data, nifmod.BSSkinBoneData) or shape.joints is None:
                return None
            joints = shape.joints.astype(np.int32)
            weights = shape.weights.astype(np.float32)
            joints = np.where((joints >= 0) & (joints < len(inst.bones)) & (weights > 0), joints, -1)
            return inst.bones, data.bone_transforms, joints, weights
        return None


def _normalised(j: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = np.where(j >= 0, w, 0).astype(np.float32)
    total = w.sum(axis=1, keepdims=True)
    return j, np.where(total > 0, w / np.where(total > 0, total, 1), 0).astype(np.float32)


def creature_root(store: Store, name: str) -> str:
    """The folder whose skeleton and animations pose a model: its creature's, else the people's."""
    prof = store.profile
    low = name.lower()
    for prefix in prof.actors:
        if low.startswith(prefix + "/"):
            rest = low[len(prefix) + 1:].split("/")
            if len(rest) > 1:
                root = f"{prefix}/{rest[0]}"
                if any(store.has(f"{root}/{s}") for s in prof.skeleton + prof.skeleton_female):
                    return root
    return prof.human


def skeleton_file(store: Store, root: str, female: bool) -> str | None:
    prof = store.profile
    for rel in (prof.skeleton_female if female else ()) + prof.skeleton:
        f = f"{root}/{rel}" if root else rel
        if store.has(f):
            return store.norm(f)
    return None


def animation_files(store: Store, root: str) -> tuple[list[tuple[str, str]], int]:
    """The animation files of a creature folder (label, file name), and how many there were before the cap."""
    prof = store.profile
    ext = "." + prof.animation_format

    def make():
        found: list[tuple[str, str]] = []
        skip = {store.norm(f"{root}/{s}") for s in prof.havok_skeleton}
        for a in prof.animations:
            folder = f"{root}/{a}" if a else root
            pre = folder.rstrip("/") + "/"
            for n in store.entries:
                if n.startswith(pre) and n.endswith(ext) and n not in skip:
                    found.append((n[len(pre):-len(ext)], n))
        found.sort(key=lambda x: (x[0].count("/"), x[0]))
        return found

    found = store.cached(f"anims:{root}", make)
    return found[:prof.max_animations], len(found)


class BethesdaImporter(Importer):
    key = "bethesda"
    name = "Bethesda games"
    file_filter = "Fallout and Skyrim models (*.nif)"
    games = games.GAMES
    record_reads = False  # related_files names every file a model reads
    package_version = 1

    def __init__(self):
        self.games = games.names()

    def detect_game(self, folder: Path) -> str | None:
        return catalog.detect_game(Path(folder))

    def scan(self, folder: Path, game: str, progress: ScanProgress | None = None) -> list[CatalogEntry]:
        known = catalog.detect_game(Path(folder))
        if known is None or (game and game not in games.names() and game != known):
            return []
        if game not in games.names():
            game = known
        return catalog.scan(Path(folder), game, progress, self.key)

    def _store(self, folder: Path, entries: list[CatalogEntry] | None = None) -> Store | None:
        if entries:
            try:
                return self._open(entries[0].path)[0]
            except FormatError:
                pass
        return catalog.store_for_folder(Path(folder))

    def names(self, folder: Path, game: str, entries: list[CatalogEntry], fresh: bool = False) -> dict[str, str]:
        if not entries:
            return {}
        folder = Path(folder)
        store = self._store(folder, entries)
        if store is None:
            return {}
        try:
            found = names.game_names(store, self.cache, fresh) if store.plugins() else {}
        except Exception:  # noqa: BLE001 - the library keeps file names
            found = {}
        out = {}
        for e in entries:
            sp = split_path(e.path)
            if sp is None:
                continue
            n = store.norm(sp[1])
            label = found.get(n) or names.kept_name(store, n)
            if not label:
                continue
            try:
                out[Path(e.path).relative_to(folder).as_posix()] = label
            except ValueError:
                continue
        return out

    def folder_notes(self, folder: Path, found: list[CatalogEntry]) -> list[str]:
        store = self._store(Path(folder), [e for e in found if e.importer == self.key])
        if store is None:
            return []
        return [f"{store.game}: {n}" for n in store.notes[:3]]

    def can_open(self, path: Path) -> bool:
        path = Path(path)
        if path.suffix.lower() != ".nif":
            return False
        if path.is_file():
            return True
        sp = split_path(path)
        return sp is not None and Path(sp[0]).is_dir()

    def _open(self, path: Path) -> tuple[Store, str]:
        return catalog.store_for(Path(path))

    # -- the model ---------------------------------------------------------------------------------------------

    def load(self, path: Path, variant: str | None = None, texture_dirs: tuple[str, ...] = ()) -> SourceModel:
        store, name = self._open(path)
        loaded = _Loaded(store, name)
        prof = store.profile
        unit = prof.unit
        n = loaded.nif
        notes: list[str] = [f"Part of the file couldn't be read: {p}" for p in n.problems[:2]]
        shapes = []
        for s in loaded.shapes:
            g = n.geometry(s)
            if g is None or not len(g.positions) or not len(g.triangles):
                continue
            shapes.append((s, g))
        if not shapes:
            raise FormatError(f"{PurePosixPath(name).name} has no shapes to show (a skeleton, marker or effect)")
        mats: list[Material] = []
        textures: dict[str, Texture] = {}
        missing: list[str] = []
        mat_of: list[int] = []
        keys: dict[tuple, int] = {}
        for s, _g in shapes:
            info = materials.resolve(store, n, s)
            k = info.key()
            if k not in keys:
                keys[k] = len(mats)
                textures.update(info.textures)
                mats.append(Material(info.name, info.roles.get("albedo"), info.roles.get("normal"), None,
                                     details=info.details, normal_green=prof.normal_green,
                                     specular=info.roles.get("specular")))
                missing += info.missing
                if info.missing:
                    notes.append(f"Material {info.name}: {', '.join(info.missing[:3])} isn't in the game's files.")
            mat_of.append(keys[k])
        parts = [Part(s.name or f"shape {s.index}", mat_of[i], len(g.positions), len(g.triangles))
                 for i, (s, g) in enumerate(shapes)]

        # the rest pose, each shape's vertices placed as the file places them (game units)
        rest: list[tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, list[str]]] = []
        skinned = False
        for s, g in shapes:
            pos = np.asarray(g.positions, np.float64)
            nor = np.asarray(g.normals, np.float64) if g.normals is not None else None
            sk = loaded.skin(s, len(pos))
            if sk is not None:
                skinned = True
                bones, mats_b, joints, weights = sk
                joints, weights = _normalised(joints, weights)
                bone_names = []
                place = []
                for bi, node in enumerate(bones):
                    b = n.block(node)
                    bone_names.append(b.name if isinstance(b, nifmod.AVObject) and b.name else f"bone {bi}")
                    m = mats_b[bi] if bi < len(mats_b) else np.eye(4)
                    w = loaded.world(node) if isinstance(b, nifmod.AVObject) else loaded.world(s.index)
                    place.append(w @ m)
                place = np.stack(place) if place else np.zeros((0, 4, 4))
                p4 = np.zeros(len(pos))
                acc = np.zeros_like(pos)
                nacc = np.zeros_like(pos) if nor is not None else None
                for k in range(joints.shape[1]):
                    jj = joints[:, k]
                    ok = jj >= 0
                    if not ok.any():
                        continue
                    m = place[np.clip(jj, 0, len(place) - 1)]
                    w = weights[:, k:k + 1] * ok[:, None]
                    acc += w * (np.einsum("nij,nj->ni", m[:, :3, :3], pos) + m[:, :3, 3])
                    if nacc is not None:
                        nacc += w * np.einsum("nij,nj->ni", m[:, :3, :3], nor)
                    p4 += w[:, 0]
                lone = p4 <= 1e-6  # weighted to nothing: placed as the shape is
                if lone.any():
                    ws = loaded.world(s.index)
                    acc[lone] = pos[lone] @ ws[:3, :3].T + ws[:3, 3]
                    if nacc is not None:
                        nacc[lone] = nor[lone] @ ws[:3, :3].T
                rest.append((acc, nacc, joints, weights, bone_names))
            else:
                ws = loaded.world(s.index)
                p = pos @ ws[:3, :3].T + ws[:3, 3]
                nn = nor @ ws[:3, :3].T if nor is not None else None
                # a rigid shape follows the nearest node above it that is a bone
                anc = loaded.parent.get(s.index)
                bone = ""
                while anc is not None:
                    b = n.block(anc)
                    if isinstance(b, nifmod.AVObject) and b.name and anc not in n.roots:
                        bone = b.name
                        break
                    anc = loaded.parent.get(anc)
                j = np.full((len(p), 4), -1, np.int32)
                w = np.zeros((len(p), 4), np.float32)
                if bone:
                    j[:, 0], w[:, 0] = 0, 1.0
                rest.append((p, nn, j, w, [bone] if bone else []))

        anims = None
        rig = None
        pose_note = None
        extra_info = []
        if skinned:
            anims, rig, pose_note, extra_info = self._rig(store, name, loaded, rest)
        else:
            pose_note = "This model isn't skinned to a skeleton, so it can't be posed."

        # each shape's joints as indices into the rig's bones
        joint_rows = []
        for (p, _nn, j, w, bnames) in rest:
            if anims is not None and bnames:
                idx = np.array([anims._index.get(b, -1) for b in bnames], np.int32)
                jr = np.where(j >= 0, idx[np.clip(j, 0, len(idx) - 1)], -1)
            else:
                jr = np.full_like(j, -1)
            joint_rows.append(jr)
        s_mat = np.diag([unit, unit, unit])

        def build(options: MeshOptions) -> TriMesh:
            chosen = [i for i in range(len(shapes)) if options.parts is None or i in options.parts]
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
            for i in chosen:
                s, g = shapes[i]
                p, nn, _j, w, _b = rest[i]
                p = p @ s_mat
                nn = nn if nn is not None else np.zeros_like(p)
                j = joint_rows[i]
                if skin is not None:
                    from ...posing import blend

                    mtx, _ = blend(j, w, skin)
                    p = np.einsum("nij,nj->ni", mtx[:, :3, :3], p) + mtx[:, :3, 3]
                    nn = np.einsum("nij,nj->ni", mtx[:, :3, :3], nn)
                tri = np.asarray(g.triangles, np.int64)
                tri = tri[(tri >= 0).all(axis=1) & (tri < len(p)).all(axis=1)]
                uv = g.uvs if g.uvs is not None else np.zeros((len(p), 2), np.float32)
                shader = n.block(s.shader) if s.shader >= 0 else None
                if isinstance(shader, nifmod.Shader) and (shader.uv_scale != (1.0, 1.0) or shader.uv_offset != (0, 0)):
                    uv = uv * np.array(shader.uv_scale, np.float32) + np.array(shader.uv_offset, np.float32)
                pos.append(p)
                nor.append(nn)
                faces.append(tri + offset)
                uvs.append(np.asarray(uv, np.float32)[tri])
                fm.append(np.full(len(tri), mat_of[i], np.int32))
                fg.append(np.full(len(tri), i, np.int32))
                js.append(j)
                ws.append(w)
                offset += len(p)
            p = np.concatenate(pos)
            nn = np.concatenate(nor)
            f = np.concatenate(faces).astype(np.int64)
            length = np.linalg.norm(nn, axis=1, keepdims=True)
            nn = nn / np.where(length > 0, length, 1)
            out = TriMesh(p, f, np.concatenate(uvs), np.concatenate(fm), np.concatenate(fg),
                          corner_normals=nn[f].astype(np.float32))
            if skin is None and anims is not None:
                out.metadata["skin"] = (np.concatenate(js).astype(np.int32), np.concatenate(ws).astype(np.float32))
            if len(f) and np.abs(nn).sum() > 0:
                flip = np.einsum("ij,ij->i", out.face_cross(), out.corner_normals.sum(axis=1)) < 0
                if flip.mean() > 0.5:  # most faces disagree with their normals: the winding is the other way
                    out.faces = out.faces[:, [0, 2, 1]]
                    out.corner_uvs = out.corner_uvs[:, [0, 2, 1]]
                    out.corner_normals = out.corner_normals[:, [0, 2, 1]]
            return weld(out)

        n_vert = sum(len(g.positions) for _s, g in shapes)
        info = [f"{store.game} model (NIF 20.2.0.7, Bethesda stream {n.bsver}), {len(shapes)} shapes, "
                f"{n_vert:,} vertices" + (", skinned" if skinned else ""), name]
        arc = store.archive_of(name)
        if arc:
            info.append(f"in {arc}")
        info += extra_info
        notes += store.notes[:2]
        return SourceModel(
            name=catalog.label_of(name), path=Path(path), importer=self.key, build=build, game=store.game,
            parts=parts, materials=mats, textures=textures, info=info, notes=notes,
            animations=anims if anims is not None and len(anims) else None, rig=rig, pose_note=pose_note,
            missing_textures=missing,
        )

    def _rig(self, store: Store, name: str, loaded: _Loaded, rest: list):
        """The skeleton a skinned model is posed with, its animations, and what to say about them."""
        prof = store.profile
        unit = prof.unit
        root = creature_root(store, name)
        female = bool(FEMALE.search(PurePosixPath(name).name)) or "/female" in name or "/f/" in name
        skel_file = skeleton_file(store, root, female)
        info: list[str] = []
        skel: Skeleton | None = None
        if skel_file is not None and skel_file != store.norm(name):
            try:
                skel = store.cached(f"skeleton:{skel_file}",
                                    lambda: skeleton_from_nif(nifmod.read_nif(store.read(skel_file), skel_file),
                                                              skel_file))
                info.append(f"posed with the skeleton {skel_file}")
            except (FormatError, OSError) as exc:
                info.append(f"the skeleton {skel_file} couldn't be read: {exc}")
                skel = None
        if skel is None:
            skel = skeleton_from_nif(loaded.nif, name)
        names_ = list(skel.names)
        parents = list(int(p) for p in skel.parents)
        world = list(skel.world()) if len(skel.names) else []
        index = {nm: i for i, nm in enumerate(names_)}
        # the model's own bones: where the file places them (the pose it was skinned in), added when the
        # skeleton doesn't have them
        wanted = list(dict.fromkeys(b for *_x, bn in rest for b in bn))
        for b in wanted:
            node = loaded.node_names.get(b)
            w = loaded.world(node) if node is not None else None
            if b in index:
                if w is not None:
                    world[index[b]] = w
                continue
            par = -1
            if node is not None:
                anc = loaded.parent.get(node)
                while anc is not None:
                    pb = loaded.nif.block(anc)
                    if isinstance(pb, nifmod.AVObject) and pb.name in index:
                        par = index[pb.name]
                        break
                    anc = loaded.parent.get(anc)
            index[b] = len(names_)
            names_.append(b)
            parents.append(par)
            world.append(w if w is not None else np.eye(4))
        if not names_:
            return None, None, "This model's skin names no bones.", info
        parents_a = np.array(parents, np.int64)
        s = np.diag([unit, unit, unit, 1.0])
        si = np.linalg.inv(s)
        world_e = np.stack([s @ w @ si for w in world])
        local_e = np.empty_like(world_e)
        for i, p in enumerate(parents_a):
            local_e[i] = world_e[i] if p < 0 else np.linalg.inv(world_e[p]) @ world_e[i]
        files, total = animation_files(store, root)
        hk = None
        if prof.animation_format == "hkx":
            for rel in prof.havok_skeleton:
                f = f"{root}/{rel}"
                if store.has(f) and (female or "female" not in rel):
                    hk = store.norm(f)
                    break
        source = ClipSource(store, files, prof.animation_format, hk, skel) if files else None
        anims = BethesdaAnimations(names_, parents_a, local_e, unit, source)
        pose_note = None
        if not files:
            pose_note = f"No animations were found for this model (looked in {root})."
        elif total > len(files):
            info.append(f"the first {len(files):,} of {total:,} animations in {root} are offered")
        if files:
            info.append(f"{len(files):,} animations from {root}")

        def pose_locals(anim: str, frame: int):
            return list(anims.names_), anims.local_pose(anim, anims.clamp(anim, frame))

        rig = Rig(list(names_), parents_a.copy(), local_e.copy(), anims.bind_world.copy(), pose_locals)
        return anims, rig, pose_note, info

    # -- collecting ----------------------------------------------------------------------------------------------

    def related_files(self, path: Path, textures: bool = True, animations: bool = True,
                      lod: bool = False) -> list[RelatedFile]:
        store, name = self._open(Path(path))
        loaded = _Loaded(store, name)
        wanted: list[tuple[str, str]] = [(name, "model")]
        if textures:
            for s in loaded.shapes:
                info = materials.resolve(store, loaded.nif, s)
                wanted += [(f, "texture") for f in info.files]
        skinned = any(s.skin >= 0 for s in loaded.shapes)
        if animations and skinned:
            prof = store.profile
            root = creature_root(store, name)
            female = bool(FEMALE.search(PurePosixPath(name).name))
            sk = skeleton_file(store, root, female)
            if sk:
                wanted.append((sk, "animation"))
            for rel in prof.havok_skeleton:
                if store.has(f"{root}/{rel}"):
                    wanted.append((store.norm(f"{root}/{rel}"), "animation"))
            if root != prof.human:  # people's animations come with the game's shared files (player animations)
                files, _total = animation_files(store, root)
                wanted += [(f, "animation") for _l, f in files]
        out: list[RelatedFile] = []
        for nm, kind in dict.fromkeys(wanted):
            if not store.has(nm):
                continue
            out.append(RelatedFile(store.path_of(nm), kind, store.rel(nm), lambda nm=nm: store.read(nm), store.size(nm)))
        label = None
        try:
            if store.plugins():
                label = names.game_names(store, self.cache).get(name)
            label = label or names.kept_name(store, name)
        except Exception:  # noqa: BLE001 - the copy keeps its file name
            label = None
        if label:
            data = json.dumps({"name": label}).encode()
            out.append(RelatedFile(Path(str(store.path_of(name)) + NAME_SUFFIX), "other", store.rel(name) + NAME_SUFFIX,
                                   lambda b=data: b, len(data)))
        marker = json.dumps({"game": store.game}).encode()
        out.append(RelatedFile(store.game_folder() / MARKER, "other", MARKER, lambda b=marker: b, len(marker)))
        return out

    def shared_files(self, root: Path, game: str, player_animations: bool = False) -> list[RelatedFile]:
        """The people's skeletons (armour and clothes are posed with them), and with ``player_animations`` their
        animations; and the note that tells a collected copy's game."""
        store = catalog.store_for_folder(Path(root))
        if store is None:
            return []
        prof = store.profile
        wanted = []
        for rel in prof.skeleton + prof.skeleton_female + prof.havok_skeleton:
            f = f"{prof.human}/{rel}"
            if store.has(f):
                wanted.append(store.norm(f))
        if player_animations:
            files, _total = animation_files(store, prof.human)
            wanted += [f for _l, f in files]
        out = [RelatedFile(store.path_of(f), "animation", store.rel(f), lambda f=f: store.read(f), store.size(f))
               for f in dict.fromkeys(wanted)]
        marker = json.dumps({"game": store.game}).encode()
        out.append(RelatedFile(store.game_folder() / MARKER, "other", MARKER, lambda b=marker: b, len(marker)))
        return out

    def review_info(self, path: Path, files: list[str]) -> dict:
        try:
            store, _name = self._open(Path(path))
        except FormatError:
            return {}
        out = {}
        for f in files:
            arc = store.archive_of(f.split("/", 1)[1] if f.lower().startswith("data/") else f)
            if arc:
                out[f] = arc
        return {"archives": out} if out else {}

    # -- textures ----------------------------------------------------------------------------------------------

    def list_textures(self, folder: Path, deep: bool = False) -> list[tuple[str, str]]:
        if data_root(Path(folder)) is None or catalog.detect_game(Path(folder)) is None:
            return []
        store = catalog.store_for_folder(Path(folder))
        if store is None:
            return []
        return [(materials.display_name(n), n) for n in sorted(store.entries)
                if n.startswith("textures/") and n.endswith(".dds")]

    def open_texture(self, folder: Path, ref: str) -> Texture:
        store = catalog.store_for_folder(Path(folder))
        if store is None or not store.has(ref):
            raise FormatError(f"{ref} isn't in the game's files")
        return materials.plain(store, store.norm(ref))

    def bulk(self):
        from contextlib import nullcontext

        return nullcontext()


def forget() -> None:
    from . import store as _store

    _store.forget()
    catalog.forget_games()


__all__ = ["BethesdaImporter", "forget", "open_store"]
