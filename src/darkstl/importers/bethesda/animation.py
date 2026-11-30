"""Posing the Bethesda games' models: skeletons and their animations, matched by bone name.

* **Skeletons** are NIF files (``skeleton.nif``): a tree of nodes whose names are the bones' (``Bip01 Spine``,
  ``NPC Spine [Spn0]``). A creature keeps its own (``meshes/actors/<creature>/character assets/skeleton.nif``
  in Skyrim, ``.../characterassets/skeleton.nif`` in Fallout 4, ``meshes/creatures/<creature>/skeleton.nif`` in
  Fallout 3 and New Vegas); people's armour and clothes are posed with the people's (the profile's ``human``
  folder; the female skeleton for models named female). A model without one is posed with its own nodes.
* **Fallout 3 / New Vegas animations** are ``.kf`` files: NIF files holding a ``NiControllerSequence``, whose
  blocks name a node and give its interpolator: ``NiTransformInterpolator`` (keys of rotations, as quaternions
  or as X/Y/Z angles, translations and scales) or ``NiBSplineCompTransformInterpolator`` (cubic B-spline control
  points packed as shorts scaled by an offset and a half range; ``NiBSplineTransformInterpolator`` keeps them as
  floats). Keys are sampled linearly (rotations by normalised blending); splines are open uniform cubics.
* **Skyrim and Fallout 4 animations** are Havok ``.hkx`` packfiles (hk_2010 32-bit for Skyrim, 64-bit for
  Skyrim Special Edition, hk_2014 for Fallout 4), read with the FromSoftware importer's Havok reader: their
  tracks follow the creature's ``skeleton.hkx`` bones, whose names are the NIF skeleton's. Havok translations are
  in game units; when a skeleton's Havok copy is at another scale than its NIF copy, the animations are scaled
  to match.

Every animation is sampled at 30 frames a second. Matrices are carried into the export frame (metres) by
scaling translations by the profile's ``unit``.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import PurePosixPath

import numpy as np

from ...errors import FormatError
from ...posing import compose_hierarchy
from .formats import nif
from .store import Store

FPS = 30.0


@dataclass
class AnimationInfo:
    name: str
    frames: int
    duration: float
    fps: float
    source: str = ""

    def as_dict(self) -> dict:
        return {"name": self.name, "frames": self.frames, "duration": round(self.duration, 4),
                "fps": round(self.fps, 3), "source": self.source}


@dataclass
class Skeleton:
    names: list[str]
    parents: np.ndarray
    local: np.ndarray  # (B, 4, 4) game units
    source: str = ""

    def world(self) -> np.ndarray:
        return compose_hierarchy(self.local, self.parents)


def skeleton_from_nif(n: nif.Nif, source: str = "") -> Skeleton:
    """Every node of a NIF file's scene graph, as bones (roots first, each before its children)."""
    names: list[str] = []
    parents: list[int] = []
    local: list[np.ndarray] = []
    seen: set[int] = set()

    def visit(i: int, parent: int) -> None:
        if i in seen:
            return
        b = n.block(i)
        if not isinstance(b, nif.AVObject) or b.type not in nif.NODE_TYPES:
            return
        seen.add(i)
        me = len(names)
        names.append(b.name or f"node {i}")
        parents.append(parent)
        local.append(b.local)
        for c in b.children:
            visit(c, me)

    for r in n.roots:
        visit(r, -1)
    arr = np.stack(local) if local else np.zeros((0, 4, 4))
    return Skeleton(names, np.array(parents, np.int64), arr, source)


# -- quaternions and keys --------------------------------------------------------------------------------------


def quat_wxyz_matrix(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, np.float64)
    n = np.linalg.norm(q)
    w, x, y, z = q / (n if n > 0 else 1.0)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _sample(times: np.ndarray, values: np.ndarray, t: float, quat: bool = False) -> np.ndarray:
    if len(times) == 1 or t <= times[0]:
        return values[0]
    if t >= times[-1]:
        return values[-1]
    i = int(np.searchsorted(times, t, side="right")) - 1
    span = float(times[i + 1] - times[i])
    a = (t - float(times[i])) / span if span > 0 else 0.0
    v0, v1 = values[i].astype(np.float64), values[i + 1].astype(np.float64)
    if quat:
        if float(np.dot(v0, v1)) < 0:
            v1 = -v1
        q = v0 * (1 - a) + v1 * a
        return q / max(float(np.linalg.norm(q)), 1e-12)
    return v0 * (1 - a) + v1 * a


def _euler(x: float, y: float, z: float) -> np.ndarray:
    cx, sx, cy, sy, cz, sz = np.cos(x), np.sin(x), np.cos(y), np.sin(y), np.cos(z), np.sin(z)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def bspline(points: np.ndarray, u: float) -> np.ndarray:
    """An open uniform cubic B-spline through ``points`` (n, k) at ``u`` in [0, n - 3]."""
    n = len(points)
    if n == 0:
        raise FormatError("B-spline without control points")
    degree = min(3, n - 1)
    if degree <= 0:
        return points[0].astype(np.float64)
    m = n - degree
    knots = np.concatenate([np.zeros(degree), np.arange(m + 1, dtype=np.float64), np.full(degree, float(m))])
    u = min(max(float(u), 0.0), float(m))
    span = min(int(u), m - 1) + degree
    # de Boor
    d = [points[j + span - degree].astype(np.float64) for j in range(degree + 1)]
    for r in range(1, degree + 1):
        for j in range(degree, r - 1, -1):
            i = j + span - degree
            denom = knots[i + degree - r + 1] - knots[i]
            a = (u - knots[i]) / denom if denom != 0 else 0.0
            d[j] = (1 - a) * d[j - 1] + a * d[j]
    return d[degree]


# -- clips -----------------------------------------------------------------------------------------------------


class Clip:
    """One animation: local matrices (game units) by bone name at a frame."""

    name = ""
    frames = 1
    duration = 0.0

    def locals(self, frame: float) -> dict[str, np.ndarray]:
        raise NotImplementedError


class _KfTrack:
    def __init__(self, n: nif.Nif, interp: nif.Block):
        self.n, self.interp = n, interp
        self.data = n.block(interp.data) if isinstance(interp, nif.TransformInterpolator) else None
        if isinstance(interp, nif.BSplineInterpolator):
            self.spline = n.block(interp.spline)
            basis = n.block(interp.basis)
            self.count = basis.control_points if isinstance(basis, nif.BSplineBasis) else 0

    def _points(self, handle: int, width: int, which: int) -> np.ndarray | None:
        it = self.interp
        sp = self.spline
        if handle == 0xFFFF or not isinstance(sp, nif.BSplineData) or self.count <= 0:
            return None
        if it.compact is not None:
            raw = sp.shorts[handle:handle + self.count * width]
            if len(raw) < self.count * width:
                return None
            offset, half = it.compact[2 * which], it.compact[2 * which + 1]
            return offset + half * (raw.astype(np.float64).reshape(self.count, width) / 32767.0)
        raw = sp.floats[handle:handle + self.count * width]
        if len(raw) < self.count * width:
            return None
        return raw.astype(np.float64).reshape(self.count, width)

    def at(self, t: float) -> np.ndarray:
        it = self.interp
        tr = it.translation if it.translation is not None else np.zeros(3)
        q = it.rotation if it.rotation is not None else np.array([1.0, 0, 0, 0])
        s = it.scale if it.scale is not None else 1.0
        rot = None
        if isinstance(it, nif.TransformInterpolator) and isinstance(self.data, nif.TransformData):
            d = self.data
            if d.rotations is not None and len(d.rotations.times):
                q = _sample(d.rotations.times, d.rotations.values, t, quat=True)
            elif d.xyz and all(len(g.times) for g in d.xyz):
                ang = [float(_sample(g.times, g.values, t)[0]) for g in d.xyz]
                rot = _euler(*ang)
            if d.translations is not None and len(d.translations.times):
                tr = _sample(d.translations.times, d.translations.values, t)
            if d.scales is not None and len(d.scales.times):
                s = float(_sample(d.scales.times, d.scales.values, t)[0])
        elif isinstance(it, nif.BSplineInterpolator):
            span = it.stop - it.start
            u = (t - it.start) / span * max(self.count - 3, 0) if span > 0 else 0.0
            h_t, h_r, h_s = it.handles
            pts = self._points(h_t, 3, 0)
            if pts is not None:
                tr = bspline(pts, u)
            pts = self._points(h_r, 4, 1)
            if pts is not None:
                q = bspline(pts, u)
            pts = self._points(h_s, 1, 2)
            if pts is not None:
                s = float(bspline(pts, u)[0])
        m = np.eye(4)
        m[:3, :3] = (rot if rot is not None else quat_wxyz_matrix(q)) * s
        m[:3, 3] = tr
        return m


class KfClip(Clip):
    def __init__(self, n: nif.Nif, seq: nif.ControllerSequence, name: str):
        self.name = name
        self.start, self.stop = seq.start, seq.stop
        self.duration = max(seq.stop - seq.start, 0.0)
        self.frames = max(1, int(round(self.duration * FPS)) + 1)
        self.tracks: dict[str, _KfTrack] = {}
        for cb in seq.blocks:
            interp = n.block(cb.interpolator)
            if cb.node and isinstance(interp, (nif.TransformInterpolator, nif.BSplineInterpolator)) and \
                    cb.controller_type in ("", "NiTransformController", "NiKeyframeController"):
                self.tracks.setdefault(cb.node, _KfTrack(n, interp))

    def locals(self, frame: float) -> dict[str, np.ndarray]:
        t = self.start + float(frame) / FPS
        return {bone: tr.at(t) for bone, tr in self.tracks.items()}


def read_kf(data: bytes, name: str) -> list[KfClip]:
    n = nif.read_nif(data, name)
    out = []
    for i in n.of_type("NiControllerSequence"):
        seq = n.block(i)
        if isinstance(seq, nif.ControllerSequence) and seq.blocks:
            out.append(KfClip(n, seq, seq.name or PurePosixPath(name).stem))
    return out


class HkxClip(Clip):
    def __init__(self, anim, bone_names: list[str], name: str, scale: float = 1.0):
        self.anim = anim
        self.name = name
        self.duration = anim.duration
        self.frames = max(1, int(round(anim.duration * FPS)) + 1) if anim.duration > 0 else anim.frames
        self.bones = [bone_names[b] if 0 <= b < len(bone_names) else None for b in anim.track_to_bone]
        self.scale = scale

    def locals(self, frame: float) -> dict[str, np.ndarray]:
        from ..fromsoft.animation import qs_to_matrices

        # Havok frames run at the file's own rate: map this 30-a-second frame onto it
        f = float(frame) / FPS * self.anim.fps if self.anim.duration > 0 else 0
        k = int(round(min(max(f, 0), self.anim.frames - 1)))
        qs = self.anim.tracks_at(k)
        mats = qs_to_matrices(qs)
        out = {}
        for i, bone in enumerate(self.bones[:len(mats)]):
            if bone:
                m = mats[i].copy()
                m[:3, 3] *= self.scale
                out[bone] = m
        return out


@dataclass
class HavokSkeleton:
    names: list[str]
    reference: np.ndarray  # (B, 12)


def read_havok_skeleton(data: bytes) -> HavokSkeleton | None:
    from ..fromsoft.animation import Skeleton as HkSkeleton
    from ..fromsoft.formats.havok import read_hkx

    sk = HkSkeleton.from_hkx(read_hkx(data))
    return HavokSkeleton(list(sk.names), np.asarray(sk.reference_pose)) if sk is not None else None


def havok_scale(hk: HavokSkeleton, skel: Skeleton) -> float:
    """How much the Havok skeleton's translations must be scaled to match the NIF skeleton's (1 when they agree)."""
    index = {n: i for i, n in enumerate(skel.names)}
    ratios = []
    for i, name in enumerate(hk.names):
        j = index.get(name)
        if j is None:
            continue
        a = float(np.linalg.norm(hk.reference[i, :3]))
        b = float(np.linalg.norm(skel.local[j, :3, 3]))
        if a > 1e-4 and b > 1e-4:
            ratios.append(b / a)
    if not ratios:
        return 1.0
    r = float(np.median(ratios))
    return 1.0 if 0.8 < r < 1.25 else r


def read_hkx_clip(data: bytes, name: str, hk: HavokSkeleton | None, scale: float) -> HkxClip | None:
    from ..fromsoft.animation import read_animation
    from ..fromsoft.formats.havok import read_hkx

    hkx = read_hkx(data)
    anim = read_animation(hkx, name)
    if anim is None:
        return None
    names = hk.names if hk is not None else []
    if not names:  # an animation file that carries its skeleton
        from ..fromsoft.animation import Skeleton as HkSkeleton

        sk = HkSkeleton.from_hkx(hkx)
        names = list(sk.names) if sk is not None else []
    return HkxClip(anim, names, name, scale)


# -- what poses one model ----------------------------------------------------------------------------------------


class ClipSource:
    """The animation files that can pose a model, read when first listed (each file once per game folder)."""

    def __init__(self, store: Store, files: list[tuple[str, str]], fmt: str, hk_skeleton: str | None,
                 skel: Skeleton):
        self.store = store
        self.files = files  # (label, file name)
        self.fmt = fmt
        self.hk_skeleton = hk_skeleton
        self.skel = skel
        self._lock = threading.Lock()
        self._clips: dict[str, Clip] | None = None
        self.problems: list[str] = []

    def _havok(self) -> tuple[HavokSkeleton | None, float]:
        if not self.hk_skeleton:
            return None, 1.0

        def make():
            try:
                hk = read_havok_skeleton(self.store.read(self.hk_skeleton))
            except Exception as exc:  # noqa: BLE001 - said on the Pose tab
                self.problems.append(f"{self.hk_skeleton}: {exc}")
                return None
            return hk

        hk = self.store.cached(f"hkskel:{self.hk_skeleton}", make)
        return hk, (havok_scale(hk, self.skel) if hk is not None else 1.0)

    def clips(self) -> dict[str, Clip]:
        with self._lock:
            if self._clips is not None:
                return self._clips
            out: dict[str, Clip] = {}
            hk, scale = self._havok() if self.fmt == "hkx" else (None, 1.0)
            for label, f in self.files:
                def make(f=f, label=label):
                    data = self.store.read(f)
                    if f.endswith(".kf"):
                        return read_kf(data, f)
                    clip = read_hkx_clip(data, label, hk, scale)
                    return [clip] if clip is not None else []
                try:
                    got = self.store.cached(f"clip:{f}:{scale}", make)
                except Exception as exc:  # noqa: BLE001 - a broken file hides only itself
                    self.problems.append(f"{f}: {exc}")
                    continue
                for c in got:
                    key = label if len(got) == 1 else f"{label} ({c.name})"
                    while key in out:
                        key += "'"
                    out[key] = c
            self._clips = out
            return out


class BethesdaAnimations:
    """The Animations protocol over a model's rig and its clips."""

    def __init__(self, names: list[str], parents: np.ndarray, bind_local: np.ndarray, unit: float,
                 source: ClipSource | None):
        self.names_ = names
        self.skeleton = names
        self.parents = parents
        self.local = bind_local  # export frame
        self.bind_world = compose_hierarchy(bind_local, parents)
        self.unit = unit
        self.source = source
        self._s = np.diag([unit, unit, unit, 1.0])
        self._si = np.linalg.inv(self._s)
        self._index = {n: i for i, n in enumerate(names)}

    def _clips(self) -> dict[str, Clip]:
        return self.source.clips() if self.source is not None else {}

    def list(self) -> list[AnimationInfo]:
        return [AnimationInfo(k, c.frames, c.duration, FPS, "") for k, c in self._clips().items()]

    def names(self) -> list[str]:
        return list(self._clips())

    def __len__(self) -> int:
        return len(self.source.files) if self.source is not None else 0

    def __contains__(self, name: str) -> bool:
        return name in self._clips()

    def info(self, name: str) -> AnimationInfo:
        c = self._clips().get(name)
        if c is None:
            raise FormatError(f"no animation named {name}")
        return AnimationInfo(name, c.frames, c.duration, FPS, "")

    def files_used(self) -> list[str]:
        return [f for _l, f in self.source.files] if self.source is not None else []

    def clamp(self, name: str, frame: int) -> int:
        return max(0, min(int(frame), self.info(name).frames - 1))

    def local_pose(self, name: str, frame: float) -> np.ndarray:
        clip = self._clips().get(name)
        if clip is None:
            raise FormatError(f"no animation named {name}")
        out = self.local.copy()
        for bone, m in clip.locals(frame).items():
            i = self._index.get(bone)
            if i is not None:
                out[i] = self._s @ m @ self._si
        return out

    def world_matrices(self, name: str, frame: float) -> np.ndarray:
        return compose_hierarchy(self.local_pose(name, frame), self.parents)

    def skin_matrices(self, name: str, frame: float) -> np.ndarray:
        return self.world_matrices(name, frame) @ np.linalg.inv(self.bind_world)
