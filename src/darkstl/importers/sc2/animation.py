"""Posing StarCraft II models with their sequences (Stand, Walk, Attack, Death...), the model's own and those
of the ``.m3a`` animation files beside it.

A bone's position, rotation and scale are each keyed by an animation id; a sequence's collections hold key
tracks by those ids (frame times in milliseconds), so an ``.m3a`` is for a model when its tracks key the
model's bones' ids. A bone a sequence doesn't move keeps its default values. Sequences are sampled at 30
frames a second, linearly (rotations by normalised blending), as m3 tools do. The bind pose is the bones' rest
matrices (``IREF``, inverted). Matrices are carried into the export frame (metres) by scaling translations.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

from ...errors import FormatError
from ...posing import compose_hierarchy
from .formats.m3 import M3Model, Sequence, Track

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


def quat_matrices(q: np.ndarray) -> np.ndarray:
    """(n, 3, 3) rotation matrices of (n, 4) quaternions stored x, y, z, w."""
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], axis=1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], axis=1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=1),
    ], axis=1)


def trs(t: np.ndarray, r: np.ndarray, s: np.ndarray) -> np.ndarray:
    m = np.zeros((len(t), 4, 4))
    m[:, :3, :3] = quat_matrices(r) * s[:, None, :]
    m[:, :3, 3] = t
    m[:, 3, 3] = 1
    return m


def sample(track: Track, ms: float, quat: bool) -> np.ndarray:
    times, keys = track.times, track.keys
    if len(times) == 1 or ms <= times[0]:
        return keys[0]
    if ms >= times[-1]:
        return keys[-1]
    i = int(np.searchsorted(times, ms, side="right")) - 1
    span = float(times[i + 1] - times[i])
    a = (ms - float(times[i])) / span if span > 0 else 0.0
    k0, k1 = keys[i], keys[i + 1]
    if quat:
        if float(np.dot(k0, k1)) < 0:
            k1 = -k1
        q = k0 * (1 - a) + k1 * a
        return q / max(float(np.linalg.norm(q)), 1e-12)
    return k0 * (1 - a) + k1 * a


class Sc2Animations:
    def __init__(self, model: M3Model, extra: list[tuple[str, list[Sequence]]], unit: float = 1.0):
        self.model = model
        self.unit = unit
        bones = model.bones
        self.names_ = [b.name or f"bone {i}" for i, b in enumerate(bones)]
        self.skeleton = self.names_  # what the app counts the bones of
        self.parents = np.array([b.parent if 0 <= b.parent < len(bones) else -1 for b in bones], np.int64)
        s = np.diag([unit, unit, unit, 1.0])
        self._s, self._si = s, np.linalg.inv(s)
        if len(model.rests) == len(bones) and bones:
            bind_world = np.stack([np.linalg.inv(r) if abs(np.linalg.det(r)) > 1e-12 else np.eye(4)
                                   for r in model.rests])
            local = np.empty_like(bind_world)
            for i, p in enumerate(self.parents):
                local[i] = bind_world[i] if p < 0 else np.linalg.inv(bind_world[p]) @ bind_world[i]
        else:
            local = self._defaults()
        self.local = self._to_export(local)
        self.bind_world = compose_hierarchy(self.local, self.parents)
        self._lock = threading.Lock()
        self._seqs: dict[str, Sequence] = {}
        self._infos: dict[str, AnimationInfo] = {}
        for source, seqs in [("", model.sequences)] + list(extra):
            for seq in seqs:
                if not any(self._ids_moved(seq)):
                    continue
                label = seq.name
                if label in self._infos:
                    stem = source.rsplit("/", 1)[-1].rsplit(".", 1)[0] if source else "model"
                    label = f"{seq.name} ({stem})"
                    n = 2
                    while label in self._infos:
                        label = f"{seq.name} ({stem} {n})"
                        n += 1
                frames = max(1, int(round((seq.end - seq.start) / 1000.0 * FPS)) + 1)
                self._seqs[label] = seq
                self._infos[label] = AnimationInfo(label, frames, frames / FPS, FPS, source)

    def _ids_moved(self, seq: Sequence):
        for b in self.model.bones:
            yield b.location.id in seq.tracks or b.rotation.id in seq.tracks or b.scale.id in seq.tracks

    def _to_export(self, m: np.ndarray) -> np.ndarray:
        return self._s @ m @ self._si

    def _defaults(self) -> np.ndarray:
        bones = self.model.bones
        t = np.array([b.location.default[:3] if len(b.location.default) >= 3 else (0, 0, 0) for b in bones], float)
        r = np.array([b.rotation.default[:4] if len(b.rotation.default) >= 4 else (0, 0, 0, 1) for b in bones],
                     float)
        s = np.array([b.scale.default[:3] if len(b.scale.default) >= 3 else (1, 1, 1) for b in bones], float)
        s[np.all(s == 0, axis=1)] = 1.0
        return trs(t, r, s).reshape(-1, 4, 4) if len(bones) else np.zeros((0, 4, 4))

    # -- the Animations protocol -------------------------------------------------------------------------

    def list(self) -> list[AnimationInfo]:
        return list(self._infos.values())

    def names(self) -> list[str]:
        return list(self._infos)

    def __len__(self) -> int:
        return len(self._infos)

    def __contains__(self, name: str) -> bool:
        return name in self._infos

    def info(self, name: str) -> AnimationInfo:
        try:
            return self._infos[name]
        except KeyError:
            raise FormatError(f"no animation named {name}") from None

    def files_used(self) -> list[str]:
        return list(dict.fromkeys(i.source for i in self._infos.values() if i.source))

    def clamp(self, name: str, frame: int) -> int:
        return max(0, min(int(frame), self.info(name).frames - 1))

    def local_pose(self, name: str, frame: float) -> np.ndarray:
        seq = self._seqs[self.info(name).name]
        ms = seq.start + float(frame) * 1000.0 / FPS
        bones = self.model.bones
        t = np.zeros((len(bones), 3))
        r = np.zeros((len(bones), 4))
        s = np.ones((len(bones), 3))
        for i, b in enumerate(bones):
            tr = seq.tracks.get(b.location.id)
            t[i] = sample(tr, ms, False)[:3] if tr is not None else (b.location.default[:3] or (0, 0, 0))
            tr = seq.tracks.get(b.rotation.id)
            r[i] = sample(tr, ms, True)[:4] if tr is not None else (b.rotation.default[:4] or (0, 0, 0, 1))
            tr = seq.tracks.get(b.scale.id)
            s[i] = sample(tr, ms, False)[:3] if tr is not None else (b.scale.default[:3] or (1, 1, 1))
        s[np.all(s == 0, axis=1)] = 1.0
        return self._to_export(trs(t, r, s))

    def world_matrices(self, name: str, frame: float) -> np.ndarray:
        return compose_hierarchy(self.local_pose(name, frame), self.parents)

    def skin_matrices(self, name: str, frame: float) -> np.ndarray:
        return self.world_matrices(name, frame) @ np.linalg.inv(self.bind_world)
