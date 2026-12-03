"""The For Model Workshop GLB carries the model's animations: glTF animations of its skeleton's nodes (translation,
rotation and scale per bone, LINEAR, seconds), so Model Workshop can pose the model with the game's animations.
Played back with the GLB's own skin, a frame puts the mesh where Dark STL's Pose tab does."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from test_animation import FRAMES
from test_app import home, make_service, wait  # noqa: F401 - fixture
from test_painter import read_glb
from test_posing import _open, game  # noqa: F401 - fixture

from darkstl import export, posing
from darkstl.model import MeshOptions

COMPONENTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
DTYPES = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}


def accessor(gltf: dict, blob: bytes, i: int) -> np.ndarray:
    acc = gltf["accessors"][i]
    view = gltf["bufferViews"][acc["bufferView"]]
    k = COMPONENTS[acc["type"]]
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    arr = np.frombuffer(blob, DTYPES[acc["componentType"]], acc["count"] * k, start)
    return arr.reshape(acc["count"], k) if k > 1 else arr


def trs_matrix(t, q, s) -> np.ndarray:
    x, y, z, w = q
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m = np.eye(4)
    m[:3, :3] = r * np.asarray(s)
    m[:3, 3] = t
    return m


def sample(gltf: dict, blob: bytes, clip: dict, node: int, path: str, t: float, rest):
    """A node's ``path`` at time ``t`` in ``clip`` (its rest value when the clip doesn't move it)."""
    for ch in clip["channels"]:
        if ch["target"]["node"] == node and ch["target"]["path"] == path:
            sm = clip["samplers"][ch["sampler"]]
            times, values = accessor(gltf, blob, sm["input"]), accessor(gltf, blob, sm["output"])
            if len(times) == 1:
                return values[0]
            i = int(np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(times) - 2))
            a = (t - times[i]) / (times[i + 1] - times[i])
            v0, v1 = values[i].astype(np.float64), values[i + 1].astype(np.float64)
            if path == "rotation":
                if np.dot(v0, v1) < 0:
                    v1 = -v1
                v = v0 * (1 - a) + v1 * a  # (a frame's own key: a is 0 or 1, no slerp needed)
                return v / np.linalg.norm(v)
            return v0 * (1 - a) + v1 * a
    return np.asarray(rest)


def skinned_positions(gltf: dict, blob: bytes, clip: dict | None, t: float) -> np.ndarray:
    """The GLB's mesh as a glTF viewer draws it at time ``t`` of ``clip`` (linear blend skinning)."""
    nodes = gltf["nodes"]
    parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    local = {}
    for i, n in enumerate(nodes):
        if "matrix" in n:
            local[i] = np.array(n["matrix"]).reshape(4, 4).T
        else:
            rest = {"translation": [0, 0, 0], "rotation": [0, 0, 0, 1], "scale": [1, 1, 1], **n}
            parts = [sample(gltf, blob, clip, i, p, t, rest[p]) if clip else rest[p] for p in ("translation", "rotation", "scale")]
            local[i] = trs_matrix(*parts)

    def world(i):
        return local[i] if i not in parent else world(parent[i]) @ local[i]

    skin = gltf["skins"][0]
    ibm = accessor(gltf, blob, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    joint_m = np.stack([world(j) @ ibm[k] for k, j in enumerate(skin["joints"])])
    # every primitive's vertices (by part, each has its own), each list once
    lists = list(dict.fromkeys((a["POSITION"], a["JOINTS_0"], a["WEIGHTS_0"])
                               for a in (p["attributes"] for p in gltf["meshes"][0]["primitives"])))
    pos = np.concatenate([accessor(gltf, blob, i) for i, _j, _w in lists]).astype(np.float64)
    joints = np.concatenate([accessor(gltf, blob, j) for _i, j, _w in lists]).astype(np.int64)
    weights = np.concatenate([accessor(gltf, blob, w) for _i, _j, w in lists]).astype(np.float64)
    m = np.einsum("vk,vkij->vij", weights, joint_m[joints])
    return np.einsum("vij,vj->vi", m[:, :3, :3], pos) + m[:, :3, 3]


def _sorted_rows(a: np.ndarray) -> np.ndarray:
    """The points, each once (a GLB splits a vertex where its UVs do), in order."""
    return np.unique(np.round(np.asarray(a, np.float64), 4), axis=0)


def _export(s, sid, tmp_path, **args):
    out = wait(s, s.call("export", {"sid": sid, "which": "original", "folder": str(tmp_path), "name": "c2000",
                                    "preset": "painter", **args})["job"])
    gltf, blob = read_glb(Path(out["path"]))
    return out, gltf, blob


def test_the_painter_glb_carries_the_animations_and_plays_them_as_the_pose_tab_poses(home, game, tmp_path):  # noqa: F811
    s = make_service(home)
    wait(s, s.call("folder_add", {"path": str(game)})["job"])
    _, m = _open(s, "c2000")
    # posed at a frame of the second animation, with a bone turned on top: that animation comes first
    out, gltf, blob = _export(s, m["sid"], tmp_path, pose=["a000_003000", 5], bones={"hand": [0, 0, 45]})
    assert out["animations"] == 2 and out["animations_left_out"] == 0
    clips = gltf["animations"]
    assert [c["name"] for c in clips] == ["a000_003000", "a000_000000"]
    assert clips[0]["extras"]["fps"] > 0
    # the bones an animation moves are written as translation, rotation and scale, as glTF asks
    joints = gltf["skins"][0]["joints"]
    for j in joints:
        assert "matrix" not in gltf["nodes"][j] and {"translation", "rotation", "scale"} <= set(gltf["nodes"][j])
    for ch in clips[0]["channels"]:
        assert ch["target"]["node"] in joints and ch["target"]["path"] in ("translation", "rotation", "scale")
        assert clips[0]["samplers"][ch["sampler"]]["interpolation"] == "LINEAR"

    # with no animation playing it stands in the pose it was exported in
    model = s.sessions[m["sid"]].model
    posed = model.build_mesh(MeshOptions(pose=("a000_003000", 5), bones={"hand": (0, 0, 45)}))
    want = posed.vertices @ export.Z_UP_TO_Y_UP.T
    assert np.allclose(_sorted_rows(skinned_positions(gltf, blob, None, 0)), _sorted_rows(want), atol=1e-4)
    # and each frame of each animation puts the mesh where the Pose tab does at that frame
    fps = clips[0]["extras"]["fps"]
    first, last = (model.build_mesh(MeshOptions(pose=("a000_000000", f))).vertices for f in (0, FRAMES - 1))
    assert not np.allclose(first, last, atol=1e-3)  # the animation moves the mesh
    for clip in clips:
        for f in (0, 3, FRAMES - 1):
            want = model.build_mesh(MeshOptions(pose=(clip["name"], f))).vertices @ export.Z_UP_TO_Y_UP.T
            got = skinned_positions(gltf, blob, clip, f / fps)
            assert np.allclose(_sorted_rows(got), _sorted_rows(want), atol=1e-4), (clip["name"], f)
    # and the skeleton's bones too
    rig = model.rig
    world = posing.bone_world(rig, ("a000_000000", 4))
    node = gltf["nodes"][joints[2]]
    t = sample(gltf, blob, clips[1], joints[2], "translation", 4 / fps, node["translation"])
    hand_local = np.linalg.pinv(world[1]) @ world[2]
    assert np.allclose(t, export.Z_UP_TO_Y_UP @ hand_local[:3, 3], atol=1e-5)


def test_the_clean_tab_moves_the_animated_skeleton_with_the_model(home, game, tmp_path):  # noqa: F811
    s = make_service(home)
    wait(s, s.call("folder_add", {"path": str(game)})["job"])
    _, m = _open(s, "c2000")
    steps = [{"op": "transform", "scale": 2, "floor": True}]
    out, gltf, blob = _export(s, m["sid"], tmp_path, clean=steps)
    assert out["animations"] == 2
    session = s.sessions[m["sid"]]
    from darkstl import clean as cleanup

    fps = gltf["animations"][0]["extras"]["fps"]
    for clip in gltf["animations"]:
        posed = session.model.build_mesh(MeshOptions(pose=(clip["name"], 6)))
        affine = cleanup.apply(session.model.build_mesh(MeshOptions()), cleanup.CleanList.of(steps)).affine
        want = (posed.vertices @ affine[:3, :3].T + affine[:3, 3]) @ export.Z_UP_TO_Y_UP.T
        got = skinned_positions(gltf, blob, clip, 6 / fps)
        assert np.allclose(_sorted_rows(got), _sorted_rows(want), atol=1e-4), clip["name"]


def test_animations_are_left_out_when_asked_over_the_limit_or_without_weights(home, game, tmp_path, monkeypatch):  # noqa: F811
    s = make_service(home)
    wait(s, s.call("folder_add", {"path": str(game)})["job"])
    _, m = _open(s, "c2000")
    # asked not to
    out, gltf, _ = _export(s, m["sid"], tmp_path, animations=False)
    assert "animations" not in gltf and "animations" not in out
    assert gltf["nodes"][0]["skin"] == 0
    # a plain GLB keeps to its skeleton unless asked for them
    plain = wait(s, s.call("export", {"sid": m["sid"], "which": "original", "format": ".glb", "units": "mm",
                                      "folder": str(tmp_path), "name": "plain"})["job"])
    gltf, _ = read_glb(Path(plain["path"]))
    assert "animations" not in gltf and "matrix" in gltf["nodes"][1]
    # over the limit: what fits goes in, the rest is counted
    from types import SimpleNamespace

    every, _ = s._export_animations(s.sessions[m["sid"]], {}, None, SimpleNamespace(report=lambda *_a: None))
    assert every[0].nbytes == every[1].nbytes > 0
    monkeypatch.setattr(type(s), "ANIMATION_BYTES", every[0].nbytes + 1)
    out, gltf, _ = _export(s, m["sid"], tmp_path, pose=["a000_003000", 1])
    assert out["animations"] == 1 and out["animations_left_out"] == 1
    assert [c["name"] for c in gltf["animations"]] == ["a000_003000"]
    # the enhanced model has no weights: no animations, and why
    job = s.call("enhance", {"sid": m["sid"], "settings": {"target_vertices": 2000, "source": "none"}, "step": "mesh"})
    wait(s, job["job"])
    out = wait(s, s.call("export", {"sid": m["sid"], "which": "enhanced", "folder": str(tmp_path), "name": "enh",
                                    "preset": "painter"})["job"])
    assert out["animations"] == 0 and "original" in out["animations_note"]
    # a model without animations writes none, and says nothing of them
    _, m2 = _open(s, "c2001")
    out, gltf, _ = _export(s, m2["sid"], tmp_path)
    assert "animations" not in gltf and out.get("animations", 0) == 0 and "animations_note" not in out


@pytest.mark.parametrize("deg", [(0, 0, 0), (179, 1, -2), (90, 45, -30), (-120, 80, 170)])
def test_matrices_split_into_translation_rotation_and_scale(deg):
    m = np.eye(4)
    m[:3, :3] = posing.turn_matrix(deg) @ np.diag([1.5, 2.0, 0.5])
    m[:3, 3] = [1, -2, 3]
    t, q, s = export._trs(m[None])
    assert np.allclose(trs_matrix(t[0], q[0], s[0]), m, atol=1e-9)
    mirrored = m @ np.diag([1, 1, -1, 1])
    t, q, s = export._trs(mirrored[None])
    assert s[0, 2] < 0 and np.allclose(trs_matrix(t[0], q[0], s[0]), mirrored, atol=1e-9)


def test_a_model_package_exports_the_same_animations(home, game, tmp_path):  # noqa: F811
    """A package keeps its animations sampled per frame (no pose_all): the GLB takes the same keys from it."""
    from types import SimpleNamespace

    from darkstl import package
    from darkstl.importers import open_model

    model = open_model(game / "chr" / "c2000.chrbnd.dcx")
    folder = tmp_path / "pkg" / "c2000.chrbnd.dcx.darkpkg"
    folder.mkdir(parents=True)
    store = package.AssetStore(tmp_path / "pkg" / "assets")
    package._write_model(folder, "c2000", model, store, package.WriteOptions())
    index = {"format": package.FORMAT, "version": package.VERSION, "models": [{"file": "c2000.json"}],
             "source": "chr/c2000.chrbnd.dcx"}
    (folder / package.INDEX).write_text(__import__("json").dumps(index))
    packed = package.load_package(folder / package.INDEX)
    assert packed.rig.pose_all is None
    s = make_service(home)
    job = SimpleNamespace(report=lambda *_a: None)
    got, left = s._export_animations(SimpleNamespace(model=packed), {}, None, job)
    want, _ = s._export_animations(SimpleNamespace(model=model), {}, None, job)
    assert left == 0 and [a.name for a in got] == [a.name for a in want] and len(got) == 2
    for a, b in zip(got, want):
        assert np.allclose(a.times, b.times)
        for (still_a, first_a, moving_a), (still_b, first_b, moving_b) in zip(a.baked, b.baked):
            assert (still_a == still_b).all() and np.allclose(first_a, first_b, atol=1e-5)
            assert np.allclose(moving_a, moving_b, atol=1e-5)
