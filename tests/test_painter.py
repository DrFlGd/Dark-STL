"""The handoff to Model Workshop: the For Model Workshop export preset (a GLB with the textures and materials, Y up,
named <model>_for_workshop.glb), where Model Workshop is (set in Settings, or found where it's installed), and opening
an export in it."""

import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from darkstl.app import painter
from darkstl.app.service import AppError

from test_app import home, make_service, service, wait  # noqa: F401 - fixtures
from test_pipeline import weapon_dir  # noqa: F401 - fixture


def read_glb(path: Path) -> tuple[dict, bytes]:
    data = path.read_bytes()
    assert data[:4] == b"glTF"
    (length,) = struct.unpack_from("<I", data, 12)
    gltf = json.loads(data[20:20 + length])
    blob = data[20 + length + 8:]
    return gltf, blob


def opened(service):  # noqa: F811
    item = service.call("models_query", {"game": "Dark Souls III", "category": "Weapons"})["items"][0]
    return service.call("model_open", {"id": item["id"]})


def test_the_painter_preset_writes_a_textured_y_up_glb(service, tmp_path):  # noqa: F811
    m = opened(service)
    out = tmp_path / "out"
    def export(**more):
        args = {"sid": m["sid"], "which": "original", "preset": "painter", "folder": str(out), **more}
        return wait(service, service.call("export", args)["job"])

    r = export(format=".stl", units="in", textures=False)
    path = Path(r["path"])
    assert path.name == "WP_A_0300_for_workshop.glb"  # whatever the file settings say: the preset's own
    gltf, blob = read_glb(path)
    assert gltf["images"] and gltf["materials"][0]["name"] == "Blade"
    assert "baseColorTexture" in gltf["materials"][0]["pbrMetallicRoughness"]
    # the test weapon is a 1 m square lying flat (Z up in the app): Y up in the file, in metres
    pos = gltf["accessors"][gltf["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
    size = np.array(pos["max"]) - np.array(pos["min"])
    assert np.allclose(size, [1, 0, 1], atol=1e-3)
    # a name typed on the Export tab gets the preset's ending too, and nothing is written over
    again = export(name="sword")
    assert Path(again["path"]).name == "sword_for_workshop.glb"
    third = export(name="sword")
    assert Path(third["path"]).name == "sword_for_workshop (2).glb"


def test_the_painter_preset_takes_the_original_or_enhanced_model(service, tmp_path):  # noqa: F811
    m = opened(service)
    with pytest.raises(AppError, match="Finish and Cut moved to Model Workshop"):  # no Finished model or Pieces since 0.55.0
        service.call("export", {"sid": m["sid"], "which": "pieces", "preset": "painter", "folder": str(tmp_path)})
    with pytest.raises(AppError, match="no export preset"):
        service.call("export", {"sid": m["sid"], "which": "original", "preset": "slicer", "folder": str(tmp_path)})


def test_model_painter_is_found_where_it_is_installed(tmp_path, monkeypatch):
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    for k in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(painter.Path, "home", classmethod(lambda cls: tmp_path / "user"))
    assert painter.find("") is None
    # the portable zip unpacked in Downloads, into a folder of the zip's name: from before the rename, then after
    def put(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
        return path

    downloads = tmp_path / "user" / "Downloads"
    old = put(downloads / "ModelPainter_0.2.0_x64-portable" / "Model Painter" / "Model Painter.exe")
    assert painter.find("") == old
    portable = put(downloads / "ModelWorkshop_0.9.0_x64-portable" / "Model Workshop" / "Model Workshop.exe")
    assert painter.find("") == portable
    # installed for the user: found first, the renamed app's installer (cargo's program name) before the old one's
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    put(tmp_path / "local" / "Model Painter" / "model-painter.exe")
    assert painter.find("") == tmp_path / "local" / "Model Painter" / "model-painter.exe"
    installed = put(tmp_path / "local" / "Model Workshop" / "model-workshop.exe")
    assert painter.find("") == installed
    # set in Settings: that one, or none when it's gone (not another found elsewhere)
    mine = tmp_path / "tools" / "Model Workshop.exe"
    mine.parent.mkdir()
    mine.write_bytes(b"")
    assert painter.find(str(mine)) == mine
    assert painter.find(str(tmp_path / "gone.exe")) is None


def test_model_painter_setting_and_open(home, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(painter, "candidates", list)  # (none of this computer's)
    s = make_service(home)
    assert s.call("settings_get", {})["model_painter_found"] is None
    with pytest.raises(AppError, match="no program at"):
        s.call("settings_set", {"model_painter": str(tmp_path / "missing.exe")})
    exe = tmp_path / "Model Workshop" / "Model Workshop.exe"
    exe.parent.mkdir()
    exe.write_bytes(b"")
    r = s.call("settings_set", {"model_painter": f'"{exe}"'})  # pasted with quotes, as Explorer copies a path
    assert r["model_painter"] == str(exe) and r["model_painter_found"] == str(exe) and not r["model_painter_missing"]
    assert make_service(home).call("settings_get", {})["model_painter"] == str(exe)  # kept
    model = tmp_path / "sword_for_workshop.glb"
    with pytest.raises(AppError, match="isn't there any more"):
        s.call("painter_open", {"path": str(model)})
    model.write_bytes(b"glTF")
    started = []

    class Host:
        dialogs = False

        def open_with(self, program, path):
            started.append((program, path))

    s.host = Host()
    assert s.call("painter_target", {"path": str(model)}) == {"exe": str(exe), "path": str(model)}
    assert started == []  # the desktop app's window starts it itself
    s.call("painter_open", {"path": str(model)})
    assert started == [(str(exe), str(model))]
    exe.unlink()
    assert s.call("settings_get", {})["model_painter_missing"]
    with pytest.raises(AppError, match="Model Workshop wasn't found"):
        s.call("painter_open", {"path": str(model)})
    assert s.call("settings_set", {"model_painter": ""})["model_painter"] == ""


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in for Model Workshop is a shell script")
def test_model_painter_is_started_with_the_file(tmp_path):
    said = tmp_path / "said.txt"
    stub = tmp_path / "Model Workshop"
    stub.write_text(f'#!/bin/sh\nprintf "%s|%s" "$PWD" "$1" > "{said}"\n')
    os.chmod(stub, 0o755)
    model = tmp_path / "out" / "sword_for_workshop.glb"
    painter.launch(stub, model)
    end = time.time() + 10
    while not (said.exists() and said.read_text()) and time.time() < end:
        time.sleep(0.02)
    where, given = said.read_text().split("|")
    assert Path(where).resolve() == tmp_path.resolve()  # started in its own folder
    assert given == str(model)  # with the file


def _picture(gltf: dict, blob: bytes, texture: int) -> np.ndarray:
    import io

    from PIL import Image

    view = gltf["bufferViews"][gltf["images"][gltf["textures"][texture]["source"]]["bufferView"]]
    return np.asarray(Image.open(io.BytesIO(blob[view.get("byteOffset", 0):view.get("byteOffset", 0) + view["byteLength"]])))


def test_the_painter_preset_writes_model_workshops_interchange_format(service, tmp_path):  # noqa: F811
    """Model Workshop's interchange format (docs/INTERCHANGE.md in Model-Painter, version 1): its marker on the
    asset, with printSize once the Clean tab sizes the model, and the normal map in glTF's convention (this
    weapon's is DirectX style: its green turned over). A plain GLB stays plain glTF."""
    from darkstl import __version__
    from test_heightmap import encode_normals
    from test_pipeline import bump_height

    m = opened(service)
    out = tmp_path / "out"
    r = wait(service, service.call("export", {"sid": m["sid"], "which": "original", "preset": "painter", "folder": str(out)})["job"])
    gltf, blob = read_glb(Path(r["path"]))
    assert gltf["asset"]["generator"] == f"Dark STL {__version__}"
    assert gltf["asset"]["extras"] == {"modelWorkshop": {"version": 1}}
    mat = gltf["materials"][0]
    assert mat["normalTexture"]["texCoord"] == 0 and "extensions" not in mat["normalTexture"]
    got = _picture(gltf, blob, mat["normalTexture"]["index"]).astype(int)
    want = encode_normals(bump_height(), "opengl")[..., :3].astype(int)
    assert got.shape == want.shape and np.abs(got - want).max() <= 2
    assert np.abs(got[..., 1] - encode_normals(bump_height(), "directx")[..., 1]).max() > 50  # (turned over)
    # sized to print on the Clean tab: Model Workshop keeps its size
    sized = wait(service, service.call("export", {"sid": m["sid"], "which": "original", "preset": "painter",
                                                  "folder": str(out), "clean": [{"op": "transform", "height_mm": 150}]})["job"])
    assert read_glb(Path(sized["path"]))[0]["asset"]["extras"]["modelWorkshop"] == {"version": 1, "printSize": True}
    # a plain GLB has its colour only, and no marker
    plain = wait(service, service.call("export", {"sid": m["sid"], "which": "original", "format": ".glb", "units": "mm",
                                                  "folder": str(out), "name": "plain"})["job"])
    gltf, _ = read_glb(Path(plain["path"]))
    assert "extras" not in gltf["asset"] and "normalTexture" not in gltf["materials"][0]


def test_material_maps_in_the_glb(tmp_path):
    """Normal maps tiled with KHR_texture_transform, height and detail normal maps under the material's
    extras.modelWorkshop, and a picture two materials share written once."""
    from darkstl import export
    from darkstl.geometry.mesh import TriMesh

    v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    mesh = TriMesh(v, np.array([[0, 1, 2], [0, 2, 3]]), corner_uvs=np.array([[[0, 0], [1, 0], [1, 1]], [[0, 0], [1, 1], [0, 1]]], np.float32),
                   face_material=np.array([0, 1]))
    flat = export.gltf_normal_map(np.dstack([np.full((4, 4), 128, np.uint8)] * 2 + [np.zeros((4, 4), np.uint8)] * 2))
    assert (flat[..., 2] == 255).all()  # a BC5 map (no blue) gets its Z back
    heights = export.height_picture(np.linspace(0, 1, 16, dtype=np.float32).reshape(4, 4))
    assert heights.dtype == np.uint16 and heights.max() == 65535
    maps = {0: export.MaterialMaps(normal=flat, normal_repeat=(2, 3), height=heights, detail_normal=flat, detail_repeat=(8, 8)),
            1: export.MaterialMaps(normal=flat)}
    path = export.export_mesh(mesh, tmp_path / "m.glb", export.ExportOptions(scale=1000, maps=maps, interchange=True))
    gltf, blob = read_glb(path)
    a, b = gltf["materials"]
    assert a["normalTexture"]["extensions"] == {"KHR_texture_transform": {"scale": [2.0, 3.0]}}
    assert gltf["extensionsUsed"] == ["KHR_texture_transform"] and "extensionsRequired" not in gltf
    ours = a["extras"]["modelWorkshop"]
    assert ours["height"]["midLevel"] == 0.5 and ours["detailNormal"]["repeat"] == [8.0, 8.0]
    assert _picture(gltf, blob, ours["height"]["index"]).dtype == np.uint16
    assert b["normalTexture"]["index"] == a["normalTexture"]["index"] == ours["detailNormal"]["index"]
    assert len(gltf["images"]) == 2  # the normal map once, the heights once
