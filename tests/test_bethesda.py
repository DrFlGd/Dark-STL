"""The Bethesda importer (Fallout 3, New Vegas, Skyrim, Skyrim Special Edition, Fallout 4), on synthetic files built
to the layouts docs/PLAN.md describes: BSA 104/105 and BA2 archives, NIF files of each Bethesda stream, skins,
texture sets and Fallout 4 material files, .kf and Havok animations, plugins and string tables, the library
listing, names, posing, extracted folders and collected copies. Nothing here was checked on the real games'
files."""

import json
import math
import shutil
import struct
import zlib
from pathlib import Path

import numpy as np
import pytest
import synth_bethesda as S

from darkstl.errors import FormatError
from darkstl.importers import importer_for, open_model
from darkstl.importers.bethesda import BethesdaImporter, animation, catalog, forget, games, materials
from darkstl.importers.bethesda import store as storemod
from darkstl.importers.bethesda.formats import ba2, bgsm, bsa, esm, lz4, nif
from darkstl.model import MeshOptions

SKY, SSE, FO3, FNV, FO4 = games.SKYRIM, games.SKYRIM_SE, games.FALLOUT3, games.FALLOUT_NV, games.FALLOUT4


@pytest.fixture(autouse=True)
def _forget():
    yield
    forget()


def _install(tmp_path: Path, game: str) -> Path:
    root = tmp_path / game.replace(":", "")
    if game == SSE:
        S.install_skyrim(root)
    elif game == SKY:
        S.install_skyrim(root, special=False)
    elif game == FO3:
        S.install_fallout3(root)
    elif game == FNV:
        S.install_fallout3(root, new_vegas=True)
    else:
        S.install_fallout4(root)
    return root


def _entries(root: Path, game: str | None = None) -> dict:
    imp = BethesdaImporter()
    game = game or imp.detect_game(root)
    return {e.path.relative_to(root).as_posix().lower(): e for e in imp.scan(root, game)}


# -- formats ----------------------------------------------------------------------------------------------------


def test_lz4_frames_and_blocks():
    data = bytes(range(256)) * 40 + b"abc" * 3000
    assert lz4.decode_frame(lz4.encode_frame_stored(data), pure=True) == data
    # a block with a match that overlaps what it copies: "ab" then 10 more copied from 2 back
    block = bytes([0x26]) + b"ab" + struct.pack("<H", 2) + bytes([0x00])
    assert lz4.decode_block(block[:-1] + b"", pure=True)[:2] == b"ab"
    seq = bytes([0x26]) + b"ab" + struct.pack("<H", 2) + bytes([0x10]) + b"Z"
    assert lz4.decode_block(seq, pure=True) == b"ab" + b"ab" * 5 + b"Z"
    assert lz4.xxh32(b"") == 0x02CC5D05


@pytest.mark.parametrize("version,embed", [(104, False), (104, True), (105, False)])
def test_bsa_archives(tmp_path, version, embed):
    files = {"meshes/a/b.nif": b"model" * 50, "textures/c.dds": b"DDS " + b"x" * 300, "meshes/a/raw.nif": b"raw"}
    p = tmp_path / "test.bsa"
    p.write_bytes(S.build_bsa(files, version, embed_names=embed, toggle={"meshes/a/raw.nif"}))
    arc = bsa.BsaArchive(p)
    assert arc.version == version and sorted(arc.names()) == sorted(files)
    for name, data in files.items():
        assert arc.read(name) == data
    assert arc.records["meshes/a/raw.nif"].compressed is False and arc.records["textures/c.dds"].compressed
    assert bsa.version_of(p) == version
    with pytest.raises(FormatError):
        arc.read("meshes/none.nif")
    arc.close()


def test_ba2_general_and_textures(tmp_path):
    p = tmp_path / "Main.ba2"
    p.write_bytes(S.build_ba2_general({"meshes/x.nif": b"nif" * 99, "materials/y.bgsm": b"BGSM"}))
    arc = ba2.Ba2Archive(p)
    assert arc.type == "GNRL" and arc.read("meshes/x.nif") == b"nif" * 99 and arc.read("Materials\\Y.bgsm") == b"BGSM"
    t = tmp_path / "Textures.ba2"
    t.write_bytes(S.build_ba2_textures({"textures/a.dds": S.dds_rgba((1, 2, 3, 255), 8), "textures/n.dds": S.dds_bc5_flat(8)}))
    arc = ba2.Ba2Archive(t)
    from darkstl.textures import dds

    img = dds.decode_dds(arc.read("textures/a.dds"))
    assert img.shape == (8, 8, 4) and tuple(img[0, 0]) == (1, 2, 3, 255)
    assert dds.parse_dds(arc.read("textures/n.dds")).codec == "BC5"


def test_nif_header_and_blocks_of_each_stream():
    for bsver in (34, 83, 100, 130):
        data = S.skinned_model(bsver, ["a.dds", "b.dds"])
        n = nif.read_nif(data, "x.nif")
        assert n.bsver == bsver and nif.stream_version(data) == bsver
        shapes = [n.block(i) for i in range(len(n)) if isinstance(n.block(i), nif.Shape)]
        assert len(shapes) == 1
        g = n.geometry(shapes[0])
        assert g is not None and len(g.positions) == 6 and len(g.triangles) == 4
        assert np.allclose(g.positions, S.STRIP, atol=0.05)
        assert np.allclose(g.uvs, S.STRIP_UV, atol=1e-3)
        assert not n.problems
    with pytest.raises(FormatError, match="NIF file"):
        nif.read_nif(b"nope", "x.nif")


def test_nif_rotations_turn_column_vectors():
    w = S.NifWriter(83)
    r = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float)  # a quarter about Z
    w.node("Root", [], t=(1, 2, 3), r=r)
    n = nif.read_nif(w.build([0]))
    m = n.block(0).local
    assert np.allclose(m @ [1, 0, 0, 1], [1, 3, 3, 1])


def test_bgsm_material_files():
    for version in (2, 20):
        m = bgsm.read(S.bgsm(["a_d.dds", "a_n.dds", "a_s.dds"], version))
        assert m.textures == {"diffuse": "a_d.dds", "normal": "a_n.dds", "smooth_spec": "a_s.dds"} and m.two_sided
    with pytest.raises(FormatError):
        bgsm.read(b"NOPE1234")


def test_plugins_strings_and_compressed_records():
    data = S.plugin({"WEAP": [S.record("WEAP", 0x0100_0001, [("FULL", S.zs("Blade")), ("MODL", S.zs("w.nif"))],
                                       compress=True)],
                     "CELL": [S.record("CELL", 2, [("FULL", S.zs("skipped"))])]}, masters=["Skyrim.esm"])
    p = esm.Plugin(data, "Mod.esp")
    assert p.masters == ["Skyrim.esm"] and not p.localized
    recs = list(p.records({"WEAP"}))
    assert len(recs) == 1 and esm.zstring(recs[0].get("FULL")) == "Blade" and p.owner(recs[0].formid) == "Mod.esp"
    assert p.owner(0x00000005) == "Skyrim.esm"
    big = S.subrecord("MODL", b"x" * 70000)
    assert esm._fields(big)[0] == ("MODL", b"x" * 70000)
    table = esm.read_strings(S.strings_file({5: "Hello", 9: "Wörld"}))
    assert table == {5: "Hello", 9: "Wörld"}


def test_kf_animations_keys_and_splines():
    for spline in (False, True):
        clips = animation.read_kf(S.kf_file("Idle", spline=spline), "idle.kf")
        assert len(clips) == 1 and clips[0].frames == 31
        end = clips[0].locals(30)[S.ARM_BONE]
        assert np.allclose(end[:3, :3] @ [1, 0, 0], [0, 1, 0], atol=1e-3)
        assert np.allclose(end[:3, 3], S.ARM_AT, atol=0.01)
        start = clips[0].locals(0)[S.ARM_BONE]
        assert np.allclose(start[:3, :3], np.eye(3), atol=1e-3)


def test_bspline_ends_on_its_control_points():
    pts = np.array([[0.0], [1.0], [2.0], [3.0], [4.0]])
    assert animation.bspline(pts, 0)[0] == pytest.approx(0)
    assert animation.bspline(pts, 2)[0] == pytest.approx(4)
    assert 0 < animation.bspline(pts, 1)[0] < 4


# -- the importer per game ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("game", [SSE, SKY, FO3, FNV, FO4])
def test_detects_and_lists_each_game(tmp_path, game):
    root = _install(tmp_path, game)
    imp = BethesdaImporter()
    assert imp.detect_game(root) == game
    assert imp.detect_game(root / "Data") == game
    entries = _entries(root)
    assert entries and all(e.game == game and e.importer == "bethesda" for e in entries.values())
    assert importer_for(next(iter(entries.values())).path).key == "bethesda"
    skeletons = [e for k, e in entries.items() if k.endswith("skeleton.nif")]
    assert skeletons and all(e.is_lod for e in skeletons), "skeletons are hidden"


def test_skyrim_listing_kinds_and_names(tmp_path):
    root = _install(tmp_path, SSE)
    entries = _entries(root)
    cuirass = entries["data/meshes/armor/iron/cuirass_1.nif"]
    assert (cuirass.category, cuirass.group) == ("Armor", "Iron") and cuirass.packed
    assert entries["data/meshes/weapons/iron/longsword.nif"].category == "Weapons"
    assert entries["data/meshes/actors/wolf/character assets/wolf.nif"].group == "Wolf"
    head = entries["data/meshes/actors/character/facegendata/facegeom/skyrim.esm/00013bbd.nif"]
    assert head.category == "Faces & Hair"
    assert entries["data/meshes/lod/ironcuirass_lod.nif"].is_lod
    found = BethesdaImporter().names(root, SSE, list(entries.values()))
    assert found["Data/meshes/weapons/iron/longsword.nif"] == "Iron Sword"
    assert found["Data/meshes/armor/iron/cuirass_1.nif"] == "Iron Armor"
    assert found["Data/meshes/armor/iron/f/cuirass_1.nif"] == "Iron Armor (female)"
    assert found["Data/meshes/actors/character/facegendata/facegeom/skyrim.esm/00013bbd.nif"] == "Ulfric Stormcloak"
    assert found["Data/meshes/actors/wolf/character assets/wolf.nif"] == "Wolf"


@pytest.mark.parametrize("game", [SSE, SKY, FO3, FO4])
def test_skinned_models_textures_and_posing(tmp_path, game):
    root = _install(tmp_path, game)
    entries = _entries(root)
    key = {SSE: "data/meshes/armor/iron/cuirass_1.nif", SKY: "data/meshes/armor/iron/cuirass_1.nif",
           FO3: "data/meshes/creatures/dog/dogbody.nif", FO4: "data/meshes/armor/raider/raiderchest.nif"}[game]
    m = open_model(entries[key].path)
    assert m.game == game and len(m.materials) == 1
    mat = m.materials[0]
    albedo = m.textures[mat.albedo].decode()
    assert tuple(albedo[0, 0]) == S.ALBEDO
    normal = m.textures[mat.normal].decode()
    assert tuple(normal[0, 0, :3]) == (128, 128, 255), "two-channel normal maps get their blue"
    rest = m.build(MeshOptions())
    assert len(rest.faces) == 4
    extent = rest.vertices.max(0) - rest.vertices.min(0)
    assert extent[0] == pytest.approx(20 * S.UNIT, rel=1e-2) and extent[2] == pytest.approx(40 * S.UNIT, rel=1e-2)
    v = rest.vertices[rest.faces]
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    assert (n[:, 1] < 0).all(), "faces point the way their normals do"
    anims = m.animations
    assert anims is not None and len(anims.list()) >= 1 and m.rig is not None
    assert S.ARM_BONE in m.rig.names
    first = anims.list()[0]
    posed = m.build(MeshOptions(pose=(first.name, first.frames - 1)))
    # the top corner (20, 0, 40) turns a quarter about Z around the arm 20 up: to (0, 20, 40)
    target = np.array([0, 20, 40]) * S.UNIT
    assert np.min(np.linalg.norm(posed.vertices - target, axis=1)) < 2e-3
    low = posed.vertices[:, 2] < 25 * S.UNIT
    assert np.allclose(np.sort(posed.vertices[low][:, 0]), np.sort(rest.vertices[rest.vertices[:, 2] < 25 * S.UNIT][:, 0]))


def test_fallout3_kf_animations_of_a_creature(tmp_path):
    root = _install(tmp_path, FO3)
    m = open_model(_entries(root)["data/meshes/creatures/dog/dogbody.nif"].path)
    assert sorted(a.name for a in m.animations.list()) == ["locomotion/forward", "specialidle"]
    assert "creatures/dog" in " ".join(m.info)
    names = BethesdaImporter().names(root, FO3, list(_entries(root).values()))
    assert names["Data/meshes/creatures/dog/dogbody.nif"] == "Dogmeat"
    assert names["Data/meshes/weapons/1handpistol/10mmpistol.nif"] == "10mm Pistol"


def test_rigid_models_are_placed_and_markers_left_out(tmp_path):
    for game in (SKY, SSE, FO4):
        root = _install(tmp_path / game.replace(" ", ""), game)
        key = "data/meshes/weapons/iron/longsword.nif" if game != FO4 else "data/meshes/weapons/10mmpistol/10mmpistol.nif"
        m = open_model(_entries(root)[key].path)
        mesh = m.build(MeshOptions())
        assert len(mesh.faces) == 2, "the editor marker isn't part of the model"
        assert mesh.vertices[:, 0].min() == pytest.approx(5 * S.UNIT, rel=1e-2), "placed where its node puts it"
        assert m.animations is None and "isn't skinned" in m.pose_note
        forget()


def test_archives_load_in_order_and_loose_files_win(tmp_path):
    root = _install(tmp_path, SSE)
    store = catalog.store_for_folder(root)
    assert [a.path.name for a in store.archives] == ["Skyrim - Meshes0.bsa", "Skyrim - Textures0.bsa", "Update.bsa"]
    m = open_model(_entries(root)["data/meshes/weapons/iron/longsword.nif"].path)
    assert tuple(m.textures[m.materials[0].albedo].decode()[0, 0, :3]) == (255, 0, 0), "the loose copy"
    (root / "Data" / "textures" / "weapons" / "iron" / "sword.dds").unlink()
    forget()
    m = open_model(_entries(root)["data/meshes/weapons/iron/longsword.nif"].path)
    assert tuple(m.textures[m.materials[0].albedo].decode()[0, 0, :3]) == (0, 255, 0), "the patch's over the base"


def test_model_space_normal_maps_arent_used(tmp_path):
    root = tmp_path / "x"
    meshes = root / "meshes" / "actors" / "character" / "character assets"
    meshes.mkdir(parents=True)
    (meshes / "femalebody_1.nif").write_bytes(S.skinned_model(100, ["textures\\b.dds", "textures\\b_msn.dds"],
                                                              flags1=0x82401303))
    (root / "textures").mkdir()
    (root / "textures" / "b.dds").write_bytes(S.dds_rgba((5, 5, 5, 255)))
    (root / "textures" / "b_msn.dds").write_bytes(S.dds_rgba((5, 5, 5, 255)))
    assert BethesdaImporter().detect_game(root) == SSE, "an extraction: the game told by its models' stream"
    m = open_model(meshes / "femalebody_1.nif")
    assert m.materials[0].normal is None and any("model space" in d for d in m.materials[0].details)


def test_a_model_on_its_own(tmp_path):
    folder = tmp_path / "downloads"
    folder.mkdir()
    (folder / "thing.nif").write_bytes(S.rigid_model(130, ["Weapons\\Thing_d.dds"]))
    (folder / "Thing_d.dds").write_bytes(S.dds_rgba((7, 7, 7, 255)))
    m = open_model(folder / "thing.nif")
    assert m.game == FO4 and tuple(m.textures[m.materials[0].albedo].decode()[0, 0, :3]) == (7, 7, 7)


def test_every_texture_listed(tmp_path):
    root = _install(tmp_path, FO4)
    imp = BethesdaImporter()
    listed = dict(imp.list_textures(root))
    assert "armor/raider/raiderchest_d.dds" in listed
    t = imp.open_texture(root, listed["armor/raider/raiderchest_d.dds"])
    assert tuple(t.decode()[0, 0]) == S.ALBEDO and t.raw()[:4] == b"DDS "


@pytest.mark.parametrize("game", [SSE, FO4, FO3])
def test_collected_copy_opens_without_the_game(tmp_path, game):
    root = _install(tmp_path, game)
    imp = BethesdaImporter()
    key = {SSE: "data/meshes/armor/iron/cuirass_1.nif", FO4: "data/meshes/armor/raider/raiderchest.nif",
           FO3: "data/meshes/creatures/dog/dogbody.nif"}[game]
    entry = _entries(root)[key]
    files = imp.related_files(entry.path) + imp.shared_files(root, game, player_animations=True)
    saved = {f.save_as: f for f in files}
    assert key.replace("data/", "Data/") in saved
    assert storemod.MARKER in saved
    copy = tmp_path / "copy" / game.replace(":", "")
    for f in files:
        dest = copy / f.save_as
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(f.extract() if f.extract else Path(f.path).read_bytes())
    forget()
    shutil.rmtree(root)
    assert imp.detect_game(copy) == game
    entries = _entries(copy)
    model = entries[key]
    m = open_model(model.path)
    assert tuple(m.textures[m.materials[0].albedo].decode()[0, 0]) == S.ALBEDO
    assert m.animations is not None and len(m.animations.list()) >= 1
    names = imp.names(copy, game, list(entries.values()))
    assert names[key.replace("data/", "Data/")] in ("Iron Armor", "Raider Chest Piece", "Dogmeat")


def test_a_broken_archive_is_noted_and_the_rest_read(tmp_path):
    root = _install(tmp_path, SSE)
    (root / "Data" / "Broken.bsa").write_bytes(b"BSA\0" + b"\xff" * 8)
    imp = BethesdaImporter()
    entries = imp.scan(root, SSE)
    assert entries
    notes = imp.folder_notes(root, entries)
    assert notes and "Broken.bsa" in notes[0]


def test_a_profile_in_the_settings_folder_tunes_the_game(tmp_path, monkeypatch):
    from darkstl.importers import profiles

    home = tmp_path / "home"
    folder = home / "profiles"
    folder.mkdir(parents=True)
    monkeypatch.setattr(profiles, "settings_folder", lambda: folder)
    data = json.loads((Path(profiles.SHIPPED) / "skyrimse.json").read_text("utf-8"))
    data["bethesda"]["unit"] = 0.01
    data["textures"] = {"normal_green": "directx"}
    (folder / "skyrimse.json").write_text(json.dumps(data))
    profiles.forget()
    games.forget()
    try:
        root = _install(tmp_path, SSE)
        m = open_model(_entries(root)["data/meshes/weapons/iron/longsword.nif"].path)
        assert m.materials[0].normal_green == "directx"
        mesh = m.build(MeshOptions())
        assert (mesh.vertices.max(0) - mesh.vertices.min(0))[2] == pytest.approx(0.1, rel=1e-2)
    finally:
        profiles.forget()
        games.forget()


def test_engine_files_arent_models(tmp_path):
    folder = tmp_path / "plain"
    folder.mkdir()
    assert BethesdaImporter().detect_game(folder) is None
    (folder / "Data").mkdir()
    assert BethesdaImporter().detect_game(folder) is None
    assert not BethesdaImporter().can_open(folder / "x.obj")
    zipped = zlib.compress(b"x")
    assert zipped and math.isfinite(1.0)
