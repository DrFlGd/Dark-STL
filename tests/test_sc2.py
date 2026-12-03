"""The StarCraft II importer, on synthetic files built to the layouts docs/PLAN.md describes: BLTE frames, the CASC
storage (build info, build config, encoding file, local indexes, data archives), the MNDX root and its MAR name
dictionaries, M3 models and .m3a animations, materials and textures, names from the game data, the library
listing, posing, a loose extracted folder and a collected copy. Nothing here was checked on the real game's
files."""

import json
import math
import shutil
import struct
from pathlib import Path

import numpy as np
import pytest
import synth_sc2 as S
from test_app import home  # noqa: F401 - fixture

from darkstl.errors import FormatError
from darkstl.importers import importer_for, open_model
from darkstl.importers.sc2 import Sc2Importer, catalog, games, materials
from darkstl.importers.sc2 import store as storemod
from darkstl.importers.sc2.formats import blte, casc, m3, mndx
from darkstl.model import MeshOptions

MARINE = f"{S.VOID}/{S.ASSETS}/Units/Terran/Marine/Marine.m3"


@pytest.fixture
def install(tmp_path):
    root = tmp_path / "StarCraft II"
    S.install(root)
    yield root
    storemod.forget()


@pytest.fixture
def extracted(tmp_path):
    root = tmp_path / "CascView"
    S.loose(root)
    yield root
    storemod.forget()


def _entries(root: Path, imp: Sc2Importer | None = None) -> dict:
    imp = imp or Sc2Importer()
    return {e.stem: e for e in imp.scan(root, games.GAME)}


# -- formats --------------------------------------------------------------------------------------------------


def test_blte_raw_zlib_and_encrypted_frames():
    data = bytes(range(256)) * 10
    for table in (True, False):
        assert blte.decode(blte.encode([("N", data)], table)) == data
    assert blte.decode(blte.encode([("Z", data[:1000]), ("N", data[1000:2000]), ("Z", data[2000:])])) == data
    with pytest.raises(blte.EncryptedError, match="encrypted"):
        blte.decode(blte.encode([("E", b"\x01secret")]))
    with pytest.raises(FormatError):
        blte.decode(b"NOPE")


def _paths(n: int, seed: int = 1) -> list[str]:
    """Names like the game's: long, sharing folders and endings, so every trie of the chain gets longer labels."""
    rng = np.random.default_rng(seed)
    parts = ["Assets", "Units", "Terran", "Zerg", "Protoss", "Marine", "Marauder", "Textures", "Effects",
             "Buildings", "Portraits", "Hydralisk", "Zealot"]
    ends = [".dds", ".m3", ".m3a", "_Diffuse.dds", "_Normal.dds", "_Specular.dds"]
    return sorted({"/".join(rng.choice(parts, rng.integers(1, 7))) + str(rng.choice(ends)) for _ in range(n)})


MAR_KEYS = ["mods/core.sc2mod/base.sc2assets", "mods/liberty.sc2mod/base.sc2assets", "assets/a.dds",
            "assets/ab.dds", "assets/units/terran/marine/marine.m3", "x", "mods"]


@pytest.mark.parametrize("mode", sorted(S.MAR_MODES))
def test_mar_name_dictionaries(mode):
    for keys in (MAR_KEYS, _paths(2000)):
        data, numbers = S.mar(keys, mode)
        names = mndx.read_mar(data)
        assert sorted(names) == sorted(keys)
        assert all(names[i] == k for k, i in numbers.items()), "numbered as the trie's terminal nodes rank them"
    trie = mndx.Trie(mndx._Stream(data, 4))
    assert trie.count == S.MAR_MODES[mode][0] == trie.config & 0x7F, "every trie of the chain was used"


def test_mar_dictionaries_as_marisa_writes_them():
    """What stopped 0.57.2 on the real game: marisa (and so Blizzard's MAR files) keeps the terminal flags of the
    first trie only, the tries of longer labels an empty bit vector there; and children go by weight, not label."""
    data, numbers, nodes = S.trie([b"Marine.m3", b"Marauder.m3"], "marisa", weights=[5.0, 1.0])
    trie = mndx.Trie(mndx._Stream(b"MAR\0" + data, 4))
    # super-root 10, root: one child ("Mar"), "Mar": two children, then the two leaves and the closing 0
    assert trie.louds.bits.astype(int).tolist() == [1, 0, 1, 0, 1, 1, 0, 0, 0, 0]
    assert trie.terminal.bits.astype(int).tolist() == [0, 0, 1, 1, 0] and trie.link.bits.tolist()[1:] == [1] * 3
    assert trie.next is not None and trie.next.terminal.size == 0 and trie.next.terminal.num_ones == 0
    empty_bits = struct.pack("<Q", 0) + struct.pack("<II", 0, 0) + struct.pack("<Q", 0) * 3
    assert empty_bits in data, "a bit vector never built: no words, no bits, no indexes"
    assert numbers == {b"Marine.m3": 0, b"Marauder.m3": 1}, "the heavier name's node comes first"
    assert mndx.read_mar(b"MAR\0" + data) == ["Marine.m3", "Marauder.m3"]


def test_a_mar_that_doesnt_read_names_every_place_and_field():
    data, _ = S.mar(MAR_KEYS)
    bad = data[:4] + struct.pack("<Q", 0x7FFF0000) + data[12:]
    with pytest.raises(FormatError) as err:
        mndx.read_mar(bad)
    msg = str(err.value)
    assert f"offset 4: trie 1 louds bit vector units at byte 0x4: size 0x7fff0000 > file 0x{len(bad):x}" in msg
    assert "offset 8: trie 1 louds bit vector units at byte 0x8" in msg
    # the bits are there but the count of ones is wrong: the field and its place are named
    t = mndx.Trie(mndx._Stream(data, 4))
    at = 4 + 8 + (len(t.louds.bits) + 63) // 64 * 8 + 4  # louds units, then its bit count, then its count of ones
    bad = data[:at] + struct.pack("<I", t.louds.num_ones + 1) + data[at + 4:]
    with pytest.raises(FormatError, match=r"offset 4: trie 1 louds bit vector at byte 0x4: says 0x[0-9a-f]+ ones"):
        mndx.read_mar(bad)


FILES5 = [(f"mods/{m}.sc2mod/base.sc2assets/Assets/{leaf}", bytes([i]) * 15 + b"\0", 100 + i)
          for i, (m, leaf) in enumerate([("core", "a.dds"), ("liberty", "a.dds"), ("liberty", "b.m3"),
                                         ("void", "b.m3"), ("void", "Units/x.m3")])]


def test_mndx_root_lists_every_file_with_its_key():
    for mode in S.MAR_MODES:
        got = {f.name: (f.ckey, f.size) for f in mndx.read_root(S.mndx(FILES5, mode))}
        assert got == {n: (c, s) for n, c, s in FILES5}, mode  # a key ending in a zero byte keeps it
    assert {f.name for f in mndx.read_root(S.mndx(FILES5, header_version=1))} == {n for n, _c, _s in FILES5}


def _mar_info(root: bytes, i: int) -> tuple[int, int]:
    mar_off = struct.unpack_from("<I", root, 20)[0]
    _index, size, _hi, off, _ohi = struct.unpack_from("<5I", root, mar_off + 20 * i)
    return off, size


def test_a_root_whose_full_names_dont_read_still_names_every_file():
    root = bytearray(S.mndx(FILES5))
    off, _size = _mar_info(root, 2)
    root[off + 4:off + 12] = struct.pack("<Q", 0xFFFFFFFF)
    stats: dict = {}
    got = {f.name: (f.ckey, f.size) for f in mndx.read_root(bytes(root), stats)}
    assert got == {n: (c, s) for n, c, s in FILES5}, "named by package and name in it, as CascLib names them"
    assert stats["full_error"].startswith("MAR 2 (full names, 0x") and "offset 4: trie 1 louds" in stats["full_error"]
    assert "full names not read" in storemod.root_summary(stats, len(root))


def test_a_root_whose_names_dont_read_says_which_dictionary():
    root = bytearray(S.mndx(FILES5))
    off, size = _mar_info(root, 1)
    root[off + 4:off + 12] = struct.pack("<Q", 0xFFFFFFFF)
    with pytest.raises(FormatError, match=rf"MAR 1 \(names in packages, 0x{size:x} bytes at 0x{off:x}\): the MAR "
                                          r"name dictionary doesn't read: offset 4: trie 1 louds bit vector units"):
        mndx.read_root(bytes(root))


def test_casc_storage_reads_files_by_key(tmp_path):
    files = {"mods/core.sc2mod/base.sc2assets/a.txt": b"hello" * 100,
             "mods/core.sc2mod/base.sc2assets/b.txt": b"world"}
    keys = S.casc_install(tmp_path, files, {"mods/core.sc2mod/base.sc2assets/a.txt": [("Z", 7), ("N", 99)]})
    st = casc.Storage(tmp_path, tmp_path / "SC2Data")
    assert st.build_key == keys["build_key"] and len(st.index) > 0
    for name, data in files.items():
        assert st.read_ckey(keys["files"][name]) == data
    roots = mndx.read_root(st.root())
    assert {r.name for r in roots} == set(files)
    with pytest.raises(FormatError):
        st.read_ckey(b"\x01" * 16)
    st.close()


def test_build_info_picks_the_starcraft_row(tmp_path):
    (tmp_path / ".build.info").write_text("Branch!STRING:0|Active!DEC:1|Build Key!HEX:16|Product!STRING:0\n"
                                          "eu|1|aaaa|hero\neu|0|bbbb|s2\neu|1|cccc|s2\n")
    rows = casc.read_build_info(tmp_path / ".build.info")
    assert casc.active_build(rows)["Build Key"] == "cccc"
    assert casc.bucket_of(bytes(range(9))) == (0x08 & 0xF) ^ (0x08 >> 4)


def test_m3_structure_sizes_match_the_format_description():
    for tag, versions in m3.KNOWN_SIZES.items():
        for version, size in versions.items():
            assert m3.size_of(tag, version) == size, (tag, version)
    size, layout = m3.vertex_layout(0x182007D)
    assert size == 32 and layout["uv0"][0] == 24 and layout["normal"][0] == 20  # the common unit format


def test_m3_model_reads_mesh_bones_materials_and_sequences():
    model = m3.read_model(S.model_m3(), "Marine.m3")
    assert model.name == "Marine" and model.version == 23
    assert len(model.vertices.positions) == 7 and len(model.regions) == 2
    assert [b.name for b in model.bones] == ["Root", "Arm"] and model.bones[1].parent == 0
    assert np.allclose(np.linalg.inv(model.rests[1])[:3, 3], [0, 0, 1])
    assert model.standard[0].layers["diff"].path == "Assets/Textures/Marine_Diffuse.dds"
    assert [r.material_ref for r in model.regions] == [0, 1]
    (seq,) = model.sequences
    assert seq.name == "Stand" and seq.end == 1000 and S.ARM_ROT in seq.tracks
    assert np.allclose(model.vertices.uvs[2] / 2048, [1, 0])
    seqs, ids = m3.read_animation_file(S.animation_m3a(), "x.m3a")
    assert [s.name for s in seqs] == ["Walk"] and ids == {S.ARM_ROT}
    with pytest.raises(FormatError, match="isn't an M3"):
        m3.read_model(b"NOPE" * 10)


def test_normal_maps_and_team_colour():
    flat = materials.unswizzled_normal(S.dxt5nm_flat())
    assert tuple(flat[0, 0, :3]) == (128, 128, 255)
    plain = np.zeros((2, 2, 4), np.uint8)
    plain[..., :3] = (128, 128, 255)
    plain[..., 3] = 255
    assert tuple(materials.unswizzled_normal(plain)[0, 0]) == (128, 128, 255, 255)
    # many of the game's maps keep a mask in red and leave blue black: X is still in alpha
    masked = S.dxt5nm_flat(mask=True)
    masked[0, :, 3] = 200  # X leans one way along the top row
    out = materials.unswizzled_normal(masked)
    assert (out[1:, :, :3] == (128, 128, 255)).all(), "flat where alpha and green are at the middle"
    assert out[0, 0, 0] == 200 and out[0, 0, 2] > 200 and (out[..., 3] == 255).all()
    # an ordinary map whose alpha holds something else is left as it is
    gloss = plain.copy()
    gloss[..., 0] = (100, 160)
    gloss[..., 3] = (0, 128)
    assert (materials.unswizzled_normal(gloss)[..., :3] == gloss[..., :3]).all()
    tc =materials.team_coloured(S.diffuse(), (255, 0, 0))
    assert tuple(tc[3, 0]) == (200, 200, 200, 255), "the picture where the mask is full"
    assert tc[0, 0, 0] > 150 and tc[0, 0, 1] == 0 and tc[0, 0, 3] == 255, "team colour where it's empty"


@pytest.mark.parametrize("name, kind, group", [
    (f"{S.LIB}/{S.ASSETS}/Units/Terran/Marine/Marine.m3", "Characters", "Terran"),
    (f"{S.NOVA}/{S.ASSETS}/Units/Terran/Nova/Nova.m3", "Characters", "Terran (Nova)"),
    (f"mods/voidstory.sc2mod/{S.ASSETS}/Units/Protoss/Artanis/Artanis.m3", "Characters", "Protoss (campaign)"),
    (f"{S.LIB}/{S.ASSETS}/Buildings/Zerg/Hatchery/Hatchery.m3", "Buildings", "Zerg"),
    (f"{S.LIB}/{S.ASSETS}/Portraits/Terran/MarinePortrait.m3", "Portraits", "Terran"),
    (f"{S.LIB}/{S.ASSETS}/Units/Zerg/Zergling/ZerglingPortrait.m3", "Portraits", "Zerg"),
    (f"{S.LIB}/{S.ASSETS}/Doodads/Agria_Rock/Agria_Rock.m3", "Props", "Agria"),
    (f"{S.LIB}/{S.ASSETS}/Effects/Protoss/Blink/Blink.m3", "Effects", "Protoss"),
])
def test_classify(name, kind, group):
    assert catalog.classify(name) == (kind, group)


# -- the importer ---------------------------------------------------------------------------------------------


def test_detects_and_lists_the_install(install, tmp_path):
    imp = Sc2Importer()
    assert imp.detect_game(install) == games.GAME
    assert imp.detect_game(install / "SC2Data") == games.GAME
    other = tmp_path / "Other"
    other.mkdir()
    (other / ".build.info").write_text("Branch!STRING:0|Build Key!HEX:16|Product!STRING:0\neu|aa|hero\n")
    assert imp.detect_game(other) is None
    entries = _entries(install, imp)
    assert set(entries) == {"Marine", "MarinePortrait", "Barracks", "Agria_Rock", "Explosion", "Nova"}
    marine = entries["Marine"]
    assert marine.path == install / "SC2Data" / MARINE, "the newest mod's copy is listed"
    assert (marine.category, marine.group) == ("Characters", "Terran") and marine.packed
    assert entries["Barracks"].category == "Buildings" and entries["Explosion"].category == "Effects"
    assert entries["Nova"].group == "Terran (Nova)"
    assert importer_for(marine.path).key == "sc2"


def test_names_from_the_game_data(install):
    imp = Sc2Importer()
    entries = list(_entries(install, imp).values())
    found = imp.names(install, games.GAME, entries)
    assert found == {f"SC2Data/{MARINE}": "Space Marine",
                     f"SC2Data/{S.LIB}/{S.ASSETS}/Portraits/Terran/MarinePortrait.m3": "Space Marine (portrait)",
                     f"SC2Data/{S.LIB}/{S.ASSETS}/Buildings/Terran/Barracks/Barracks.m3": "Barracks"}


def test_model_textures_and_materials(install):
    m = open_model(_entries(install)["Marine"].path)
    body, visor = m.materials
    assert body.albedo == "Assets/Textures/Marine_Diffuse.dds" + materials.TEAM
    assert body.normal == "Assets/Textures/Marine_Normal.dds" + materials.NORMAL
    assert body.specular == "Assets/Textures/Marine_Specular.tga"
    albedo = m.textures[body.albedo].decode()
    assert albedo.shape == (4, 4, 4) and albedo[3, 0, 3] == 255 and tuple(albedo[3, 0, :3]) == (200, 200, 200)
    assert (m.textures[body.normal].decode()[..., :3] == (128, 128, 255)).all(), "X from alpha, though red holds a mask"
    assert m.textures[body.specular].decode()[0, 0, 0] == 90  # a TGA
    # the void model's visor: void's own texture over core's
    assert tuple(m.textures[visor.albedo].decode()[0, 0, :3]) == (255, 0, 0)
    assert m.textures[visor.albedo].raw()[:4] == b"DDS "
    assert [p.name for p in m.parts] == ["Region 0 (Marine_Body)", "Region 1 (Marine_Visor)"]
    mesh = m.build(MeshOptions())
    assert len(mesh.faces) == 3
    extent = mesh.vertices.max(0) - mesh.vertices.min(0)
    assert extent[0] == pytest.approx(2.0) and extent[2] == pytest.approx(4.0)  # void's copy: twice the size
    uv = mesh.corner_uvs.reshape(-1, 2)
    assert uv.min() >= -1e-6 and uv.max() <= 1 + 1e-6
    v = mesh.vertices[mesh.faces]
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    assert (n[:, 1] < 0).all(), "faces point the way their normals do"
    only_body = m.build(MeshOptions(parts={0}))
    assert len(only_body.faces) == 2


def test_posing_with_the_model_and_m3a_sequences(install):
    m = open_model(_entries(install)["Marine"].path)
    assert [a.name for a in m.animations.list()] == ["Stand", "Walk"], "Other.m3a keys none of its bones"
    assert m.animations.info("Stand").frames == 31 and m.animations.info("Walk").frames == 16
    assert m.rig is not None and m.rig.names == ["Root", "Arm"]
    rest = m.build(MeshOptions())
    posed = m.build(MeshOptions(pose=("Stand", 30)))
    # the top corner at (2, 0, 4) turns a quarter about Z around the Arm two units up: to (0, 2, 4)
    top = np.argmin(np.linalg.norm(rest.vertices - [2, 0, 4], axis=1))
    near = np.min(np.linalg.norm(posed.vertices - [0, 2, 4], axis=1))
    assert near < 1e-4
    assert np.allclose(np.sort(posed.vertices[:, 2]), np.sort(rest.vertices[:, 2]), atol=1e-5)
    assert np.linalg.norm(rest.vertices[top] - [2, 0, 4]) < 1e-6
    walk = m.build(MeshOptions(pose=("Walk", 15)))  # a quarter about X: the top corner leans forward
    assert np.min(np.linalg.norm(walk.vertices - [2, -2, 2], axis=1)) < 1e-4
    half = m.animations.local_pose("Stand", 15)
    angle = math.atan2(half[1, 1, 0], half[1, 0, 0])
    assert angle == pytest.approx(math.pi / 4, abs=1e-3)


def test_static_models_and_their_names(install):
    m = open_model(_entries(install)["Agria_Rock"].path)
    assert m.animations is None and "no bones" in m.pose_note
    assert len(m.build(MeshOptions()).faces) == 3


def test_a_loose_extracted_folder(extracted):
    imp = Sc2Importer()
    assert imp.detect_game(extracted) == games.GAME
    entries = _entries(extracted, imp)
    marine = entries["Marine"]
    assert marine.path == extracted / MARINE and not marine.packed
    m = open_model(marine.path)
    assert [a.name for a in m.animations.list()] == ["Stand", "Walk"]
    assert m.materials[0].albedo.endswith(materials.TEAM)
    assert imp.names(extracted, games.GAME, list(entries.values()))[MARINE] == "Space Marine"
    # a folder inside a mod is the game too, and lists what it holds
    inner = extracted / S.LIB
    assert imp.detect_game(inner) == games.GAME
    assert {e.stem for e in imp.scan(inner, games.GAME)} == {"MarinePortrait", "Barracks", "Agria_Rock", "Explosion"}


def test_a_model_on_its_own(tmp_path):
    folder = tmp_path / "downloads"
    folder.mkdir()
    (folder / "Thing.m3").write_bytes(S.model_m3(textures={"diff": "Assets\\Textures\\Thing_Diffuse.dds"}))
    (folder / "Thing_Diffuse.dds").write_bytes(S.rgba_dds(S.diffuse()))
    m = open_model(folder / "Thing.m3")
    assert m.materials[0].albedo == "Thing_Diffuse.dds" + materials.TEAM
    assert m.textures[m.materials[0].albedo].decode().shape == (4, 4, 4)
    storemod.forget()


def test_every_texture_listed(install):
    imp = Sc2Importer()
    listed = dict(imp.list_textures(install))
    assert set(listed) == {"Assets/Textures/Marine_Diffuse.dds", "Assets/Textures/Marine_Normal.dds",
                           "Assets/Textures/Marine_Specular.tga", "Assets/Textures/Visor.dds"}
    assert listed["Assets/Textures/Visor.dds"].startswith(S.VOID), "the newest mod's copy"
    t = imp.open_texture(install, listed["Assets/Textures/Visor.dds"])
    assert tuple(t.decode()[0, 0, :3]) == (255, 0, 0) and t.raw()[:4] == b"DDS "


def test_collected_copy_opens_without_the_game(install, tmp_path):
    imp = Sc2Importer()
    entry = _entries(install, imp)["Marine"]
    files = imp.related_files(entry.path)
    names = {f.save_as: f for f in files}
    assert f"SC2Data/{MARINE}" in names
    assert f"SC2Data/{S.VOID}/{S.ASSETS}/Units/Terran/Marine/Marine_Walk.m3a" in names
    assert f"SC2Data/{S.LIB}/{S.ASSETS}/Textures/Marine_Diffuse.dds" in names
    assert f"SC2Data/{S.VOID}/{S.ASSETS}/Textures/Visor.dds" in names
    assert not any("Other.m3a" in n for n in names)
    side = names[f"SC2Data/{MARINE}{storemod.NAME_SUFFIX}"]
    assert json.loads(side.extract())["name"] == "Space Marine"
    copy = tmp_path / "copy" / "StarCraft II"
    for f in files:
        dest = copy / f.save_as
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(f.extract() if f.extract else Path(f.path).read_bytes())
    storemod.forget()
    shutil.rmtree(install)
    assert imp.detect_game(copy) == games.GAME
    entries = _entries(copy, imp)
    assert set(entries) == {"Marine"}
    m = open_model(entries["Marine"].path)
    assert [a.name for a in m.animations.list()] == ["Stand", "Walk"]
    assert tuple(m.textures[m.materials[1].albedo].decode()[0, 0, :3]) == (255, 0, 0)
    assert imp.names(copy, games.GAME, list(entries.values())) == {f"SC2Data/{MARINE}": "Space Marine"}


def test_mndx_backwards_label_trie_install(tmp_path):
    """The same game with its MAR dictionaries keeping longer labels in a second (backwards) trie."""
    root = tmp_path / "sc2"
    S.install(root, mode="next")
    try:
        assert "Marine" in _entries(root)
    finally:
        storemod.forget()


def test_a_profile_in_the_settings_folder_tunes_the_game(home, install):  # noqa: F811
    from darkstl.importers import profiles

    folder = home / "profiles"
    folder.mkdir(parents=True)
    data = json.loads((Path(profiles.SHIPPED) / "starcraft2.json").read_text("utf-8"))
    data["sc2"] = {"unit": 0.5, "team_colour": [0, 0, 255]}
    data["textures"] = {"normal_green": "directx"}
    (folder / "starcraft2.json").write_text(json.dumps(data))
    profiles.forget()
    try:
        p = games.profile()
        assert p.unit == 0.5 and p.team_colour == (0, 0, 255) and p.normal_green == "directx"
        m = open_model(_entries(install)["Marine"].path)
        assert m.materials[0].normal_green == "directx"
        mesh = m.build(MeshOptions())
        assert (mesh.vertices.max(0) - mesh.vertices.min(0))[0] == pytest.approx(1.0)
        top = m.textures[m.materials[0].albedo].decode()[0, 0]
        assert top[2] > 100 and top[0] == 0
    finally:
        (folder / "starcraft2.json").unlink()
        profiles.forget()
    assert games.profile().unit == 1.0


def test_a_storage_that_doesnt_read_says_why(install):
    data = install / "SC2Data" / "data" / "data.000"
    data.write_bytes(b"\0" * data.stat().st_size)
    imp = Sc2Importer()
    assert imp.scan(install, games.GAME) == []
    notes = imp.folder_notes(install, [])
    assert notes and "storage couldn't be read" in notes[0]


# -- what a real install looks like, and folders that used to give no models without a word (0.57.2) ------------


def test_the_real_build_info_with_an_empty_product(tmp_path):
    """Battle.net's .build.info for StarCraft II leaves Product empty: the install was taken for another game."""
    root = tmp_path / "StarCraft II"
    S.install(root, build_info=S.REAL_BUILD_INFO)
    try:
        rows = casc.read_build_info(root / ".build.info")
        assert len(rows) == 1 and rows[0]["Product"] == "" and rows[0]["CDN Path"] == "tpr/sc2"
        assert rows[0]["Version"] == "5.0.17.98745" and rows[0]["Active"] == "1"
        assert casc.row_product(rows[0]) == "mine"
        assert casc.active_build(rows)["Version"] == "5.0.17.98745"
        (root / "StarCraft II.exe").unlink()  # .build.info alone says it
        imp = Sc2Importer()
        assert imp.detect_game(root) == games.GAME
        entries = _entries(root, imp)
        assert "Marine" in entries and entries["Marine"].packed
        from darkstl import library

        assert library.detect_game(root) == games.GAME
        found, notes = library.scan_folder(root)
        assert {e.stem for e in found if e.importer == "sc2"} >= {"Marine", "Barracks"} and notes == []
    finally:
        storemod.forget()


def test_build_info_rows_named_and_unnamed(tmp_path):
    info = tmp_path / ".build.info"
    head = "Branch!STRING:0|Active!DEC:1|Build Key!HEX:16|CDN Path!STRING:0|Product!STRING:0"
    info.write_bytes(("﻿" + head + "\r\nus|0|aaaa|tpr/hero|\r\nus|1|bbbb||\r\n\r\n").encode("utf-8"))
    rows = casc.read_build_info(info)
    assert [casc.row_product(r) for r in rows] == ["other", "unknown"] and "Branch" in rows[0]
    assert casc.active_build(rows)["Build Key"] == "bbbb", "a row that names nothing, not another game's"
    imp = Sc2Importer()
    assert imp.detect_game(tmp_path) is None, "no StarCraft II files beside it"
    info.write_text(head + "\nus|1|aaaa|tpr/hero|\n")
    assert imp.detect_game(tmp_path) is None
    (tmp_path / "SC2Data").mkdir()
    assert imp.detect_game(tmp_path) == games.GAME, "the game's folder beside it wins"
    info.write_text("Branch!STRING:0|Build Key!HEX:16\nus|cccc\n")  # a short row: its cells are empty
    assert casc.active_build(casc.read_build_info(info))["Build Key"] == "cccc"


FILES = [(f"mods/{m}.sc2mod/base.sc2assets/Assets/{leaf}", bytes([i + 1]) * 16, 100 + i)
         for i, (m, leaf) in enumerate([("core", "a.dds"), ("liberty", "a.dds"), ("liberty", "b.m3"),
                                        ("void", "b.m3"), ("void", "Units/x.m3")])]


@pytest.mark.parametrize("case", ["upper packages", "packages ending in a slash", "mixed-case full names",
                                  "full names missing", "no full names", "MAR infos numbered from 1"])
def test_mndx_root_variants_keep_every_file(case):
    kw = {"upper packages": {"package_text": str.upper},
          "packages ending in a slash": {"package_text": lambda p: p + "/"},
          "mixed-case full names": {"full_names": lambda ns: [n.replace("mods/", "Mods/") for n in ns]},
          "full names missing": {"full_names": lambda ns: ns[:2]},
          "no full names": {"full_names": lambda ns: []},
          "MAR infos numbered from 1": {"mar_base": 1}}[case]
    stats: dict = {}
    got = {f.name.lower(): (f.ckey, f.size) for f in mndx.read_root(S.mndx(FILES, **kw), stats)}
    assert got == {n.lower(): (c, s) for n, c, s in FILES}
    assert stats["packages"] == 3 and stats["entries"] == 5 and stats["matched"] + stats["joined"] == 5


def test_mar_after_a_marisa_header():
    data, numbers = S.mar(["mods", "mods/core.sc2mod"])
    names = mndx.read_mar(data[:4] + mndx.MARISA_HEADER + data[4:])
    assert all(names[i] == k for k, i in numbers.items())


def test_a_root_that_isnt_mndx_says_what_it_is(tmp_path):
    root = tmp_path / "StarCraft II"
    S.install(root, root_data=b"TVFS" + b"\0" * 60)
    try:
        imp = Sc2Importer()
        assert imp.scan(root, games.GAME) == []
        (note,) = imp.folder_notes(root, [])
        assert note.startswith("StarCraft II: The game's storage couldn't be read") and "TVFS" in note
        assert "5.0.14.93272" in note and "index entries" in note, "the steps that worked are named too"
    finally:
        storemod.forget()


def test_a_storage_without_models_names_what_it_read(tmp_path, caplog):
    root = tmp_path / "StarCraft II"
    S.casc_install(root, {"mods/core.sc2mod/base.sc2data/GameData/UnitData.xml": b"<Catalog/>",
                          "mods/core.sc2mod/base.sc2assets/Assets/Textures/a.dds": b"DDS "})
    try:
        imp = Sc2Importer()
        with caplog.at_level("INFO", "darkstl.importers.sc2"):
            assert imp.scan(root, games.GAME) == []
        (note,) = imp.folder_notes(root, [])
        assert "none of its 2 file names is a .m3 model" in note
        assert "mods/core.sc2mod/base.sc2assets/Assets/Textures/a.dds" in note, "sample names"
        assert "root file" in note and "'MNDX' version 2.2" in note and "2 files by full name" in note
        assert any("StarCraft II files in" in r.message and r.levelname == "WARNING" for r in caplog.records)
    finally:
        storemod.forget()


def test_an_install_without_index_files_says_so(install):
    for p in (install / "SC2Data" / "data").glob("*.idx"):
        p.unlink()
    imp = Sc2Importer()
    assert imp.scan(install, games.GAME) == []
    (note,) = imp.folder_notes(install, [])
    assert "holds no .idx index files" in note and "data.000" in note
    from darkstl import library

    _found, notes = library.scan_folder(install)
    assert notes == [note], "the StarCraft II note, not the general one"


def test_a_folder_inside_the_storage_points_to_the_game_folder(install):
    imp = Sc2Importer()
    inner = install / "SC2Data" / "data"
    assert imp.detect_game(inner) is None and imp.scan(inner, games.GAME) == []
    (note,) = imp.folder_notes(inner, [])
    assert "part of the game's storage" in note and str(install) in note


def test_the_root_list_cache_keeps_no_empty_list(tmp_path):
    root = tmp_path / "StarCraft II"
    S.install(root)
    cache = tmp_path / "cache"
    try:
        store = storemod.open_store(root / "SC2Data", cache, fresh=True)
        assert store.model_count and list(cache.glob("root-*.pickle"))
        again = storemod.open_store(root / "SC2Data", cache, fresh=True)
        assert again.model_count == store.model_count and any("from the cache" in t for t in again.trail)
    finally:
        storemod.forget()


def _write(root: Path, files: dict[str, bytes]) -> None:
    for name, data in files.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)


def _assets_only(root: Path) -> None:
    """An extraction of the assets alone, without the mods' folders: what liberty and void hold, void's over."""
    files = {}
    for mod in (S.LIB, S.VOID):
        for name, data in S.game_files().items():
            if name.startswith(f"{mod}/{S.ASSETS}/"):
                files[name[len(f"{mod}/base.sc2assets/"):]] = data
    _write(root, files)


def test_a_folder_of_assets_without_the_mod_folders(tmp_path):
    root = tmp_path / "CascView export"
    _assets_only(root)
    imp = Sc2Importer()
    try:
        assert imp.detect_game(root) == games.GAME
        from darkstl import library

        found, notes = library.scan_folder(root)
        entries = {e.stem: e for e in found if e.importer == "sc2"}
        assert set(entries) == {"Marine", "MarinePortrait", "Barracks", "Agria_Rock", "Explosion"} and notes == []
        marine = entries["Marine"]
        assert marine.path == root / "Assets/Units/Terran/Marine/Marine.m3" and not marine.packed
        assert (marine.category, marine.group) == ("Characters", "Terran")
        m = open_model(marine.path)
        assert not m.missing_textures and m.materials[0].albedo.endswith(materials.TEAM)
        assert [a.name for a in m.animations.list()] == ["Stand", "Walk"]
        state = imp.scan_state(root)
        storemod.forget()
        imp.restore_state(root, state)  # a later start: the folder isn't scanned again
        m = open_model(marine.path)
        assert not m.missing_textures, "textures from all of the folder, not only the model's"
    finally:
        storemod.forget()


def test_the_assets_folder_itself(tmp_path):
    _assets_only(tmp_path / "x")
    root = tmp_path / "x" / "Assets"
    try:
        entries = _entries(root)
        assert "Marine" in entries
        m = open_model(entries["Marine"].path)
        assert not m.missing_textures
    finally:
        storemod.forget()


def test_an_extraction_one_folder_down_and_its_mods_folder(tmp_path):
    outer = tmp_path / "Exports"
    S.loose(outer / "StarCraft II")
    imp = Sc2Importer()
    try:
        assert imp.detect_game(outer) == games.GAME
        entries = _entries(outer, imp)
        assert entries["Marine"].path == outer / "StarCraft II" / MARINE
        mods = outer / "StarCraft II" / "mods"
        assert imp.detect_game(mods) == games.GAME
        assert "Marine" in _entries(mods, imp)
    finally:
        storemod.forget()


def test_a_folder_with_files_but_no_models_says_so(tmp_path):
    root = tmp_path / "x"
    _write(root, {f"{S.LIB}/{S.ASSETS}/Textures/a.dds": b"DDS "})
    imp = Sc2Importer()
    assert imp.scan(root, games.GAME) == []
    (note,) = imp.folder_notes(root, [])
    assert "None of the 1 files below x is a .m3 model" in note
    storemod.forget()


def test_a_folder_of_textures_inside_an_extraction(extracted):
    inner = extracted / S.LIB / S.ASSETS / "Textures"
    imp = Sc2Importer()
    assert imp.detect_game(inner) == games.GAME and imp.scan(inner, games.GAME) == []
    (note,) = imp.folder_notes(inner, [])
    assert "none of the game's models" in note and str(extracted) in note


# -- a root file that doesn't read is kept for the Dark STL team (0.58.1) ---------------------------------------


@pytest.fixture
def reports(tmp_path):
    folder = tmp_path / "cache"
    storemod.set_report_folder(folder)
    yield folder
    storemod.set_report_folder(None)


def _broken_root() -> bytes:
    root = bytearray(S.mndx(FILES5))
    off, _size = _mar_info(root, 1)
    root[off + 4:off + 12] = struct.pack("<Q", 0xFFFFFFFF)
    return bytes(root)


def test_a_root_that_doesnt_read_is_kept_for_the_team(tmp_path, reports):
    root = tmp_path / "StarCraft II"
    bad = _broken_root()
    S.install(root, root_data=bad)
    try:
        imp = Sc2Importer()
        assert imp.scan(root, games.GAME) == []
        build_key = storemod.open_store(root / "SC2Data").storage.build_key
        saved = reports / f"sc2-root-{build_key[:8]}.bin"
        assert saved.read_bytes() == bad and [p.name for p in reports.iterdir()] == [saved.name]
        (note,) = imp.folder_notes(root, [])
        assert "MAR 1 (names in packages" in note and "offset 4: trie 1 louds bit vector units at byte 0x4" in note
        assert f"saved as {saved}: please send that file to the Dark STL team" in note
        saved.write_bytes(b"kept from the first time")
        assert imp.scan(root, games.GAME) == []
        assert saved.read_bytes() == b"kept from the first time", "written once per build"
        (note,) = imp.folder_notes(root, [])
        assert str(saved) in note, "still named"
    finally:
        storemod.forget()


def test_nothing_is_kept_without_the_apps_folder(tmp_path):
    root = tmp_path / "StarCraft II"
    S.install(root, root_data=_broken_root())
    try:
        imp = Sc2Importer()
        assert imp.scan(root, games.GAME) == []
        (note,) = imp.folder_notes(root, [])
        assert "storage couldn't be read" in note and "saved as" not in note
        assert not list(tmp_path.rglob("sc2-root-*"))
    finally:
        storemod.forget()


def test_the_app_keeps_root_files_beside_its_log(home):  # noqa: F811
    from test_app import make_service

    try:
        make_service(home)
        assert storemod.keep_root("7A5F5CC89BDEA88C", b"MNDX") == home / "cache" / "sc2-root-7a5f5cc8.bin"
        assert (home / "cache" / "sc2-root-7a5f5cc8.bin").read_bytes() == b"MNDX"
    finally:
        storemod.set_report_folder(None)
