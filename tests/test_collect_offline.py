"""A collected game works without the game: for each kind of game, collect everything, take the game's folder
away (as if it were uninstalled), and open every model, texture, pose and configuration again from the copy
alone. What each shows must be what it showed from the game. Each game is collected three ways: as copies of
its files, imported as model packages (configurable models too, Borderlands 2 skins mixed for each part
included), and as packages with the original files kept beside them, from which, the game gone, every package
is written again (as after an update improved the importer)."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import synth_ue3
from test_animation import make_char_dir
from test_app import home, wait  # noqa: F401 - fixture
from test_pipeline import weapon_dir  # noqa: F401 - fixture
from test_reengine import re2_pak_dir, re4_dir  # noqa: F401 - fixtures

from darkstl.app.config import Config
from darkstl.app.service import Service
from darkstl.importers import set_cache_folder
from darkstl.importers.borderlands import files as bl_files
from darkstl.importers.borderlands.ue4 import vfs


def _service(home, cache: str = "cache") -> Service:  # noqa: F811
    return Service(Config.load(), home / cache)


def _model(s: Service, item: dict, choices: dict | None = None) -> dict:
    args = {"id": item["id"]}
    if choices is not None:
        args["choices"] = choices
    m = s.call("model_open", args)
    textures = {}
    for t in m["textures"]:
        png = s.call("texture", {"sid": m["sid"], "key": t["key"], "max": "64"})
        textures[t["key"]] = hashlib.sha1(png).hexdigest()
    anims = []
    if m["animated"]:
        anims = sorted(a["name"] for a in s.call("model_animations", {"sid": m["sid"]})["animations"])
    return {"name": m["name"], "variant": m["variant"], "variants": m["variants"],
            "parts": [(p["name"], p["triangles"]) for p in m["parts"]],
            "materials": [(x["name"], x["albedo"], x["normal"], x["height"]) for x in m["materials"]],
            "textures": textures, "triangles": m["stats"]["triangles"], "size": m["stats"]["size_mm"],
            "animations": anims}


def _everything(s: Service, game: str) -> dict:
    """What every model of ``game`` shows, each configurable one with each option of each slot chosen."""
    out: dict = {}
    items = s.call("models_query", {"game": game, "limit": 100000})["items"]
    for item in items:
        key = (item["category"], item["label"], bool(item.get("configurable")))
        shown = [_model(s, item)]
        if item.get("configurable"):
            config = s.call("model_open", {"id": item["id"]})["configuration"]
            for slot in config["slots"]:
                for option in slot["options"]:
                    shown.append(_model(s, item, {slot["id"]: option["id"]}))
        out.setdefault(key, []).append(shown)
    return {k: sorted(v, key=repr) for k, v in out.items()}


def collect_and_uninstall(home, game_dir: Path, game: str | None = None,  # noqa: F811
                          packages: bool = False, dds: bool = True) -> tuple[dict, dict, dict]:
    """(what the game showed, what its collected copy shows once the game is gone, the plan's summary).
    ``dds``: the game keeps its textures as DDS files, as packages then do."""
    s = _service(home)
    args = {"path": str(game_dir)}
    if game:
        args["game"] = game
    game = wait(s, s.call("folder_add", args)["job"])["game"]
    before = _everything(s, game)
    assert before, "the game lists models"
    originals = packages == "originals"
    packages = bool(packages)
    plan = wait(s, s.call("collect_plan", {"game": game, "job": 1, "packages": packages,
                                           "keep_originals": originals})["job"])
    done = wait(s, s.call("collect_run", {"game": game, "packages": packages, "keep_originals": originals})["job"])
    if originals:
        assert plan["originals"]["files"] > 0 and done["originals"]["copied"] == plan["originals"]["to_copy"]
        kept = Path(done["originals"]["folder"])
        assert kept.is_dir() and kept.name.endswith(" originals")
    if packages:
        assert not done["failed"], done["failed"]
        assert done["written"] + done["configurable"] > 0
        kept = [f for f in Path(plan["folder"]).glob("assets/textures/**/*") if f.is_file()]
        assert kept and (all(f.suffix == ".dds" for f in kept) or not dds), "textures are kept as the game keeps them"
    s.call("folder_remove", {"path": str(game_dir)})
    gone = game_dir.with_name(game_dir.name + " (uninstalled)")
    bl_files._INDEXES.clear()
    vfs.forget(game_dir)  # lets go of the files it holds open (Windows won't move them)
    shutil.move(str(game_dir), str(gone))
    try:
        again = _service(home, "cache2")  # a fresh start, with nothing kept from the game
        wait(again, again.load_folders().id)
        if originals:
            rebuild_from_originals(home, again, game, Path(plan["folder"]), kept)
            again = _service(home, "cache3")
            wait(again, again.load_folders().id)
        after = _everything(again, game)
        if packages:  # every model opens from its package, configurable ones too (but any whose paint couldn't
            # be kept, which are copied as game files)
            items = again.call("models_query", {"game": game, "limit": 100000})["items"]
            plain = [i for i in items if not i.get("configurable")]
            copied = bool(done.get("collected"))
            assert plain and all(i["importer"] == "package" for i in plain if not (copied and _is_part(i, items))), \
                [(i["label"], i["importer"]) for i in plain if i["importer"] != "package"]
            configurable = [i for i in items if i.get("configurable")]
            if not copied:
                assert done["configurable_packed"] == done["configurable"]
                assert all(i["importer"] == "package" for i in configurable)
    finally:
        shutil.move(str(gone), str(game_dir))
    return before, after, plan


def _packages_written(folder: Path) -> dict:
    return {p.relative_to(folder).as_posix(): json.loads(p.read_text())["written"] + str(p.stat().st_mtime_ns)
            for p in folder.rglob("package.json")}


def rebuild_from_originals(home, s: Service, game: str, packages: Path, kept: Path) -> None:  # noqa: F811
    """With the game gone: the original files kept aren't listed as models, and every package is written again
    from them, in its own place (none new, none left out)."""
    info = s.call("originals_info", {"game": game})
    assert info["kept"] and info["bytes"] > 0 and info["models"] > 0, info
    games = {g["name"]: g for g in s.call("overview")["games"]}
    assert games[game]["originals"]["bytes"] == info["bytes"]
    assert not any(str(kept) in f["path"] for f in games[game]["folders"]), "the original files aren't listed"
    items = s.call("models_query", {"game": game, "limit": 100000})["items"]
    assert not any(str(kept) in (i.get("file") or "") for i in items)
    old = _packages_written(packages)
    done = wait(s, s.call("originals_rebuild", {"game": game})["job"])
    assert not done["failed"] and not done.get("not_packed"), done
    new = _packages_written(packages)
    assert set(new) == set(old), (sorted(set(new) ^ set(old)))
    assert all(new[k] != old[k] for k in old), "every package is written again"


def test_originals_deleted(home, weapon_dir):  # noqa: F811
    """Deleting a game's kept original files frees their space; the packages stay and still open."""
    s = _service(home)
    game = wait(s, s.call("folder_add", {"path": str(weapon_dir)})["job"])["game"]
    done = wait(s, s.call("collect_run", {"game": game, "packages": True, "keep_originals": True})["job"])
    folder = Path(done["originals"]["folder"])
    info = s.call("originals_info", {"game": game})
    assert info["kept"] and info["bytes"] == done["originals"]["total_bytes"] > 0
    again = wait(s, s.call("collect_run", {"game": game, "packages": True, "keep_originals": True})["job"])
    assert again["originals"]["copied"] == 0, "kept already"
    gone = s.call("originals_delete", {"game": game})
    assert gone["bytes"] == info["bytes"] and not folder.exists()
    assert not s.call("originals_info", {"game": game})["kept"]
    assert "originals" not in {g["name"]: g for g in s.call("overview")["games"]}[game]
    with pytest.raises(Exception, match="No original files"):
        s.call("originals_rebuild", {"game": game})


def _is_part(item: dict, items: list[dict]) -> bool:
    """A part file of a configurable model, copied as a game file with it."""
    return any(i.get("configurable") for i in items) and item["importer"] != "package"


def assert_same(before: dict, after: dict) -> None:
    for key, shown in before.items():
        assert key in after, f"{key} isn't listed in the collected copy"
        assert after[key] == shown, f"{key} differs in the collected copy: {after[key]} vs {shown}"


@pytest.fixture(params=[False, True, "originals"], ids=["files", "packages", "originals"])
def packages(request):
    return request.param


@pytest.fixture(autouse=True)
def _importer_cache(tmp_path):
    set_cache_folder(tmp_path / "importer-cache")
    yield
    set_cache_folder(None)


def test_fromsoftware(home, packages, weapon_dir, tmp_path):  # noqa: F811
    make_char_dir(weapon_dir)
    before, after, _plan = collect_and_uninstall(home, weapon_dir, packages=packages)
    assert any(shown[0][0]["animations"] for shown in before.values()), "an animated model is in the test"
    assert_same(before, after)


def _bl2_game(tmp_path) -> Path:
    import test_borderlands as T

    root = tmp_path / "Borderlands 2"
    cooked = root / "WillowGame" / "CookedPCConsole"
    cooked.mkdir(parents=True)
    (root / "Binaries" / "Win32").mkdir(parents=True)
    (root / "Binaries" / "Win32" / "Borderlands2.exe").write_bytes(b"MZ")
    # the core package compressed as a whole, as the game's are
    (cooked / "Startup.upk").write_bytes(synth_ue3.fully_compressed(T.startup_package(None)))
    (cooked / "GD_Weap_Pistol.upk").write_bytes(T.parts_package())
    (cooked / "WeaponTextures.tfc").write_bytes(b"\0" * 64 + synth_ue3.bc1_solid(16, 16, T.FLAT_NORMAL))
    (cooked / "Unused.tfc").write_bytes(b"\0" * 4096)
    # a skin whose material is in another package, and one whose colour is mixed from masks
    (cooked / "GD_Weap_Skins.upk").write_bytes(T.skins_package())
    (cooked / "GunSkins.upk").write_bytes(T.gun_skins_package())
    (cooked / "GD_Weap_Paint.upk").write_bytes(T.paint_skins_package())
    # a gun of parts of its own
    (cooked / "Weap_AssaultRifle.upk").write_bytes(T.ar_parts_package())
    (cooked / "GD_Weap_AssaultRifle.upk").write_bytes(T.ar_part_definitions())
    bl_files._INDEXES.clear()
    return root


def test_borderlands_2_guns_parts_and_skins(home, packages, tmp_path):  # noqa: F811
    root = _bl2_game(tmp_path)
    before, after, plan = collect_and_uninstall(home, root, bl_files.GAME_BL2, packages=packages)
    gun = before[("Weapons", "Pistol (any parts)", True)][0]
    assert len(gun) > 3 and any(":colour" in (m[1] or "") for o in gun for m in o["materials"]), \
        "a painted skin is in the test"
    assert_same(before, after)
    if packages:  # the skins mixed for each part are packages too: how each mixes, and what from on each part
        folder = Path(plan["folder"])
        assert not folder.with_name(bl_files.GAME_BL2).exists(), "nothing was copied as game files"
        kept = [json.loads(p.read_text()) for p in folder.rglob("*.json") if p.name != "package.json"]
        assert any(k.get("paint", {}).get("kind") == "borderlands-gun-paint" for k in kept)
        assert any(k.get("paint_uvs") for k in kept)
        return
    folder = Path(plan["folder"])
    assert (folder / "WillowGame" / "CookedPCConsole" / "WeaponTextures.tfc").is_file()
    assert not (folder / "WillowGame" / "CookedPCConsole" / "Unused.tfc").exists(), "only the caches read"
    assert (folder / "collected.darkstl-configs.json").is_file() and plan["configurations"] >= 2


def test_cyberpunk_from_archives(home, packages, tmp_path):  # noqa: F811
    from test_redengine_weapons import archive_game, weapon_files

    root = archive_game(tmp_path / "Cyberpunk 2077", weapon_files())
    before, after, plan = collect_and_uninstall(home, root, packages=packages)
    assert any(k[2] for k in before), "a configurable weapon is in the test"
    assert_same(before, after)
    if not packages:
        assert not list(Path(plan["folder"]).rglob("*.archive")), "pieces of archives are kept as loose files"


def test_resident_evil_from_paks(home, packages, re2_pak_dir):  # noqa: F811
    before, after, _plan = collect_and_uninstall(home, re2_pak_dir, packages=packages)
    assert_same(before, after)


def test_resident_evil_unpacked(home, packages, re4_dir):  # noqa: F811
    before, after, _plan = collect_and_uninstall(home, re4_dir, packages=packages)
    assert_same(before, after)


def test_wonderlands_from_paks(home, packages, tmp_path):  # noqa: F811
    from test_borderlands4 import _game

    root = _game(tmp_path, 426, 11, compress=True, exe="Wonderlands.exe")
    before, after, plan = collect_and_uninstall(home, root, packages=packages)
    assert_same(before, after)
    if not packages:
        assert not list(Path(plan["folder"]).rglob("*.pak")), "pieces of paks are kept as loose files"


def test_borderlands_4_from_zen_containers(home, packages, tmp_path):  # noqa: F811
    from test_borderlands_ue5 import _bl4

    root = _bl4(tmp_path)
    before, after, _plan = collect_and_uninstall(home, root, packages=packages)
    assert_same(before, after)


def test_returnal_from_paks(home, packages, tmp_path):  # noqa: F811
    from test_returnal import _game

    root = _game(tmp_path)
    before, after, _plan = collect_and_uninstall(home, root, packages=packages)
    assert_same(before, after)


def test_returnal_unversioned_keeps_its_mappings_and_engine(home, packages, tmp_path):  # noqa: F811
    import synth_ue4 as S
    from test_returnal import _mappings, _unversioned_files

    from darkstl.importers.borderlands.ue4 import unversioned

    root = tmp_path / "Returnal"
    paks = root / "Returnal" / "Content" / "Paks"
    paks.mkdir(parents=True)
    win64 = root / "Returnal" / "Binaries" / "Win64"
    win64.mkdir(parents=True)
    (win64 / "Returnal-Win64-Shipping.exe").write_bytes(b"MZ" + "++UE4+Release-4.26".encode("utf-16-le"))
    (paks / "pakchunk0-WindowsNoEditor.pak").write_bytes(S.build_pak(_unversioned_files(), compress=True))
    (paks / "Mappings.usmap").write_bytes(_mappings())
    vfs.forget(root)
    unversioned.forget_mappings()
    before, after, _plan = collect_and_uninstall(home, root, packages=packages)
    assert before and any(m["materials"][0][1] for shown in before.values() for v in shown for m in v)
    assert_same(before, after)


# -- every texture of a game ---------------------------------------------------


def _texture_key(name: str) -> str:
    return name.lower().replace("\\", "/")


def keep_every_texture_and_uninstall(home, game_dir: Path, game: str | None = None,  # noqa: F811
                                     dds: bool = True) -> dict:
    """Import a game as packages with every texture it holds, take the game away, and check that each texture
    its folders listed is in the asset store, still compressed, and shows as it did from the game."""
    s = _service(home)
    args = {"path": str(game_dir)}
    if game:
        args["game"] = game
    game = wait(s, s.call("folder_add", args)["job"])["game"]
    plan = wait(s, s.call("collect_plan", {"game": game, "job": 1, "packages": True, "all_textures": True})["job"])
    t = plan["textures"]
    assert t["listed"] > 0 and t["to_store"] == t["listed"] and not t["present"], t
    assert t["sampled"] > 0 and t["bytes"] > 0
    listed = s.call("textures_search", {"game": game, "limit": 500})["items"]
    assert len(listed) == t["listed"] and not any(x["stored"] for x in listed)
    shown = {_texture_key(x["name"]): hashlib.sha1(s.call("texture_preview", {"game": game, "ref": x["ref"],
                                                                             "max": "64"})).hexdigest()
             for x in listed}
    done = wait(s, s.call("collect_run", {"game": game, "packages": True, "all_textures": True})["job"])
    kept = done["textures"]
    assert not kept["failed"] and kept["listed"] == t["listed"], kept
    assert kept["stored"] + kept["present"] == t["listed"]
    store = Path(plan["folder"]) / "assets" / "textures"
    files = [f for f in store.rglob("*") if f.is_file()]
    assert files and (all(f.suffix == ".dds" for f in files) or not dds), "kept as the game keeps them"
    from darkstl.package import texture_base

    bases = {texture_base(x["name"]) for x in listed}
    size = sum(f.stat().st_size for f in files
               if f.relative_to(store.parent.parent).as_posix().lower().rsplit(".", 1)[0] in bases)
    assert 0.5 <= t["bytes"] / size <= 2, "the estimate is about right"
    again = wait(s, s.call("collect_plan", {"game": game, "job": 1, "packages": True, "all_textures": True})["job"])
    assert again["textures"]["to_store"] == 0 and again["textures"]["present"] == t["listed"], (kept, again["textures"], sorted(str(f.relative_to(store)) for f in files))

    s.call("folder_remove", {"path": str(game_dir)})
    gone = game_dir.with_name(game_dir.name + " (uninstalled)")
    bl_files._INDEXES.clear()
    vfs.forget(game_dir)
    shutil.move(str(game_dir), str(gone))
    try:
        fresh = _service(home, "cache2")
        wait(fresh, fresh.load_folders().id)
        stored = fresh.call("textures_search", {"game": game, "limit": 500})["items"]
        assert all(x["stored"] for x in stored)
        found = {_texture_key(x["name"]): x for x in stored}
        for key, picture in shown.items():
            hit = found.get(key) or next((x for k, x in found.items() if key.endswith("/" + k) or k.endswith(key)),
                                         None)
            assert hit is not None, f"{key} isn't in the asset store"
            png = fresh.call("texture_preview", {"game": game, "ref": hit["ref"], "max": "64"})
            assert hashlib.sha1(png).hexdigest() == picture, f"{key} shows differently from the asset store"
    finally:
        shutil.move(str(gone), str(game_dir))
    return t


def test_every_texture_of_a_fromsoftware_game(home, weapon_dir):  # noqa: F811
    import synth

    from darkstl.importers.fromsoft.formats import dcx

    img = np.zeros((8, 8, 4), np.uint8)
    img[..., 1] = 150
    other = weapon_dir / "map" / "m30"
    other.mkdir(parents=True)
    (other / "m30_unused.tpf.dcx").write_bytes(dcx.compress_dflt(synth.build_tpf([("m30_moss_a", synth.rgba_dds(img))])))
    t = keep_every_texture_and_uninstall(home, weapon_dir)
    assert t["listed"] == 3  # the weapon's two, and one no model uses


def test_every_texture_of_borderlands_2(home, tmp_path):  # noqa: F811
    keep_every_texture_and_uninstall(home, _bl2_game(tmp_path), bl_files.GAME_BL2)


def test_every_texture_of_cyberpunk(home, tmp_path):  # noqa: F811
    from test_redengine_weapons import archive_game, weapon_files

    keep_every_texture_and_uninstall(home, archive_game(tmp_path / "Cyberpunk 2077", weapon_files()))


def test_every_texture_of_resident_evil(home, re2_pak_dir, re4_dir):  # noqa: F811
    keep_every_texture_and_uninstall(home, re4_dir)


def test_every_texture_of_unreal_games(home, tmp_path):  # noqa: F811
    from test_borderlands4 import _game as wonderlands
    from test_borderlands_ue5 import _bl4
    from test_returnal import _game as returnal

    for root in (wonderlands(tmp_path, 426, 11, compress=True, exe="Wonderlands.exe"), _bl4(tmp_path / "bl4"),
                 returnal(tmp_path / "returnal")):
        keep_every_texture_and_uninstall(home, root)


def test_returnal_animations(home, packages, tmp_path):  # noqa: F811
    """A Returnal character's animations (its Skeleton and AnimSequence assets) come along, as files or packages."""
    from test_unreal_animation import _game as animated

    root = animated(tmp_path)
    before, after, _plan = collect_and_uninstall(home, root, packages=packages)
    assert any("A_Selene_Wave" in shown[0][0]["animations"] for shown in before.values())
    assert_same(before, after)


def test_borderlands_2_animations(home, packages, tmp_path):  # noqa: F811
    """A Borderlands 2 character's AnimSets come along (the packages they're read from), as files or packages."""
    from test_borderlands_animation import make_game

    root = make_game(tmp_path)
    before, after, _plan = collect_and_uninstall(home, root, bl_files.GAME_BL2, packages=packages)
    assert any("AnimSet_Siren: Wave" in shown[0][0]["animations"] for shown in before.values())
    assert_same(before, after)


def test_doom_eternal_from_containers(home, packages, tmp_path):  # noqa: F811
    """DOOM Eternal's models (read from .resources containers and .streamdb pieces), their textures and an imp's
    animation come along, as decompressed copies or as packages."""
    import synth_idtech

    root = tmp_path / "DOOMEternal"
    synth_idtech.eternal_install(root)
    before, after, _plan = collect_and_uninstall(home, root, packages=packages)
    assert any("turn" in shown[0][0]["animations"] for shown in before.values()), "the imp can be posed"
    assert_same(before, after)


def test_doom_the_dark_ages_from_containers(home, packages, tmp_path):  # noqa: F811
    """DOOM: The Dark Ages's models, textures and animations (one of them streamed) come along, as decompressed copies
    or as packages."""
    import synth_idtech

    root = tmp_path / "DOOMTheDarkAges"
    synth_idtech.darkages_install(root)
    before, after, _plan = collect_and_uninstall(home, root, packages=packages)
    assert any("swing" in shown[0][0]["animations"] for shown in before.values()), "the streamed animation"
    assert_same(before, after)


def test_every_texture_of_doom_eternal(home, tmp_path):  # noqa: F811
    import synth_idtech

    root = tmp_path / "DOOMEternal"
    synth_idtech.eternal_install(root)
    t = keep_every_texture_and_uninstall(home, root)
    assert t["listed"] == 3


def test_starcraft2_from_its_storage(home, packages, tmp_path):  # noqa: F811
    """StarCraft II's models (read from its CASC storage), their textures, the .m3a animations that pose them and
    their in-game names come along, as copies of the files or as packages. The albedo (team colour mixed in) and
    normal maps (turned from DXT5nm) are kept as pictures, so not every texture is a DDS file."""
    import synth_sc2

    from darkstl.importers.sc2 import store as sc2store

    root = tmp_path / "StarCraft II"
    synth_sc2.install(root)
    try:
        before, after, _plan = collect_and_uninstall(home, root, packages=packages, dds=False)
    finally:
        sc2store.forget()
    assert any("Walk" in shown[0][0]["animations"] for shown in before.values()), "the .m3a's sequence"
    assert_same(before, after)
    again = _service(home, "cache3")  # the game is no longer in the library: its copy names the marine
    wait(again, again.load_folders().id)
    items = again.call("models_query", {"game": "StarCraft II", "limit": 1000})["items"]
    assert "Space Marine" in {i.get("game_name") for i in items}, [(i["label"], i.get("game_name")) for i in items]


def test_every_texture_of_starcraft2(home, tmp_path):  # noqa: F811
    import synth_sc2

    from darkstl.importers.sc2 import store as sc2store

    root = tmp_path / "StarCraft II"
    synth_sc2.install(root)
    try:
        t = keep_every_texture_and_uninstall(home, root, dds=False)
    finally:
        sc2store.forget()
    assert t["listed"] == 4
