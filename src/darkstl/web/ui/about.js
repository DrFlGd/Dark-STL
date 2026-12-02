// About: what Dark STL does, the games and files it reads, what it's built on, and its diagnostics (what to send
// when something goes wrong: Copy diagnostics, the log, Save a problem report).
import { html, useState, useEffect } from "../lib/html.js";
import { api, info, toast, showError } from "./api.js";
import { saveReport } from "./fixes.js";
import { CommandBar } from "./layout.js";
import { AboutUpdate } from "./update.js";

const link = (href, text) => html`<a href=${href} target="_blank" rel="noopener noreferrer">${text}</a>`;

export function About() {
  const i = info();
  const games = (i.games || []).filter((g) => g !== "Other models");
  return html`<${CommandBar} id="about-head" title="About Dark STL" count=${html`<span class="page-count" id="about-version">${i.version || ""}</span>`} />
  <div class="pages"><div class="library-settings about-page">
    <section class="ls-section" id="about-version-section">
      <h2>Version ${i.version || ""}</h2>
      <${AboutUpdate} />
    </section>
    <section class="ls-section">
      <h2>What it does</h2>
      <p>Dark STL lists the models in your games (FromSoftware's, Cyberpunk 2077, the RE Engine games, Borderlands, Returnal, Grand Theft Auto III, Vice City, San Andreas, IV and V, DOOM Eternal, DOOM: The Dark Ages, StarCraft II, Fallout 3, New Vegas, Fallout 4 and Skyrim) by game and kind, lets you file, tag and search them, shows them with their textures, cleans them up, and raises their detail for printing in two steps:</p>
      <ol class="how-list">
        <li><b>Even out the vertices.</b> Game models put few vertices on large flat areas and many on small details. Dark STL spreads the number of vertices you choose evenly over the surface, so detail can go anywhere.</li>
        <li><b>Raise the texture detail.</b> The game paints fine relief (scratches, engravings, stitching, scales) into its normal maps. Dark STL turns that into height and moves each vertex by it.</li>
      </ol>
      <p>Then it exports STL for your slicer, or OBJ, PLY or GLB. To make a model watertight, cut it into pieces or paint it for a colour printer, it hands the model to ${link("https://github.com/DrFlGd/Model-Painter", "Model Workshop")} (Export › Export for Model Workshop).</p>
    </section>
    <section class="ls-section">
      <h2>Games and files</h2>
      <p>${games.length ? `Recognised by their folders: ${games.join(", ")}.` : ""} Models are read from .partsbnd, .chrbnd, .objbnd, .geombnd and .mapbnd files (also inside .dcx), loose .flver files, and models other tools export: glTF (.gltf, .glb) from Blender or FModel, FBX (.fbx) from Blender, Maya, Unreal and the modding tools, ActorX (.psk, .pskx) from UModel or FModel, with the textures their materials name, and .obj files.
        The FromSoftware games that pack them in archives (Dark Souls, Dark Souls II and III, Sekiro, Elden Ring) are unpacked by Dark STL itself, models only, into its own library.
        Cyberpunk 2077 models (.mesh with .xbm textures) are read straight from the game's .archive files, or from files exported with WolvenKit.
        Resident Evil models (RE Engine .mesh files with their .mdf2 materials and .tex textures) are read extracted or inside .pak archives with a file list.
        Borderlands, Borderlands 2 and The Pre-Sequel models are read straight from the game's .upk packages, with the large textures from its .tfc caches; their guns can be put together from their parts.
        Borderlands 3 and Tiny Tina's Wonderlands (Unreal 4) are read from their .pak files and Borderlands 4 (Unreal 5) from its .utoc and .ucas containers, and their guns too can be put together from the part meshes, sorted into slots by their names.
        Returnal (Unreal 4) is read from its .pak files the same way.
        Grand Theft Auto III, Vice City and San Andreas models (RenderWare .dff with .txd textures) are read straight from the games' .img archives or loose; the games' own lists sort them and name the vehicles, cars come in their colours, and characters are posed with the game's animations (.ifp).
        Grand Theft Auto V models (.ydr, .ydd, .yft with .ytd textures, in the original and the Enhanced layouts) are read straight from the game's .rpf archives, opened with the keys in your own GTA5.exe; vehicles come with their wheels, each character is an outfit of its components, and characters are posed with the game's clips (.ycd).
        Grand Theft Auto IV models (.wdr, .wdd, .wft with .wtd textures) are read the same way from the game's .img archives, opened with the key in your own GTAIV.exe, the episodes' models with them.
        DOOM Eternal (id Tech 7) and DOOM: The Dark Ages (id Tech 8) models, textures, skeletons and animations are read straight from the games' .resources containers and .streamdb files.
        StarCraft II models (.m3), their textures and animations (.m3a) are read straight from the game's CASC storage, or from a folder extracted with CascView; units, buildings, portraits and doodads are sorted by race and named as the game names them.
        Fallout 3, New Vegas, Fallout 4 and Skyrim models (.nif), their textures and material files are read straight from the game's archives (.bsa, .ba2) or loose files, posed with the game's animations (.kf, .hkx), and named as the game's plugins name them.
        Each game is read by its own importer, so more games can be added; generating and exporting work the same for all of them.</p>
      <p class="muted">Dark STL needs your own copies of the games. It contains no code or data from them.</p>
    </section>
    <${Diagnostics} />
    <section class="ls-section">
      <h2>Built on</h2>
      <ul class="ls-list credits">
        <li><span>The file formats as worked out by the FromSoftware modding community, in particular ${link("https://github.com/JKAnderson/SoulsFormats", "SoulsFormats")} by TKGP and ${link("https://github.com/Grimrukh/soulstruct", "Soulstruct")} by Grimrukh</span></li>
        <li><span>Unpacking the game archives as ${link("https://github.com/Atvaark/BinderTool", "BinderTool")} by Atvaark, UXM by TKGP and ${link("https://github.com/Nordgaren/UXM-Selective-Unpack", "UXM Selective Unpacker")} by Nordgaren do it; the archive keys and the bundled file lists come from ${link("https://github.com/vawser/Smithbox", "Smithbox")} (MIT)</span></li>
        <li><span>The REDengine formats as worked out by the ${link("https://github.com/WolvenKit/WolvenKit", "WolvenKit")} team (Cyberpunk 2077)</span></li>
        <li><span>The RE Engine formats as worked out by the Resident Evil modding community, in particular ${link("https://github.com/NSACloud/RE-Mesh-Editor", "RE Mesh Editor")} by NSACloud, ${link("https://github.com/eigeen/ree-pak-rs", "ree-pak")} by eigeen and ${link("https://github.com/Ekey/REE.PAK.Tool", "REE.PAK.Tool")} by Ekey, and for the animations ${link("https://github.com/kagenocookie/REE-Lib", "REE-Lib")} by shadowcookie and ${link("https://github.com/PredatorCZ/RevilLib", "RevilLib")} by PredatorCZ (Dark STL reads them with code of its own), and Ekey's file lists, which come with Dark STL to name the files in the games' .pak archives</span></li>
        <li><span>The Unreal Engine package and mesh formats as ${link("https://github.com/gildor2/UEViewer", "UE Viewer")} by Gildor (MIT) reads them, and how Borderlands 2 builds its guns from parts as the ${link("https://github.com/zuhuHix/BL2_ReBased", "BL2_ReBased")} project documents it; the Unreal 4 and 5 formats (paks, IoStore containers, zen packages, unversioned properties, .usmap mappings) as ${link("https://github.com/FabianFG/CUE4Parse", "CUE4Parse")} (Apache 2.0) reads them</span></li>
        <li><span>The RenderWare formats of the Grand Theft Auto games as the ${link("https://gtamods.com/wiki/Main_Page", "GTAMods wiki")} documents them and ${link("https://github.com/aap/librw", "librw")} by aap (MIT) reads them (Dark STL reads them with code of its own)</span></li>
        <li><span>The GTA V formats (RPF7 archives, the NG cipher, RSC7 resources, drawables, textures and clips) as ${link("https://github.com/dexyfex/CodeWalker", "CodeWalker")} by dexyfex (MIT) reads them, with its published hashes of the archive keys; the keys themselves are found in your copy of the game and are not part of Dark STL</span></li>
        <li><span>The GTA IV formats (IMG3 archives, RSC5 resources, drawables, fragments, textures) as ${link("https://github.com/ahmed605/SparkIV", "SparkIV")}'s RageLib by Aru documents them, with its published hash of the archive key (Dark STL reads them with code of its own)</span></li>
        <li><span>The id Tech 7 and 8 formats (DOOM Eternal's and The Dark Ages's .resources containers, StreamDB files, models, images, skeletons and animations) as ${link("https://github.com/jandk/valen", "Valen")} by jandk (MIT) reads them, and ${link("https://github.com/FlavorfulGecko5/EntityAtlan", "EntityAtlan")} by FlavorfulGecko5 (MIT); Dark STL reads them with code of its own</span></li>
        <li><span>The CASC storage and its MNDX root as ${link("https://github.com/ladislav-zezula/CascLib", "CascLib")} by Ladislav Zezula documents them, with the ${link("https://wowdev.wiki/CASC", "wowdev.wiki")} notes and the ${link("https://github.com/s-yata/marisa-trie", "marisa-trie")} layout by Susumu Yata; the M3 model format as the m3addon / ${link("https://github.com/Solstice245/m3studio", "m3studio")} structures description by Florian Köberle, NiNtoxicated, Talv, Solstice245 and others records it (Dark STL reads them with code of its own)</span></li>
        <li><span>The interface of ${link("https://github.com/DrFlGd/Model-Library", "Model Library")} (and SCAD Workshop): its skins, menus, inspector and 3D view</span></li>
        <li><span>${link("https://preactjs.com", "Preact")} (MIT) and ${link("https://github.com/developit/htm", "htm")} (Apache 2.0) for the pages, ${link("https://threejs.org", "three.js")} r186 (MIT) for the 3D view</span></li>
        <li><span>NumPy, SciPy and Pillow for the meshes and textures</span></li>
      </ul>
    </section>
  </div></div>`;
}

/** What to send when something goes wrong: this computer, the app and the library as text, the log's last lines,
 *  and a problem report zip with the logs. */
function Diagnostics() {
  const [d, setD] = useState(null);
  const load = () => api("diagnostics", { lines: 200 }).then(setD, (e) => showError(e, { about: "Reading the diagnostics" }));
  useEffect(() => { load(); }, []);
  const copy = async () => {
    try { await navigator.clipboard.writeText(`${d.text}\n\nLog (last lines):\n${d.log.join("\n")}`); toast("Copied the diagnostics."); }
    catch { toast("Couldn't copy: select the text below instead.", { error: true }); }
  };
  return html`<section class="ls-section" id="about-diagnostics">
    <h2>Diagnostics</h2>
    <p class="muted">When something doesn't work, a problem report says what Dark STL saw: this computer, the game folders and their notes, the layout of each
      game folder (names and sizes only, no game data) and the log, which keeps the last few runs. Save one and send it with what you were doing.</p>
    <div class="button-row">
      <button type="button" class="primary compact" id="diag-report" onClick=${() => saveReport("from About")}>Save a problem report…</button>
      <button type="button" class="ghost compact" id="diag-copy" disabled=${!d} onClick=${copy}>Copy diagnostics</button>
      <button type="button" class="ghost compact" id="diag-logs" onClick=${async () => { try { await api("logs_open"); } catch (e) { showError(e); } }}>Open the log folder</button>
      <button type="button" class="ghost compact" id="diag-reload" onClick=${load}>Refresh</button>
    </div>
    ${d ? html`<details><summary>What Dark STL knows</summary><pre class="diag-text" id="diag-text">${d.text}</pre></details>
      <details><summary>The log's last lines</summary><pre class="diag-text" id="diag-log">${d.log.length ? d.log.join("\n") : "Nothing logged yet."}</pre>
        <p class="muted">Kept in <span class="note-path">${d.log_folder}</span></p></details>` : html`<p class="muted">Reading…</p>`}
  </section>`;
}
