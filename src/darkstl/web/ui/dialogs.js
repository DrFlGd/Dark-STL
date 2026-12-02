// Dialogs: adding a game folder, changing a folder's game, opening one model
// file, collecting models into the app, unpacking a game's archives, and confirming. Which one is open is
// `ui.dialog` ({ type: "add-folder" | "change-game" | "open-file" | "collect" | "model-files" | "unpack" | "confirm" | "texture-picker" |
// "arrange" | "arrange-folder" | "combine" | "attach" | "collection-add" | "collection-name" | "tag", ... }); arrange,
// arrange-folder, combine and attach keep the user's own names, folders, combined models and attached models (the library
// overlay and the user's configurations); the last three are in organise.js (collections and tags).
import { html, useState, useLayoutEffect, useRef, useEffect } from "../lib/html.js";
import { useStore } from "../lib/store.js";
import { ui } from "./state.js";
import { routeHash, placeRoute } from "./context.js";
import { Icon } from "./icons.js";
import { api, binUrl, info, followJob, loadOverview, pickFolder, showInFolder, stopJob, toast, plural, bytesText, showError } from "./api.js";
import { FixButton, noteFix } from "./fixes.js";
import { CollectionAdd, CollectionName, TagDialog } from "./organise.js";
import { FromGame } from "./opengame.js";
import { GAME_NOTES } from "./home.js";
import { Ladder, FolderCheck, saveFolderReport } from "./checks.js";

export const close = () => ui.set({ dialog: null });

/** A dialog (from Model Library): Esc or Cancel closes it; `danger` makes the button red. For one whose work is
 *  under way, `onCancel` stops the work, and `onBackground` (also Esc and the close button) leaves it running. */
export function Dialog({ title, id, onSubmit, busy, error, submitLabel, danger = false, cancelLabel = "Cancel", onCancel = null,
  onBackground = null, children }) {
  const form = useRef(null);
  useLayoutEffect(() => {
    const key = (e) => { if (e.key === "Escape") close(); };
    addEventListener("keydown", key);
    const f = form.current;
    if (f && !f.contains(document.activeElement)) (f.querySelector("input:not([type=hidden]):not([disabled]), select, textarea") || f).focus();
    return () => removeEventListener("keydown", key);
  }, []);
  return html`<div class="dialog-backdrop" onMouseDown=${(e) => { if (e.target === e.currentTarget) close(); }}>
    <form class="dialog" id=${id} ref=${form} tabindex="-1" role="dialog" aria-modal="true" aria-label=${title} onSubmit=${(e) => { e.preventDefault(); onSubmit(); }}>
      <div class="dialog-head"><h2>${title}</h2>
        <button type="button" class="ghost" aria-label="Close" title="Close (Esc)" onClick=${close}>${Icon.close(15)}</button></div>
      ${children}
      <div class="dialog-foot">
        ${error ? html`<p class="form-error" role="alert">${error}</p>` : null}
        <div class="dialog-actions">
          ${onBackground ? html`<button type="button" class="ghost" id=${id ? `${id}-background` : null} title="Close this; the work goes on, shown at the bottom right"
            onClick=${onBackground}>Run in background</button>` : null}
          ${cancelLabel ? html`<button type="button" class="ghost" id=${id ? `${id}-cancel` : null} onClick=${onCancel || close}>${cancelLabel}</button>` : null}
          ${submitLabel ? html`<button type="submit" id=${id ? `${id}-ok` : null} class=${danger ? "primary danger" : "primary"} disabled=${busy}>${submitLabel}</button>` : null}
        </div>
      </div>
    </form>
  </div>`;
}

const OTHER = "__other__";

/** A game picker: the games Dark STL reads, the library's own, or another name. */
function GamePicker({ value, onChange, id }) {
  const games = useStore(ui, (s) => s.overview?.games?.map((g) => g.name) || []);
  const known = [...new Set([...(info().games || []), ...games])];
  const [other, setOther] = useState(value && !known.includes(value));
  useEffect(() => { if (value && !known.includes(value)) setOther(true); }, [value]); // a name set from outside (a suggestion)
  return html`<div class="field-row">
    <select id=${id} value=${other ? OTHER : value || ""} onChange=${(e) => { const v = e.target.value; setOther(v === OTHER); onChange(v === OTHER ? "" : v); }}>
      ${!value && !other ? html`<option value="" disabled>Choose…</option>` : null}
      ${known.map((g) => html`<option key=${g} value=${g}>${g}</option>`)}
      <option value=${OTHER}>Another name…</option>
    </select>
    ${other ? html`<input type="text" id=${`${id}-name`} placeholder="Name to list it under" value=${value} onInput=${(e) => onChange(e.target.value)} />` : null}
  </div>`;
}

function AddFolder({ game: forGame, path: startPath = "", collected = false }) {
  const [path, setPath] = useState(startPath || "");
  const [useHere, setUseHere] = useState(null); // collect new files into the folder added (null: not asked yet)
  const [check, setCheck] = useState(null);
  const [game, setGame] = useState(forGame || "");
  const [touched, setTouched] = useState(!!forGame);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [progress, setProgress] = useState("");
  const running = useRef(null); // the scan under way: its job, and whether it was sent to the background
  useEffect(() => () => { if (running.current) running.current.background = true; }, []); // closed (Esc, ×): it goes on
  const [installs, setInstalls] = useState(null); // where the games are installed on this computer (null: still looking)
  const [suggested, setSuggested] = useState(""); // the path last filled in from a suggestion, so a new game replaces it
  useEffect(() => {
    if (collected) return;
    let live = true;
    api("game_installs").then((r) => { if (live) setInstalls(r.installs || []); }).catch(() => live && setInstalls([]));
    return () => { live = false; };
  }, []);
  const suggest = (s) => { setPath(s.path); setSuggested(s.path); setGame(s.game); setTouched(true); };
  const pickGame = (g) => {
    setGame(g); setTouched(true);
    const s = (installs || []).find((i) => i.game === g && !i.added) || (installs || []).find((i) => i.game === g);
    if (s && (!path.trim() || path === suggested)) { setPath(s.path); setSuggested(s.path); }
  };
  const look = async (p) => {
    setError(null);
    if (!p.trim()) { setCheck(null); return; }
    try {
      const c = await api("folder_check", { path: p, game: touched ? game : undefined });
      setCheck(c);
      if ((!touched || c.collection) && c.game) setGame(c.game);
      else if (!touched && !c.game && c.unreal?.name) setGame(c.unreal.name); // an Unreal game Dark STL has no profile for
      if (c.collection || c.collections.length) setUseHere(!c.library_has_files); // the first collection added: collect into it
    } catch (e) { setError(String(e.message || e)); }
  };
  useEffect(() => { const t = setTimeout(() => look(path), 350); return () => clearTimeout(t); }, [path, touched ? game : ""]);
  const browse = async () => {
    const p = await pickFolder(collected ? "Choose the folder of collected files" : "Choose the game's folder", path || undefined);
    if (p) setPath(p);
  };
  const [empty, setEmpty] = useState(null); // the scan found nothing: { path, game, notes }
  const split = (check?.below?.length || 0) > 1; // several games in the folder: each added as its own
  const submit = async () => {
    if (!check?.exists) { setError(path.trim() ? "There's no folder there." : "Choose a folder first."); return; }
    const several = check.collections.length > 0;
    const name = (game || check.game || "").trim();
    if (!name && !several && !split) { setError("Choose which game these files are from."); return; }
    setBusy(true); setError(null); setEmpty(null);
    try {
      const { job } = await api("folder_add", { path: check.path, game: several || split ? null : name, split: split || undefined,
        library: !!(useHere && (check.collection || several)) });
      running.current = { job, background: false };
      loadOverview();
      const folderName = check.path.split(/[\\/]/).filter(Boolean).pop();
      const r = await followJob(job, `Scanning ${folderName}`, (j) => { if (!running.current?.background) setProgress(j.message || ""); });
      await loadOverview();
      if (running.current?.background) { // the dialog was closed: say what was found
        running.current = null;
        if (r.packed) toast(`${r.game} is still packed: Unpack is in its folder's menu.`, { ms: 8000, action: { label: "Show", run: () => { location.hash = routeHash(placeRoute(r.game)); } } });
        else if (!r.count) toast(`No models were found in ${folderName} for ${r.game}.`, { error: true, action: { label: "Check…", run: () => ui.set({ dialog: { type: "folder-check", path: r.path, game: r.game } }) } });
        else toast(`Found ${plural(r.count, "model")} for ${r.games.length > 1 ? r.games.join(", ") : r.game}`, { ms: 6000, action: { label: "Show", run: () => { location.hash = routeHash(placeRoute(r.game)); } } });
        return;
      }
      running.current = null;
      if (r.packed) { location.hash = routeHash(placeRoute(r.game)); ui.set({ dialog: { type: "unpack", path: r.path, game: r.packed.game, added: r.count } }); return; }
      if (!r.count) { setBusy(false); setProgress(""); setEmpty({ path: r.path, game: r.game, notes: r.notes || [] }); return; }
      location.hash = routeHash(placeRoute(r.game));
      close();
      toast(r.games.length > 1 ? `Found ${plural(r.count, "model")} for ${r.games.join(", ")}` : `Found ${plural(r.count, "model")} for ${r.game}`);
    } catch (e) {
      const bg = running.current?.background;
      running.current = null;
      if (bg) { if (!e.stopped) showError(e, { about: "Adding a game folder" }); return; }
      setBusy(false);
      setError(e.stopped ? null : String(e.message || e));
    }
  };
  const toBackground = () => { if (running.current) running.current.background = true; close(); };
  const stopScan = () => { if (running.current) stopJob(running.current.job); else close(); };
  if (empty) return html`<${EmptyFolder} ...${empty} again=${() => { setEmpty(null); setPath(""); }} />`;
  const dialogs = info().dialogs;
  const several = check?.collections?.length > 0;
  const ours = check?.collection || several;
  const where = check?.collection_root || "";
  return html`<${Dialog} title=${collected ? "Add collected files" : "Add a game folder"} id="add-folder-dialog" onSubmit=${submit} busy=${busy} error=${error}
      onBackground=${busy ? toBackground : null} onCancel=${busy ? stopScan : null} cancelLabel=${busy ? "Stop" : "Cancel"} submitLabel=${busy ? "Scanning…" : several ? `Add ${plural(check.collections.length, "game")}` : split ? `Add ${plural(check.below.length, "game")}` : "Add folder"}>
    ${collected ? html`<p class="muted">Choose the folder Dark STL collected models into (Settings, App library), or one game's folder inside it.
      The models are listed from there, so the games themselves don't need to be installed.</p>`
    : forGame && GAME_NOTES[forGame] ? html`<p id="add-folder-note" data-game=${forGame}><b>${forGame}:</b> ${GAME_NOTES[forGame]}</p>`
    : html`<p class="muted">Choose the game's install folder, any folder of model files you extracted from it,
      or a folder of models Dark STL collected before. Dark STL lists what it finds by game and type; nothing in the folder is changed.
      When the game keeps its models in archives (Dark Souls, Dark Souls II and III, Sekiro, Elden Ring), Dark STL offers to unpack them next.</p>`}
    ${!collected ? html`<${Installs} installs=${forGame ? installs?.filter((i) => i.game === forGame) : installs} path=${path} busy=${busy} onPick=${suggest} />` : null}
    <div class="field-block"><label class="field-label" for="folder-path">Folder</label>
      <div class="field-row"><input type="text" id="folder-path" placeholder=${dialogs ? "Choose with Browse…, or paste a path" : "Paste the folder's path, e.g. D:\\Steam\\steamapps\\common\\DARK SOULS REMASTERED"}
        value=${path} onInput=${(e) => setPath(e.target.value)} disabled=${busy} />
        ${dialogs ? html`<button type="button" class="ghost" id="folder-browse" onClick=${browse} disabled=${busy}>${Icon.folder(14)} Browse…</button>` : null}</div>
      ${check && !check.exists ? html`<small class="danger-text" id="folder-missing">There's no folder at ${check.path}</small>` : null}
      ${check?.inside ? html`<small class="warn-text">This folder is already in the library as part of ${check.inside_game} (${check.inside}).</small>` : null}
      ${split ? html`<div class="folder-below" id="folder-several"><small>This folder holds ${plural(check.below.length, "game")}. Each is added as its own game:</small>
        <ul class="ls-list">${check.below.map((b) => html`<li key=${b.path}><strong>${b.game}</strong> <small class="muted note-path">${b.path}</small></li>`)}</ul></div>` : null}
      ${check?.below?.length === 1 ? html`<small class="warn-text" id="folder-inside-one">${check.below[0].game}'s folder is inside this one: ${check.below[0].path}
        <button type="button" class="link-btn" id="folder-use-inner" onClick=${() => { setPath(check.below[0].path); setGame(check.below[0].game); setTouched(true); }}>Use that folder</button></small>` : null}
      ${check?.mismatch ? html`<small class="warn-text" id="folder-mismatch">${check.mismatch}</small>` : null}
      ${check?.added ? html`<small class="muted">This folder is already in the library; adding it again rescans it.</small>` : null}
      ${check?.contains?.length ? html`<small class="muted">It holds ${plural(check.contains.length, "folder")} already in the library; they become part of this one.</small>` : null}
    </div>
    ${several ? html`<div class="field-block" id="folder-collections"><span class="field-label">Collected files for</span>
      <ul class="ls-list">${check.collections.map((c) => html`<li key=${c.path}><span>${c.game}</span><span class="muted">${plural(c.models, "model")} collected</span></li>`)}</ul></div>`
    : html`<div class="field-block"><label class="field-label" for="folder-game">Game</label>
      <${GamePicker} id="folder-game" value=${game} onChange=${pickGame} />
      ${!collected && installs && game && !check?.game && !installs.some((i) => i.game === game) && info().games?.includes(game) && game !== "Other models"
        ? html`<small class="muted" id="folder-not-found">${game === "Bloodborne" ? "Bloodborne is a PS4 game, so there's no install to find: choose the folder you extracted its files into."
          : `${game} wasn't found in the Steam, Epic, GOG, Battle.net, Rockstar or Xbox folders on this computer: choose its folder with Browse…`}</small>` : null}
      <small class="muted" id="folder-recognised">${check?.collection ? `Files Dark STL collected for ${check.collection.game} (${plural(check.collection.models, "model")}).`
        : check?.game ? `Recognised as ${check.game}.`
        : check?.unreal ? html`<span id="folder-unreal">An Unreal Engine game Dark STL has no profile for${check.unreal.project ? ` (its project is ${check.unreal.project})` : ""}. Give it its name:
            its models are sorted by the folders the game keeps them in (Characters, Weapons, Props…), and a game profile is saved for it
            (Settings › Game tools › Game profiles) so the folder is recognised from now on. Encrypted games need their AES key in Settings › Game tools › Unreal games.</span>`
        : check?.exists ? "Not recognised: choose the game, or another name for a folder of other models." : "Dark STL recognises Dark Souls, Bloodborne, Dark Souls III, Sekiro, Elden Ring, Cyberpunk 2077, the Resident Evil games (2, 3, 4, 7, Village), Borderlands (1, 2, The Pre-Sequel, 3, Wonderlands, 4), Returnal, Grand Theft Auto (III, Vice City, San Andreas, IV, V), DOOM Eternal, DOOM: The Dark Ages, StarCraft II, Fallout 3, New Vegas, Fallout 4, Skyrim (and Special Edition) and other Unreal Engine games by their files."}</small>
    </div>`}
    ${ours && where !== check.library_dir ? html`<label class="check-row" title=${`Now: ${check.library_dir}`}>
      <input type="checkbox" id="folder-use-library" checked=${!!useHere} disabled=${busy} onChange=${(e) => setUseHere(e.target.checked)} />
      <span>Collect new files into this folder too<small class="muted">${where}</small></span></label>` : null}
    ${busy ? html`<p class="muted" id="folder-progress">${progress || "Looking for models…"}</p>` : null}
  <//>`;
}

/** The games found installed on this computer (Steam, Epic, GOG, Battle.net...): one click fills in the folder and game. */
function Installs({ installs, path, busy, onPick }) {
  const [all, setAll] = useState(false);
  if (installs === null || installs === undefined) return html`<p class="muted" id="folder-installs-looking">Looking for installed games…</p>`;
  if (!installs.length) return null;
  const fresh = installs.filter((i) => !i.added);
  const shown = all ? installs : fresh;
  return html`<div class="field-block" id="folder-installs"><span class="field-label">Installed on this computer</span>
    ${shown.length ? html`<ul class="ls-list install-list">${shown.map((i) => html`<li key=${i.path}>
      <button type="button" class=${`ghost install-pick${path === i.path ? " active" : ""}`} disabled=${busy} title=${`Use ${i.path}`}
        onClick=${() => onPick(i)}><strong>${i.game}</strong><small class="muted">${i.store}${i.added ? " · in the library" : ""}</small>
        <small class="muted install-path">${i.path}</small></button></li>`)}</ul>`
    : html`<small class="muted">Every game found here is in the library already.</small>`}
    ${fresh.length < installs.length ? html`<button type="button" class="link-btn" id="folder-installs-all" onClick=${() => setAll(!all)}>
      ${all ? "Hide the ones in the library" : `Also show ${installs.length - fresh.length} already in the library`}</button>` : null}
  </div>`;
}

/** The scan found no models: say so plainly (not as a success), with what the folder's notes say and what can be done:
 *  choose another folder (this one is taken off the list), keep it, or save a report of what's in it. */
function EmptyFolder({ path, game, notes, again }) {
  const [busy, setBusy] = useState(false);
  const removeAnd = async (then) => {
    setBusy(true);
    try { await api("folder_remove", { path }); await loadOverview(); } catch (e) { showError(e); }
    setBusy(false);
    then();
  };
  return html`<${Dialog} title="No models found" id="folder-empty-dialog" onSubmit=${() => removeAnd(again)} busy=${busy} submitLabel="Choose another folder"
      cancelLabel="Keep it anyway" onCancel=${() => { close(); location.hash = routeHash(placeRoute(game)); }}>
    <p id="folder-empty-what"><span class="muted">Added as ${game}:</span> <span class="note-path">${path}</span></p>
    ${notes.length ? html`<ul class="ls-list" id="folder-empty-notes">${notes.map((n, i) => html`<li key=${i}><span class="warn-text">${n}</span>
      <${FixButton} fix=${noteFix(n)} after=${() => api("folder_rescan", { path }).then(loadOverview).catch(showError)} /></li>`)}</ul>` : null}
    <details class="folder-empty-checks" open><summary>What Dark STL checked</summary><${Ladder} path=${path} /></details>
    <p class="muted">Choosing another folder takes this one off the list. Keep it if you'll add files to it later. A folder report says what's in it (names and sizes only) and what Dark STL saw, to send for a look.</p>
    <div><button type="button" class="ghost compact" id="folder-empty-report" onClick=${() => saveFolderReport(path)}>Save a folder report…</button></div>
  <//>`;
}

function ChangeGame({ path, game: current }) {
  const [game, setGame] = useState(current || "");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const submit = async () => {
    setBusy(true);
    try {
      await api("folder_set_game", { path, game });
      await loadOverview();
      close();
      location.hash = routeHash(placeRoute(game));
    } catch (e) { setBusy(false); setError(String(e.message || e)); }
  };
  return html`<${Dialog} title="Which game is this folder from?" id="change-game-dialog" onSubmit=${submit} busy=${busy} error=${error} submitLabel="Save">
    <p class="muted" style="overflow-wrap:anywhere">${path}</p>
    <div class="field-block"><label class="field-label" for="change-game">Game</label><${GamePicker} id="change-game" value=${game} onChange=${setGame} /></div>
  <//>`;
}

/** Open one model file without adding its folder to the library. */
function OpenFile({ tab: startTab }) {
  const [path, setPath] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [tab, setTab] = useState(startTab || "game");
  const [chosen, setChosen] = useState(null);
  const dialogs = info().dialogs;
  const browse = async () => {
    try {
      const r = await api("pick_file", { title: "Open a model file", patterns: info().open_patterns || [] });
      if (r.path) setPath(r.path);
    } catch (e) { setError(String(e.message || e)); }
  };
  const openModel = async (args) => {
    setBusy(true); setError(null);
    try {
      const m = await api("model_open", args);
      close();
      location.hash = routeHash(`model:${m.id}`);
    } catch (e) { setBusy(false); setError(String(e.message || e)); }
  };
  const submit = async () => {
    if (tab === "game") {
      if (!chosen) { setError("Choose a model in the list first."); return; }
      return openModel({ id: chosen.id });
    }
    const p = path.trim().replace(/^"|"$/g, "");
    if (!p) { setError("Choose a file first."); return; }
    return openModel({ path: p });
  };
  const tabBtn = (key, label) => html`<button type="button" role="tab" id=${`open-tab-${key}`} aria-pressed=${tab === key ? "true" : "false"} aria-selected=${tab === key}
    onClick=${() => { setTab(key); setError(null); }}>${label}</button>`;
  return html`<${Dialog} title="Open one model" id="open-file-dialog" onSubmit=${submit} busy=${busy} error=${error} submitLabel=${busy ? "Opening…" : "Open"}>
    <div class="seg dialog-tabs" role="tablist">${tabBtn("game", "From a game")}${tabBtn("file", "A file")}</div>
    ${tab === "game" ? html`<p class="muted">One model from a game, opened with the game behind it (its names, textures, related models and animations), without adding the game
        to the library. Keep it or add the game from the model's page.</p>
      <${FromGame} onChosen=${(m, go) => { setChosen(m); if (go && m) openModel({ id: m.id }); }} />`
    : html`<p class="muted">One model file, opened on its own page without adding its folder to the library. When it's inside a game's folder, it opens with that game's
      names and textures (inside a folder already in the library, as that library model). You can also drop a file on the window, or open one with Ctrl+O.</p>
    <details class="open-formats"><summary class="muted">Which files</summary><p class="muted">${(info().open_patterns || []).filter((p) => !p.startsWith("All files")).join(" · ")}</p></details>
    <div class="field-block"><label class="field-label" for="file-path">File</label>
      <div class="field-row"><input type="text" id="file-path" placeholder=${dialogs ? "Choose with Browse…, or paste a path" : "Paste the file's path"}
        value=${path} onInput=${(e) => setPath(e.target.value)} disabled=${busy} />
        ${dialogs ? html`<button type="button" class="ghost" id="file-browse" onClick=${browse} disabled=${busy}>${Icon.folder(14)} Browse…</button>` : null}</div>
    </div>`}
  <//>`;
}

const SCOPE_NAMES = { model: "This model", group: "This group", kind: "This kind", game: "The whole game" };

/** Copy the files chosen models need into the app's own library folder, so the game's folder
 *  isn't needed afterwards. `game`, `category`, `group` say where the dialog was opened from;
 *  `model` ({ id, label, category, group }) when it was opened for one model. */
function Collect({ game, category, group, model, keepOriginals = false }) {
  const scopes = [];
  if (model) scopes.push({ key: "model", label: model.label, args: { ids: [model.id], game: game || undefined } });
  const cat = model ? model.category : category;
  const grp = model ? model.group : group;
  if (game && cat && grp) scopes.push({ key: "group", label: `${grp} (${cat})`, args: { game, category: cat, group: grp } });
  if (game && cat) scopes.push({ key: "kind", label: `All ${cat}`, args: { game, category: cat } });
  if (game) scopes.push({ key: "game", label: `All of ${game}`, args: { game } });
  const [scope, setScope] = useState(scopes[0].key);
  const [opts, setOpts] = useState({ textures: true, animations: true, player_animations: false, lod: false, packages: true,
    all_textures: false, keep_originals: !!keepOriginals });
  const packages = !!opts.packages;
  const allTextures = packages && scope === "game" && !!opts.all_textures; // every texture of the game, not only the models'
  const [plan, setPlan] = useState(null);
  const [planError, setPlanError] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [progress, setProgress] = useState("");
  const seq = useRef(0);
  const running = useRef(null); // the import or copy under way
  const shown = useRef(true);
  useEffect(() => () => { shown.current = false; }, []);
  const args = { ...(scopes.find((s) => s.key === scope) || scopes[0]).args, textures: opts.textures, animations: opts.animations,
    player_animations: opts.player_animations, lod: opts.lod, lod_copies: opts.lod, packages,
    ...(allTextures ? { all_textures: true } : {}), ...(packages && opts.keep_originals ? { keep_originals: true } : {}) };
  const argsKey = JSON.stringify(args);
  const [reading, setReading] = useState("");
  useEffect(() => {
    // a job: reading every model of a game takes a while. Changing an option (or closing) stops it.
    const n = ++seq.current;
    let job = null;
    setPlan(null); setPlanError(null); setReading("");
    const t = setTimeout(async () => {
      try {
        ({ job } = await api("collect_plan", { ...args, job: 1 }));
        if (n !== seq.current) { api("job_stop", { id: job }).catch(() => {}); return; }
        const p = await followJob(job, "Working out what to copy", (j) => {
          if (n === seq.current) setReading(`${j.message || ""}${j.progress ? ` · ${Math.round(j.progress * 100)}%` : ""}`);
        });
        if (n === seq.current) { setPlan(p); setPlanError(null); }
      } catch (e) {
        if (n === seq.current && !e.stopped) { setPlan(null); setPlanError(String(e.message || e)); }
      }
    }, 200);
    return () => { seq.current++; clearTimeout(t); if (job) api("job_stop", { id: job }).catch(() => {}); };
  }, [argsKey]);
  const submit = async () => {
    if (!plan) { setError(planError || "Still working out what to copy…"); return; }
    setBusy(true); setError(null);
    try {
      const { job } = await api("collect_run", args);
      running.current = job;
      const r = await followJob(job, `Collecting from ${plan.game}`, (j) => setProgress(j.message || ""));
      await loadOverview();
      if (shown.current) close(); // (run in the background: the dialog is gone already, and another may be open)
      const failed = r.failures ? ` · ${plural(r.failures, "model")} couldn't be read` : "";
      const tex = r.textures ? ` · ${r.textures.stored ? `${plural(r.textures.stored, "texture")} kept` : "every texture kept already"}${
        r.textures.failures ? `, ${plural(r.textures.failures, "texture")} couldn't be read` : ""}` : "";
      const orig = r.originals ? ` · ${r.originals.copied ? `original files kept (${bytesText(r.originals.bytes)})` : "original files kept already"}` : "";
      toast(packages ? (r.written || r.textures?.stored ? `Imported ${plural(r.written, "model")} as packages (${bytesText(r.bytes)})${tex}${orig}${failed}`
          : `Everything was imported already${tex}${orig}${failed}`)
        : r.copied ? `Copied ${plural(r.copied, "file")} (${bytesText(r.bytes)}) into the app's library`
        : "Everything was already in the app's library", { ms: 6000, action: { label: "Show in folder", run: () => showInFolder(r.folder) } });
    } catch (e) {
      if (e.stopped) {
        loadOverview();
        if (shown.current) close();
        toast(packages ? "Import stopped. The models imported so far are kept; importing again carries on from there."
          : "Stopped. The files copied so far are kept; collecting again carries on from there.", 6000);
        return;
      }
      setBusy(false);
      setError(String(e.message || e));
    } finally {
      running.current = null;
    }
  };
  const stop = () => { if (running.current) { setProgress("Stopping…"); stopJob(running.current); } };
  const kinds = plan ? Object.entries(plan.kinds).filter(([, v]) => v.files).map(([k, v]) => `${plural(v.files, k === "other" ? "other file" : `${k} file`)}`) : [];
  const check = (key, label, sub) => html`<label class="check-row">
    <input type="checkbox" data-collect=${key} checked=${!!opts[key]} disabled=${busy} onChange=${(e) => setOpts({ ...opts, [key]: e.target.checked })} />
    <span>${label}${sub ? html`<small class="muted">${sub}</small>` : null}</span></label>`;
  const n = plan?.models ?? plan?.count;
  const submitLabel = busy ? "Collecting…"
    : (packages ? plan && !plan.to_write && !plan.configurable && !plan.textures?.to_store && !plan.originals?.to_copy : plan && !plan.to_copy && plan.files) ? "Already collected"
    : n ? `Collect ${plural(n, "model")}` : "Collect";
  return html`<${Dialog} title="Collect into the app" id="collect-dialog" onSubmit=${submit} busy=${busy || !plan} error=${error}
      submitLabel=${submitLabel} onCancel=${busy ? stop : null} onBackground=${busy ? close : null}>
    <p class="muted">${packages
      ? html`Writes each model as a model package in Dark STL's own library folder: its mesh, skeleton and animations as a
        glTF file, with its textures stored under their names in the game. Packages open without the game, so it can be
        removed from the library or uninstalled afterwards.`
      : html`Copies the files these models need (the model itself, its textures and animations) into Dark STL's own
        library folder, laid out like the game's folder. Afterwards the game's folder can be removed from the library, or
        the game uninstalled, and the models stay.`}</p>
    <div class="field-block"><span class="field-label">Save as</span>
      <label class="check-row"><input type="radio" name="collect-as" id="collect-as-packages" checked=${packages} disabled=${busy}
        onChange=${() => setOpts({ ...opts, packages: true })} />
        <span>Model packages<small class="muted">self-contained, opened by any game's tools alike</small></span></label>
      <label class="check-row"><input type="radio" name="collect-as" id="collect-as-files" checked=${!packages} disabled=${busy}
        onChange=${() => setOpts({ ...opts, packages: false })} />
        <span>Game files<small class="muted">copies of the game's own files, read by the importers as before</small></span></label>
    </div>
    ${scopes.length > 1 ? html`<div class="field-block"><label class="field-label" for="collect-scope">What to collect</label>
      <select id="collect-scope" value=${scope} disabled=${busy} onChange=${(e) => setScope(e.target.value)}>
        ${scopes.map((s) => html`<option key=${s.key} value=${s.key}>${SCOPE_NAMES[s.key]}: ${s.label}</option>`)}
      </select></div>` : html`<p><b>${scopes[0].label}</b></p>`}
    <div class="field-block"><span class="field-label">With</span>
      ${packages ? null : check("textures", "Textures", "the texture archives beside each model, and the shared texture packs map pieces use")}
      ${check("animations", "Animations", packages ? "the model's skeleton and every animation it can be posed with, sampled per frame"
        : "each model's own skeleton and animations (its .anibnd)")}
      ${packages ? null : check("player_animations", "Player animations", "the player character's animations, which armour pieces and weapons are animated with; large")}
      ${check("lod", "Low-detail copies", "the _l models the game shows from afar")}
      ${packages && scope === "game" ? check("all_textures", "Every texture of the game",
        "not only those its models use: kept still compressed, for the texture picker and after the game is uninstalled") : null}
      ${packages ? check("keep_originals", "Keep the original game files too",
        "copies of the game files the packages are written from, kept apart (not listed), so a newer Dark STL can write the packages again after the game is uninstalled. Delete them from the game's ⋯ menu once you trust its packages") : null}
    </div>
    <div class="collect-plan" id="collect-plan" aria-live="polite">
      ${planError ? html`<p class="warn-text" id="collect-plan-error">${planError}</p>`
      : !plan ? html`<p class="muted" id="collect-plan-reading">Working out what to copy…${reading ? html`<br /><small>${reading}</small>` : null}</p>`
      : plan.packages ? html`<p id="collect-plan-text">${!plan.models ? html`<span class="muted">Every model of the game is in the app's library already.</span>` : html`<b>${plural(plan.models, "model")}</b>
          ${plan.present ? html`<span class="muted"> · ${plan.to_write ? `${plural(plan.present, "model")} imported already, ${plural(plan.to_write, "model")} to write` : "all imported already"}</span>` : null}`}</p>
        ${plan.configurable ? html`<p class="muted" id="collect-plan-configurable">${plural(plan.configurable, "configurable model")} with every part and skin that can be chosen for ${plan.configurable > 1 ? "them" : "it"}</p>` : null}
        ${plan.textures ? html`<p id="collect-plan-textures">${!plan.textures.listed ? html`<span class="muted">Dark STL can't list this game's textures on their own.</span>`
          : plan.textures.to_store ? html`<b>${plural(plan.textures.to_store, "texture")}</b> to keep, about <b>${bytesText(plan.textures.bytes)}</b>${
            plan.textures.present ? html`<span class="muted"> · ${plural(plan.textures.present, "texture")} kept already</span>` : null}`
          : html`<span class="muted">Every one of the game's ${plural(plan.textures.listed, "texture")} is kept already.</span>`}</p>` : null}
        ${plan.originals ? html`<p id="collect-plan-originals">Original game files: ${plural(plan.originals.files, "file")} · ${bytesText(plan.originals.bytes)}${
          plan.originals.present ? html`<span class="muted"> · ${plan.originals.to_copy ? `${plural(plan.originals.present, "file")} kept already, ${bytesText(plan.originals.bytes_to_copy)} to copy` : "all kept already"}</span>` : null}<br />
          <small class="muted">into <span class="note-path">${plan.originals.folder}</span></small></p>` : null}
        <p class="muted">Into <span class="note-path" id="collect-folder">${plan.folder}</span> · <a href=${routeHash("settings:library")} id="collect-change-folder" onClick=${close}>change where</a></p>`
      : html`<p id="collect-plan-text"><b>${plural(plan.models, "model")}</b> · ${plural(plan.files, "file")} · ${bytesText(plan.bytes)}
          ${plan.present ? html`<span class="muted"> · ${plan.to_copy ? `${plural(plan.present, "file")} already there, ${bytesText(plan.bytes_to_copy)} to copy` : "all already there"}</span>` : null}</p>
        <p class="muted" id="collect-plan-kinds">${kinds.join(" · ")}</p>
        <p class="muted">Into <span class="note-path" id="collect-folder">${plan.folder}</span> · <a href=${routeHash("settings:library")} id="collect-change-folder" onClick=${close}>change where</a></p>`}
    </div>
    ${busy ? html`<p class="muted" id="collect-progress">${progress || "Collecting…"}</p>` : null}
  <//>`;
}

/** Export one model's files into a zip, to send for review when it doesn't open, pose or texture as it should:
 *  the game's own files it is read from and/or the model package Dark STL imports it as, with a report of what
 *  Dark STL made of it. `model`: { id, label }; `variant`: the model in its file shown. */
function ModelFiles({ model, variant }) {
  const [opts, setOpts] = useState({ game_files: true, package: false, textures: true, animations: true });
  const [plan, setPlan] = useState(null);
  const [planError, setPlanError] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [progress, setProgress] = useState("");
  const running = useRef(null);
  const shown = useRef(true);
  useEffect(() => () => { shown.current = false; }, []);
  const args = { id: model.id, variant: variant || undefined, ...opts };
  const planKey = JSON.stringify([model.id, opts.textures, opts.animations]);
  useEffect(() => {
    let live = true;
    let job = null;
    setPlan(null); setPlanError(null);
    (async () => {
      try {
        ({ job } = await api("model_files_plan", { id: model.id, textures: opts.textures, animations: opts.animations, job: 1 }));
        if (!live) { api("job_stop", { id: job }).catch(() => {}); return; }
        const p = await followJob(job, "Working out which files to export");
        if (live) setPlan(p);
      } catch (e) { if (live && !e.stopped) setPlanError(String(e.message || e)); }
    })();
    return () => { live = false; if (job) api("job_stop", { id: job }).catch(() => {}); };
  }, [planKey]);
  const submit = async () => {
    if (!opts.game_files && !opts.package) { setError("Choose the game's files, the model package, or both."); return; }
    setBusy(true); setError(null);
    try {
      const { job } = await api("model_files_export", args);
      running.current = job;
      const r = await followJob(job, `Exporting ${model.label}'s files`, (j) => setProgress(j.message || ""));
      if (shown.current) close();
      toast(`Saved ${r.path.split(/[\\/]/).pop()} (${bytesText(r.bytes)})${r.failed ? ` · ${plural(r.failed, "file")} couldn't be added` : ""}`,
        { ms: 8000, action: { label: "Show in folder", run: () => showInFolder(r.path) } });
    } catch (e) {
      if (e.stopped) { if (shown.current) close(); toast("Stopped: no zip was written.", 5000); return; }
      setBusy(false); setError(String(e.message || e));
    } finally { running.current = null; }
  };
  const stop = () => { if (running.current) { setProgress("Stopping…"); stopJob(running.current); } };
  const check = (key, label, sub, disabled = false) => html`<label class="check-row">
    <input type="checkbox" data-files=${key} checked=${!!opts[key]} disabled=${busy || disabled} onChange=${(e) => setOpts({ ...opts, [key]: e.target.checked })} />
    <span>${label}${sub ? html`<small class="muted">${sub}</small>` : null}</span></label>`;
  return html`<${Dialog} title="Export model files" id="model-files-dialog" onSubmit=${submit} busy=${busy}
      error=${error} submitLabel=${busy ? "Exporting…" : "Export zip"} onCancel=${busy ? stop : null} onBackground=${busy ? close : null}>
    <p class="muted">Puts <b>${model.label}</b>'s files into one zip, with a report of what Dark STL made of the model (its
      materials and textures, its animations and those that couldn't be read) and what it logged. Send the zip when a model
      doesn't open, pose or texture as it should, so the problem can be looked at without the game.</p>
    <div class="field-block"><span class="field-label">Put in</span>
      ${check("game_files", "The game's own files", "the model and what it is read from, as the game keeps them (pulled out of its archives)")}
      ${check("package", "Dark STL's model package", "the model as Dark STL imports it: glTF, materials, textures and sampled animations")}
    </div>
    <div class="field-block"><span class="field-label">With</span>
      ${check("textures", "Textures", "the model's textures", !opts.game_files)}
      ${check("animations", "Animations", "its skeleton and the animations it can be posed with")}
    </div>
    <div class="collect-plan" id="model-files-plan" aria-live="polite">
      ${planError ? html`<p class="warn-text" id="model-files-plan-error">${planError}</p>`
      : !plan ? html`<p class="muted">Working out which files to export…</p>`
      : html`${opts.game_files ? html`<p id="model-files-plan-text">${plural(plan.files, "file")} · ${bytesText(plan.bytes)} before compression</p>` : null}
        ${opts.package && plan.configurable ? html`<p class="warn-text">A configurable model has no package of its own: export one of its parts for that.</p>` : null}
        <p class="muted">Into <span class="note-path" id="model-files-dest">${plan.dest}</span> · <a href=${routeHash("settings")} onClick=${close} title="Settings › General › Exports">change where</a></p>`}
    </div>
    ${busy ? html`<p class="muted" id="model-files-progress">${progress || "Exporting…"}</p>` : null}
  <//>`;
}

/** Unpack a game folder's archives (Data0.bhd/.bdt ...) into the app's library: which kinds of model, where to. */
function Unpack({ path, game, added }) {
  const [plan, setPlan] = useState(null);
  const [reading, setReading] = useState("Reading the game's archives…");
  const [planError, setPlanError] = useState(null);
  const [groups, setGroups] = useState(null);
  const [dest, setDest] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [progress, setProgress] = useState("");
  const [fetching, setFetching] = useState("");
  const running = useRef(null); // the unpacking under way
  const shown = useRef(true);
  useEffect(() => () => { shown.current = false; }, []);
  const read = async (where) => {
    setPlanError(null); setReading("Reading the game's archives…");
    try {
      const { job } = await api("unpack_plan", { path, game, dest: where || undefined });
      const p = await followJob(job, `Reading ${game}'s archives`, (j) => setReading(`${j.message || "Reading the game's archives"}${j.progress ? ` · ${Math.round(j.progress * 100)}%` : ""}`));
      setPlan(p);
      setDest(p.dest);
      setGroups((g) => g || p.groups.filter((x) => x.default && x.files).map((x) => x.id));
    } catch (e) { setPlan(null); setPlanError(String(e.message || e)); }
    setReading("");
  };
  useEffect(() => { read(""); }, [path]);
  const browse = async () => {
    const p = await pickFolder("Unpack the models into", dest || undefined);
    if (p) read(p);
  };
  const lists = async () => {
    setFetching("Downloading…"); setError(null);
    try {
      const { job } = await api("filelists_download", { games: [plan?.game || game] });
      await followJob(job, "Downloading file lists", (j) => setFetching(j.message || "Downloading…"));
      await read(dest);
    } catch (e) { setError(String(e.message || e)); }
    setFetching("");
  };
  const chosen = plan ? plan.groups.filter((g) => groups?.includes(g.id)) : [];
  const toWrite = chosen.reduce((n, g) => n + g.bytes_to_unpack, 0);
  const files = chosen.reduce((n, g) => n + g.to_unpack, 0);
  const tight = plan?.free_bytes != null && toWrite > plan.free_bytes;
  const submit = async () => {
    if (!plan) { setError(planError || "Still reading the archives…"); return; }
    if (!chosen.length) { setError("Choose what to unpack."); return; }
    setBusy(true); setError(null);
    try {
      const { job } = await api("unpack_run", { path, game: plan.game, dest, groups: chosen.map((g) => g.id) });
      running.current = job;
      const r = await followJob(job, `Unpacking ${plan.game}`, (j) => setProgress(`${j.message || "Unpacking…"}${j.progress ? ` · ${Math.round(j.progress * 100)}%` : ""}`));
      await loadOverview();
      if (shown.current) {
        close();
        location.hash = routeHash(placeRoute(plan.game));
      }
      toast(`${r.written ? `Unpacked ${plural(r.written, "file")} (${bytesText(r.bytes)})` : "Everything was unpacked already"}: ${plural(r.count, "model")} listed for ${plan.game}${r.failed_count ? `; ${plural(r.failed_count, "file")} couldn't be read` : ""}`,
        { ms: 8000, action: { label: "Show in folder", run: () => showInFolder(r.dest) } });
    } catch (e) {
      if (e.stopped) {
        loadOverview();
        if (shown.current) close();
        toast("Unpacking stopped. The files written so far are kept; unpacking again carries on from there.", 6000);
        return;
      }
      setBusy(false);
      setError(String(e.message || e));
    } finally {
      running.current = null;
    }
  };
  const stop = () => { if (running.current) { setProgress("Stopping…"); stopJob(running.current); } };
  const toggle = (id, on) => setGroups((g) => (on ? [...new Set([...(g || []), id])] : (g || []).filter((x) => x !== id)));
  return html`<${Dialog} title=${`Unpack ${plan?.game || game || "the game"}`} id="unpack-dialog" onSubmit=${submit} busy=${busy || !plan || !!reading || !chosen.length}
      error=${error} submitLabel=${busy ? "Unpacking…" : plan && chosen.length && !files ? "Unpacked already" : "Unpack"}
      onCancel=${busy ? stop : null} onBackground=${busy ? close : null}>
    ${added != null ? html`<p id="unpack-why">${added ? `Only ${plural(added, "model")} were found loose in this folder:` : "No models were found loose in this folder:"} the game keeps them in its archives.</p>` : null}
    <p class="muted">Dark STL reads the game's archives and writes out the models you choose, with their textures and animations,
      laid out the way the game names them. The game's folder isn't changed; the files go into the app's library and are listed from there.</p>
    <p class="note-path" id="unpack-source">${plan?.source || path}</p>
    ${planError ? html`<p class="warn-text" id="unpack-plan-error" role="alert">${planError}</p>` : null}
    ${reading ? html`<p class="muted" id="unpack-reading" aria-live="polite">${reading}<br /><small>The first time, each archive's encrypted list of files is read, which takes up to a minute.</small></p>` : null}
    ${plan && !reading ? html`<div class="field-block" id="unpack-groups"><span class="field-label">What to unpack</span>
      ${plan.groups.map((g) => html`<label class="check-row" key=${g.id}>
        <input type="checkbox" data-group=${g.id} checked=${!!groups?.includes(g.id)} disabled=${busy || !g.files} onChange=${(e) => toggle(g.id, e.target.checked)} />
        <span>${g.label}${" "}<span class="muted">${`· ${g.files ? `${plural(g.files, "file")}, ${bytesText(g.bytes)}${g.files && !g.to_unpack ? " · unpacked already" : g.to_unpack < g.files ? ` · ${bytesText(g.bytes_to_unpack)} still to unpack` : ""}` : "none in this game"}`}</span>
          <small class="muted">${g.description}</small></span></label>`)}
    </div>
    <div class="field-block"><label class="field-label" for="unpack-dest">Into</label>
      <div class="field-row"><input type="text" id="unpack-dest" value=${dest} disabled=${busy} onInput=${(e) => setDest(e.target.value)} onChange=${(e) => read(e.target.value)} />
        ${info().dialogs ? html`<button type="button" class="ghost" id="unpack-browse" onClick=${browse} disabled=${busy}>${Icon.folder(14)} Browse…</button>` : null}</div>
      <small class=${tight ? "danger-text" : "muted"} id="unpack-space">${bytesText(toWrite || 0)} to write${plan.free_bytes != null ? ` · ${bytesText(plan.free_bytes)} free there` : ""}${tight ? ": not enough room" : ""}</small>
      ${dest !== plan.default_dest ? null : html`<small class="muted">The app's library folder (Settings, App library), beside anything collected from ${plan.game}.</small>`}
    </div>
    <p class="muted" id="unpack-names">${plan.unknown ? `${plural(plan.unknown, "other file")} in the archives ${plan.unknown === 1 ? "has" : "have"} no known name and ${plan.unknown === 1 ? "is" : "are"} left out (sounds, scripts and the like, mostly).` : "Every file in the archives has a known name."}
${plan.guessed ? ` ${plural(plan.guessed, "file")} were named by the pattern of the known ones.` : ""}${` Names come from ${plan.lists.join(", ")}. `}<button type="button" class="ghost compact" id="unpack-lists" disabled=${busy || !!fetching} onClick=${lists}>${fetching || "Download newer file lists"}</button></p>` : null}
    ${busy ? html`<p class="muted" id="unpack-progress" aria-live="polite">${progress || "Unpacking…"}</p>` : null}
  <//>`;
}

function ConfirmDialog({ title, text, button, run }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const submit = async () => {
    setBusy(true);
    try { await run(); close(); } catch (e) { setBusy(false); setError(String(e.message || e)); }
  };
  return html`<${Dialog} title=${title} id="confirm-dialog" onSubmit=${submit} busy=${busy} error=${error} submitLabel=${button} danger=${true}><p>${text}</p><//>`;
}

/** A page's keys (the model page's ?): each key and what it does. */
function KeysDialog({ keys, title = "Keys" }) {
  return html`<${Dialog} title=${title} id="keys-dialog" onSubmit=${close} submitLabel="Done" cancelLabel=${null}>
    <dl class="keys-list">${keys.map(([k, what]) => html`<div key=${k}><dt><kbd>${k}</kbd></dt><dd>${what}</dd></div>`)}</dl>
  <//>`;
}

const ROLE_LABELS = { albedo: "Colour map", normal: "Normal map", height: "Height map" };

/** The texture picker: find any texture of the game by its name, see it, and use it for one of a material's
 *  roles (kept in the game's library overlay; the texture is kept in its asset store). */
function TexturePicker({ sid, game, material, materialName, role: startRole, current, assigned }) {
  const [q, setQ] = useState(current || "");
  const [found, setFound] = useState(null);
  const [chosen, setChosen] = useState(null);
  const [role, setRole] = useState(startRole || "albedo");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  useEffect(() => {
    let live = true;
    const t = setTimeout(() => {
      api("textures_search", { sid, q, limit: 80 }).then((r) => live && (setFound(r), setError(null)), (e) => live && setError(String(e.message || e)));
    }, 200);
    return () => { live = false; clearTimeout(t); };
  }, [q]);
  const reopen = () => ui.set({ configRev: (ui.get().configRev || 0) + 1 });
  const assign = async (ref) => {
    setBusy(true); setError(null);
    try {
      const r = await api("texture_assign", { sid, material, role, ref });
      close();
      reopen();
      toast(ref ? `${materialName} uses ${r.texture.name} as its ${ROLE_LABELS[role].toLowerCase()}` : `${materialName} uses its own ${ROLE_LABELS[role].toLowerCase()} again`, { ms: 5000 });
    } catch (e) {
      setBusy(false);
      setError(String(e.message || e));
    }
  };
  const submit = () => { if (!chosen) { setError("Choose a texture first."); return; } assign(chosen.ref); };
  const items = found?.items || [];
  return html`<${Dialog} title=${`Choose a texture for ${materialName}`} id="texture-picker" onSubmit=${submit} busy=${busy || !chosen} error=${error}
      submitLabel=${busy ? "Saving…" : "Use it"}>
    <p class="muted">Search ${game}'s textures by their names in the game${current ? html`. This material uses <b>${current}</b> now` : ""}.</p>
    <div class="picker-top">
      <label class="field-block picker-search"><span>Name</span>
        <input type="search" id="texture-search" value=${q} placeholder="Part of the name: wall, _n, c1100" onInput=${(e) => setQ(e.target.value)} disabled=${busy} /></label>
      <label class="field-block"><span>Use as</span>
        <select id="texture-role" value=${role} onChange=${(e) => setRole(e.target.value)} disabled=${busy}>
          ${Object.entries(ROLE_LABELS).map(([k, v]) => html`<option key=${k} value=${k}>${v}</option>`)}</select></label>
    </div>
    <p class="muted small" id="texture-count">${found ? (found.listed ? `${plural(found.total, "texture")} of ${found.listed.toLocaleString()} match${found.total > items.length ? `; the first ${items.length} shown` : ""}`
      : "No textures can be listed for this game yet: import its models as packages, or choose a game whose textures are indexed (FromSoftware, RE Engine).") : "Looking…"}</p>
    <div class="picker-body">
      <ul class="picker-list" id="texture-results" role="listbox" aria-label="Textures">${items.map((t) => html`<li key=${t.ref}>
        <button type="button" role="option" aria-selected=${chosen?.ref === t.ref} class=${chosen?.ref === t.ref ? "picker-item selected" : "picker-item"}
          data-texture=${t.name} onClick=${() => setChosen(t)} onDblClick=${() => { setChosen(t); assign(t.ref); }}>
          <img loading="lazy" alt="" width="40" height="40" src=${binUrl("texture_preview", { game, ref: t.ref, max: 64 })} />
          <span>${t.name}<small class="muted">${t.where}</small></span></button></li>`)}</ul>
      <div class="picker-preview" id="texture-chosen">${chosen ? html`<img alt=${chosen.name} src=${binUrl("texture_preview", { game, ref: chosen.ref, max: 512 })} />
        <p><b>${chosen.name}</b><small class="muted">${chosen.where}</small></p>` : html`<p class="muted">Choose a texture to see it here.</p>`}</div>
    </div>
    ${assigned ? html`<p><button type="button" class="link-btn" id="texture-reset" disabled=${busy} onClick=${() => assign(null)}>Go back to the texture the model names itself</button></p>` : null}
  <//>`;
}

/** The places a game's models are filed under now ("Kind" and "Kind/Group"), for a folder box's suggestions. */
function placesOf(game) {
  const g = (ui.get().overview?.games || []).find((x) => x.name === game);
  if (!g) return [];
  return g.categories.flatMap((c) => [c.name, ...(c.groups || []).filter((x) => x.name).map((x) => `${c.name}/${x.name.replace(/ \/ /g, "/")}`)]);
}

const libraryChanged = async () => { await loadOverview(); ui.set({ libRev: (ui.get().libRev || 0) + 1 }); };

/** Rename a model (its in-game name, say) and file it in a folder of one's own: "Kind" or "Kind/Group". */
function Arrange({ model: m }) {
  const orig = m.original || { label: m.label, category: m.category, group: m.group };
  const [name, setName] = useState(m.label);
  const [folder, setFolder] = useState(m.group ? `${m.category}/${m.group.replace(/ \/ /g, "/")}` : m.category);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const origFolder = orig.group ? `${orig.category}/${orig.group.replace(/ \/ /g, "/")}` : orig.category;
  const save = async (args) => {
    setBusy(true); setError(null);
    try {
      const r = await api("model_arrange", { id: m.id, ...args });
      close();
      await libraryChanged();
      const e = r.entry;
      toast(`${e.label} is in ${e.category}${e.group ? ` › ${e.group}` : ""}`, { ms: 5000, action: { label: "Go there", run: () => { location.hash = routeHash(placeRoute(e.game, e.category, e.group || undefined)); } } });
    } catch (e) {
      setBusy(false);
      setError(String(e.message || e));
    }
  };
  const submit = () => save({ name: name.trim() === orig.label ? "" : name.trim(), folder: folder.trim() === origFolder ? "" : folder.trim() });
  return html`<${Dialog} title="Rename or move" id="arrange-dialog" onSubmit=${submit} busy=${busy} error=${error} submitLabel=${busy ? "Saving…" : "Save"}>
    <p class="muted">Your own name and folder for <b>${m.stem}</b>. The game's files aren't changed: the choice is kept in Dark STL's settings,
      and follows the model into its package when it is imported.</p>
    <label class="field-block"><span>Name</span><input id="arrange-name" value=${name} disabled=${busy} onInput=${(e) => setName(e.target.value)} />
      <small class="muted">In the game: ${orig.label}</small></label>
    <label class="field-block"><span>Folder</span><input id="arrange-folder" list="arrange-places" value=${folder} disabled=${busy} onInput=${(e) => setFolder(e.target.value)}
        placeholder="Kind/Group, e.g. Bosses or Weapons/Long swords" />
      <datalist id="arrange-places">${placesOf(m.game).map((p) => html`<option key=${p} value=${p} />`)}</datalist>
      <small class="muted">A kind and a group in it, as Kind/Group; a new name makes a new folder. In the game: ${origFolder.replace("/", " › ")}</small></label>
    ${m.original ? html`<p><button type="button" class="link-btn" id="arrange-reset" disabled=${busy} onClick=${() => save({ name: "", folder: "" })}>Go back to the game's name and place</button></p>` : null}
  <//>`;
}

/** Rename one of a game's kinds or groups, or move it into another, for every model in it. */
function ArrangeFolder({ game, category, group }) {
  const here = group ? `${category}/${group.replace(/ \/ /g, "/")}` : category;
  const [to, setTo] = useState(here);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const save = async (value) => {
    setBusy(true); setError(null);
    try {
      const r = await api("folder_arrange", { game, category, group: group || "", to: value });
      close();
      await libraryChanged();
      const [kind, ...rest] = (r.to || "").split("/");
      location.hash = routeHash(r.to ? placeRoute(game, kind, rest.length ? rest.join(" / ") : undefined) : placeRoute(game));
      toast(r.to ? `Moved to ${r.to.replace(/\//g, " › ")}` : "Back to the game's own folders", { ms: 5000 });
    } catch (e) {
      setBusy(false);
      setError(String(e.message || e));
    }
  };
  return html`<${Dialog} title=${`Rename or move ${group || category}`} id="arrange-folder-dialog" onSubmit=${() => save(to.trim())} busy=${busy} error=${error} submitLabel=${busy ? "Saving…" : "Save"}>
    <p class="muted">Every model in ${group ? `${category} › ${group}` : category} goes to the folder named here (models you moved here by hand go with it).
      ${group ? "Kind/Group renames the group, or moves it into another kind." : "A new name renames the kind; Kind/Group makes it a group of another kind."}</p>
    <label class="field-block"><span>Folder</span><input id="arrange-folder-to" list="arrange-folder-places" value=${to} disabled=${busy} onInput=${(e) => setTo(e.target.value)} />
      <datalist id="arrange-folder-places">${placesOf(game).map((p) => html`<option key=${p} value=${p} />`)}</datalist></label>
    <p><button type="button" class="link-btn" id="arrange-folder-reset" disabled=${busy} onClick=${() => save("")}>Go back to the game's own folders for these models</button></p>
  <//>`;
}

/** Make one model of several (a character's face, body and hair): a configuration with this model as its base
 * and each model picked as a part, filed and named like any other model. */
function Combine({ model: base }) {
  const [q, setQ] = useState("");
  const [found, setFound] = useState(null);
  const [picked, setPicked] = useState([]); // the models picked, in that order
  const [name, setName] = useState(`${base.label} (combined)`);
  const [folder, setFolder] = useState(base.group ? `${base.category}/${base.group.replace(/ \/ /g, "/")}` : base.category);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [related, setRelated] = useState([]); // the models that go with it (its set, its character's parts): offered first
  useEffect(() => {
    let live = true;
    api("model_related", { id: base.id }).then((r) => live && setRelated(r.items.filter((i) => !i.configurable && i.game === base.game)), () => {});
    return () => { live = false; };
  }, [base.id]);
  useEffect(() => {
    let live = true;
    const t = setTimeout(() => {
      api("models_query", { game: base.game, q, limit: 80, related: false }).then((r) => live && setFound(r), (e) => live && setError(String(e.message || e)));
    }, 200);
    return () => { live = false; clearTimeout(t); };
  }, [q]);
  const isPicked = (i) => picked.some((p) => p.id === i.id);
  const toggle = (i) => setPicked(isPicked(i) ? picked.filter((p) => p.id !== i.id) : [...picked, i]);
  const words = q.toLowerCase().split(/\s+/).filter(Boolean);
  const first = related.filter((i) => words.every((w) => `${i.label} ${i.name} ${i.relation}`.toLowerCase().includes(w)));
  const items = [...first, ...(found?.items || []).filter((i) => i.id !== base.id && !i.configurable && !first.some((r) => r.id === i.id))];
  const submit = async () => {
    if (!picked.length) { setError("Choose the models to add to it first."); return; }
    const [category, ...rest] = folder.replace(/\\/g, "/").split("/").map((x) => x.trim()).filter(Boolean);
    const label = name.trim() || `${base.label} (combined)`;
    const configuration = { label, category: category || base.category, group: rest.join(" / "),
      slots: picked.map((p, n) => ({ id: `part${n + 1}`, label: p.label, required: false, default: "on",
        options: [{ id: "on", label: p.label, path: p.file }] })) };
    setBusy(true); setError(null);
    try {
      const r = await api("config_save", { base_id: base.id, configuration });
      close();
      await libraryChanged();
      location.hash = routeHash(`model:${r.id}`);
      toast(`${label} is saved with your models: its Configure tab turns a part off or adds another`, { ms: 6000 });
    } catch (e) {
      setBusy(false);
      setError(String(e.message || e));
    }
  };
  return html`<${Dialog} title=${`Combine ${base.label} with other models`} id="combine-dialog" onSubmit=${submit} busy=${busy} error=${error}
      submitLabel=${busy ? "Saving…" : picked.length ? `Combine ${picked.length + 1} models` : "Combine"}>
    <p class="muted">One model made of several, such as a character's face, body and hair. It is listed as a model of its own,
      made of <b>${base.label}</b> and the models you choose here, each in its place in the game. Nothing of the models themselves is changed.</p>
    <label class="field-block"><span>Find models of ${base.game}</span>
      <input type="search" id="combine-search" value=${q} disabled=${busy} placeholder="Part of a name: hair, c1100, body" onInput=${(e) => setQ(e.target.value)} /></label>
    <ul class="picker-list" id="combine-results" aria-label="Models">${items.map((i) => html`<li key=${i.id}>
      <label class=${isPicked(i) ? "picker-item selected" : "picker-item"} data-model=${i.stem}>
        <input type="checkbox" checked=${isPicked(i)} disabled=${busy} onChange=${() => toggle(i)} />
        <span>${i.label}${i.relation ? html` <span class="card-tag related-tag" title="It goes with this model">${i.relation}</span>` : null}<small class="muted">${i.category}${i.group ? ` › ${i.group}` : ""} · ${i.name}</small></span></label></li>`)}
      ${found && !items.length ? html`<li class="muted picker-empty">No models match.</li>` : null}</ul>
    ${picked.length ? html`<p id="combine-picked">With ${picked.map((p) => p.label).join(", ")}.</p>` : null}
    <label class="field-block"><span>Name</span><input id="combine-name" value=${name} disabled=${busy} onInput=${(e) => setName(e.target.value)} /></label>
    <label class="field-block"><span>Folder</span><input id="combine-folder" list="combine-places" value=${folder} disabled=${busy} onInput=${(e) => setFolder(e.target.value)}
        placeholder="Kind/Group, e.g. Characters/Bosses" />
      <datalist id="combine-places">${placesOf(base.game).map((p) => html`<option key=${p} value=${p} />`)}</datalist></label>
  <//>`;
}

/** The holder a newly attached model goes on: the first socket, else a hand (the right one first), else the origin. */
function firstHolder(sockets, bones) {
  if (sockets.length) return `socket:${sockets[0]}`;
  const hands = bones.filter((b) => /hand/i.test(b));
  const right = hands.find((b) => /(^|[^a-z])r(ight)?([^a-z]|$)|right/i.test(b));
  const pick = right || hands[0];
  return pick ? `bone:${pick}` : "";
}

/** Attach a model of the library to one of the open model's bones or sockets (a sword in a hand): it follows
 * the pose and is part of the model from then on. Kept in the library overlay; its place is set on the Pose tab. */
function Attach({ sid, game, model: base, items = [], bones = [], sockets = [] }) {
  const [q, setQ] = useState("");
  const [found, setFound] = useState(null);
  const [picked, setPicked] = useState(null);
  const [holder, setHolder] = useState(() => firstHolder(sockets, bones));
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  useEffect(() => {
    let live = true;
    const t = setTimeout(() => {
      api("models_query", { game, q, limit: 80 }).then((r) => live && setFound(r), (e) => live && setError(String(e.message || e)));
    }, 200);
    return () => { live = false; clearTimeout(t); };
  }, [q]);
  const list = (found?.items || []).filter((i) => i.id !== base?.id && !i.configurable);
  const submit = async () => {
    if (!picked) { setError("Choose the model to attach first."); return; }
    const [kind, ...rest] = holder.split(":");
    const name = rest.join(":");
    const place = { bone: kind === "bone" ? name : null, socket: kind === "socket" ? name : null, offset_mm: [0, 0, 0], rotate: [0, 0, 0], scale: 1 };
    setBusy(true); setError(null);
    try {
      await api("attach_save", { sid, items: [...items, { file: picked.file, label: picked.label, place }] });
      close();
      ui.set({ attachRev: (ui.get().attachRev || 0) + 1 });
      toast(`${picked.label} is attached: the Pose tab moves, turns and sizes it`, { ms: 5000 });
    } catch (e) {
      setBusy(false);
      setError(String(e.message || e));
    }
  };
  return html`<${Dialog} title=${`Attach a model to ${base?.label || "this model"}`} id="attach-dialog" onSubmit=${submit} busy=${busy} error=${error}
      submitLabel=${busy ? "Attaching…" : picked ? `Attach ${picked.label}` : "Attach"}>
    <p class="muted">A weapon in a hand, a shield on an arm: the model you choose goes on a bone or socket of this one, follows
      its pose, and goes through Mesh, Displace and Export with it. Nothing of either model's files is changed.</p>
    <label class="field-block"><span>Find models of ${game}</span>
      <input type="search" id="attach-search" value=${q} disabled=${busy} placeholder="Part of a name: sword, shield, wp_a" onInput=${(e) => setQ(e.target.value)} /></label>
    <ul class="picker-list" id="attach-results" aria-label="Models">${list.map((i) => html`<li key=${i.id}>
      <label class=${picked?.id === i.id ? "picker-item selected" : "picker-item"} data-model=${i.stem}>
        <input type="radio" name="attach-pick" checked=${picked?.id === i.id} disabled=${busy} onChange=${() => setPicked(i)} />
        <span>${i.label}<small class="muted">${i.category}${i.group ? ` › ${i.group}` : ""} · ${i.name}</small></span></label></li>`)}
      ${found && !list.length ? html`<li class="muted picker-empty">No models match.</li>` : null}</ul>
    <label class="field-block" title="Where it goes: it follows that bone (or socket) through every pose. Sockets are the points the game fits parts to."><span>Held by</span>
      <select id="attach-dialog-holder" value=${holder} disabled=${busy} onChange=${(e) => setHolder(e.target.value)}>
        <option value="">The model's origin</option>
        ${sockets.length ? html`<optgroup label="Sockets">${sockets.map((n) => html`<option key=${n} value=${`socket:${n}`}>${n}</option>`)}</optgroup>` : null}
        ${bones.length ? html`<optgroup label="Bones">${bones.map((n) => html`<option key=${n} value=${`bone:${n}`}>${n}</option>`)}</optgroup>` : null}
      </select></label>
  <//>`;
}

export function Dialogs() {
  const dialog = useStore(ui, (s) => s.dialog);
  if (!dialog) return null;
  if (dialog.type === "add-folder") return html`<${AddFolder} game=${dialog.game} path=${dialog.path} collected=${!!dialog.collected} />`;
  if (dialog.type === "change-game") return html`<${ChangeGame} key=${dialog.path} path=${dialog.path} game=${dialog.game} />`;
  if (dialog.type === "folder-check") return html`<${FolderCheck} key=${dialog.path} path=${dialog.path} game=${dialog.game} />`;
  if (dialog.type === "open-file") return html`<${OpenFile} tab=${dialog.tab} />`;
  if (dialog.type === "confirm") return html`<${ConfirmDialog} ...${dialog} />`;
  if (dialog.type === "keys") return html`<${KeysDialog} keys=${dialog.keys} title=${dialog.title} />`;
  if (dialog.type === "collect") return html`<${Collect} ...${dialog} />`;
  if (dialog.type === "model-files") return html`<${ModelFiles} key=${dialog.model.id} model=${dialog.model} variant=${dialog.variant} />`;
  if (dialog.type === "arrange") return html`<${Arrange} key=${dialog.model.id} model=${dialog.model} />`;
  if (dialog.type === "combine") return html`<${Combine} key=${dialog.model.id} model=${dialog.model} />`;
  if (dialog.type === "attach") return html`<${Attach} key=${dialog.sid} ...${dialog} />`;
  if (dialog.type === "arrange-folder") return html`<${ArrangeFolder} key=${`${dialog.category}/${dialog.group || ""}`} ...${dialog} />`;
  if (dialog.type === "texture-picker") return html`<${TexturePicker} key=${`${dialog.sid}:${dialog.material}:${dialog.role}`} ...${dialog} />`;
  if (dialog.type === "unpack") return html`<${Unpack} key=${dialog.path} path=${dialog.path} game=${dialog.game} added=${dialog.added} />`;
  if (dialog.type === "collection-add") return html`<${CollectionAdd} models=${dialog.models} />`;
  if (dialog.type === "collection-name") return html`<${CollectionName} collection=${dialog.collection} models=${dialog.models} />`;
  if (dialog.type === "tag") return html`<${TagDialog} models=${dialog.models} />`;
  return null;
}
