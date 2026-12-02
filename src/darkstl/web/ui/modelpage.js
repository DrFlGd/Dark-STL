// A model's own page (model:<id>[@<variant>]): the 3D view with its textures,
// and the inspector's Model (parts, options, size, file), Textures (every texture,
// and the normal maps cleaned up and upsampled for displacement, before and after),
// Pose (an animation and a frame to hold the model in, bones turned on top, saved poses, models
// attached to a bone), Clean (parts left out, hidden parts and faces,
// thin sheets and faces picked in the 3D view removed, repairs, print height and placement: clean.js), Mesh (step 1: the vertices
// evened out to a count), Displace (step 2: the vertices pushed by the textures'
// detail) and Export (a file, or a GLB handed to Model Workshop, which makes it watertight, cuts it into pieces and
// paints it for printing: Dark STL's own Finish and Cut tabs moved there in 0.55.0) tabs. A file holding several
// models (a weapon and its sheath) gets a switch between them in the command bar. A configurable model (a weapon and the parts that
// fit it) has a Configure tab first, to choose its parts (configure.js).
import { html, useState, useEffect, useLayoutEffect, useRef, useMemo } from "../lib/html.js";
import { useStore } from "../lib/store.js";
import { ui, setPref, resolvedTheme, rememberOpened, browsedIds } from "./state.js";
import { routeHash, placeRoute, modelOf } from "./context.js";
import { Icon } from "./icons.js";
import { collectModelItem, modelFilesItem, redrawModelItem, arrangeModel, combineModels } from "./games.js";
import { markItems, Related } from "./organise.js";
import { api, binUrl, info, plural, bytesText, followJob, stopJob, toast, showInFolder, pickFolder, pickFile, showError, errorDetails } from "./api.js";
import { PeekBanner } from "./opengame.js";
import { FixButton } from "./fixes.js";
import { CommandBar } from "./layout.js";
import { openMenu, usePageKeys } from "./actions.js";
import { Inspector, useWidth } from "./inspector.js";
import { Viewer, THICKNESS_COLORS, addTurn } from "../viewer.js";
import { ConfigureTab } from "./configure.js";
import { CleanTab, cleanId } from "./clean.js";

const ENHANCE = { target_vertices: 1_000_000, method: "subdivide", smooth: true, source: "normal", strength: 1, height_range_mm: 1,
  green: "auto", detail_fraction: 0.0625, max_displacement_mm: 0, integration: "mesh", edge_keeping: 0, deblock: "off", edge_smoothing: 1,
  upsample: "off", upsample_factor: 0, ai_model: "", deblock_model: "", edge_hints: false, albedo_detail_mm: 0, detail_normals: false, detail_strength: 1,
  thin_parts: true, thin_room: 0.8 };
const IMAGE_PATTERN = "Images (*.png;*.tga;*.tif;*.tiff;*.dds;*.jpg;*.jpeg;*.webp;*.bmp)";
const EXPORT = { format: ".stl", units: "mm", textures: true, folder: "", painterAnimations: true };
const VIEW = { shading: "textured", edges: false, print_height_mm: 0, min_wall_mm: 0.8 };
/** A material's texture roles, as the Materials list names them. */
const ROLES = [["albedo", "Colour"], ["normal", "Normals"], ["height", "Height"]];
const KEEP_PLANS = 20; // models whose clean-up steps are remembered
const KEEP_MESHES = 4; // built meshes a model page keeps (on the graphics card) to show again at once
const UNITS = [["mm", "Millimetres (game metres × 1000)"], ["cm", "Centimetres"], ["m", "Metres (the game's own units)"], ["in", "Inches"]];
/** The least room the 3D view gets beside the inspector, and the inspector's rail. */
const STAGE = 440, RAIL = 64;
/** The inspector's groups, in the order the work happens: what the model is, what's done to it, what comes out. */
const GROUP = { model: "Model", edit: "Edit", out: "Export" };
/** The models the 3D view's Show picker chooses between, as the tabs name them. */
const WHICH = { original: "Original", enhanced: "Enhanced" };
/** The footer under the 3D view keeps every view button in one row from this width (about a 1440 px window with the
 *  game's tree folded); narrower, they fold into one menu so the footer stays one row. */
const BAR_ROOM = 1040;

const msg = (e) => String(e?.message || e);
const num = (n) => Math.round(n).toLocaleString();
const mm = (v) => (v >= 100 ? Math.round(v) : v >= 10 ? v.toFixed(1) : v.toFixed(2));
const sizeText = (s) => (s ? `${mm(s[0])} × ${mm(s[1])} × ${mm(s[2])} mm` : "");
const variantName = (v) => (v || "").replace(/\.(flver|flv)$/i, "");
/** Beside a length in print millimetres, the game's own, muted, while the Clean tab scales the model (`scale`: print mm per game mm). */
const gameMm = (v, scale) => (Math.abs((scale || 1) - 1) > 1e-6 ? html` <small class="muted game-mm" title="In the game, before the Clean tab scaled the model">(game ${mm(v / scale)} mm)</small>` : null);
/** Where new vertices will be on average, for a mesh of `area` m² with `n` vertices: equilateral triangles, about 2 per vertex. */
const spacingMm = (area, n) => (area > 0 && n > 0 ? Math.sqrt((2 * area) / (Math.sqrt(3) * n)) * 1000 : 0);

/** The parts, options, pose (an animation's frame, the bones turned on top of it, where the attached models
 *  sit) and clean-up (Clean tab) as the mesh commands take them, JSON and in a URL. A URL names the clean-up
 *  list by the page's name for it (cleanId), which the JSON sent before it gave the engine. */
function meshArgs(m, off, flags, pose, bones = null, places = null, clean = null) {
  const parts = off.size ? m.parts.map((_, i) => i).filter((i) => !off.has(i)) : null;
  const p = pose ? [pose.anim, pose.frame] : null;
  const b = bones && Object.keys(bones).length ? sortedBones(bones) : null;
  const a = places && Object.keys(places).length ? places : null;
  const c = cleanId(clean);
  return {
    json: { parts, flags, pose: p, bones: b, attach: a, ...(c ? { clean, clean_id: c } : {}) },
    url: { parts: parts ? parts.join(",") : "all", flags: Object.entries(flags).map(([k, v]) => `${k}:${v ? 1 : 0}`).join(","), pose: p ? `${p[0]}@${p[1]}` : "",
      bones: b ? JSON.stringify(b) : "", attach: a ? JSON.stringify(a) : "", ...(c ? { clean: c } : {}) },
    key: JSON.stringify([parts, flags, p, b, a, c || null]),
  };
}
/** Bone turns in name order, as the engine records them (so a key made of them is the same either way). */
const sortedBones = (bones) => Object.fromEntries(Object.keys(bones).sort().map((k) => [k, bones[k].map(Number)]));
/** Where an attached model sits, as the engine writes it (the same keys in the same order). */
const placeOf = (p = {}) => ({ bone: p.bone || null, socket: p.socket || null, offset_mm: (p.offset_mm || [0, 0, 0]).map(Number),
  rotate: (p.rotate || [0, 0, 0]).map(Number), scale: p.scale == null ? 1 : Number(p.scale) });
const savedPlaces = (m) => Object.fromEntries((m.attachments || []).map((a) => [a.id, placeOf(a.place)]));
/** The pose as part of a file name: a000_003000_f12, a saved pose's name, _posed for bones turned. */
const poseSuffix = (pose, posed) => (posed?.name ? `_${posed.name.replace(/[^\w\-]+/g, "_").replace(/^_+|_+$/g, "")}`
  : `${pose ? `_${pose.anim}_f${pose.frame}` : ""}${posed && Object.keys(posed.bones || {}).length ? "_posed" : ""}`);
/** What the pose shown is called under the 3D view: a saved pose's name, or the animation's frame, and the bones turned. */
function poseLabel(posed) {
  const turned = Object.keys(posed?.bones || {}).length;
  const shown = posed?.name || (posed?.pose ? `${posed.pose.anim} frame ${posed.pose.frame}` : "");
  return `${shown}${turned ? `${shown ? ", " : ""}${plural(turned, "bone")} turned` : ""}`;
}

/** Opens a tab of the model page's inspector (the Next strip, links between tabs); `focus`: a box in it to put the keyboard on. */
export const goTab = (tab, focus) => ui.set({ inspectorAsk: { page: "model", tab, ...(focus ? { focus } : {}) } });

/** Whether a tab's explanation is open: open until the tab's job has run once, then closed, or as the user last left it. */
function useTip(tab) {
  const v = useStore(ui, (s) => (s.tipsOpen || {})[tab]);
  return v == null ? true : !!v;
}
const setTip = (tab, open) => setPref({ tipsOpen: { ...(ui.get().tipsOpen || {}), [tab]: open } });
/** A tab's job has run: its explanation folds away the first time (a choice the user made stays). */
export const ranTab = (tab) => { if ((ui.get().tipsOpen || {})[tab] == null) setTip(tab, false); };

/** A tab's explanation: its first sentence (`summary`) always shown, the rest folded away once the tab's job has run. */
export function Tip({ tab, summary, children }) {
  const open = useTip(tab);
  return html`<details class="tip" id=${`tip-${tab}`} data-tip=${tab} open=${open}
    onToggle=${(e) => { if (e.currentTarget.open !== open) setTip(tab, e.currentTarget.open); }}>
    <summary>${summary}</summary><p class="muted">${children}</p></details>`;
}

/** ⓘ beside a tab's heading: shows (or hides again) the tab's explanation. */
export function TipButton({ tab }) {
  const open = useTip(tab);
  const say = open ? "Hide the explanation" : "What this does";
  return html`<button type="button" class="ghost tip-btn" id=${`tip-btn-${tab}`} aria-pressed=${open ? "true" : "false"} aria-controls=${`tip-${tab}`}
    title=${say} aria-label=${say} onClick=${() => setTip(tab, !open)}>${Icon.info(14)}</button>`;
}

/** What to do next, under a tab's result: buttons that open the next tab (`tab`) or do something (`run`); the first is the main one. */
export function NextStep({ id, steps, children }) {
  return html`<div class="next-step" id=${id} role="group" aria-label="Next">
    <span class="next-label">Next</span>
    ${steps.map((st, i) => html`<button type="button" key=${st.id || st.tab} id=${st.id || null} data-next=${st.tab || null}
      class=${i === 0 && !st.ghost ? "primary compact" : "ghost compact"} title=${st.title || null} disabled=${!!st.disabled}
      onClick=${st.run || (() => goTab(st.tab))}>${st.icon && Icon[st.icon] ? Icon[st.icon](14) : null}${st.label}${st.tab ? " ›" : ""}</button>`)}
    ${children || null}</div>`;
}

/** Puts the keyboard on the 3D view's Show picker (the one place the model worked on is chosen) and makes it flash, so it's found. */
function focusPicker(e) {
  e?.preventDefault();
  const seg = document.getElementById("show-which");
  if (!seg) return;
  (seg.querySelector('[aria-pressed="true"]') || seg.querySelector("button:not(:disabled)"))?.focus();
  seg.classList.remove("flash");
  void seg.offsetWidth; // so the flash starts again
  seg.classList.add("flash");
  clearTimeout(focusPicker.timer);
  focusPicker.timer = setTimeout(() => seg.classList.remove("flash"), 1400);
}

/** "Working on: Enhanced · change": a tab works on the model the 3D view shows, chosen with its Show picker under the view. */
function WorkingOn({ id, which, note }) {
  return html`<p class="working-on" id=${id} data-which=${which}><span class="muted">Working on:</span> <b>${WHICH[which]}</b>
    <span class="muted"> · </span><a href="#" class="working-change" title="Choose the model with the Show buttons under the 3D view" onClick=${focusPicker}>change</a>
    ${note ? html`<small class="muted">${note}</small>` : null}</p>`;
}

export function ModelPage({ route }) {
  const { id, variant } = modelOf(route);
  const [m, setM] = useState(null);
  const [error, setError] = useState("");
  // a configurable model: the part chosen in each slot, kept per model (see ConfigureTab)
  const choices = useStore(ui, (st) => (st.configChoices || {})[id] || null);
  const choicesKey = JSON.stringify(choices);
  const rev = useStore(ui, (st) => st.configRev);
  const libRev = useStore(ui, (st) => st.libRev); // renamed or moved: the same model, under its new name
  const attachRev = useStore(ui, (st) => st.attachRev); // a model attached to it or taken off: open it again
  const [switching, setSwitching] = useState(false);
  const [retry, setRetry] = useState(0); // opened again after a fix (the Oodle DLL chosen, say)
  useEffect(() => {
    let live = true;
    setSwitching(true);
    api("model_open", { id, variant, choices }).then((v) => { if (live) { setM(v); setError(""); setSwitching(false); } },
      (e) => { if (live) { setError(e); setSwitching(false); } });
    return () => { live = false; };
  }, [id, variant, choicesKey, rev, libRev, attachRev, retry]);
  // a configurable model opens on its Configure tab
  useEffect(() => { if (m?.configuration && m.id === id) ui.set({ inspectorAsk: { page: "model", tab: "configure" } }); }, [m?.id, !!m?.configuration]);
  const entry = m?.entry;
  useEffect(() => { if (entry?.id || m?.id === id) rememberOpened(entry?.id || id); }, [entry?.id, m?.id]);
  const placeKey = entry ? JSON.stringify([entry.game, entry.category, entry.group]) : null;
  useEffect(() => {
    ui.set({ modelPlace: entry ? { game: entry.game, category: entry.category, group: entry.group } : null });
    return () => ui.set({ modelPlace: null, texturePreview: null });
  }, [placeKey]);
  const back = () => (history.length > 1 ? history.back() : (location.hash = entry ? routeHash(placeRoute(entry.game, entry.category)) : "#/"));
  const bar = { id: "mp-head", back: { id: "mp-back", run: back } };
  if (error) return html`<${ModelError} id=${id} variant=${variant} error=${error} bar=${bar} back=${back} retry=${() => { setError(""); setRetry((n) => n + 1); }} />`;
  if (!m) return html`<${CommandBar} ...${bar} title="" /><div class="pages"><p class="muted" id="model-opening">Opening the model…</p></div>`;
  const up = m.peek ? [[`From ${m.peek.game}`, "#/"]] : entry ? [[entry.game, routeHash(placeRoute(entry.game))], [entry.category, routeHash(placeRoute(entry.game, entry.category))],
    ...(entry.group ? [[entry.group, routeHash(placeRoute(entry.game, entry.category, entry.group))]] : [])]
    : [[m.opened_game ? `Opened file · ${m.opened_game}` : "Opened file", "#/"]];
  const fileName = m.file.split(/[\\/]/).pop();
  const pick = (v) => { location.hash = routeHash(`model:${m.id}@${encodeURIComponent(v)}`); };
  const more = [
    { id: "show", label: "Show in folder", icon: "folder", run: () => showInFolder(m.file) },
    { id: "copy-path", label: "Copy file path", icon: "copy", run: () => navigator.clipboard?.writeText(m.file).then(() => toast("Copied the file's path")) },
    { sep: true },
    collectModelItem({ id: m.id, file: m.file, label: entry?.label || m.name, category: entry?.category, group: entry?.group }, entry?.game),
    modelFilesItem({ id: m.id, label: entry?.label || m.name }, m.variant),
    redrawModelItem(m),
    { sep: true },
    { id: "open-file", label: "Open another model…", icon: "file", run: () => ui.set({ dialog: { type: "open-file" } }) },
    { id: "keys", label: "Keys…", sub: "PageUp and PageDown for the next model, 1 – 9 for the panels (or press ?)",
      run: () => ui.set({ dialog: { type: "keys", title: "Keys on a model's page", keys: MODEL_KEYS } }) },
    ...(entry ? [{ sep: true }, ...markItems(entry)] : []),
    ...(entry && !m.configuration ? [{ sep: true },
      { id: "arrange", label: "Rename or move…", sub: "its in-game name, a folder of your own", icon: "edit", run: () => arrangeModel(entry) },
      { id: "combine", label: "Combine with other models…", sub: "face, body and hair as one model", icon: "box", run: () => combineModels(entry) },
      { id: "make-configurable", label: "Make configurable…", icon: "box", run: () => makeConfigurable(m, entry) }] : []),
  ];
  return html`<${CommandBar} ...${bar} up=${up.filter(([, href]) => href)} title=${html`<h1 id="mp-name" title=${entry?.label || m.name}>${entry?.label || m.name}</h1>`}
      count=${html`<span class="page-count" id="mp-count" title=${m.file}>${fileName}</span>${entry?.starred ? html`<span class="card-star mp-star" title="Starred">${Icon.star(13, true)}</span>` : null}`}
      tools=${m.variants.length > 1 ? html`<label class="variant-pick" title="This file holds several models, such as a weapon and its sheath">
        <span class="visually-hidden">Model in this file</span>
        <select id="variant-select" class="compact" value=${m.variant} onChange=${(e) => pick(e.target.value)}>
          ${m.variants.map((v) => html`<option key=${v} value=${v}>${variantName(v)}</option>`)}</select></label>` : null}
      more=${{ id: "mp-more", items: more }} />
    ${m.peek ? html`<${PeekBanner} peek=${m.peek} model=${{ id: m.id, label: entry?.label || m.name, category: entry?.category, group: entry?.group }} />` : null}
    <div class="model-page" id="model-page" data-model=${m.id}>
      <${Workspace} key=${m.sid} m=${m} variant=${variant} switching=${switching} />
    </div>`;
}

const KIND_TITLES = { needs_file: "It needs something of the game's own", encrypted: "It's encrypted", damaged: "Its file looks damaged",
  unsupported: "Dark STL doesn't read this yet", missing: "Its file isn't there any more", internal: "Dark STL ran into a problem" };

/** The page of a model that couldn't be opened: its name and place, what went wrong in words, and what can be done
 *  (the fix the error offers, open it again, export its files for a review, show it, copy the details). */
function ModelError({ id, variant, error, bar, back, retry }) {
  const [entry, setEntry] = useState(null);
  useEffect(() => { api("model_entry", { id }).then(setEntry, () => setEntry(null)); }, [id]);
  const text = msg(error);
  const label = entry?.label || entry?.name || "This model";
  const up = entry?.game ? [[entry.game, routeHash(placeRoute(entry.game))], ...(entry.category ? [[entry.category, routeHash(placeRoute(entry.game, entry.category))]] : [])] : [];
  const copy = async () => {
    try { await navigator.clipboard.writeText(errorDetails(error, `Opening ${label}${entry?.file ? ` (${entry.file})` : ""}`)); toast("Copied the details."); }
    catch { toast("Couldn't copy.", { error: true }); }
  };
  return html`<${CommandBar} ...${bar} up=${up} title=${html`<h1 id="mp-name">${label}</h1>`} />
    <div class="pages"><section class="model-error-card" id="model-error" role="alert" data-kind=${error?.kind || ""}>
      <h2>${KIND_TITLES[error?.kind] || `${label} couldn't be opened`}</h2>
      <p id="model-error-text">${text}</p>
      ${entry?.file ? html`<p class="muted note-path">${entry.file}</p>` : null}
      <div class="button-row">
        <${FixButton} fix=${error?.fix} after=${retry} about=${`Opening ${label}`} className="primary compact" id="model-error-fix" />
        <button type="button" class="ghost compact" id="model-error-retry" onClick=${retry}>Try again</button>
        <button type="button" class="ghost compact" id="model-error-files" title="A zip of its files and a report, to send for review"
          onClick=${() => modelFilesItem({ id, label }, variant).run()}>Export model files…</button>
        ${entry?.file ? html`<button type="button" class="ghost compact" id="model-error-show" onClick=${() => showInFolder(entry.file)}>Show in folder</button>` : null}
        <button type="button" class="ghost compact" id="model-error-copy" onClick=${copy}>Copy details</button>
        <button type="button" class="ghost compact" id="model-error-back" onClick=${back}>Back to the list</button>
      </div>
      ${error?.kind === "internal" ? html`<p class="muted">This is a problem in Dark STL, not in your files. A problem report (About › Diagnostics) with the model's files helps get it fixed.</p>`
        : ["format", "damaged", "unsupported"].includes(error?.kind) ? html`<p class="muted" id="model-error-hint">The file may be damaged (verify the game's files and Rescan), from another version
          of the game, or a kind Dark STL doesn't read yet. Export model files… makes a zip of its files and a report to send for a look.</p>` : null}
    </section></div>`;
}

/** A configuration of the model's own: the model as its base, no slots yet; it opens with the editor. */
async function makeConfigurable(m, entry) {
  try {
    const r = await api("config_save", { base_id: entry.id, configuration: { label: entry.label || m.name, slots: [] } });
    ui.set({ configEdit: r.id });
    location.hash = routeHash(`model:${r.id}`);
  } catch (e) { toast(msg(e), { error: true }); }
}

function Workspace({ m, variant, switching }) {
  const [off, setOff] = useState(() => new Set());
  const [flags, setFlags] = useState(() => Object.fromEntries(m.options.map((o) => [o.key, o.default])));
  const [stats, setStats] = useState(m.stats);
  const [result, setResult] = useState(m.enhanced ? { ...m.enhanced, rev: 1 } : null);
  const [resultKey, setResultKey] = useState(null);
  const [which, setWhich] = useState(m.enhanced ? "enhanced" : "original");
  // the pose shown: an animation's frame ({ anim, frame } or null for the bind pose), the bones turned on top
  // ({ name: [x, y, z] degrees }) and the saved pose's name while it is shown unchanged. Kept for the model
  // while the app runs, so opening it again (a model attached to it) shows the same pose.
  const [posed, setPosed] = useState(() => {
    const kept = (ui.get().poseNow || {})[m.id];
    return { pose: kept?.pose ?? null, bones: kept?.bones || {}, name: kept?.name || null };
  });
  const pose = posed.pose;
  const changePose = (patch) => setPosed((cur) => {
    const next = { pose: cur.pose, bones: cur.bones, ...patch, name: patch.name ?? null };
    ui.set({ poseNow: { ...(ui.get().poseNow || {}), [m.id]: next } });
    return next;
  });
  const setPose = (p) => changePose({ pose: p });
  // where each attached model sits (its bone, offset, turn, scale), as moved on the Pose tab
  const [places, setPlaces] = useState(() => savedPlaces(m));
  const [poseOpen, setPoseOpen] = useState(false); // the Pose tab is open: the bones show in the 3D view
  const [boneSel, setBoneSel] = useState(null);
  const [boneList, setBoneList] = useState(null); // { bones, skeleton } in the pose shown
  const [busy, setBusy] = useState(false); // the 3D view is fetching a mesh
  const [over, setOver] = useState({}); // material -> the detail texture chosen on the Displace tab ("" = none)
  const [strengths, setStrengthState] = useState({}); // material -> strength multiplier
  const strengthsNow = useRef({}); // the same, readable at once by a click that follows the change
  const setStrengths = (v) => { strengthsNow.current = v; setStrengthState(v); };
  const [run, setRun] = useState(null); // this page's job: { kind: "mesh" | "displace" | "upscale" | "clean" | "save", progress, message, job, stopping }
  const [bounds, setBounds] = useState(null); // { min, max } in millimetres of the model shown, which it is, its args' key
  const viewer = useRef(null);
  // the Clean tab's steps (kept per model), done on the model as built and posed before everything else
  const [clean, setCleanList] = useState(() => (ui.get().cleanPlans || {})[m.id] || []);
  const setClean = (list) => {
    setCleanList(list);
    const all = { ...(ui.get().cleanPlans || {}) };
    delete all[m.id];
    if (list.length) all[m.id] = list;
    const keys = Object.keys(all);
    for (const k of keys.slice(0, Math.max(0, keys.length - KEEP_PLANS))) delete all[k];
    setPref({ cleanPlans: all });
  };
  const saved = useStore(ui, (st) => st.enhance);
  const s = { ...ENHANCE, ...(saved || {}) };
  const set = (patch) => setPref({ enhance: { ...s, ...patch } });
  const args = meshArgs(m, off, flags, pose, posed.bones, m.attachments?.length ? places : null, clean);
  // the engine keeps a few models open; if this one was let go, open it again and retry
  const call = async (cmd, a) => {
    try { return await api(cmd, a); } catch (e) {
      if (!/was closed/.test(msg(e))) throw e;
      await api("model_open", { id: m.id, variant });
      return api(cmd, a);
    }
  };
  // the model's size and counts with these parts, options, pose and clean-up, and what each clean-up step did
  // (`key`: the args they are for; `error` when the clean-up can't be done)
  useEffect(() => {
    if (args.key === meshArgs(m, new Set(), Object.fromEntries(m.options.map((o) => [o.key, o.default])), null, null,
      m.attachments?.length ? savedPlaces(m) : null, []).key) { setStats(m.stats); return; }
    let live = true;
    const key = args.key;
    call("model_stats", { sid: m.sid, ...args.json }).then((st) => { if (live) setStats({ ...st, key }); },
      (e) => { if (live) setStats((old) => ({ ...old, key, clean: null, error: msg(e) })); });
    return () => { live = false; };
  }, [args.key]);
  // the bones where the pose puts them (and the Clean tab's transform moves them), while the Pose tab is open
  const poseKey = JSON.stringify([args.json.pose, args.json.bones, args.json.clean_id || null]);
  useEffect(() => {
    if (!poseOpen || !m.bones) return;
    let live = true;
    call("model_bones", { sid: m.sid, ...args.json }).then((r) => { if (live) setBoneList(r); }, () => {});
    return () => { live = false; };
  }, [poseOpen, poseKey, m.sid]);
  const showBones = useStore(ui, (st) => st.showBones) ?? true;
  const boneView = useMemo(() => {
    if (!poseOpen || !boneList?.bones?.length) return null;
    const turned = posed.bones || {};
    const list = boneList.bones.map((b, index) => ({ ...b, index, turned: !!turned[b.name] }))
      .filter((b) => b.name === boneSel || (showBones && (b.used || b.turned)));
    return { list, chosen: boneSel };
  }, [poseOpen, boneList, boneSel, showBones, posed.bones]);
  const turnBone = (name, drag) => {
    const b = boneList?.bones?.find((x) => x.name === name);
    const bones = { ...(posed.bones || {}), [name]: addTurn(posed.bones?.[name], drag, b?.flip) };
    if (bones[name].every((a) => Math.abs(a) < 1e-3)) delete bones[name];
    changePose({ bones });
  };
  /** Print millimetres for each game millimetre (the Clean tab's print height or scale), for the readouts. */
  const printScale = stats?.key === args.key && stats.clean ? stats.clean.scale || 1 : 1;
  const box = useRef(null);
  const room = useWidth(box);
  const paneW = Math.max(260, Math.min(520, ui.get().inspectorWidth || 360));
  const crowded = !!room && room - paneW - RAIL < STAGE;
  const enhanced = (r) => { setResult({ ...r, rev: (result?.rev || 0) + 1 }); setResultKey(args.key); setWhich("enhanced"); };
  const detailOf = (mat, i) => (i in over ? over[i] : (s.source === "height" ? mat.height : mat.normal) || "");
  // the settings as stored now, as the engine takes them: a number typed and then a button clicked
  // straight away is saved (on blur) just before the click, before the tab has drawn it again
  const sendSettings = () => {
    const now = { ...ENHANCE, ...(ui.get().enhance || {}) };
    return { ...now, max_displacement_mm: now.max_displacement_mm || null, imported_maps: (ui.get().imports || {})[m.id] || {},
      texture_overrides: Object.fromEntries(m.materials.map((mat, i) => [i, detailOf(mat, i)])), material_strength: strengthsNow.current };
  };
  const name = m.entry?.label || variantName(m.variant) || m.name;
  const follow = async (kind, start, label) => {
    setRun({ kind, progress: 0, message: "Starting" });
    try {
      const { job } = await start();
      setRun({ kind, progress: 0, message: "Starting", job });
      return await followJob(job, label, (j) => setRun({ kind, progress: j.progress, message: j.message, job, stopping: j.stopping }));
    } finally { setRun(null); }
  };
  /** Step 1 alone ("mesh"), or step 2 after it ("both"); the result is shown as the enhanced model. */
  const generate = async (step) => {
    const r = await follow(step === "mesh" ? "mesh" : "displace", () => call("enhance", { sid: m.sid, ...args.json, settings: sendSettings(), step }),
      `${step === "mesh" ? "Evening out" : "Displacing"} ${name}`);
    enhanced(r);
    ranTab(step === "mesh" ? "mesh" : "displace");
    return r;
  };
  /** The Textures tab's step: the normal maps cleaned up and upsampled as the texture settings ask. */
  const upscale = (keys) => follow("upscale", () => call("texture_upscale", { sid: m.sid, ...args.json, settings: sendSettings(), ...(keys ? { keys } : {}) }), `Upscaling ${name}'s textures`);
  const shared = { m, args, stats, s, set, run, setRun, call, sendSettings, printScale };
  // saved variations: enhanced models kept with the model under a name, and what they were made with
  const [vars, setVars] = useState(null); // { items, folder } or { why } when this model can't keep any
  useEffect(() => {
    let live = true;
    call("variations", { sid: m.sid }).then((r) => live && setVars(r), () => live && setVars(null));
    return () => { live = false; };
  }, [m.sid]);
  const listed = (items) => setVars((v) => ({ ...(v || {}), items }));
  const meshKeyOf = (mesh) => JSON.stringify([mesh?.parts ?? null, mesh?.flags || {}, mesh?.pose ?? null,
    mesh?.bones && Object.keys(mesh.bones).length ? sortedBones(mesh.bones) : null,
    mesh?.attach && Object.keys(mesh.attach).length ? Object.fromEntries(Object.entries(mesh.attach).map(([k, v]) => [k, placeOf(v)])) : null,
    cleanId(mesh?.clean) || null]);
  const variation = {
    vars,
    save: async (label) => {
      const r = await follow("save", () => call("variation_save", { sid: m.sid, name: label }), `Saving ${label || "the variation"}`);
      listed(r.items);
      setResult((x) => (x ? { ...x, variation: r.variation.id } : x));
      return r;
    },
    /** Show it as the enhanced model (made with its own parts, options and pose, which may differ from those chosen). */
    show: async (v) => {
      const r = await call("variation_open", { sid: m.sid, id: v.id });
      setResult({ ...r, rev: (result?.rev || 0) + 1 });
      setResultKey(meshKeyOf(v.mesh));
      setWhich("enhanced");
      return r;
    },
    /** Its settings, parts, options and pose chosen again, to start from them. */
    useSettings: (v) => {
      const st = v.settings || {};
      const known = Object.fromEntries(Object.keys(ENHANCE).filter((k) => k in st).map((k) => [k, st[k] ?? ENHANCE[k]]));
      setPref({ enhance: { ...s, ...known, max_displacement_mm: st.max_displacement_mm || 0 } });
      if (st.texture_overrides) setOver(Object.fromEntries(Object.entries(st.texture_overrides).map(([k, x]) => [k, x || ""])));
      setStrengths({ ...(st.material_strength || {}) });
      if (st.imported_maps && Object.keys(st.imported_maps).length) setPref({ imports: { ...(ui.get().imports || {}), [m.id]: st.imported_maps } });
      const mesh = v.mesh || {};
      setOff(new Set(mesh.parts ? m.parts.map((_, i) => i).filter((i) => !mesh.parts.includes(i)) : []));
      setFlags({ ...Object.fromEntries(m.options.map((o) => [o.key, o.default])), ...(mesh.flags || {}) });
      changePose({ pose: mesh.pose ? { anim: mesh.pose[0], frame: mesh.pose[1] } : null, bones: mesh.bones || {} });
      if (mesh.attach) setPlaces({ ...places, ...Object.fromEntries(Object.entries(mesh.attach).filter(([k]) => k in places).map(([k, v]) => [k, placeOf(v)])) });
      setClean(Array.isArray(mesh.clean) ? mesh.clean : []);
      toast(`Set to what ${v.name} was made with: change what you like and generate again`, { ms: 5000 });
    },
    rename: async (v, label) => listed((await call("variation_rename", { sid: m.sid, id: v.id, name: label })).items),
    remove: (v) => ui.set({ dialog: { type: "confirm", title: `Delete ${v.name}?`, button: "Delete",
      text: `Its mesh and picture are deleted from ${m.entry?.label || m.name}'s package folder. The model itself, and the enhanced model shown now, stay.`,
      run: async () => {
        listed((await call("variation_delete", { sid: m.sid, id: v.id })).items);
        setResult((x) => (x && x.variation === v.id ? { ...x, variation: null } : x));
      } } }),
  };
  const tabs = [
      ...(m.configuration ? [{ id: "configure", label: "Configure", icon: "layers", group: GROUP.model, body: html`<${ConfigureTab} m=${m} switching=${switching} />` }]
        : m.configurable_as?.length ? [{ id: "configure", label: "Configure", icon: "layers", group: GROUP.model, body: html`<${ConfigureLinks} m=${m} />` }] : []),
      { id: "model", label: "Model", icon: "box", group: GROUP.model, body: html`<${ModelTab} m=${m} off=${off} flags=${flags} setFlags=${setFlags} stats=${stats} printScale=${printScale} />` },
      { id: "textures", label: "Textures", icon: "image", group: GROUP.model, body: html`<${TexturesTab} ...${shared} over=${over} upscale=${upscale} />`,
        badge: !m.textures.length ? "No textures were found for this model" : m.missing_textures?.length ? `${plural(m.missing_textures.length, "texture")} it names weren't found` : null },
      ...(m.animated || m.posable || m.sockets?.length || m.attachments?.length ? [{ id: "pose", label: "Pose", icon: "play", group: GROUP.model,
        body: html`<${PoseTab} m=${m} posed=${posed} changePose=${changePose} busy=${busy} call=${call} args=${args} setOpen=${setPoseOpen}
          boneList=${boneList} boneSel=${boneSel} setBoneSel=${setBoneSel} places=${places} setPlaces=${setPlaces} />` }] : []),
      { id: "clean", label: "Clean", icon: "brush", group: GROUP.edit, body: html`<${CleanTab} m=${m} args=${args} stats=${stats} run=${run} setRun=${setRun} call=${call} follow=${follow}
        clean=${clean} setClean=${setClean} off=${off} setOff=${setOff} bounds=${bounds} viewer=${viewer} which=${which} setWhich=${setWhich} />` },
      { id: "mesh", label: "Mesh", icon: "grid", group: GROUP.edit, body: html`<${MeshTab} ...${shared} result=${result} generate=${generate} />` },
      { id: "displace", label: "Displace", icon: "stack", group: GROUP.edit, body: html`<${DisplaceTab} ...${shared} result=${result} stale=${!!result && !!resultKey && resultKey !== args.key}
        over=${over} setOver=${setOver} strengths=${strengths} setStrengths=${setStrengths} generate=${generate} variation=${variation} />` },
      { id: "export", label: "Export", icon: "download", group: GROUP.out, body: html`<${ExportTab} m=${m} args=${args} result=${result} which=${which} pose=${pose} posed=${posed} call=${call}
        stats=${stats} printScale=${printScale} run=${run} />` },
    ];
  usePageKeys((e) => modelKeys(e, { m, tabs, result, which, setWhich, viewer }));
  return html`<div class="model-workspace" ref=${box}>
    <section class="workspace-viewing-area">
      <${Stage} m=${m} variant=${variant} which=${which} setWhich=${setWhich} args=${args} result=${result} stats=${stats} posed=${posed} onBusy=${setBusy}
        viewer=${viewer} onBounds=${setBounds} boneView=${boneView} onBonePick=${setBoneSel} onBoneTurn=${turnBone}
        cleaned=${clean.length > 0} printScale=${printScale} />
    </section>
    <${Inspector} page="model" crowded=${crowded} label="Panels" tabs=${tabs} />
  </div>`;
}

export const MODEL_KEYS = [
  ["PageUp", "The model before this one in the list you opened it from"],
  ["PageDown", "The model after it"],
  ["1 – 9", "The panels, in their order (Model, Textures, Pose…)"],
  ["E", "Show the original or the enhanced model"],
  ["F", "Frame the model (the three-quarter view)"],
  ["T", "Look from the top; R from the front"],
  ["/", "Search"],
  ["?", "These keys"],
];

/** The model page's keys (MODEL_KEYS). */
function modelKeys(e, { m, tabs, result, which, setWhich, viewer }) {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const key = e.key;
  if (key === "PageUp" || key === "PageDown") {
    const ids = browsedIds();
    const at = ids.indexOf(m.entry?.id || m.id);
    if (at < 0) { toast("PageUp and PageDown go through the list a model was opened from: open one from a list first.", 5000); e.preventDefault(); return; }
    const next = ids[at + (key === "PageDown" ? 1 : -1)];
    e.preventDefault();
    if (next) location.hash = routeHash(`model:${next}`);
    else toast(key === "PageDown" ? "That was the last model in the list." : "That was the first model in the list.", 2500);
    return;
  }
  if (/^[1-9]$/.test(key)) {
    const tab = tabs[Number(key) - 1];
    if (tab) { e.preventDefault(); goTab(tab.id); }
    return;
  }
  const k = key.toLowerCase();
  if (k === "e") {
    if (!result) { toast("Enhance the model first (Mesh or Displace panel): then E shows the original or the enhanced model.", 4000); return; }
    setWhich(which === "enhanced" ? "original" : "enhanced");
  } else if (k === "f") viewer.current?.view("iso");
  else if (k === "t") viewer.current?.view("top");
  else if (k === "r") viewer.current?.view("front");
  else if (key === "?") ui.set({ dialog: { type: "keys", title: "Keys on a model's page", keys: MODEL_KEYS } });
}

/** The Configure tab of a model that configurable models are built on: open one to choose its parts. */
function ConfigureLinks({ m }) {
  return html`<div class="tab-pad" id="config-links"><section class="insp-section"><h3>Build one model</h3>
    <p class="muted">This model is part of ${m.configurable_as.length > 1 ? "these configurable models" : "a configurable model"}. Open it to choose its parts, and its skin where the game has them.</p>
    ${m.configurable_as.map((c) => html`<p key=${c.id}><button type="button" class="primary compact config-link" data-config=${c.id}
      onClick=${() => { location.hash = routeHash(`model:${c.id}`); }}>${Icon.layers(15)} ${c.label}</button></p>`)}
  </section></div>`;
}

/** The clean-up lists (by the page's name for them) sent to the engine since the page opened. */
const knownClean = new Set();

/** The 3D view: the model with its textures, clay or wireframe, its size, and the views. */
function Stage({ m, variant, which, setWhich, args, result, stats, posed, onBusy, viewer, onBounds, boneView, onBonePick, onBoneTurn,
  cleaned, printScale = 1 }) {
  const canvas = useRef(null);
  // the meshes shown lately, built, the newest last: showing the original and the enhanced model in
  // turn (or parts switched off and on again) doesn't fetch or build them again
  const kept = useRef(new Map());
  const shown = useRef(false);
  const view = { ...VIEW, ...(useStore(ui, (s) => s.view) || {}) };
  const [state, setState] = useState({ loading: true, error: null, size: null });
  useEffect(() => {
    const v = new Viewer(canvas.current);
    viewer.current = v;
    window.__viewer = v; // for tests
    const theme = () => v.setTheme(resolvedTheme() !== "light");
    theme();
    addEventListener("ds-theme", theme);
    return () => {
      removeEventListener("ds-theme", theme); v.dispose(); viewer.current = null;
      for (const b of kept.current.values()) b.dispose();
      kept.current.clear();
    };
  }, []);
  // each material's colour texture, for the textured view; or the Textures tab's chosen texture draped over the parts
  // that use it (drapeTargets), to see it on the model
  const texturePreview = useStore(ui, (s) => s.texturePreview);
  const draped = texturePreview?.sid === m.sid && m.textures.some((t) => t.key === texturePreview.key) ? texturePreview.key : "";
  const textures = useMemo(() => {
    const have = new Set(m.textures.map((t) => t.key));
    const on = draped ? drapeTargets(m, draped) : null;
    const out = {};
    m.materials.forEach((mat, i) => {
      const key = on?.has(i) ? draped : mat.albedo;
      if (key && have.has(key)) out[i] = binUrl("texture", { sid: m.sid, key, max: 2048 });
    });
    return out;
  }, [m.sid, draped]);
  const thick = view.shading === "thickness";
  /** The Thickness shading's wall and scale: the print height over the model's own height (game size if none). */
  const thickOpts = (header) => {
    const tall = header ? header.max[2] - header.min[2] : 0;
    return { wall: view.min_wall_mm > 0 ? view.min_wall_mm : 0.8, scale: view.print_height_mm > 0 && tall > 0 ? view.print_height_mm / tall : 1 };
  };
  const key = JSON.stringify([which, which === "enhanced" ? result?.id || result?.rev : args.key, thick]);
  useEffect(() => {
    let live = true;
    (async () => {
      let built = kept.current.get(key);
      kept.current.delete(key);
      if (!built) {
        setState((s) => ({ ...s, loading: true, error: null }));
        onBusy?.(true);
        const url = () => binUrl("model_mesh", { sid: m.sid, which, uv: 1, thickness: thick ? 1 : 0, ...args.url });
        // the engine let the model go (opened again), or doesn't know the clean-up list named in the address yet
        // (sent to it, then asked again)
        if (args.json.clean_id && !knownClean.has(args.json.clean_id)) { // named in the address: the engine gets it first
          await api("clean_check", { sid: m.sid, ...args.json }).catch(() => {});
          knownClean.add(args.json.clean_id);
        }
        let res;
        for (let tries = 0; ; tries++) {
          res = await fetch(url());
          if (res.status !== 400 || tries >= 2) break;
          const text = await res.text();
          if (/isn't known here yet/.test(text)) await api("clean_check", { sid: m.sid, ...args.json });
          else if (/was closed/.test(text)) {
            await api("model_open", { id: m.id, variant });
            if (which !== "original") { setWhich("original"); return; }
          } else throw new Error(text);
        }
        if (!res.ok) throw new Error(await res.text());
        const buf = await res.arrayBuffer();
        if (!viewer.current) return;
        built = viewer.current.build(buf);
      }
      kept.current.set(key, built);
      for (const [k, b] of kept.current) {
        if (kept.current.size <= KEEP_MESHES) break;
        if (b === viewer.current?.shown) continue;
        kept.current.delete(k);
        b.dispose();
      }
      if (!live) return;
      // the camera stays where it is, unless the model is now a very different size (a print height set on the Clean tab)
      const before = viewer.current.shown?.header;
      const extent = (h) => Math.max(...h.max.map((x, i) => x - h.min[i]), 1e-6);
      const alike = !!before && extent(built.header) / extent(before) < 2 && extent(before) / extent(built.header) < 2;
      const size = viewer.current.show(built, { textures: view.shading === "textured" ? textures : null, wireframe: view.shading === "wire", keepView: shown.current && alike,
        thickness: thick ? thickOpts(built.header) : null });
      viewer.current.setEdges(view.edges);
      shown.current = true;
      onBounds?.({ min: built.header.min, max: built.header.max, which, args: args.key });
      setState({ loading: false, error: null, size, key, thin: viewer.current.thinShare, thinAt: view.print_height_mm });
      onBusy?.(false);
    })().catch((e) => { if (live) { setState({ loading: false, error: msg(e), size: null, key }); onBusy?.(false); } });
    return () => { live = false; };
  }, [key, view.shading, draped ? JSON.stringify(textures) : ""]);
  // the Pose tab's bones, over the model as the game has it
  const bonesNow = useRef(null);
  bonesNow.current = { onBonePick, onBoneTurn };
  useEffect(() => {
    const v = viewer.current;
    if (!v) return;
    v.onBonePick = (name) => bonesNow.current.onBonePick?.(name);
    v.onBoneTurn = (name, drag) => bonesNow.current.onBoneTurn?.(name, drag);
    v.setBones(boneView && which === "original" ? boneView.list : [], boneView?.chosen);
  }, [boneView, which, state.key]);
  // the Thickness shading recoloured at once for another print height or wall
  useEffect(() => {
    const v = viewer.current;
    if (!thick || !v?.shown?.thickness) return;
    const thin = v.setThickness(thickOpts(v.shown.header));
    setState((st) => ({ ...st, thin, thinAt: view.print_height_mm }));
  }, [view.print_height_mm, view.min_wall_mm]);
  const setView = (patch) => setPref({ view: { ...view, ...patch } });
  const edges = (on) => { setView({ edges: on }); viewer.current?.setEdges(on); };
  const seg = (id, label, options, value, onChange) => html`<div class="seg" role="group" aria-label=${label} id=${id}>${options.map(([k, l, title, disabled]) =>
    html`<button type="button" key=${k} data-value=${k} aria-pressed=${value === k ? "true" : "false"} title=${title || l} disabled=${!!disabled} onClick=${() => onChange(k)}>${l}</button>`)}</div>`;
  const size = state.size;
  const game = stats?.clean?.game_size_mm;
  const scaled = Math.abs(printScale - 1) > 1e-6 && !!game?.length;
  const noTextures = !Object.keys(textures).length;
  const shadings = [["textured", "Textured", noTextures ? "No colour textures were found for this model" : "With the game's colour textures"], ["clay", "Clay", "Plain grey, to see the shape"], ["wire", "Wireframe", "Every triangle's edges"],
    ["thickness", "Thickness", "Colours the model by how thick it is behind each point: red is thinner than the thinnest wall your printer makes at the size you print it"]];
  const cameras = [["iso", "3/4", "Three-quarter view"], ["top", "Top", "Looking down"], ["front", "Front", "From the front"]];
  // the footer stays one row: without room for every button, the view settings fold into one menu
  const barBox = useRef(null);
  const barWidth = useWidth(barBox);
  const roomy = barWidth ? barWidth >= BAR_ROOM : matchMedia(`(min-width: ${BAR_ROOM + 540}px)`).matches;
  const viewMenu = (e) => openMenu(e.currentTarget, [
    { head: "Shading" },
    ...shadings.map(([k, l, title]) => ({ id: `shading-${k}`, label: l, title, icon: view.shading === k ? "check" : null, run: () => setView({ shading: k }) })),
    { id: "edges", label: "Edges", title: "Show the triangles' sharp edges", icon: view.edges ? "check" : null, run: () => edges(!view.edges) },
    { sep: true }, { head: "Turn the view to" },
    ...cameras.map(([k, l, title]) => ({ id: `view-${k}`, label: l === "3/4" ? "Three-quarter" : l, title, run: () => viewer.current?.view(k) })),
  ]);
  const shadingName = (shadings.find(([k]) => k === view.shading) || shadings[0])[1];
  return html`<section class="mp-stage workspace-stage" id="workspace-stage" aria-label="3D view">
    <div class="stage-3d">
      <div class="stage-canvas" id="stage-canvas" data-loading=${state.loading || state.key !== key ? "1" : null} data-texture=${draped || null}>
        <canvas ref=${canvas} tabindex="0" aria-label="The model in 3D: drag to turn it, right-drag to move, wheel to zoom"></canvas>
        ${state.loading && !shown.current ? html`<div class="stage-note muted">Loading the model…</div>` : null}
        ${state.loading && shown.current && thick ? html`<div class="stage-note muted" id="thickness-measuring">Measuring how thick the model is…</div>` : null}
        ${thick ? html`<${ThicknessPanel} view=${view} setView=${setView} thin=${state.key === key ? state.thin : null} at=${state.thinAt}
          cleaned=${Math.abs(printScale - 1) > 1e-6} />` : null}
        ${state.error ? html`<div class="stage-note"><p class="warn-note" role="alert" id="stage-error">${state.error}</p></div>` : null}
        ${!state.loading && !state.error && size && !size.triangles ? html`<div class="stage-note muted">${cleaned ? "Nothing left to show: no parts are switched on, or the Clean tab's steps took everything off." : "No parts are switched on (Clean tab)."}</div>` : null}
      </div>
      <div class=${`stage-bar${roomy ? "" : " one-row"}`} id="stage-bar" ref=${barBox}>
        <span class="stage-what" id="stage-size" title=${`${size?.triangles ? `${sizeText([size.x, size.y, size.z])}, ${plural(size.triangles, "triangle")}` : sizeText(stats?.size_mm)}: width × depth × height, as exported in millimetres${scaled ? `; in the game ${sizeText(game)}` : ""}`}><span class="stage-dims">${size?.triangles ? sizeText([size.x, size.y, size.z]) : sizeText(stats?.size_mm)}</span>${scaled ? html`<span class="muted stage-game" id="stage-game" title="How tall it is in the game, before the Clean tab scaled it to print">\u00a0· game ${mm(game[2])} mm</span>` : null}${size?.triangles ? html`<span class="muted stage-tris" id="stage-tris">\u00a0· ${plural(size.triangles, "triangle")}</span>` : null}${poseLabel(posed) ? html`<span class="muted stage-pose" id="stage-pose" title="The pose shown (Pose tab)">\u00a0· ${poseLabel(posed)}</span>` : null}</span>
        ${m.notes.length ? html`<button type="button" class="chip-btn stage-notes" id="stage-notes" title=${m.notes.join("\n")}
          onClick=${() => { goTab("model"); setTimeout(() => document.getElementById("model-notes")?.scrollIntoView({ block: "start", behavior: "smooth" }), 250); }}>
          ${Icon.alert(13)} ${plural(m.notes.length, "note")}</button>` : null}
        <span class="stage-tools">
          ${seg("show-which", "Show", [["original", "Original", cleaned ? "The model as the game has it, cleaned up (Clean tab)" : "The model as the game has it"],
            ["enhanced", "Enhanced", result ? "The enhanced model (Mesh and Displace tabs)" : "Make it first (Mesh or Displace tab)", !result]], which, setWhich)}
          ${roomy ? html`${seg("shading", "Shading", shadings, view.shading, (v) => setView({ shading: v }))}
            <button type="button" class="ghost" id="edges-toggle" aria-pressed=${view.edges ? "true" : "false"} title="Show the triangles' sharp edges" onClick=${() => edges(!view.edges)}>Edges</button>
            ${seg("views", "View", cameras, null, (v) => viewer.current?.view(v))}`
          : html`<button type="button" class="ghost menu-btn" id="view-menu" aria-haspopup="menu" data-shading=${view.shading}
              aria-label="View" title=${`View: shading (now ${shadingName.toLowerCase()}${view.edges ? ", with edges" : ""}), edges, and turning the view to the front or top`}
              onClick=${viewMenu}>${Icon.eye(15)} ▾</button>`}
        </span>
      </div>
    </div>
  </section>`;
}

/** The Thickness shading's small panel over the 3D view: the print height and thinnest wall it measures against,
 *  what the colours mean, and how much of the model is too thin. */
function ThicknessPanel({ view, setView, thin, at, cleaned }) {
  const asIs = cleaned ? "the Clean tab's size" : "game size";
  const num = (e) => { const v = parseFloat(e.target.value); return Number.isFinite(v) && v > 0 ? v : 0; };
  const swatch = (c) => html`<span class="thick-swatch" style=${`background:${c}`}></span>`;
  return html`<div class="thickness-panel" id="thickness-panel" role="group" aria-label="Thickness">
    <label class="field-block" title=${`How tall you will print the model. Empty: ${cleaned ? "the size the Clean tab scaled it to" : "the size it is in the game, one game metre to 1000 mm"}.`}><span>Print height</span>
      <span class="field-row"><input type="number" id="print-height" min="0" step="10" placeholder=${asIs} value=${view.print_height_mm || ""}
        onChange=${(e) => setView({ print_height_mm: num(e) })} /><span class="muted unit">mm</span></span></label>
    <label class="field-block" title="The thinnest wall your printer makes well at that size (0.8 mm suits most resin and fine filament printers)."><span>Thinnest wall</span>
      <span class="field-row"><input type="number" id="min-wall" min="0.05" step="0.1" value=${view.min_wall_mm || 0.8}
        onChange=${(e) => setView({ min_wall_mm: num(e) || 0.8 })} /><span class="muted unit">mm</span></span></label>
    <ul class="thick-legend">
      <li>${swatch(THICKNESS_COLORS.thin)} Thinner than that, or a single sheet with no thickness (a cape, a banner)</li>
      <li>${swatch(THICKNESS_COLORS.near)} Up to twice as thick</li>
      <li>${swatch(THICKNESS_COLORS.fair)} Up to four times</li>
      <li>${swatch(THICKNESS_COLORS.thick)} Thick enough</li></ul>
    ${thin != null ? html`<small class="muted" id="thin-share">${thin > 0 ? `${(thin * 100).toFixed(thin < 0.1 ? 1 : 0)} % of the model's points are too thin` : "Nothing is too thin"}${at ? ` at ${Math.round(at)} mm tall` : ` at ${asIs}`}.</small>` : null}
  </div>`;
}

/** Model: its parts (left out or put back on the Clean tab), the importer's options, its size and its file. */
function ModelTab({ m, off, flags, setFlags, stats, printScale = 1 }) {
  const folder = m.file.slice(0, m.file.length - m.file.split(/[\\/]/).pop().length - 1);
  const game = stats?.clean?.game_size_mm;
  const scaled = Math.abs(printScale - 1) > 1e-6 && !!game?.length;
  return html`<div class="tab-pad" id="model-tab">
    <section class="insp-section" id="parts"><h3>Parts</h3>
      <ul class="ls-list part-list part-list-read">${m.parts.map((p, i) => html`<li class="part-row" key=${i} data-part=${i} data-on=${off.has(i) ? "0" : "1"}>
        <span class=${`part-name${off.has(i) ? " muted" : ""}`}>${p.name}<small class="muted">${m.materials[p.material]?.name || "?"} · ${plural(p.triangles, "triangle")}</small></span>
        ${off.has(i) ? html`<span class="muted part-out">left out</span>` : null}</li>`)}</ul>
      <small class="muted" id="parts-clean-note">Leave parts out, and take off hidden parts, thin sheets and faces you pick, on the${" "}
        <a href="#" id="parts-to-clean" title="Open the Clean tab" onClick=${(e) => { e.preventDefault(); goTab("clean"); }}>Clean tab</a>.</small>
    </section>
    ${m.options.length ? html`<section class="insp-section" id="options"><h3>Options</h3>${m.options.map((o) => html`<label class="check-row" key=${o.key} title=${o.tooltip}>
      <input type="checkbox" data-option=${o.key} checked=${!!flags[o.key]} onChange=${(e) => setFlags({ ...flags, [o.key]: e.target.checked })} />
      <span>${o.label}${o.tooltip ? html`<small class="muted">${o.tooltip}</small>` : null}</span></label>`)}</section>` : null}
    <section class="insp-section" id="model-size"><h3>Size</h3><dl class="insp-dl">
      <dt>Size</dt><dd id="model-dims">${sizeText(stats.size_mm)}</dd>
      ${scaled ? html`<dt>In the game</dt><dd class="muted" id="model-game-dims">${sizeText(game)}</dd>` : null}
      <dt>Vertices</dt><dd>${num(stats.vertices)}</dd>
      <dt>Triangles</dt><dd>${num(stats.triangles)}</dd>
      <dt>Surface</dt><dd>${num(stats.area_m2 * 10000)} cm²</dd></dl>
      <small class="muted">${scaled ? `In print millimetres: the Clean tab scales the model ×${printScale.toPrecision(3)} from the game's size (one game metre to 1000 mm). It exports at this size.`
        : "In millimetres, one game metre to 1000 mm: the size the model exports at."}</small></section>
    ${m.notes.length ? html`<section class="insp-section" id="model-notes"><h3>Notes</h3>${m.notes.map((n, i) => html`<p class="insp-note" key=${i}>${n}</p>`)}</section>` : null}
    ${m.entry ? html`<${Related} m=${m.entry} id="model-related" />` : null}
    ${m.entry?.tags?.length || m.entry?.collections?.length ? html`<section class="insp-section" id="model-marks"><h3>Yours</h3>
      <p class="summary-marks">${m.entry.starred ? html`<span class="card-star" title="Starred">${Icon.star(13, true)}</span>` : null}
        ${(m.entry.tags || []).map((t) => html`<a key=${t} class="card-tag" href=${`#/search?q=${encodeURIComponent(t)}`} title=${`Search every game for ${t}`}>${t}</a>`)}
        ${(m.entry.collections || []).map((c) => html`<a key=${c.id} class="card-location summary-collection" href=${`#/collection/${encodeURIComponent(c.id)}`} title=${`In ${c.name}`}>${Icon.stack(12)} ${c.name}</a>`)}</p></section>` : null}
    <section class="insp-section" id="model-file"><h3>File</h3><dl class="insp-dl">
      <dt>File</dt><dd>${m.file.split(/[\\/]/).pop()}</dd>
      ${m.variants.length > 1 ? html`<dt>Model</dt><dd>${variantName(m.variant)}</dd>` : null}
      <dt>Folder</dt><dd class="note-path">${folder}</dd>
      ${m.game ? html`<dt>Game</dt><dd>${m.game}</dd>` : null}</dl>
      <div class="insp-actions"><button type="button" class="ghost" onClick=${() => showInFolder(m.file)}>${Icon.folder(14)} Show in folder</button></div>
      ${m.info.length ? html`<details class="file-info"><summary>What's in the file</summary><pre>${m.info.join("\n")}</pre></details>` : null}
    </section>
  </div>`;
}

const MAP_ROLES = ["albedo", "normal", "height", "specular", "detail_normal"];
/** A texture's name without its folder, extension and map suffix ("o000631face_a" -> "o000631face"). */
const stemOf = (name) => String(name || "").split(/[\\/]/).pop().toLowerCase().replace(/\.[a-z0-9]+$/, "").replace(/_[a-z0-9]{1,3}$/, "");
/** The materials "Show on the model" drapes a texture over: those that use it (any map), else those whose maps
 *  share its name (o000631_r goes with o000631_a's materials, not the face's), else every material. So a
 *  character's clothing texture stays on the clothes and the face's on the face. */
export function drapeTargets(m, key) {
  const all = new Set(m.materials.map((_, i) => i));
  const uses = new Set();
  m.materials.forEach((mat, i) => { if (MAP_ROLES.some((r) => mat[r] === key)) uses.add(i); });
  if (uses.size) return uses;
  const names = new Map(m.textures.map((t) => [t.key, t.name || t.key]));
  const stem = stemOf(names.get(key) || key);
  const kin = new Set();
  if (stem) m.materials.forEach((mat, i) => { if (MAP_ROLES.some((r) => mat[r] && stemOf(names.get(mat[r]) || mat[r]) === stem)) kin.add(i); });
  return kin.size ? kin : all;
}

/** Textures: every texture found for the model, a bigger look at one with Save as PNG, the normal maps
 *  cleaned up and upsampled for displacement (with before and after to zoom into), and which each material uses. */
function TexturesTab({ m, args, s, set, run, setRun, call, sendSettings, over, upscale, printScale }) {
  const [sel, setSel] = useState(m.textures[0]?.key || null);
  const [about, setAbout] = useState(null);
  const tex = m.textures.find((t) => t.key === sel);
  // "Show on the model": the chosen texture draped over the parts that use it (every part if none does) in the 3D
  // view, following the selection
  const onModel = useStore(ui, (st) => st.texturePreview?.sid === m.sid);
  const drape = (on) => {
    ui.set({ texturePreview: on && sel ? { sid: m.sid, key: sel } : null });
    if (on) setPref({ view: { ...VIEW, ...(ui.get().view || {}), shading: "textured" } });
  };
  useEffect(() => { if (onModel && sel) ui.set({ texturePreview: { sid: m.sid, key: sel } }); }, [sel]);
  useEffect(() => {
    if (!sel) return;
    let live = true;
    setAbout(null);
    api("texture_info", { sid: m.sid, key: sel }).then((r) => { if (live) setAbout(r.info); }, (e) => { if (live) setAbout(msg(e)); });
    return () => { live = false; };
  }, [sel]);
  const save = async () => {
    try {
      const { path } = await api("texture_save", { sid: m.sid, key: sel });
      toast(`Saved ${path.split(/[\\/]/).pop()}`, { ms: 6000, action: { label: "Show in folder", run: () => showInFolder(path) } });
    } catch (e) { showError(e); }
  };
  const nameOf = (k) => m.textures.find((t) => t.key === k)?.name;
  const canPick = !!m.entry && !m.configuration; // the texture picker files choices under the model's place in the game
  const [error, setError] = useState(null);
  const [ai, setAi] = useState(null); // { folder, models, included, available } once asked for
  const wantsAi = s.upsample === "ai" || s.deblock === "ai";
  const loadAi = () => api("ai_models").then(setAi, (e) => setError(msg(e)));
  useEffect(() => { if (wantsAi && !ai) loadAi(); }, [wantsAi]);
  const addModel = async () => {
    const path = await pickFile("Add an AI model", ["ONNX models (*.onnx)"]);
    if (path) { try { setAi(await api("ai_model_add", { path })); } catch (e) { setError(msg(e)); } }
  };
  const included = (key) => key === "ai_model" && ai?.bundled?.length;
  const modelSelect = (id, key, title) => html`<label class="field-block" title=${title}><span>${key === "ai_model" ? "Upscaling model" : "Deblocking model"}</span>
    <select id=${id} value=${s[key]} onChange=${(e) => set({ [key]: e.target.value })}>
      <option value="">${included(key) ? "Included (matched to each texture's compression)" : "Choose…"}</option>
      ${(ai?.models || []).map((x) => html`<option key=${x} value=${x}>${x}</option>`)}</select></label>`;
  const maps = useTextureMaps(call, m, args, s, over, run, sendSettings);
  const list = maps?.maps || [];
  const [compare, setCompare] = useState(null); // the map compared, when chosen by hand
  const shownMap = list.find((x) => x.key === compare) || list.find((x) => x.key === sel) || list[0];
  // a normal map upscaled by another program, used for this map in place of the settings above
  const setImport = (key, path) => {
    const all = ui.get().imports || {};
    const mine = { ...(all[m.id] || {}) };
    if (path) mine[key] = path; else delete mine[key];
    setPref({ imports: { ...all, [m.id]: mine } });
  };
  const useFile = async (key) => {
    const path = await pickFile("Use a normal map upscaled elsewhere", [IMAGE_PATTERN]);
    if (!path) return;
    setImport(key, path);
    setError(null);
    try { await upscale([key]); } catch (e) { if (!e.stopped) setError(msg(e)); }
  };
  const go = async () => {
    setError(null);
    try {
      const r = await upscale();
      toast(`${plural(r.maps.length, "normal map")} ready for Displace`);
    } catch (e) { if (e.stopped) toast("Stopped upscaling"); else setError(msg(e)); }
  };
  if (!m.textures.length) {
    const texNotes = m.notes.filter((n) => /textur|material|skin|\.tfc/i.test(n));
    return html`<div class="tab-pad" id="textures-tab"><p>No textures were found for this model.</p>
      <p class="muted">Map pieces and some objects use textures kept elsewhere in the game. Add the folders that hold them${" "}
        under <a href="#/settings/library">Settings › Library › Texture folders</a>.</p>
      ${m.materials.some((mat) => mat.details.length) ? html`<section class="insp-section" id="material-trace"><h3>What each material points to</h3>
        ${m.materials.map((mat, i) => html`<div class="mat-trace" key=${i}><b>${mat.name}</b>
          ${mat.details.length ? html`<pre>${mat.details.join("\n")}</pre>` : html`<p class="muted">Nothing recorded.</p>`}</div>`)}</section>` : null}
      ${texNotes.length ? html`<section class="insp-section" id="texture-notes"><h3>Notes</h3>${texNotes.map((n, i) => html`<p class="insp-note" key=${i}>${n}</p>`)}</section>` : null}</div>`;
  }
  return html`<div class="tab-pad" id="textures-tab">
    <div class="tex-grid" role="listbox" aria-label="Textures">${m.textures.map((t) => html`<button type="button" key=${t.key} class="tex-tile" role="option"
        aria-selected=${t.key === sel ? "true" : "false"} data-texture=${t.key} title=${t.source} onClick=${() => setSel(t.key)}>
      <img src=${binUrl("texture", { sid: m.sid, key: t.key, max: 192 })} alt="" loading="lazy" /><span>${t.name}</span></button>`)}</div>
    ${tex ? html`<section class="insp-section" id="texture-view"><h3>${tex.name}</h3>
      <a class="tex-big" href=${binUrl("texture", { sid: m.sid, key: tex.key, max: 4096 })} target="_blank" rel="noopener" title="Open at full size">
        <img src=${binUrl("texture", { sid: m.sid, key: tex.key, max: 1024 })} alt=${tex.name} /></a>
      <dl class="insp-dl"><dt>Image</dt><dd id="texture-info">${about || "…"}</dd><dt>From</dt><dd class="note-path">${tex.source}</dd></dl>
      <label class="check-row"><input type="checkbox" id="texture-on-model" checked=${onModel} onChange=${(e) => drape(e.target.checked)} />
        <span>Show on the model<small class="muted">Drapes this texture over the parts that use it in the 3D view (every part if none does), in place of their own colour maps, and follows the texture chosen here.</small></span></label>
      <div class="insp-actions"><button type="button" class="ghost" id="texture-save" onClick=${save}>${Icon.download(14)} Save as PNG</button></div></section>` : null}
    <section class="insp-section" id="texture-upscale"><h3>Upscale for displacement</h3>
      <p class="muted">Displace reads the normal maps below. Clean them up and upsample them here to see what the settings do, texel by texel, and change
        them until the detail looks right; Displace then uses the maps as made here (and makes any it finds missing).</p>
      <label class="field-block" title="Block compression leaves a faint 4-pixel grid. Smoothing melts it but also softens the finest detail; an AI model can remove it more cleanly."><span>Compression clean-up</span>
        <select id="deblock" value=${s.deblock} onChange=${(e) => set({ deblock: e.target.value })}>
          <option value="off">None</option><option value="smooth">Smooth it out</option><option value="ai">AI model</option></select></label>
      <label class="field-block" title="Edges baked with too few pixels come out as stair-steps, and upscaling only makes the steps bigger. This blends each edge along its length before upsampling, so it stays sharp across but runs smoothly. Grain along the edges is softened too, so Light keeps more of it."><span>Jagged edges</span>
        <select id="edge-smoothing" value=${String(s.edge_smoothing ?? 1)} onChange=${(e) => set({ edge_smoothing: Number(e.target.value) })}>
          <option value="0">Leave as they are</option><option value="0.5">Smooth lightly</option><option value="1">Smooth</option></select></label>
      <label class="field-block" title="More pixels in the normal map, so vertices closer together than its pixels still get detail of their own. Guided keeps edges where the colour texture has them; AI models invent plausible fine detail."><span>Upsample</span>
        <select id="upsample" value=${s.upsample} onChange=${(e) => set({ upsample: e.target.value })}>
          <option value="off">No</option><option value="guided">Guided by the colour texture</option><option value="ai">AI model</option></select></label>
      ${s.upsample !== "off" ? html`<label class="field-block" title="How many times bigger the map gets. Automatic goes by the Mesh tab's vertex count: no more than the vertex spacing can use."><span>Factor</span>
        <select id="upsample-factor" value=${String(s.upsample_factor || 0)} onChange=${(e) => set({ upsample_factor: Number(e.target.value) })}>
          <option value="0">Automatic (for ${num(s.target_vertices)} vertices)</option><option value="2">2×</option><option value="4">4×</option></select></label>` : null}
      ${wantsAi ? html`<div class="field-block" id="ai-models">
        ${ai && !ai.available ? html`<p class="insp-note">AI models need ONNX Runtime, which this copy of the app doesn't have.</p>` : null}
        ${s.upsample === "ai" ? modelSelect("ai-model", "ai_model", "A 2x or 4x model for normal maps in .onnx form. The app includes RunDevelopment's 4x-Normal-RG0 models (CC BY 4.0), one for each kind of block compression.") : null}
        ${s.deblock === "ai" ? modelSelect("deblock-model", "deblock_model", "A 1x model that removes DDS block artifacts, in .onnx form.") : null}
        <div class="insp-actions"><button type="button" class="ghost" id="ai-model-add" onClick=${addModel}>Add a model…</button>
          ${ai ? html`<button type="button" class="ghost" id="ai-models-folder" onClick=${() => showInFolder(ai.folder)}>Open models folder</button>` : null}</div>
        <small class="muted">${s.upsample === "ai" && ai?.bundled?.length ? "Included: 4x-Normal-RG0 by RunDevelopment (CC BY 4.0). " : ""}Without a graphics card it is slow (about half a minute per 512 px texture, several minutes at 2048 px). Check the licence of models you add before sharing prints made with them.</small></div>` : null}
      ${s.source !== "normal" ? html`<p class="insp-note">Displace is set to read ${s.source === "height" ? "height maps" : "nothing"} (Displace › From), so normal maps aren't used.</p>` : null}
      <div class="insp-actions"><button type="button" class="primary compact" id="upscale-run" disabled=${!!run || !list.length} onClick=${go}>${run?.kind === "upscale" ? "Upscaling…" : `Upscale ${plural(list.length, "map")}`}</button></div>
      <${JobProgress} run=${run?.kind === "upscale" ? run : null} setRun=${setRun} id="upscale-progress" />
      ${error ? html`<p class="warn-note" role="alert" id="upscale-error">${error}</p>` : null}
      ${list.length ? html`<ul class="ls-list upscale-maps" id="upscale-maps">${list.map((x) => html`<li key=${x.key} data-map=${x.key} data-ready=${x.ready ? "1" : "0"}>
        <span>${x.name}<small class="muted">${x.materials.join(", ")} · ${x.size[0]} × ${x.size[1]} px · ${x.texel_mm.toFixed(2)} mm per texel${gameMm(x.texel_mm, printScale)}</small>
          ${x.ready && x.steps.length ? html`<small class="muted">${x.steps.join(" · ")}</small>` : null}
          ${x.warnings.map((w, i) => html`<small class="warn-text" key=${i}>${w}</small>`)}
          <span class="map-import">${x.imported
            ? html`<small title=${x.imported}>Using ${x.imported.split(/[\\/]/).pop()}</small>
              <button type="button" class="link-btn" data-import-stop=${x.key} onClick=${() => setImport(x.key, null)}>Stop using it</button>`
            : info().dialogs ? html`<button type="button" class="link-btn" data-import=${x.key} disabled=${!!run}
                title="Save the texture (Save as PNG above), upscale it with another program, then bring the result back here: it is used as it is, in place of the settings above."
                onClick=${() => useFile(x.key)}>Use my own upscaled file…</button>` : null}</span></span>
        <span class=${x.ready ? "" : "muted"}>${x.ready ? `${x.factor > 1 ? `${x.factor}× · ` : ""}${x.up_size[0]} × ${x.up_size[1]}` : "not made yet"}</span></li>`)}</ul>`
        : maps ? html`<p class="muted" id="upscale-none">${s.source === "normal" ? "No normal map is read for the parts shown." : ""}</p>` : null}
      ${shownMap ? html`${list.length > 1 ? html`<label class="field-block"><span>Compare</span><select id="compare-map" value=${shownMap.key} onChange=${(e) => setCompare(e.target.value)}>
          ${list.map((x) => html`<option key=${x.key} value=${x.key}>${x.name}</option>`)}</select></label>` : null}
        <${TextureCompare} m=${m} args=${args} map=${shownMap} sendSettings=${sendSettings} />` : null}
    </section>
    <section class="insp-section" id="materials"><h3>Materials</h3>${m.materials.map((mat, i) => html`<div class="material" key=${i} title=${mat.details.join("\n")}>
      <p class="material-name">${mat.name}${mat.guessed ? html` <small class="muted" title="Matched by the textures' names: the material didn't say">(guessed)</small>` : null}</p>
      <dl class="insp-dl">
        ${ROLES.filter(([role]) => role !== "height" || mat.height || canPick).map(([role, label]) => html`<dt key=${`t${role}`}>${label}</dt>
          <dd key=${`d${role}`}>${nameOf(mat[role]) || html`<span class="muted">none</span>`}
            ${m.assigned?.[i]?.[role] ? html` <small class="muted" title="Chosen in the app (texture picker), in place of the one the model names">(chosen)</small>` : null}
            ${canPick ? html` <button type="button" class="link-btn" data-pick=${`${i}:${role}`} title=${`Find a texture of the game by its name and use it as this material's ${label.toLowerCase()} map`}
              onClick=${() => ui.set({ dialog: { type: "texture-picker", sid: m.sid, game: m.entry.game, material: i, materialName: mat.name, role,
                current: nameOf(mat[role]) || "", assigned: !!m.assigned?.[i]?.[role] } })}>Change…</button>` : null}</dd>`)}</dl>
      ${mat.details.length ? html`<details class="mat-trace"><summary>How its textures were found</summary><pre>${mat.details.join("\n")}</pre></details>` : null}</div>`)}
      ${canPick ? html`<p class="muted small" id="materials-pick-note">Change… finds any texture of the game by its name and uses it for that material. The choice is kept apart from the game's files, and the texture is kept in the app's library, so it stays after the game is uninstalled.</p>` : null}</section>
  </div>`;
}

/** The normal maps Displace reads with the settings as they are, and whether each is made ready: { maps, spacing_mm }. */
function useTextureMaps(call, m, args, s, over, run, sendSettings) {
  const [maps, setMaps] = useState(null);
  const imports = useStore(ui, (st) => (st.imports || {})[m.id]);
  useEffect(() => {
    let live = true;
    call("texture_maps", { sid: m.sid, ...args.json, settings: sendSettings() }).then((r) => live && setMaps(r), () => live && setMaps(null));
    return () => { live = false; };
  }, [args.key, s.target_vertices, s.source, s.green, s.deblock, s.deblock_model, s.edge_smoothing, s.upsample, s.ai_model, s.upsample_factor, JSON.stringify(over), JSON.stringify(imports || {}), !!run]);
  return maps;
}

/** A normal map before and after the texture settings, one over the other with a line to drag between them;
 *  dragged to pan and zoomed with the wheel or the buttons. The engine draws each view at the pixels shown
 *  (texture_crop), so texels stay crisp however far in. */
function TextureCompare({ m, args, map, sendSettings }) {
  const box = useRef(null);
  const width = useWidth(box);
  const H = 260;
  const [tw, th] = map.size;
  const fit = width ? Math.min(width / tw, H / th) : 0;
  const [view, setView] = useState(null); // { key, cx, cy (fractions of the map), scale (px per texel), split, mode }
  useEffect(() => { if (fit && (!view || view.key !== map.key)) setView({ key: map.key, cx: 0.5, cy: 0.5, scale: fit, split: 0.5, mode: "split" }); }, [fit, map.key]);
  const [src, setSrc] = useState(null); // { before, after, view } drawn for a view
  const settingsJson = JSON.stringify(sendSettings());
  useEffect(() => {
    if (!view || !width || !map.ready) { setSrc(null); return undefined; }
    const dpr = Math.min(devicePixelRatio || 1, 2);
    const half = { x: width / 2 / (view.scale * tw), y: H / 2 / (view.scale * th) };
    const rect = { x0: view.cx - half.x, x1: view.cx + half.x, y0: view.cy - half.y, y1: view.cy + half.y };
    const url = (which) => binUrl("texture_crop", { sid: m.sid, ...args.url, key: map.key, which, ...rect, w: Math.round(width * dpr), h: Math.round(H * dpr),
      settings: settingsJson, v: map.factor });
    let live = true;
    const t = setTimeout(() => {
      const load = (which) => new Promise((ok) => { const i = new Image(); i.onload = () => ok(i.src); i.onerror = () => ok(null); i.src = url(which); });
      Promise.all([load("before"), load("after")]).then(([before, after]) => { if (live) setSrc({ before, after, view }); });
    }, 120);
    return () => { live = false; clearTimeout(t); };
  }, [view, width, map.key, map.ready, settingsJson]);
  const zoomBy = (f, at) => setView((v) => {
    if (!v) return v;
    const scale = Math.max(fit / 2, Math.min(64, v.scale * f));
    let { cx, cy } = v;
    if (at) { // the texel under the pointer stays where it is
      const tx = v.cx + (at.x - width / 2) / (v.scale * tw), ty = v.cy + (at.y - H / 2) / (v.scale * th);
      cx = tx - (at.x - width / 2) / (scale * tw); cy = ty - (at.y - H / 2) / (scale * th);
    }
    return { ...v, scale, cx, cy };
  });
  const at = (e) => { const r = box.current.getBoundingClientRect(); return { x: e.clientX - r.left, y: e.clientY - r.top }; };
  const onWheel = (e) => { e.preventDefault(); zoomBy(e.deltaY < 0 ? 1.25 : 0.8, at(e)); };
  const drag = useRef(null);
  const onDown = (e) => {
    if (e.button !== 0 || !view) return;
    const p = at(e);
    drag.current = { x: e.clientX, y: e.clientY, handle: view.mode === "split" && Math.abs(p.x - view.split * width) < 10 };
    e.currentTarget.setPointerCapture(e.pointerId);
  };
  const onMove = (e) => {
    const d = drag.current;
    if (!d) return;
    if (d.handle) { const p = at(e); setView((v) => ({ ...v, split: Math.max(0, Math.min(1, p.x / width)) })); return; }
    const dx = e.clientX - d.x, dy = e.clientY - d.y;
    drag.current = { ...d, x: e.clientX, y: e.clientY };
    setView((v) => ({ ...v, cx: v.cx - dx / (v.scale * tw), cy: v.cy - dy / (v.scale * th) }));
  };
  const onUp = () => { drag.current = null; };
  // until the engine has drawn the view asked for, the last drawing is moved and scaled to where it belongs
  const tf = src && view ? `translate(${((src.view.cx - view.cx) * view.scale * tw).toFixed(1)}px, ${((src.view.cy - view.cy) * view.scale * th).toFixed(1)}px) scale(${(view.scale / src.view.scale).toFixed(4)})` : "none";
  const mode = view?.mode || "split";
  const scaleText = !view ? "" : view.scale >= 1 ? `${view.scale >= 10 ? Math.round(view.scale) : view.scale.toFixed(1)} px per texel` : `1 px per ${(1 / view.scale).toFixed(1)} texels`;
  return html`<div class="compare" id="compare" data-map=${map.key}>
    <div class="compare-bar">
      <div class="seg" role="group" aria-label="Show" id="compare-mode">${[["split", "Split"], ["before", "Before"], ["after", "After"]].map(([v, l]) => html`<button type="button" key=${v} data-value=${v}
        aria-pressed=${mode === v ? "true" : "false"} onClick=${() => setView((x) => ({ ...x, mode: v }))}>${l}</button>`)}</div>
      <span class="compare-zoom"><button type="button" class="ghost compact" id="compare-zoom-out" title="Zoom out" aria-label="Zoom out" onClick=${() => zoomBy(0.5)}>−</button>
        <span class="muted" id="compare-scale">${scaleText}</span>
        <button type="button" class="ghost compact" id="compare-zoom-in" title="Zoom in" aria-label="Zoom in" onClick=${() => zoomBy(2)}>+</button>
        <button type="button" class="ghost compact" id="compare-fit" onClick=${() => setView((v) => ({ ...v, cx: 0.5, cy: 0.5, scale: fit }))}>Fit</button></span></div>
    <div class="compare-box" ref=${box} style=${{ height: `${H}px` }} data-mode=${mode} onWheel=${onWheel} onPointerDown=${onDown} onPointerMove=${onMove} onPointerUp=${onUp} onPointerCancel=${onUp}>
      ${!map.ready ? html`<p class="muted compare-empty">Upscale first to see before and after.</p>`
        : src ? html`${mode !== "after" ? html`<div class="compare-layer"><img src=${src.before} alt="Before" data-which="before" draggable="false" style=${{ transform: tf }} /></div>` : null}
          ${mode !== "before" ? html`<div class="compare-layer" style=${{ clipPath: mode === "split" ? `inset(0 0 0 ${(view.split * 100).toFixed(2)}%)` : "none" }}>
            <img src=${src.after} alt="After" data-which="after" draggable="false" style=${{ transform: tf }} /></div>` : null}
          ${mode === "split" ? html`<div class="compare-divider" style=${{ left: `${(view.split * 100).toFixed(2)}%` }}><span>Before</span><span>After</span></div>` : null}`
        : html`<p class="muted compare-empty">Drawing…</p>`}
    </div>
    <small class="muted">Drag to pan, wheel to zoom, drag the line to compare.${map.ready && map.factor > 1 ? ` After has ${map.factor} × ${map.factor} texels for each of Before's.` : ""}</small>
  </div>`;
}

/** What an animation does to the model, when its format says: how many bones it moves, or that it is one held pose. */
function reach(a, bones) {
  if (a.moves == null) return "";
  if (!a.moves) return " · moves none of this model's bones";
  const part = bones ? `${a.moves} of ${bones} bones` : plural(a.moves, "bone");
  return a.fixed ? ` · one pose, ${part}` : ` · moves ${part}`;
}

/** Pose: hold the model at a frame of one of its animations, turn its bones on top (or on the bind pose), save the
 *  pose under a name, and attach other models to its bones. The pose shown is what Generate and Export use. */
function PoseTab({ m, posed, changePose, busy, call, args, setOpen, boneList, boneSel, setBoneSel, places, setPlaces }) {
  const pose = posed.pose;
  const setPose = (p) => changePose({ pose: p, bones: posed.bones });
  useEffect(() => { setOpen(true); return () => setOpen(false); }, []);
  const [list, setList] = useState(m.animated ? null : []); // the animations, once asked for
  const [note, setNote] = useState(null); // where the importer found them, when it says
  const [bones, setBones] = useState(0); // the model's bone count, for "moves N of M bones"
  const [error, setError] = useState(null);
  const [filter, setFilter] = useState("");
  const [playing, setPlaying] = useState(false);
  const [draft, setDraft] = useState(null); // the frame box while it is being typed in
  useEffect(() => {
    if (!m.animated) return;
    let live = true;
    call("model_animations", { sid: m.sid }).then((r) => { if (live) { setList(r.animations); setBones(r.bones || 0); setNote(r.note || null); } }, (e) => { if (live) setError(msg(e)); });
    return () => { live = false; };
  }, [m.sid]);
  const anim = pose && list ? list.find((a) => a.name === pose.anim) : null;
  const last = anim ? Math.max(0, anim.frames - 1) : 0;
  const goTo = (frame) => setPose({ anim: pose.anim, frame: Math.min(last, Math.max(0, Math.round(frame))) });
  const choose = (name) => { setPlaying(false); setPose(name ? { anim: name, frame: 0 } : null); };
  // playing steps a frame on, at the animation's own rate, once the view has drawn the last one
  const tick = useRef(null);
  tick.current = () => { if (!busy && pose && anim) setPose({ anim: pose.anim, frame: pose.frame >= last ? 0 : pose.frame + 1 }); };
  useEffect(() => {
    if (!playing || !anim) return;
    const t = setInterval(() => tick.current(), Math.max(40, 1000 / (anim.fps || 30)));
    return () => clearInterval(t);
  }, [playing, anim?.name]);
  const q = filter.trim().toLowerCase();
  const shown = (list || []).filter((a) => !q || a.name.toLowerCase().includes(q));
  const readable = (list || []).filter((a) => a.frames > 0);
  const seconds = (f) => (anim && anim.fps ? (f / anim.fps).toFixed(2) : "0.00");
  const turned = Object.keys(posed.bones || {}).length;
  return html`<div class="tab-pad" id="pose-tab">
    ${error ? html`<p class="warn-note" role="alert" id="pose-error">${error}</p>` : null}
    <${SavedPoses} m=${m} posed=${posed} changePose=${changePose} call=${call} args=${args} list=${list} />
    ${m.animated && !list && !error ? html`<p class="muted" id="pose-loading">Reading the animations… The first time for an Unreal game this can look through all of its files, which may take a few minutes.</p>` : null}
    ${m.animated && list && !list.length ? html`<p id="pose-none">No animations were found for this model.</p>` : null}
    ${m.animated && list && !list.length && note ? html`<p class="muted" id="pose-none-why">${note}</p>` : null}
    ${list && list.length ? html`<section class="insp-section" id="pose-pick"><h3>Animation</h3>
      <input type="search" id="pose-filter" placeholder=${`Find among ${plural(list.length, "animation")}…`} value=${filter} onInput=${(e) => setFilter(e.target.value)} aria-label="Find an animation" />
      <select id="pose-anim" size="8" value=${pose?.anim || ""} onChange=${(e) => choose(e.target.value)} aria-label="Animation">
        ${shown.map((a) => html`<option key=${a.name} value=${a.name} disabled=${!a.frames} title=${a.source || ""}>${a.name}${a.frames ? ` · ${plural(a.frames, "frame")}, ${a.duration.toFixed(2)} s` : " · can't be read"}${reach(a, bones)}</option>`)}</select>
      <small class="muted">${readable.length < list.length ? `${list.length - readable.length} couldn't be read. ` : ""}${note || `Animations come from the model's anibnd file (${m.name}.anibnd), read from beside the model.`}</small>
    </section>` : null}
    ${anim ? html`<section class="insp-section" id="pose-frame-section"><h3>Frame</h3>
      <input type="range" id="pose-frame" min="0" max=${last} step="1" value=${pose.frame} onInput=${(e) => { setPlaying(false); goTo(parseInt(e.target.value, 10)); }} aria-label="Frame" />
      <div class="field-row pose-controls">
        <button type="button" class="ghost" id="pose-prev" title="Previous frame" disabled=${pose.frame <= 0} onClick=${() => { setPlaying(false); goTo(pose.frame - 1); }}>◀</button>
        <input type="number" id="pose-frame-number" min="0" max=${last} step="1" value=${draft ?? pose.frame} aria-label="Frame number"
          onInput=${(e) => setDraft(e.target.value)} onChange=${(e) => { setDraft(null); const v = parseInt(e.target.value, 10); if (Number.isFinite(v)) { setPlaying(false); goTo(v); } }} />
        <span class="muted unit">of ${last}</span>
        <button type="button" class="ghost" id="pose-next" title="Next frame" disabled=${pose.frame >= last} onClick=${() => { setPlaying(false); goTo(pose.frame + 1); }}>▶</button>
        <button type="button" class="ghost" id="pose-play" aria-pressed=${playing ? "true" : "false"} title=${playing ? "Stop" : "Play through the frames"} onClick=${() => setPlaying(!playing)}>${playing ? "Stop" : "Play"}</button>
      </div>
      <small class="muted" id="pose-time">${seconds(pose.frame)} s of ${anim.duration.toFixed(2)} s · ${anim.fps ? `${Math.round(anim.fps)} frames per second` : ""}</small>
    </section>` : null}
    ${(list && list.length) || turned ? html`<div class="insp-actions"><button type="button" class="ghost" id="pose-reset" disabled=${!pose && !turned}
      title="No animation and no bones turned: the model as its file holds it" onClick=${() => { setPlaying(false); changePose({ pose: null, bones: {} }); }}>Back to the bind pose</button></div>` : null}
    ${m.bones ? html`<${BonesSection} m=${m} posed=${posed} changePose=${changePose} call=${call} boneList=${boneList} boneSel=${boneSel} setBoneSel=${setBoneSel} />` : null}
    ${m.entry && !m.configuration ? html`<${AttachedModels} m=${m} call=${call} boneList=${boneList} places=${places} setPlaces=${setPlaces} />` : null}
    <p class="muted export-note">The pose shown is what Enhance works on and Export writes; each pose enhanced is kept, so switching back to one doesn't enhance it again. Cloth and hair bones the animation doesn't move stay as in the bind pose.</p>
  </div>`;
}

/** Saved poses: the pose shown kept under a name with the model (its animation, frame and bones turned), and those
 *  saved on other models with the same skeleton, to apply here. */
function SavedPoses({ m, posed, changePose, call, args, list }) {
  const [saved, setSaved] = useState(null); // { own, shared, why }
  const [name, setName] = useState("");
  const [renaming, setRenaming] = useState(null); // { from, to }
  const [error, setError] = useState(null);
  useEffect(() => {
    let live = true;
    call("poses", { sid: m.sid }).then((r) => live && setSaved(r), (e) => live && setError(msg(e)));
    return () => { live = false; };
  }, [m.sid]);
  if (saved?.why) return null; // a file opened on its own: nowhere to keep them
  const run = async (fn) => { setError(null); try { await fn(); } catch (e) { setError(msg(e)); } };
  const empty = !posed.pose && !Object.keys(posed.bones || {}).length;
  const save = () => run(async () => {
    const r = await call("pose_save", { sid: m.sid, name: name.trim() || suggestName(posed), pose: args.json.pose, bones: args.json.bones });
    setSaved(r); setName("");
    changePose({ pose: posed.pose, bones: posed.bones, name: r.saved });
    toast(`Saved ${r.saved}: models with the same skeleton offer it too`, { ms: 4000 });
  });
  const apply = (p) => {
    const known = !p.animation || (list || []).some((a) => a.name === p.animation);
    const anim = p.animation && known ? (list || []).find((a) => a.name === p.animation) : null;
    changePose({ pose: anim ? { anim: p.animation, frame: Math.min(Math.max(0, p.frame || 0), Math.max(0, anim.frames - 1)) } : null,
      bones: { ...(p.bones || {}) }, name: p.name });
    if (p.animation && !known) toast(`This model has no animation ${p.animation}: the bones are turned on its bind pose`, { ms: 5000 });
  };
  const rename = () => run(async () => {
    const r = await call("pose_rename", { sid: m.sid, name: renaming.from, to: renaming.to });
    setSaved(r); setRenaming(null);
    if (posed.name === renaming.from) changePose({ pose: posed.pose, bones: posed.bones, name: r.renamed });
  });
  const remove = (p) => ui.set({ dialog: { type: "confirm", title: `Delete the pose ${p.name}?`, button: "Delete",
    text: "It is taken off this model's saved poses (and those offered to models with the same skeleton). The pose shown stays.",
    run: async () => { setSaved(await call("pose_delete", { sid: m.sid, name: p.name })); } } });
  const describe = (p) => [p.animation ? `${p.animation} frame ${p.frame}` : "bind pose", Object.keys(p.bones || {}).length ? plural(Object.keys(p.bones).length, "bone") + " turned" : ""]
    .filter(Boolean).join(", ");
  const row = (p, own) => html`<li key=${(own ? "" : `${p.key}|`) + p.name} class="saved-pose" data-pose=${p.name} aria-current=${own && posed.name === p.name ? "true" : null}>
    ${own && renaming?.from === p.name ? html`<form class="field-row" onSubmit=${(e) => { e.preventDefault(); rename(); }}>
        <input id="pose-rename" value=${renaming.to} aria-label="New name" onInput=${(e) => setRenaming({ ...renaming, to: e.target.value })} />
        <button type="submit" class="primary compact">Rename</button><button type="button" class="ghost compact" onClick=${() => setRenaming(null)}>Cancel</button></form>`
      : html`<span class="saved-pose-name">${p.name}<small class="muted">${own ? describe(p) : `from ${p.model} · ${describe(p)}`}</small></span>
        <span class="saved-pose-tools">
          <button type="button" class="ghost compact pose-apply" title="Show the model in this pose" onClick=${() => apply(p)}>Apply</button>
          ${own ? html`<button type="button" class="ghost compact pose-rename" title="Rename this pose" onClick=${() => setRenaming({ from: p.name, to: p.name })}>${Icon.edit(13)}</button>
            <button type="button" class="ghost compact pose-delete" title="Delete this pose" onClick=${() => remove(p)}>${Icon.close(13)}</button>` : null}</span>`}</li>`;
  return html`<section class="insp-section" id="pose-saved"><h3>Saved poses</h3>
    ${error ? html`<p class="warn-note" role="alert">${error}</p>` : null}
    ${saved?.own?.length ? html`<ul class="saved-poses" id="pose-saved-own">${saved.own.map((p) => row(p, true))}</ul>` : null}
    <form class="field-row" onSubmit=${(e) => { e.preventDefault(); if (!empty) save(); }}>
      <input id="pose-save-name" value=${name} placeholder=${empty ? "Pick a frame or turn a bone first" : suggestName(posed)} disabled=${empty} aria-label="Name for this pose"
        onInput=${(e) => setName(e.target.value)} />
      <button type="submit" class="primary compact" id="pose-save" disabled=${empty} title="Keep the animation, frame and bones turned under this name, with this model">Save pose</button></form>
    <small class="muted">Kept with the model in Dark STL's library, and offered to every model of the game with the same skeleton.</small>
    ${saved?.shared?.length ? html`<h4>From models with the same skeleton</h4><ul class="saved-poses" id="pose-saved-shared">${saved.shared.map((p) => row(p, false))}</ul>` : null}
  </section>`;
}

/** A name for the pose shown, when none is typed. */
const suggestName = (posed) => (posed.pose ? `${posed.pose.anim} frame ${posed.pose.frame}` : "My pose") + (Object.keys(posed.bones || {}).length ? " adjusted" : "");

/** An angle: a slider from -180° to 180° and a box to type it in. Moves are sent a moment after the slider stops. */
function AngleField({ id, label, value, onChange, title }) {
  const [now, setNow] = useState(null); // while it is being dragged or typed
  const timer = useRef(0);
  useEffect(() => () => clearTimeout(timer.current), []);
  const shown = now ?? value;
  const send = (v, at = 120) => {
    setNow(v);
    clearTimeout(timer.current);
    timer.current = setTimeout(() => { setNow(null); onChange(v); }, at);
  };
  return html`<div class="angle-field" title=${title}><label for=${id}>${label}</label>
    <input type="range" id=${id} min="-180" max="180" step="1" value=${shown} onInput=${(e) => send(parseFloat(e.target.value))} />
    <span class="angle-number"><input type="number" id=${`${id}-number`} min="-180" max="180" step="0.1" value=${Math.round(shown * 10) / 10} aria-label=${`${label} in degrees`}
        onChange=${(e) => { const v = parseFloat(e.target.value); if (Number.isFinite(v)) send(Math.max(-180, Math.min(180, v)), 0); }} />
      <span class="muted unit">°</span></span></div>`;
}

/** Bones: the skeleton as a tree to find a bone in, and the chosen bone's turn about its own axes (X, Y, Z), on top
 *  of the animation's frame; mirrored to the other side by name, reset one or all. */
function BonesSection({ m, posed, changePose, call, boneList, boneSel, setBoneSel }) {
  const [filter, setFilter] = useState("");
  const [every, setEvery] = useState(false); // bones that move nothing too
  const [error, setError] = useState(null);
  const showBones = useStore(ui, (st) => st.showBones) ?? true;
  const turns = posed.bones || {};
  const all = boneList?.bones || [];
  const q = filter.trim().toLowerCase();
  const rows = all.filter((b) => (every || b.used || turns[b.name] || b.name === boneSel) && (!q || b.name.toLowerCase().includes(q)));
  const hidden = all.filter((b) => !b.used && !turns[b.name]).length;
  const bone = all.find((b) => b.name === boneSel);
  const deg = turns[boneSel] || [0, 0, 0];
  const setTurn = (axis, v) => {
    const next = [...deg];
    next[axis] = v;
    const bones = { ...turns, [boneSel]: next };
    if (next.every((a) => Math.abs(a) < 1e-3)) delete bones[boneSel];
    changePose({ bones });
  };
  const reset = (name) => { const bones = { ...turns }; delete bones[name]; changePose({ bones }); };
  const mirror = async (req) => {
    setError(null);
    try { changePose({ bones: (await call("pose_mirror", { sid: m.sid, bones: turns, ...req })).bones }); } catch (e) { setError(msg(e)); }
  };
  const sides = all.some((b) => b.partner);
  const turnedCount = Object.keys(turns).length;
  return html`<section class="insp-section" id="pose-bones"><h3>Bones</h3>
    <label class="check-row" title="Small balls at each bone's pivot in the 3D view; click one to choose that bone">
      <input type="checkbox" id="pose-show-bones" checked=${showBones} onChange=${(e) => setPref({ showBones: e.target.checked })} />
      <span>Show bones in the 3D view<small class="muted">Click a ball to choose its bone; drag the chosen bone's rings to turn it.</small></span></label>
    ${!boneList ? html`<p class="muted">Reading the skeleton…</p>` : html`
      <input type="search" id="bone-filter" placeholder=${`Find among ${plural(all.length, "bone")}…`} value=${filter} onInput=${(e) => setFilter(e.target.value)} aria-label="Find a bone" />
      <div class="bone-list" id="bone-list" role="listbox" aria-label="Bones">${rows.map((b) => html`<button type="button" role="option" key=${b.name} class="bone-row" data-bone=${b.name}
          aria-selected=${b.name === boneSel ? "true" : "false"} style=${{ paddingLeft: `${6 + Math.min(b.depth, 14) * 10}px` }}
          title=${b.used ? b.name : `${b.name}: moves none of the model's vertices`} onClick=${() => setBoneSel(b.name === boneSel ? null : b.name)}>
          <span class=${b.used ? "" : "muted"}>${b.name}</span>${turns[b.name] ? html`<span class="bone-turned" title="Turned">●</span>` : null}</button>`)}
        ${!rows.length ? html`<p class="muted picker-empty">No bone matches.</p>` : null}</div>
      ${hidden ? html`<label class="check-row"><input type="checkbox" id="bone-every" checked=${every} onChange=${(e) => setEvery(e.target.checked)} />
        <span>Every bone<small class="muted">${plural(hidden, "bone")} that move${hidden === 1 ? "s" : ""} none of the model's vertices ${hidden === 1 ? "is" : "are"} left out of the list.</small></span></label>` : null}
      ${bone ? html`<div class="bone-edit" id="bone-edit" data-bone=${bone.name}><h4>${bone.name}</h4>
        ${["X", "Y", "Z"].map((a, i) => html`<${AngleField} key=${`${bone.name}-${a}`} id=${`bone-${a.toLowerCase()}`} label=${`Turn about ${a}`} value=${deg[i]}
          title=${`Turns ${bone.name} about its own ${a} axis (the ${["red", "green", "blue"][i]} ring of the gizmo), on top of the animation's frame`}
          onChange=${(v) => setTurn(i, v)} />`)}
        <div class="insp-actions">
          <button type="button" class="ghost compact" id="bone-mirror" disabled=${!bone.partner} title=${bone.partner ? `Give ${bone.partner} the same turn, mirrored to its side` : "This bone has no partner on the other side (bones pair up by their names)"}
            onClick=${() => mirror({ names: [bone.name] })}>Mirror to ${bone.partner || "the other side"}</button>
          <button type="button" class="ghost compact" id="bone-reset" disabled=${!turns[bone.name]} title="Take this bone's turn away" onClick=${() => reset(bone.name)}>Reset bone</button>
        </div></div>` : html`<p class="muted" id="bone-none">Choose a bone in the list or the 3D view to turn it.</p>`}
      <div class="insp-actions" id="bones-all">
        <button type="button" class="ghost compact" id="bones-reset" disabled=${!turnedCount} title="Take every bone's turn away (the animation's frame stays)" onClick=${() => changePose({ bones: {} })}>Reset all</button>
        ${sides ? html`<button type="button" class="ghost compact" id="bones-left-right" title="Give every right bone its left partner's turn, mirrored" onClick=${() => mirror({ side: "left" })}>Mirror left → right</button>
          <button type="button" class="ghost compact" id="bones-right-left" title="Give every left bone its right partner's turn, mirrored" onClick=${() => mirror({ side: "right" })}>Mirror right → left</button>` : null}
      </div>
      ${error ? html`<p class="warn-note" role="alert">${error}</p>` : null}
      <small class="muted">Turns go on top of the animation's frame, or on the bind pose without one; the bone's children follow. Left and right pair up by their names (L_ and R_, _l and _r, Left and Right).</small>`}
  </section>`;
}

/** Attached models: other models of the library held by a bone (or a socket) of this one, which follow the pose and
 *  are part of the model from here on (Clean, Mesh, Displace, Export); each one moved, turned and scaled from its bone. */
function AttachedModels({ m, call, boneList, places, setPlaces }) {
  const items = m.attachments || [];
  const [sel, setSel] = useState(items[items.length - 1]?.id || null);
  const [error, setError] = useState(null);
  const ids = items.map((x) => x.id).join(" ");
  const known = useRef(ids);
  useEffect(() => { // one just attached is the one to place; one taken off can't stay chosen
    const before = new Set(known.current.split(" "));
    known.current = ids;
    const added = items.filter((x) => !before.has(x.id));
    if (added.length) setSel(added[added.length - 1].id);
    else if (sel && !items.some((x) => x.id === sel)) setSel(null);
  }, [ids]);
  const timer = useRef(0);
  const latest = useRef(places);
  latest.current = places;
  useEffect(() => () => clearTimeout(timer.current), []);
  const save = (list, reopen) => call("attach_save", { sid: m.sid, items: list }).then((r) => {
    if (reopen || r.reopen) ui.set({ attachRev: (ui.get().attachRev || 0) + 1 });
  }, (e) => setError(msg(e)));
  const withPlaces = (pl) => items.map((a) => ({ id: a.id, file: a.file, variant: a.variant, label: a.label, place: pl[a.id] || placeOf(a.place) }));
  const move = (id, patch) => {
    const next = { ...latest.current, [id]: placeOf({ ...(latest.current[id] || {}), ...patch }) };
    setPlaces(next);
    clearTimeout(timer.current);
    timer.current = setTimeout(() => save(withPlaces(latest.current), false), 700); // kept with the model, a moment after the last change
  };
  const remove = (a) => save(withPlaces(places).filter((x) => x.id !== a.id), true);
  const holderOf = (p) => (p.bone ? `bone:${p.bone}` : p.socket ? `socket:${p.socket}` : "");
  const holderName = (p) => (p.bone ? p.bone : p.socket ? `${p.socket} (socket)` : "the model's origin");
  const bones = (boneList?.bones || []).filter((b) => b.used).map((b) => b.name);
  const a = items.find((x) => x.id === sel);
  const p = a ? places[a.id] || placeOf(a.place) : null;
  const open = () => ui.set({ dialog: { type: "attach", sid: m.sid, game: m.game, model: m.entry, items: withPlaces(places), bones, sockets: m.sockets || [] } });
  return html`<section class="insp-section" id="pose-attach"><h3>Attached models</h3>
    ${items.length ? html`<ul class="saved-poses" id="attach-list">${items.map((x) => html`<li key=${x.id} class="saved-pose attach-row" data-attach=${x.id} aria-current=${x.id === sel ? "true" : null}>
        <button type="button" class="link-btn saved-pose-name" onClick=${() => setSel(x.id === sel ? null : x.id)}>${x.label}<small class="muted">on ${holderName(places[x.id] || x.place)}</small></button>
        <span class="saved-pose-tools"><button type="button" class="ghost compact attach-remove" title=${`Take ${x.label} off this model`} onClick=${() => remove(x)}>${Icon.close(13)}</button></span></li>`)}</ul>`
      : html`<p class="muted" id="attach-none">A sword in a hand, a shield on an arm: models attached to a bone follow the pose, and are part of the model from here on.</p>`}
    ${a && p ? html`<div class="bone-edit" id="attach-edit" data-attach=${a.id}><h4>${a.label}</h4>
      <label class="field-block" title="The bone (or socket) that holds it: it follows that bone through every pose"><span>Held by</span>
        <select id="attach-holder" value=${holderOf(p)} onChange=${(e) => { const [kind, ...rest] = e.target.value.split(":"); const n = rest.join(":");
          move(a.id, { bone: kind === "bone" ? n : null, socket: kind === "socket" ? n : null }); }}>
          <option value="">The model's origin</option>
          ${m.sockets?.length ? html`<optgroup label="Sockets">${m.sockets.map((n) => html`<option key=${n} value=${`socket:${n}`}>${n}</option>`)}</optgroup>` : null}
          ${bones.length || p.bone ? html`<optgroup label="Bones">${[...new Set([...(p.bone && !bones.includes(p.bone) ? [p.bone] : []), ...bones])].map((n) => html`<option key=${n} value=${`bone:${n}`}>${n}</option>`)}</optgroup>` : null}
        </select></label>
      <div class="field-block" title="Moves it from the bone's pivot along the bone's own axes, in millimetres"><span>Offset</span>
        <span class="field-row offset-row">${["X", "Y", "Z"].map((ax, i) => html`<input type="number" key=${ax} id=${`attach-offset-${ax.toLowerCase()}`} step="1" value=${p.offset_mm[i]} aria-label=${`Offset ${ax} in millimetres`}
          onChange=${(e) => { const v = parseFloat(e.target.value); if (Number.isFinite(v)) { const o = [...p.offset_mm]; o[i] = v; move(a.id, { offset_mm: o }); } }} />`)}<span class="muted unit">mm</span></span></div>
      ${["X", "Y", "Z"].map((ax, i) => html`<${AngleField} key=${`${a.id}-${ax}`} id=${`attach-turn-${ax.toLowerCase()}`} label=${`Turn about ${ax}`} value=${p.rotate[i]}
        title=${`Turns ${a.label} about the bone's own ${ax} axis`} onChange=${(v) => { const r = [...p.rotate]; r[i] = v; move(a.id, { rotate: r }); }} />`)}
      <label class="field-block" title="Its size: 1 as its file has it"><span>Scale</span>
        <span class="field-row"><input type="number" id="attach-scale" min="0.001" max="1000" step="0.05" value=${p.scale}
          onChange=${(e) => { const v = parseFloat(e.target.value); if (Number.isFinite(v) && v > 0) move(a.id, { scale: v }); }} /><span class="muted unit">×</span></span></label>
    </div>` : null}
    ${error ? html`<p class="warn-note" role="alert">${error}</p>` : null}
    <div class="insp-actions"><button type="button" class="ghost" id="attach-add" disabled=${items.length >= 16} title="Find a model of this game to attach to one of this model's bones" onClick=${open}>${Icon.box(14)} Attach a model…</button></div>
  </section>`;
}

/** A number box saved to the Generate settings. What's typed is kept while the tab draws again
 * (a progress update, a toast going) until it's saved on leaving the box. */
export function NumberField({ id, label, value, step, min, max, unit, title, onChange }) {
  const [typed, setTyped] = useState(null); // { over: the value it was typed over, text }
  const shown = typed && typed.over === value ? typed.text : value;
  return html`<label class="field-block" title=${title}><span>${label}</span>
    <span class="field-row"><input type="number" id=${id} value=${shown} step=${step} min=${min} max=${max}
      onInput=${(e) => setTyped({ over: value, text: e.target.value })}
      onChange=${(e) => { const v = parseFloat(e.target.value); setTyped(null); if (Number.isFinite(v)) onChange(v); }} />${unit ? html`<span class="muted unit">${unit}</span>` : null}</span></label>`;
}

/** Whether step 1's mesh for the mesh settings as they are is kept by the engine: { kept, vertices, triangles }. */
function useMeshKept(call, m, args, s, run) {
  const [kept, setKept] = useState(null);
  useEffect(() => {
    let live = true;
    call("enhance_mesh", { sid: m.sid, ...args.json, settings: { target_vertices: s.target_vertices, method: s.method, smooth: s.smooth } })
      .then((r) => live && setKept(r), () => live && setKept(null));
    return () => { live = false; };
  }, [args.key, s.target_vertices, s.method, s.smooth, !!run]); // again after each job of this page's, stopped ones too
  return kept;
}

/** A job's progress with its Stop button. */
export function JobProgress({ run, setRun, id }) {
  if (!run) return null;
  return html`<div class="job-progress" id=${id}><progress max="1" value=${run.progress}></progress><small class="muted">${run.message}</small>
    ${run.job ? html`<button type="button" class="ghost compact danger-text" id=${`${id}-stop`} disabled=${!!run.stopping} title="Stop; the model shown stays as it is"
      onClick=${() => { setRun({ ...run, stopping: true, message: "Stopping…" }); stopJob(run.job); }}>${run.stopping ? "Stopping…" : "Stop"}</button>` : null}</div>`;
}

/** Mesh: step 1, the model's vertices evened out to the count chosen (upsampled, or decimated by isotropic remeshing). */
function MeshTab({ m, args, stats, s, set, run, setRun, call, result, generate, printScale }) {
  const [error, setError] = useState(null);
  const methods = info().methods || [];
  const kept = useMeshKept(call, m, args, s, run);
  const spacing = spacingMm(stats.area_m2, s.target_vertices);
  const go = async () => {
    setError(null);
    try {
      const r = await generate("mesh");
      toast(r.kept ? "Evened out with these settings already: shown" : `Evened out: ${plural(r.stats.vertices, "vertex", "vertices")}. Displace adds the texture detail.`);
    } catch (e) { if (e.stopped) toast("Stopped evening out"); else setError(msg(e)); }
  };
  return html`<div class="tab-pad" id="mesh-tab">
    <section class="insp-section"><h3>Even out the vertices <${TipButton} tab="mesh" /></h3>
      <${Tip} tab="mesh" summary="Step 1: the model's triangles are remade at one even size.">So the texture detail has vertices to move, and large
        flat areas get no more than they need. Above the model's own count that upsamples it; below it, isotropic remeshing decimates it.<//>
      <${NumberField} id="target-vertices" label="Vertices" value=${s.target_vertices} step=${250000} min=${1000} max=${50000000}
        title="How many vertices the model gets. More keeps finer texture detail and makes a bigger file." onChange=${(v) => set({ target_vertices: Math.round(v) })} />
      <small class="muted" id="spacing">About ${spacing ? `${spacing < 1 ? spacing.toFixed(2) : spacing.toFixed(1)} mm` : "–"}${spacing ? gameMm(spacing, printScale) : null} between vertices (now ${num(stats.vertices)} vertices).</small>
      <label class="field-block"><span>Method</span><select id="method" value=${s.method} onChange=${(e) => set({ method: e.target.value })}>
        ${methods.map((x) => html`<option key=${x.id} value=${x.id} disabled=${!x.available}>${x.label}${x.available ? "" : ` (${x.missing || "not installed"})`}</option>`)}</select></label>
      <label class="check-row" title="New vertices follow the curve the model's shading describes, so low-poly cylinders and blades print round instead of faceted. Flat-shaded parts stay flat.">
        <input type="checkbox" id="smooth" checked=${s.smooth} onChange=${(e) => set({ smooth: e.target.checked })} /><span>Round off curved surfaces</span></label>
      ${s.method === "subdivide" && s.target_vertices <= stats.vertices ? html`<p class="insp-note" id="mesh-fewer">Adaptive subdivision only adds vertices: to go below the model's ${num(stats.vertices)}, choose isotropic remeshing.</p>` : null}
      ${kept?.kept ? html`<p class="insp-note" id="mesh-kept">${Icon.check(14)} Done: ${num(kept.vertices)} vertices, ${num(kept.triangles)} triangles. Kept while you work on the textures and the displacement.</p>` : null}
      <div class="insp-actions enhance-go"><button type="button" class="primary" id="mesh-run" disabled=${!!run || !stats.triangles} onClick=${go}>${run?.kind === "mesh" ? "Evening out…" : kept?.kept ? "Show the evened-out model" : "Even out the vertices"}</button></div>
      <${JobProgress} run=${run?.kind === "mesh" ? run : null} setRun=${setRun} id="mesh-progress" />
      ${error ? html`<p class="warn-note" role="alert" id="mesh-error">${error}</p>` : null}
    </section>
    ${result && result.displaced === false ? html`<section class="insp-section" id="mesh-shown"><h3>Shown</h3>
      <p class="muted">The 3D view's Enhanced model is the evened-out one, not displaced yet: ${num(result.stats.vertices)} vertices, ${num(result.stats.faces)} triangles.</p></section>` : null}
    ${kept?.kept || (result && result.displaced === false) ? html`<${NextStep} id="mesh-next" steps=${[
      { tab: "displace", label: "Displace", title: "Step 2: push the vertices in and out by the textures' detail" }]} />` : null}
  </div>`;
}

/** Displace: step 2, the evened-out mesh's vertices pushed by the detail in the textures. */
function DisplaceTab({ m, args, stats, s, set, run, setRun, call, sendSettings, result, stale, over, setOver, strengths, setStrengths, generate, variation, printScale }) {
  const [error, setError] = useState(null);
  const kept = useMeshKept(call, m, args, s, run);
  const maps = useTextureMaps(call, m, args, s, over, run, sendSettings);
  const have = m.textures.map((t) => t.key);
  const detailOf = (mat, i) => (i in over ? over[i] : (s.source === "height" ? mat.height : mat.normal) || "");
  const ready = (maps?.maps || []).filter((x) => x.ready).length, total = (maps?.maps || []).length;
  const go = async () => {
    setError(null);
    try {
      const r = await generate("both");
      toast(r.kept ? "Already generated with these settings" : `Displaced: ${plural(r.stats.vertices, "vertex", "vertices")}${r.mesh_reused ? "" : " (evened out first)"}`);
    } catch (e) { if (e.stopped) toast("Stopped displacing"); else setError(msg(e)); }
  };
  return html`<div class="tab-pad" id="displace-tab">
    <section class="insp-section"><h3>Raise the texture detail <${TipButton} tab="displace" /></h3>
      <${Tip} tab="displace" summary="Step 2: the evened-out mesh's vertices are pushed in and out by the relief the textures describe.">Change these
        and displace again as often as you like; step 1 and the upscaled textures are kept.<//>
      <label class="field-block"><span>From</span><select id="source" value=${s.source} onChange=${(e) => { setOver({}); set({ source: e.target.value }); }}>
        <option value="normal">Normal maps (turned into height)</option><option value="height">Height or grayscale maps</option><option value="none">Nothing (the evened-out mesh as it is)</option></select></label>
      ${s.source === "normal" ? html`<${NumberField} id="strength" label="Strength" value=${s.strength} step=${0.25} min=${0} max=${50}
        title="1 makes the relief the normal map describes; more exaggerates it." onChange=${(v) => set({ strength: v })} />` : null}
      ${s.source === "height" ? html`<${NumberField} id="height-range" label="Height range" value=${s.height_range_mm} step=${0.1} min=${0} max=${100} unit="mm"
        title="How far white stands above black." onChange=${(v) => set({ height_range_mm: v })} />` : null}
      ${s.source !== "none" && m.materials.length && m.materials.every((mat, i) => !detailOf(mat, i)) ? html`<p class="warn-note" id="displace-nothing">
        None of this model's materials has a ${s.source === "height" ? "height map" : "normal map"}, so displacing would leave the evened-out mesh as it is.
        Choose a texture for a material below, or find the model's textures (<a href="#" onClick=${(e) => { e.preventDefault(); goTab("textures"); }}>Textures panel</a>).</p>` : null}
      ${s.source !== "none" ? html`<div class="field-block" id="detail-maps"><span>Detail texture for each material</span>
        <div class="mat-row mat-head" id="detail-maps-head" aria-hidden="true"><span>Material</span>
          <span title="The texture whose relief is pushed into this material's part of the model">Texture</span>
          <span title="How strongly, on top of the overall strength: 1 as it is, 0 leaves this material flat">Strength</span></div>
        ${m.materials.map((mat, i) => html`<label class="mat-row" key=${i} title=${mat.details.join("\n")}><span class="mat-name">${mat.name}</span>
          <select data-material=${i} value=${detailOf(mat, i)} onChange=${(e) => setOver({ ...over, [i]: e.target.value })}>
            <option value="">None</option>${have.map((k) => html`<option key=${k} value=${k}>${m.textures.find((t) => t.key === k).name}</option>`)}</select>
          <input type="number" class="mat-strength" data-strength=${i} value=${strengths[i] ?? 1} step=${0.25} min=${0} max=${20}
            title="Strength for this material alone, on top of the overall strength" aria-label=${`Strength for ${mat.name}`}
            onChange=${(e) => { const v = parseFloat(e.target.value); if (Number.isFinite(v)) setStrengths({ ...strengths, [i]: v }); }} /></label>`)}</div>` : null}
      ${s.source !== "none" ? html`<details class="more-settings"><summary>More settings</summary>
        ${s.source === "normal" ? html`<label class="field-block" title="Which way the normal maps' green channel points. Automatic uses the game's own convention, or reads it from the texture for other models."><span>Normal map green</span>
          <select id="green" value=${s.green} onChange=${(e) => set({ green: e.target.value })}><option value="auto">Automatic</option><option value="directx">DirectX (Y−)</option><option value="opengl">OpenGL (Y+)</option></select></label>
        <${NumberField} id="detail-radius" label="Detail radius" value=${s.detail_fraction} step=${0.01} min=${0} max=${0.5}
          title="Keeps relief finer than this share of the texture's width. Larger keeps broader shapes; 0 keeps everything (and may bulge)." onChange=${(v) => set({ detail_fraction: v })} />
        <label class="field-block" title="Where the normal map's slopes are added up into heights. On the model's surface is seamless across UV seams and keeps broader shapes; per texture is how version 0.1 worked."><span>Turn slopes into height</span>
          <select id="integration" value=${s.integration} onChange=${(e) => set({ integration: e.target.value })}>
            <option value="mesh">On the model's surface</option><option value="texture">On each texture (v0.1)</option></select></label>
        ${s.integration === "mesh" ? html`<${NumberField} id="edge-keeping" label="Edge keeping" value=${s.edge_keeping} step=${0.25} min=${0} max=${1}
          title="0 to 1. Stops slopes that no real surface could have (hand-painted detail, compression noise) from smearing into their surroundings. Slower; on clean maps it can soften relief." onChange=${(v) => set({ edge_keeping: v })} />` : null}
        <label class="check-row" title="Where the specular or metallic mask changes sharply (a gem in its setting, trim on leather), the surfaces either side are allowed to sit at their own heights.">
          <input type="checkbox" id="edge-hints" checked=${s.edge_hints} onChange=${(e) => set({ edge_hints: e.target.checked })} /><span>Use specular/metallic edges</span></label>
        <${NumberField} id="albedo-detail" label="Detail from the colour texture" value=${s.albedo_detail_mm} step=${0.05} min=${0} max=${5} unit="mm (0: off)"
          title="Adds fine relief guessed from the colour texture: darker than its surroundings reads as deeper (grooves, stitching). Painted patterns can turn into bumps, so keep it small." onChange=${(v) => set({ albedo_detail_mm: v })} />
        <label class="check-row" title="Some materials layer a small tiled normal map on top (leather grain, cloth weave). Adds it as extra fine relief; it is about 0.1 mm deep at print size.">
          <input type="checkbox" id="detail-normals" checked=${s.detail_normals} onChange=${(e) => set({ detail_normals: e.target.checked })} /><span>Add detail normal maps</span></label>
        ${s.detail_normals ? html`<${NumberField} id="detail-strength" label="Detail map strength" value=${s.detail_strength} step=${0.25} min=${0} max=${20}
          onChange=${(v) => set({ detail_strength: v })} />` : null}` : null}
        <${NumberField} id="clamp" label="Most displacement" value=${s.max_displacement_mm} step=${0.1} min=${0} max=${100} unit="mm (0: no limit)"
          title="No vertex moves further than this." onChange=${(v) => set({ max_displacement_mm: v })} />
        <label class="check-row" title="Where a part is thin (a blade's edge, a claw's tip, a cape hanging close to the body), its relief is lowered smoothly so it can't push through the surface behind or beside it. Thick parts and open areas keep all their relief.">
          <input type="checkbox" id="thin-parts" checked=${s.thin_parts} onChange=${(e) => set({ thin_parts: e.target.checked })} /><span>Keep thin parts from clipping</span></label>
        ${s.thin_parts ? html`<${NumberField} id="thin-room" label="Room the relief may use" value=${Math.round((s.thin_room ?? 0.8) * 100)} step=${5} min=${10} max=${100} unit="% of the room"
          title="How close relief may come to the surface behind or beside it. 80 % leaves a fifth of the gap or thickness free; lower keeps thin parts thicker, 100 lets relief come right up to it."
          onChange=${(v) => set({ thin_room: Math.min(Math.max(v, 10), 100) / 100 })} />` : null}
        <p class="muted">Cleaning up and upsampling the normal maps is on the <a href="#" onClick=${(e) => { e.preventDefault(); ui.set({ inspectorAsk: { page: "model", tab: "textures" } }); }}>Textures tab</a>.</p>
      </details>` : null}
    </section>
    <section class="insp-section">
      <ul class="ls-list" id="displace-status">
        <li><span>Step 1 · Mesh</span><span class=${kept?.kept ? "" : "muted"} id="displace-mesh-state">${kept?.kept ? `${num(kept.vertices)} vertices, kept` : "runs first, with the Mesh tab's settings"}</span></li>
        ${s.source === "normal" && total ? html`<li><span>Textures</span><span class=${ready === total ? "" : "muted"} id="displace-maps-state">${ready === total ? `${plural(total, "normal map")} ready` : `${ready} of ${total} ready; the rest are made first`}</span></li>` : null}
      </ul>
      <div class="insp-actions enhance-go"><button type="button" class="primary" id="displace-run" disabled=${!!run || !stats.triangles} onClick=${go}>${run?.kind === "displace" ? "Displacing…" : result && result.displaced !== false ? "Displace again" : "Displace"}</button></div>
      <${JobProgress} run=${run?.kind === "displace" ? run : null} setRun=${setRun} id="displace-progress" />
      ${error ? html`<p class="warn-note" role="alert" id="enhance-error">${error}</p>` : null}
    </section>
    ${result ? html`<section class="insp-section" id="enhance-result"><h3>${result.displaced === false ? "Evened out, not displaced yet" : "Enhanced"}</h3>
      ${stale ? html`<p class="insp-note">Made with other parts, options or pose than those chosen now: displace again to include the change.</p>` : null}
      <dl class="insp-dl">
        <dt>Vertices</dt><dd>${num(result.stats.vertices)} <span class="muted">from ${num(result.stats.source_vertices)}</span></dd>
        <dt>Triangles</dt><dd>${num(result.stats.faces)}</dd>
        <dt>Size</dt><dd>${sizeText(result.size_mm)}${result.size_mm ? gameMm(result.size_mm[2], printScale) : null}</dd>
        <dt>Relief</dt><dd id="relief">up to ${result.stats.max_displacement_mm.toFixed(2)} mm${gameMm(result.stats.max_displacement_mm, printScale)}</dd>
        ${result.stats.thin_capped != null ? html`<dt title="Relief lowered where a part is thin or close to another, so it doesn't push through it (More settings)">Thin parts</dt>
          <dd id="thin-result">${result.stats.thin_capped ? html`${plural(result.stats.thin_capped, "vertex", "vertices")} lowered, by up to ${result.stats.thin_max_reduction_mm.toFixed(2)} mm${" "}
            <span class="muted">(${Math.round(result.stats.thin_kept_percent)} % of the relief kept)</span>` : "nothing needed lowering"}</dd>` : null}</dl>
      ${result.fields.length ? html`<ul class="ls-list field-list">${result.fields.map((f, i) => html`<li key=${i}><span>${f.material}<small class="muted">${[f.texture, f.convention, ...(f.steps || [])].filter(Boolean).join(" · ")}</small></span>
        <span class="muted" title="One texture pixel covers this much of the model">${f.texel_mm.toFixed(2)} mm/px${gameMm(f.texel_mm, printScale)}</span></li>`)}</ul>` : null}
      ${result.warnings.map((w, i) => html`<p class="insp-note" key=${i}>${w}</p>`)}
      ${result.displaced !== false ? html`<${NextStep} id="displace-next" steps=${[
        { tab: "export", label: "Export", title: "Write the enhanced model to a file, or hand it to Model Workshop to make it watertight, cut it or paint it" }]} />` : null}
    </section>` : null}
    <${Variations} m=${m} result=${result} run=${run} setRun=${setRun} variation=${variation} />
  </div>`;
}

/** When a variation was saved, as a short date and time in the system's own way. */
const madeText = (iso) => {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso || "" : d.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
};

/** Saved variations: the enhanced model shown kept under a name of one's own, with what it was made with, and those
 *  kept before, each shown again, started from again, renamed or deleted. */
function Variations({ m, result, run, setRun, variation }) {
  const { vars } = variation;
  const [name, setName] = useState("");
  const [error, setError] = useState(null);
  const [renaming, setRenaming] = useState(null); // { id, name }
  if (!vars) return null;
  if (vars.why) return html`<section class="insp-section" id="variations"><h3>Saved variations</h3><p class="muted">${vars.why}</p></section>`;
  const items = vars.items || [];
  const savedAs = result?.variation ? items.find((v) => v.id === result.variation) : null;
  const act = async (p) => { setError(null); try { await p; } catch (e) { if (!e.stopped) setError(msg(e)); } };
  const save = () => act(variation.save(name.trim()).then((r) => { setName(""); toast(`Saved as ${r.variation.name}`); }));
  const rename = (v) => {
    const label = (renaming?.name || "").trim();
    setRenaming(null);
    if (label && label !== v.name) act(variation.rename(v, label));
  };
  return html`<section class="insp-section" id="variations"><h3>Saved variations</h3>
    <p class="muted">Keep the enhanced model under a name, with what it was made with, beside the model in its package folder:
      show or export it again later, or start from its settings.</p>
    ${!result ? html`<p class="muted" id="variation-none">Enhance the model first, then save it here.</p>`
      : savedAs ? html`<p class="insp-note" id="variation-shown">${Icon.check(14)} The enhanced model shown is saved as <b>${savedAs.name}</b>.</p>`
      : html`<div class="variation-save"><input id="variation-name" value=${name} disabled=${!!run} aria-label="Name for the variation"
          placeholder=${`${num(result.stats.vertices)} vertices`} onInput=${(e) => setName(e.target.value)}
          onKeyDown=${(e) => { if (e.key === "Enter") { e.preventDefault(); save(); } }} />
        <button type="button" class="primary compact" id="variation-save" disabled=${!!run} onClick=${save}>${run?.kind === "save" ? "Saving…" : "Save as variation"}</button></div>`}
    <${JobProgress} run=${run?.kind === "save" ? run : null} setRun=${setRun} id="variation-progress" />
    ${error ? html`<p class="warn-note" role="alert" id="variation-error">${error}</p>` : null}
    ${items.length ? html`<ul class="variation-list" id="variation-list">${items.map((v) => {
      const shown = result?.variation === v.id;
      const st = v.result?.stats || {};
      return html`<li key=${v.id} data-variation=${v.id} class=${shown ? "shown" : ""}>
        ${v.thumb ? html`<img alt="" width="56" height="56" loading="lazy" src=${binUrl("variation_thumb", { model: m.entry.id, id: v.id })} />` : html`<span class="variation-nothumb"></span>`}
        <div class="variation-text">
          ${renaming?.id === v.id ? html`<input class="variation-rename" value=${renaming.name} aria-label="New name" ref=${(el) => el && document.activeElement !== el && el.focus()}
              onInput=${(e) => setRenaming({ id: v.id, name: e.target.value })} onBlur=${() => rename(v)}
              onKeyDown=${(e) => { if (e.key === "Enter") { e.preventDefault(); rename(v); } else if (e.key === "Escape") { e.stopPropagation(); setRenaming(null); } }} />`
            : html`<b class="variation-name" title=${v.name}>${v.name}</b>`}
          <small class="muted">${madeText(v.made)} · ${num(st.vertices || 0)} vertices${v.result?.displaced === false ? ", evened out only" : `, relief up to ${(st.max_displacement_mm || 0).toFixed(2)} mm`}</small>
          <span class="variation-actions">
            <button type="button" class="ghost compact" data-act="show" disabled=${!!run || shown} title="Show it as the enhanced model, to look at or export"
              onClick=${() => act(variation.show(v))}>${shown ? "Shown" : "Show"}</button>
            <button type="button" class="ghost compact" data-act="settings" disabled=${!!run} title="Choose the settings, parts, options and pose it was made with again, to start from them"
              onClick=${() => variation.useSettings(v)}>Use its settings</button>
            <button type="button" class="ghost compact icon-btn" data-act="more" aria-label=${`More for ${v.name}`} title="More"
              onClick=${(e) => openMenu(e.currentTarget, [
                { id: "rename", label: "Rename…", icon: "edit", run: () => setRenaming({ id: v.id, name: v.name }) },
                { id: "show-folder", label: "Show in folder", icon: "folder", run: () => showInFolder(`${vars.folder}/${v.id}/variation.json`) },
                { sep: true },
                { id: "delete", label: "Delete…", icon: "trash", danger: true, run: () => variation.remove(v) },
              ])}>${Icon.more(15)}</button>
          </span></div></li>`;
    })}</ul>` : null}
  </section>`;
}

/** A folder's path as its last two parts ("…\Documents\Dark STL exports"), to show it short; the whole path goes in its tooltip. */
export function shortPath(p) {
  if (!p) return "";
  const sep = p.lastIndexOf("\\") > p.lastIndexOf("/") ? "\\" : "/";
  const parts = p.split(/[\\/]+/).filter(Boolean);
  return parts.length > 2 ? `…${sep}${parts.slice(-2).join(sep)}` : p;
}

/** Export: the model the 3D view shows (its Show picker) in one click as a GLB for Model Workshop, which the app opens
 *  there when it knows where Model Workshop is (Settings): Model Workshop makes it watertight, cuts it into pieces and
 *  paints it for a colour printer (Dark STL's Finish and Cut tabs and its painted 3MF moved there in 0.55.0). Or as
 *  STL, OBJ, PLY or GLB, in a folder. */
function ExportTab({ m, args, result, which, pose, posed, call, stats, printScale = 1, run = null }) {
  const saved = useStore(ui, (s) => s.exportOpts);
  const o = { ...EXPORT, ...(saved || {}) };
  const set = (patch) => setPref({ exportOpts: { ...o, ...patch } });
  const [name, setName] = useState("");
  const [folder, setFolder] = useState(o.folder);
  const [editing, setEditing] = useState(false); // the folder box shows the whole path while it's being edited
  const [where, setWhere] = useState({ fallback: "", painter: null }); // Settings' export folder, and Model Workshop when it's found
  const [busy, setBusy] = useState(null); // "file" | "painter": the export running
  const [done, setDone] = useState(null);
  const [opening, setOpening] = useState(false);
  const [error, setError] = useState(null); // { text, at: "painter" | "file" }: shown in the section it came from
  const presets = useStore(ui, (s) => s.exportPresets || []);
  const [naming, setNaming] = useState(null); // the name of a preset being saved
  useEffect(() => {
    api("settings_get").then((r) => setWhere({ fallback: r.export_dir, painter: r.model_painter_found || null }), () => {});
  }, []);
  const scaled = Math.abs(printScale - 1) > 1e-6 && !!stats?.clean?.game_size_mm?.length;
  const base = variantName(m.variant) || m.name;
  const auto = `${base}${poseSuffix(pose, posed)}${which === "enhanced" ? "_enhanced" : ""}`;
  const formats = info().formats || [];
  // a format the app no longer writes (a painted 3MF chosen before 0.55.0): the first it does
  const format = !formats.length || formats.some((f) => f.ext === o.format) ? o.format : formats[0].ext;
  const textured = format === ".obj" || format === ".glb";
  const fallback = where.fallback;
  const browse = async () => { const p = await pickFolder("Export to", folder || fallback); if (p) { setFolder(p); set({ folder: p }); } };
  const savePreset = () => {
    const n = (naming || "").trim();
    if (!n) { setNaming(null); return; }
    setPref({ exportPresets: [...presets.filter((p) => p.name !== n), { name: n, format, units: o.units, textures: !!(o.textures && textured), which }] });
    setNaming(null);
    toast(`Saved the export preset ${n}. The library's Export menus offer it too.`);
  };
  const usePreset = (p) => set({ format: p.format, units: p.units, textures: p.textures });
  const dropPreset = (p) => setPref({ exportPresets: presets.filter((x) => x.name !== p.name) });
  /** `preset`: "painter" for Model Workshop's GLB (textures and materials, Y up, <model>_for_workshop.glb), else the settings below. */
  const go = async (preset) => {
    setBusy(preset || "file"); setError(null); setDone(null);
    const named = name.trim() || (preset ? `${base}${poseSuffix(pose, posed)}` : auto);
    try {
      const { job } = await call("export", { sid: m.sid, which, ...args.json, folder: folder || null, name: named,
        ...(preset ? { preset, animations: !!o.painterAnimations } : { format, units: o.units, textures: o.textures }) });
      const r = await followJob(job, `Exporting ${named}${preset ? "_for_workshop.glb" : format}`);
      setDone({ ...r, preset: preset || null });
    } catch (e) { if (e.stopped) toast("Stopped exporting"); else setError({ text: msg(e), at: preset ? "painter" : "file" }); }
    setBusy(null);
  };
  const openInPainter = async () => {
    setOpening(true); setError(null);
    try {
      await api("painter_open", { path: done.path });
      toast(`Opening ${done.path.split(/[\\/]/).pop()} in Model Workshop`);
    } catch (e) { setError({ text: msg(e), at: done.preset ? "painter" : "file" }); }
    setOpening(false);
  };
  const painterHint = html`<small class="muted painter-hint" id="painter-hint">Model Workshop isn't set up here, so the file is only saved.
    Install it from <a href="https://github.com/DrFlGd/Model-Painter/releases" target="_blank" rel="noreferrer">its releases</a>, or say where it is in <a href="#/settings">Settings › General › Model Workshop</a>.</small>`;
  const errorNote = (at) => (error?.at === at ? html`<p class="warn-note" role="alert" id="export-error">${error.text}</p>` : null);
  const fileName = done ? done.path.split(/[\\/]/).pop() : "";
  // what comes next: Model Workshop (the main step after its own GLB), and the file in its folder
  const animText = done?.animations ? ` · ${done.animations} animation${done.animations === 1 ? "" : "s"}` : "";
  const doneBox = done ? html`<div class="export-done" id="export-done" role="status" data-preset=${done.preset}><p><b>Saved</b> ${fileName} <span class="muted">· ${bytesText(done.bytes)}${animText}</span></p>
      <p class="note-path muted" title=${done.path}>${shortPath(done.path)}</p>
      ${done.animations_left_out ? html`<p class="muted small" id="export-anims-left">${done.animations_left_out} more animation${done.animations_left_out === 1 ? " was" : "s were"} left out to keep the file a workable size${done.animations ? "; the one it's posed in comes first" : ""}.</p>` : null}
      ${done.animations_note ? html`<p class="info-note small" id="export-anims-note">${done.animations_note}</p>` : null}
      <${NextStep} id="export-next" steps=${[
        ...(where.painter ? [{ id: "painter-open", label: opening ? "Opening…" : "Open in Model Workshop", icon: "external", ghost: !done.preset, disabled: opening,
          title: `Open ${fileName} in Model Workshop (${where.painter}) to make it watertight, cut it into pieces or paint it for printing`, run: openInPainter }] : []),
        { id: "export-show", label: "Show in folder", icon: "folder", ghost: true, title: "Show the file in its folder", run: () => showInFolder(done.path) }]} />
      ${!where.painter && done.preset ? painterHint : null}</div>` : null;
  return html`<div class="tab-pad" id="export-tab">
    <${WorkingOn} id="export-working" which=${which} note=${which === "original" && !result ? "Make the enhanced model first (Mesh or Displace tab) to export the detailed version." : null} />
    ${run && ["mesh", "displace"].includes(run.kind) ? html`<p class="info-note small" id="export-while-enhancing">The model is being enhanced now. Export
      ${result ? "exports the enhanced model shown until then; export again once it's done for the new one" : "exports the original until it's done"}.</p>` : null}
    <section class="insp-section" id="export-painter"><h3>For Model Workshop</h3>
      <p id="painter-why">To make it watertight, cut it into pieces or paint it for a colour printer, export it for Model Workshop.</p>
      <p class="muted">A GLB with the textures and materials, Y up, named <b>${name.trim() || `${base}${poseSuffix(pose, posed)}`}_for_workshop.glb</b>.</p>
      ${m.animated ? html`<label class="check-row" title="The game's animations in the GLB, played on its skeleton, so Model Workshop can pose the model with them (the original model only: its mesh is weighted to the bones)">
        <input type="checkbox" id="export-painter-anims" checked=${!!o.painterAnimations} onChange=${(e) => set({ painterAnimations: e.target.checked })} />
        <span>Include the animations, to pose it in Model Workshop</span></label>` : null}
      <div class="insp-actions"><button type="button" class="primary" id="export-painter-run" disabled=${!!busy}
        title="Export the model shown as a GLB for Model Workshop" onClick=${() => go("painter")}>${Icon.download(15)} ${busy === "painter" ? "Exporting…" : "Export for Model Workshop"}</button></div>
      ${!where.painter && !done?.preset ? painterHint : null}
      ${errorNote("painter")}
      ${done?.preset ? doneBox : null}
    </section>
    <section class="insp-section" id="export-file"><h3>Save a file</h3>
    ${presets.length ? html`<div class="export-presets" id="export-presets" role="group" aria-label="Export presets">${presets.map((p) => html`<span key=${p.name} class="preset-chip">
      <button type="button" class=${`chip-btn${p.format === format && p.units === o.units ? " on" : ""}`} data-preset=${p.name} title=${`${p.format.slice(1).toUpperCase()}, ${p.units}${p.textures ? ", with textures" : ""}`}
        onClick=${() => usePreset(p)}>${p.name}</button><button type="button" class="ghost compact preset-drop" aria-label=${`Delete the preset ${p.name}`} title="Delete this preset" onClick=${() => dropPreset(p)}>${Icon.close(10)}</button></span>`)}</div>` : null}
    <label class="field-block"><span>Format</span><select id="export-format" value=${format} onChange=${(e) => set({ format: e.target.value })}>
      ${formats.map((f) => html`<option key=${f.ext} value=${f.ext}>${f.label} (${f.ext})</option>`)}</select></label>
    <label class="field-block" title="The unit the file's numbers are in; slicers take STL in millimetres"><span>Units</span><select id="export-units" value=${o.units} onChange=${(e) => set({ units: e.target.value })}>
      ${UNITS.map(([k, l]) => html`<option key=${k} value=${k}>${scaled && k === "mm" ? "Millimetres (the print size set on the Clean tab)" : scaled && k === "m" ? "Metres (print size ÷ 1000)" : l}</option>`)}</select></label>
    ${scaled ? html`<small class="muted" id="export-scaled">The Clean tab scales the model to print: ${sizeText(stats.size_mm)}, ×${printScale.toPrecision(3)} the game's ${sizeText(stats.clean.game_size_mm)}.</small>` : null}
    <label class="check-row" title="The colour textures beside the file (OBJ) or in it (GLB)"><input type="checkbox" id="export-textures" checked=${o.textures && textured} disabled=${!textured} onChange=${(e) => set({ textures: e.target.checked })} />
      <span>Include the colour textures${textured ? "" : " (OBJ and GLB only)"}</span></label>
    <label class="field-block"><span>Name</span><input type="text" id="export-name" value=${name} placeholder=${auto} onInput=${(e) => setName(e.target.value)} /></label>
    <div class="field-block"><span>Folder</span><div class="field-row">
      <input type="text" id="export-folder" value=${editing ? folder : shortPath(folder)} placeholder=${shortPath(fallback)} title=${folder || fallback}
        aria-label="Folder to export to" spellcheck="false"
        onFocus=${() => setEditing(true)} onBlur=${() => setEditing(false)}
        onInput=${(e) => setFolder(e.target.value)} onChange=${(e) => set({ folder: e.target.value.trim() })} />
      ${info().dialogs ? html`<button type="button" class="ghost" id="export-browse" onClick=${browse}>Browse…</button>` : null}</div>
      <small class="muted">${folder ? "" : "Empty: the export folder from Settings. "}Click it to see or change the whole path.</small></div>
    <div class="insp-actions"><button type="button" class="primary" id="export-run" disabled=${!!busy} onClick=${() => go(null)}>${Icon.download(15)} ${busy === "file" ? "Exporting…" : "Export"}</button>
      ${naming === null ? html`<button type="button" class="ghost compact" id="export-preset-save" title="Keep this format, these units and textures under a name: the library's Export menus offer it for many models at once"
        onClick=${() => setNaming("")}>Save as a preset…</button>` : null}</div>
    ${naming !== null ? html`<div class="field-row" id="export-preset-naming"><input type="text" id="export-preset-name" value=${naming} placeholder="Preset name, e.g. Resin STL" aria-label="Preset name"
        onInput=${(e) => setNaming(e.target.value)} onKeyDown=${(e) => { if (e.key === "Enter") { e.preventDefault(); savePreset(); } if (e.key === "Escape") { e.stopPropagation(); setNaming(null); } }} />
      <button type="button" class="primary compact" id="export-preset-ok" onClick=${savePreset}>Save</button>
      <button type="button" class="ghost compact" onClick=${() => setNaming(null)}>Cancel</button></div>` : null}
    ${errorNote("file")}
    ${done && !done.preset ? doneBox : null}
    <p class="muted export-note">STL and PLY are written Z-up, as slicers expect; OBJ and GLB Y-up. Game models often aren't watertight:
      Model Workshop makes them so (above), or check them in your slicer.</p>
    </section>
  </div>`;
}

/** A range slider whose value is sent when let go (each change works the result out again), shown as it moves. */
export function Slider({ id, label, value, min, max, step, text, hint, onChange }) {
  const [moving, setMoving] = useState(null);
  const shown = moving ?? value;
  return html`<label class="field-block"><span>${label} <b class="slider-value" id=${`${id}-value`}>${text(shown)}</b></span>
    <input type="range" id=${id} min=${min} max=${max} step=${step} value=${shown} onInput=${(e) => setMoving(Number(e.target.value))}
      onChange=${(e) => { setMoving(null); onChange(Number(e.target.value)); }} />
    ${hint ? html`<small class="muted">${hint}</small>` : null}</label>`;
}
