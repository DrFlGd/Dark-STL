// Open one model › From a game: pick a game (its install folder is filled in), its models are read (a job, quick
// the second time), search them by name, name in the game or file, and open one with the game behind it, without
// adding the game. The model page then shows PeekBanner: keep the model (Collect, for it alone) or add the game.
import { html, useState, useEffect, useRef } from "../lib/html.js";
import { useStore } from "../lib/store.js";
import { ui } from "./state.js";
import { Icon } from "./icons.js";
import { api, info, followJob, loadOverview, pickFolder, plural, showError, toast } from "./api.js";
import { Thumb } from "./thumbs.js";
import { GameBadge, CategoryIcon } from "./gameicons.js";

const PAGE = 100;

/** The folder to read `game` from: the library's own folder for it, else where it's installed. */
function folderFor(game, installs) {
  const ov = ui.get().overview;
  const lib = ov?.games?.find((g) => g.name === game)?.folders?.find((f) => !f.collected && !f.missing);
  if (lib) return lib.path;
  return (installs || []).find((i) => i.game === game)?.path || "";
}

export function FromGame({ onChosen, busy }) {
  const libGames = useStore(ui, (s) => s.overview?.games?.map((g) => g.name) || []);
  const games = [...new Set([...libGames, ...(info().games || []).filter((g) => g !== "Other models")])];
  const [installs, setInstalls] = useState(null);
  const [game, setGame] = useState(() => ui.get().lastPeekGame || libGames[0] || "");
  const [path, setPath] = useState("");
  const [typed, setTyped] = useState(false);
  const [peek, setPeek] = useState(null); // { id, game, library }
  const [reading, setReading] = useState("");
  const [error, setError] = useState(null);
  const [q, setQ] = useState("");
  const [kind, setKind] = useState("");
  const [found, setFound] = useState(null);
  const [limit, setLimit] = useState(PAGE);
  const [chosen, setChosen] = useState(null);
  const job = useRef(null);
  useEffect(() => {
    let live = true;
    api("game_installs").then((r) => { if (live) setInstalls(r.installs || []); }, () => { if (live) setInstalls([]); });
    return () => { live = false; if (job.current) api("job_stop", { id: job.current }).catch(() => {}); };
  }, []);
  // the folder found for the game, unless one was typed or chosen: asked of a ref, as this effect can run after a path
  // was typed (it was queued by the game being chosen just before)
  const typedNow = useRef(false);
  typedNow.current = typed;
  useEffect(() => { if (!typedNow.current) setPath(folderFor(game, installs)); }, [game, installs]);
  const read = async () => {
    const p = path.trim().replace(/^"|"$/g, "");
    if (!game) { setError("Choose the game first."); return; }
    if (!p) { setError(`Choose ${game}'s install folder: Dark STL didn't find it on this computer.`); return; }
    setError(null); setPeek(null); setFound(null); setChosen(null); setReading("Starting…");
    ui.set({ lastPeekGame: game });
    try {
      const r = await api("peek_start", { path: p, game });
      if (r.job) {
        job.current = r.job;
        await followJob(r.job, `Reading ${r.game}'s models`, (j) => setReading(`${j.message || "Reading"}${j.progress ? ` · ${Math.round(j.progress * 100)}%` : ""}`));
        job.current = null;
      }
      setPeek({ id: r.peek, game: r.game, library: !!r.library });
    } catch (e) {
      job.current = null;
      if (!e.stopped) setError(String(e.message || e));
    }
    setReading("");
  };
  useEffect(() => {
    if (!peek) return undefined;
    let live = true;
    const t = setTimeout(() => {
      api("peek_search", { peek: peek.id, q, category: kind, limit }).then((r) => { if (live) setFound(r); }, (e) => { if (live) setError(String(e.message || e)); });
    }, q ? 180 : 0);
    return () => { live = false; clearTimeout(t); };
  }, [peek?.id, q, kind, limit]);
  useEffect(() => { setLimit(PAGE); }, [q, kind]);
  useEffect(() => { onChosen(chosen); }, [chosen]);
  const browse = async () => { const p = await pickFolder(`Choose ${game || "the game"}'s install folder`, path || undefined); if (p) { typedNow.current = true; setPath(p); setTyped(true); } };
  const installed = (installs || []).some((i) => i.game === game);
  return html`<div class="from-game" id="from-game">
    <div class="field-block"><label class="field-label" for="peek-game">Game</label>
      <div class="field-row"><select id="peek-game" value=${game} disabled=${!!reading} onChange=${(e) => { setGame(e.target.value); setTyped(false); setPeek(null); setFound(null); setChosen(null); }}>
        ${!game ? html`<option value="" disabled>Choose…</option>` : null}
        ${games.map((g) => html`<option key=${g} value=${g}>${g}${libGames.includes(g) ? " (in the library)" : ""}</option>`)}
      </select></div></div>
    <div class="field-block"><label class="field-label" for="peek-path">Its folder</label>
      <div class="field-row"><input type="text" id="peek-path" value=${path} disabled=${!!reading} placeholder=${installs === null ? "Looking for it…" : "The game's install folder"}
          onInput=${(e) => { typedNow.current = true; setPath(e.target.value); setTyped(true); }} onKeyDown=${(e) => { if (e.key === "Enter") { e.preventDefault(); read(); } }} />
        ${info().dialogs ? html`<button type="button" class="ghost" id="peek-browse" disabled=${!!reading} onClick=${browse}>${Icon.folder(14)} Change…</button>` : null}
        <button type="button" class=${peek ? "ghost" : "primary"} id="peek-read" disabled=${!!reading || !game} onClick=${read}>${peek ? "Read again" : "List its models"}</button></div>
      ${!typed && path && installed ? html`<p class="muted small" id="peek-installed">Found on this computer.</p>` : null}
      ${!path && installs !== null && game ? html`<p class="muted small" id="peek-not-found">Dark STL didn't find ${game} on this computer: choose its install folder.</p>` : null}
    </div>
    ${reading ? html`<p class="muted" id="peek-reading" aria-live="polite">${Icon.refresh(13)} ${reading}. The first time a game's archives are read through once; after that its list is there at once.</p>` : null}
    ${error ? html`<p class="warn-note" id="peek-error" role="alert">${error}</p>` : null}
    ${peek ? html`<div class="peek-list">
      ${peek.library ? html`<p class="muted small" id="peek-in-library">${peek.game} is in your library: these are its models.</p>` : null}
      <div class="field-row"><label class="search small"><span class="visually-hidden">Search ${peek.game}</span>
        <input id="peek-q" type="search" value=${q} placeholder=${`Search ${peek.game} by name or file…`} autocomplete="off" spellcheck="false" onInput=${(e) => setQ(e.target.value)} /></label></div>
      ${found?.categories?.length > 1 ? html`<div class="chip-row" id="peek-kinds" role="group" aria-label="Kinds">
        <button type="button" class=${`chip-btn${!kind ? " on" : ""}`} aria-pressed=${!kind} onClick=${() => setKind("")}>All</button>
        ${found.categories.map((c) => html`<button type="button" key=${c.name} class=${`chip-btn${kind === c.name ? " on" : ""}`} data-kind=${c.name} aria-pressed=${kind === c.name}
          onClick=${() => setKind(kind === c.name ? "" : c.name)}>${c.name} <span class="muted">${c.count.toLocaleString()}</span></button>`)}</div>` : null}
      ${found?.notes?.length ? html`<p class="muted small" id="peek-notes">${found.notes[0]}</p>` : null}
      <div class="peek-body">
        <ul class="peek-rows" id="peek-rows" role="listbox" aria-label=${`Models of ${peek.game}`}>
          ${(found?.items || []).map((m) => html`<li key=${m.id} role="option" aria-selected=${chosen?.id === m.id} class=${chosen?.id === m.id ? "on" : ""} data-model=${m.id}
              onClick=${() => setChosen(m)} onDblClick=${() => { setChosen(m); onChosen(m, true); }}>
            <${CategoryIcon} name=${m.category} size=${15} />
            <span class="peek-name">${m.game_name || m.label}${m.game_name && m.game_name !== m.label ? html` <span class="muted">${m.label}</span>` : null}</span>
            <span class="muted peek-file">${m.name}</span></li>`)}
          ${found && !found.items.length ? html`<li class="muted" id="peek-none">${q ? `No model in ${peek.game} matches “${q}”.` : `No models were found in ${peek.game}'s folder.`}
            ${found.closest?.length ? html` Closest: ${found.closest.map((c, i) => html`${i ? ", " : ""}<a href="#" onClick=${(e) => { e.preventDefault(); setQ(c); }}>${c}</a>`)}` : null}</li>` : null}
          ${found && found.total > found.items.length ? html`<li class="peek-more"><button type="button" class="ghost compact" id="peek-more" onClick=${() => setLimit(limit + PAGE)}>
            Show more (${(found.total - found.items.length).toLocaleString()} left)</button></li>` : null}
        </ul>
        ${chosen ? html`<div class="peek-chosen" id="peek-chosen"><${Thumb} key=${chosen.id} id=${chosen.id} category=${chosen.category} />
          <b>${chosen.game_name || chosen.label}</b><span class="muted small">${chosen.category}${chosen.group ? ` · ${chosen.group}` : ""}</span>
          <span class="muted small">${chosen.name}</span>
          ${chosen.packed_game ? html`<span class="muted small">Unpacked from the game's archives when opened (only its own files).</span>` : null}</div>` : null}
      </div>
      ${found ? html`<p class="muted small">${plural(found.total, "model")}${q || kind ? " match" : ""}</p>` : null}
    </div>` : null}
  </div>`;
}

/** The model page's banner for a model opened from a game that isn't in the library. */
export function PeekBanner({ peek, model }) {
  const [busy, setBusy] = useState(false);
  const games = useStore(ui, (s) => s.overview?.games?.map((g) => g.name) || []);
  if (!peek || games.includes(peek.game) && !busy) return null;
  const keep = () => ui.set({ dialog: { type: "collect", game: peek.game, model: { id: model.id, label: model.label, category: model.category, group: model.group } } });
  const add = async () => {
    setBusy(true);
    try {
      const r = await api("peek_add", { id: model.id });
      const done = await followJob(r.job, `Adding ${peek.game}`);
      await loadOverview();
      toast(`Added ${peek.game}: ${plural(done.count, "model")}.`);
    } catch (e) { if (!e.stopped) showError(e); }
    setBusy(false);
  };
  return html`<div class="peek-banner" id="peek-banner" role="status">
    <${GameBadge} name=${peek.game} size=${16} />
    <span class="peek-text">Opened on its own from ${peek.game}. It isn't in your library.</span>
    <button type="button" class="ghost compact" id="peek-keep" title="Copy this model, with its textures and animations, into the app's library" onClick=${keep}>Keep this model…</button>
    <button type="button" class="ghost compact" id="peek-add-game" disabled=${busy} title=${`Add ${peek.root} to the library, from what was read`} onClick=${add}>${busy ? "Adding…" : `Add ${peek.game} to the library`}</button>
  </div>`;
}
