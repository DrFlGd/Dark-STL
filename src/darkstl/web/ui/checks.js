// What a game folder needs and why its scan found what it found (the engine's checks.py): the ladder of checks
// (folder_diagnose), shown when a folder gave no models and from a folder's Check… button, with a folder report to
// save; and the Game setup card (game_setup) on a game's page: the Oodle library, an AES key, type mappings and
// file lists, only the rows that apply, each with its fix.
import { html, useState, useEffect } from "../lib/html.js";
import { api, loadOverview, showError, showInFolder, toast } from "./api.js";
import { FixButton } from "./fixes.js";
import { Dialog } from "./dialogs.js";

const MARK = { true: ["ok", "✓", "Fine"], false: ["bad", "✗", "The problem"], null: ["info", "–", "Worth knowing"] };

/** The steps of a ladder (or of the setup card): each with ✓, ✗ or –, what was found and its fix. */
export function Steps({ steps, id, after }) {
  return html`<ol class="check-steps" id=${id}>${steps.map((s, i) => {
    const [cls, mark, title] = MARK[String(s.ok)];
    return html`<li key=${i} class=${`check-${cls}`} data-ok=${String(s.ok)}>
      <span class="check-mark" title=${title} aria-label=${title}>${mark}</span>
      <span class="check-what"><b>${s.label}</b>${s.detail ? html` <span class="muted">${s.detail}</span>` : null}</span>
      ${s.ok !== true && s.fix ? html`<${FixButton} fix=${s.fix} after=${after} />` : null}</li>`;
  })}</ol>`;
}

/** The ladder of checks of a library folder, read when shown. */
export function Ladder({ path, id = "folder-checks" }) {
  const [steps, setSteps] = useState(null);
  const [error, setError] = useState(null);
  const read = () => api("folder_diagnose", { path }).then((r) => setSteps(r.steps), (e) => setError(String(e.message || e)));
  useEffect(() => { read(); }, [path]);
  if (error) return html`<p class="warn-note">${error}</p>`;
  if (!steps) return html`<p class="muted">Checking the folder…</p>`;
  return html`<${Steps} steps=${steps} id=${id} after=${() => api("folder_rescan", { path }).then(loadOverview).then(read).catch(showError)} />`;
}

/** Save a folder report and offer to show it. */
export async function saveFolderReport(path) {
  try {
    const r = await api("folder_report", { path });
    toast(`Saved a folder report: ${r.name}`, { ms: 8000, action: { label: "Show in folder", run: () => showInFolder(r.path) } });
  } catch (e) { showError(e); }
}

/** A folder's checks, from its Check… button. */
export function FolderCheck({ path, game }) {
  return html`<${Dialog} title=${`Check ${game}'s folder`} id="folder-check-dialog" onSubmit=${() => saveFolderReport(path)} submitLabel="Save a folder report…" cancelLabel="Close">
    <p class="note-path">${path}</p>
    <${Ladder} path=${path} />
    <p class="muted small">A folder report holds these checks, the folder's layout (names and sizes), the first bytes of its archives and the log's lines about it. No game files.</p>
  <//>`;
}

/** The Game setup card: what the game needs from outside its folders. Nothing shown for a game that needs nothing. */
export function GameSetup({ game }) {
  const [rows, setRows] = useState(null);
  const read = () => api("game_setup", { game }).then((r) => setRows(r.rows), () => setRows([]));
  useEffect(() => { read(); }, [game]);
  if (!rows?.length) return null;
  const missing = rows.filter((r) => r.ok === false).length;
  return html`<section class="insp-section" id="game-setup"><h3>Game setup ${missing ? html`<span class="badge warn-badge">${missing} missing</span>` : null}</h3>
    <${Steps} steps=${rows} id="game-setup-rows" after=${read} />
  </section>`;
}

