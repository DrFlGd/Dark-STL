// What the page offers for a problem the engine reports (service.py error_info): the button that deals with
// it. An error's `fix` is { action, label }; the actions are here. Used by error toasts, the page of a model
// that won't open, the game's Problems and folder notes.
import { html } from "../lib/html.js";
import { api, toast, showInFolder, loadOverview } from "./api.js";
import { routeHash } from "./context.js";
import { ui } from "./state.js";

const msg = (e) => String(e?.message || e);

/** The Oodle library picker: saves it in Settings, then runs `after` (open the model again, rescan). */
async function chooseOodle(after) {
  let path;
  try {
    path = (await api("pick_file", { title: "Find the game's Oodle library (oo2core_*.dll in its folder; bin\\x64\\oo2ext_7_win64.dll for Cyberpunk 2077)",
      patterns: ["Oodle (oo2core*.dll;oo2ext*.dll;liboo2core*;kraken.dll)", "All files (*.*)"] })).path;
  } catch (e) { toast(msg(e), { error: true }); return; }
  if (!path) { location.hash = routeHash("settings:tools"); return; } // no dialog here: the setting itself
  try { await api("settings_set", { oodle: path }); } catch (e) { toast(msg(e), { error: true }); return; }
  toast("Saved where Oodle is.");
  after?.();
}

async function chooseUsmap(after) {
  let path;
  try { path = (await api("pick_file", { title: "Choose the game's type mappings (.usmap)", patterns: ["Type mappings (*.usmap)", "All files (*.*)"] })).path; }
  catch (e) { toast(msg(e), { error: true }); return; }
  if (!path) { location.hash = routeHash("settings:tools"); return; }
  try { await api("settings_set", { usmap_add: path }); } catch (e) { toast(msg(e), { error: true }); return; }
  toast("Added the type mappings.");
  after?.();
}

/** A problem report (log, settings, folders, what the app knows), saved as a zip; offers to show it. */
export async function saveReport(about, folders) {
  try {
    const activity = (ui.get().activity || []).map(({ fix, ...a }) => ({ ...a, time: new Date(a.t).toISOString() }));
    const r = await api("report_save", { about: about || "", activity, folders: folders || undefined });
    toast(`Saved a problem report: ${r.name}`, { ms: 8000, action: { label: "Show in folder", run: () => showInFolder(r.path) } });
    return r;
  } catch (e) { toast(msg(e), { error: true }); return null; }
}

/** Do what `fix` offers; `after` runs once it's done (open the model again, rescan the folder). */
export async function runFix(fix, after, about) {
  switch (fix?.action) {
    case "oodle": return chooseOodle(after);
    case "usmap": return chooseUsmap(after);
    case "aes":
    case "file_lists":
      location.hash = routeHash("settings:tools");
      setTimeout(() => (document.getElementById(fix.action === "aes" ? "settings-unreal" : "settings-archives") || document.getElementById("settings-oodle"))?.scrollIntoView({ block: "start" }), 300);
      return null;
    case "report": return saveReport(about);
    case "rescan": {
      try { await api("folder_rescan", { path: fix.path }); await loadOverview(); toast("Rescanning the folder."); } catch (e) { toast(msg(e), { error: true }); }
      return null;
    }
    default: return null;
  }
}

/** The fix a folder note's words point to (notes are plain text: these are the ones that name a missing piece). */
export function noteFix(text) {
  const t = String(text || "").toLowerCase();
  if (/oodle|oo2core|oo2ext|kraken/.test(t) && /(wasn't|isn't|not) found|needs|choose|point/.test(t)) return { action: "oodle", label: "Choose the Oodle DLL…" };
  if (/\.usmap|type mappings/.test(t) && /need|without|add/.test(t)) return { action: "usmap", label: "Add type mappings…" };
  if (/\baes\b/.test(t)) return { action: "aes", label: "Add an AES key…" };
  if (/file lists?/.test(t) && /download|newer|names/.test(t)) return { action: "file_lists", label: "Get file lists…" };
  return null;
}

/** A button for `fix` (nothing when there is none). */
export function FixButton({ fix, after, about, id, className = "ghost compact" }) {
  if (!fix?.action) return null;
  return html`<button type="button" class=${`${className} fix-btn`} id=${id} data-fix=${fix.action} onClick=${() => runFix(fix, after, about)}>${fix.label}</button>`;
}
