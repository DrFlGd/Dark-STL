// The engine's commands as the pages use them, the library overview, jobs
// followed in the status bar, and the message at the foot of the window.
import { ctx } from "./context.js";
import { ui } from "./state.js";

export const api = (cmd, args) => ctx.platform.api(cmd, args);
export const binUrl = (cmd, args) => ctx.platform.binUrl(cmd, args);
export const info = () => ctx.platform?.info || {};
export const plural = (n, one, many = `${one}s`) => `${Number(n).toLocaleString()} ${n === 1 ? one : many}`;
/** A size in bytes as people read it: "1.2 GB", "48.3 MB", "12 KB". */
export const bytesText = (n) => (n >= 1073741824 ? `${(n / 1073741824).toFixed(2)} GB` : n >= 1048576 ? `${(n / 1048576).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1024))} KB`);

let overviewTimer = null;
/** Read the games and their categories again (and keep reading while folders are being scanned). */
export async function loadOverview() {
  clearTimeout(overviewTimer);
  try {
    const ov = await api("overview", { lod: ui.get().lod });
    ui.set({ overview: ov });
    if (ov.scanning) overviewTimer = setTimeout(loadOverview, 700);
  } catch (e) {
    ui.set({ overview: { games: [], total: 0, scanning: false, error: String(e.message || e) } });
  }
}

/** About how long is left, in words: "about 40 s left", "about 3 min left", "about 1 h 20 min left". */
export function etaText(seconds) {
  if (seconds == null || !isFinite(seconds)) return "";
  if (seconds < 50) return `about ${Math.max(5, Math.round(seconds / 5) * 5)} s left`;
  const min = Math.round(seconds / 60);
  if (min < 60) return `about ${min} min left`;
  return `about ${Math.floor(min / 60)} h ${min % 60} min left`;
}

/** Follow a job in the status bar until it ends. Resolves with its result; rejects with its error
 *  (one with `stopped` set when the user stopped it: see stopJob). */
export function followJob(id, label, onProgress, since = null) {
  const started = since || Date.now();
  ui.set((s) => ({ jobs: [...s.jobs, { id, label, started, progress: 0, message: "", stoppable: false, stopping: false }] }));
  const done = (job) => {
    ui.set((s) => ({ jobs: s.jobs.filter((j) => j.id !== id) }));
    if (job?.state === "done" && Date.now() - started > 3000) noteActivity({ level: "done", text: `${label}: done`, ms: Date.now() - started });
    else if (job?.state === "stopped") noteActivity({ level: "info", text: `${label}: stopped` });
    else if (job?.state === "failed") noteActivity({ level: "error", text: `${label}: ${job.error || "failed"}`, ref: job.error_info?.ref, detail: job.error_info?.detail, fix: job.error_info?.fix });
  };
  return new Promise((resolve, reject) => {
    const poll = async () => {
      let job;
      try { job = await api("job", { id }); } catch (e) { done(); reject(e); return; }
      ui.set((s) => ({ jobs: s.jobs.map((j) => (j.id === id ? { ...j, progress: job.progress, message: job.message, stoppable: job.stoppable, stopping: job.stopping, eta: job.eta } : j)) }));
      onProgress?.(job);
      if (job.state === "running") { setTimeout(poll, 250); return; }
      done(job);
      if (job.state === "done") resolve(job.result);
      else {
        const info = job.error_info || {};
        reject(Object.assign(new Error(job.state === "stopped" ? "Stopped." : job.error || "The task failed without saying why."),
          { stopped: job.state === "stopped", kind: info.kind, fix: info.fix, ref: info.ref, detail: info.detail }));
      }
    };
    poll();
  });
}

/** Stop a job the status bar shows (generating, exporting, scanning, collecting). It ends at its next step. */
export async function stopJob(id) {
  ui.set((s) => ({ jobs: s.jobs.map((j) => (j.id === id ? { ...j, stopping: true, message: "Stopping…" } : j)) }));
  try { await api("job_stop", { id }); } catch (e) { showError(e); }
}

const ACTIVITY = 50;

/** Keep a line in Activity (the status bar's list of what happened: errors, finished work), newest first. */
export function noteActivity(entry) {
  const item = { t: Date.now(), level: "info", ...entry };
  ui.set((s) => ({ activity: [item, ...(s.activity || [])].slice(0, ACTIVITY), activitySeen: s.activitySeen || 0 }));
}

/** An error's words with what's known about it, for Copy details. */
export function errorDetails(e, about) {
  const lines = [String(e?.message || e)];
  if (about) lines.push(`While: ${about}`);
  if (e?.ref) lines.push(`Ref: ${e.ref}`);
  if (e?.detail) lines.push(`Detail: ${e.detail}`);
  if (e?.kind) lines.push(`Kind: ${e.kind}`);
  lines.push(`Dark STL ${info().version || ""}`);
  return lines.join("\n");
}

/** Show an error from the engine (or anything thrown): a red toast that stays a while, with the button that deals
 *  with it (choose the Oodle DLL, add type mappings, save a problem report) or Copy details; kept in Activity.
 *  `opts`: { about: what was being done, retry: run after the fix }. */
export function showError(e, opts = {}) {
  if (e?.stopped) return;
  const text = String(e?.message || e);
  const fix = e?.fix;
  const action = fix?.action ? { label: fix.label, run: () => import("./fixes.js").then((m) => m.runFix(fix, opts.retry, opts.about)) }
    : e?.ref || e?.detail ? { label: "Copy details", run: () => copyText(errorDetails(e, opts.about)) } : null;
  toast(text, { error: true, action, about: opts.about, ref: e?.ref, detail: e?.detail, fix });
}

async function copyText(text) {
  try { await navigator.clipboard.writeText(text); toast("Copied the details."); } catch { toast("Couldn't copy: select the text in Activity instead.", { error: true }); }
}

/** Show a short message at the foot of the window; on a model's page, at the top right of its 3D view, so it never
 *  covers the buttons under the view. `opts`: how long (ms), or { ms, action: { label, run }, error }: an error stays
 *  8 s, is shown in red and read out at once, and is kept in Activity. */
export function toast(text, opts = {}) {
  const o = typeof opts === "number" ? { ms: opts } : opts;
  const { error = false, action = null } = o;
  const ms = o.ms ?? (error ? 8000 : 3500);
  if (error) noteActivity({ level: "error", text, about: o.about, ref: o.ref, detail: o.detail, fix: o.fix });
  const el = document.getElementById("toast");
  if (!el) return;
  el.classList.toggle("toast-error", !!error);
  el.setAttribute("role", error ? "alert" : "status");
  el.setAttribute("aria-live", error ? "assertive" : "polite");
  const stage = document.getElementById("stage-canvas")?.getBoundingClientRect();
  el.classList.toggle("on-stage", !!stage?.width);
  if (stage?.width) {
    el.style.setProperty("--toast-top", `${Math.round(stage.top + 12)}px`);
    el.style.setProperty("--toast-right", `${Math.round(Math.max(12, innerWidth - stage.right + 12))}px`);
    el.style.setProperty("--toast-width", `${Math.round(Math.max(220, stage.width - 24))}px`);
  }
  const span = document.createElement("span");
  span.textContent = text;
  el.replaceChildren(span);
  if (action) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "toast-action";
    b.textContent = action.label;
    b.onclick = () => { el.hidden = true; action.run(); };
    el.append(b);
  }
  el.hidden = false;
  const hide = (after) => { clearTimeout(toast.timer); toast.timer = setTimeout(() => { el.hidden = true; }, after); };
  el.onmouseenter = () => clearTimeout(toast.timer);
  el.onmouseleave = () => hide(2500);
  hide(ms);
}

/** Show a file or folder in the system's file manager. */
export async function showInFolder(path) {
  try {
    const r = await api("open_path", { path });
    if (r?.inside) toast(`It's read from inside the game's archives, so its folder is shown: ${r.shown}`, 6000);
  } catch (e) { showError(e, { about: `Show in folder: ${path}` }); }
}

/** A folder from the system's dialog, or null (also null when the window has no dialogs). */
export async function pickFolder(title, start) {
  if (!info().dialogs) return null;
  try { return (await api("pick_folder", { title, start })).path || null; } catch (e) { toast(String(e.message || e)); return null; }
}

/** A file from the system's dialog, or null. `patterns` are "Name (*.a;*.b)" filters. */
export async function pickFile(title, patterns, start) {
  if (!info().dialogs) return null;
  try { return (await api("pick_file", { title, patterns, start })).path || null; } catch (e) { toast(String(e.message || e)); return null; }
}
