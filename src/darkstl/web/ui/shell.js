// Mounts the interface islands into the page: the menu, the main view for the
// current route (each page starts with its command bar), the status bar, the
// dialogs and the menu.
import { html, render } from "../lib/html.js";
import { useStore } from "../lib/store.js";
import { ui, initState } from "./state.js";
import { setContext, ctx, routeHash } from "./context.js";
import { api, toast, showError, followJob } from "./api.js";
import { watchQueue } from "./organise.js";
import { Sidebar } from "./sidebar.js";
import { StatusBar } from "./chrome.js";
import { Home } from "./home.js";
import { Browser } from "./browser.js";
import { SearchPage } from "./search.js";
import { ModelPage } from "./modelpage.js";
import { Settings } from "./settings.js";
import { About } from "./about.js";
import { CollectionPage } from "./collection.js";
import { QueuePage } from "./queue.js";
import { Dialogs } from "./dialogs.js";
import { ContextMenu, onWindowKey } from "./actions.js";
import { saveReport } from "./fixes.js";

function Main() {
  const route = useStore(ui, (s) => s.route);
  if (route === "settings" || route.startsWith("settings:")) return html`<${Settings} route=${route} />`;
  if (route === "queue") return html`<${QueuePage} />`;
  if (route === "starred" || route.startsWith("collection:")) return html`<${CollectionPage} key=${route} route=${route} />`;
  if (route === "about") return html`<${About} />`;
  if (route === "search") return html`<${SearchPage} />`;
  if (route.startsWith("model:")) return html`<${ModelPage} key=${route} route=${route} />`;
  if (route.startsWith("browse:")) return html`<${Browser} key=${route} route=${route} />`;
  return html`<${Home} />`;
}

export function mountShell(context) {
  setContext(context);
  window.__darkstl = ctx; // for tests
  initState(context.platform.store);
  const mount = (id, C) => { const el = document.getElementById(id); if (el) render(html`<${C} />`, el); };
  mount("sidebar-root", Sidebar);
  mount("main-root", Main);
  mount("statusbar", StatusBar);
  mount("dialog-root", Dialogs);
  mount("menu-root", ContextMenu);
  addEventListener("keydown", onWindowKey);
  listenForDrops();
  const start = context.platform.info?.start_file; // a model file the app was started with (Open with Dark STL)
  if (start) openPath(start);
  reattachJobs();
  sayRestarted();
}

/** After the engine stopped unexpectedly and the window started it again (platform-desktop.js reloads the page): say
 *  so, with a problem report to send (it holds what the engine printed, darkstl.crash.log). */
function sayRestarted() {
  let when = null;
  try { when = sessionStorage.getItem("darkstl.restarted"); sessionStorage.removeItem("darkstl.restarted"); } catch { /* nothing kept */ }
  if (!when || Date.now() - Number(when) > 60000) return;
  toast("Dark STL's engine stopped unexpectedly and was started again; what was open in it was closed. A problem report holds what it printed.",
    { ms: 15000, error: true, action: { label: "Save a problem report…", run: () => saveReport("after the engine stopped unexpectedly") } });
}

/** Work started before the window was reloaded (a scan, an export, a collect) is shown again in the status bar, with
 *  its Stop; the queue's own jobs are followed by the queue. */
export async function reattachJobs() {
  try {
    const [jobs, queue] = await Promise.all([api("jobs"), api("queue")]);
    const queued = new Set((queue?.items || []).map((i) => i.job).filter(Boolean));
    const shown = new Set((ui.get().jobs || []).map((j) => j.id));
    for (const j of jobs || []) {
      if (!j.stoppable || queued.has(j.id) || shown.has(j.id)) continue;
      followJob(j.id, j.label, null, j.started * 1000).catch(() => {});
    }
    if (queue?.active) watchQueue();
  } catch { /* nothing to show */ }
}

/** Open a file or folder given to the window (dropped on it, or the app started with it): a model file opens on its
 *  own page, a folder opens Add a game folder with it filled in. */
export async function openPath(path) {
  try {
    const c = await api("folder_check", { path });
    if (c.exists) { ui.set({ dialog: { type: "add-folder", path: c.path } }); return; }
    const m = await api("model_open", { path });
    location.hash = routeHash(`model:${m.id}`);
  } catch (e) { showError(e, { about: `Opening ${path}` }); }
}

/** Files dropped on the window: the desktop app's window gives their paths (Tauri's drag-drop event); a browser
 *  doesn't, so there the drop says how to open a file instead. */
function listenForDrops() {
  const ev = globalThis.__TAURI__?.event;
  if (ev?.listen) {
    ev.listen("tauri://drag-drop", (e) => {
      const paths = e?.payload?.paths || [];
      if (paths.length) openPath(paths[0]);
      if (paths.length > 1) toast(`Opened the first of ${paths.length} dropped files.`);
    }).catch(() => {});
    return;
  }
  addEventListener("dragover", (e) => { if ([...(e.dataTransfer?.types || [])].includes("Files")) e.preventDefault(); });
  addEventListener("drop", (e) => {
    if (![...(e.dataTransfer?.types || [])].includes("Files")) return;
    e.preventDefault();
    toast("A browser doesn't say where a dropped file is: use Open one model file (Ctrl+O) and paste its path.", 6000);
  });
}

export { ui };
