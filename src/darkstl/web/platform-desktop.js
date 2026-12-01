// The desktop app's side of platform.js: the engine reached through the window
// (desktop/src/main.rs), which passes each command to it over a pipe. Meshes and
// pictures come through the window's engine:// addresses (http://engine.localhost/
// on Windows), so <img> and fetch() work as they do with the local server.

const core = globalThis.__TAURI__.core;
const base = core.convertFileSrc("", "engine");

/** One of the engine's commands. Throws an Error with the engine's message. */
export async function api(cmd, args = {}) {
  try {
    return await core.invoke("api", { cmd, args });
  } catch (e) {
    throw engineError(String(e?.message || e));
  }
}

/** The engine's error as an Error: one sent whole (JSON: its words, kind, the fix offered, a ref) keeps those
 *  as the Error's `kind`, `fix`, `ref` and `detail`. */
function engineError(text) {
  if (text.startsWith("{")) {
    try {
      const e = JSON.parse(text);
      if (e && typeof e.error === "string") return Object.assign(new Error(e.error), { kind: e.kind, fix: e.fix, ref: e.ref, detail: e.detail });
    } catch { /* words that start with a brace */ }
  }
  return new Error(text);
}

export function binUrl(cmd, args = {}) {
  const q = new URLSearchParams(Object.fromEntries(Object.entries(args).filter(([, v]) => v != null)));
  return `${base}bin/${cmd}?${q}`;
}
