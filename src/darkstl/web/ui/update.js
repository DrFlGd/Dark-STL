// Is there a newer Dark STL? The engine looks at GitHub's releases at most once a day (app/update.py; Settings ›
// General turns it off): Home shows a note when one is out (until it's put aside for that version), and About says
// which version is the latest, with Check now.
import { html, useState, useEffect } from "../lib/html.js";
import { useStore } from "../lib/store.js";
import { ui, setPref } from "./state.js";
import { api, showError } from "./api.js";
import { Icon } from "./icons.js";

const link = (href, text, id) => html`<a href=${href} id=${id} target="_blank" rel="noopener noreferrer">${text}</a>`;

/** Home's note that a newer version is out, with what's new and Not now (that version isn't mentioned again). */
export function UpdateNote() {
  const [u, setU] = useState(null);
  const seen = useStore(ui, (s) => s.updateSeen || "");
  useEffect(() => {
    let live = true;
    const t = setTimeout(() => api("update_check").then((r) => { if (live) setU(r); }, () => {}), 1500);  // after the library
    return () => { live = false; clearTimeout(t); };
  }, []);
  if (!u?.newer || u.latest === seen) return null;
  return html`<div class="info-note update-note" id="update-note" role="status">
    <p>${Icon.download(15)} <b>Dark STL ${u.latest} is out</b> <span class="muted">(you have ${u.current}).</span>
      ${link(u.url, "See what's new and download it", "update-link")}</p>
    <button type="button" class="ghost compact" id="update-later" onClick=${() => setPref({ updateSeen: u.latest })}>Not now</button>
  </div>`;
}

/** About's line: the version, whether a newer one is out, and Check now. */
export function AboutUpdate() {
  const [u, setU] = useState(null);
  const [busy, setBusy] = useState(false);
  const check = async (force) => {
    setBusy(true);
    try { setU(await api("update_check", { force })); } catch (e) { if (force) showError(e); }
    setBusy(false);
  };
  useEffect(() => { check(false); }, []);
  const when = u?.checked ? new Date(u.checked * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) : null;
  return html`<p id="about-update">
    ${!u ? html`<span class="muted">Looking for a newer version…</span>`
      : u.newer ? html`<b>Dark STL ${u.latest} is out.</b> ${link(u.url, "See what's new and download it", "about-update-link")}`
      : u.off ? html`<span class="muted">The daily look for a newer version is off (Settings › General).</span>`
      : u.latest ? html`${Icon.check(14)} This is the latest version.${when ? html` <span class="muted">Looked ${when}.</span>` : null}`
      : html`<span class="muted">${u.error || "Not known yet."}</span>`}
    ${" "}<button type="button" class="ghost compact" id="about-update-check" disabled=${busy} onClick=${() => check(true)}>Check now</button></p>`;
}
