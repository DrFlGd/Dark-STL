// What can be done to a game and its folders, the same from the sidebar's
// right-click menu, a game's ⋯ menu and Settings.
import { ui } from "./state.js";
import { api, followJob, loadOverview, showInFolder, toast, plural, bytesText, showError } from "./api.js";
import { forgetThumbs } from "./thumbs.js";

export async function rescanFolder(path) {
  try {
    const { job } = await api("folder_rescan", { path });
    loadOverview();
    const r = await followJob(job, `Rescanning ${path.split(/[\\/]/).pop()}`);
    forgetThumbs(); // the folder's previews are drawn again
    toast(`Found ${plural(r.count, "model")} in ${r.path}`);
  } catch (e) {
    showError(e);
  }
  loadOverview();
}

export function removeFolder(path, game) {
  ui.set({
    dialog: {
      type: "confirm", title: "Remove this folder from the library?", button: "Remove",
      text: `${path} and its models leave ${game}'s library. Nothing is deleted from your disk, and you can add the folder again later.`,
      run: async () => {
        await api("folder_remove", { path });
        await loadOverview();
        toast(`Removed ${path} from the library`);
      },
    },
  });
}

export const changeGame = (path, game) => ui.set({ dialog: { type: "change-game", path, game } });

/** Open the Unpack dialog for a game folder whose files are still in the game's archives. */
export const unpackFolder = (path, game) => ui.set({ dialog: { type: "unpack", path, game } });

/** What Unpack does, in a line (menus and button tips). */
export const UNPACK_HINT = "write the models in the game's archives out into the app's library";

/** Rename a model or file it in a folder of one's own (the library overlay). */
export const arrangeModel = (m) => ui.set({ dialog: { type: "arrange", model: m } });

/** Make one model of several (face, body and hair): a configuration with each of them as a part. */
export const combineModels = (m) => ui.set({ dialog: { type: "combine", model: m } });

/** Open the Collect dialog for a game, a place in it ({ game, category, group }) or one model ({ game, model }). */
export const collectInto = (scope) => ui.set({ dialog: { type: "collect", ...scope } });

const under = (file, folder) => {
  const f = folder.replace(/[\\/]+$/, "");
  return file.startsWith(f) && /[\\/]/.test(file.charAt(f.length));
};

/** Whether a model file is one of the copies Dark STL keeps in its own library folder. */
export function isCollected(file) {
  if (!file) return false;
  return (ui.get().overview?.games || []).some((g) => g.folders.some((f) => f.collected && under(file, f.path)));
}

const COLLECTED = "These are already the copies Dark STL keeps.";

/** The menu item that collects a game, or a place in it when `place` is given. */
export function collectItem(game, place) {
  const inApp = game.folders.length > 0 && game.folders.every((f) => f.collected);
  return { id: "game-collect", label: "Collect into the app…", sub: "copy the files its models need, so the game's folder isn't required", icon: "inbox",
    run: () => collectInto({ game: game.name, category: place?.category || null, group: place?.group || null }), disabled: inApp ? COLLECTED : false };
}

/** The menu item that collects one model (a catalog entry or an opened file). */
export function collectModelItem(m, game = m.game) {
  return { id: "collect", label: "Collect into the app…", icon: "inbox", disabled: isCollected(m.file) ? "This is already the copy Dark STL keeps." : false,
    run: () => collectInto({ game: game || null, model: { id: m.id, label: m.label || m.name, category: m.category || null, group: m.group || null } }) };
}

/** Draw the previews of some models again: { ids } or a place ({ game, category, group }). For previews an
 *  older version drew (without textures, say); the engine forgets them and they're drawn as they come into view. */
export async function redrawPreviews(scope, what) {
  try {
    const r = await api("thumbs_redraw", scope);
    forgetThumbs(scope.ids || null);
    toast(scope.ids ? `Drawing ${what} again.` : `Drawing ${plural(r.models, "preview")} in ${what} again as they come into view.`);
  } catch (e) {
    showError(e);
  }
}

/** The menu item that draws one model's preview again. */
export function redrawModelItem(m) {
  return { id: "redraw-preview", label: "Redraw preview", sub: "if its picture is out of date, such as missing its textures", icon: "image",
    run: () => redrawPreviews({ ids: [m.id] }, "its preview") };
}

/** The menu item that exports one model's files into a zip, to send for review. */
export function modelFilesItem(m, variant = null) {
  return { id: "model-files", label: "Export model files…", sub: "a zip of its files and a report, to send for review", icon: "download",
    run: () => ui.set({ dialog: { type: "model-files", model: { id: m.id, label: m.label || m.name }, variant } }) };
}

/** Read the names a game gives its models from its files again (its text and item tables). */
export async function readNames(game) {
  try {
    const { job } = await api("names_read", { game });
    const r = await followJob(job, `Reading ${game}'s names`);
    ui.set((s) => ({ libRev: (s.libRev || 0) + 1 }));
    await loadOverview();
    toast(r.named ? `${plural(r.named, "model")} in ${game} ${r.named === 1 ? "has" : "have"} ${r.named === 1 ? "its" : "their"} name from the game.`
      : `No names were found in ${game}'s files. Dark STL reads them from the FromSoftware games' item text and tables (Unpack copies them out of the game's archives).`, 7000);
  } catch (e) {
    if (!e.stopped) showError(e);
  }
}

/** Write a game's model packages again from the original game files kept beside them (after an update improved
 *  its importer), without the game installed. */
export async function rebuildFromOriginals(game) {
  try {
    const { job } = await api("originals_rebuild", { game });
    const r = await followJob(job, `Writing ${game}'s packages again`);
    forgetThumbs();
    await loadOverview();
    ui.set((s) => ({ libRev: (s.libRev || 0) + 1 }));
    const failed = r.failures ? ` · ${plural(r.failures, "model")} couldn't be read` : "";
    toast(`Wrote ${plural(r.written, "package")} of ${game} again from its original files${failed}`, 7000);
  } catch (e) {
    if (!e.stopped) showError(e);
  }
}

/** Delete the original game files kept beside a game's packages, once its packages are trusted. */
export function deleteOriginals(game, originals) {
  ui.set({
    dialog: {
      type: "confirm", title: `Delete the original files of ${game}?`, button: `Delete ${bytesText(originals.bytes)}`,
      text: `Frees ${bytesText(originals.bytes)} (${plural(originals.files, "file")} in ${originals.folder}). ${game}'s model packages stay `
        + "and open as before, but they can then only be written again (by a newer Dark STL) from the game itself, installed and in the library. "
        + "Collecting with \u201cKeep the original game files too\u201d keeps them again.",
      run: async () => {
        const r = await api("originals_delete", { game });
        await loadOverview();
        toast(`Deleted the original files of ${game}: ${bytesText(r.bytes)} freed`);
      },
    },
  });
}

/** The menu items for the original game files kept beside a game's packages. */
function originalsItems(game) {
  const o = game.originals;
  if (!o) return [];
  return [
    { sep: true }, { head: `Original game files (${bytesText(o.bytes)})` },
    { id: "originals-rebuild", label: "Write packages again from them", sub: "after an update improved how this game is imported; the game needn't be installed",
      icon: "refresh", run: () => rebuildFromOriginals(game.name) },
    { id: "originals-show", label: "Show in folder", icon: "folder", run: () => showInFolder(o.folder) },
    { id: "originals-delete", label: "Delete the original files…", sub: `frees ${bytesText(o.bytes)}; the packages stay`, icon: "trash", danger: true,
      run: () => deleteOriginals(game.name, o) },
  ];
}

/** The game's menu: add a folder to it, collect it, and each of its folders' actions. */
export function gameMenu(game, place) {
  const items = [
    { id: "game-add-folder", label: "Add another folder to this game…", icon: "plus", run: () => ui.set({ dialog: { type: "add-folder", game: game.name } }) },
    collectItem(game, place),
    { id: "game-redraw", label: place?.category ? "Redraw previews here" : "Redraw this game's previews", sub: "pictures drawn by an older version, without textures", icon: "image",
      disabled: game.count ? false : "There are no models here.",
      run: () => redrawPreviews({ game: game.name, category: place?.category || null, group: place?.group ?? null }, place?.group || place?.category || game.name) },
    { id: "game-names", label: "Read in-game names", sub: "name its models as the game does, from its item text", icon: "edit",
      disabled: game.folders.length ? false : "This game has no folder to read them from.", run: () => readNames(game.name) },
    ...originalsItems(game),
  ];
  for (const f of game.folders) {
    const name = f.path.split(/[\\/]/).filter(Boolean).pop();
    items.push({ sep: true }, { head: f.collected ? `${name} (kept by Dark STL)` : name });
    items.push({ id: "folder-show", label: "Show in folder", icon: "folder", run: () => showInFolder(f.path), disabled: f.missing ? "This folder isn't there any more." : false });
    if (f.packed) items.push({ id: "folder-unpack", label: "Unpack…", sub: UNPACK_HINT, icon: "inbox", run: () => unpackFolder(f.path, f.packed.game), disabled: f.missing ? "This folder isn't there any more." : false });
    items.push({ id: "folder-rescan", label: "Rescan", sub: "after unpacking or adding files", icon: "refresh", run: () => rescanFolder(f.path), disabled: f.missing ? "This folder isn't there any more." : false });
    items.push({ id: "folder-game", label: "Change game…", icon: "edit", run: () => changeGame(f.path, game.name) });
    items.push({ id: "folder-remove", label: "Remove from library…", icon: "trash", danger: true, run: () => removeFolder(f.path, game.name) });
  }
  return items;
}
