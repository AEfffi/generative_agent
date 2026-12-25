"use strict";

// Jede Karte hat eine eigene Seitenadresse. Auch eine lange laufende Vorhersage
// der vorherigen Seite kann damit kein Ergebnis in die neue Karte schreiben.
const DEFAULT_WORLD_MAP = "corridor";

function mapConfigUrl() {
  const id = new URL(location.href).searchParams.get("map");
  return id ? "/api/config?map=" + encodeURIComponent(id) : "/api/config";
}

function sceneDraftKey(id) {
  return "weltbaukasten/draft/" + id;
}

function currentSceneFile() {
  return { format: "weltbaukasten/v1", map_id: state.config.map_id, scene: state.scene, settings: currentSettings() };
}

function worldMapUrl(id) {
  const url = new URL(location.href);
  if (id === DEFAULT_WORLD_MAP) url.searchParams.delete("map");
  else url.searchParams.set("map", id);
  return url;
}

function openWorldMap(id, importedScene = null) {
  if (!state.config.maps.some((map) => map.id === id)) throw new Error("Unbekannte Karte: " + id);
  try {
    if (state.scene) sessionStorage.setItem(sceneDraftKey(state.config.map_id), JSON.stringify(currentSceneFile()));
    if (importedScene) sessionStorage.setItem(sceneDraftKey(id), JSON.stringify(importedScene));
  } catch {
    if (importedScene) {
      throw new Error("Der Browserspeicher ist gesperrt oder voll. Bitte zuerst die Karte wechseln und die Datei dort laden.");
    }
  }
  location.assign(worldMapUrl(id));
}

function showConfigError(error) {
  const mapId = new URL(location.href).searchParams.get("map");
  if (!mapId || mapId === DEFAULT_WORLD_MAP) {
    setStatus(`Server nicht erreichbar: ${error.message}`, true);
    $("dataset-label").textContent = "ohne Server";
    return;
  }
  setStatus(error.message, true);
  $("dataset-label").textContent = "Karte konnte nicht geladen werden";
  const link = html("a", { text: "Zur Startkarte" });
  link.href = worldMapUrl(DEFAULT_WORLD_MAP);
  $("map-note").replaceChildren(link);
  $("map-note").hidden = false;
}

async function restoreMapScene() {
  let saved;
  try {
    const key = sceneDraftKey(state.config.map_id);
    saved = sessionStorage.getItem(key);
    if (saved) sessionStorage.removeItem(key);
  } catch {
    // Der Baukasten funktioniert auch mit gesperrtem Browserspeicher.
  }
  if (!saved) return applyPreset();
  try {
    const draft = JSON.parse(saved);
    const checked = await api("/api/check", { scene: draft.scene });
    if (draft.settings) applySettings(draft.settings);
    setScene(checked.scene, checked);
  } catch (error) {
    await applyPreset();
    setStatus("Gespeicherte Szene konnte nicht geladen werden: " + error.message, true);
  }
}

function drawCrossingMap(map) {
  const group = $("layer-map");
  const [xmin, xmax, ymin, ymax] = map.view_bounds;
  const counts = map.background_histogram;
  if (counts?.length) {
    // numpy.histogram2d ist nach [x][y] geordnet, Bildzeilen laufen von oben nach unten.
    const raster = document.createElement("canvas");
    raster.width = counts.length;
    raster.height = counts[0].length;
    const ctx = raster.getContext("2d");
    const pixels = ctx.createImageData(raster.width, raster.height);
    const maximum = Math.log1p(Math.max(1, ...counts.map((column) => Math.max(...column))));
    for (let x = 0; x < raster.width; x++) {
      for (let y = 0; y < raster.height; y++) {
        const offset = 4 * ((raster.height - 1 - y) * raster.width + x);
        pixels.data.set([85, 135, 145, 130 * Math.log1p(counts[x][y]) / maximum], offset);
      }
    }
    ctx.putImageData(pixels, 0, 0);
    make("image", { x: xmin, y: -ymax, width: xmax - xmin, height: ymax - ymin,
      href: raster.toDataURL(), preserveAspectRatio: "none", "image-rendering": "pixelated" }, group);
  }
  const [cx, cy] = map.central_reference_m;
  const mark = tooltip(make("g", { stroke: "var(--accent)" }, group), map.reference_label);
  segment(mark, [cx - 0.13, cy], [cx + 0.13, cy], "map-reference");
  segment(mark, [cx, cy - 0.13], [cx, cy + 0.13], "map-reference");
}

function initMapControls() {
  const config = state.config;
  const select = $("map-select");
  select.replaceChildren(...config.maps.map((map) => new Option(map.label, map.id)));
  select.value = config.map_id;
  select.disabled = false;
  select.addEventListener("change", () => {
    try {
      openWorldMap(select.value);
    } catch (error) {
      select.value = config.map_id;
      setStatus("Kartenwechsel fehlgeschlagen: " + error.message, true);
    }
  });
  if (config.geometry) {
    drawCrossingMap(config.geometry);
    const note = $("map-note");
    note.hidden = false;
    note.textContent = "Schattierung zeigt gemessene Positionen (" + config.geometry.recording
      + "). Das Kreuz markiert die Referenz aus dem Trainingsfluss. " + config.geometry.geometry_note + ".";
    $("fit-corridor").textContent = "Kreuzung";
    $("fit-corridor").title = "Ganze Kreuzung zeigen (auch Doppelklick)";
    $("world").setAttribute("aria-label", "Kreuzung mit Personen und Vorhersagen");
    $("mirror-y").title = "y-Koordinaten an der Referenz aus dem Trainingsfluss spiegeln";
    $("mirror-x").title = "x-Koordinaten an der Referenz aus dem Trainingsfluss spiegeln";
  }
}
