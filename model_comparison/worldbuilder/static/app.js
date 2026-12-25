"use strict";

// Darstellungskonstanten, von Hand gesetzt und nur für die Anzeige.
const ARROW_SECONDS = 1.0;  // Pfeillänge = Weg in dieser Zeit
const SNAP_M = 0.05;  // Raster beim Ziehen von Positionen (Alt hält es aus)
const SNAP_V = 0.05;  // Raster beim Ziehen von Geschwindigkeiten
const STANDING_MPS = 0.1;  // wie STANDING_SPEED_MPS im Python-Teil
const MAX_UI_SPEED = 2.5;  // Obergrenze beim Ziehen eines Pfeils
const BODY_RADIUS_M = 0.2;  // halbe Schulterbreite, wie WALL_MARGIN_M
const HIST_BIN_M = 0.1;  // Klassenbreite des Trefferbilds
const SCREEN_HALF_M = 2.5;  // halbe Länge der gezeichneten Schirmlinie
const MINI_RANGE_M = 2.0;  // seitlicher Bereich der kleinen Trefferbilder in der Tabelle
const SPREAD_RATIO = 0.1;  // Wackeln unter diesem Anteil der Streuung gilt als "Wiederholungen fast gleich"
const STANDING_DRIFT_M = 0.3;  // stehende Personen, die weiter laufen, gelten nicht mehr als festes Hindernis

const MODEL_COLORS = {
  moflow_student: "#d96a21", moflow_teacher: "#9c4a14", spdiff: "#8c4bac", gru: "#2577b5", cvm: "#7a7a74",
  agent: "#c62828",  // Agenten-Policy: Rot, die einzige Grundfarbe, die weder ein Modell noch ein Ausgang trägt
};
// weitere Modelle (z. B. Teacher V1–V3) bekommen diese Farben in der Reihenfolge der Modellliste
const EXTRA_COLORS = [  // von Hand gesetzt: von den festen Farben und den Ausgangsfarben gut unterscheidbar
  "#7a8b2a", "#3b4cc0", "#0f6b78", "#1aa3c4", "#6b5a2e", "#2b2b2b", "#9b8fd6", "#2e6b2e",
];
const SVG_NS = "http://www.w3.org/2000/svg";

const $ = (id) => document.getElementById(id);
const svg = $("world");
const layers = { grid: $("layer-grid"), results: $("layer-results"), scene: $("layer-scene") };

const state = {
  config: null,
  scene: null,
  info: { warnings: [], screen_distance: null },
  result: null,
  interference: null,
  decision: null,
  resultKey: null,
  quick: false,
  selected: null,
  view: null,
  drag: null,
  checkToken: 0,
  running: false,
  pending: null,
};

// ---------------------------------------------------------------- Hilfen

const formats = new Map();
function fmt(value, digits = 2) {
  if (value === null || value === undefined || !Number.isFinite(value)) return "–";
  if (!formats.has(digits)) {
    formats.set(digits, new Intl.NumberFormat("de-DE", { minimumFractionDigits: digits, maximumFractionDigits: digits }));
  }
  return formats.get(digits).format(value);
}
const pct = (value, digits = 0) => (Number.isFinite(value) ? `${fmt(100 * value, digits)} %` : "–");
const signed = (value, digits = 2) => (Number.isFinite(value)
  ? `${value > 0 ? "+" : value < 0 ? "−" : ""}${fmt(Math.abs(value), digits)}` : "–");
const round = (value, digits = 3) => Math.round(value * 10 ** digits) / 10 ** digits + 0;
const snap = (value, step) => round(Math.round(value / step) * step, 3);
const speedOf = (person) => Math.hypot(person.vx, person.vy);
// Ausgang je Zukunft: +1 rechts vorbei, -1 links vorbei, 0 Zusammenstoß, 2 nicht vorbei.
const OUTCOME_NAMES = { 1: "right", "-1": "left", 0: "collide", 2: "pending" };
const outcomeName = (value) => OUTCOME_NAMES[value] ?? "pending";
const OUTCOME_PARTS = ["right", "left", "collide", "pending"];
const sceneKey = (scene) => JSON.stringify([scene.persons, scene.target, scene.partner, scene.screen_distance]);
const modelInfo = (key) => state.config.models.find((model) => model.key === key);
function modelColor(key) {
  if (MODEL_COLORS[key]) return MODEL_COLORS[key];
  const extras = (state.config?.models ?? []).map((model) => model.key).filter((k) => !MODEL_COLORS[k]);
  const index = extras.indexOf(key);
  return index >= 0 && index < EXTRA_COLORS.length ? EXTRA_COLORS[index] : "#888";
}

async function api(path, body, mapId = state.config?.map_id) {
  const options = body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...body, map_id: mapId }),
  };
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({ error: `Antwort ${response.status}` }));
  if (!response.ok) throw new Error(data.error || `Fehler ${response.status}`);
  return data;
}

function setStatus(text, error = false) {
  const node = $("status");
  node.textContent = text;
  node.classList.toggle("error", error);
}

function html(tag, { className, text, title } = {}, ...children) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  if (title) node.title = title;
  node.append(...children);
  return node;
}

// ---------------------------------------------------------------- SVG-Bausteine (Welt: x nach rechts, y nach oben)

const X = (point) => point[0].toFixed(3);
const Y = (point) => (-point[1]).toFixed(3);

function make(tag, attributes, parent) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (parent) parent.append(node);
  return node;
}
const poly = (parent, points, cls) => make("polyline", { points: points.map((p) => `${X(p)},${Y(p)}`).join(" "), class: cls }, parent);
const polygon = (parent, points, cls) => make("polygon", { points: points.map((p) => `${X(p)},${Y(p)}`).join(" "), class: cls }, parent);
const circle = (parent, p, r, cls) => make("circle", { cx: X(p), cy: Y(p), r: r.toFixed(4), class: cls }, parent);
const segment = (parent, a, b, cls) => make("line", { x1: X(a), y1: Y(a), x2: X(b), y2: Y(b), class: cls }, parent);
function label(parent, p, content, cls, size, anchor = "start", baseline = "auto") {
  // Die Welt ist in Metern; der Rand um Beschriftungen muss deshalb mit der Schriftgröße skalieren.
  const node = make("text", { x: X(p), y: Y(p), class: cls, "font-size": size.toFixed(4),
    "stroke-width": (size * 0.25).toFixed(4), "text-anchor": anchor, "dominant-baseline": baseline }, parent);
  node.textContent = content;
  return node;
}
function tooltip(node, content) {
  make("title", {}, node).textContent = content;
  return node;
}

// ---------------------------------------------------------------- Start

async function init() {
  try {
    state.config = await api(mapConfigUrl());
  } catch (error) {
    showConfigError(error);
    return;
  }
  const { context, defaults, limits } = state.config;
  initMapControls();
  $("dataset-label").textContent = `${context.label} · ${context.past_frames} beobachtete Punkte, `
    + `${context.future_frames} vorhergesagt, je ${fmt(context.dt, 1)} s`;
  buildPresetSelect();
  buildModelList();
  $("repetitions").value = defaults.repetitions;
  $("repetitions").max = limits.repetitions;
  $("seed").value = defaults.seed;
  $("noise").value = defaults.noise_sigma;
  $("noise").max = limits.noise_sigma;
  $("noise-data").textContent = `Rauschen wie Trainingsdaten (σ = ${fmt(100 * defaults.noise_sigma_data, 1)} cm)`;
  $("threshold").value = defaults.threshold;
  $("display-repetitions").value = defaults.display_repetitions;
  $("display-repetitions").max = limits.display_repetitions;
  bindEvents();
  state.view = corridorView();
  renderView();
  await restoreMapScene();
  new ResizeObserver(() => renderView()).observe(svg);
  new ResizeObserver(() => renderCharts()).observe($("charts"));
}

function buildPresetSelect() {
  const select = $("preset-select");
  for (const preset of state.config.presets) select.append(new Option(preset.label, preset.name));
  select.value = state.config.default_preset;
  buildPresetParams();
}

function buildPresetParams() {
  const preset = state.config.presets.find((item) => item.name === $("preset-select").value);
  $("preset-description").textContent = preset.description;
  const box = $("preset-params");
  box.replaceChildren();
  for (const parameter of preset.parameters) {
    const field = html("label", { className: "field" },
      html("span", { text: parameter.unit ? `${parameter.label} [${parameter.unit}]` : parameter.label }));
    let input;
    if (parameter.options) {
      input = document.createElement("select");
      for (const [value, text] of parameter.options) input.append(new Option(text, value));
      field.classList.add("wide");
    } else {
      input = document.createElement("input");
      input.type = "number";
      input.min = parameter.minimum;
      input.max = parameter.maximum;
      input.step = parameter.step;
    }
    input.value = parameter.default;
    input.dataset.param = parameter.name;
    field.append(input);
    if (parameter.help) field.append(html("small", { text: parameter.help }));
    box.append(field);
  }
}

function buildModelList() {
  const box = $("model-list");
  box.replaceChildren();
  if (!state.config.models.length) {
    box.append(html("p", { className: "hint", text: "Für diese Karte ist kein trainiertes Modell verfügbar." }));
    $("predict").disabled = true;
    $("live").disabled = true;
  }
  for (const model of state.config.models) {
    const input = document.createElement("input");
    input.type = "checkbox";
    input.value = model.key;
    input.checked = true;
    const swatch = html("span", { className: "swatch" });
    swatch.style.background = modelColor(model.key);
    const meta = html("div", {
      className: "meta",
      text: model.deterministic ? "1 Zukunft je Aufruf, deterministisch" : `${model.samples} Zukünfte je Aufruf`,
      title: model.info?.checkpoint || model.info?.art || "",
    });
    const text = html("span", {}, html("strong", { text: model.label }), meta);
    if (model.info?.training_summary) text.append(html("div", { className: "meta", text: model.info.training_summary }));
    for (const warning of model.warnings) text.append(html("span", { className: "warn", text: `⚠ ${warning}` }));
    box.append(html("label", { className: "model" }, input, swatch, text));
  }
}

const selectedModels = () => [...$("model-list").querySelectorAll("input:checked")].map((input) => input.value);

// ---------------------------------------------------------------- Szene

async function applyPreset() {
  const values = {};
  for (const input of $("preset-params").querySelectorAll("[data-param]")) {
    values[input.dataset.param] = input.tagName === "SELECT" ? input.value : Number(input.value);
  }
  try {
    const data = await api("/api/preset", { name: $("preset-select").value, values });
    setScene(data.scene, data);
    setStatus("");
  } catch (error) {
    setStatus(error.message, true);
  }
}

function setScene(scene, info) {
  state.scene = structuredClone(scene);
  renderPersonsTable();
  syncSceneControls();
  if (info) applyInfo(info);
  else scheduleCheck(0);
  renderScene();
  updateStale();
  maybeLive();
}

function applyInfo(info) {
  state.info = { warnings: info.warnings || [], screen_distance: info.screen_distance ?? null };
  syncSceneControls();
  renderWarnings();
  renderScene();
}

function sceneChanged({ table = false } = {}) {
  if (table) renderPersonsTable();
  renderScene();
  updateStale();
  scheduleCheck();
  maybeLive();
}

let checkTimer = null;
function scheduleCheck(delay = 120) {
  clearTimeout(checkTimer);
  checkTimer = setTimeout(runCheck, delay);
}

async function runCheck() {
  const token = ++state.checkToken;
  try {
    const data = await api("/api/check", { scene: state.scene });
    if (token === state.checkToken) applyInfo(data);
  } catch (error) {
    if (token !== state.checkToken) return;
    state.info = { warnings: [`Szene ungültig: ${error.message}`], screen_distance: null };
    renderWarnings();
    renderScene();
  }
}

function pastTrack(person) {
  const { past_frames: frames, dt } = state.config.context;
  const points = [];
  for (let step = -(frames - 1); step <= 0; step += 1) {
    points.push([person.x + person.vx * step * dt, person.y + person.vy * step * dt]);
  }
  return points;
}

function numberInput(value, step, onValue) {
  const input = document.createElement("input");
  input.type = "number";
  input.step = step;
  input.value = round(value, 3);
  input.addEventListener("input", () => {
    const number = Number(input.value);
    if (input.value !== "" && Number.isFinite(number)) onValue(number);
  });
  return input;
}

function radio(name, checked, onChange) {
  const input = document.createElement("input");
  input.type = "radio";
  input.name = name;
  input.checked = checked;
  input.addEventListener("change", onChange);
  return input;
}

function renderPersonsTable() {
  const body = $("persons").tBodies[0];
  body.replaceChildren();
  const scene = state.scene;
  scene.persons.forEach((person, index) => {
    const row = body.insertRow();
    row.classList.toggle("is-target", index === scene.target);
    row.classList.toggle("is-partner", index === scene.partner);
    const target = radio("target", index === scene.target, () => {
      scene.target = index;
      if (scene.partner === index) scene.partner = null;
      sceneChanged({ table: true });
    });
    const partner = radio("partner", index === scene.partner, () => {
      scene.partner = index;
      sceneChanged({ table: true });
    });
    partner.disabled = index === scene.target;
    row.insertCell().append(target);
    row.insertCell().append(partner);
    row.cells[0].className = "center";
    row.cells[1].className = "center";
    const name = document.createElement("input");
    name.type = "text";
    name.maxLength = 12;
    name.value = person.label;
    name.addEventListener("input", () => {
      person.label = name.value.trim() || `P${index + 1}`;
      renderScene();
    });
    row.insertCell().append(name);
    for (const key of ["x", "y", "vx", "vy"]) {
      const input = numberInput(person[key], 0.05, (value) => {
        person[key] = value;
        sceneChanged();
      });
      input.dataset.person = index;
      input.dataset.key = key;
      row.insertCell().append(input);
    }
    const remove = html("button", { text: "×", title: "Person entfernen" });
    remove.type = "button";
    remove.disabled = scene.persons.length <= 1;
    remove.addEventListener("click", () => removePerson(index));
    row.insertCell().append(remove);
  });
  $("no-partner").checked = scene.partner === null;
}

function updateTableValues() {
  for (const input of $("persons").querySelectorAll("input[data-key]")) {
    if (document.activeElement === input) continue;
    input.value = round(state.scene.persons[Number(input.dataset.person)][input.dataset.key], 3);
  }
}

function syncSceneControls() {
  $("scene-name").value = state.scene.name;
  const auto = state.scene.screen_distance === null;
  $("screen-auto").checked = auto;
  $("screen-distance").disabled = auto;
  const shown = auto ? state.info.screen_distance : state.scene.screen_distance;
  if (document.activeElement !== $("screen-distance")) $("screen-distance").value = shown === null ? "" : round(shown, 2);
}

function addPerson() {
  const used = new Set(state.scene.persons.map((person) => person.label));
  const name = [..."CDEFGHIJKLMNOPQRSTUVWXYZ"].find((letter) => !used.has(letter)) || `P${state.scene.persons.length + 1}`;
  const { x0, x1, y0, y1 } = state.view;
  state.scene.persons.push({ label: name, x: snap((x0 + x1) / 2, SNAP_M), y: snap((y0 + y1) / 2, SNAP_M), vx: 0, vy: 0 });
  sceneChanged({ table: true });
}

function removePerson(index) {
  const scene = state.scene;
  if (scene.persons.length <= 1) return;
  scene.persons.splice(index, 1);
  const shift = (value) => (value === null || value === index ? null : value > index ? value - 1 : value);
  scene.target = shift(scene.target) ?? 0;
  scene.partner = shift(scene.partner);
  if (scene.partner === scene.target) scene.partner = null;
  sceneChanged({ table: true });
}

function mirror(axis) {
  const [cx, cy] = state.config.geometry?.central_reference_m ?? state.config.context.center;
  for (const person of state.scene.persons) {
    if (axis === "y") {
      person.y = round(2 * cy - person.y);
      person.vy = round(-person.vy);
    } else {
      person.x = round(2 * cx - person.x);
      person.vx = round(-person.vx);
    }
  }
  sceneChanged({ table: true });
}

function renderWarnings() {
  const box = $("warnings");
  const items = state.info.warnings || [];
  box.hidden = items.length === 0;
  box.replaceChildren(html("ul", {}, ...items.map((item) => html("li", { text: item }))));
}

// ---------------------------------------------------------------- Ansicht

function corridorView() {
  const [x0, x1, y0, y1] = state.config.geometry?.view_bounds ?? state.config.context.area;
  const margin = 0.6;
  return { x0: x0 - margin, x1: x1 + margin, y0: y0 - margin, y1: y1 + margin };
}

function applyView() {
  const { x0, x1, y0, y1 } = state.view;
  svg.setAttribute("viewBox", `${x0} ${-y1} ${x1 - x0} ${y1 - y0}`);
}

function metersPerPixel() {
  const box = svg.getBoundingClientRect();
  const { x0, x1, y0, y1 } = state.view;
  return Math.max((x1 - x0) / Math.max(box.width, 1), (y1 - y0) / Math.max(box.height, 1));
}

function toWorld(event) {
  const point = svg.createSVGPoint();
  point.x = event.clientX;
  point.y = event.clientY;
  const local = point.matrixTransform(svg.getScreenCTM().inverse());
  return [local.x, -local.y];
}

function fitScene() {
  const points = [];
  for (const person of state.scene.persons) {
    points.push(...pastTrack(person), [person.x + person.vx * ARROW_SECONDS, person.y + person.vy * ARROW_SECONDS]);
  }
  const result = currentResult();
  if (result && !isStale()) points.push(...result.per_future.end.filter(Boolean));
  const xs = points.map((p) => p[0]);
  const ys = points.map((p) => p[1]);
  const pad = 0.8;
  let [x0, x1, y0, y1] = [Math.min(...xs) - pad, Math.max(...xs) + pad, Math.min(...ys) - pad, Math.max(...ys) + pad];
  const grow = (low, high, minimum) => {
    const missing = Math.max(0, minimum - (high - low)) / 2;
    return [low - missing, high + missing];
  };
  [x0, x1] = grow(x0, x1, 3);
  [y0, y1] = grow(y0, y1, 2);
  state.view = { x0, x1, y0, y1 };
  renderView();
}

function renderView() {
  if (!state.config) return;
  applyView();
  renderGrid();
  renderScene();
}

function renderAll() {
  renderView();
  renderResults();
}

function renderGrid() {
  const group = layers.grid;
  group.replaceChildren();
  const context = state.config.context;
  const mpp = metersPerPixel();
  const { x0, x1, y0, y1 } = state.view;
  const pad = Math.max(x1 - x0, y1 - y0);
  const [gx0, gx1, gy0, gy1] = [Math.floor(x0 - pad), Math.ceil(x1 + pad), Math.floor(y0 - pad), Math.ceil(y1 + pad)];
  for (let x = gx0; x <= gx1; x += 1) segment(group, [x, gy0], [x, gy1], "grid-line");
  for (let y = gy0; y <= gy1; y += 1) segment(group, [gx0, y], [gx1, y], "grid-line");
  const [ax0, ax1, ay0, ay1] = state.config.geometry?.view_bounds ?? context.area;
  const size = 11 * mpp;
  for (let x = Math.ceil(ax0); x <= Math.floor(ax1); x += 1) {
    label(group, [x, ay0 - 16 * mpp], `${x}`, "grid-label", size, "middle");
  }
  for (let y = Math.ceil(ay0); y <= Math.floor(ay1); y += 1) {
    label(group, [ax0 - 8 * mpp, y], `${y}`, "grid-label", size, "end", "middle");
  }
  if (state.config.geometry) return;
  const [bx0, bx1, by0, by1] = context.bounds;
  polygon(group, [[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]], "bounds");
  label(group, [bx0 + 6 * mpp, by1 - 14 * mpp], "Bereich der Trainingsdaten", "bounds-label", size);
  if (context.walls) {
    // Durchgezogen nur dort, wo echte Bahnen die Wand nie überschreiten; davor und dahinter ist der Korridor offen.
    const [wx0, wx1, wy0, wy1] = context.walls;
    const [sx0, sx1] = context.wall_span ?? [wx0, wx1];
    const [solid0, solid1] = [Math.max(wx0, sx0), Math.min(wx1, sx1)];
    for (const wy of [wy0, wy1]) {
      segment(group, [solid0, wy], [solid1, wy], "wall");
      if (wx0 < solid0) segment(group, [wx0, wy], [solid0, wy], "wall open");
      if (solid1 < wx1) segment(group, [solid1, wy], [wx1, wy], "wall open");
    }
  }
}

function screenGeometry(scene, distance) {
  const target = scene.persons[scene.target];
  const speed = speedOf(target);
  if (speed < 1e-9 || distance === null || distance === undefined) return null;
  const h = [target.vx / speed, target.vy / speed];
  const n = [-h[1], h[0]];
  return { h, n, center: [target.x + h[0] * distance, target.y + h[1] * distance] };
}

const along = (geo, lateral, ahead) => [
  geo.center[0] + geo.n[0] * lateral + geo.h[0] * ahead,
  geo.center[1] + geo.n[1] * lateral + geo.h[1] * ahead,
];

function renderScene() {
  const group = layers.scene;
  group.replaceChildren();
  if (!state.scene || !state.config) return;
  const mpp = metersPerPixel();
  const scene = state.scene;
  const role = (index) => (index === scene.target ? "target" : index === scene.partner ? "partner" : "other");

  const geo = screenGeometry(scene, scene.screen_distance ?? state.info.screen_distance);
  if (geo) {
    segment(group, along(geo, SCREEN_HALF_M, 0), along(geo, -SCREEN_HALF_M, 0), "screen-line");
    label(group, along(geo, SCREEN_HALF_M, 0), "Schirm", "screen-label", 11 * mpp, "middle");
    const handle = circle(group, geo.center, 6 * mpp, "screen-handle");
    handle.dataset.drag = "screen";
    tooltip(handle, "Schirm entlang der Laufrichtung von A ziehen");
  }

  scene.persons.forEach((person, index) => {
    const past = pastTrack(person);
    poly(group, past, `past ${role(index)}-stroke`);
    for (const point of past.slice(0, -1)) circle(group, point, 2 * mpp, `past-dot ${role(index)}-fill`);
  });

  scene.persons.forEach((person, index) => {
    const kind = role(index);
    const standing = speedOf(person) < STANDING_MPS;
    const anchor = [person.x, person.y];
    let handleAt;
    if (standing) {
      handleAt = [person.x + BODY_RADIUS_M + 9 * mpp, person.y];
    } else {
      handleAt = [person.x + person.vx * ARROW_SECONDS, person.y + person.vy * ARROW_SECONDS];
      segment(group, anchor, handleAt, `arrow ${kind}-stroke`);
      const speed = speedOf(person);
      const [ux, uy] = [person.vx / speed, person.vy / speed];
      const size = 10 * mpp;
      const base = [handleAt[0] - ux * size, handleAt[1] - uy * size];
      polygon(group, [handleAt, [base[0] - uy * size * 0.45, base[1] + ux * size * 0.45],
        [base[0] + uy * size * 0.45, base[1] - ux * size * 0.45]], `arrow-head ${kind}-fill`);
    }
    let body;
    if (standing) {
      const r = BODY_RADIUS_M * 0.9;
      body = polygon(group, [[person.x - r, person.y - r], [person.x + r, person.y - r],
        [person.x + r, person.y + r], [person.x - r, person.y + r]], `body ${kind}-fill`);
    } else {
      body = circle(group, anchor, BODY_RADIUS_M, `body ${kind}-fill`);
    }
    body.dataset.drag = "person";
    body.dataset.index = index;
    tooltip(body, `${person.label}: x ${fmt(person.x)} m, y ${fmt(person.y)} m, `
      + `${standing ? "steht" : `${fmt(speedOf(person))} m/s`}${kind === "target" ? " · Zielperson" : kind === "partner" ? " · Gegenüber" : ""}`);
    if (kind !== "other") {
      const ring = circle(group, anchor, BODY_RADIUS_M + 5 * mpp, `role-ring ${kind}-stroke`);
      if (kind === "partner") ring.setAttribute("stroke-dasharray", "4 3");
    }
    const handle = circle(group, handleAt, (standing ? 4 : 5.5) * mpp, `handle ${kind}-stroke${standing ? " idle" : ""}`);
    handle.dataset.drag = "velocity";
    handle.dataset.index = index;
    tooltip(handle, standing ? "Ziehen, um der Person ein Tempo zu geben" : "Ziehen ändert Richtung und Tempo");
    if (standing) {
      label(group, [person.x - BODY_RADIUS_M - 5 * mpp, person.y], person.label, `person-label ${kind}-fill`,
        (kind === "other" ? 10 : 12) * mpp, "end", "middle");
    } else {
      label(group, [person.x - BODY_RADIUS_M * 0.7, person.y + BODY_RADIUS_M + 5 * mpp], person.label,
        `person-label ${kind}-fill`, 12 * mpp, "end");
    }
  });
}

// ---------------------------------------------------------------- Ziehen, Zoomen, Verschieben

function onPointerDown(event) {
  if (event.button !== 0 || !state.scene) return;
  const handle = event.target.closest("[data-drag]");
  const world = toWorld(event);
  svg.setPointerCapture(event.pointerId);
  if (handle) {
    const index = Number(handle.dataset.index);
    if (handle.dataset.drag === "person") {
      const person = state.scene.persons[index];
      state.drag = { kind: "person", index, offset: [world[0] - person.x, world[1] - person.y] };
    } else {
      state.drag = { kind: handle.dataset.drag, index };
    }
  } else {
    state.drag = { kind: "pan", start: [event.clientX, event.clientY], view: { ...state.view }, mpp: metersPerPixel() };
    svg.classList.add("panning");
  }
  event.preventDefault();
}

function onPointerMove(event) {
  const drag = state.drag;
  if (!drag) return;
  if (drag.kind === "pan") {
    const dx = (event.clientX - drag.start[0]) * drag.mpp;
    const dy = (event.clientY - drag.start[1]) * drag.mpp;
    state.view = { x0: drag.view.x0 - dx, x1: drag.view.x1 - dx, y0: drag.view.y0 + dy, y1: drag.view.y1 + dy };
    applyView();
    return;
  }
  const world = toWorld(event);
  const step = event.altKey ? 0.001 : null;
  const scene = state.scene;
  if (drag.kind === "person") {
    const person = scene.persons[drag.index];
    person.x = snap(world[0] - drag.offset[0], step ?? SNAP_M);
    person.y = snap(world[1] - drag.offset[1], step ?? SNAP_M);
  } else if (drag.kind === "velocity") {
    const person = scene.persons[drag.index];
    let vx = (world[0] - person.x) / ARROW_SECONDS;
    let vy = (world[1] - person.y) / ARROW_SECONDS;
    const speed = Math.hypot(vx, vy);
    if (speed > MAX_UI_SPEED) [vx, vy] = [vx * MAX_UI_SPEED / speed, vy * MAX_UI_SPEED / speed];
    if (speed < STANDING_MPS + BODY_RADIUS_M / ARROW_SECONDS) [vx, vy] = [0, 0];
    person.vx = snap(vx, step ?? SNAP_V);
    person.vy = snap(vy, step ?? SNAP_V);
  } else if (drag.kind === "screen") {
    const target = scene.persons[scene.target];
    const speed = speedOf(target);
    if (speed < 1e-9) return;
    const ahead = ((world[0] - target.x) * target.vx + (world[1] - target.y) * target.vy) / speed;
    scene.screen_distance = snap(Math.max(0.1, ahead), step ?? SNAP_M);
    syncSceneControls();
  }
  renderScene();
  updateTableValues();
  updateStale();
  scheduleCheck(150);
}

function onPointerUp() {
  const drag = state.drag;
  state.drag = null;
  svg.classList.remove("panning");
  if (!drag) return;
  if (drag.kind === "pan") renderView();
  else maybeLive();
}

function onWheel(event) {
  event.preventDefault();
  const [wx, wy] = toWorld(event);
  const factor = Math.exp(event.deltaY * 0.0015);
  const view = state.view;
  const width = (view.x1 - view.x0) * factor;
  if (width < 1 || width > 80) return;
  state.view = {
    x0: wx + (view.x0 - wx) * factor, x1: wx + (view.x1 - wx) * factor,
    y0: wy + (view.y0 - wy) * factor, y1: wy + (view.y1 - wy) * factor,
  };
  renderView();
}

// ---------------------------------------------------------------- Vorhersage

function currentSettings() {
  return {
    models: selectedModels(),
    seed: Math.round(Number($("seed").value)),
    repetitions: Math.round(Number($("repetitions").value)),
    noise_sigma: Number($("noise").value),
    threshold: Number($("threshold").value),
    null_measurement: $("null-measurement").checked,
    display_repetitions: Math.round(Number($("display-repetitions").value)),
  };
}

function applySettings(settings) {
  if (Array.isArray(settings.models)) {
    for (const input of $("model-list").querySelectorAll("input")) input.checked = settings.models.includes(input.value);
  }
  const fields = { seed: "seed", repetitions: "repetitions", noise_sigma: "noise", threshold: "threshold",
    display_repetitions: "display-repetitions" };
  for (const [key, id] of Object.entries(fields)) if (Number.isFinite(settings[key])) $(id).value = settings[key];
  if (typeof settings.null_measurement === "boolean") $("null-measurement").checked = settings.null_measurement;
}

async function predict({ quick = false } = {}) {
  const settings = currentSettings();
  if (!settings.models.length) {
    setStatus("Mindestens ein Modell auswählen.", true);
    return;
  }
  if (state.running) {
    state.pending = { quick };
    return;
  }
  if (quick) Object.assign(settings, { repetitions: 1, null_measurement: false, display_repetitions: 1 });
  const key = sceneKey(state.scene);
  state.running = true;
  $("predict").disabled = true;
  setStatus(quick ? "Schnellvorschau …"
    : `Rechne ${settings.repetitions} Wiederholung(en) mit ${settings.models.length} Modell(en) …`);
  const began = performance.now();
  try {
    const data = await api("/api/predict", { scene: state.scene, ...settings });
    state.result = data;
    state.resultKey = key;
    state.quick = quick;
    if (!data.results.some((result) => result.key === state.selected)) state.selected = data.results[0].key;
    renderTabs();
    renderResults();
    renderResultTable();
    updateStale();
    $("save-result").disabled = false;
    setStatus(`${quick ? "Schnellvorschau" : "Fertig"} in ${fmt((performance.now() - began) / 1000, 1)} s`);
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    state.running = false;
    $("predict").disabled = false;
    if (state.pending) {
      const next = state.pending;
      state.pending = null;
      predict(next);
    }
  }
}

let liveTimer = null;
function maybeLive() {
  if (!$("live").checked || state.drag || !state.config) return;
  clearTimeout(liveTimer);
  liveTimer = setTimeout(() => predict({ quick: true }), 350);
}

const isStale = () => state.result !== null && sceneKey(state.scene) !== state.resultKey;

function updateStale() {
  const stale = isStale();
  $("stale").hidden = !stale;
  layers.results.style.opacity = stale ? "0.25" : "1";
}

const currentResult = () => state.result?.results.find((result) => result.key === state.selected) ?? null;

function selectModel(key) {
  state.selected = key;
  renderTabs();
  renderResults();
  renderResultTable();
}

function renderTabs() {
  const box = $("tabs");
  box.replaceChildren();
  if (!state.result) return;
  for (const result of state.result.results) {
    const dot = html("i");
    dot.style.background = modelColor(result.key);
    const tab = html("button", { className: "tab" }, dot, result.label);
    tab.type = "button";
    tab.setAttribute("role", "tab");
    tab.setAttribute("aria-selected", String(result.key === state.selected));
    tab.addEventListener("click", () => selectModel(result.key));
    box.append(tab);
  }
}

function renderResults() {
  const group = layers.results;
  group.replaceChildren();
  const result = currentResult();
  if (!result) {
    renderCharts();
    return;
  }
  const scene = state.result.scene;
  const samples = result.samples;
  const outcomes = result.per_future.outcome;
  const bySide = $("color-mode").value === "side" && Array.isArray(outcomes);
  const color = modelColor(result.key);
  const classOf = (index) => (bySide ? ` c-${outcomeName(outcomes[index])}` : "");
  const paint = (node) => {
    if (!bySide) node.style[node.tagName === "polyline" ? "stroke" : "fill"] = color;
    return node;
  };
  const showNull = $("show-null").checked && result.null;

  if (showNull && $("show-futures").checked) {
    const { futures, anchors } = result.null.display;
    futures.forEach((repetition, r) => repetition.forEach((sample) => {
      poly(group, [anchors[r][0], ...sample[0]], "fut null-future");
    }));
  }
  if ($("show-futures").checked) {
    const { futures, anchors } = result.display;
    const main = (agent) => agent === scene.target || agent === scene.partner;
    for (const pass of [false, true]) {
      futures.forEach((repetition, r) => repetition.forEach((sample, k) => {
        sample.forEach((track, agent) => {
          if (main(agent) !== pass) return;
          // Das Gegenüber gestrichelt: Bei der Frontalbegegnung liegen seine Zukünfte sonst genau unter denen von A.
          const role = !pass ? "side-person" : agent === scene.partner ? "main partner-future" : "main";
          paint(poly(group, [anchors[r][agent], ...track], `fut ${role}${classOf(r * samples + k)}`));
        });
      }));
    }
  }
  if ($("show-ends").checked) {
    if (showNull) for (const end of result.null.per_future.end) circle(group, end, 0.03, "end-dot null-end");
    result.per_future.end.forEach((end, index) => paint(circle(group, end, 0.035, `end-dot${classOf(index)}`)));
  }
  renderCharts();
}

// ---------------------------------------------------------------- Verteilungen unter der Zeichenfläche

function lateralOf(scene, index) {
  const target = scene.persons[scene.target];
  const speed = speedOf(target);
  if (speed < 1e-9) return null;
  const other = scene.persons[index];
  return (target.vx * (other.y - target.y) - target.vy * (other.x - target.x)) / speed;
}

function drawDistribution(chart, values, outcomes, nullValues, { color = null, scene = null } = {}) {
  chart.replaceChildren();
  const width = Math.max(chart.clientWidth, 240);
  const height = 160;
  chart.setAttribute("viewBox", `0 0 ${width} ${height}`);
  const pad = { left: 38, right: 12, top: 10, bottom: 34 };
  const finite = (list) => (list || []).filter((value) => value !== null && Number.isFinite(value));
  const all = [...finite(values), ...finite(nullValues)];
  if (!all.length) {
    make("text", { x: width / 2, y: height / 2, "text-anchor": "middle", class: "empty" }, chart).textContent = "keine Werte";
    return;
  }
  // Bereich: 99 % der Werte, auf 0,5 m aufgerundet; Ausreißer landen in den Randklassen.
  const sorted = all.map(Math.abs).sort((a, b) => a - b);
  const extent = Math.min(4, Math.max(0.5, Math.ceil(sorted[Math.floor(0.99 * (sorted.length - 1))] / 0.5) * 0.5));
  const count = Math.round((2 * extent) / HIST_BIN_M);
  const inner = width - pad.left - pad.right;
  const step = inner / count;
  // Blick in Laufrichtung von A: links von A (positive Seitenlage) links im Bild.
  const xOf = (lateral) => pad.left + ((extent - lateral) / (2 * extent)) * inner;
  const binOf = (value) => Math.min(count - 1, Math.max(0, Math.floor((extent - value) / HIST_BIN_M)));
  const collect = (list, outcomeList) => {
    const bins = Array.from({ length: count }, () => ({ right: 0, left: 0, collide: 0, all: 0 }));
    (list || []).forEach((value, index) => {
      if (value === null || !Number.isFinite(value)) return;
      const entry = bins[binOf(value)];
      if (outcomeList) entry[outcomeName(outcomeList[index])] += 1;
      entry.all += 1;
    });
    return bins;
  };
  const main = collect(values, outcomes);
  const alone = nullValues ? collect(nullValues, null) : null;
  const total = finite(values).length || 1;
  const totalAlone = finite(nullValues).length || 1;
  const maximum = Math.max(...main.map((entry) => entry.all / total), ...(alone || []).map((entry) => entry.all / totalAlone));
  const yOf = (share) => height - pad.bottom - (share / maximum) * (height - pad.top - pad.bottom);
  for (const share of [maximum / 2, maximum]) {
    make("line", { x1: pad.left, x2: width - pad.right, y1: yOf(share), y2: yOf(share), class: "grid" }, chart);
    make("text", { x: pad.left - 4, y: yOf(share), "text-anchor": "end", "dominant-baseline": "middle", class: "tick" },
      chart).textContent = `${fmt(100 * share, 0)} %`;
  }
  make("line", { x1: pad.left, x2: width - pad.right, y1: yOf(0), y2: yOf(0), class: "axis" }, chart);
  main.forEach((entry, index) => {
    let base = 0;
    for (const part of outcomes ? OUTCOME_PARTS : ["all"]) {
      const share = entry[part] / total;
      if (!share) continue;
      const bar = make("rect", { x: (pad.left + index * step + 0.4).toFixed(2), y: yOf(base + share).toFixed(2),
        width: Math.max(step - 0.8, 0.8).toFixed(2), height: (yOf(base) - yOf(base + share)).toFixed(2),
        class: outcomes ? `c-${part}` : "c-all" }, chart);
      if (color) bar.style.fill = color;
      base += share;
    }
  });
  if (alone) {
    const points = [];
    alone.forEach((entry, index) => {
      const y = yOf(entry.all / totalAlone).toFixed(2);
      points.push(`${(pad.left + index * step).toFixed(2)},${y}`, `${(pad.left + (index + 1) * step).toFixed(2)},${y}`);
    });
    make("polyline", { points: points.join(" "), class: "hist-null" }, chart);
  }
  make("line", { x1: xOf(0), x2: xOf(0), y1: pad.top, y2: yOf(0), class: "zero" }, chart);
  if (scene) {
    scene.persons.forEach((person, index) => {
      if (index === scene.target) return;
      const lateral = lateralOf(scene, index);
      if (lateral === null || Math.abs(lateral) > extent) return;
      const x = xOf(lateral);
      const y = yOf(0);
      const marker = make("polygon", { points: `${x},${y + 1} ${x - 4},${y + 8} ${x + 4},${y + 8}`,
        class: index === scene.partner ? "marker-partner" : "marker-other" }, chart);
      tooltip(marker, `${person.label}: Seitenlage am Anker ${fmt(lateral)} m`);
    });
  }
  const tickStep = extent > 2 ? 1 : 0.5;
  for (let value = Math.ceil(-extent / tickStep) * tickStep; value <= extent + 1e-9; value += tickStep) {
    make("text", { x: xOf(value), y: height - pad.bottom + 20, "text-anchor": "middle", class: "tick" }, chart)
      .textContent = fmt(Math.abs(value) < 1e-9 ? 0 : value, 1);
  }
  make("text", { x: pad.left, y: height - 2, class: "tick" }, chart).textContent = "← links von A";
  make("text", { x: width - pad.right, y: height - 2, "text-anchor": "end", class: "tick" }, chart).textContent = "rechts von A →";
}

function renderCharts() {
  const result = currentResult();
  const box = $("charts");
  box.hidden = !result || !result.per_future.screen_lateral;
  if (box.hidden) return;
  const showNull = $("show-null").checked && result.null;
  const bySide = $("color-mode").value === "side" && Array.isArray(result.per_future.outcome);
  const options = { color: bySide ? null : modelColor(result.key), scene: state.result.scene };
  const outcomes = bySide ? result.per_future.outcome : null;
  drawDistribution($("chart-screen"), result.per_future.screen_lateral, outcomes,
    showNull ? result.null.per_future.screen_lateral : null, options);
  drawDistribution($("chart-end"), result.per_future.end_lateral, outcomes,
    showNull ? result.null.per_future.end_lateral : null, options);
  const reached = result.summary.schirm?.erreicht;
  $("chart-screen-sub").textContent = `${result.label}, ${fmt(state.result.screen_distance)} m vor A`
    + `${reached !== undefined && reached < 0.999 ? `, nur ${pct(reached)} erreichen ihn` : ""}`
    + `${showNull ? " · gestrichelt: A allein" : ""}`;
  $("chart-end-sub").textContent = `${result.label}, nach ${fmt(state.result.settings.horizon_s, 1)} s, `
    + "gemessen von der Geraden, auf der A ankommt";
}

// ---------------------------------------------------------------- Ergebnistabelle

function miniHistogram(values, outcomes, nullValues) {
  const width = 132;
  const height = 30;
  const count = Math.round((2 * MINI_RANGE_M) / HIST_BIN_M);
  const step = width / count;
  // Blick in Laufrichtung von A: links (positive Seitenlage) links im Bild.
  const collect = (list, outcomeList) => {
    const bins = Array.from({ length: count }, () => ({ right: 0, left: 0, collide: 0, all: 0 }));
    (list || []).forEach((value, index) => {
      if (value === null || !Number.isFinite(value) || Math.abs(value) >= MINI_RANGE_M) return;
      const entry = bins[Math.min(count - 1, Math.floor((MINI_RANGE_M - value) / HIST_BIN_M))];
      if (outcomeList) entry[outcomeName(outcomeList[index])] += 1;
      entry.all += 1;
    });
    return bins;
  };
  const bins = collect(values, outcomes);
  const nullBins = nullValues ? collect(nullValues, null) : null;
  const maximum = Math.max(1, ...bins.map((entry) => entry.all), ...(nullBins || []).map((entry) => entry.all));
  const chart = make("svg", { width, height, viewBox: `0 0 ${width} ${height}`, class: "mini-hist" });
  make("line", { x1: width / 2, y1: 0, x2: width / 2, y2: height, stroke: "currentColor", "stroke-opacity": 0.25 }, chart);
  bins.forEach((entry, index) => {
    let top = height;
    for (const part of outcomes ? OUTCOME_PARTS : ["all"]) {
      const value = entry[part];
      if (!value) continue;
      const barHeight = (value / maximum) * (height - 2);
      top -= barHeight;
      make("rect", { x: (index * step).toFixed(2), y: top.toFixed(2), width: Math.max(step - 0.6, 0.6).toFixed(2),
        height: barHeight.toFixed(2), class: outcomes ? `c-${part}` : "c-all" }, chart);
    }
  });
  if (nullBins) {
    const points = [];
    nullBins.forEach((entry, index) => {
      const y = height - (entry.all / maximum) * (height - 2);
      points.push(`${(index * step).toFixed(2)},${y.toFixed(2)}`, `${((index + 1) * step).toFixed(2)},${y.toFixed(2)}`);
    });
    make("polyline", { points: points.join(" "), class: "hist-null" }, chart);
  }
  tooltip(chart, "Trefferbild am Schirm, Blick in Laufrichtung von A: links im Bild = links von A. "
    + "Mittellinie = geradeaus. Gestrichelt: A allein.");
  return chart;
}

function shareCell(entry) {
  if (!entry) return "–";
  const interval = entry.intervall ? ` (${fmt(100 * entry.intervall[0], 0)}–${fmt(100 * entry.intervall[1], 0)})` : "";
  return [pct(entry.anteil), interval];
}

function addCell(row, content, className) {
  const cell = row.insertCell();
  if (className) cell.className = className;
  const parts = Array.isArray(content) ? content : [content];
  let main = true;  // der erste Text ist der Hauptwert, alle weiteren stehen klein darunter
  for (const part of parts) {
    if (part === null || part === undefined || part === "") continue;
    if (part instanceof Node) {
      cell.append(part);
    } else {
      cell.append(main ? String(part) : html("span", { className: "sub", text: String(part) }));
      main = false;
    }
  }
  return cell;
}

function spreadWarning(result) {
  const spread = result.summary.streuung;
  if (!spread || spread.zwischen_wiederholungen === null || !spread.zwischen_zukuenften) return false;
  return spread.zwischen_wiederholungen < SPREAD_RATIO * spread.zwischen_zukuenften;
}

// Letzte Zeile: echte Begegnungen mit fast demselben Versatz b (berechnet in reference.py).
function addReferenceRow(body, reference, width) {
  const row = body.insertRow();
  row.className = "reference-row";
  row.title = "Echte Frontalbegegnungen aus dem Trainingssplit mit fast demselben seitlichen Versatz b wie die Szene. "
    + "In Klammern: 95-%-Bereich per Bootstrap über Aufnahmen.";
  const label = row.insertCell();
  label.className = "model-cell";
  label.append(html("i"), "Echte Begegnungen", html("span", { className: "sub", text: reference.quelle }));
  if (!reference.anwendbar) {
    addCell(row, ["kein Vergleich", reference.grund]).colSpan = width - 1;
    return;
  }
  label.append(html("span", { className: "sub", text: `b = ${signed(reference.b_m)} ± ${fmt(reference.fenster_m)} m` }));
  const ttc = reference.ttc_echt_s;
  addCell(row, [`${reference.begegnungen}`, "Begegnungen", `aus ${reference.aufnahmen} Aufnahmen`]).title =
    `Zeit bis zur Begegnung: echt im Median ${fmt(ttc.median, 1)} s (10–90 %: ${fmt(ttc.q10, 1)}–${fmt(ttc.q90, 1)} s), `
    + `in der Szene ${fmt(reference.ttc_s, 1)} s`;
  const outcome = reference.ausgang;
  const sideOnly = (name) => `Seite allein: ${pct(reference.seite[name].anteil)}`;
  addCell(row, [...shareCell(outcome.rechts), sideOnly("rechts")]);
  addCell(row, [...shareCell(outcome.links), sideOnly("links")]);
  addCell(row, [...shareCell(outcome.zusammenstoss),
    `${outcome.zusammenstoss.anzahl} von ${outcome.zusammenstoss.von}`]);
  addCell(row, shareCell(outcome.nicht_vorbei));
  addCell(row, "–");
  addCell(row, "–");
  const distance = reference.kleinster_abstand;
  addCell(row, [`${fmt(distance.median)} m`, `10 %: ${fmt(distance.q10)} m · min ${fmt(distance.min)} m`]);
  for (let column = 0; column < 4; column += 1) addCell(row, "–");
}

// ---------------------------------------------------------------- Befunde (Fehlerbilder je Modell)

function findingValue(row) {
  const value = row.anteil ?? row.irgendwer;
  if (value === null || value === undefined) return "–";
  if (row.einheit === "m") return `${fmt(value)} m`;
  return pct(value, value > 0 && value < 0.1 ? 1 : 0);
}

function findingCell(row) {
  const parts = [findingValue(row)];
  if (row.anteil !== null && row.irgendwer !== null && row.irgendwer !== undefined && row.irgendwer > row.anteil) {
    parts.push(`irgendwer: ${pct(row.irgendwer, row.irgendwer < 0.1 ? 1 : 0)}`);
  }
  if (row.tiefe_median_m) parts.push(`Tiefe im Median ${fmt(row.tiefe_median_m)} m`);
  if (row.hinweis) parts.push(row.hinweis);
  return parts;
}

function renderFindings(data) {
  const table = $("findings-table");
  table.replaceChildren();
  const rows = new Map();
  for (const result of data.results) {
    for (const row of result.befunde || []) if (!rows.has(row.id)) rows.set(row.id, row);
  }
  $("findings").hidden = rows.size === 0;
  if (!rows.size) return;
  const head = table.createTHead().insertRow();
  head.append(html("th", { text: "Fehlerbild" }), html("th", { text: "echt", title: "Wert echter Bahnen im Trainingssplit" }));
  for (const result of data.results) {
    const dot = html("i");
    dot.style.background = modelColor(result.key);
    head.append(html("th", { title: result.label }, dot, result.label));
  }
  const body = table.createTBody();
  const counts = data.results.map(() => ({ bad: 0, total: 0 }));
  for (const [id, first] of rows) {
    const line = body.insertRow();
    line.append(html("th", { text: first.name, title: first.erklaerung }));
    const real = first.echt;
    addCell(line, real === null || real === undefined ? "–"
      : first.einheit === "m" ? `${fmt(real)} m` : pct(real, real > 0 && real < 0.01 ? 2 : 1), "real");
    data.results.forEach((result, index) => {
      const row = (result.befunde || []).find((item) => item.id === id);
      const cell = addCell(line, row ? findingCell(row) : "–", row ? row.status : "info");
      if (row) cell.title = first.erklaerung;
      if (row && row.status !== "info") {
        counts[index].total += 1;
        if (row.status !== "ok") counts[index].bad += 1;
      }
    });
  }
  const total = body.insertRow();
  total.className = "total";
  total.append(html("th", { text: "auffällig oder Fehlerbild" }), html("td"));
  counts.forEach(({ bad, total: all }) => addCell(total, all ? `${bad} von ${all}` : "–"));
  const note = [];
  const span = state.config.baseline?.wall_span;
  if (span) {
    note.push(`Wand: gilt nur zwischen x = ${fmt(span[0])} und ${fmt(span[1])} m; dort halten sich echte Bahnen an die Wand `
      + "(an den Enden ist der Korridor offen).");
  }
  $("findings-note").textContent = note.join(" ");
}

// ---------------------------------------------------------------- Doppelspalt-Test (Interferenz)

function drawInterference(chart, model, data) {
  chart.replaceChildren();
  const width = Math.max(chart.clientWidth, 300);
  const height = 170;
  chart.setAttribute("viewBox", `0 0 ${width} ${height}`);
  const pad = { left: 38, right: 12, top: 10, bottom: 32 };
  const { bins, bin_m: binM } = data;
  const extent = (bins.length * binM) / 2;
  const inner = width - pad.left - pad.right;
  // Blick in Laufrichtung von A, wie bei den anderen Verteilungen: links von A (positive Lage) links im Bild.
  const xOf = (lateral) => pad.left + ((extent - lateral) / (2 * extent)) * inner;
  const { beide, mischung, links, rechts } = model.muster;
  const maximum = Math.max(...beide, ...mischung, ...links, ...rechts, 0.01);
  const yOf = (share) => height - pad.bottom - (share / maximum) * (height - pad.top - pad.bottom);
  for (const share of [maximum / 2, maximum]) {
    make("line", { x1: pad.left, x2: width - pad.right, y1: yOf(share), y2: yOf(share), class: "grid" }, chart);
    make("text", { x: pad.left - 4, y: yOf(share), "text-anchor": "end", "dominant-baseline": "middle", class: "tick" },
      chart).textContent = `${fmt(100 * share, 0)} %`;
  }
  make("line", { x1: pad.left, x2: width - pad.right, y1: yOf(0), y2: yOf(0), class: "axis" }, chart);
  for (let tick = -Math.floor(extent); tick <= Math.floor(extent); tick += 1) {
    make("text", { x: xOf(tick), y: height - pad.bottom + 13, "text-anchor": "middle", class: "tick" }, chart).textContent = `${tick}`;
  }
  make("text", { x: pad.left + inner / 2, y: height - 4, "text-anchor": "middle", class: "tick" }, chart).textContent =
    "seitliche Lage am Schirm [m], links von A = links im Bild";
  const barWidth = Math.max(1, (inner * binM) / (2 * extent) - 1);
  bins.forEach((center, index) => {
    if (beide[index] <= 0) return;
    make("rect", { x: xOf(center + binM / 2), y: yOf(beide[index]), width: barWidth,
      height: yOf(0) - yOf(beide[index]), class: "ifr-bar" }, chart);
  });
  for (const gap of data.szene.luecken_m) {
    make("line", { x1: xOf(gap), x2: xOf(gap), y1: pad.top, y2: yOf(0), class: "ifr-gap" }, chart);
  }
  const line = (values, cls) => make("polyline", { points: bins.map((center, index) =>
    `${xOf(center).toFixed(1)},${yOf(values[index]).toFixed(1)}`).join(" "), class: `ifr-line ${cls}` }, chart);
  line(links, "ifr-left");
  line(rechts, "ifr-right");
  line(mischung, "ifr-mix");
}

function pText(value) {
  if (value === null || value === undefined) return "p –";
  return value < 0.001 ? "p < 0,001" : `p = ${fmt(value, 3)}`;
}

function renderInterference(data) {
  const cards = $("interference-cards");
  cards.replaceChildren();
  $("interference").hidden = false;
  const { szene: scene, einstellungen: settings } = data;
  $("interference-caption").textContent = `Wand bei x = ${fmt(scene.x_wand)} m, Lücken bei ±${fmt(scene.luecken_m[0])} m `
    + `(Breite ${fmt(scene.luecke_breite_m)} m), Schirm ${fmt(scene.schirm_m)} m vor A. ${settings.wiederholungen} `
    + `Wiederholungen je Bedingung, Eingangsrauschen σ = ${fmt(settings.eingangsrauschen_m, 3)} m, Seed ${settings.seed}. `
    + "Balken: Muster bei zwei offenen Lücken. Orange Linie: Mischung der Muster mit je einer offenen Lücke. "
    + "Gepunktet/gestrichelt: nur links/nur rechts offen. Graue Linien: Lückenmitten.";
  for (const model of data.modelle) {
    const dot = html("i");
    dot.style.background = modelColor(model.key);
    const badge = html("span", { className: `badge ${model.urteil.status}`, text: model.urteil.status.replace("_", " "),
      title: model.urteil.text });
    const chart = make("svg", { class: "chart", "aria-label": `Doppelspalt-Muster ${model.label}` });
    const share = (value) => pct(value, value > 0 && value < 0.1 ? 1 : 0);
    const test = (name) => {
      const entry = model.test[name];
      return entry.D === null ? "–" : `D = ${fmt(entry.D, 2)}, ${pText(entry.p)} (Zufall: ${fmt(entry.rauschen, 2)})`;
    };
    const reliable = model.urteil.status === "klassisch" || model.urteil.status === "kontext";
    const suffix = reliable ? "" : " (nicht belastbar)";
    const facts = html("dl", {}, ...[
      ["durch eine Lücke", `${share(model.durchgang)} der Zukünfte, die die Wand erreichen`],
      ["Wege bei 2 Lücken", `links ${share(model.wege.links)} · rechts ${share(model.wege.rechts)} · `
        + `durch Pfosten ${share(model.wege.pfosten)} · Wand nicht erreicht ${share(model.wege.nicht_erreicht)}`],
      [`Muster links${suffix}`, test("links")],
      [`Muster rechts${suffix}`, test("rechts")],
    ].flatMap(([name, text]) => [html("dt", { text: name }), html("dd", { text })]));
    cards.append(html("figure", { className: "ifr-card" }, html("h3", {}, dot, model.label, badge), chart, facts,
      html("p", { className: "verdict", text: model.urteil.text })));
    drawInterference(chart, model, data);
  }
  const ignored = data.modelle.filter((model) => model.urteil.status === "wand_ignoriert").length;
  $("interference-note").textContent = ignored
    ? `${ignored} von ${data.modelle.length} Modellen behandeln die Wand nicht als Wand. Die Pfosten sind stehende Personen; `
      + "die Trainingsdaten enthalten kaum Stehende, und die Modelle lassen sie in der Vorhersage losgehen "
      + "(siehe „Stehende läuft los“ bei den Befunden). Ohne Hindernis gibt es keinen Doppelspalt."
    : "";
}

async function runInterference() {
  const models = selectedModels();
  if (!models.length) {
    $("interference-status").textContent = "Mindestens ein Modell auswählen.";
    return;
  }
  const [low, standard, high] = state.config.limits.interference_repetitions;
  const settings = currentSettings();
  const repetitions = Math.min(high, Math.max(standard, Number.isFinite(settings.repetitions) ? settings.repetitions : standard, low));
  const status = $("interference-status");
  status.classList.remove("error");
  status.textContent = `Rechne 3 Wand-Szenen × ${repetitions} Wiederholungen mit ${models.length} Modell(en) …`;
  $("run-interference").disabled = true;
  const began = performance.now();
  try {
    const data = await api("/api/interference", { models, repetitions, seed: settings.seed, noise_sigma: settings.noise_sigma });
    state.interference = data;
    renderInterference(data);
    status.textContent = `Fertig in ${fmt((performance.now() - began) / 1000, 0)} s`;
    $("interference").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) {
    status.classList.add("error");
    status.textContent = error.message;
  } finally {
    $("run-interference").disabled = false;
  }
}

// ---------------------------------------------------------------- Entscheidungskurve (Seitenwahl über b)

function drawCurve(chart, data, { values, real, percent = true }) {
  chart.replaceChildren();
  const width = Math.max(chart.clientWidth, 300);
  const height = 230;
  chart.setAttribute("viewBox", `0 0 ${width} ${height}`);
  const pad = { left: 40, right: 14, top: 12, bottom: 38 };
  const offsets = data.versatz_m;
  const [low, high] = [offsets[0], offsets[offsets.length - 1]];
  const inner = width - pad.left - pad.right;
  const xOf = (b) => pad.left + ((b - low) / (high - low)) * inner;
  const yOf = (share) => height - pad.bottom - share * (height - pad.top - pad.bottom);
  for (const share of [0, 0.5, 1]) {
    make("line", { x1: pad.left, x2: width - pad.right, y1: yOf(share), y2: yOf(share), class: share === 0.5 ? "half" : "grid" }, chart);
    make("text", { x: pad.left - 5, y: yOf(share), "text-anchor": "end", "dominant-baseline": "middle", class: "tick" },
      chart).textContent = `${100 * share} %`;
  }
  for (const b of [-0.4, -0.2, 0, 0.2, 0.4]) {
    if (b < low - 1e-9 || b > high + 1e-9) continue;
    make("line", { x1: xOf(b), x2: xOf(b), y1: pad.top, y2: yOf(0), class: b === 0 ? "zero" : "grid" }, chart);
    make("text", { x: xOf(b), y: height - pad.bottom + 14, "text-anchor": "middle", class: "tick" }, chart).textContent = fmt(b, 1);
  }
  make("text", { x: pad.left + inner / 2, y: height - 5, "text-anchor": "middle", class: "tick" }, chart).textContent =
    "Versatz b [m]  ·  b > 0: Gegenüber links von A, rechts ist mehr Platz";
  if (real) {
    real.rechts.forEach((share, index) => {
      if (share === null) return;
      const interval = real.intervall[index];
      if (interval) {
        make("line", { x1: xOf(offsets[index]), x2: xOf(offsets[index]), y1: yOf(interval[0]), y2: yOf(interval[1]),
          class: "real-bar" }, chart);
      }
      make("circle", { cx: xOf(offsets[index]), cy: yOf(share), r: 3.5, class: "real-dot" }, chart);
    });
  }
  for (const model of data.modelle) {
    const points = values(model).map((share, index) => (share === null ? null : [xOf(offsets[index]), yOf(share)]));
    const color = modelColor(model.key);
    const path = points.filter(Boolean).map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
    const line = make("polyline", { points: path, class: "curve" }, chart);
    line.style.stroke = color;
    for (const point of points.filter(Boolean)) {
      const dot = make("circle", { cx: point[0], cy: point[1], r: 2.5 }, chart);
      dot.style.fill = color;
    }
  }
}

function renderDecision(data) {
  $("decision").hidden = false;
  const { einstellungen: settings } = data;
  $("decision-caption").textContent = `Frontalbegegnung, ${settings.wiederholungen} Wiederholungen je Versatz, Eingangsrauschen `
    + `σ = ${fmt(settings.eingangsrauschen_m, 3)} m, Seed ${settings.seed}. Schwarze Punkte: echte Begegnungen mit b ± `
    + `${fmt(settings.fenster_m)} m (Strich: 95-%-Bereich über Aufnahmen). Farbige Linien: Modelle. Eine gesunde Kurve `
    + "steigt bei b = 0 durch 50 %.";
  const key = (color, label) => {
    const dot = html("i", { className: "key" });
    dot.style.background = color;
    return html("span", {}, dot, label);
  };
  $("decision-legend").replaceChildren(...(data.echt ? [key("var(--ink)", "echte Begegnungen")] : []),
    ...data.modelle.map((model) => key(modelColor(model.key), model.label)));
  drawCurve($("chart-decision"), data, { values: (model) => model.rechts, real: data.echt });
  drawCurve($("chart-collision"), data, { values: (model) => model.zusammenstoss, real: null });
  const table = $("decision-table");
  table.replaceChildren();
  const head = table.createTHead().insertRow();
  for (const name of ["Modell", "b0 (50 : 50)", "Breite w", "Deutung"]) head.append(html("th", { text: name }));
  const body = table.createTBody();
  const addRow = (label, curve, reading, dot) => {
    const row = body.insertRow();
    row.append(html("th", {}, ...(dot ? [dot] : []), label));
    addCell(row, curve ? `${signed(curve.b0_m)} m` : "–");
    addCell(row, curve ? `${fmt(curve.w_m)} m` : "–");
    addCell(row, reading || "–");
  };
  if (data.echt) addRow("Echte Begegnungen", data.echt.kurve, data.echt.deutung, null);
  for (const model of data.modelle) {
    const dot = html("i");
    dot.style.background = modelColor(model.key);
    addRow(model.label, model.kurve, model.deutung, dot);
  }
  $("decision-note").textContent = data.echt ? ""
    : "Ohne echte Begegnungen (keine Vergleichsdaten geladen) zeigt das Diagramm nur die Modelle.";
}

async function runDecision() {
  const models = selectedModels();
  const status = $("decision-status");
  status.classList.remove("error");
  if (!models.length) {
    status.textContent = "Mindestens ein Modell auswählen.";
    return;
  }
  const [low, standard, high] = state.config.limits.decision_repetitions;
  const settings = currentSettings();
  const repetitions = Math.min(high, Math.max(low, Math.min(standard, Number.isFinite(settings.repetitions) ? settings.repetitions : standard)));
  status.textContent = `Rechne 13 Versätze × ${repetitions} Wiederholungen mit ${models.length} Modell(en) …`;
  $("run-decision").disabled = true;
  const began = performance.now();
  try {
    const data = await api("/api/decision", { models, repetitions, seed: settings.seed, noise_sigma: settings.noise_sigma,
      threshold: settings.threshold });
    state.decision = data;
    renderDecision(data);
    status.textContent = `Fertig in ${fmt((performance.now() - began) / 1000, 0)} s`;
    $("decision").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) {
    status.classList.add("error");
    status.textContent = error.message;
  } finally {
    $("run-decision").disabled = false;
  }
}

async function loadAnalysis(event) {
  const file = event.target.files[0];
  if (!file) return;
  const status = $("interference-status");
  status.classList.remove("error");
  try {
    const data = JSON.parse(await file.text());
    if (Array.isArray(data.modelle) && Array.isArray(data.bins) && data.szene) {
      state.interference = data;
      renderInterference(data);
    } else if (Array.isArray(data.modelle) && Array.isArray(data.versatz_m)) {
      state.decision = data;
      renderDecision(data);
    } else {
      throw new Error("weder Doppelspalt- noch Entscheidungskurven-Datei");
    }
    status.textContent = `${file.name} geladen`;
  } catch (error) {
    status.classList.add("error");
    status.textContent = `Laden fehlgeschlagen: ${error.message}`;
  }
  event.target.value = "";
}

function renderResultTable() {
  const table = $("result-table");
  const notes = $("result-notes");
  table.replaceChildren();
  notes.replaceChildren();
  const data = state.result;
  if (!data) return;
  const settings = data.settings;
  $("result-caption").textContent = `${data.scene.name}: ${settings.repetitions} Wiederholung(en), Seed ${settings.seed}, `
    + `Eingangsrauschen σ = ${fmt(settings.noise_sigma, 3)} m${settings.null_measurement ? ", mit Nullmessung" : ""}`
    + `${data.screen_distance ? `, Schirm ${fmt(data.screen_distance)} m vor A` : ""}`
    + `${state.quick ? " · Schnellvorschau, Zahlen nur grob" : ""}`;
  const columns = [
    ["Modell"], ["Zukünfte", "Wiederholungen × Zukünfte je Wiederholung"],
    ["rechts vorbei", "ohne Zusammenstoß; in Klammern 95-%-Bereich über Wiederholungen; darunter die Seite allein"],
    ["links vorbei", "ohne Zusammenstoß"],
    [`Zusammenstoß < ${fmt(settings.threshold)} m`, "kleinster Mitte-zu-Mitte-Abstand zu irgendeiner Person unter der Schwelle"],
    ["nicht vorbei", "am Ende der Vorhersage noch nicht am Gegenüber vorbei"],
    ["Index 0", "nur die erste Zukunft je Wiederholung, Seite ohne Schwelle"], ["D", "Streuungsindex der Seite"],
    ["kleinster Abstand", "Median über alle Zukünfte"], ["Ausweichen", "häufigste Muster"],
    ["Schirm", "Median der seitlichen Kreuzung (positiv = links von A) und Trefferbild"],
    ["Wackeln", "Endpunkte zwischen Wiederholungen / zwischen Zukünften"], ["Zeit"],
  ];
  const head = table.createTHead().insertRow();
  for (const [name, title] of columns) head.append(html("th", { text: name, title }));
  const body = table.createTBody();

  for (const result of data.results) {
    const summary = result.summary;
    const row = body.insertRow();
    row.classList.toggle("selected", result.key === state.selected);
    row.addEventListener("click", () => selectModel(result.key));
    const dot = html("i");
    dot.style.background = modelColor(result.key);
    const modelCell = addCell(row, [dot, result.label], "model-cell");
    for (const warning of modelInfo(result.key)?.warnings || []) modelCell.append(html("span", { className: "flag", text: warning }));
    // Kennzeichnung: Die Tabelle zählt alle Zukünfte gleich. Modelle mit festen Köpfen gewichten sie selbst sehr ungleich.
    const score = summary.bewertung;
    const scoreLine = !score ? "" : score.art === "equal_draws" ? "gleich gewichtete Ziehungen"
      : `feste Köpfe · Gewicht der besten ${pct(score.gewicht_beste)}`;
    const futuresCell = addCell(row, [`${summary.wiederholungen} × ${summary.zukuenfte_je_wiederholung}`, scoreLine]);
    if (score) {
      futuresCell.title = score.art === "equal_draws"
        ? "Unabhängige Rauschziehungen ohne Auswahl: alle gleich wahrscheinlich, es gibt keine bestbewertete Zukunft."
        : `Gelerntes Auswahlgewicht je Zukunft (keine nachgewiesen kalibrierte Wahrscheinlichkeit). Wirksam: `
          + `${fmt(score.wirksame_zukuenfte, 1)} von ${summary.zukuenfte_je_wiederholung}. Die Tabelle zählt trotzdem alle gleich.`;
    }
    const outcome = summary.ausgang;
    const sideOnly = (name) => (summary.seite ? `Seite allein: ${pct(summary.seite[name].anteil)}` : "");
    addCell(row, outcome ? [...shareCell(outcome.rechts), sideOnly("rechts")] : "–");
    addCell(row, outcome ? [...shareCell(outcome.links), sideOnly("links")] : "–");
    addCell(row, outcome ? [...shareCell(outcome.zusammenstoss),
      `${outcome.zusammenstoss.anzahl} von ${outcome.zusammenstoss.von}`] : "–");
    const drift = summary.stehende_bewegung;
    addCell(row, outcome ? [...shareCell(outcome.nicht_vorbei),
      drift ? `Stehende laufen ${fmt(drift.median)} m` : ""] : "–");
    addCell(row, summary.index0 ? [`${summary.index0.rechts} / ${summary.index0.von} rechts`,
      `bei 50 : 50: ${summary.index0.bereich_bei_50_50[0]}–${summary.index0.bereich_bei_50_50[1]}`] : "–");
    const dispersion = summary.streuungsindex;
    addCell(row, dispersion === undefined || dispersion === null ? "–"
      : [fmt(dispersion), dispersion < 1e-6 ? "alle Wiederholungen gleich" : ""]);
    const distance = summary.kleinster_abstand;
    const anyone = summary.kleinster_abstand_alle;
    const others = data.scene.persons.length > 2 && anyone ? `zu allen: ${fmt(anyone.median)} m` : "";
    addCell(row, distance ? [`${fmt(distance.median)} m`, `10 %: ${fmt(distance.q10)} m · min ${fmt(distance.min)} m`,
      others] : "–");
    if (summary.koordination) {
      const total = Object.values(summary.koordination).reduce((a, b) => a + b, 0) || 1;
      const ranked = Object.entries(summary.koordination).sort((a, b) => b[1] - a[1]);
      const cell = addCell(row, ranked.slice(0, 2).filter(([, count]) => count > 0)
        .map(([name, count]) => `${name} ${pct(count / total)}`));
      cell.title = ranked.map(([name, count]) => `${name}: ${count}`).join("\n");
    } else {
      addCell(row, "–");
    }
    const screen = summary.schirm;
    const nullScreen = result.null?.summary.schirm;
    const screenParts = [];
    if (screen && screen.median !== null) {
      screenParts.push(`${fmt(screen.median)} m`);
      if (screen.erreicht < 0.999) screenParts.push(`nur ${pct(screen.erreicht)} erreichen ihn`);
      if (nullScreen && nullScreen.median !== null) {
        screenParts.push(`allein ${fmt(nullScreen.median)} m · Ablenkung ${fmt(screen.median - nullScreen.median)} m`);
      }
    } else {
      screenParts.push("–");
    }
    const screenCell = addCell(row, screenParts);
    if (result.per_future.screen_lateral) {
      screenCell.append(miniHistogram(result.per_future.screen_lateral, result.per_future.outcome,
        result.null?.per_future.screen_lateral));
    }
    const spread = summary.streuung;
    const spreadCell = addCell(row, spread && spread.zwischen_wiederholungen !== null
      ? [`${fmt(100 * spread.zwischen_wiederholungen, 1)} / ${fmt(100 * (spread.zwischen_zukuenften ?? NaN), 0)} cm`]
      : ["–", summary.wiederholungen < 2 ? "braucht ≥ 2 Wiederholungen" : ""]);
    if (spreadWarning(result)) spreadCell.append(html("span", { className: "flag", text: "Wiederholungen fast gleich" }));
    addCell(row, `${fmt(result.seconds, 1)} s`);
  }
  if (data.reference) addReferenceRow(body, data.reference, columns.length);
  const reference = data.reference?.anwendbar ? data.reference : null;

  const noteTexts = [];
  for (const result of data.results) {
    const spread = result.summary.streuung;
    if (spreadWarning(result)) {
      noteTexts.push(`⚠ ${result.label}: Die Wiederholungen sind fast gleich. Dieselbe Zukunft verschiebt sich zwischen `
        + `Wiederholungen nur um ${fmt(100 * spread.zwischen_wiederholungen, 1)} cm, die ${result.samples} Zukünfte streuen `
        + `untereinander ${fmt(100 * spread.zwischen_zukuenften, 0)} cm. Der Bereich in Klammern ist dann zu schmal. `
        + "Für echte Wiederholungen Eingangsrauschen einschalten.");
    }
    if (modelInfo(result.key)?.deterministic && settings.noise_sigma === 0 && settings.repetitions > 1) {
      noteTexts.push(`${result.label} ist deterministisch: Ohne Eingangsrauschen sind alle Wiederholungen gleich.`);
    }
  }
  for (const result of data.results) {
    const drift = result.summary.stehende_bewegung;
    if (drift && drift.median > STANDING_DRIFT_M) {
      noteTexts.push(`⚠ ${result.label}: Die stehenden Personen laufen in der Vorhersage los (Median ${fmt(drift.median)} m, `
        + `10 % sogar über ${fmt(drift.q90)} m in ${fmt(settings.horizon_s, 1)} s). Für das Modell sind sie kein festes `
        + "Hindernis; „nicht vorbei“ kann dann auch heißen, dass das Gegenüber vor A herläuft. Das Trefferbild am "
        + "Schirm hängt davon nicht ab.");
    }
  }
  for (const result of data.results) {
    const score = result.summary.bewertung;
    if (score && score.art === "selection_weights" && score.gewicht_beste >= 0.5) {
      noteTexts.push(`⚠ ${result.label}: Das Modell gibt einer einzigen seiner ${result.samples} Zukünfte im Mittel `
        + `${pct(score.gewicht_beste)} Auswahlgewicht (wirksam ${fmt(score.wirksame_zukuenfte, 1)} Zukünfte). Die Tabelle zählt `
        + "alle gleich; die Anteile beschreiben deshalb vor allem Zukünfte, die das Modell selbst kaum wählt. Das Gewicht ist "
        + "gelernt und keine nachgewiesen kalibrierte Wahrscheinlichkeit.");
    }
  }
  for (const result of data.results) {
    const collisions = result.summary.ausgang?.zusammenstoss;
    if (collisions && collisions.anteil >= 0.5) {
      noteTexts.push(`${result.label}: In ${pct(collisions.anteil)} der Zukünfte kommen sich A und das Gegenüber näher als `
        + `${fmt(settings.threshold)} m (Mitte zu Mitte). Das wäre ein Zusammenstoß, die Seite allein sagt dann wenig.`
        + (reference ? ` In echten Begegnungen mit diesem Versatz: ${pct(reference.ausgang.zusammenstoss.anteil)}.` : ""));
    }
  }
  for (const hint of reference?.hinweise || []) noteTexts.push(`Echte Begegnungen: ${hint}`);
  if (!data.results.some((result) => result.summary.seite)) {
    noteTexts.push("Ohne Gegenüber gibt es keine Vorbeigangsseite. Gezeigt werden Schirm und Endpunkte.");
  }
  for (const text of noteTexts) notes.append(html("p", { text }));
  renderFindings(data);
}

// ---------------------------------------------------------------- Dateien

function download(name, data) {
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = html("a");
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

const fileName = (prefix) => `${prefix}_${(state.scene.name || "szene").replace(/[^\p{L}\p{N}_-]+/gu, "_")}.json`;

async function loadScene(event) {
  const file = event.target.files[0];
  if (!file) return;
  try {
    const data = JSON.parse(await file.text());
    const fileMap = data.map_id ?? DEFAULT_WORLD_MAP;
    const checked = await api("/api/check", { scene: data.scene ?? data }, fileMap);
    if (fileMap !== state.config.map_id) {
      openWorldMap(fileMap, { map_id: fileMap, scene: checked.scene, settings: data.settings });
      return;
    }
    setScene(checked.scene, checked);
    if (data.settings) applySettings(data.settings);
    setStatus(`Szene „${checked.scene.name}“ geladen`);
  } catch (error) {
    setStatus(`Laden fehlgeschlagen: ${error.message}`, true);
  }
  event.target.value = "";
}

// ---------------------------------------------------------------- Ereignisse

function bindEvents() {
  $("preset-select").addEventListener("change", buildPresetParams);
  $("apply-preset").addEventListener("click", applyPreset);
  $("scene-name").addEventListener("input", (event) => { state.scene.name = event.target.value; });
  $("no-partner").addEventListener("change", () => {
    state.scene.partner = null;
    sceneChanged({ table: true });
  });
  $("add-person").addEventListener("click", addPerson);
  $("mirror-y").addEventListener("click", () => mirror("y"));
  $("mirror-x").addEventListener("click", () => mirror("x"));
  $("screen-auto").addEventListener("change", (event) => {
    state.scene.screen_distance = event.target.checked ? null : round(state.info.screen_distance ?? 1, 2);
    syncSceneControls();
    sceneChanged();
  });
  $("screen-distance").addEventListener("input", (event) => {
    const value = Number(event.target.value);
    if (value > 0) {
      state.scene.screen_distance = value;
      sceneChanged();
    }
  });
  $("noise-data").addEventListener("click", () => { $("noise").value = state.config.defaults.noise_sigma_data; });
  $("predict").addEventListener("click", () => predict());
  for (const id of ["show-futures", "show-ends", "show-null", "color-mode"]) {
    $(id).addEventListener("change", renderResults);
  }
  $("fit-corridor").addEventListener("click", () => {
    state.view = corridorView();
    renderView();
  });
  $("fit-scene").addEventListener("click", fitScene);
  $("live").addEventListener("change", maybeLive);
  $("save-scene").addEventListener("click", () => download(fileName("weltbaukasten_szene"),
    currentSceneFile()));
  $("load-scene").addEventListener("change", loadScene);
  $("run-interference").addEventListener("click", runInterference);
  $("run-decision").addEventListener("click", runDecision);
  $("load-analysis").addEventListener("change", loadAnalysis);
  $("save-interference").addEventListener("click", () => {
    if (state.interference) download("doppelspalt_wand.json", state.interference);
  });
  $("save-decision").addEventListener("click", () => {
    if (state.decision) download("entscheidungskurve.json", state.decision);
  });
  $("save-result").addEventListener("click", () => {
    if (state.result) download(fileName("weltbaukasten_ergebnis"), { format: "weltbaukasten-ergebnis/v1", ...state.result });
  });
  svg.addEventListener("pointerdown", onPointerDown);
  svg.addEventListener("pointermove", onPointerMove);
  svg.addEventListener("pointerup", onPointerUp);
  svg.addEventListener("pointercancel", onPointerUp);
  svg.addEventListener("wheel", onWheel, { passive: false });
  svg.addEventListener("dblclick", (event) => {
    if (event.target.closest("[data-drag]")) return;
    state.view = corridorView();
    renderView();
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) predict();
  });
}

init();
