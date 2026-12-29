"""Rechnet den Bericht der Baselines mit eigenem Code nach: Bahnen + Rohdaten + Formeln aus Kapitel 3.

  python baselines_nachrechnen.py val|test

Eigene Rechnung: Personengruppe, ES, ADE, minADE, Streuung, Kontakt, Wand, direktes Tempo der sechs Baseline-Zeilen und die
Bereiche der Vergleiche (eigene Blockbildung, eigene Zufallszahlen). Aus den Teilen der Endtabelle kommen nur die Werte
unserer eigenen Modelle je Person und Welt.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
split = sys.argv[1]
FOLDER = ROOT / f"outputs/moflow_baseline/auswertung_{split}"
MAIN = ROOT / "outputs/abschluss_20261115" / {"val": "endtabelle", "test": "endtabelle_test"}[split]
LINES = ("original_teacher", "original_student", "solo_welten", "solo_welt", "solo_teacher_offen", "solo_student_offen")
CONTACT = json.loads((FOLDER / "lauf_baselines.json").read_text())["kontakt_m"]
WALL_X, DT = 4.0, 0.4
with open(ROOT / f"data/interim/moflow_bi2009/original/bi2009/bi2009_{split}.pkl", "rb") as handle:
    scenes = pickle.load(handle)["scenes"]


def contact(tracks):
    """[K,n,13,2] -> [K,n]: Abstand auf jedem der zwölf Abschnitte, linear interpoliert, unter der Grenze und am Anker nicht."""
    offset = tracks[:, None, :] - tracks[:, :, None]  # [K,i,j,13,2]
    start, step = offset[..., :-1, :], np.diff(offset, axis=-2)
    length = (step ** 2).sum(-1)
    when = np.clip(-(start * step).sum(-1) / np.where(length > 0, length, 1), 0, 1)
    nearest = np.sqrt(((start + when[..., None] * step) ** 2).sum(-1)).min(-1)
    anchor = np.sqrt((offset[..., 0, :] ** 2).sum(-1))
    hit = (nearest < CONTACT) & (anchor >= CONTACT)
    hit[:, np.arange(hit.shape[1]), np.arange(hit.shape[1])] = False
    return hit.any(-1)


def wall(tracks, width):
    beyond = (np.abs(tracks[..., 0]) <= WALL_X) & ((tracks[..., 1] < 0) | (tracks[..., 1] > width))
    return ~beyond[..., 0] & beyond[..., 1:].any(-1)


def fitted_speed(points, seen):
    """Tempo der Ausgleichsgeraden durch die letzten lückenlosen Punkte bis zum Anker; NaN unter vier Punkten."""
    count = 0
    while count < len(seen) and seen[-1 - count]:
        count += 1
    if count < 4:
        return np.nan
    slope = np.polyfit(DT * np.arange(count), points[-count:].astype(np.float64), 1)[0]
    return float(np.hypot(*slope))


own = {name: {key: [] for key in ("es", "ade", "minade", "streuung", "kontakt", "wand", "tempo")} for name in LINES}
person, index_of, start_of, recording_of, real = [], [], [], [], {"kontakt": [], "wand": []}
for index, scene in enumerate(scenes):
    past, future = np.asarray(scene["obs_traj"], np.float64), np.asarray(scene["fut_traj"], np.float64)
    seen, known = np.asarray(scene["past_valid_mask"]), np.asarray(scene["future_valid_mask"])
    chosen = np.flatnonzero(seen[:, 6] & seen[:, 7] & known.all(1))
    file = FOLDER / "bahnen" / f"szene_{index:04d}.npz"
    if not len(chosen):
        assert not file.exists() or len(np.load(file)["zeile"]) == 0, index
        continue
    with np.load(file) as handle:
        saved = {key: handle[key] for key in handle.files}
    assert np.array_equal(saved["zeile"], chosen) and np.array_equal(saved["person"], np.asarray(scene["agent_ids"])[chosen]), index
    width = float(scene["recording_name"].split("-")[1]) / 100
    anchor, truth = past[chosen, 7], future[chosen]
    speed = np.array([fitted_speed(past[row], seen[row]) for row in chosen])
    true_track = np.concatenate([anchor[:, None], truth], 1)
    true_speed = np.linalg.norm(np.diff(true_track, axis=1), axis=-1).mean(1)
    real["kontakt"].append(contact(true_track[None])[0]); real["wand"].append(wall(true_track[None], width)[0])
    for name in LINES:
        tracks = saved[name].astype(np.float64)
        worlds = len(tracks)
        assert np.isfinite(tracks).all(), (index, name)
        error = np.linalg.norm(tracks - truth, axis=-1).mean(-1)
        pairs = np.linalg.norm(tracks[:, None] - tracks[None], axis=-1).mean(-1).sum((0, 1))  # über s != s', Diagonale 0
        spread = pairs / (worlds * (worlds - 1)) if worlds > 1 else np.zeros(len(chosen))
        full = np.concatenate([np.broadcast_to(anchor[None, :, None], (worlds, len(chosen), 1, 2)), tracks], 2)
        gone = np.linalg.norm(np.diff(full, axis=2), axis=-1).mean(-1)
        ratio = np.where(np.isfinite(speed) & (speed >= 0.1), gone / true_speed, np.nan)
        entry = own[name]
        entry["ade"].append(error.mean(0)); entry["minade"].append(error.min(0)); entry["streuung"].append(spread)
        entry["es"].append(error.mean(0) - spread / 2); entry["kontakt"].append(contact(full).mean(0))
        entry["wand"].append(wall(full, width).mean(0)); entry["tempo"].append(ratio)
    person.append(saved["person"]); index_of.append(np.full(len(chosen), index))
    start_of.append(np.full(len(chosen), int(scene["start_frame"]))); recording_of.append(np.full(len(chosen), scene["recording_name"]))
person, index_of, start_of, recording_of = map(np.concatenate, (person, index_of, start_of, recording_of))
own = {name: {key: np.concatenate(value, -1) for key, value in entry.items()} for name, entry in own.items()}
print(f"{len(np.unique(index_of))} Szenen, {len(person)} Personenfenster, Kontaktgrenze {CONTACT:.4f} m")

known = json.loads((FOLDER / "baselines.json").read_text())
KEYS = {"es": ("es_k1", 1), "ade": ("ade_k1", 1), "minade": ("ade_k20", 1), "streuung": ("streuung", 1), "kontakt": ("kontakt", 100), "wand": ("wand", 100)}
worst = {}
for name in LINES:
    cells = []
    for key, (measure, factor) in {**KEYS, "tempo": ("tempo_direkt", 1)}.items():
        told = known["masse"][name][measure]
        mine = factor * (np.nanmedian(own[name][key]) if key == "tempo" else own[name][key].mean())
        if told is None:
            cells.append(f"{key} {mine:.4f} (Bericht leer)")
            continue
        scale = 100 if key == "tempo" and told["wert"] > 5 else 1
        worst[key] = max(worst.get(key, 0), abs(scale * mine - told["wert"]))
        cells.append(f"{key} {mine:.4f}")
    print(f"{name:20s}", ", ".join(cells))
print("echte Bahnen: Kontakt %.3f %%, Wand %.3f %%" % tuple(100 * np.concatenate(real[key]).mean() for key in ("kontakt", "wand")),
      "| Bericht:", {key: round(known["masse"]["echt"][key]["wert"], 3) for key in ("kontakt", "wand")})
print("größte Abweichung vom Bericht:", {key: float(f"{value:.1e}") for key, value in worst.items()})

# Vergleiche: Werte unserer Modelle je Person aus den Teilen der Endtabelle, Blöcke und Ziehung selbst gebaut
sys.path.insert(0, str(ROOT))
from model_comparison import endtabelle_report as report  # noqa: E402

table = report.load(MAIN)
assert np.array_equal(table["record"]["szene"], index_of) and np.array_equal(table["record"]["person"], person)
families = {key: members for key, _, members in report.TABLE_FAMILIES}


def ours(model, measure):
    values = table["values"][model]
    error = values["ade_m"].astype(np.float64)
    if measure == "ade_k1":
        return error.mean(0)
    if measure == "ade_k20":
        return error.min(0)
    if measure == "es_k1":
        return error.mean(0) - (values["streuung_m"].astype(np.float64).reshape(-1) / 2 if "streuung_m" in values and len(error) > 1 else 0)
    return values[{"kontakt": "kontakt", "wand": "wand"}[measure]].astype(np.float64).mean(0)


REVERSE = {measure: key for key, (measure, _) in KEYS.items()}
blocks = np.zeros(len(person), int)
groups = []
for name in np.unique(recording_of):
    mask = recording_of == name
    number = (start_of[mask] - start_of[mask].min()) // 20
    _, dense = np.unique(number, return_inverse=True)
    blocks[mask] = dense + sum(map(len, groups))
    groups.append(np.arange(dense.max() + 1) + sum(map(len, groups)))
total = sum(map(len, groups))
size = np.bincount(blocks, minlength=total)
random = np.random.default_rng(20261226)
draws = np.zeros((4000, total))
for group in groups:
    picked = random.integers(0, len(group), (len(draws), len(group)))
    for row, pick in enumerate(picked):
        draws[row, group] = np.bincount(pick, minlength=len(group))
print(f"{total} Zeitblöcke, Bericht {known['umfang']['bloecke']}")
gap, edge, flips = 0.0, 0.0, []
print("Schlüssel in der Endtabelle:", sorted(next(iter(table["values"].values()))))
for entry in known["vergleiche"]:
    measure = entry["mass"]
    side = []
    for key in (entry["a"], entry["b"]):
        if key in own:
            side.append(own[key][REVERSE[measure]])
        else:
            side.append(np.mean([ours(model, measure) for model in families[key]], 0))
    factor = {"cm": 100, "Pp": 100}.get(entry["einheit"], 100)
    difference = factor * (side[0] - side[1])
    value = difference.mean()
    sums = np.bincount(blocks, difference, minlength=total)
    drawn = (draws @ sums) / (draws @ size)
    low, high = np.quantile(drawn, [0.025, 0.975])
    gap = max(gap, abs(value - entry["wert"]))
    width = max(entry["bereich"][1] - entry["bereich"][0], 1e-9)
    edge = max(edge, abs(low - entry["bereich"][0]) / width, abs(high - entry["bereich"][1]) / width)
    if (low > 0 or high < 0) != entry["ohne_null"]:
        flips.append((entry["name"], measure))
    print(f"  {entry['rolle']:9.9s} {entry['name'][:58]:58s} {measure:8s} {value:+8.2f} [{low:+7.2f}, {high:+7.2f}]  Bericht {entry['wert']:+8.2f} "
          f"[{entry['bereich'][0]:+7.2f}, {entry['bereich'][1]:+7.2f}] {'ohne Null' if entry['ohne_null'] else 'Null drin'}")
print(f"Vergleiche: größte Abweichung im Wert {gap:.1e}, an den Rändern höchstens {100 * edge:.0f} % der Breite, andere Einstufung: {flips or 'keine'}")
