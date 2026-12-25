"""Doppelspalt-Test: Ist das Muster hinter zwei offenen Lücken die Mischung der Muster mit je einer Lücke?

Aufbau (Vorlage „Wand mit Lücken“, A geht in +x auf eine Wand aus stehenden Personen zu): dieselbe
Szene dreimal, mit beiden Lücken, nur der linken und nur der rechten. Am Schirm hinter der Wand
liegt das Trefferbild von A. Wären Personen klassische Teilchen, die sich für eine Lücke
entscheiden, wäre das Muster mit zwei Lücken die gewichtete Summe der Einzelmuster. Wellen
zeigten einen zusätzlichen Kreuzterm: Streifen, deren Lage davon abhängt, dass beide Lücken offen sind.

Gemessen wird das ohne Annahme über Streifen: Für jede Zukunft steht fest, durch welche Lücke A
die Wand erreicht (``gate``). Verglichen wird das Muster der Zukünfte, die durch die linke Lücke
gehen, bei zwei offenen Lücken mit dem bei nur der linken offenen, ebenso rechts. Der Abstand der
beiden Muster ist die Totalvariation D (0 gleich, 1 ohne Überlappung). Ob D größer ist, als reiner
Zufall ihn macht, entscheidet ein Permutationstest über Wiederholungen (eine Wiederholung ist die
Einheit, nicht die einzelne Zukunft, weil die K Zukünfte einer Wiederholung zusammenhängen).

Voraussetzung ist, dass das Modell die Wand überhaupt als Wand behandelt: Gehen die meisten
Zukünfte nicht durch eine Lücke, sondern durch die Pfosten, gibt es keinen Doppelspalt, und der
Test sagt nichts über Wellen. Das steht dann als Urteil ``wand_ignoriert`` im Ergebnis.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .metrics import default_screen_distance, evaluate
from .scene import PRESETS, slit_gap_centers

CONDITIONS = ("beide", "links", "rechts")
BIN_M = 0.1  # wie HIST_BIN_M der Oberfläche: Klassenbreite des Trefferbilds
RANGE_M = 3.0  # von Hand gesetzt: das Trefferbild reicht seitlich bis ± diesen Wert (etwa die Korridorbreite)
PERMUTATIONS = 1000  # von Hand gesetzt: Zahl der Vertauschungen im Permutationstest
ALPHA = 0.05  # von Hand gesetzt: Irrtumswahrscheinlichkeit des Tests
MIN_UNITS = 5  # von Hand gesetzt: Wiederholungen je Bedingung mit Durchgängen, darunter wird nicht getestet
MIN_FUTURES = 30  # von Hand gesetzt: Durchgänge durch eine Lücke je Bedingung, darunter wird nicht getestet
MIN_GAP_SHARE = 0.3  # von Hand gesetzt: Anteil der Zukünfte durch eine Lücke, ab dem die Wand als Wand gilt
SEED = 0  # fester Seed der Permutationen: dasselbe Ergebnis bei gleichen Eingaben
GATE_LEFT, GATE_RIGHT, GATE_OTHER, GATE_NONE = 1, -1, 0, 2

VERDICTS = {
    "klassisch": "Muster hinter zwei Lücken = Mischung der Einzelmuster (kein Hinweis auf Interferenz).",
    "kontext": "Das Muster hängt davon ab, ob die andere Lücke offen ist (nicht additiv). Das ist noch kein "
               "Wellenbeweis: Die Pfosten der anderen Lücke verändern die Eingabe des Modells.",
    "wand_ignoriert": "Die meisten Zukünfte gehen nicht durch eine Lücke: Das Modell behandelt die Wand nicht als "
                      "Wand. Dann gibt es keinen Doppelspalt, und der Test sagt nichts über Wellen.",
    "zu_wenig": "Zu wenige Durchgänge durch die Lücken für einen Test (mehr Wiederholungen rechnen).",
}


def edges() -> np.ndarray:
    return np.arange(-RANGE_M, RANGE_M + BIN_M / 2, BIN_M)


def wall_crossing(tracks: np.ndarray, wall_x: float) -> np.ndarray:
    """y-Position [N], an der die Bahnen [N,T,2] die Wandebene x = ``wall_x`` erstmals erreichen; sonst NaN."""
    x, y = tracks[..., 0], tracks[..., 1]
    reached = x >= wall_x
    reached[:, 0] = False
    hit = reached.any(axis=1)
    index = np.where(hit, reached.argmax(axis=1), 1)
    rows = np.arange(len(index))
    x0, x1 = x[rows, index - 1], x[rows, index]
    fraction = np.where(x1 - x0 > 1e-12, (wall_x - x0) / np.maximum(x1 - x0, 1e-12), 0.0)
    value = y[rows, index - 1] + fraction * (y[rows, index] - y[rows, index - 1])
    return np.where(hit, value, np.nan)


def gate_codes(crossing: np.ndarray, left: float, right: float, half_width: float) -> np.ndarray:
    """Durch welche Lücke A die Wand erreicht: links, rechts, durch die Pfosten, gar nicht (``GATE_*``)."""
    codes = np.full(crossing.shape, GATE_OTHER, dtype=np.int8)
    codes[np.abs(crossing - left) <= half_width] = GATE_LEFT
    codes[np.abs(crossing - right) <= half_width] = GATE_RIGHT
    codes[~np.isfinite(crossing)] = GATE_NONE
    return codes


def unit_counts(values: np.ndarray, chosen: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Histogramm je Wiederholung [R, Klassen] der ``values`` [R,K], die ``chosen`` [R,K] sind (und endlich)."""
    counts = np.zeros((values.shape[0], len(grid) - 1))
    for row in range(values.shape[0]):
        picked = values[row][chosen[row] & np.isfinite(values[row])]
        counts[row] = np.histogram(np.clip(picked, grid[0], grid[-1] - 1e-9), grid)[0]
    return counts


def total_variation(first: np.ndarray, second: np.ndarray) -> float | None:
    """Totalvariationsabstand zweier Zählvektoren (nach Normierung); ``None``, wenn einer leer ist."""
    if first.sum() <= 0 or second.sum() <= 0:
        return None
    return float(0.5 * np.abs(first / first.sum() - second / second.sum()).sum())


def permutation_test(first: np.ndarray, second: np.ndarray, rng: np.random.Generator,
                     permutations: int = PERMUTATIONS) -> dict[str, Any]:
    """Unterscheiden sich zwei Muster mehr als der Zufall? Einheiten sind die Zeilen (Wiederholungen).

    ``first`` [U1,B] und ``second`` [U2,B] sind Zählungen je Wiederholung. Unter der Nullhypothese
    „gleiches Muster“ lassen sich die U1+U2 Zeilen beliebig auf zwei Gruppen verteilen; die
    Gruppengrößen bleiben dabei fest. ``rauschen`` ist der Median von D bei zufälliger Verteilung:
    So groß wird D schon durch die endliche Stichprobe.
    """
    observed = total_variation(first.sum(0), second.sum(0))
    units = len(first) + len(second)
    result: dict[str, Any] = {"D": observed, "p": None, "rauschen": None, "einheiten": [len(first), len(second)],
                              "zukuenfte": [int(first.sum()), int(second.sum())]}
    if observed is None or min(len(first), len(second)) < 1:
        return result
    pooled = np.concatenate([first, second])
    draws = []
    for _ in range(permutations):
        order = rng.permutation(units)
        draws.append(total_variation(pooled[order[:len(first)]].sum(0), pooled[order[len(first):]].sum(0)))
    draws = np.array([value for value in draws if value is not None])
    if len(draws):
        result["p"] = float((1 + (draws >= observed - 1e-12).sum()) / (1 + len(draws)))
        result["rauschen"] = float(np.median(draws))
    return result


def analyse_model(screen: dict[str, np.ndarray], gate: dict[str, np.ndarray], rng: np.random.Generator,
                  permutations: int = PERMUTATIONS) -> dict[str, Any]:
    """Auswertung eines Modells aus Schirmpositionen und Lückenzuordnung je Bedingung (Arrays [R,K])."""
    grid = edges()
    both, left_only, right_only = (screen[name] for name in CONDITIONS)
    gate_both = gate["beide"]
    crossed = gate_both != GATE_NONE
    through = (gate_both == GATE_LEFT) | (gate_both == GATE_RIGHT)
    ways = {"links": float((gate_both == GATE_LEFT).mean()), "rechts": float((gate_both == GATE_RIGHT).mean()),
            "pfosten": float((gate_both == GATE_OTHER).mean()), "nicht_erreicht": float((~crossed).mean())}
    gap_share = float(through.sum() / max(crossed.sum(), 1))
    classes = {
        "links": (unit_counts(both, gate_both == GATE_LEFT, grid), unit_counts(left_only, gate["links"] == GATE_LEFT, grid)),
        "rechts": (unit_counts(both, gate_both == GATE_RIGHT, grid),
                   unit_counts(right_only, gate["rechts"] == GATE_RIGHT, grid)),
    }
    tests = {}
    for name, (with_both, alone) in classes.items():
        # nur Wiederholungen, in denen die Klasse vorkommt; sonst zählt eine leere Zeile als „Muster ohne Durchgang“
        tests[name] = permutation_test(with_both[with_both.sum(1) > 0], alone[alone.sum(1) > 0], rng, permutations)
    weights = {name: float(((gate_both == code)).sum()) for name, code in (("links", GATE_LEFT), ("rechts", GATE_RIGHT))}
    shares = {name: weights[name] / max(sum(weights.values()), 1) for name in weights}
    available = [tests[name] for name in ("links", "rechts") if tests[name]["p"] is not None]
    enough = all(min(tests[name]["zukuenfte"]) >= MIN_FUTURES and min(tests[name]["einheiten"]) >= MIN_UNITS
                 for name in ("links", "rechts"))
    p_value = min(1.0, 2 * min(entry["p"] for entry in available)) if available else None  # Bonferroni über 2 Lücken
    total_d = sum(shares[name] * tests[name]["D"] for name in shares if tests[name]["D"] is not None) if available else None
    if gap_share < MIN_GAP_SHARE:
        verdict = "wand_ignoriert"
    elif not enough or p_value is None:
        verdict = "zu_wenig"
    else:
        verdict = "kontext" if p_value < ALPHA else "klassisch"

    def density(counts: np.ndarray) -> np.ndarray:
        total = counts.sum()
        return counts / total if total > 0 else np.zeros_like(counts, dtype=float)

    pattern_both = density(unit_counts(both, crossed & np.isfinite(both), grid).sum(0))
    # Mischung: je Weg das Einzelmuster, gewichtet mit dem Anteil des Wegs bei zwei Lücken; Pfosten wie beobachtet
    mixture = np.zeros(len(grid) - 1)
    reached = max(int(np.isfinite(both).sum()), 1)
    for name, code in (("links", GATE_LEFT), ("rechts", GATE_RIGHT)):
        weight = float(((gate_both == code) & np.isfinite(both)).sum()) / reached
        mixture += weight * density(classes[name][1].sum(0))
    other = (gate_both == GATE_OTHER) & np.isfinite(both)
    mixture += float(other.sum()) / reached * density(unit_counts(both, other, grid).sum(0))
    return {
        "wege": ways, "durchgang": gap_share,
        "muster": {"beide": pattern_both.tolist(), "mischung": mixture.tolist(),
                   "links": density(unit_counts(left_only, np.isfinite(left_only), grid).sum(0)).tolist(),
                   "rechts": density(unit_counts(right_only, np.isfinite(right_only), grid).sum(0)).tolist()},
        "test": {**tests, "gesamt": {"D": total_d, "p": p_value}},
        "urteil": {"status": verdict, "text": VERDICTS[verdict]},
    }


def run_interference(suite: Any, keys: list[str], *, repetitions: int, seed: int, noise_sigma: float,
                     overrides: dict[str, Any] | None = None, permutations: int = PERMUTATIONS,
                     lock: Any = None, progress: Any = None) -> dict[str, Any]:
    """Die drei Wand-Bedingungen mit den Modellen ``keys`` rechnen und je Modell auswerten."""
    context, horizon = suite.context, suite.context.future_frames * suite.context.dt
    preset = PRESETS["wand"]
    values = preset.resolve(context, {**(overrides or {}), "gaps": "beide"})
    centers = slit_gap_centers(values)
    left, right = max(centers["beide"]), min(centers["beide"])
    half_width = values["gap_width"] / 2
    screens: dict[str, dict[str, np.ndarray]] = {key: {} for key in keys}
    gates: dict[str, dict[str, np.ndarray]] = {key: {} for key in keys}
    screen_distance = None
    for step, name in enumerate(CONDITIONS):
        scene = preset.make(context, {**values, "gaps": name})
        screen_distance = default_screen_distance(scene, horizon)
        if progress:
            progress(step, len(CONDITIONS), name)
        if lock is not None:
            with lock:
                futures, anchors, _ = suite.run(scene, keys, seed=seed, repetitions=repetitions, noise_sigma=noise_sigma)
        else:
            futures, anchors, _ = suite.run(scene, keys, seed=seed, repetitions=repetitions, noise_sigma=noise_sigma)
        for key in keys:
            repetitions_n, samples = futures[key].shape[:2]
            flat = futures[key].reshape(repetitions_n * samples, *futures[key].shape[2:])
            repeated = np.repeat(anchors, samples, axis=0)
            evaluation = evaluate(flat, repeated, scene, context.dt, screen_distance)
            tracks = np.concatenate([repeated[:, 0, None, :], flat[:, 0]], axis=1)
            shape = (repetitions_n, samples)
            screens[key][name] = evaluation["screen_lateral"].reshape(shape)
            gates[key][name] = gate_codes(wall_crossing(tracks, values["x_c"]), left, right, half_width).reshape(shape)
    rng = np.random.default_rng(SEED)
    models = []
    for key in keys:
        analysis = analyse_model(screens[key], gates[key], rng, permutations)
        models.append({"key": key, "label": suite.models[key].label, **analysis})
    return {
        "bins": ((edges()[:-1] + edges()[1:]) / 2).round(3).tolist(), "bin_m": BIN_M,
        "szene": {"x_wand": values["x_c"], "luecken_m": [left - values["y_c"], right - values["y_c"]],
                  "luecke_breite_m": values["gap_width"], "schirm_m": screen_distance,
                  "parameter": {key: values[key] for key in ("v", "t_star", "gap_width", "gap_separation", "spacing")}},
        "einstellungen": {"wiederholungen": repetitions, "seed": seed, "eingangsrauschen_m": noise_sigma,
                          "permutationen": permutations, "alpha": ALPHA, "mindest_durchgang": MIN_GAP_SHARE},
        "modelle": models, "bedingungen": list(CONDITIONS),
    }
