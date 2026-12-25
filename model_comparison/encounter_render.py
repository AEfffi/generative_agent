"""Bilder der Batch-Auswertung des Doppelspalt-Tests (deutsch beschriftet, gleiche Achsen für alle Modelle).

``bahnen_<szenario>.png``        alle Zukünfte, A blau, B orange; Zeilen Ensembles, Spalten Modelle
``schirm_<szenario>.png``        Trefferbild am Schirm, A allein gestrichelt
``anteile_<szenario>.png``       Anteil rechts vorbei und Zusammenstöße mit Intervallen, Linien bei 50 %
                                 und beim Wert echter Begegnungen
``zaehlung_binomial.png``        Rechts-Zählung bei Sampleindex 0 je 100 Wiederholungen gegen die Binomialverteilung
``streuung_wiederholungen.png``  Anteil rechts je Wiederholung, D im Titel, Münzwurf-Erwartung gestrichelt
``intensitaet_karte_<E>.png``    wo A jede Querlinie kreuzt, für alle Abstände zugleich; Zeilen Szenarien
``intensitaet_schirme_<E>.png``  Intensität an jedem Schirm, je Szenario eine Linie
``intensitaet_differenz_<E>.png`` Intensität mit Gegenüber minus Intensität allein, je Schirm
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binom

from model_comparison.encounter_reference import AXIS, BLUE, INK, MUTED, ORANGE, SECONDARY, SURFACE, style_axis
from model_comparison.worldbuilder.metrics import lateral, screen_crossing, unit
from model_comparison.worldbuilder.scene import past_track, scene_from_dict

ENSEMBLE_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")  # Kategorienfarben 1-4 der Referenzpalette
BIN_M = 0.1  # von Hand gesetzt: Klassenbreite des Trefferbilds wie im Weltbaukasten
BLOCK_REPETITIONS = 100  # von Hand gesetzt (Auftrag): Zählung bei Index 0 je 100 Wiederholungen
NO_SIDE_SHARE = 0.5  # von Hand gesetzt: ab diesem Anteil „ohne Seite“ beschriften die Bilder einen Block so
INTENSITY_ENSEMBLES = ("E", "M")  # von Hand gesetzt: Intensitätsbilder für Rauschen wie in den Daten und das reine Modell
MAP_START_M = 0.3  # von Hand gesetzt: Karte ab 0,3 m vor dem Sollanker; näher liegt noch der verrauschte Anker selbst
INTENSITY_COLORS = (SURFACE, BLUE, "#0f3561")  # einfarbig von hell nach dunkel (Blau der Referenzpalette)
Block = dict[str, Any]


def _pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _order(meta: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    return meta["modelle"], meta["ensembles"]


def _visible(meta: dict[str, Any], scenario: str) -> list[int]:
    scene = scene_from_dict(meta["szenen"][scenario]["szene"])
    keep = meta["szenen"][scenario]["sichtbar"]
    return list(range(len(scene.persons))) if keep is None else sorted(keep)


def _grid(plt, rows: int, columns: int, width: float, height: float):
    figure, axes = plt.subplots(rows, columns, figsize=(width * columns, height * rows + 0.7), squeeze=False)
    figure.patch.set_facecolor(SURFACE)
    return figure, axes


def _label_grid(axes, models: list[dict[str, Any]], ensembles: list[dict[str, Any]], xlabel: str,
                ylabel: str) -> None:
    for column, model in enumerate(models):
        axes[0][column].set_title(model["label"], color=INK, fontsize=10, loc="left")
        axes[-1][column].set_xlabel(xlabel, color=SECONDARY, fontsize=9)
    for row, ensemble in enumerate(ensembles):
        axes[row][0].set_ylabel(f"{ensemble['kurz']}\n{ylabel}", color=SECONDARY, fontsize=9)


def _finish(figure, path: Path, title: str) -> str:
    figure.suptitle(title, color=INK, fontsize=11, x=0.01, ha="left")
    figure.tight_layout()
    figure.savefig(path, dpi=130, facecolor=SURFACE)
    _pyplot().close(figure)
    return path.name


def plot_tracks(path: Path, scenario: str, blocks: dict[tuple[str, str, str], Block], meta: dict[str, Any]) -> str:
    """Alle Zukünfte je Modell und Ensemble, dazu die beobachteten Punkte und die Korridorwände."""
    from matplotlib.collections import LineCollection

    plt = _pyplot()
    models, ensembles = _order(meta)
    scene = scene_from_dict(meta["szenen"][scenario]["szene"])
    visible = _visible(meta, scenario)
    past = {index: past_track(scene.persons[index], meta["past"], meta["dt"]) for index in visible}
    walls = meta["kontext"]["walls"]
    # Gleicher Ausschnitt in allen Bahnenbildern der Phase: alle beobachteten Punkte und fast alle Zukünfte.
    points = np.concatenate([past_track(person, meta["past"], meta["dt"]) for item in meta["szenen"].values()
                             for person in scene_from_dict(item["szene"]).persons])
    x_values = points[:, 0]
    if blocks:
        future_x = np.concatenate([block["futures"][..., 0].ravel() for block in blocks.values()])
        x_values = np.concatenate([x_values, np.quantile(future_x, [0.005, 0.995])])
    x_range = (float(x_values.min()) - 0.3, float(x_values.max()) + 0.3)
    y_range = (walls[2] - 0.2, walls[3] + 0.2) if walls else (points[:, 1].min() - 1.0, points[:, 1].max() + 1.0)
    figure, axes = _grid(plt, len(ensembles), len(models), 3.4, 1.9)
    for row, ensemble in enumerate(ensembles):
        for column, model in enumerate(models):
            axis = axes[row][column]
            style_axis(axis)
            axis.grid(False)
            if walls:
                for wall in walls[2:]:
                    axis.axhline(wall, color=INK, linewidth=2.2)
            block = blocks.get((scenario, ensemble["key"], model["key"]))
            if block is not None:
                futures, anchors = block["futures"], block["anchors"]
                repetitions, samples, count = futures.shape[:3]
                starts = np.repeat(anchors, samples, axis=0)[:, :, None]
                tracks = np.concatenate([starts, futures.reshape(repetitions * samples, *futures.shape[2:])], axis=2)
                alpha = float(np.clip(8 / len(tracks), 0.02, 0.9))
                for person_row, index in enumerate(visible):
                    color = BLUE if index == scene.target else ORANGE
                    axis.add_collection(LineCollection(tracks[:, person_row], colors=color, linewidths=0.6,
                                                       alpha=alpha))
            for index, track in past.items():
                axis.plot(track[:, 0], track[:, 1], "o", color=BLUE if index == scene.target else ORANGE,
                          markersize=3.2, markeredgecolor=INK, markeredgewidth=0.5)
            axis.set_xlim(*x_range)
            axis.set_ylim(*y_range)
            axis.set_aspect("equal")
    _label_grid(axes, models, ensembles, "x [m]", "y [m]")
    return _finish(figure, path, f"{scenario}: alle Zukünfte (A blau, Gegenüber orange; Punkte: beobachtet ohne "
                                 "Rauschen; dicke Linien: Korridorwände)")


def _screen_values(block: Block | None) -> np.ndarray:
    if block is None:
        return np.zeros(0)
    values = block["table"]["schirm_m"]
    return values[np.isfinite(values)]


def plot_screen(path: Path, scenario: str, blocks: dict[tuple[str, str, str], Block], meta: dict[str, Any],
                null_scenario: str | None) -> str:
    """Wo A den Schirm kreuzt, in Klassen von 10 cm; A allein (Nullmessung) gestrichelt."""
    plt = _pyplot()
    models, ensembles = _order(meta)
    pooled = np.concatenate([_screen_values(block) for key, block in blocks.items() if key[0] == scenario]
                            or [np.zeros(1)])
    limit = max(0.6, float(np.ceil(np.quantile(np.abs(pooled), 0.99) / BIN_M)) * BIN_M) if pooled.size else 0.6
    count = int(round(limit / BIN_M))
    # Mittlere Klasse um 0: Genau geradeaus fällt in eine Klasse, statt dass Rechenrauschen es auf zwei verteilt.
    edges = (np.arange(-count, count + 2) - 0.5) * BIN_M

    def histogram(values: np.ndarray) -> np.ndarray:
        counts, _ = np.histogram(np.clip(values, edges[0], edges[-1]), bins=edges)
        return counts / values.size

    shares = {}
    for ensemble in ensembles:
        for model in models:
            for name in (scenario, null_scenario):
                values = _screen_values(blocks.get((name, ensemble["key"], model["key"]))) if name else np.zeros(0)
                if values.size:
                    shares[(name, ensemble["key"], model["key"])] = histogram(values)
    top = max([0.1, *(float(value.max()) for value in shares.values())]) * 1.05
    figure, axes = _grid(plt, len(ensembles), len(models), 3.0, 1.7)
    for row, ensemble in enumerate(ensembles):
        for column, model in enumerate(models):
            axis = axes[row][column]
            style_axis(axis)
            axis.axvline(0, color=AXIS, linewidth=1)
            share = shares.get((scenario, ensemble["key"], model["key"]))
            if share is not None:
                axis.bar(edges[:-1], share, width=BIN_M, align="edge", color=BLUE, edgecolor=SURFACE, linewidth=0.8)
            alone = shares.get((null_scenario, ensemble["key"], model["key"]))
            if alone is not None:
                axis.stairs(alone, edges, color=INK, linewidth=1.1, linestyle=(0, (3, 2)))
            axis.set_xlim(edges[0], edges[-1])
            axis.set_ylim(0, top)
    _label_grid(axes, models, ensembles, "seitlich am Schirm [m] (positiv: links von A)", "Anteil")
    note = "; gestrichelt: A allein" if null_scenario is not None else ""
    screen = meta["szenen"][scenario]["schirm_m"]
    return _finish(figure, path, f"{scenario}: Trefferbild am Schirm {screen:.2f} m vor A (Klassen "
                                 f"{100 * BIN_M:.0f} cm, mittlere um 0, die äußeren sammeln alles darüber hinaus{note})")


def plot_shares(path: Path, scenario: str, blocks: dict[tuple[str, str, str], Block], meta: dict[str, Any]) -> str:
    """Seite allein (Anteil rechts vorbei) und Zusammenstöße je Modell und Ensemble mit 95-%-Intervall."""
    plt = _pyplot()
    models, ensembles = _order(meta)
    reference = meta["szenen"][scenario].get("echt") or {}
    threshold_key = f"{meta['schwelle_m']:.3f}"
    figure, panels = plt.subplots(1, 2, figsize=(13, 5.0))
    figure.patch.set_facecolor(SURFACE)
    width = 0.8 / len(ensembles)
    # Beschriftung eines Balkens der Höhe null: Bei der Seite heißt „0 % rechts“ sonst entweder „immer links“
    # oder „genau getroffen, ohne Seite“.
    panels_spec = (
        (panels[0], lambda summary: summary["seite"]["rechts"], "Seite allein: Anteil rechts vorbei",
         reference.get("seite", {}).get("rechts", {}).get("anteil"),
         lambda summary: "ohne Seite" if summary["seite"]["ohne"]["anteil"] >= NO_SIDE_SHARE else "0"),
        (panels[1], lambda summary: summary["kollision"][threshold_key],
         f"Zusammenstoß (kleinster Abstand < {meta['schwelle_m']:.2f} m)",
         reference.get("ausgang", {}).get("zusammenstoss", {}).get("anteil"), lambda summary: "0"),
    )
    for axis, pick, title, data_value, zero_label in panels_spec:
        style_axis(axis)
        for slot, ensemble in enumerate(ensembles):
            for position, model in enumerate(models):
                block = blocks.get((scenario, ensemble["key"], model["key"]))
                if block is None:
                    continue
                entry = pick(block["summary"])
                x = position - 0.4 + (slot + 0.5) * width
                axis.bar(x, entry["anteil"], width=width, color=ENSEMBLE_COLORS[slot % len(ENSEMBLE_COLORS)],
                         edgecolor=SURFACE, linewidth=1, label=ensemble["kurz"])
                if entry["anteil"] < 0.005:  # ein Balken der Höhe null wäre unsichtbar
                    label = zero_label(block["summary"])
                    axis.text(x, 0.012, label, ha="center", va="bottom", fontsize=6.5, color=SECONDARY,
                              rotation=90 if len(label) > 1 else 0)
                if entry["intervall"] is not None:
                    low, high = entry["intervall"]
                    # Sind alle Wiederholungen gleich, liegt das Intervall nur durch Rundung neben dem Anteil.
                    axis.errorbar(x, entry["anteil"], yerr=[[max(entry["anteil"] - low, 0.0)],
                                                            [max(high - entry["anteil"], 0.0)]],
                                  fmt="none", ecolor=INK, elinewidth=1, capsize=2)
        axis.axhline(0.5, color=MUTED, linewidth=1, linestyle=(0, (3, 3)), label="50 %")
        if data_value is not None:
            axis.axhline(data_value, color=SECONDARY, linewidth=1.4, linestyle=(0, (6, 2, 1, 2)),
                         label="echte Begegnungen")
            title += f"; echte Begegnungen {100 * data_value:.1f} %"
        axis.set_xticks(range(len(models)), [model["label"] for model in models], fontsize=8.5, rotation=15)
        axis.set_ylim(0, 1.05)
        axis.yaxis.set_major_formatter(lambda value, _: f"{100 * value:.0f} %")
        axis.set_title(title, color=INK, fontsize=10, loc="left")
    handles, labels = panels[0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    figure.legend(unique.values(), unique.keys(), frameon=False, fontsize=8.5, labelcolor=SECONDARY,
                  loc="lower center", ncol=len(unique))
    figure.suptitle(f"{scenario}: Anteile über alle Zukünfte, Fehlerbalken 95 % per Bootstrap über Wiederholungen",
                    color=INK, fontsize=11, x=0.01, ha="left")
    figure.tight_layout(rect=(0, 0.07, 1, 1))
    figure.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(figure)
    return path.name


def _first_side(block: Block) -> np.ndarray:
    summary = block["summary"]
    shape = (summary["wiederholungen"], summary["zukuenfte_je_wiederholung"])
    return block["table"]["seite"].reshape(shape)[:, 0]


def plot_binomial(path: Path, scenario: str, blocks: dict[tuple[str, str, str], Block], meta: dict[str, Any]) -> str:
    """Rechts-Zählung bei Index 0 je Block von Wiederholungen gegen Binomial(n, 50 %) und Binomial(n, Datenwert)."""
    plt = _pyplot()
    models, ensembles = _order(meta)
    rows = [(model, ensemble, blocks[(scenario, ensemble["key"], model["key"])])
            for model in models for ensemble in ensembles
            if (scenario, ensemble["key"], model["key"]) in blocks
            and blocks[(scenario, ensemble["key"], model["key"])]["summary"]["index0"] is not None]
    size = min([BLOCK_REPETITIONS, *(row[2]["summary"]["wiederholungen"] for row in rows)])
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(10, 2.2 + 0.28 * max(len(rows), 1)), sharex=True,
                                         gridspec_kw={"height_ratios": [1.2, max(len(rows), 1) * 0.28]})
    figure.patch.set_facecolor(SURFACE)
    counts = np.arange(size + 1)
    style_axis(top)
    top.bar(counts, binom.pmf(counts, size, 0.5), width=1, color=AXIS, edgecolor=SURFACE, linewidth=0.5,
            label="Binomial, 50 %")
    data_value = (meta["szenen"][scenario].get("echt") or {}).get("seite", {}).get("rechts", {}).get("anteil")
    if data_value is not None:
        top.stairs(binom.pmf(counts, size, data_value), np.arange(size + 2) - 0.5, color=SECONDARY,
                   linewidth=1.2, linestyle=(0, (4, 2)), label=f"Binomial, echte Begegnungen ({100 * data_value:.0f} %)")
    top.set_ylabel("Wahrscheinlichkeit", color=SECONDARY, fontsize=9)
    top.legend(frameon=False, fontsize=8, labelcolor=SECONDARY, loc="upper left")
    style_axis(bottom)
    labels = []
    for row, (model, ensemble, block) in enumerate(rows):
        first = _first_side(block)
        blocks_of = [(first[start:start + size] > 0).sum() for start in range(0, len(first) - size + 1, size)]
        missing = int((first == 0).sum())
        labels.append(f"{model['label']} · {ensemble['kurz']}" + (f" ({missing} ohne Seite)" if missing else ""))
        bottom.plot(blocks_of, [row] * len(blocks_of), "o", color=BLUE, markersize=6, markeredgecolor=SURFACE,
                    markeredgewidth=1.2)
    bottom.set_yticks(range(len(rows)), labels, fontsize=8)
    bottom.set_ylim(len(rows) - 0.5, -0.5)
    bottom.set_xlim(-0.5, size + 0.5)
    bottom.set_xlabel(f"rechts vorbei bei Sampleindex 0, je {size} Wiederholungen", color=SECONDARY, fontsize=9)
    return _finish(figure, path, f"{scenario}: Zählung bei Sampleindex 0 gegen die Binomialverteilung")


def plot_spread(path: Path, scenario: str, blocks: dict[tuple[str, str, str], Block], meta: dict[str, Any]) -> str:
    """Anteil rechts je Wiederholung; gestrichelt die Verteilung bei unabhängigen Münzwürfen mit demselben Mittel."""
    plt = _pyplot()
    models, ensembles = _order(meta)
    models = [model for model in models if model["samples"] > 1]
    figure, axes = _grid(plt, len(ensembles), max(len(models), 1), 3.0, 1.7)
    for row, ensemble in enumerate(ensembles):
        for column, model in enumerate(models):
            axis = axes[row][column]
            style_axis(axis)
            block = blocks.get((scenario, ensemble["key"], model["key"]))
            if block is None or block["summary"]["wiederholungen"] < 2:
                continue
            summary = block["summary"]
            axis.set_xlim(-0.03, 1.03)
            if summary["seite"]["ohne"]["anteil"] >= NO_SIDE_SHARE:  # sonst sähe „genau getroffen“ wie „immer links“ aus
                axis.text(0.5, 0.5, "ohne Seite\n(genau getroffen)", transform=axis.transAxes, ha="center",
                          va="center", fontsize=8.5, color=SECONDARY)
                axis.set_yticks([])
                continue
            samples = summary["zukuenfte_je_wiederholung"]
            share = (block["table"]["seite"] > 0).reshape(summary["wiederholungen"], samples).mean(axis=1)
            edges = (np.arange(samples + 2) - 0.5) / samples
            counts, _ = np.histogram(share, bins=edges)
            axis.bar(edges[:-1], counts, width=1 / samples, align="edge", color=BLUE, edgecolor=SURFACE, linewidth=0.6)
            expected = len(share) * binom.pmf(np.arange(samples + 1), samples, share.mean())
            axis.stairs(expected, edges, color=INK, linewidth=1.1, linestyle=(0, (3, 2)))
            value = summary["streuungsindex"]
            axis.set_title(f"D = {value:.2f}" if value is not None else "D nicht definiert", color=SECONDARY,
                           fontsize=8.5, loc="right")
    _label_grid(axes, models, ensembles, "Anteil rechts vorbei je Wiederholung", "Wiederholungen")
    return _finish(figure, path, f"{scenario}: Streuung zwischen Wiederholungen (gestrichelt: unabhängige Münzwürfe)")


def _scenario_label(meta: dict[str, Any], scenario: str) -> str:
    return meta["szenen"][scenario].get("kurz", scenario)


def _scenario_styles(meta: dict[str, Any]) -> dict[str, tuple[str, Any]]:
    """Farbe und Linienart je Szenario: A allein schwarz gestrichelt, die übrigen in Kategorienfarben."""
    styles, slot = {}, 0
    for scenario, item in meta["szenen"].items():
        if not item["gegenueber"]:
            styles[scenario] = (INK, (0, (3, 2)))
        else:
            styles[scenario] = (ENSEMBLE_COLORS[slot % len(ENSEMBLE_COLORS)], "solid")
            slot += 1
    return styles


def _target_frame(meta: dict[str, Any], scenario: str):
    """Sollanker und Sollrichtung der Zielperson, im selben Rahmen wie ``encounter_metrics.target_frame``."""
    scene = scene_from_dict(meta["szenen"][scenario]["szene"])
    person = scene.persons[scene.target]
    return scene, np.array([person.x, person.y]), unit(np.array([person.vx, person.vy]))


def _corridor(meta: dict[str, Any], scenario: str) -> tuple[float, float]:
    """Seitliche Lage der beiden Korridorwände (quer zu y) im Rahmen der Zielperson, die entlang x läuft."""
    _, origin, heading = _target_frame(meta, scenario)
    walls = meta["kontext"]["area"]  # Korridorwände, sonst der Bereich der Daten
    values = sorted(float(lateral(heading, np.array([0.0, wall - origin[1]]))) for wall in walls[2:])
    return values[0], values[1]


def _partner_marker(meta: dict[str, Any], scenario: str) -> tuple[float, float, str] | None:
    """Wo das sichtbare Gegenüber am Anker steht (entlang, seitlich) und mit welchem Zeichen es erscheint."""
    item = meta["szenen"][scenario]
    if not item["gegenueber"]:
        return None
    scene, origin, heading = _target_frame(meta, scenario)
    partner = scene.persons[scene.partner]
    relative = np.array([partner.x, partner.y]) - origin
    return float(relative @ heading), float(lateral(heading, relative)), "s" if partner.standing else "<"


def _lateral_edges(low: float, high: float) -> np.ndarray:
    """Klassen von ``BIN_M`` um 0 zentriert, die beide Wände einschließen."""
    count = int(np.ceil(max(abs(low), abs(high)) / BIN_M))
    return (np.arange(-count, count + 2) - 0.5) * BIN_M


def _intensity(values: np.ndarray, edges: np.ndarray, total: int) -> np.ndarray:
    """Anteil aller ``total`` Zukünfte je Klasse; wer den Schirm nicht erreicht, fehlt (NaN)."""
    values = values[np.isfinite(values)]
    counts, _ = np.histogram(np.clip(values, edges[0], edges[-1]), bins=edges)
    return counts / max(total, 1)


def plot_intensity_map(path: Path, ensemble: dict[str, Any], blocks: dict[tuple[str, str, str], Block],
                       meta: dict[str, Any]) -> str | None:
    """Intensitätskarte: wo die Zukünfte von A jede Querlinie kreuzen, für alle Abstände zugleich.

    Jede Spalte ist ein Schirm im Abstand x vor dem Sollanker; die Farbe ist der Anteil aller Zukünfte,
    die ihn in dieser 10-cm-Klasse kreuzen. Wer eine Linie nicht mehr erreicht, fehlt dort.
    """
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, PowerNorm

    chosen = {key: block for key, block in blocks.items() if key[1] == ensemble["key"]}
    if not chosen:
        return None
    plt = _pyplot()
    models, scenarios = meta["modelle"], list(meta["szenen"])
    ends = np.concatenate([block["table"]["entlang_m"][:, -1] for block in chosen.values()])
    reach = float(np.ceil(np.quantile(ends, 0.995) / BIN_M) * BIN_M)
    distances = np.arange(MAP_START_M, max(reach, MAP_START_M) + BIN_M / 2, BIN_M)
    low, high = _corridor(meta, scenarios[0])
    edges = _lateral_edges(low, high)
    images = {}
    for (scenario, _, model), block in chosen.items():
        along, side = block["table"]["entlang_m"], block["table"]["seitlich_verlauf_m"]
        images[(scenario, model)] = np.stack(
            [_intensity(screen_crossing(along, side, distance), edges, len(along)) for distance in distances], axis=1)
    norm = PowerNorm(0.5, vmin=0.0, vmax=max(float(image.max()) for image in images.values()) or 1.0)
    colors = LinearSegmentedColormap.from_list("intensitaet", INTENSITY_COLORS)
    extent = (distances[0] - BIN_M / 2, distances[-1] + BIN_M / 2, edges[0], edges[-1])
    figure, axes = _grid(plt, len(scenarios), len(models), 3.0, 1.9)
    for row, scenario in enumerate(scenarios):
        marker = _partner_marker(meta, scenario)
        for column, model in enumerate(models):
            axis = axes[row][column]
            style_axis(axis)
            axis.grid(False)
            image = images.get((scenario, model["key"]))
            if image is not None:
                axis.imshow(image, origin="lower", aspect="auto", cmap=colors, norm=norm, interpolation="nearest",
                            extent=extent)
            for wall in (low, high):
                axis.axhline(wall, color=INK, linewidth=2.2)
            for distance in meta.get("schirme_m") or []:
                axis.axvline(distance, color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
            if marker is not None and extent[0] <= marker[0] <= extent[1]:
                axis.plot(marker[0], marker[1], marker=marker[2], color=ORANGE, markeredgecolor=INK, markersize=7,
                          linestyle="none")
            axis.set_xlim(extent[0], extent[1])
            axis.set_ylim(low - 0.15, high + 0.15)
    for column, model in enumerate(models):
        axes[0][column].set_title(model["label"], color=INK, fontsize=10, loc="left")
        axes[-1][column].set_xlabel("Weg vor dem Anker von A [m]", color=SECONDARY, fontsize=9)
    for row, scenario in enumerate(scenarios):
        axes[row][0].set_ylabel(f"{_scenario_label(meta, scenario)}\nseitlich [m]", color=SECONDARY, fontsize=9)
    figure.suptitle(f"Intensitätskarte, Ensemble {ensemble['kurz']}: wo A jede Querlinie kreuzt (Anteil aller "
                    "Zukünfte je 10 × 10 cm, Wurzel-Skala; gestrichelt: Schirme; orange: Gegenüber am Anker; "
                    "dicke Linien: Wände)", color=INK, fontsize=11, x=0.01, ha="left")
    figure.tight_layout(rect=(0, 0, 0.93, 1))
    bar = figure.colorbar(ScalarMappable(norm=norm, cmap=colors), cax=figure.add_axes((0.945, 0.2, 0.01, 0.6)))
    bar.ax.tick_params(labelsize=8, colors=SECONDARY)
    bar.ax.yaxis.set_major_formatter(lambda value, _: f"{100 * value:.0f} %")
    figure.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(figure)
    return path.name


def _screen_shares(blocks: dict[tuple[str, str, str], Block], ensemble: dict[str, Any],
                   edges: np.ndarray) -> dict[tuple[str, str, int], np.ndarray]:
    shares = {}
    for (scenario, key, model), block in blocks.items():
        if key != ensemble["key"]:
            continue
        crossings = block["table"]["schirme_m"]
        for column in range(crossings.shape[1]):
            shares[(scenario, model, column)] = _intensity(crossings[:, column], edges, len(crossings))
    return shares


def _screen_figure(path: Path, title: str, ylabel: str, meta: dict[str, Any],
                   curves: dict[tuple[str, str, int], np.ndarray], edges: np.ndarray, symmetric: bool) -> str:
    plt = _pyplot()
    models, screens, styles = meta["modelle"], meta["schirme_m"], _scenario_styles(meta)
    low, high = _corridor(meta, next(iter(meta["szenen"])))
    top = max([0.05, *(float(np.abs(curve).max()) for curve in curves.values())]) * 1.05
    figure, axes = _grid(plt, len(screens), len(models), 3.0, 1.7)
    for row, distance in enumerate(screens):
        for column, model in enumerate(models):
            axis = axes[row][column]
            style_axis(axis)
            axis.axvline(0, color=AXIS, linewidth=1)
            if symmetric:
                axis.axhline(0, color=AXIS, linewidth=1)
            # Farbige Linien zuerst und jede schmaler als die vorige, A allein gestrichelt obenauf: So bleibt
            # jede Linie sichtbar, auch wenn ein Modell das Gegenüber nicht beachtet und alle Kurven gleich sind.
            colored = [name for name in meta["szenen"] if styles[name][1] == "solid"]
            order = colored + [name for name in meta["szenen"] if name not in colored]
            for scenario in order:
                curve = curves.get((scenario, model["key"], row))
                if curve is not None:
                    color, style = styles[scenario]
                    width = 1.2 if scenario not in colored else 1.4 + 1.2 * (len(colored) - 1 - colored.index(scenario))
                    axis.stairs(curve, edges, baseline=None, color=color, linewidth=width, linestyle=style,
                                label=_scenario_label(meta, scenario))
            axis.set_xlim(low, high)
            axis.set_ylim(-top if symmetric else 0, top)
            axis.yaxis.set_major_formatter(lambda value, _: f"{100 * value:.0f} %")
    for column, model in enumerate(models):
        axes[0][column].set_title(model["label"], color=INK, fontsize=10, loc="left")
        axes[-1][column].set_xlabel("seitlich [m], positiv links von A", color=SECONDARY, fontsize=9)
    for row, distance in enumerate(screens):
        axes[row][0].set_ylabel(f"Schirm {distance:.2f} m\n{ylabel}", color=SECONDARY, fontsize=9)
    unique = {}
    for axis in axes.ravel():
        for handle, label in zip(*axis.get_legend_handles_labels()):
            unique.setdefault(label, handle)
    figure.legend(unique.values(), unique.keys(), frameon=False, fontsize=8.5, labelcolor=SECONDARY,
                  loc="lower center", ncol=max(len(unique), 1))
    figure.suptitle(title, color=INK, fontsize=11, x=0.01, ha="left")
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    figure.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(figure)
    return path.name


def plot_intensity_screens(path: Path, ensemble: dict[str, Any], blocks: dict[tuple[str, str, str], Block],
                           meta: dict[str, Any]) -> str | None:
    """Intensität an jedem Schirm: Anteil aller Zukünfte von A je 10-cm-Klasse, je Szenario eine Linie."""
    if not meta.get("schirme_m"):
        return None
    edges = _lateral_edges(*_corridor(meta, next(iter(meta["szenen"]))))
    shares = _screen_shares(blocks, ensemble, edges)
    if not shares:
        return None
    return _screen_figure(path, f"Intensität an den Schirmen, Ensemble {ensemble['kurz']}: Anteil aller Zukünfte "
                                "von A je 10-cm-Klasse (mittlere um 0, die äußeren sammeln alles darüber hinaus)",
                          "Anteil", meta, shares, edges, symmetric=False)


def plot_intensity_difference(path: Path, ensemble: dict[str, Any], blocks: dict[tuple[str, str, str], Block],
                              meta: dict[str, Any]) -> str | None:
    """Was das Gegenüber an der Verteilung ändert: Intensität mit Gegenüber minus Intensität allein.

    Braucht keine Paarung einzelner Zukünfte; positiv heißt, dort landet A mit Gegenüber häufiger.
    """
    if not meta.get("schirme_m"):
        return None
    edges = _lateral_edges(*_corridor(meta, next(iter(meta["szenen"]))))
    shares = _screen_shares(blocks, ensemble, edges)
    differences = {}
    for (scenario, model, column), share in shares.items():
        null = meta["szenen"][scenario]["nullmessung"]
        if null is not None and (null, model, column) in shares:
            differences[(scenario, model, column)] = share - shares[(null, model, column)]
    if not differences:
        return None
    return _screen_figure(path, f"Wirkung des Gegenübers, Ensemble {ensemble['kurz']}: Intensität mit Gegenüber "
                                "minus Intensität von A allein (positiv: dort landet A mit Gegenüber häufiger)",
                          "Differenz", meta, differences, edges, symmetric=True)


def render_all(output: Path, blocks: dict[tuple[str, str, str], Block], meta: dict[str, Any]) -> list[str]:
    """Alle Bilder der Phase; gibt die Dateinamen zurück."""
    names = []
    partners = [name for name, item in meta["szenen"].items() if item["gegenueber"]]
    for scenario, item in meta["szenen"].items():
        names.append(plot_tracks(output / f"bahnen_{scenario}.png", scenario, blocks, meta))
        names.append(plot_screen(output / f"schirm_{scenario}.png", scenario, blocks, meta, item.get("nullmessung")))
    for scenario in partners:
        names.append(plot_shares(output / f"anteile_{scenario}.png", scenario, blocks, meta))
    if partners:
        names.append(plot_binomial(output / "zaehlung_binomial.png", partners[0], blocks, meta))
        names.append(plot_spread(output / "streuung_wiederholungen.png", partners[0], blocks, meta))
    for ensemble in meta["ensembles"]:
        if ensemble["key"] not in INTENSITY_ENSEMBLES:
            continue
        for plot, stem in ((plot_intensity_map, "karte"), (plot_intensity_screens, "schirme"),
                           (plot_intensity_difference, "differenz")):
            name = plot(output / f"intensitaet_{stem}_{ensemble['key']}.png", ensemble, blocks, meta)
            if name is not None:
                names.append(name)
    return names
