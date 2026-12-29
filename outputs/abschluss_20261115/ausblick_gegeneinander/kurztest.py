"""Kurzer Test auf 25 val-Szenen (26.12.2026): Bleibt ein Modell bei sich, wenn ein anderes die Entgegenkommenden bewegt?

Festlegung vor dem Lauf: Nachträge in FESTLEGUNG.md. Kopplung und Maße kommen unverändert aus kopplung.py.

    nice -n 19 .venv/bin/python -W ignore outputs/abschluss_20261115/ausblick_gegeneinander/kurztest.py            # alle Gruppen rechnen, dann auswerten
    … kurztest.py spdiff      # nur eine Gruppe rechnen (haupt, moflow oder spdiff), dann auswerten
    … kurztest.py auswerten   # nur die Tabellen

Ausgabe: kurztest.npz, kurztest_moflow.npz und kurztest_spdiff.npz (Werte je Person) und KURZTEST.md.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import torch

import kopplung as k
from moflow_objectives.behavior import SCENE_STRIDE

# Gruppe -> Modell -> seine Gegner
GROUPS = {"haupt": {"policy": ("gru", "ego"), "gru": ("policy", "ego"), "ego": ("policy", "gru"), "ego_ohne": ("policy", "gru")},
          "moflow": {"moflow": ("policy", "gru"), "policy": ("moflow",), "gru": ("moflow",)},
          "spdiff": {"spdiff": ("policy", "gru"), "policy": ("spdiff",), "gru": ("spdiff",)}}
FILES = {"haupt": k.HERE / "kurztest.npz", "moflow": k.HERE / "kurztest_moflow.npz", "spdiff": k.HERE / "kurztest_spdiff.npz"}
ADDED = {"moflow": ("MoFlow", "MoFlow-Student mit `k = 1` (sagt 12 Schritte vorher, geht den ersten, sagt neu vorher), Welt 0, dieselben Szenen, Personen und "
                   "Schwellen. Bezug ist der eigene Eigenlauf mit `k = 1`, nicht die normale Vorhersage aus der Endtabelle."),
         "spdiff": ("SPDiff", "SPDiff mit den Einstellungen der Endtabelle, davon die erste der 20 Zukünfte mit demselben Startrauschen in allen Läufen. Dieselben "
                    "Szenen, Personen und Schwellen. Der Eigenlauf ist hier die normale Vorhersage, denn SPDiff sagt ohnehin Schritt für Schritt vorher.")}
MEASURES = ("abstand", "ende", "gegenstrom", "eigener", "wand")
NOISE_M, TIE_M, SCENES_NEEDED = 0.05, 0.01, 20  # Festlegung: Trackingrauschen, Gleichstands-Schwelle, Szenen von 25
DRAWS, SEED = 2000, 42


def compute(group: str) -> None:
    began, meets = time.perf_counter(), GROUPS[group]
    models = k.load_models(SCENE_STRIDE, extra=None if group == "haupt" else group)
    tolerance, worst, collected = k.thinning_run.CHECK_TOLERANCE_M, {}, []

    def check(kind: str, gap: float, passed: bool) -> None:
        if not passed:
            raise SystemExit(f"Gegenprobe nicht bestanden ({kind}, Szene {scene}, {k.deviation(gap)}), nichts geschrieben")
        count, largest = worst.get(kind, (0, 0.0))
        worst[kind] = (count + 1, max(largest, gap))

    use = []
    for scene in models.runner.indices:
        world = k.load_scene(models, scene)
        if 0 < world.right[world.rows].sum() < len(world.rows):  # beide Ströme unter den Ausgewerteten
            use.append(world)
    for place, world in enumerate(use):
        scene, right, rows = world.scene, torch.as_tensor(world.right), world.rows
        side, sample = world.right[rows], place in (0, len(use) // 2, len(use) - 1)
        runs = {(name, name): k.normal_rollout(world, name) for name in meets}
        for name in meets:
            found = k.compare_stored(world, name, runs[name, name])
            check(f"{k.LABEL[name]}: Eigenlauf wie {'im Closed-Loop-Lauf vom 17.11.' if name == 'moflow' else 'in der Endtabelle'}", found["abstand_m"],
                  found["abstand_m"] < tolerance and found["kontakt"] == found["wand"] == 0)
        for name in ("policy", "gru") + (group,) * (group != "haupt" and sample):
            gap = k.largest_gap(k.play(world.new[name](), world.new[name](), right), runs[name, name])
            check(f"{k.LABEL[name]}: gegen sich wie der normale Rollout", gap, gap < tolerance)
        for first, second in sorted({pair for a, others in meets.items() for b in others for pair in ((a, b), (b, a))}):
            runs[first, second] = tracks = k.play(world.new[first](), world.new[second](), right)
            for name, own in ((first, world.right), (second, ~world.right)):
                if name in ("policy", "gru") or sample:
                    gap = k.replay(world, name, tracks, own)
                    check(f"{k.LABEL[name]}: gemischte Läufe Schritt für Schritt nachgerechnet", gap, gap < tolerance)
        values = {key: k.measure(world, tracks) for key, tracks in runs.items()}
        apart = lambda one, other: np.linalg.norm(runs[one][rows] - runs[other][rows], axis=-1).mean(-1)  # noqa: E731
        part = {"szene": np.full(len(rows), scene), "person": world.ids[rows], "rechts": side}
        for name, others in meets.items():
            part |= {f"{name}|{name}|{key}": values[name, name][key] for key in MEASURES}
            for other in others:  # nach rechts zählt der Lauf (name, other), nach links der gespiegelte
                mine, theirs = (name, other), (other, name)
                part |= {f"{name}|{other}|{key}": np.where(side, values[mine][key], values[theirs][key]) for key in MEASURES}
                part[f"{name}|{other}|delta"] = np.where(side, apart(mine, (name, name)), apart(theirs, (name, name)))
                part[f"{name}|{other}|anlass"] = np.where(side, apart(theirs, (name, name)), apart(mine, (name, name)))
        collected.append(part)
        print(f"{place + 1}/{len(use)} Szene {scene}: {len(world.ids)} Personen, {time.perf_counter() - began:.0f} s", flush=True)
    np.savez_compressed(FILES[group], **{key: np.concatenate([part[key] for part in collected]) for key in collected[0]},
                        gegenproben=np.array([f"{kind}: {count}-mal geprüft, {k.deviation(gap)}" for kind, (count, gap) in worst.items()]))
    print(f"gerechnet in {time.perf_counter() - began:.0f} s")


class Summary:
    """Mittelwerte einer Gruppe über alle Personen, Änderungen gegen den Eigenlauf mit 95-%-Bereich über die Szenen."""

    def __init__(self, group: str):
        self.data, self.meets = dict(np.load(FILES[group])), GROUPS[group]
        self.scenes, self.index = np.unique(self.data["szene"], return_inverse=True)
        self.size = np.bincount(self.index)
        self.draws = np.random.default_rng(SEED).multinomial(len(self.scenes), np.full(len(self.scenes), 1 / len(self.scenes)), size=DRAWS)

    def mean(self, key: str) -> float:
        return float(self.data[key].astype(float).mean())

    def percent(self, key: str) -> str:
        return f"{k.number(100 * self.mean(key), 1)} %"

    def change(self, name: str, other: str, key: str) -> tuple[float, float, float]:
        gap = self.data[f"{name}|{other}|{key}"].astype(float) - self.data[f"{name}|{name}|{key}"].astype(float)
        drawn = self.draws @ np.bincount(self.index, weights=gap) / (self.draws @ self.size)
        return (float(gap.mean()), *(float(v) for v in np.quantile(drawn, [0.025, 0.975])))

    def tables(self) -> tuple[list[str], list[str], dict[tuple[str, str], bool]]:
        mean, percent, change = self.mean, self.percent, self.change
        signed = lambda value, digits: ("+" if value > 0 else "−" if value < 0 else "±") + k.number(abs(value), digits)  # noqa: E731
        main = ["| Modell | Entgegenkommende von | Δ_Gegner | ADE im Eigenlauf | ADE hier | Änderung ADE | Änderung FDE |", "|---|---|---|---|---|---|---|"]
        side = ["| Modell | Entgegenkommende von | Kontakt mit Gegenstrom | Änderung in Punkten | Kontakt im eigenen Strom | Wand | Gegenstrom geht anders um |",
                "|---|---|---|---|---|---|---|"]
        stable = {}
        for name, others in self.meets.items():
            for other in others:
                ade, fde, hits = (change(name, other, key) for key in ("abstand", "ende", "gegenstrom"))
                stable[name, other] = mean(f"{name}|{other}|delta") < NOISE_M and abs(ade[0]) < TIE_M
                main.append(f"| {k.LABEL[name]} | {k.LABEL[other]} | {k.number(100 * mean(f'{name}|{other}|delta'), 1)} cm | {k.number(mean(f'{name}|{name}|abstand'), 3)} m | "
                            f"{k.number(mean(f'{name}|{other}|abstand'), 3)} m | {signed(100 * ade[0], 1)} cm [{signed(100 * ade[1], 1)}; {signed(100 * ade[2], 1)}] | "
                            f"{signed(100 * fde[0], 1)} cm [{signed(100 * fde[1], 1)}; {signed(100 * fde[2], 1)}] |")
                side.append(f"| {k.LABEL[name]} | {k.LABEL[other]} | {percent(f'{name}|{name}|gegenstrom')} → {percent(f'{name}|{other}|gegenstrom')} | "
                            f"{signed(100 * hits[0], 1)} [{signed(100 * hits[1], 1)}; {signed(100 * hits[2], 1)}] | {percent(f'{name}|{name}|eigener')} → {percent(f'{name}|{other}|eigener')} | "
                            f"{percent(f'{name}|{name}|wand')} → {percent(f'{name}|{other}|wand')} | {k.number(100 * mean(f'{name}|{other}|anlass'), 1)} cm |")
        return main, side, stable

    def shift(self, name: str) -> np.ndarray:
        """Δ_Gegner je Szene, Mittel über die Gegner."""
        return np.mean([np.bincount(self.index, weights=self.data[f"{name}|{other}|delta"]) / self.size for other in self.meets[name]], axis=0)

    def verdict(self, stable: dict, name: str) -> str:
        return " und ".join(f"gegen {k.LABEL[other]} {'ja' if stable[name, other] else 'nein'}" for other in self.meets[name])


def addendum(s: Summary, ego: np.ndarray, group: str) -> tuple[list[str], list[str]]:
    """Abschnitt zu einem später dazugekommenen Modell. ``ego``: Δ_Gegner von Ego-MoFlow je Szene."""
    m, (title, note) = Summary(group), ADDED[group]
    if not (np.array_equal(m.data["person"], s.data["person"]) and np.array_equal(m.data["szene"], s.data["szene"])):
        raise ValueError(f"{title}: andere Personen als im Haupttest")
    (main, side, stable), others = m.tables(), m.meets[group]
    own = [100 * m.mean(f"{group}|{other}|delta") for other in others]
    ade = max(abs(100 * m.change(group, other, "abstand")[0]) for other in others)
    near = max(own) < 110 * NOISE_M and ade < 100 * TIE_M  # höchstens ein Zehntel über der Grenze
    word = "stabil" if all(stable[group, other] for other in others) else "knapp nicht stabil" if near else "nicht stabil"
    text = [f"## Nachtrag: {title}", "",
            f"**Kurz:** {title} geht im Mittel {k.number(own[0], 1)} cm (gegen die Policy) und {k.number(own[1], 1)} cm (gegen die Social-GRU) anders als im Eigenlauf, der ADE ändert "
            f"sich um höchstens {k.number(ade, 1)} cm. Nach der Regel von {k.number(100 * NOISE_M, 0)} cm ist es damit {word}. "
            f"Ego-MoFlow weicht in {int((ego > m.shift(group)).sum())} von {len(s.scenes)} Szenen stärker ab.", "", note, "",
            *main, "", *side, "", "Stabil nach derselben Regel:", "", *[f"- {k.LABEL[name]}: {m.verdict(stable, name)}" for name in m.meets], ""]
    return text, [f"{line} (Nachtrag {title})" for line in m.data["gegenproben"]]


def evaluate() -> None:
    s = Summary("haupt")
    (main, side, stable), percent = s.tables(), s.percent
    per_scene = {name: s.shift(name) for name in s.meets}
    more = {name: int((per_scene[name] > np.maximum(per_scene["policy"], per_scene["gru"])).sum()) for name in ("ego", "ego_ohne")}
    both = {name: 100 * np.concatenate([s.data[f"{name}|{other}|delta"] for other in others]) for name, others in s.meets.items()}
    average = {name: k.number(values.mean(), 1) for name, values in both.items()}
    text = ["# Kurzer Test: Bleibt ein Modell bei sich, wenn ein anderes die Entgegenkommenden bewegt?", "",
            f"{len(s.scenes)} val-Szenen (jede {SCENE_STRIDE}., in der beide Ströme ausgewertet werden), {len(s.index)} Personen. Jede Person zählt je Gegner einmal. "
            "Regeln und Schwellen standen vor dem Lauf fest ([FESTLEGUNG.md](FESTLEGUNG.md), Nachtrag). Erzeugt von `kurztest.py`.", "",
            "## Kurz gesagt", "",
            f"- **Bahnen:** Policy und Social-GRU bleiben fast bei ihrer Bahn: im Mittel {average['policy']} und {average['gru']} cm Unterschied zum Eigenlauf, "
            f"weniger als das Trackingrauschen. Ego-MoFlow geht {average['ego']} cm anders, in {more['ego']} von {len(s.scenes)} Szenen am stärksten. In jedem zehnten "
            f"Fall sind es bei ihm mehr als {k.number(np.quantile(both['ego'], 0.9), 0)} cm (nachträglich angesehen).",
            f"- **Ursache:** die Vorausschau, nicht das gelernte Netz. Dasselbe Netz ohne Vorausschau geht nur {average['ego_ohne']} cm anders.",
            f"- **ADE:** Hier sieht man davon nichts. Er ändert sich bei jedem Modell im Mittel um weniger als {k.number(100 * TIE_M, 0)} cm.",
            f"- **Stabil heißt nicht besser:** Gegen die Social-GRU haben {percent('policy|gru|gegenstrom')} statt {percent('policy|policy|gegenstrom')} der "
            f"Policy-Personen Kontakt mit dem Gegenstrom. Ego-MoFlow hat gegen jeden Gegner den wenigsten Kontakt "
            f"({percent('ego|policy|gegenstrom')} und {percent('ego|gru|gegenstrom')}).", "",
            "![Abstand zum Eigenlauf je Modell](bild_mittel.png)", "",
            "## Bleibt die Bahn gleich?", "", *main, "",
            "Δ_Gegner: mittlerer Abstand derselben Person zu ihrer Bahn im Eigenlauf, über 12 Schritte. ADE und FDE: Abstand zur Originalbahn, "
            "**im gemischten Lauf kein Gütemaß**. In Klammern der 95-%-Bereich über die Szenen.", "",
            "## Was passiert dabei mit Kontakt und Wand?", "", *side, "",
            "Jeweils Eigenlauf → gemischter Lauf, Anteil der Personen. Letzte Spalte: wie weit die Entgegenkommenden selbst anders gehen als im Eigenlauf. "
            "Nur darauf kann ein Modell reagieren.", "", "## Festgelegte Prüfung", "",
            f"1. Stabil (Δ_Gegner unter {k.number(100 * NOISE_M, 0)} cm und ADE ändert sich um weniger als {k.number(100 * TIE_M, 0)} cm):",
            *[f"   - {k.LABEL[name]}: {s.verdict(stable, name)}" for name in s.meets],
            f"2. Ego-MoFlow verändert sich in {more['ego']} von {len(s.scenes)} Szenen stärker als Policy und Social-GRU (festgelegt: mindestens {SCENES_NEEDED}).",
            f"3. Ohne Vorausschau wäre das in {more['ego_ohne']} von {len(s.scenes)} Szenen so.", ""]
    checks = list(s.data["gegenproben"])
    for group in ADDED:
        if FILES[group].exists():
            lines, more_checks = addendum(s, per_scene["ego"], group)
            text, checks = text + lines, checks + more_checks
    text += ["## Gegenproben (alle bestanden)", "", *[f"- {line}" for line in checks], ""]
    (k.HERE / "KURZTEST.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


if __name__ == "__main__":
    wanted = sys.argv[1:] or list(GROUPS)
    for group in wanted:
        if group != "auswerten":
            compute(group)
    evaluate()
