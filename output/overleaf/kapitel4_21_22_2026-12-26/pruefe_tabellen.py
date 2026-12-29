"""Rechnet jede Zahl der fertigen Tabellen unabhängig aus den gespeicherten Einzelszenen nach (26.12.2026).

    .venv/bin/python output/overleaf/kapitel4_21_22_2026-12-26/pruefe_tabellen.py

Eigener Code: liest die .tex-Dateien und die Szenendateien, benutzt weder tabellen.py noch den Berichtscode. Auch die
Blockziehungen sind hier neu geschrieben (Blöcke von 8 s je Aufnahme, 2 000 Ziehungen, Startwert 42)."""
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2] / "outputs/abschluss_20261115"
FOLDER = {"test": BASE / "endtabelle_test", "val": BASE / "endtabelle"}
AGENTS = [f"agent_s{seed}" for seed in range(42, 47)]
FILES = {  # Zeile: (Gruppe der Szenendateien, Modelle)
    "echt": ("schnell", ["echt"]), "cvm": ("schnell", ["cvm"]), "gru": ("schnell", ["gru"]), "agent": ("schnell", AGENTS),
    "student": ("schnell", ["student"]), "teacher": ("schnell", ["teacher_d1_s42", "teacher_d1_s43"]),
    "spdiff": ("spdiff", ["spdiff"]), "d2a": ("vergleich", ["teacher_d2a"]),
    "ego1": ("ego_voraus", ["egomf_w6b_a_o2s_top15"]), "ego20": ("ego_voraus_welten", ["egomf_w6b_a_o2z_top15"]),
    "a1": ("ego_medoid", ["egomf_w6b_a"]), "a20": ("ego_welten", ["egomf_w6b_a_top15"]),
    "alt1": ("ego_medoid_alt", ["egomf_student"]), "alt20": ("ego_welten", ["egomf_student_top15"])}
FIELDS = ("ade_m", "fde_m", "kontakt", "wand", "tempo_rel", "streuung_m")


def read_scenes(split: str) -> dict:
    """Alle benötigten Felder über die Szenen aneinandergehängt, dazu Aufnahme und Startbild je Personenfenster."""
    values, head = {}, {"aufnahme": [], "start": []}
    for group in sorted({group for group, _ in FILES.values()}):
        models = sorted({name for g, names in FILES.values() if g == group for name in names})
        for path in sorted((FOLDER[split] / "teile" / group).glob("szene_*.npz")):
            with np.load(path) as data:
                if "r_person" not in data.files or not len(data["r_person"]):
                    continue  # Szene ohne auswertbare Person
                if group == "schnell":
                    meta = json.loads(str(data["meta"]))
                    head["aufnahme"] += [meta["aufnahme"]] * len(data["r_person"])
                    head["start"] += [meta["start_frame"]] * len(data["r_person"])
                wall = None
                if split == "val":  # der Lauf auf val zählte bis 4,25 m, die Nachzählung bis 4,00 m liegt daneben
                    wall = np.load(FOLDER[split] / "wand_400" / group / path.name)
                    assert np.array_equal(wall["r_person"], data["r_person"])
                for name in models:
                    for field in FIELDS:
                        source = wall if field == "wand" and wall is not None else data
                        key = f"{name}|{field}"
                        if key in source.files:
                            values.setdefault((name, field), []).append(source[key].astype(np.float64))
                if wall is not None:
                    wall.close()
    joined = {key: np.concatenate(parts, axis=-1) for key, parts in values.items()}
    return {"werte": joined, "aufnahme": np.array(head["aufnahme"]), "start": np.array(head["start"])}


class Draws:
    """Zeitblöcke und Ziehungen: je Aufnahme mit Zurücklegen so viele Blöcke, wie sie enthält."""

    def __init__(self, recording: np.ndarray, start: np.ndarray):
        self.names = list(dict.fromkeys(recording))
        slots = [(self.names.index(r), (s - start[recording == r].min()) // 20) for r, s in zip(recording, start)]
        keys = sorted(set(slots))
        self.owner, self.count = np.array([keys.index(slot) for slot in slots]), len(keys)
        rng = np.random.default_rng(42)
        self.times = np.zeros((2000, self.count))
        for number in range(len(self.names)):
            mine = [place for place, key in enumerate(keys) if key[0] == number]
            drawn = rng.choice(mine, size=(2000, len(mine)))
            for block in mine:
                self.times[:, block] = (drawn == block).sum(1)

    def mean(self, value: np.ndarray, mask=slice(None)) -> tuple[float, np.ndarray]:
        owner = self.owner[mask]
        total = np.array([value[mask][owner == b].sum() for b in range(self.count)])
        size = np.bincount(owner, minlength=self.count)
        return float(value[mask].mean()), (self.times @ total) / np.maximum(self.times @ size, 1)

    def median(self, value: np.ndarray, mask=None) -> tuple[float, np.ndarray]:
        """Gewichteter Median je Ziehung über die sortierten Einzelwerte, ohne Histogramm."""
        flat, owner = value.ravel(), np.tile(self.owner, len(value))
        use = np.isfinite(flat) if mask is None else np.isfinite(flat) & np.tile(mask, len(value))
        flat, owner = flat[use], owner[use]
        order = np.argsort(flat)
        flat, owner = flat[order], owner[order]
        if mask is not None:
            return float(np.median(flat)), np.array([])
        grid = np.unique(np.quantile(np.arange(len(flat)), np.linspace(0, 1, 4001)).astype(int))  # Stützstellen
        cumulated = np.stack([np.concatenate([[0], np.cumsum(owner == b)])[grid + 1] for b in range(self.count)])
        weight = self.times @ cumulated
        half = 0.5 * (self.times @ np.bincount(owner, minlength=self.count))
        place = np.array([np.searchsorted(row, limit) for row, limit in zip(weight, half)])
        return float(np.median(flat)), flat[grid[np.minimum(place, len(grid) - 1)]]


def measures(split: str) -> dict:
    """Je Zeile und Maß: (Wert, Ziehungen, [Wert je Aufnahme])."""
    data = read_scenes(split)
    draws, raw, result = Draws(data["aufnahme"], data["start"]), data["werte"], {}
    masks = [data["aufnahme"] == name for name in draws.names]
    real = raw["echt", "tempo_rel"][0]
    size = {"personen": len(real), "geh": int(np.isfinite(real).sum()), "bloecke": draws.count, "aufnahmen": draws.names}
    for line, (_, models) in FILES.items():
        for what in ("ade", "fde", "minade", "minfde", "s", "qs", "es", "kontakt", "wand", "rho", "dir"):
            found = []
            for name in models:
                get = lambda field: raw[name, field]
                if line == "echt" and what not in ("kontakt", "wand", "rho"):
                    continue
                many = get("kontakt").shape[0] > 1
                if what in ("rho", "dir"):
                    value = get("tempo_rel") if what == "rho" else get("tempo_rel") / real[None]
                    found.append((*draws.median(value), [draws.median(value, mask)[0] for mask in masks]))
                    continue
                if what in ("minade", "minfde", "s", "qs") and not many:
                    continue
                if what == "qs":  # Verhältnis der Mittelwerte je Trainingslauf
                    found.append((get("streuung_m").mean() / get("ade_m").mean(), np.zeros(1), [0.0]))
                    continue
                value = {"ade": lambda: get("ade_m").mean(0), "fde": lambda: get("fde_m").mean(0),
                         "minade": lambda: get("ade_m").min(0), "minfde": lambda: get("fde_m").min(0),
                         "s": lambda: get("streuung_m"),
                         "es": lambda: get("ade_m").mean(0) - (0.5 * get("streuung_m") if many else 0),
                         "kontakt": lambda: 100 * get("kontakt").mean(0), "wand": lambda: 100 * get("wand").mean(0)}[what]()
                found.append((*draws.mean(value), [float(value[mask].mean()) for mask in masks]))
            if found:
                result[line, what] = (np.mean([f[0] for f in found]), np.mean([f[1] for f in found], axis=0),
                                      np.mean([f[2] for f in found], axis=0))
    return {"groesse": size, "masse": result}


def loop_measures() -> dict:
    """MoFlow im Open- und Closed-Loop aus den gespeicherten Bahnen; ADE und Tempo hier neu aus den Orten gebildet."""
    result, folder = {}, BASE / "kreis/teile"
    for model in ("teacher_d1_s42", "teacher_d1_s43", "student"):
        parts, recording, start = {}, [], []
        for path in sorted((folder / model / "haupt").glob("szene_*.npz")):
            with np.load(path) as data, np.load(folder / "bezug/bezug" / path.name) as other:
                if "r_person" not in data.files or not len(data["r_person"]):
                    continue  # Szene ohne auswertbare Person
                meta = json.loads(str(data["meta"]))
                with np.load(BASE / "wandbereich_400/bahnen/spdiff" / path.name) as stored:
                    row = [list(stored["ids"]).index(person) for person in data["r_person"]]
                    anchor = stored["tracks"][0][row, 0]
                recording += [meta["aufnahme"]] * len(row)
                start += [meta["start_frame"]] * len(row)
                width = np.float32({"bot-300-065-065": 3.0, "bot-360-120-120": 3.6}[meta["aufnahme"]])
                for way, key in (("open", "offen"), ("closed", "kreis1")):
                    tracks = data[f"{key}|bahnen"].astype(np.float32)
                    behind = (np.abs(tracks[..., 0]) <= 4) & ((tracks[..., 1] < 0) | (tracks[..., 1] > width))
                    already = (abs(anchor[:, 0]) <= 4) & ((anchor[:, 1] < 0) | (anchor[:, 1] > width))
                    hit = 100.0 * (behind.any(-1) & ~already[None]).mean(0)
                    for what, value in (("ade", data[f"{key}|ade_m"].mean(0)), ("kontakt", 100 * data[f"{key}|kontakt"].mean(0)),
                                        ("wand", hit)):
                        parts.setdefault((way, what), []).append(value.astype(np.float64))
                    parts.setdefault((way, "dir"), []).append(data[f"{key}|k_tempo_rel"].astype(np.float64)
                                                              / other["echt|k_tempo_rel"].astype(np.float64))
        draws = Draws(np.array(recording), np.array(start))
        for (way, what), value in parts.items():
            value = np.concatenate(value, axis=-1)
            result[model, way, what] = draws.median(value) if what == "dir" else draws.mean(value)
        result[model, "personen"] = len(recording)
    return result


# Tabellen lesen und vergleichen -----------------------------------------------------------------------------------

def tables(name: str) -> dict[str, list[list[str]]]:
    """Je Tabelle (Label) die Datenzeilen; eine Zeile ist die Liste ihrer Zellen."""
    text, found = (HERE / f"{name}_zum_kopieren.txt").read_text(encoding="utf-8"), {}
    for body in re.findall(r"\\begin\{table\}.*?\\end\{table\}", text, re.S):
        label = re.search(r"\\label\{(.*?)\}", body).group(1)
        inside = body.split(r"\midrule", 1)[1].split(r"\bottomrule")[0]
        found[label] = [[cell.strip() for cell in re.split(r"(?<!\\)&", line)] for line in inside.replace(r"\addlinespace", "").split(r"\\") if "&" in line]
        found[label + "/text"] = body
    return found


def numbers(cells: list[str]) -> list[str]:
    """Alle Zahlen der Zellen als Text mit Punkt; Einheitenspalten und Dolche fallen weg."""
    text = " ".join(cells)
    text = re.sub(r"\\multicolumn\{2\}\{c\}|\\rlap\{\$\^\{\\dagger\}\$\}|\\footnotesize", " ", text)
    return [part.replace("{,}", ".") for part in re.findall(r"[+-]?\d+(?:\{,\}\d+)?", text)]


NAME = {"cvm": "konstante Geschwindigkeit", "gru": "Social-GRU", "agent": "Agenten-Policy", "ego1": "Ego-MoFlow", "ego20": "Ego-MoFlow",
        "spdiff": "SPDiff", "teacher": "MoFlow-Teacher", "d2a": "MoFlow-Teacher D2a", "student": "MoFlow-Student"}
KIND = {"es": "Energy Score", "ade": r"$\overline{\mathrm{ADE}}$", "s": "$S$", "kontakt": "Kontaktanteil", "wand": "Wandanteil",
        "dir": r"$\tilde\rho^{\,\mathrm{dir}}$"}


def label_fits(shown: str, line: str, what: str | None = None) -> bool:
    """Steht vorn in der Zeile das richtige Modell (mit richtigem K) oder, in den Vergleichen, das richtige Maß?"""
    text = re.sub(r"\\(enspace|quad)|\$\^\{\\dagger\}\$", "", shown).strip()
    worlds = re.search(r"\(\$K=(\d+)\$\)", text)
    if worlds and line not in ("ego1", "ego20", "a1", "a20"):
        return False
    if worlds and int(worlds.group(1)) != (20 if line.endswith("20") else 1):
        return False
    text = re.sub(r"\s*\(\$K=\d+\$\)", "", text)
    return text == NAME.get(line) or (what is not None and text == KIND[what])


class Check:
    def __init__(self):
        self.count, self.wrong, self.edge = 0, [], 0

    def row(self, where: str, shown: list[str], expected: list[tuple[float, int]], loose: set[int] = frozenset()):
        """``expected``: (nachgerechneter Wert, Nachkommastellen); ``loose``: Stellen mit Median-Bereich, eine Einheit Spielraum."""
        if len(shown) != len(expected):
            self.wrong.append(f"{where}: {len(shown)} Zahlen in der Tabelle, {len(expected)} erwartet: {shown}")
            return
        for place, (text, (value, digits)) in enumerate(zip(shown, expected)):
            self.count += 1
            unit = 10.0 ** -digits
            gap = abs(float(text) - value)
            shape = len(text.split(".")[1]) if "." in text else 0
            if gap > unit * (0.5 + 1e-6) + (unit if place in loose else 0) or shape != digits:
                self.wrong.append(f"{where}, Zahl {place + 1}: Tabelle {text}, nachgerechnet {value:.5f}")
            elif place in loose and gap > unit * (0.5 + 1e-6):
                self.edge += 1


def limits(draws: np.ndarray) -> list[float]:
    return np.quantile(draws, [0.025, 0.975]).tolist()


def main() -> None:
    with ProcessPoolExecutor(3) as pool:
        jobs = {split: pool.submit(measures, split) for split in FOLDER}
        ring = pool.submit(loop_measures)
        data, ring = {split: job.result() for split, job in jobs.items()}, ring.result()
    main_text, appendix, check = tables("tabellen_haupttext"), tables("tabellen_anhang"), Check()

    for split, source, suffix in (("test", main_text, ""), ("val", appendix, "_val")):
        size, m = data[split]["groesse"], data[split]["masse"]
        value = lambda line, what: m[line, what][0]
        # 4.2.1
        lines = ["cvm", "gru", "agent", "ego1", "spdiff", "teacher", "d2a", "student", "ego20"]
        rows = source[f"tab:endtabelle{suffix}"]
        assert len(rows) == len(lines)
        for line, cells in zip(lines, rows):
            assert label_fits(cells[0], line), (cells[0], line)
            many = (line, "s") in m
            single = [(value(line, "ade"), 3), (value(line, "fde"), 3)]
            if many:
                single += [(value(line, "minade"), 3), (value(line, "minfde"), 3), (value(line, "s"), 3), (value(line, "qs"), 2)]
            check.row(f"{split} 4.2.1 {cells[0]}", numbers(cells[1:]), single + [(value(line, "es"), 3), *((v, 3) for v in limits(m[line, "es"][1]))])
        # 4.2.2
        rows = source[f"tab:verhalten{suffix}"]
        first = rows.pop(0)
        check.row(f"{split} 4.2.2 beobachtet", numbers(first[1:]), [(value("echt", "kontakt"), 1), *((v, 1) for v in limits(m["echt", "kontakt"][1])),
                                                                   (value("echt", "wand"), 0), (value("echt", "rho"), 2), (1.0, 0)])
        assert len(rows) == len(lines)
        for line, cells in zip(lines, rows):
            assert label_fits(cells[0], line), (cells[0], line)
            check.row(f"{split} 4.2.2 {cells[0]}", numbers(cells[1:]), [
                (value(line, "kontakt"), 1), *((v, 1) for v in limits(m[line, "kontakt"][1])),
                (value(line, "wand"), 2), *((v, 2) for v in limits(m[line, "wand"][1])),
                (value(line, "rho"), 2), (value(line, "dir"), 2), *((v, 2) for v in limits(m[line, "dir"][1]))], loose={8, 9})
        text = source[f"tab:verhalten{suffix}/text"]
        shown = [int(part.replace(r"\,", "")) for part in re.findall(r"\$(\d+\\,\d+)\$", text)]
        assert shown == [size["personen"], size["geh"]], (shown, size)
        check.count += 2
        # Bausteine
        rows = source[f"tab:ego_bausteine{suffix}"]
        for line, cells in zip(["alt1", "a1", "ego1", "alt20", "a20", "ego20"], rows, strict=True):
            steps = [cells[0].replace(r"\quad", "").strip(), cells[1]]
            assert steps == {"alt": ["ohne", "ohne"], "a": ["mit", "ohne"], "ego": ["mit", "mit"]}[line.rstrip("0123456789")], (steps, line)
            expected = []
            for what, digits in (("ade", 3), ("es", 3), ("kontakt", 1), ("wand", 2)):
                expected += [(value(line, what), digits), *((v, digits) for v in limits(m[line, what][1]))]
            check.row(f"{split} Bausteine {cells[:2]}", numbers(cells[2:]), expected)

    # Closed-Loop
    rows = iter(main_text["tab:closed_loop"])
    for what, digits in (("ade", 3), ("kontakt", 1), ("wand", 2), ("dir", 2)):
        values, gaps, loose = [], [], set()
        for model in ("teacher_d1_s42", "teacher_d1_s43", "student"):
            one, two = ring[model, "open", what], ring[model, "closed", what]
            values += [(one[0], digits), (two[0], digits)]
            gaps += [(two[0] - one[0], digits), *((v, digits) for v in limits(two[1] - one[1]))]
        if what == "dir":
            loose = {1, 2, 4, 5, 7, 8}
        check.row(f"Closed-Loop {what}", numbers(next(rows)[1:]), values)
        check.row(f"Closed-Loop {what}, Differenz", numbers(next(rows)[1:]), gaps, loose)
    assert ring["student", "personen"] == int(re.search(r"\$(\d)\\,(\d+)\$", main_text["tab:closed_loop/text"]).expand(r"\1\2"))

    # Vergleiche: A, B, Maß in der Reihenfolge der Festlegung
    pairs = [(a, "spdiff", "es") for a in ("gru", "agent", "teacher", "student", "ego20", "ego1")]
    pairs += [(a, "gru", "ade") for a in ("agent", "ego1")] + [(a, "agent", "kontakt") for a in ("gru", "spdiff", "teacher", "student")]
    pairs += [(a, "agent", "wand") for a in ("gru", "spdiff", "teacher", "student", "ego20", "ego1")]
    pairs += [("a20", "alt20", w) for w in ("es", "ade", "kontakt", "wand")] + [("a1", "alt1", w) for w in ("ade", "kontakt", "wand")]
    pairs += [("ego20", "a20", w) for w in ("es", "ade", "s", "kontakt", "wand", "dir")] + [("ego1", "a1", w) for w in ("ade", "kontakt", "wand", "dir")]
    more = [("teacher", "gru", "es"), ("ego20", "gru", "es"), ("spdiff", "teacher", "kontakt"), ("spdiff", "teacher", "wand")]
    more += [("student", "teacher", w) for w in ("es", "ade", "s", "kontakt", "wand")] + [("teacher", "d2a", w) for w in ("es", "ade", "kontakt", "wand")]
    more += [("ego20", "ego1", "wand"), ("ego20", "agent", "kontakt"), ("ego1", "agent", "kontakt"), ("agent", "echt", "kontakt"), ("ego1", "echt", "kontakt")]
    more += [("cvm", "spdiff", "es"), ("cvm", "gru", "ade"), ("cvm", "agent", "kontakt"), ("cvm", "agent", "wand")]
    for label, chosen in (("tab:hauptvergleiche", pairs), ("tab:ergaenzende_vergleiche", more)):
        for (a, b, what), cells in zip(chosen, appendix[label], strict=True):
            assert label_fits(cells[0], a, what), (cells[0], a, what)
            digits, factor = (2, 1.0) if what in ("wand", "dir") else (1, 1.0 if what == "kontakt" else 100.0)
            expected, loose = [], set()
            for split in ("test", "val"):
                one, two = data[split]["masse"][a, what], data[split]["masse"][b, what]
                if what == "dir":
                    loose |= {len(expected) + 1, len(expected) + 2}
                expected += [(factor * (one[0] - two[0]), digits), *((v, digits) for v in limits(factor * (one[1] - two[1]))),
                             *((factor * (x - y), digits) for x, y in zip(one[2], two[2]))]
            check.row(f"{label} {a} − {b} {what}", numbers(cells[1:]), expected, loose)

    for split in data:
        print(split, data[split]["groesse"])
    print(f"{check.count} Zahlen aus den Einzelszenen nachgerechnet, {len(check.wrong)} Abweichungen"
          + (f" ({check.edge} Grenzen von Medianbereichen um eine letzte Stelle anders, Median hier ohne Histogramm)" if check.edge else ""))
    print("\n".join(check.wrong[:40]))
    sys.exit(bool(check.wrong))


if __name__ == "__main__":
    main()
