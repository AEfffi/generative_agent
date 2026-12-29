"""Tabellen mit MoFlow-Original und Solo-MoFlow, gesetzt mit ../kapitel4_21_22_2026-12-26/tabellen.py.

    .venv/bin/python output/overleaf/kapitel4_baselines_2026-12-26/baseline_tabellen.py val     # Probe
    .venv/bin/python output/overleaf/kapitel4_baselines_2026-12-26/baseline_tabellen.py test    # nach dem einmaligen Testlauf

Keine Zahl ist von Hand eingetragen. Werte und Vergleiche kommen aus outputs/moflow_baseline/auswertung_<split>/. FDE, minFDE,
relative Streuung und relatives Gehtempo stehen dort nicht im Bericht und werden hier mit denselben Funktionen aus den
gespeicherten Messungen gebildet. Gemeinsame Maße müssen genau mit dem Bericht übereinstimmen.
"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from model_comparison import endtabelle_report as report  # noqa: E402
from model_comparison.worldbuilder.metrics import BOOTSTRAP_DRAWS  # noqa: E402

spec = importlib.util.spec_from_file_location("tabellen", HERE.parent / "kapitel4_21_22_2026-12-26/tabellen.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
both, cell, table, HANGING, DAGGER = base.both, base.cell, base.table, base.HANGING, base.DAGGER

NAMES = {"original_teacher": "MoFlow-Original, Teacher", "original_student": "MoFlow-Original, Student", "solo_welten": "Solo-MoFlow",
         "solo_welt": "Solo-MoFlow", "solo_teacher_offen": "Solo-MoFlow, Teacher", "solo_student_offen": "Solo-MoFlow, Student"}
MEASURES = ("ade_k1", "fde_k1", "ade_k20", "fde_k20", "streuung", "streuung_ade", "es_k1", "kontakt", "wand", "tempo_rel", "tempo_direkt")


def read(split: str) -> tuple[dict, dict, dict]:
    folder = ROOT / f"outputs/moflow_baseline/auswertung_{split}"
    told = json.loads((folder / "baselines.json").read_text(encoding="utf-8"))
    assert told["vorlaeufig"] is None and told["split"] == split, "Auswertung ist nicht vollständig"
    own = report.load(folder)
    table_data = report.load(ROOT / "outputs/abschluss_20261115" / {"val": "endtabelle", "test": "endtabelle_test"}[split])
    data = {**table_data, "values": {**table_data["values"], **own["values"]}}  # „echt“ für das direkte Tempo
    summary = report.Summary(data, report.Blocks(data, 20, BOOTSTRAP_DRAWS, 42))
    masses = {key: summary.table([key], MEASURES) for key in NAMES}
    for key, entry in masses.items():
        for measure, value in told["masse"][key].items():
            assert value is None or value == entry[measure], (key, measure)
    return masses, {**base.DATA[split]["masse"], **masses}, told


def full(split: str, everything: dict) -> list[tuple[str, str]]:
    """tab:endtabelle und tab:verhalten mit den Baselines, gesetzt von tabellen.py; dessen Datei bleibt unverändert."""
    one, twenty = base.GROUPS
    keep = base.GROUPS, base.DATA[split]
    base.GROUPS = ((one[0], (one[1][0], ("solo_welt", NAMES["solo_welt"]), *one[1][1:])),
                   (twenty[0], (*((key, NAMES[key]) for key in ("original_teacher", "original_student", "solo_welten")), *twenty[1])))
    base.DATA[split] = {**keep[1], "masse": everything}
    suffix = "" if split == "test" else "_val"
    try:
        return [(f"Ersetzt tab:endtabelle{suffix}", base.accuracy(split, f"tab:endtabelle{suffix}")),
                (f"Ersetzt tab:verhalten{suffix}", base.behavior(split, f"tab:verhalten{suffix}"))]
    finally:
        base.GROUPS, base.DATA[split] = keep


def stages(split: str, everything: dict) -> str:
    """tab:ego_bausteine mit Solo-MoFlow als erster Zeile."""
    body = []
    for title, solo, worlds in (("Eine Welt ($K=1$)", "solo_welt", "k1"), ("$20$ Welten ($K=20$)", "solo_welten", "k20")):
        body += [r"\addlinespace"] if body else []
        body.append(rf"\multicolumn{{9}}{{@{{}}l}}{{{title}}} \\")
        for key, name in ((solo, "Solo-MoFlow"), (f"ego_alt_{worlds}", "1.~Nachbarn"), (f"ego_a_{worlds}", "2.~Feinabstimmung"),
                          (f"ego_voraus_{worlds}", "3.~Ego-MoFlow")):
            entry = everything[key]
            body.append(rf"\quad {name} & " + " & ".join((
                both(entry["ade_k1"], 3), both(entry["es_k1"], 3), both(entry["kontakt"], 1, mark=HANGING if "voraus" in key else ""),
                both(entry["wand"], 2))) + r" \\")
    head = [r"& \multicolumn{2}{c}{" + base.ADE + r"} & \multicolumn{2}{c}{Energy Score} & \multicolumn{2}{c}{Kontaktanteil} & "
            r"\multicolumn{2}{c@{}}{Wandanteil} \\",
            r"& \multicolumn{2}{c}{in m} & \multicolumn{2}{c}{in m} & \multicolumn{2}{c}{in \%} & \multicolumn{2}{c@{}}{in \%} \\", r"\midrule"]
    suffix = "" if split == "test" else "_val"
    caption = (rf"Von Solo-MoFlow zu Ego-MoFlow in drei Stufen auf dem {base.SET[split]}, in Klammern steht der $95$-\%-Bereich. Zuerst sieht der "
               r"Encoder auch die Nachbarn, dann kommt die Feinabstimmung nach CAT-K hinzu und zuletzt die Schrittwahl mit Vorausschau. "
               rf"$^{{\dagger}}$\,Wie in \Cref{{tab:verhalten{suffix}}}.")
    return table(caption, f"Von Solo-MoFlow zu Ego-MoFlow ({base.SET[split]})", f"tab:ego_bausteine{suffix}",
                 "@{}l" + r"r@{\hspace{3pt}}l" * 2 + r"r@{\hspace{5pt}}lr@{\hspace{3pt}}l@{}", head + body, gap="3.2pt")


LABEL = {"es_k1": base.ES, "ade_k1": base.ADE, "ade_k20": "minADE", "kontakt": "Kontaktanteil", "wand": "Wandanteil"}
TITLES = {("teacher", "original_teacher"): "MoFlow-Teacher $-$ MoFlow-Original, Teacher",
          ("student", "original_student"): "MoFlow-Student $-$ MoFlow-Original, Student",
          ("ego_voraus_k20", "solo_welten"): "Ego-MoFlow $-$ Solo-MoFlow, $20$ Welten",
          ("ego_voraus_k1", "solo_welt"): "Ego-MoFlow $-$ Solo-MoFlow, eine Welt",
          ("ego_alt_k20", "solo_welten"): "Stufe 1: Ego-MoFlow vor CAT-K $-$ Solo-MoFlow, $20$ Welten",
          ("ego_voraus_k20", "ego_a_k20"): "Stufe 3: Ego-MoFlow mit $-$ ohne Vorausschau, $20$ Welten",
          ("original_student", "solo_student_offen"): "MoFlow-Original $-$ Solo-MoFlow, Student im Open-Loop",
          ("agent", "solo_welt"): "Agenten-Policy $-$ Solo-MoFlow, eine Welt"}


def comparisons(results: dict[str, dict]) -> str:
    """Alle festgelegten Vergleiche mit den Baselines, Spalten je vorhandenem Datensatz."""
    splits = [split for split in ("test", "val") if split in results]
    found = {split: {(e["a"], e["b"], e["mass"]): e for e in results[split]["vergleiche"]} for split in splits}
    body, last = [], None
    for first, second, measure in found[splits[0]]:
        if (first, second) != last:
            body += [r"\addlinespace"] if body else []
            body.append(rf"\multicolumn{{{1 + sum(2 + len(results[s]['aufnahmen']) for s in splits)}}}{{@{{}}l}}{{\emph{{{TITLES[first, second]}}}}} \\")
            last = first, second
        digits, cells = {"wand": 2}.get(measure, 1), []
        for split in splits:
            entry = found[split][first, second, measure]
            cells += [both(entry, digits), *(cell(value, digits) for value in entry["aufnahmen"])]
        mark = DAGGER if measure == "kontakt" and "voraus" in first else ""
        body.append(rf"\enspace {LABEL[measure]}{mark} & " + " & ".join(cells) + r" \\")
    assert set(TITLES) == {key[:2] for key in found[splits[0]]}
    widths = [2 + len(results[split]["aufnahmen"]) for split in splits]
    names = {split: [base.ENTRY[key].replace(",", "{,}") for key in results[split]["aufnahmen"]] for split in splits}
    ends = [1 + sum(widths[: number + 1]) for number in range(len(splits))]
    head = ["& " + " & ".join(rf"\multicolumn{{{width}}}{{{'c@{}' if number == len(splits) - 1 else 'c'}}}{{{base.SET[split]}}}"
                              for number, (split, width) in enumerate(zip(splits, widths))) + r" \\",
            "".join(rf"\cmidrule({'l' if number == len(splits) - 1 else 'lr'}){{{end - width + 1}-{end}}}" for number, (end, width) in enumerate(zip(ends, widths))),
            "& " + " & ".join(r"\multicolumn{2}{c}{Differenz} & " + " & ".join(f"${name}$" for name in names[split]) for split in splits) + r" \\", r"\midrule"]
    columns = "@{}l" + r"@{\hspace{6pt}}".join(r"r@{\hspace{2.5pt}}l" + "r" * len(results[split]["aufnahmen"]) for split in splits) + "@{}"
    return table(r"Vergleiche mit den beiden Baselines, Aufbau und $^{\dagger}$ wie in \Cref{tab:hauptvergleiche}.", "Vergleiche mit den Baselines",
                 "tab:baseline_vergleiche", columns, head + body, gap="1.6pt", size=r"\footnotesize")


if __name__ == "__main__":
    split = sys.argv[1]
    _, everything, told = read(split)
    results = {split: told}
    if split == "test":
        results["val"] = read("val")[2]
    head = f"% Baselines auf dem {base.SET[split]}, erzeugt mit baseline_tabellen.py aus den Ergebnisdateien."
    text = "\n\n".join([head, *(f"% ---------- {title}\n{body}" for title, body in full(split, everything)),
                        f"% ---------- Ersetzt tab:ego_bausteine{'' if split == 'test' else '_val'}\n" + stages(split, everything),
                        "% ---------- Anhang, festgelegte Vergleiche\n" + comparisons(results)])
    (HERE / f"baselines_{split}.tex").write_text(text + "\n", encoding="utf-8")
    print("geschrieben:", HERE / f"baselines_{split}.tex")
