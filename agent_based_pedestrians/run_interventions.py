"""Gerichtete Nachbareingriffe an trainierten Ego-Policies: Tabellen und Bilder, reproduzierbar.

    .venv/bin/python -m agent_based_pedestrians.run_interventions \\
        --runs ego_all=outputs/agent_based_pedestrians/pilot/ego_all joint=outputs/agent_based_pedestrians/pilot/joint \\
        --output-dir outputs/agent_based_pedestrians/pilot/eingriffe

**Fälle** (nur aus echten Daten, bevor ein Modell gerechnet wird): jede ``--stride``-te Szene des
Validierungssplits; darin die Gegenbegegnung, deren Zeit bis zum Treffen am nächsten an 2 s liegt
(``moflow_objectives.behavior.choose_alone``). Empfänger ist Person A dieses Paars, B ihr Gegenüber.

**Eingriffe**, jeweils einmal im ersten Schritt (Schritt 0), danach läuft die Szene frei weiter:

``gegenueber``   nur die Nachricht von B an A abschalten
``naechster``    nur die Nachricht der nächsten Person abschalten (kann B sein)
``fernster``     nur die Nachricht der am weitesten entfernten Person abschalten (Kontrolle)
``naechste_3``   die drei nächsten Personen gemeinsam abschalten
``alle``         alle eingehenden Nachrichten gemeinsam abschalten

Der Nenner der Gewichtung bleibt im Eingriffsschritt stehen (``intervention.edge_effect``); die übrigen
Beiträge werden nicht neu normiert. Gemessen wird in Zentimetern: der direkte Unterschied im ersten
Schritt (Betrag und seitlicher Anteil, positiv = links in Laufrichtung von A) und der Unterschied der
Position von A nach 4,8 s. Daneben stehen das Paargewicht und der normierte Koeffizient des Modells.
Das sind Abhängigkeiten des Modells, keine Aussagen über echte Menschen; ein großes Gewicht ist noch
kein großer Bewegungseffekt.

Ergebnis: ``effects.jsonl`` (ein Eintrag je Fall, Modell und Eingriff), ``summary.json``,
``ERGEBNIS.md`` und Bilder für den ersten Fall je Modell.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .intervention import edge_effect
from .run_evaluate import OPPOSING, load_sources
from .run_train import ROOT, RealSource
from .scenes import load_real_data, load_split

INTERVENTIONS = ("gegenueber", "naechster", "fernster", "naechste_3", "alle")
LABELS = {"gegenueber": "Gegenüber der Begegnung", "naechster": "nächste Person", "fernster": "fernste Person",
          "naechste_3": "drei nächste zusammen", "alle": "alle Nachbarn zusammen"}
SINGLE = ("gegenueber", "naechster", "fernster")
PICTURE_SENDERS = 8  # von Hand gesetzt: so viele Sender zeigt die Zeitkarte


def select_cases(data, split: str, stride: int, limit: int | None) -> tuple[list[dict], object]:
    """Je ausgewählter Szene eine Gegenbegegnung: Empfänger A, Gegenüber B, Rahmen von A (nur echte Daten)."""
    from moflow_objectives import behavior

    dataset = load_split(data, split)
    indices = list(range(0, len(dataset), stride))
    layout = behavior.build_layout(dataset, indices, data.settings.dt, data.settings.future_frames, data.contact_m,
                                   encounter_kind=OPPOSING)
    cases = []
    for number, scene in enumerate(layout.alone["szene"].tolist()):
        offset = int(layout.offsets[scene])
        person = int(layout.alone["a"][number])
        cases.append({"dataset_index": layout.scenes[scene]["index"], "aufnahme": layout.scenes[scene]["aufnahme"],
                      "empfaenger": int(layout.rows[scene][person - offset]), "gegenueber": int(layout.alone["b_zeile"][number]),
                      "ttc_s": float(layout.pair["ttc_s"][layout.alone["paar"][number]]),
                      "links": layout.person["links"][person].tolist(), "vorwaerts": layout.person["vorwaerts"][person].tolist()})
    return cases[:limit], layout


def sender_sets(obs, receiver: int, partner: int) -> dict[str, list[int]]:
    anchor = obs.history[0, :, -1]
    distance = (anchor - anchor[receiver]).norm(dim=-1)
    others = [index for index in torch.nonzero(obs.agents[0]).flatten().tolist() if index != receiver]
    ranked = sorted(others, key=lambda index: float(distance[index]))
    return {"gegenueber": [partner], "naechster": ranked[:1], "fernster": ranked[-1:], "naechste_3": ranked[:3], "alle": ranked}


def measure_case(model, obs, case: dict, horizon: int) -> list[dict]:
    receiver = case["empfaenger"]
    left, forward = torch.tensor(case["links"], dtype=obs.history.dtype), torch.tensor(case["vorwaerts"], dtype=obs.history.dtype)
    decision = model(obs)
    anchor = obs.history[0, :, -1]
    rows = []
    for name, senders in sender_sets(obs, receiver, case["gegenueber"]).items():
        if not senders:
            continue
        effect = edge_effect(model, obs, receiver, senders, step=0, horizon=horizon)
        direct, delta = effect["direct_vector_m"], effect["trajectory_delta_m"]
        rows.append({"eingriff": name, "sender": senders if len(senders) <= 3 else len(senders),
                     "abstand_m": float((anchor[senders] - anchor[receiver]).norm(dim=-1).min()),
                     "gewicht": float(decision.weights[0, receiver, senders].sum()),
                     "koeffizient": float(decision.coefficients[0, receiver, senders].sum()),
                     "direkt_cm": 100 * float(direct.norm()), "direkt_seitlich_cm": 100 * float((direct * left).sum()),
                     "direkt_laengs_cm": 100 * float((direct * forward).sum()),
                     "ende_cm": 100 * float(delta[-1].norm()),
                     "verlauf_cm": [100 * float(value) for value in delta.norm(dim=-1)]})
    return rows


def scene_picture(path: Path, model, obs, case: dict, name: str, horizon: int) -> None:
    """Links der direkte Effekt jeder einzelnen Person auf A in cm, Mitte der Koeffizient, rechts die Zeitkarte."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    receiver = case["empfaenger"]
    anchor = obs.history[0, :, -1]
    senders = [index for index in torch.nonzero(obs.agents[0]).flatten().tolist() if index != receiver]
    decision = model(obs)
    direct = np.array([100 * float(edge_effect(model, obs, receiver, [sender], step=0, horizon=1)["direct_vector_m"].norm())
                       for sender in senders])
    coefficient = decision.coefficients[0, receiver, senders].numpy()
    top = [senders[index] for index in np.argsort(-direct)[:PICTURE_SENDERS]]
    course = np.array([[100 * float(value) for value in
                        edge_effect(model, obs, receiver, [sender], step=0, horizon=horizon)["trajectory_delta_m"].norm(dim=-1)]
                       for sender in top])
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.2), gridspec_kw={"width_ratios": [1.3, 1.3, 1]})
    for axis, values, title, unit in ((axes[0], direct, "gemessener direkter Effekt auf A im ersten Schritt", "cm"),
                                      (axes[1], coefficient, "normierter Koeffizient des Modells (kein Bewegungsmaß)", "")):
        for wall in range(2):
            if bool(obs.walls.valid[0, wall]):
                axis.plot(obs.walls.segments[0, wall, :, 0], obs.walls.segments[0, wall, :, 1], color="black", linewidth=2)
        points = axis.scatter(anchor[senders, 0], anchor[senders, 1], c=values, cmap="viridis", s=45, vmin=0.0,
                              vmax=max(float(values.max()), 1e-9))
        figure.colorbar(points, ax=axis, label=unit, fraction=0.03)
        axis.plot(anchor[receiver, 0], anchor[receiver, 1], "*", color="#eb6834", markersize=16, label="A (Empfänger)")
        axis.plot(anchor[case["gegenueber"], 0], anchor[case["gegenueber"], 1], "o", mfc="none", mec="#eb6834", markersize=13,
                  label="B (Gegenüber)")
        axis.annotate("", xy=(anchor[receiver] + 0.8 * torch.tensor(case["vorwaerts"])).tolist(), xytext=anchor[receiver].tolist(),
                      arrowprops={"arrowstyle": "->", "color": "#eb6834"})
        axis.set_aspect("equal")
        axis.set_title(title, fontsize=9)
        axis.set_xlabel("x [m]")
        axis.set_ylabel("y [m]")
        axis.legend(fontsize=7, loc="upper right")
    image = axes[2].imshow(course, aspect="auto", cmap="magma", origin="upper")
    figure.colorbar(image, ax=axes[2], label="cm")
    axes[2].set_yticks(range(len(top)))
    axes[2].set_yticklabels([f"Person {sender}{' (B)' if sender == case['gegenueber'] else ''}" for sender in top], fontsize=7)
    axes[2].set_xticks(range(0, horizon, 2))
    axes[2].set_xticklabels([f"{0.4 * (step + 1):.1f}" for step in range(0, horizon, 2)])
    axes[2].set_xlabel("Zeit nach dem Eingriff [s]")
    axes[2].set_title("Abstand der Bahn von A mit und ohne Nachricht\n(eigene Skala; Eingriff nur im ersten Schritt)", fontsize=9)
    figure.suptitle(f"{name}: Szene {case['dataset_index']} ({case['aufnahme']}), {len(senders) + 1} Personen", fontsize=10)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def summarize(rows: list[dict], models: list[str]) -> dict:
    from scipy.stats import spearmanr

    summary = {}
    for model in models:
        own = [row for row in rows if row["modell"] == model]
        entry = {}
        for name in INTERVENTIONS:
            part = [row for row in own if row["eingriff"] == name]
            if part:
                entry[name] = {"faelle": len(part), **{f"{key}_{label}": float(function([row[key] for row in part]))
                                                       for key in ("direkt_cm", "ende_cm", "koeffizient", "abstand_m")
                                                       for label, function in (("median", np.median),
                                                                               ("q90", lambda values: np.quantile(values, 0.9)))}}
        single = [row for row in own if row["eingriff"] in SINGLE]
        if len(single) >= 3 and len({row["koeffizient"] for row in single}) > 1 and len({row["direkt_cm"] for row in single}) > 1:
            entry["rangkorrelation_koeffizient_effekt"] = float(spearmanr([row["koeffizient"] for row in single],
                                                                          [row["direkt_cm"] for row in single]).statistic)
        summary[model] = entry
    return summary


def write_report(path: Path, summary: dict, meta: dict) -> None:
    lines = ["# Ego-Policy: gerichtete Nachbareingriffe", "",
             f"Split `{meta['split']}`, jede {meta['stride']}. Szene, {meta['faelle']} Fälle (je Szene die Gegenbegegnung mit der Zeit"
             " bis zum Treffen am nächsten an 2 s). Der Eingriff schaltet Nachrichten nur im ersten Schritt ab; danach läuft"
             " die Szene frei weiter. Alle Angaben sind Abhängigkeiten des Modells, keine Aussagen über echte Menschen.", ""]
    for model, entry in summary.items():
        lines += [f"## {model}", "", "| Eingriff | Fälle | Abstand [m] | Koeffizient | direkter Effekt [cm], Median | 90 %"
                  " | nach 4,8 s [cm], Median | 90 % |", "|---|---|---|---|---|---|---|---|"]
        for name in INTERVENTIONS:
            if name not in entry:
                continue
            row = entry[name]
            lines.append(f"| {LABELS[name]} | {row['faelle']} | {row['abstand_m_median']:.2f} | {row['koeffizient_median']:.3f}"
                         f" | {row['direkt_cm_median']:.2f} | {row['direkt_cm_q90']:.2f} | {row['ende_cm_median']:.1f}"
                         f" | {row['ende_cm_q90']:.1f} |".replace(".", ","))
        if "rangkorrelation_koeffizient_effekt" in entry:
            lines += ["", f"Rangkorrelation zwischen Koeffizient und direktem Effekt über die Einzeleingriffe:"
                      f" {entry['rangkorrelation_koeffizient_effekt']:.2f}".replace(".", ",")]
        lines += ["", f"![Fall 1]({meta['bilder'].get(model, '')})", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs", nargs="+", required=True, help="NAME=Laufordner, mehrere möglich")
    parser.add_argument("--checkpoint", default="best", choices=("best", "last"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", default="val", choices=("train", "val"))
    parser.add_argument("--stride", type=int, default=12, help="jede so vielte Szene (12 = Zukünfte überlappen nicht)")
    parser.add_argument("--max-cases", type=int)
    parser.add_argument("--num-threads", type=int, default=4)
    return parser.parse_args(argv)


@torch.no_grad()
def main(argv=None) -> None:
    args = parse_args(argv)
    torch.set_num_threads(args.num_threads)
    output = Path(args.output_dir) if Path(args.output_dir).is_absolute() else ROOT / args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    data = load_real_data()
    horizon = data.settings.future_frames
    sources = [source for source in load_sources(args.runs, args.checkpoint) if source.model is not None]
    cases, _ = select_cases(data, args.split, args.stride, args.max_cases)
    (output / "faelle.json").write_text(json.dumps(cases, indent=2), encoding="utf-8")
    real = RealSource(data)
    rows, pictures = [], {}
    batches = real.batches(args.split, 1, indices=[case["dataset_index"] for case in cases])
    for number, (case, (obs, _, meta)) in enumerate(zip(cases, batches)):
        assert meta.dataset_index[0] == case["dataset_index"]
        for source in sources:
            for row in measure_case(source.model, obs, case, horizon):
                rows.append({"fall": number, "dataset_index": case["dataset_index"], "empfaenger": case["empfaenger"],
                             "modell": source.name, "schritt": 0, **row})
            if number == 0:
                pictures[source.name] = f"fall_1_{source.name}.png"
                scene_picture(output / pictures[source.name], source.model, obs, case, source.name, horizon)
    with open(output / "effects.jsonl", "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    summary = summarize(rows, [source.name for source in sources])
    meta = {"split": args.split, "stride": args.stride, "faelle": len(cases), "bilder": pictures,
            "checkpoints": {source.name: source.info for source in sources}}
    (output / "summary.json").write_text(json.dumps({"meta": meta, "modelle": summary}, indent=2, ensure_ascii=False),
                                         encoding="utf-8")
    write_report(output / "ERGEBNIS.md", summary, meta)
    print(f"Geschrieben: {output / 'ERGEBNIS.md'} ({len(cases)} Fälle, {len(rows)} Eingriffe)")


if __name__ == "__main__":
    main()
