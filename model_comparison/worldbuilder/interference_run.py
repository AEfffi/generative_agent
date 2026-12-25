"""Doppelspalt-Test auf der Kommandozeile: viele Wiederholungen, Ergebnis als JSON, Bericht und Bild.

    .venv/bin/python -m model_comparison.worldbuilder.interference_run \\
        --moflow-teacher-checkpoint 'test_outputs/.../cor_fm_bi2009/*/models/checkpoint_best.pt' \\
        --moflow-teacher-extra 'V3=outputs/moflow_objectives/bi2009_20261103/teacher_V3/*/models/checkpoint_best_avg.pt' \\
        --repetitions 100 --output-dir outputs/model_comparison/doppelspalt_wand

Rechnet dieselbe Auswertung wie die Schaltfläche im Weltbaukasten (``interference.run_interference``),
nur mit mehr Wiederholungen. Ein vorhandener Ausgabeordner wird nie überschrieben.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .interference import ALPHA, MIN_GAP_SHARE, PERMUTATIONS, run_interference
from .server import build_parser, load_suite
from .texts import de, percent

ROOT = Path(__file__).resolve().parents[2]


def p_text(value: float | None) -> str:
    return "p –" if value is None else ("p < 0,001" if value < 0.001 else f"p = {de(value, 3)}")


def write_report(result: dict[str, Any], path: Path) -> None:
    settings, scene = result["einstellungen"], result["szene"]
    lines = [
        "# Doppelspalt-Test: Wand mit Lücken",
        "",
        f"Erstellt {datetime.now(timezone.utc).isoformat(timespec='seconds')}. Szene: A geht auf eine Wand aus stehenden "
        f"Personen bei x = {de(scene['x_wand'])} m zu; Lücken bei ±{de(scene['luecken_m'][0])} m (Breite "
        f"{de(scene['luecke_breite_m'])} m), Schirm {de(scene['schirm_m'])} m vor A. {settings['wiederholungen']} "
        f"Wiederholungen je Bedingung (beide Lücken, nur links, nur rechts), Eingangsrauschen "
        f"σ = {de(settings['eingangsrauschen_m'], 3)} m, Seed {settings['seed']}.",
        "",
        "**Frage:** Ist das Trefferbild hinter zwei offenen Lücken die Mischung der Bilder mit je einer offenen Lücke?",
        "Verglichen wird für jede Lücke das Muster der Zukünfte, die durch sie gehen, mit zwei offenen Lücken und mit "
        f"nur dieser einen. D ist der Totalvariationsabstand (0 gleich, 1 ohne Überlappung); p kommt aus einem "
        f"Permutationstest über Wiederholungen ({settings['permutationen']} Vertauschungen). Ein Unterschied "
        f"(p < {de(ALPHA)}) heißt nur „nicht additiv“. Wellen wären ein zusätzlicher Schluss.",
        "",
        f"**Voraussetzung:** Mindestens {percent(MIN_GAP_SHARE)} der Zukünfte, die die Wand erreichen, müssen durch "
        "eine Lücke gehen. Sonst behandelt das Modell die Wand nicht als Wand, und es gibt keinen Doppelspalt.",
        "",
        "| Modell | durch eine Lücke | links | rechts | durch Pfosten | Wand nicht erreicht | D links (p) | D rechts (p) | Urteil |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for model in result["modelle"]:
        ways, test = model["wege"], model["test"]

        def cell(name: str) -> str:
            entry = test[name]
            return "–" if entry["D"] is None else f"{de(entry['D'])} ({p_text(entry['p'])})"

        lines.append(f"| {model['label']} | {percent(model['durchgang'])} | {percent(ways['links'])} | "
                     f"{percent(ways['rechts'])} | {percent(ways['pfosten'])} | {percent(ways['nicht_erreicht'])} | "
                     f"{cell('links')} | {cell('rechts')} | {model['urteil']['status']} |")
    lines += ["", "## Urteile", ""]
    lines += [f"- **{model['label']}**: {model['urteil']['text']}" for model in result["modelle"]]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_figure(result: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    models, bins = result["modelle"], np.asarray(result["bins"])
    columns = min(3, len(models))
    rows = -(-len(models) // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(4.6 * columns, 3.0 * rows), squeeze=False, sharex=True)
    for axis, model in zip(axes.ravel(), models, strict=False):
        pattern = model["muster"]
        axis.bar(bins, pattern["beide"], width=result["bin_m"] * 0.92, color="#2a78d6", alpha=0.55,
                 label="beide Lücken offen")
        axis.plot(bins, pattern["mischung"], color="#eb6834", lw=1.8, label="Mischung der Einzelmuster")
        axis.plot(bins, pattern["links"], color="#52514e", lw=0.9, ls=":", label="nur links offen")
        axis.plot(bins, pattern["rechts"], color="#52514e", lw=0.9, ls="--", label="nur rechts offen")
        for gap in result["szene"]["luecken_m"]:
            axis.axvline(gap, color="#898781", lw=0.8)
        total = model["test"]["gesamt"]
        axis.set_title(f"{model['label']}\ndurch eine Lücke {percent(model['durchgang'])} · {model['urteil']['status']}"
                       + ("" if total["p"] is None else f" · {p_text(total['p'])}"), fontsize=9)
        axis.set_xlim(3, -3)  # wie in der Oberfläche: links von A (positive Lage) liegt links im Bild
    for axis in axes.ravel()[len(models):]:
        axis.axis("off")
    axes[0, 0].legend(fontsize=7, loc="upper left")
    figure.supxlabel("seitliche Lage am Schirm [m], links von A = links im Bild; graue Linien: Lückenmitten", fontsize=9)
    figure.supylabel("Anteil je Klasse", fontsize=9)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> None:
    parser = build_parser(prog="python -m model_comparison.worldbuilder.interference_run", server=False,
                          description="Doppelspalt-Test an der Wand mit Lücken, mit vielen Wiederholungen.")
    parser.add_argument("--models", nargs="+", help="Schlüssel der Modelle (Standard: alle geladenen außer konstanter Geschwindigkeit)")
    parser.add_argument("--repetitions", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise-sigma", type=float, help="Eingangsrauschen in m (Standard: wie in den Trainingsdaten)")
    parser.add_argument("--permutations", type=int, default=PERMUTATIONS)
    parser.add_argument("--gap-width", type=float, help="Lückenbreite in m (Standard: Vorlage)")
    parser.add_argument("--gap-separation", type=float, help="Abstand der Lückenmitten in m (Standard: Vorlage)")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    if args.repetitions < 5 or args.permutations < 1:
        parser.error("Mindestens 5 Wiederholungen und 1 Permutation")
    output = Path(args.output_dir)
    output = output if output.is_absolute() else ROOT / output
    if output.exists():
        parser.error(f"{output} gibt es schon; bitte einen neuen Ordner angeben.")
    suite = load_suite(args, parser)
    keys = args.models or [key for key in suite.models if key != "cvm"]
    unknown = [key for key in keys if key not in suite.models]
    if unknown:
        parser.error(f"Unbekannte Modelle {unknown}; geladen sind {list(suite.models)}")
    noise = suite.context.track_noise_sigma if args.noise_sigma is None else args.noise_sigma
    overrides = {name: value for name, value in (("gap_width", args.gap_width), ("gap_separation", args.gap_separation))
                 if value is not None}
    result = run_interference(suite, keys, repetitions=args.repetitions, seed=args.seed, noise_sigma=noise,
                              overrides=overrides, permutations=args.permutations,
                              progress=lambda step, total, name: print(f"  Bedingung {step + 1}/{total}: {name}", flush=True))
    output.mkdir(parents=True)
    (output / "interferenz.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    write_report(result, output / "BERICHT.md")
    write_figure(result, output / "doppelspalt_wand.png")
    print(f"Geschrieben: {output}", flush=True)


if __name__ == "__main__":
    main()
