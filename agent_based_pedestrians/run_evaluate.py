"""Trainierte Ego-Policies in derselben freien Simulation auswerten, neben konstanter Geschwindigkeit.

    .venv/bin/python -m agent_based_pedestrians.run_evaluate \\
        --runs ego_all=outputs/agent_based_pedestrians/pilot/ego_all joint=outputs/agent_based_pedestrians/pilot/joint \\
        --output-dir outputs/agent_based_pedestrians/pilot/auswertung

Jede Quelle rechnet dieselben Szenen des Validierungssplits mit K = 1 (eine Bahn je Person, kein
Sampling, also kein Best-of-K). Der Testsplit braucht ausdrücklich ``--split test --allow-test``.

Definitionen (alle Schwellen stammen aus dem Trainingssplit oder aus vorhandenen Werkzeugen):

* **Ein Schritt, echte Beobachtung:** Abstand zwischen vorhergesagtem und echtem nächsten Punkt, wenn
  die Policy die echten Messungen bis zum jeweiligen Zeitpunkt sieht. „Anker“ = nur der Szenenanker;
  „alle“ = alle zwölf Rasterzeitpunkte der Szene (``scenes.ego_anchor_view``).
* **Freier Rollout:** Alle Agenten laufen ab dem Szenenanker 3, 6, 9 und 12 Schritte ohne weitere
  Messungen. ADE/FDE je Person, JADE/JFDE je Szene, strikte Kohorte (volle Vergangenheit und Zukunft).
* **Verhalten** (``moflow_objectives.behavior.measure_tracks``, Kohorte wie Messung A: volle echte
  Zukunft, zwei gültige letzte Punkte):
  Kontakt = kommt einer anderen Person der Kohorte näher als die Kontaktgrenze (1-%-Quantil des nächsten
  Nachbarn im Training, Mitte zu Mitte, lineare Bewegung zwischen den Rasterpunkten);
  Netto-Fortschritt = Weg entlang der beobachteten Laufrichtung bis 4,8 s; Tempo = mittleres
  Schritttempo geteilt durch das beobachtete; steht am Ende = Tempo der letzten 1,2 s unter 0,1 m/s;
  Stillstand = Zeit mit Schritttempo unter 0,1 m/s; Gegenbegegnungen = Paare, die bei geradem
  Weitergehen in 4,8 s aufeinanderträfen, mit Ausgang Kontakt, abgeschlossen oder offen.
* **Kleinster Abstand:** je Person der engste Abstand zu einer anderen Person der Kohorte im Horizont.
* **Hinter der Wand:** Person hat im gemessenen Wandbereich mindestens einen Zukunftspunkt jenseits
  einer Wandlinie (``moflow_objectives.losses.wall_crossing``; Körpermitte, kein Körperradius).

Ergebnis: ``metrics.json``, ``predictions.pt`` und ``ERGEBNIS.md`` im Ausgabeordner.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .evaluate import metric_sums
from .rollout import rollout
from .run_train import ROOT, RealSource, load_policy
from .scenes import ego_anchor_view, load_real_data, load_split, wall_boxes

HORIZONS = (3, 6, 9, 12)
OPPOSING = 1  # Index von "entgegen" in moflow_objectives.behavior.KINDS
BEHAVIOR = ("kontakt", "netto_m", "tempo_rel", "endstillstand", "stillstand_s", "bogen_m")
GROUPS = ("gehend", "begegnung_entgegen")
CV = "konstante Geschwindigkeit"
TRUTH = "echte Bahnen"


def cv_step(obs) -> torch.Tensor:
    """Schritt bei konstanter Geschwindigkeit aus den letzten zwei gültigen Punkten (sonst null)."""
    known = obs.valid[..., -1] & obs.valid[..., -2] & obs.agents
    step = obs.history[:, :, -1] - obs.history[:, :, -2]
    return torch.where(known[..., None], step, torch.zeros_like(step))


def cv_rollout(obs, horizon: int) -> torch.Tensor:
    steps = torch.arange(1, horizon + 1, dtype=obs.history.dtype, device=obs.history.device)
    anchor = torch.where(obs.agents[..., None], obs.history[:, :, -1], 0.0)
    return anchor[:, :, None] + cv_step(obs)[:, :, None] * steps[None, None, :, None]


class Source:
    """Eine Quelle von Vorhersagen: trainierte Policy oder konstante Geschwindigkeit."""

    def __init__(self, name: str, model=None, info: dict | None = None):
        self.name, self.model, self.info = name, model, info or {}

    @torch.no_grad()
    def step(self, obs) -> torch.Tensor:
        return cv_step(obs) if self.model is None else self.model(obs).displacement

    @torch.no_grad()
    def free(self, obs, horizon: int) -> torch.Tensor:
        return cv_rollout(obs, horizon) if self.model is None else rollout(self.model, obs, horizon).positions


def error_metrics(source: Source, real: RealSource, split: str, limit: int | None, horizon: int) -> tuple[dict, list]:
    """Fehlermaße über den ganzen Split und die Vorhersagen je Szene (für Verhalten und Export)."""
    sums = {h: {} for h in HORIZONS if h <= horizon}
    one = {"anker": [0.0, 0], "alle": [0.0, 0]}
    predictions, seconds = [], 0.0
    for obs, targets, meta in real.batches(split, 1, limit=limit):
        begin = time.perf_counter()
        positions = source.free(obs, horizon)
        seconds += time.perf_counter() - begin
        for h, entry in sums.items():
            for key, value in metric_sums(positions[:, :, :h], targets, obs.agents).items():
                entry[key] = value if key == "horizon_steps" else entry.get(key, 0) + value
        for offset in range(targets.position.shape[2]):
            view, target = ego_anchor_view(obs, targets, offset)
            valid = target.valid[:, :, 0] & view.agents
            if not bool(valid.any()):
                continue
            predicted = torch.where(view.agents[..., None], view.history[:, :, -1], 0.0) + source.step(view)
            distance = float((predicted - target.position[:, :, 0]).norm(dim=-1)[valid].sum())
            for key in ("alle", "anker") if offset == 0 else ("alle",):
                one[key][0] += distance
                one[key][1] += int(valid.sum())
        predictions.append({"dataset_index": int(meta.dataset_index[0]), "recording": meta.recording_name[0],
                            "positions": positions[0].clone()})
    result = {"sekunden_je_szene": seconds / max(len(predictions), 1), "szenen": len(predictions),
              "ein_schritt_cm": {key: 100 * total / max(count, 1) for key, (total, count) in one.items()},
              "ein_schritt_punkte": {key: count for key, (_, count) in one.items()}, "frei": {}}
    for h, entry in sums.items():
        persons, scenes = max(entry["persons"], 1), max(entry["scenes"], 1)
        result["frei"][str(h)] = {"ADE_m": entry["ADE_sum"] / persons, "FDE_m": entry["FDE_sum"] / persons,
                                  "JADE_m": entry["JADE_sum"] / scenes, "JFDE_m": entry["JFDE_sum"] / scenes,
                                  "personen": entry["persons"], "szenen": entry["scenes"]}
    return result, predictions


def aggregate(measured: dict, groups: dict, pair_mask: np.ndarray, behavior) -> dict:
    """Verhaltenskennzahlen je Gruppe (Median, Mittel oder Anteil wie in ``behavior.METRICS``) und Paarausgänge."""
    result = {}
    for group in GROUPS:
        mask = groups[group]
        entry = {"personen": int(mask.sum())}
        for name in BEHAVIOR:
            values = measured[f"werte_{name}"].astype(np.float64)[:, mask]
            kind = behavior.METRICS[name][0]
            entry[name] = (float(np.nanmedian(values) if kind == "median" else np.nanmean(values))
                           if values.size and np.isfinite(values).any() else None)
        result[group] = entry
    outcome = measured["ausgang"][:, pair_mask]
    result["paare_entgegen"] = {"paare": int(pair_mask.sum()), **{
        label: (float((outcome == code).mean()) if outcome.size else None) for code, label in enumerate(behavior.OUTCOMES)}}
    return result


def nearest_distance(tracks: list[np.ndarray]) -> dict:
    """Je Person der engste Abstand zu einer anderen Person der Kohorte im Horizont: Median und 10-%-Quantil."""
    from model_comparison.real_distances import closest_approach

    values = []
    for track in tracks:
        if track.shape[1] < 2:
            continue
        minimum = closest_approach(track[0]).copy()
        np.fill_diagonal(minimum, np.inf)
        values.append(minimum.min(axis=1))
    values = np.concatenate(values) if values else np.zeros(0)
    return {"median_m": float(np.median(values)) if len(values) else None,
            "q10_m": float(np.quantile(values, 0.1)) if len(values) else None, "personen": int(len(values))}


def wall_share(futures: list[torch.Tensor], real: RealSource, split: str, limit: int | None) -> dict:
    """Anteil der Personen mit mindestens einem Zukunftspunkt hinter einer Wandlinie (im Wandbereich)."""
    from moflow_objectives.losses import wall_crossing

    hits, persons = 0.0, 0
    for future, (obs, targets, meta) in zip(futures, real.batches(split, 1, limit=limit)):
        boxes = wall_boxes(meta.recording_name, real.data.bands)
        people = obs.agents & targets.valid.all(-1) & torch.isfinite(boxes).all(-1)[:, None]
        anchor = torch.where(obs.agents[..., None], obs.history[:, :, -1], 0.0)
        relative = (future[None] - anchor[:, :, None])[:, None]
        hits += float(wall_crossing(relative, anchor, people, boxes).float().sum())
        persons += int(people.sum())
    return {"anteil": hits / max(persons, 1), "personen": persons}


def evaluate(sources: list[Source], data, split: str = "val", limit: int | None = None, horizon: int = 12) -> tuple[dict, dict]:
    from moflow_objectives import behavior

    real = RealSource(data)
    dataset = load_split(data, split)
    pass_margin = behavior.PASS_NOISE_FACTOR * math.sqrt(2.0) * _track_noise(data)
    results, exports = {}, {}
    layout = None
    for source in sources:
        errors, predictions = error_metrics(source, real, split, limit, horizon)
        if layout is None:
            indices = [item["dataset_index"] for item in predictions]
            layout = behavior.build_layout(dataset, indices, data.settings.dt, data.settings.future_frames,
                                           data.contact_m, encounter_kind=OPPOSING)
            groups, _ = behavior.person_groups(layout)
            pair_mask = layout.pair["art"] == OPPOSING
            truth = list(behavior.real_tracks(layout))
            measured = behavior.measure_source(iter(truth), layout, data.contact_m, pass_margin, data.settings.dt)
            futures = [torch.as_tensor(targets.position[0]) for _, targets, _ in real.batches(split, 1, limit=limit)]
            results[TRUTH] = {"verhalten": aggregate(measured, groups, pair_mask, behavior),
                              "kleinster_abstand": nearest_distance(truth), "wand": wall_share(futures, real, split, limit)}
        tracks = []
        for number, item in enumerate(predictions):
            rows, anchor = layout.rows[number], layout.anchors[number]
            future = item["positions"].double().numpy()[rows]
            tracks.append(np.concatenate([anchor[:, None], future], axis=1)[None])
        measured = behavior.measure_source(iter(tracks), layout, data.contact_m, pass_margin, data.settings.dt)
        results[source.name] = {**errors, "verhalten": aggregate(measured, groups, pair_mask, behavior),
                                "kleinster_abstand": nearest_distance(tracks),
                                "wand": wall_share([item["positions"] for item in predictions], real, split, limit),
                                "quelle": source.info}
        exports[source.name] = predictions
    meta = {"split": split, "szenen": len(layout.scenes), "aufnahmen": layout.recordings, "horizont_schritte": horizon,
            "dt_s": data.settings.dt, "kontakt_m": data.contact_m, "passage_m": pass_margin,
            "wandbereiche": {key: band.to_dict() for key, band in data.bands.items()}, "k": 1}
    return {"meta": meta, "quellen": results}, exports


def _track_noise(data) -> float:
    from model_comparison.worldbuilder.suite import track_noise_sigma

    return float(track_noise_sigma(data.train.scenes, data.settings.dt))


def _pct(value, digits=1):
    return "–" if value is None else f"{100 * value:.{digits}f} %".replace(".", ",")


def _num(value, digits=3):
    return "–" if value is None else f"{value:.{digits}f}".replace(".", ",")


def write_report(path: Path, result: dict) -> None:
    meta, sources = result["meta"], result["quellen"]
    models = [name for name in sources if name != TRUTH]
    lines = ["# Ego-Policy: Auswertung in freier Simulation", "",
             f"Split `{meta['split']}`, {meta['szenen']} Szenen aus {len(meta['aufnahmen'])} Aufnahmen, K = 1 (eine Bahn je"
             " Person). Definitionen stehen im Kopf von `agent_based_pedestrians/run_evaluate.py`.", "",
             "## Fehler", "",
             "| Quelle | ein Schritt, Anker [cm] | ein Schritt, alle Zeitpunkte [cm] | JADE 1,2 s | 2,4 s | 3,6 s | 4,8 s"
             " | ADE 4,8 s | FDE 4,8 s |", "|---|---|---|---|---|---|---|---|---|"]
    for name in models:
        entry = sources[name]
        free = entry["frei"]
        lines.append(f"| {name} | {_num(entry['ein_schritt_cm']['anker'], 1)} | {_num(entry['ein_schritt_cm']['alle'], 1)} | "
                     + " | ".join(_num(free[str(h)]["JADE_m"]) if str(h) in free else "–" for h in HORIZONS)
                     + f" | {_num(free[str(max(map(int, free)))]['ADE_m'])} | {_num(free[str(max(map(int, free)))]['FDE_m'])} |")
    last = sources[models[0]]["frei"][str(max(map(int, sources[models[0]]["frei"])))]
    lines += ["", f"Nenner: {last['szenen']} Szenen mit {last['personen']} strikten Zielpersonen (freier Rollout),"
              f" {sources[models[0]]['ein_schritt_punkte']['alle']} echte Ein-Schritt-Ziele über alle Zeitpunkte.", "",
              "## Verhalten im freien 12-Schritt-Rollout", "",
              "| Quelle | Kontakt | hinter der Wand | kleinster Abstand (Median) | Netto-Fortschritt [m] | Tempo / vorher"
              " | steht am Ende | Stillstand [s] |", "|---|---|---|---|---|---|---|---|"]
    for name in [TRUTH, *models]:
        entry = sources[name]
        walking = entry["verhalten"]["gehend"]
        lines.append(f"| {name} | {_pct(walking['kontakt'])} | {_pct(entry['wand']['anteil'], 2)}"
                     f" | {_num(entry['kleinster_abstand']['median_m'], 2)} m | {_num(walking['netto_m'], 2)}"
                     f" | {_num(walking['tempo_rel'], 2)} | {_pct(walking['endstillstand'])} | {_num(walking['stillstand_s'], 2)} |")
    truth = sources[TRUTH]
    lines += ["", f"Nenner: {truth['verhalten']['gehend']['personen']} gehende Personen der Kohorte,"
              f" {truth['wand']['personen']} Personen mit bekannter Wand.", "",
              f"Gegenbegegnungen ({truth['verhalten']['paare_entgegen']['paare']} Paare):", "",
              "| Quelle | Kontakt | Passage abgeschlossen | am Ende offen |", "|---|---|---|---|"]
    for name in [TRUTH, *models]:
        pair = sources[name]["verhalten"]["paare_entgegen"]
        lines.append(f"| {name} | {_pct(pair['kontakt'])} | {_pct(pair['abgeschlossen'])} | {_pct(pair['offen'])} |")
    lines += ["", "Alle Quellen sind deterministisch (K = 1). Ein Vergleich mit MoFlow oder SPDiff braucht dort den Fehler"
              " einer typischen Zukunft, nicht den besten von 20 Treffern.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs", nargs="+", required=True, help="NAME=Laufordner, mehrere möglich")
    parser.add_argument("--checkpoint", default="best", choices=("best", "last"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", default="val", choices=("train", "val", "test"))
    parser.add_argument("--allow-test", action="store_true", help="nötig für --split test")
    parser.add_argument("--max-scenes", type=int, help="nur für Probeläufe")
    parser.add_argument("--num-threads", type=int, default=4)
    return parser.parse_args(argv)


def load_sources(entries: list[str], checkpoint: str) -> list[Source]:
    sources = [Source(CV, None, {"art": "Referenz ohne Lernen"})]
    for entry in entries:
        name, _, folder = entry.partition("=")
        path = Path(folder) if Path(folder).is_absolute() else ROOT / folder
        file = path / "checkpoints" / f"{checkpoint}.pt"
        model, payload = load_policy(file)
        sources.append(Source(name, model, {"checkpoint": str(file), "epoche": payload["epoch"] + 1,
                                            "train": payload["train_config"], "updates": payload["updates"],
                                            "zielpunkte": payload["target_points"], "szenen": payload["scene_exposures"],
                                            "trainingssekunden": payload["train_seconds"]}))
    return sources


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.split == "test" and not args.allow_test:
        raise SystemExit("Der Testsplit bleibt zu, außer mit --allow-test")
    torch.set_num_threads(args.num_threads)
    output = Path(args.output_dir) if Path(args.output_dir).is_absolute() else ROOT / args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    data = load_real_data()
    result, exports = evaluate(load_sources(args.runs, args.checkpoint), data, args.split, args.max_scenes)
    (output / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    torch.save(exports, output / "predictions.pt")
    write_report(output / "ERGEBNIS.md", result)
    print(f"Geschrieben: {output / 'ERGEBNIS.md'}")


if __name__ == "__main__":
    main()
