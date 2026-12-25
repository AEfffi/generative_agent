"""Ausdünnungskurve (Prüfbedingung 4): echte val-Szenen mit zufällig entfernten Personen.

    .venv/bin/python -m model_comparison.thinning_run --gruppe schnell
    .venv/bin/python -m model_comparison.thinning_run --gruppe spdiff --teil 0/3   # drei Prozesse: 0/3, 1/3, 2/3
    .venv/bin/python -m model_comparison.thinning_report                           # Tabelle, Kurven, Notiz

Frage: Bleiben die Modelle verhaltenstreu, wenn weniger Leute in der Szene sind? Es wird nichts trainiert;
alle Gewichte bleiben, wie sie sind. Gerechnet wird nur auf val.

Vorgehen
--------
* **Szenen:** jede ``--stride``-te val-Szene (die Szenen liegen nur 0,4 s auseinander und überlappen fast ganz).
* **Stufen:** Anteil der entfernten Personen, jeweils verdoppelt: 0, 5, 10, 20, 40, 80 %. In einer Szene mit
  N Personen werden k = round(Anteil · N) Personen entfernt. Ist die Szene für eine Stufe zu klein (k = 0),
  zählt sie auf dieser Stufe nicht mit; der Bericht nennt den tatsächlich entfernten Anteil.
* **Ziehungen:** Je Szene und Ziehung d gibt es eine zufällige Reihenfolge der Personen (Zufallszahlen aus
  ``[thin_seed, Datensatzindex, d]``). Stufe s entfernt die ersten k Personen dieser Reihenfolge. Innerhalb einer
  Ziehung sind die Stufen also geschachtelt: Wer bei 25 % fehlt, fehlt auch bei 50 %. Alle Modelle bekommen
  dieselben Ziehungen, unabhängig davon, in welchem Prozess sie rechnen.
* **Entfernen:** Die Person wird aus der Rohszene gestrichen und die Szene läuft durch denselben Eingabeweg wie
  jede echte Szene (``ModelSuite.batches_from_raw``). Für die Modelle ist sie damit nie da gewesen.
* **Zufall der Modelle:** Modell-Seed 42 + Datensatzindex wie in allen Vergleichen. Jede verbleibende Person
  behält in der ausgedünnten Szene genau das Rauschen, das sie in der vollen Szene hatte (Teacher: aufgezeichnete
  Ziehung, SPDiff: ``initial_noise``). Die Abweichung von der vollen Szene kommt so allein vom Entfernen;
  ``--pruefen`` vergleicht das je Prozess an einer Szene mit dem Ausblenden per Maske (wie
  ``moflow_objectives.behavior.alone_tracks``).

Maße (je verbleibender Person der Kohorte von Messung A: volle echte Zukunft, zwei gültige letzte Punkte)
-----------------------------------------------------------------------------------------------------------
Alle Verhaltensmaße laufen durch ``moflow_objectives.behavior.measure_tracks``, also durch dieselbe Funktion wie
die bisherigen Tabellen; gezählt wird nur unter den Verbleibenden.

* physikalisch: Kontakt (näher als die Kontaktgrenze an einer anderen verbleibenden Person, Paare, die am Anker
  schon so nah waren, zählen nicht), kleinster Abstand, hinter der Wand, steht am Ende, Tempo relativ zum
  beobachteten, Ausgang der Gegenbegegnungen, bei denen beide bleiben;
* Abweichung von der Vorhersage derselben Person in der vollen Szene (gleiche Zukunft k, gleiches Rauschen):
  Mittel über die 12 Schritte und am Ende;
* echte Zukunft, nur mit Vorbehalt (sie entstand mit den Entfernten): ADE, FDE.

Ergebnis: je Szene eine Datei ``teile/<gruppe>/szene_<index>.npz``. Vorhandene Dateien werden übersprungen, ein
abgebrochener Lauf lässt sich also einfach neu starten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import simple_social_step  # noqa: F401  richtet den Importpfad auf moflow_official ein
from data.dataloader_juelich import seq_collate_juelich
from simple_social_step import ROOT
from simple_social_step.data import DataSettings, _WithRecording, build_split, collate_scenes, loader_config

FORMAT = "thinning_run/v1"
MODEL_SEED = 42  # wie in allen Vergleichen: Seed einer Szene = 42 + Datensatzindex
THIN_SEED = 20261115  # von Hand gesetzt: Zufallszahlen der Ziehungen
OPPOSING = 1  # Index von "entgegen" in moflow_objectives.behavior.KINDS
CHECK_TOLERANCE_M = 1e-4  # von Hand gesetzt: Rechengenauigkeit float32 liegt bei etwa 1e-5 m
AGENT_KEYS = ("agent_ids", "context_mask", "prediction_mask", "target_mask", "obs_traj", "fut_traj",
              "past_valid_mask", "future_valid_mask")
MEAN_METRICS = ("kontakt", "endstillstand", "stillstand_s", "ade_m", "fde_m")  # Mittel über die K Zukünfte
FUTURE_METRICS = ("tempo_rel", "netto_m", "bogen_m")  # je Zukunft gespeichert (für Mediane über alle Zukünfte)

CHECKPOINTS = {
    "student": "outputs/moflow_objectives/student_d1_20261115/student_D1/*/models/checkpoint_last.pt",
    "teacher_d1_s42": "outputs/moflow_objectives/bi2009_d1_20261113/teacher_D1/*/models/checkpoint_last.pt",
    "teacher_d1_s43": "outputs/moflow_objectives/bi2009_v0d1_seed43_20261113/teacher_D1/*/models/checkpoint_last.pt",
    "spdiff": "outputs/spdiff_baseline/full_seed42_server_20261027/checkpoint_best.pt",
    "gru": "downloads/simple_social_step/full_pairgate_seed42/checkpoint_best.pt",
    # Vergleichszeile der Endtabelle (E2, 30.11.2026): Checkpoint nach F8, kein Endmodell
    "teacher_d2a": "outputs/moflow_objectives/bi2009_d2_20261126/teacher_D2a/*/models/checkpoint_best_avg.pt",
    **{f"agent_s{seed}": f"outputs/agent_based_pedestrians/schritt_20261114/ego_all_distance_track_fill_bw6_seed{seed}"
                         "/checkpoints/last.pt" for seed in (42, 43, 44, 45, 46)},
}
# Ego-Agent mit Flow Matching (agent_flow, 03.12.2026): V1 Transformer + Flow, V2 Transformer fest, V3 Policy-Kern + Flow
EGO_FLOW_SERIES = "outputs/agent_flow/ego_flow_20261203"
EGO_FLOW = {f"ego_{variant.lower()}_s{seed}": f"{EGO_FLOW_SERIES}/{variant}_seed{seed}/checkpoints/last.pt"
            for variant in ("V1", "V2", "V3") for seed in (42, 43, 44)}
CHECKPOINTS.update(EGO_FLOW)
# Ego-MoFlow (ego_moflow, 05.12.2026): Original-MoFlow als Ego-Agent, ein Schritt je Person, feste Wahl, eine Welt.
# Der Kopf sitzt auf dem eingefrorenen Student desselben Laufs (``last.pt`` daneben).
EGO_MOFLOW_RUN = "outputs/ego_moflow/ego_moflow_20261205"
EGO_MOFLOW = {"egomf_teacher": f"{EGO_MOFLOW_RUN}/teacher_seed42/checkpoints/last.pt",
              "egomf_student": f"{EGO_MOFLOW_RUN}/student_seed42/checkpoints/last.pt",
              "egomf_kopf": f"{EGO_MOFLOW_RUN}/student_seed42/checkpoints/score_last.pt"}
# W6b (ego_moflow.finetune, 06.12.2026): derselbe Student nach der Feinabstimmung im geschlossenen Kreis (CAT-K),
# A mit Fächer-Anker, B ohne; je Medoid (``last.pt``) und Bewertungskopf (``score_last.pt`` mit dem Student daneben).
# Ausgewertet wie vorab festgelegt (docs/W6b_Vorabfestlegung_2026-12-05.md): Endstand nach Epoche 16, keine Wahl über val.
EGO_MOFLOW_W6B_RUN = "outputs/ego_moflow/ego_moflow_w6b_20261205"
EGO_MOFLOW_W6B = {f"egomf_w6b_{variant}{suffix}": f"{EGO_MOFLOW_W6B_RUN}/w6b_{variant}_seed42/checkpoints/{file}"
                  for variant in ("a", "b") for suffix, file in (("", "last.pt"), ("_kopf", "score_last.pt"))}
EGO_MOFLOW.update(EGO_MOFLOW_W6B)
EGO_MOFLOW_HEADS = ("egomf_kopf", "egomf_w6b_a_kopf", "egomf_w6b_b_kopf")  # Kopf auf dem Student aus last.pt daneben
CHECKPOINTS.update(EGO_MOFLOW)
LABELS = {
    "echt": "echte Bahnen", "cvm": "konstante Geschwindigkeit", "student": "MoFlow Student (aus D1)",
    "teacher_d1_s42": "MoFlow Teacher D1, Seed 42", "teacher_d1_s43": "MoFlow Teacher D1, Seed 43",
    "spdiff": "SPDiff", "gru": "Social-GRU", "teacher_d2a": "MoFlow Teacher D2a (Vergleichszeile)",
    **{f"agent_s{seed}": f"Agenten-Policy, Seed {seed}" for seed in (42, 43, 44, 45, 46)},
    **{f"ego_{variant.lower()}_s{seed}": f"Ego-Agent {variant} ({kind}), Seed {seed}"
       for variant, kind in (("V1", "Transformer + Flow"), ("V2", "Transformer, fest"), ("V3", "Policy-Kern + Flow"))
       for seed in (42, 43, 44)},
    "egomf_teacher": "Ego-MoFlow Teacher (argmax cls), Seed 42", "egomf_student": "Ego-MoFlow Student (Medoid), Seed 42",
    "egomf_kopf": "Ego-MoFlow Student mit Bewertungskopf, Seed 42",
    **{f"egomf_w6b_{variant}{suffix}": f"Ego-MoFlow W6b-{variant.upper()} ({anchor}), {choice}, Seed 42"
       for variant, anchor in (("a", "mit Anker"), ("b", "ohne Anker"))
       for suffix, choice in (("", "Medoid"), ("_kopf", "Bewertungskopf"))},
}
GROUPS = {
    "schnell": ("echt", "cvm", "student", "teacher_d1_s42", "teacher_d1_s43", "gru",
                "agent_s42", "agent_s43", "agent_s44", "agent_s45", "agent_s46"),
    "spdiff": ("spdiff",),
    "vergleich": ("teacher_d2a",),  # nur für die Endtabelle; die Ausdünnung von D2a steht in pruefmasse_e2
    "ego_flow": tuple(EGO_FLOW),  # eigene Gruppe: die Stempel der Endmodelle bleiben unberührt
    # Ego-MoFlow ebenso in eigenen Gruppen; der Teacher (10 Euler-Schritte je Schritt) rechnet etwa 10-mal so lange
    "ego_moflow": ("egomf_student", "egomf_kopf"),
    "ego_moflow_teacher": ("egomf_teacher",),
    "ego_moflow_w6b": tuple(EGO_MOFLOW_W6B),  # A und B, je Medoid und Kopf (vorab festgelegt, 05.12.2026)
}
SUITE_KEYS = {"student": "moflow_student", "teacher_d1_s42": "moflow_teacher_d1", "teacher_d1_s43": "moflow_teacher_d1_seed43",
              "spdiff": "spdiff", "gru": "gru", "cvm": "cvm", "teacher_d2a": "moflow_teacher_d2a"}
SPLITS = ("val", "test")  # test nur über endtabelle_run mit Sperre (E-4)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def removed_count(share: float, persons: int) -> int:
    """k = round(Anteil · N), kaufmännisch gerundet."""
    return int(math.floor(share * persons + 0.5))


def removal_order(index: int, draw: int, persons: int) -> np.ndarray:
    """Zufällige Reihenfolge der Personenzeilen für Szene ``index`` und Ziehung ``draw``."""
    return np.random.default_rng([THIN_SEED, int(index), int(draw)]).permutation(persons)


def thinned_raw(raw: dict[str, Any], wanted_ids: np.ndarray) -> dict[str, Any]:
    """Rohszene (Schema v2) nur mit den Personen ``wanted_ids``; alles andere bleibt."""
    ids = np.asarray(raw["agent_ids"])
    chosen = np.isin(ids, wanted_ids) & np.asarray(raw.get("context_mask", np.ones(len(ids), dtype=bool)), dtype=bool)
    if int(chosen.sum()) != len(wanted_ids):
        raise ValueError("Nicht alle gewünschten Personen stehen in der Rohszene")
    output = dict(raw)
    for key in AGENT_KEYS:
        if key in raw:
            output[key] = np.asarray(raw[key])[chosen]
    return output


class Noise:
    """``torch.randn`` aufzeichnen (volle Szene) oder für die verbleibenden Personen wieder abspielen.

    Der Teacher zieht sein Startrauschen mit einem Aufruf der Form [K,1,A,D]. Beim Abspielen bekommt jede
    verbleibende Person ihre eigene Zeile daraus (Achse 2). Der Student zieht ein Rauschen je Szene [B,M,D]
    ohne Personenachse; es wird unverändert abgespielt. Jeder Aufruf mit unerwarteter Form bricht ab.
    """

    def __init__(self, tape: list[torch.Tensor] | None = None, keep: np.ndarray | None = None):
        self.record = tape is None
        self.tape: list[torch.Tensor] = [] if tape is None else tape
        self.keep = None if keep is None else torch.as_tensor(keep, dtype=torch.long)
        self.position = 0

    def __enter__(self) -> "Noise":
        self.original = torch.randn

        def patched(*size, **kwargs):
            if self.record:
                value = self.original(*size, **kwargs)
                self.tape.append(value.detach().clone())
                return value
            shape = tuple(size[0]) if len(size) == 1 and not isinstance(size[0], int) else tuple(size)
            if self.position >= len(self.tape):
                raise RuntimeError("Mehr Rauschziehungen als in der vollen Szene")
            full = self.tape[self.position]
            self.position += 1
            if full.ndim == 4:  # je Person: [K,1,A,D] (Teacher)
                value = full if self.keep is None else full[:, :, self.keep]
                if tuple(value.shape) == shape:
                    return value.clone()
            elif tuple(full.shape) == shape:  # je Szene, ohne Personenachse: [B,M,D] (Student)
                return full.clone()
            raise RuntimeError(f"Rauschziehung der Form {shape} passt nicht zur Aufzeichnung {tuple(full.shape)}")

        torch.randn = patched
        return self

    def __exit__(self, *exc) -> None:
        torch.randn = self.original
        if not self.record and exc[0] is None and self.position != len(self.tape):
            raise RuntimeError("Weniger Rauschziehungen als in der vollen Szene")


def load_ego_moflow(name: str, path: Path) -> tuple[Any, dict]:
    """Ego-MoFlow als Entscheider mit fester Wahl (``ego_moflow.decide``) und seine Einstellungen (``cfg``).

    Teacher: argmax ``cls_head`` mit dem gespeicherten Startrauschen; Student: Medoid mit festem z; Kopf: argmax des
    Bewertungskopfs auf dem Student aus ``last.pt`` daneben. Kein Zufall zur Laufzeit, also eine Zukunft (K = 1).
    """
    from ego_moflow.decide import StudentChooser, TeacherChooser
    from ego_moflow.train_student import load_score_head, load_student
    from ego_moflow.train_teacher import load_teacher

    if name == "egomf_teacher":
        matcher, scales, start, payload = load_teacher(path)
        return TeacherChooser(matcher, scales, start, payload["cfg"]["target_dt"]), payload["cfg"]
    with_head = name in EGO_MOFLOW_HEADS
    student, scales, z, payload = load_student(path.with_name("last.pt") if with_head else path)
    if not with_head:
        return StudentChooser(student, scales, z, payload["cfg"]["target_dt"]), payload["cfg"]
    head = load_score_head(path, student)
    return StudentChooser(student, scales, z, payload["cfg"]["target_dt"], rule="score", score_head=head), payload["cfg"]


class Runner:
    def __init__(self, args):
        from agent_based_pedestrians.run_train import load_policy
        from model_comparison.run import checkpoint_path
        from model_comparison.worldbuilder.suite import ModelSuite, track_noise_sigma
        from moflow_objectives import behavior
        from moflow_objectives.losses import anchor_nearest_neighbour
        from moflow_objectives.walls import measure_wall_bands

        self.args, self.behavior = args, behavior
        self.names = [name for name in GROUPS[args.gruppe] if args.modelle is None or name in args.modelle]
        if not self.names:
            raise SystemExit("Kein Modell ausgewählt")
        self.settings = settings = DataSettings()
        self.paths = {name: checkpoint_path(CHECKPOINTS[name]) for name in self.names if name in CHECKPOINTS}
        chosen = {SUITE_KEYS[name]: self.paths[name] for name in self.names if name in SUITE_KEYS and name in self.paths}
        extras = {key.removeprefix("moflow_teacher_"): path for key, path in chosen.items() if key.startswith("moflow_teacher_")}
        # Gerät nur für SPDiff; der Stempel allein braucht keine GPU (er wird z. B. auf dem Login-Knoten geschrieben).
        self.device = torch.device("cpu" if args.nur_stempel else args.device)
        self.suite = ModelSuite(settings, self.device, moflow_student=chosen.get("moflow_student"),
                                extra_teachers=extras, spdiff=chosen.get("spdiff"), gru=chosen.get("gru"))
        self.agents = {name: load_policy(self.paths[name])[0] for name in self.names if name.startswith("agent_")}
        from agent_flow.run_train import load_model as load_agent_flow

        self.agent_flows = {name: load_agent_flow(self.paths[name])[0] for name in self.names if name in EGO_FLOW}
        for name, model in {**self.agents, **self.agent_flows}.items():
            if model.config.past_frames != settings.past_frames or abs(model.config.dt - settings.dt) > 1e-9:
                raise ValueError(f"{name}: Datenvertrag weicht ab")
        self.ego_moflows = {name: load_ego_moflow(name, self.paths[name]) for name in self.names if name in EGO_MOFLOW}
        for name, (_, cfg) in self.ego_moflows.items():
            if cfg["past_frames"] != settings.past_frames or abs(cfg["target_dt"] - settings.dt) > 1e-9:
                raise ValueError(f"{name}: Datenvertrag weicht ab")
        train = build_split(settings, "train", loader_config(settings))
        self.bands = measure_wall_bands(train.scenes)
        self.contact_m = float(torch.quantile(anchor_nearest_neighbour(train.scenes), 0.01))
        if abs(self.contact_m - self.suite.context.nn_p1) > 1e-6:
            raise ValueError("Kontaktgrenze weicht vom Weltbaukasten-Kontext ab")
        self.pass_margin_m = behavior.PASS_NOISE_FACTOR * math.sqrt(2.0) * float(track_noise_sigma(train.scenes, settings.dt))
        del train
        moflow_keys = [SUITE_KEYS[name] for name in self.names if SUITE_KEYS.get(name, "").startswith("moflow_")]
        self.cfg_keys = {"base", *moflow_keys}
        # Ausgewertet wird val; test nur über endtabelle_run (E-4). Normierung, Wandbänder, Kontaktgrenze und
        # Passagegrenze kommen oben immer aus train.
        self.split = split = getattr(args, "split", "val")
        if split not in SPLITS:
            raise ValueError(f"Unbekannter Split {split!r}")
        self.dataset = build_split(settings, split, self.suite.cfgs[moflow_keys[0]] if moflow_keys else self.suite.cfgs["base"])
        self.wrapped = _WithRecording(self.dataset)
        data_dir = settings.path / "original" / settings.subset
        self.data_files = {name: data_dir / f"{settings.subset}_{name}.pkl" for name in ("train", split)}
        with open(self.data_files[split], "rb") as handle:
            self.raw_scenes = pickle.load(handle)["scenes"]
        if len(self.raw_scenes) != len(self.dataset):
            raise ValueError("Rohszenen und Datensatz haben verschiedene Längen")
        self.indices = list(range(0, len(self.dataset), args.stride))[:args.max_szenen]
        self.layout = behavior.build_layout(self.dataset, self.indices, settings.dt, settings.future_frames,
                                            self.contact_m, encounter_kind=OPPOSING)
        self.stamp = {
            "format": FORMAT, "gruppe": args.gruppe, "modelle": self.names, "stride": args.stride,
            "stufen": list(args.stufen), "ziehungen": list(args.ziehungen), "model_seed": MODEL_SEED,
            "thin_seed": THIN_SEED, "kontakt_m": self.contact_m, "passage_m": self.pass_margin_m,
            "szenen": self.layout.fingerprint(), "indizes": self.indices,
            "checkpoints": {name: {"pfad": str(path.relative_to(ROOT)), "sha256": sha256(path)}
                            for name, path in self.paths.items()},
            "daten_sha256": {split: sha256(path) for split, path in self.data_files.items()},
            "spdiff": None if "spdiff" not in self.names else self.spdiff_options(0),
        }
        if args.device != "cpu":  # nur dann im Stempel, damit ältere CPU-Läufe ihren Stempel behalten
            self.stamp["geraet"] = args.device
        for name in EGO_MOFLOW_HEADS:  # der Student unter dem Kopf gehört mit in den Stempel
            if name in self.paths:
                student = self.paths[name].with_name("last.pt")
                self.stamp["checkpoints"][f"{name}_student"] = {"pfad": str(student.relative_to(ROOT)),
                                                                "sha256": sha256(student)}
        self.stamp_id =hashlib.sha256(json.dumps(self.stamp, sort_keys=True).encode()).hexdigest()[:16]

    # Vorhersagen -----------------------------------------------------------------------------

    def spdiff_options(self, seed: int) -> dict[str, Any]:
        from spdiff_baseline.evaluate import sampling_options

        model = self.suite.models["spdiff"]
        return sampling_options(model.payload, num_samples=model.samples, sampling_steps=None, sampler=None, seed=seed)

    def spdiff_noise(self, seed: int, persons: int) -> torch.Tensor:
        """Startrauschen [1,K,H,A,2], genau wie ``SPDiff.sample`` es ohne Vorgabe zieht."""
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        samples, horizon = self.suite.models["spdiff"].samples, self.settings.future_frames
        return torch.stack([torch.randn((samples, persons, 2), generator=generator, dtype=torch.float32)
                            for _ in range(horizon)], dim=1)[None]

    @torch.no_grad()
    def predict(self, name: str, batches: dict, seed: int, keep: np.ndarray | None, memory: dict) -> np.ndarray:
        """Vorhersage [K,A,H,2] in Metern. ``keep=None``: volle Szene, das Rauschen wird in ``memory`` gemerkt."""
        suite, horizon = self.suite, self.settings.future_frames
        batch = batches["base"][0]
        if name in self.agent_flows:
            return self.predict_agent_flow(name, batch, seed, keep, memory)
        if name in self.ego_moflows:  # feste Wahl, alle gehen gleichzeitig, 12 Schritte (eine Welt)
            from agent_based_pedestrians.scenes import to_observation
            from ego_moflow.decide import rollout as ego_rollout

            obs, _ = to_observation(batch, self.bands)
            positions, _ = ego_rollout(self.ego_moflows[name][0], obs, horizon)
            return positions[0][None].numpy().astype(np.float64)
        if name in self.agents:
            from agent_based_pedestrians.rollout import rollout
            from agent_based_pedestrians.scenes import to_observation

            obs, _ = to_observation(batch, self.bands)
            return rollout(self.agents[name], obs, horizon).positions[0][None].numpy().astype(np.float64)
        key = SUITE_KEYS[name]
        if key.startswith("moflow_"):
            with Noise(None if keep is None else memory[name], keep) as noise:
                output = suite._predict(key, batches, seed)
            if keep is None:
                memory[name] = noise.tape
            return output
        if key == "spdiff":
            inputs = batch.inputs.to(self.device)  # das Startrauschen bleibt auf der CPU gezogen; sample() verschiebt es
            if keep is None:
                memory[name] = self.spdiff_noise(seed, inputs.agent_mask.shape[1])
            noise = memory[name] if keep is None else memory[name][:, :, :, torch.as_tensor(keep, dtype=torch.long)]
            output = suite.models[key].handle.sample(inputs.past_position, inputs.past_valid, inputs.agent_mask,
                                                     horizon=horizon, initial_noise=noise, **self.spdiff_options(seed))
            return suite._checked(suite.models[key], batch, output)
        return suite._predict(key, batches, seed)

    def predict_agent_flow(self, name: str, batch, seed: int, keep: np.ndarray | None, memory: dict) -> np.ndarray:
        """Ego-Agent: K = Zahl der Zukünfte des Weltbaukastens beim Flow-Kopf, eine beim festen Kopf.

        Das Rauschen [K,F,A,2] der vollen Szene wird gemerkt (aus dem Szenen-Seed); bei der Ausdünnung bekommt jede
        verbleibende Person ihre Spalte daraus. Liegt es schon im Gedächtnis (Gegenprobe), wird es wiederverwendet.
        """
        from agent_based_pedestrians.scenes import to_observation
        from agent_flow.flow import FlowSettings, time_grid
        from agent_flow.rollout import sample_futures, scene_noise

        model, horizon = self.agent_flows[name], self.settings.future_frames
        obs, _ = to_observation(batch, self.bands)
        if model.config.head != "flow":
            return sample_futures(model, obs, horizon, 1)[0].numpy().astype(np.float64)
        worlds = self.suite.num_samples
        if name not in memory:
            if keep is not None:
                raise RuntimeError("Ausdünnung ohne das Rauschen der vollen Szene")
            memory[name] = scene_noise(obs.agents, worlds, horizon, [seed])
        noise = memory[name] if keep is None else memory[name][:, :, torch.as_tensor(keep, dtype=torch.long)]
        positions = sample_futures(model, obs, horizon, worlds, [seed], time_grid(FlowSettings()), initial_noise=noise)
        return positions[0].numpy().astype(np.float64)

    def batches(self, index: int, ids: np.ndarray) -> dict:
        return self.suite.batches_from_raw(thinned_raw(self.raw_scenes[index], ids), self.cfg_keys)

    # Messen -----------------------------------------------------------------------------------

    def measure(self, tracks: np.ndarray, number: int, selected: np.ndarray, pairs: np.ndarray,
                recording: str) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Kennzahlen für Bahnen [K,n,T+1,2] der verbleibenden Kohortenpersonen ``selected`` in Szene ``number``."""
        from model_comparison.real_distances import closest_approach
        from moflow_objectives.losses import wall_crossing
        from agent_based_pedestrians.scenes import wall_boxes

        layout, settings = self.layout, self.settings
        span = slice(int(layout.offsets[number]), int(layout.offsets[number + 1]))
        person = {key: layout.person[key][span][selected] for key in ("vorwaerts", "links", "tempo_beobachtet_mps")}
        values, outcome = self.behavior.measure_tracks(
            tracks, layout.truth[number][selected], person["vorwaerts"], person["links"],
            person["tempo_beobachtet_mps"], pairs, layout.eps, self.contact_m, self.pass_margin_m, settings.dt)
        samples, persons = tracks.shape[:2]
        nearest = np.full((samples, persons), np.nan)
        if persons >= 2:
            for k in range(samples):
                minimum = closest_approach(tracks[k]).copy()
                np.fill_diagonal(minimum, np.inf)
                nearest[k] = minimum.min(axis=1)
        boxes = wall_boxes([recording], self.bands)
        wall = np.full((samples, persons), np.nan)
        if bool(torch.isfinite(boxes).all()):
            relative = torch.as_tensor(tracks[None, :, :, 1:] - tracks[None, :, :, :1], dtype=torch.float32)
            anchor = torch.as_tensor(tracks[0, :, 0], dtype=torch.float32)[None]
            wall = wall_crossing(relative, anchor, torch.ones(1, persons, dtype=torch.bool), boxes)[0].numpy().astype(np.float64)
        result = {name: values[name].astype(np.float64).mean(0) for name in MEAN_METRICS}
        result["wand"] = wall.mean(0)
        result["ade_min_m"] = values["ade_m"].astype(np.float64).min(0)
        result["fde_min_m"] = values["fde_m"].astype(np.float64).min(0)
        for name in FUTURE_METRICS:
            result[f"k_{name}"] = values[name]
        result["k_naechster_m"] = nearest.astype(np.float32)
        return result, outcome

    def plan(self, index: int, persons: int) -> list[tuple[int, int, np.ndarray]]:
        """(Stufe, Ziehung, verbleibende Zeilen) für eine Szene; Stufe 0 % steht vorn."""
        args = self.args
        output = []
        for level, (share, draws) in enumerate(zip(args.stufen, args.ziehungen)):
            for draw in range(draws):
                removed = removed_count(share, persons)
                if removed >= persons or (level > 0 and removed == 0):
                    continue  # niemand bliebe übrig, oder die Szene ist für diese Stufe zu klein (k = 0)
                order = removal_order(index, draw, persons)
                output.append((level, draw, np.sort(order[removed:])))
        if not output or output[0][0] != 0 or len(output[0][2]) != persons:
            raise ValueError("Die erste Stufe muss die volle Szene sein (Anteil 0)")
        return output

    def scene(self, number: int) -> dict[str, np.ndarray]:
        layout, settings = self.layout, self.settings
        index = int(layout.scenes[number]["index"])
        item = self.wrapped[index]
        ids = item["agent_ids"].numpy()
        if not bool(item["context_mask"].all()):
            raise ValueError(f"Szene {index}: Datensatzzeilen ohne Kontext")
        rows = layout.rows[number]
        anchor_all = item["past_traj_original_scale"][:, -1, :2].double().numpy()
        local_pairs = layout.pairs[number]
        pair_kind = layout.pair["art"][layout.pair["szene"] == number]
        seed = MODEL_SEED + index
        record: dict[str, list] = {key: [] for key in ("stufe", "ziehung", "person", "zeile", "entfernt", "bleiben",
                                                       "naechster_entfernter_m")}
        pair_record: dict[str, list] = {key: [] for key in ("stufe", "ziehung", "a", "b", "art")}
        values: dict[str, dict[str, list]] = {name: {} for name in self.names}
        outcomes: dict[str, list] = {name: [] for name in self.names}
        seconds = {name: np.zeros(len(self.args.stufen)) for name in self.names}
        full: dict[str, np.ndarray] = {}
        memory: dict[str, Any] = {}
        for level, draw, keep in self.plan(index, len(ids)):
            selected = np.flatnonzero(np.isin(rows, keep))
            if len(selected) == 0:
                continue
            position = np.searchsorted(keep, rows[selected])
            lookup = np.full(len(rows), -1)
            lookup[selected] = np.arange(len(selected))
            both = (lookup[local_pairs[:, 0]] >= 0) & (lookup[local_pairs[:, 1]] >= 0) if len(local_pairs) else np.zeros(0, bool)
            pairs = lookup[local_pairs[both]] if len(local_pairs) else np.zeros((0, 2), dtype=int)
            gone = np.setdiff1d(np.arange(len(ids)), keep)
            distance = (np.linalg.norm(anchor_all[rows[selected], None] - anchor_all[None, gone], axis=-1).min(-1)
                        if len(gone) else np.full(len(selected), np.inf))
            record["stufe"].append(np.full(len(selected), level))
            record["ziehung"].append(np.full(len(selected), draw))
            record["person"].append(ids[rows[selected]])
            record["zeile"].append(selected)
            record["entfernt"].append(np.full(len(selected), len(gone)))
            record["bleiben"].append(np.full(len(selected), len(keep)))
            record["naechster_entfernter_m"].append(distance)
            pair_record["stufe"].append(np.full(len(pairs), level))
            pair_record["ziehung"].append(np.full(len(pairs), draw))
            pair_record["a"].append(ids[rows[local_pairs[both, 0]]] if len(pairs) else np.zeros(0, dtype=ids.dtype))
            pair_record["b"].append(ids[rows[local_pairs[both, 1]]] if len(pairs) else np.zeros(0, dtype=ids.dtype))
            pair_record["art"].append(pair_kind[both] if len(pairs) else np.zeros(0, dtype=np.int8))
            batches = self.batches(index, ids[keep]) if any(name != "echt" for name in self.names) else None
            anchor = layout.anchors[number][selected]
            for name in self.names:
                began = time.perf_counter()
                if name == "echt":
                    future = layout.truth[number][selected][None]
                else:
                    future = self.predict(name, batches, seed, None if level == 0 else keep, memory)[:, position]
                seconds[name][level] += time.perf_counter() - began
                if level == 0:
                    full[name] = future
                start = np.broadcast_to(anchor[None, :, None], (future.shape[0], len(selected), 1, 2))
                measured, outcome = self.measure(np.concatenate([start, future], axis=2), number, selected, pairs,
                                                 str(item["recording_name"]))
                shift = np.linalg.norm(future - full[name][:, selected], axis=-1)  # [K,n,T]
                measured["abw_mittel_m"] = shift.mean(-1).mean(0)
                measured["abw_ende_m"] = shift[..., -1].mean(0)
                measured["abw_max_m"] = shift.max(-1).mean(0)
                if level == 0 and future.shape[0] > 1:  # Streuung der Zukünfte untereinander, als Maßstab
                    spread = np.linalg.norm(future[:, None] - future[None], axis=-1).mean(-1)  # [K,K,n]
                    measured["streuung_m"] = spread.sum((0, 1)) / (future.shape[0] * (future.shape[0] - 1))
                else:
                    measured["streuung_m"] = np.full(len(selected), np.nan)
                for key, value in measured.items():
                    values[name].setdefault(key, []).append(value)
                outcomes[name].append(np.stack([(outcome == code).mean(0) for code in range(3)], axis=0)
                                      if outcome.shape[1] else np.zeros((3, 0)))
        output: dict[str, np.ndarray] = {}
        if record["stufe"]:  # sonst: niemand aus der Kohorte in dieser Szene, die Datei hält nur die Kopfdaten
            output.update({f"r_{key}": np.concatenate(value) for key, value in record.items()})
            output.update({f"p_{key}": np.concatenate(value) for key, value in pair_record.items()})
            for name in self.names:
                for key, value in values[name].items():
                    output[f"{name}|{key}"] = np.concatenate(value, axis=-1).astype(np.float32)
                output[f"{name}|ausgang"] = np.concatenate(outcomes[name], axis=-1).astype(np.float32)
                output[f"{name}|sekunden"] = seconds[name]
        output["meta"] = np.array(json.dumps({
            "stamp": self.stamp_id, "index": index, "aufnahme": str(item["recording_name"]), "leer": not record["stufe"],
            "start_frame": int(layout.scenes[number]["start_frame"]), "personen": int(len(ids)),
            "kohorte": int(len(rows)), "modelle": self.names}))
        return output

    # Gegenprobe -------------------------------------------------------------------------------

    @torch.no_grad()
    def check(self, number: int) -> dict[str, float]:
        """Echtes Entfernen gegen Ausblenden per Maske (gleicher Seed): größte Abweichung je Modell in Metern."""
        index = int(self.layout.scenes[number]["index"])
        item = self.wrapped[index]
        ids = item["agent_ids"].numpy()
        seed = MODEL_SEED + index
        order = removal_order(index, 0, len(ids))
        keep = np.sort(order[removed_count(0.5, len(ids)):])
        hidden = np.setdiff1d(np.arange(len(ids)), keep)
        masked = dict(item)
        for key in ("context_mask", "prediction_mask", "target_mask"):
            masked[key] = item[key].clone()
            masked[key][hidden] = False
        memory: dict[str, Any] = {}
        result = {}
        full_batches, small_batches = self.batches(index, ids), self.batches(index, ids[keep])
        direct = (collate_scenes([item]), seq_collate_juelich([item]))
        hidden_batch = (collate_scenes([masked]), seq_collate_juelich([masked]))
        for name in self.names:
            if name == "echt":
                continue
            full = self.predict(name, full_batches, seed, None, memory)
            compact = self.predict(name, small_batches, seed, keep, memory)
            plain = {"base": direct, **{key: direct for key in self.cfg_keys}}
            mask = {"base": hidden_batch, **{key: hidden_batch for key in self.cfg_keys}}
            if name == "spdiff":
                model = self.suite.models["spdiff"]
                options = self.spdiff_options(seed)
                outputs = []
                for batch, _ in (direct, hidden_batch):
                    inputs = batch.inputs.to(self.device)
                    outputs.append(model.handle.sample(inputs.past_position, inputs.past_valid, inputs.agent_mask,
                                                       horizon=self.settings.future_frames, **options)[0].cpu().numpy())
                usual, via_mask = outputs
            elif name in self.agents or name in self.ego_moflows:
                usual, via_mask = self.predict(name, plain, seed, None, {}), self.predict(name, mask, seed, None, {})
            elif name in self.agent_flows:  # dasselbe Rauschen der vollen Szene für alle drei Wege
                usual, via_mask = self.predict(name, plain, seed, None, memory), self.predict(name, mask, seed, None, memory)
            else:
                key = SUITE_KEYS[name]
                usual, via_mask = self.suite._predict(key, plain, seed), self.suite._predict(key, mask, seed)
            result[name] = {"voll_gegen_ueblich_m": float(np.abs(full - usual).max()),
                            "entfernt_gegen_maske_m": float(np.abs(compact - via_mask[:, keep]).max())}
            if max(result[name].values()) > CHECK_TOLERANCE_M:
                raise RuntimeError(f"{name}: Gegenprobe fehlgeschlagen {result[name]}")
        return {"index": index, "personen": int(len(ids)), "bleiben": int(len(keep)), "modelle": result}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Ausdünnungskurve auf val: Vorhersagen und Maße je Szene speichern.")
    parser.add_argument("--gruppe", choices=sorted(GROUPS), required=True)
    parser.add_argument("--modelle", nargs="+", help="nur diese Modelle der Gruppe (Probelauf)")
    parser.add_argument("--output-dir", default="outputs/abschluss_20261115/ausduennung")
    parser.add_argument("--stride", type=int, default=3, help="jede wievielte val-Szene")
    parser.add_argument("--stufen", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.2, 0.4, 0.8],
                        help="Anteil der entfernten Personen; die erste Stufe muss 0 sein")
    parser.add_argument("--ziehungen", type=int, nargs="+", default=[1, 2, 2, 2, 3, 8], help="Ziehungen je Stufe")
    parser.add_argument("--teil", default="0/1", help="i/n: dieser Prozess rechnet jede n-te Szene ab der i-ten")
    parser.add_argument("--max-szenen", type=int, help="nur die ersten Szenen (Probelauf)")
    parser.add_argument("--pruefen", type=int, default=1, help="so viele Szenen zuerst gegen das Ausblenden per Maske prüfen")
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("--device", default="cpu", help="cpu, cuda oder mps; anderes als cpu nur für die Gruppe spdiff")
    parser.add_argument("--nur-stempel", action="store_true",
                        help="nur lauf_<gruppe>.json schreiben und beenden (vor parallelen Server-Jobs)")
    args = parser.parse_args(argv)
    if args.device != "cpu" and args.gruppe != "spdiff":
        parser.error("--device gilt nur für die Gruppe spdiff (die anderen Modelle rechnen auf der CPU)")
    if len(args.stufen) != len(args.ziehungen) or args.stufen[0] != 0.0 or args.ziehungen[0] != 1:
        parser.error("Stufen und Ziehungen müssen gleich lang sein; die erste Stufe ist 0 mit einer Ziehung")
    if any(not 0.0 <= share < 1.0 for share in args.stufen) or any(draws < 1 for draws in args.ziehungen):
        parser.error("Anteile in [0, 1) und mindestens eine Ziehung je Stufe")
    part, parts = (int(value) for value in args.teil.split("/"))
    if not 0 <= part < parts:
        parser.error("--teil i/n mit 0 <= i < n")
    args.part, args.parts = part, parts
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    torch.set_num_threads(args.num_threads)
    if args.device.startswith("cuda"):  # volle float32-Genauigkeit, keine TF32-Abkürzung
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    output = Path(args.output_dir)
    output = output if output.is_absolute() else ROOT / output
    folder = output / "teile" / args.gruppe
    folder.mkdir(parents=True, exist_ok=True)
    began = time.time()
    runner = Runner(args)
    stamp_file = output / f"lauf_{args.gruppe}.json"
    if stamp_file.exists():
        if json.loads(stamp_file.read_text(encoding="utf-8"))["stamp_id"] != runner.stamp_id:
            raise SystemExit(f"{stamp_file} gehört zu einem Lauf mit anderen Einstellungen; anderen Ausgabeordner wählen")
    else:
        stamp_file.write_text(json.dumps({"stamp_id": runner.stamp_id, **runner.stamp}, indent=2, ensure_ascii=False),
                              encoding="utf-8")
    if args.nur_stempel:
        print(f"{stamp_file}: Stempel {runner.stamp_id} ({len(runner.indices)} Szenen)", flush=True)
        return
    numbers = [number for number in range(len(runner.indices)) if number % args.parts == args.part]
    print(f"[{args.gruppe} {args.teil}] {len(numbers)} von {len(runner.indices)} Szenen, Modelle {runner.names}, "
          f"Kontaktgrenze {runner.contact_m:.3f} m, geladen in {time.time() - began:.0f} s", flush=True)
    # Gegenprobe an den Szenen dieses Prozesses, deren Personenzahl dem Median am nächsten liegt.
    sizes = np.array([runner.layout.scenes[number]["personen"] for number in numbers])
    for position in np.argsort(np.abs(sizes - np.median(sizes)), kind="stable")[:args.pruefen]:
        print(f"[{args.gruppe} {args.teil}] Gegenprobe: {json.dumps(runner.check(numbers[int(position)]))}", flush=True)
    done = 0
    for number in numbers:
        index = runner.indices[number]
        target = folder / f"szene_{index:04d}.npz"
        if target.exists():
            continue
        start = time.time()
        result = runner.scene(number)
        temporary = target.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **result)
        temporary.replace(target)
        done += 1
        print(f"[{args.gruppe} {args.teil}] Szene {index} ({number + 1}/{len(runner.indices)}) in {time.time() - start:.1f} s; "
              f"seit Start {(time.time() - began) / 60:.1f} min", flush=True)
    print(f"[{args.gruppe} {args.teil}] fertig: {done} Szenen neu gerechnet, {(time.time() - began) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
