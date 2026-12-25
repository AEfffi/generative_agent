"""Erklärung gegen Eingriff über viele val-Szenen (H6): Gradient und Gewicht gegen Verschieben und Weglassen.

    .venv/bin/python -m model_comparison.explain_run --modelle student gru agent_s42
    .venv/bin/python -m model_comparison.explain_report

Frage: Sagen Gradient und Gewicht (Attention) über den Einfluss eines Nachbarn dasselbe wie ein echter
Eingriff? Es wird nichts trainiert; alle Gewichte bleiben, wie sie sind. Gerechnet wird nur auf val.

Was je Szene gerechnet wird
---------------------------
* **Zielpersonen:** höchstens ``--max-ziele`` zufällig gewählte Personen der Kohorte von Messung A.
* **Sender:** je Zielperson ihre ``--naechste`` nächsten Nachbarn am Anker und alle Personen, mit denen sie im
  Layout eine Begegnung hat (``moflow_objectives.behavior.build_layout``); gerechnet wird die Vereinigung.
* **Eine Zukunft:** Modelle mit 20 Zukünften werden an einer festen Zukunft k je Szene erklärt (Zufall aus
  ``[SEED, Datensatzindex]``), mit dem Rauschen, das diese Zukunft im normalen Lauf hat. Jede Zukunft ist dann
  eine feste Funktion der beobachteten Punkte. ``--variante n`` (n > 0) rechnet zur Gegenprobe dieselben
  Zielpersonen und Sender mit einer anderen Rauschziehung (Modell-Seed + 100000·n) und einer anderen Zukunft k.
* **Ausgabe, die erklärt wird:** die vorhergesagte Bahn der Zielperson über alle 12 Schritte, zusammengefasst
  als ihr Mittelpunkt (Mittel der 12 Punkte) und als Endpunkt nach 4,8 s.
* **Gradient:** Ableitung dieser Ausgabe nach jedem beobachteten Punkt (x, y) jeder Person, mit Autograd durch
  den ganzen Vorhersageweg (beim Teacher durch alle Sampler-Schritte, bei den Schrittmodellen durch alle 12
  Schritte). Daraus die Vorhersage für eine starre Verschiebung der ganzen beobachteten Bahn eines Senders
  (Summe über seine Punkte) und das Punktgewicht diag(JᵀJ).
* **Gewicht:** das Gewicht, mit dem das Modell die Nachricht des Senders mischt, je Vorhersageschritt:
  MoFlow die Attention des Decoders (Teacher: Mittel über die Sampler-Schritte), Social-GRU und Agenten-Policy
  ihr Paargewicht w_ij / (1 + Σ w_ik). SPDiff hat kein gelerntes Gewicht.
* **Verschieben:** zwei Arten, jeweils um δ in +x und in +y, alle anderen Personen bleiben, ganze Vorhersage neu.
  „Bahn“: die ganze beobachtete Bahn des Senders starr verschoben (er steht woanders, geht aber gleich).
  „Punkt“: nur sein letzter beobachteter Punkt verschoben (Ort und letzte Geschwindigkeit ändern sich; so
  wurde die bisherige Einzelszene geprüft).
* **Weglassen:** der Sender wird aus allen Masken genommen (für die Modelle war er nie da); ganze Vorhersage neu.

Ergebnis: je Modell und Szene eine Datei ``teile/<modell>/szene_<index>.npz``. Vorhandene Dateien werden
übersprungen. Die Regeln, wann eine Erklärung als bestätigt gilt, stehen in ``explain_report.py``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

import simple_social_step  # noqa: F401  richtet den Importpfad auf moflow_official ein
from model_comparison import thinning_run
from model_comparison.thinning_run import LABELS, MODEL_SEED, Noise, SUITE_KEYS, thinned_raw
from simple_social_step import ROOT

FORMAT = "explain_run/v1"
SEED = 20261116  # von Hand gesetzt: Auswahl der Zielpersonen und der Zukunft
SHIFTS_M = (0.001, 0.01, 0.03, 0.1, 0.3)  # von Hand gesetzt: 1 mm bis 30 cm
DIRECTIONS = np.array([[1.0, 0.0], [0.0, 1.0]])  # +x (Gangrichtung) und +y (quer)
SHIFT_KINDS = ("bahn", "punkt")  # ganze beobachtete Bahn starr, oder nur der letzte beobachtete Punkt
OUTPUTS = ("mittel", "ende")  # Mittelpunkt der 12 Punkte, Endpunkt nach 4,8 s
BASE_TOLERANCE_M = 1e-4  # Grundlauf des Eingriffswegs gegen die normale Vorhersage
MODELS = ("student", "teacher_d1_s42", "teacher_d1_s43", "gru", "agent_s42", "agent_s43", "agent_s44",
          "agent_s45", "agent_s46", *thinning_run.EGO_FLOW, "spdiff")  # spdiff bleibt zuletzt (rose_scene_run)


class FixedNoise:
    """``torch.randn`` gibt im Block das festgehaltene Rauschen zurück, für jede Stapelzeile dasselbe."""

    def __init__(self, value: torch.Tensor):
        self.value, self.calls = value, 0

    def __enter__(self) -> "FixedNoise":
        self.original = torch.randn

        def patched(*size, **kwargs):
            shape = tuple(size[0]) if len(size) == 1 and not isinstance(size[0], int) else tuple(size)
            if shape[1:] != tuple(self.value.shape[1:]):
                raise RuntimeError(f"Rauschziehung der Form {shape} passt nicht zu {tuple(self.value.shape)}")
            self.calls += 1
            return self.value.expand(shape[0], *self.value.shape[1:]).clone()

        torch.randn = patched
        return self

    def __exit__(self, *exc) -> None:
        torch.randn = self.original
        if exc[0] is None and self.calls != 1:
            raise RuntimeError(f"Erwartet genau eine Rauschziehung, gezählt {self.calls}")


# Modelle: derselbe Aufruf für alle --------------------------------------------------------------

class Adapter:
    """``run(position [B,A,P,2], off [B,A])`` -> Bahnen [B,A,F,2] der festen Zukunft und Gewichte [B,F,i,j].

    Zeile b ist eine Variante der Szene: verschobene Punkte in ``position``, weggelassene Personen in ``off``.
    Der Aufruf ist nach ``position`` ableitbar. ``budget`` begrenzt Stapelzeilen · Personen².
    """

    has_weights = True
    budget = 200_000

    def setup(self, batches: dict, noise: Any, seed: int, future: int, recording: str) -> torch.Tensor:
        raise NotImplementedError

    def run(self, position: torch.Tensor, off: torch.Tensor | None):
        raise NotImplementedError


class MoFlowAdapter(Adapter):
    budget = 40_000

    def __init__(self, runtime, kind: str, key: str, horizon: int):
        self.runtime, self.kind, self.key, self.horizon = runtime, kind, key, horizon
        self.decoder = runtime.model.model.motion_decoder
        self.budget = 40_000 if kind == "student" else 200_000  # der Student rechnet immer alle 20 Köpfe
        # Der Sampler des Teachers ist mit no_grad und sein Schritt mit inference_mode versehen. Für den
        # Gradienten laufen genau dieselben Funktionen ohne diese Hüllen; die Rechnung selbst bleibt gleich.
        if kind == "teacher":
            sampler, step = type(runtime.model).sample, type(runtime.model).bwd_sample_t
            self.sampler = getattr(sampler, "__wrapped__", sampler)
            self.sampler_step = getattr(step, "__wrapped__", step)

    def setup(self, batches, noise, seed, future, recording):
        from spdiff_baseline.compare import causal_moflow_batch

        self.batch = causal_moflow_batch(batches[self.key][1], self.runtime.device)
        self.future = future
        # Student: ein Rauschen je Szene [1,1,D]; Teacher: Zeile der gewählten Zukunft [1,1,A,D].
        self.noise = noise[0] if self.kind == "student" else noise[0][future:future + 1]
        return self.batch["past_traj_original_scale"][..., :2].detach().clone()

    def run(self, position, off):
        from model_comparison.gradient_window import normalized_past, past_features
        from utils.normalization import unnormalize_min_max

        cfg = self.runtime.cfg
        rows, agents = position.shape[:2]
        valid = self.batch["past_valid_mask"].bool().expand(rows, -1, -1)
        features = past_features(position, valid, float(cfg.target_dt))
        data = {key: (value.expand(rows, *value.shape[1:]) if torch.is_tensor(value) and value.ndim >= 1
                      and value.shape[0] == 1 else value) for key, value in self.batch.items()}
        data["past_traj_original_scale"] = features
        data["past_traj"] = normalized_past(features, valid, cfg.past_traj_min, cfg.past_traj_max)
        if off is not None:
            for key in ("context_mask", "prediction_mask"):
                data[key] = data[key].bool() & ~off
        collected: list[torch.Tensor] = []
        hook = self.decoder.register_forward_hook(
            lambda module, inputs, output: collected.append(module.last_interaction_trace["attention"]))
        self.decoder.capture_interactions = True
        try:
            with FixedNoise(self.noise):
                if self.kind == "student":
                    raw = self.runtime.model(data, num_to_gen=1).squeeze(1)[:, self.future]  # [B,A,F*D]
                else:
                    model = self.runtime.model
                    model.bwd_sample_t = types.MethodType(self.sampler_step, model)
                    raw = self.sampler(model, data, 1)[0][:, 0]
        finally:
            hook.remove()
            if self.kind == "teacher" and "bwd_sample_t" in vars(self.runtime.model):
                del self.runtime.model.bwd_sample_t
            self.decoder.capture_interactions = False
            self.decoder.last_interaction_trace = None
        relative = unnormalize_min_max(raw.reshape(rows, agents, self.horizon, -1)[..., :2],
                                       cfg.fut_traj_min, cfg.fut_traj_max, -1, 1)
        if self.kind == "student":
            weights = collected[0][:, self.future]  # [B,F,i,j]
        else:  # Mittel über die Sampler-Schritte; je Zeile eine Zukunft
            weights = torch.stack([value[:, 0] for value in collected]).mean(0)
        return relative + position[:, :, -1][:, :, None], weights


class GruAdapter(Adapter):
    def __init__(self, model, horizon: int):
        self.model, self.horizon = model, horizon

    def setup(self, batches, noise, seed, future, recording):
        inputs = batches["base"][0].inputs
        self.valid, self.mask = inputs.past_valid, inputs.agent_mask
        return inputs.past_position.detach().clone()

    def run(self, position, off):
        rows = position.shape[0]
        mask = self.mask.expand(rows, -1) if off is None else self.mask.expand(rows, -1) & ~off
        output = self.model.rollout(position, self.valid.expand(rows, -1, -1), mask, horizon=self.horizon,
                                    return_trace=True, trace_pairs=True)
        weights = torch.stack([step["pair_weight"] / (1.0 + step["pair_weight"].sum(-1, keepdim=True))
                               for step in output.trace], dim=1).detach()
        return output.positions, weights


class AgentAdapter(Adapter):
    def __init__(self, model, bands: dict, horizon: int):
        self.model, self.bands, self.horizon = model, bands, horizon

    def setup(self, batches, noise, seed, future, recording):
        inputs = batches["base"][0].inputs
        self.valid, self.agents, self.recording = inputs.past_valid, inputs.agent_mask, recording
        return inputs.past_position.detach().clone()

    def run(self, position, off):
        from agent_based_pedestrians.data import Observation
        from agent_based_pedestrians.rollout import rollout
        from agent_based_pedestrians.scenes import walls_for

        rows = position.shape[0]
        agents = self.agents.expand(rows, -1) if off is None else self.agents.expand(rows, -1) & ~off
        obs = Observation(position, self.valid.expand(rows, -1, -1), agents, walls_for([self.recording] * rows, self.bands))
        result = rollout(self.model, obs, self.horizon)
        weights = torch.stack([decision.coefficients for decision in result.decisions], dim=1).detach()
        return result.positions, weights


class EgoFlowAdapter(Adapter):
    """Generativer Ego-Agent (``agent_flow``, 04.12.2026): Schritt für Schritt wie ``rollout.sample_futures``, aber
    ableitbar und für eine feste Welt k mit ihrem Rauschen aus dem normalen Lauf.

    ``horizon`` darf kürzer sein als die 12 Schritte des normalen Laufs: Für die Antwort bei t+1 reicht ein Schritt
    (der erste Schritt hängt nicht von den späteren ab). Gewicht: beim Transformer-Kern die Attention der Zielperson
    auf den Sender, Mittel über Köpfe und Schichten (die Zielperson selbst ist darin ein gültiger Schlüssel); beim
    Policy-Kern (V3) das Paargewicht der Policy w_ij / (1 + Σ w_ik) wie bei ``AgentAdapter``.
    """

    def __init__(self, model, bands: dict, horizon: int):
        from agent_flow.flow import FlowSettings, time_grid

        self.model, self.bands, self.horizon = model, bands, horizon
        self.flow = model.config.head == "flow"
        self.grid = time_grid(FlowSettings()) if self.flow else None  # wie Runner.predict_agent_flow

    def setup(self, batches, noise, seed, future, recording):
        from agent_based_pedestrians.scenes import to_observation

        obs, _ = to_observation(batches["base"][0], self.bands)  # derselbe Weg wie Runner.predict_agent_flow
        self.valid, self.agents, self.recording = obs.valid, obs.agents, recording
        if self.flow:
            if noise is None:
                raise ValueError("Ego-Agent mit Flow-Kopf: Rauschen des normalen Laufs fehlt")
            self.noise = noise[future, :self.horizon]  # [F,A,2]: Welt k, je Schritt und Person
        else:
            self.noise = None
        return obs.history.detach().clone()

    def run(self, position, off):
        from agent_based_pedestrians.data import Observation
        from agent_based_pedestrians.rollout import advance
        from agent_based_pedestrians.scenes import walls_for
        from agent_flow.flow import decide

        rows = position.shape[0]
        agents = self.agents.expand(rows, -1) if off is None else self.agents.expand(rows, -1) & ~off
        state = Observation(position, self.valid.expand(rows, -1, -1), agents,
                            walls_for([self.recording] * rows, self.bands, dtype=position.dtype))
        captured: list[torch.Tensor] = []
        hook = None
        if self.model.config.core == "policy":  # Paargewicht der Policy: Ausgabe des Policy-Netzes im Kern
            hook = self.model.core.policy.register_forward_hook(
                lambda module, inputs, output: captured.append(output.coefficients))
        positions, weights = [], []
        try:
            for step in range(self.horizon):
                noise = None if self.noise is None else self.noise[step].expand(rows, -1, -1)
                displacement, context = decide(self.model, state, noise, self.grid)
                if hook is not None:
                    weights.append(captured.pop())
                else:
                    weights.append(torch.stack(context.weights).mean((0, 2)))  # [L,B,H,i,j] -> [B,i,j]
                state = advance(state, displacement)
                positions.append(state.history[:, :, -1])
        finally:
            if hook is not None:
                hook.remove()
        return torch.stack(positions, 2), torch.stack(weights, 1).detach()


class SpdiffAdapter(Adapter):
    has_weights = False

    def __init__(self, model, options: dict, horizon: int):
        self.model, self.horizon = model, horizon
        self.options = {key: options[key] for key in ("sampling_steps", "sampler")}
        # Gerät des Modells (03.12.2026: SPDiff darf im Rosenlauf auf der GPU rechnen). Eingaben und Ausgaben bleiben
        # auf der CPU; nur der Aufruf von sample() läuft auf dem Gerät. Auf der CPU ist .to() wirkungslos.
        self.device = next(model.parameters()).device

    def setup(self, batches, noise, seed, future, recording):
        inputs = batches["base"][0].inputs
        self.valid, self.mask = inputs.past_valid, inputs.agent_mask
        self.noise = noise[:, future:future + 1]  # [1,1,H,A,2]; sample() verschiebt es selbst aufs Gerät
        return inputs.past_position.detach().clone()

    def run(self, position, off):
        rows = position.shape[0]
        mask = self.mask.expand(rows, -1) if off is None else self.mask.expand(rows, -1) & ~off
        output = self.model.sample(position.to(self.device), self.valid.expand(rows, -1, -1).to(self.device),
                                   mask.to(self.device), horizon=self.horizon, num_samples=1,
                                   initial_noise=self.noise.expand(rows, -1, -1, -1, -1), **self.options)
        return output[:, 0].to(position.device), None


# Auswahl ---------------------------------------------------------------------------------------

def choose(index: int, cohort: np.ndarray, anchor: np.ndarray, partners: dict[int, set[int]], *, samples: int,
           max_targets: int, nearest: int) -> tuple[int, np.ndarray, np.ndarray]:
    """Zukunft k, Zielzeilen und Senderzeilen einer Szene; hängt nur von Szene und ``SEED`` ab."""
    rng = np.random.default_rng([SEED, int(index)])
    future = int(rng.integers(samples))
    targets = np.sort(rng.permutation(cohort)[:max_targets])
    distance = np.linalg.norm(anchor[:, None] - anchor[None], axis=-1)
    np.fill_diagonal(distance, np.inf)
    senders: set[int] = set()
    for row in targets:
        count = len(anchor) - 1 if nearest <= 0 else min(nearest, len(anchor) - 1)
        senders.update(int(value) for value in np.argsort(distance[row], kind="stable")[:count])
        senders.update(partners.get(int(row), ()))
    return future, targets, np.array(sorted(senders), dtype=np.int64)


# Rechnen ---------------------------------------------------------------------------------------

def gradients(adapter: Adapter, position0: torch.Tensor, targets: np.ndarray):
    """Grundlauf mit Gradient: Bahnen [A,F,2], Gewichte [F,i,j] und J [Ausgabe, Ziel, Δx/Δy, Person, Punkt, x/y]."""
    position = position0.clone().requires_grad_(True)
    with torch.enable_grad():
        trajectory, weights = adapter.run(position, None)
        outputs = (trajectory[0].mean(dim=1), trajectory[0][:, -1])
        jacobian = np.zeros((len(OUTPUTS), len(targets), 2, *position0.shape[1:]), np.float32)
        for number, output in enumerate(outputs):
            for slot, row in enumerate(targets):
                for coordinate in range(2):
                    grad = torch.autograd.grad(output[int(row), coordinate], position, retain_graph=True)[0]
                    jacobian[number, slot, coordinate] = grad[0].cpu().numpy()
    return trajectory[0].detach(), None if weights is None else weights[0].detach(), jacobian


@torch.no_grad()
def interventions(adapter: Adapter, position0: torch.Tensor, base: torch.Tensor, targets: np.ndarray,
                  senders: np.ndarray, shifts: tuple[float, ...]) -> dict[str, np.ndarray]:
    """Weglassen und Verschieben jedes Senders; Änderung der Zielbahnen gegen Zeile 0 desselben Stapels."""
    agents = position0.shape[1]
    plan = [(sender, None, None, None) for sender in range(len(senders))]
    plan += [(sender, kind, direction, level) for sender in range(len(senders)) for kind in range(len(SHIFT_KINDS))
             for direction in range(len(DIRECTIONS)) for level in range(len(shifts))]
    chunk = int(max(2, min(96, adapter.budget // max(agents * agents, 1))))
    target_rows = torch.as_tensor(targets, dtype=torch.long)
    size = (len(targets), len(senders))
    grid = (*size, len(SHIFT_KINDS), len(DIRECTIONS), len(shifts))
    out = {"weg_mittel": np.full((*size, 2), np.nan), "weg_ende": np.full((*size, 2), np.nan),
           "weg_norm": np.full(size, np.nan), "weg_max": np.full(size, np.nan),
           "schub_mittel": np.full((*grid, 2), np.nan), "schub_ende": np.full((*grid, 2), np.nan),
           "schub_norm": np.full(grid, np.nan), "schub_max": np.full(grid, np.nan)}
    null = 0.0
    for start in range(0, len(plan), chunk - 1):
        part = plan[start:start + chunk - 1]
        position = position0.expand(len(part) + 1, -1, -1, -1).clone()
        off = torch.zeros((len(part) + 1, agents), dtype=torch.bool)
        for row, (sender, kind, direction, level) in enumerate(part, start=1):
            person = int(senders[sender])
            if kind is None:
                off[row, person] = True
                continue
            step = torch.as_tensor(DIRECTIONS[direction] * shifts[level], dtype=position.dtype)
            if SHIFT_KINDS[kind] == "bahn":
                position[row, person] += step
            else:
                position[row, person, -1] += step
        trajectory, _ = adapter.run(position, off)
        null = max(null, float((trajectory[0] - base).abs().max()))
        delta = (trajectory[1:, target_rows] - trajectory[:1, target_rows]).double().cpu().numpy()  # [n,Z,F,2]
        norm = np.linalg.norm(delta, axis=-1)
        for row, (sender, kind, direction, level) in enumerate(part):
            if kind is None:
                out["weg_mittel"][:, sender], out["weg_ende"][:, sender] = delta[row].mean(1), delta[row][:, -1]
                out["weg_norm"][:, sender], out["weg_max"][:, sender] = norm[row].mean(1), norm[row].max(1)
            else:
                out["schub_mittel"][:, sender, kind, direction, level] = delta[row].mean(1)
                out["schub_ende"][:, sender, kind, direction, level] = delta[row][:, -1]
                out["schub_norm"][:, sender, kind, direction, level] = norm[row].mean(1)
                out["schub_max"][:, sender, kind, direction, level] = norm[row].max(1)
    own = targets[:, None] == senders[None]  # die Zielperson selbst: kein Nachbar
    for key, value in out.items():
        value[own] = np.nan
    out["null_m"] = np.array(null)
    return out


class Explainer:
    def __init__(self, args):
        from spdiff_baseline.evaluate import sampling_options  # noqa: F401  (über den Runner genutzt)

        names = [name for name in MODELS if name in args.modelle]
        if not names or len(names) != len(args.modelle):
            raise SystemExit(f"Unbekanntes Modell; möglich: {', '.join(MODELS)}")
        if "spdiff" in names and len(names) > 1:
            raise SystemExit("SPDiff bitte in einem eigenen Prozess rechnen")
        self.args, self.names = args, names
        self.runner = runner = thinning_run.Runner(SimpleNamespace(
            gruppe="spdiff" if names == ["spdiff"] else "schnell", modelle=names, stride=args.stride,
            max_szenen=args.max_szenen, stufen=[0.0], ziehungen=[1]))
        horizon = runner.settings.future_frames
        self.adapters: dict[str, Adapter] = {}
        for name in names:
            if name in runner.agents:
                self.adapters[name] = AgentAdapter(runner.agents[name], runner.bands, horizon)
                continue
            model = runner.suite.models[SUITE_KEYS[name]]
            if name == "gru":
                self.adapters[name] = GruAdapter(model.handle, horizon)
            elif name == "spdiff":
                self.adapters[name] = SpdiffAdapter(model.handle, runner.spdiff_options(0), horizon)
            else:
                self.adapters[name] = MoFlowAdapter(model.handle, model.kind, SUITE_KEYS[name], horizon)
        for adapter in self.adapters.values():  # abgeleitet wird nur nach den Eingaben, nie nach den Gewichten
            network = adapter.runtime.model if isinstance(adapter, MoFlowAdapter) else adapter.model
            network.requires_grad_(False)
        self.stamp = {
            "format": FORMAT, "stride": args.stride, "max_ziele": args.max_ziele, "naechste": args.naechste,
            "verschiebungen_m": list(args.verschiebungen), "richtungen": DIRECTIONS.tolist(),
            "verschiebungsarten": list(SHIFT_KINDS), "seed": SEED, "variante": int(args.variante),
            "model_seed": MODEL_SEED, "szenen": runner.layout.fingerprint(), "indizes": runner.indices,
            "daten_sha256": runner.stamp["daten_sha256"], "kontakt_m": runner.contact_m,
        }
        self.stamp_id = hashlib.sha256(json.dumps(self.stamp, sort_keys=True).encode()).hexdigest()[:16]

    def selection(self, number: int):
        runner, layout = self.runner, self.runner.layout
        index = int(layout.scenes[number]["index"])
        item = runner.wrapped[index]
        ids = item["agent_ids"].numpy()
        if not bool(item["context_mask"].all()):
            raise ValueError(f"Szene {index}: Datensatzzeilen ohne Kontext")
        rows = layout.rows[number]
        anchor = item["past_traj_original_scale"][:, -1, :2].double().numpy()
        kinds = layout.pair["art"][layout.pair["szene"] == number]
        partners: dict[int, set[int]] = {}
        kind_of: dict[tuple[int, int], int] = {}
        for (first, second), kind in zip(layout.pairs[number], kinds):
            a, b = int(rows[first]), int(rows[second])
            partners.setdefault(a, set()).add(b)
            partners.setdefault(b, set()).add(a)
            kind_of[(a, b)] = kind_of[(b, a)] = int(kind)
        future, targets, senders = choose(index, rows, anchor, partners, samples=20,
                                          max_targets=self.args.max_ziele, nearest=self.args.naechste)
        if self.args.variante:  # Gegenprobe: dieselben Personen, andere Zukunft
            future = int(np.random.default_rng([SEED, index, int(self.args.variante)]).integers(20))
        distance = np.linalg.norm(anchor[targets][:, None] - anchor[senders][None], axis=-1)
        everyone = np.linalg.norm(anchor[targets][:, None] - anchor[None], axis=-1)
        everyone[np.arange(len(targets)), targets] = np.inf
        rank = (everyone[:, :, None] < distance[:, None, :]).sum(1)  # 0 = nächster Nachbar der Zielperson
        encounter = np.array([[kind_of.get((int(t), int(s)), -1) for s in senders] for t in targets], dtype=np.int8)
        encounter = encounter.reshape(len(targets), len(senders))
        return index, item, ids, anchor, future, targets, senders, distance, rank, encounter

    def model_seed(self, index: int) -> int:
        """Wie in allen Vergleichen 42 + Datensatzindex; die Gegenprobe zieht anderes Rauschen."""
        return MODEL_SEED + index + 100_000 * int(self.args.variante)

    def scene(self, number: int, name: str) -> dict[str, np.ndarray]:
        runner, adapter = self.runner, self.adapters[name]
        index, item, ids, anchor, future, targets, senders, distance, rank, encounter = self.selection(number)
        meta = {"stamp": self.stamp_id, "modell": name, "index": index, "aufnahme": str(item["recording_name"]),
                "start_frame": int(runner.layout.scenes[number]["start_frame"]), "personen": int(len(ids)),
                "zukunft": future, "variante": int(self.args.variante), "modell_seed": self.model_seed(index),
                "leer": len(targets) == 0 or len(senders) == 0,
                "checkpoint": runner.stamp["checkpoints"][name]}
        if meta["leer"]:
            return {"meta": np.array(json.dumps(meta))}
        seed, memory = self.model_seed(index), {}
        batches = runner.batches(index, ids)
        official = runner.predict(name, batches, seed, None, memory)  # [K,A,F,2], der normale Vorhersageweg
        position0 = adapter.setup(batches, memory.get(name), seed, future if official.shape[0] > 1 else 0,
                                  str(item["recording_name"]))
        began = time.perf_counter()
        base, weights, jacobian = gradients(adapter, position0, targets)
        seconds = {"gradient": time.perf_counter() - began}
        reference = official[future if official.shape[0] > 1 else 0]
        gap = float(np.abs(base.double().cpu().numpy() - reference).max())
        if gap > BASE_TOLERANCE_M:
            raise ValueError(f"{name}, Szene {index}: Grundlauf weicht um {gap:.2e} m von der normalen Vorhersage ab")
        began = time.perf_counter()
        result = interventions(adapter, position0, base, targets, senders, tuple(self.args.verschiebungen))
        seconds["eingriff"] = time.perf_counter() - began
        valid = item["past_valid_mask"].numpy().astype(bool)
        output = {
            "ziel": targets, "sender": senders, "ziel_id": ids[targets], "sender_id": ids[senders],
            "abstand_m": np.where(targets[:, None] == senders[None], np.nan, distance), "rang": rank,
            "begegnung": encounter, "sender_punkte": valid[senders].sum(1),
            "jacobi": jacobian[:, :, :, senders], "bahn": base.cpu().numpy()[targets].astype(np.float32),
            "anker": anchor[targets], "grundlauf_abweichung_m": np.array(gap),
            "sekunden": np.array([seconds["gradient"], seconds["eingriff"]]),
        }
        output["gewicht"] = (np.full((len(targets), len(senders), base.shape[1]), np.nan, np.float32) if weights is None
                             else weights.cpu().numpy()[:, targets][:, :, senders].transpose(1, 2, 0).astype(np.float32))
        output.update({key: value.astype(np.float32) for key, value in result.items()})
        output["meta"] = np.array(json.dumps(meta))
        return output

    @torch.no_grad()
    def check(self, number: int, name: str) -> dict[str, float]:
        """Weglassen per Maske gegen echtes Streichen aus der Rohszene, an zwei Sendern: größte Abweichung in m."""
        runner, adapter = self.runner, self.adapters[name]
        index, item, ids, _, future, targets, senders, *_ = self.selection(number)
        if len(senders) < 2 or len(targets) == 0:
            return {}
        seed, memory = self.model_seed(index), {}
        batches = runner.batches(index, ids)
        official = runner.predict(name, batches, seed, None, memory)
        k = future if official.shape[0] > 1 else 0
        position0 = adapter.setup(batches, memory.get(name), seed, k, str(item["recording_name"]))
        worst = 0.0
        for person in (int(senders[0]), int(senders[-1])):
            keep = np.setdiff1d(np.arange(len(ids)), [person])
            removed = runner.predict(name, {key: value for key, value in runner.suite.batches_from_raw(
                thinned_raw(runner.raw_scenes[index], ids[keep]), runner.cfg_keys).items()}, seed, keep, memory)[k]
            off = torch.zeros((1, len(ids)), dtype=torch.bool)
            off[0, person] = True
            masked = adapter.run(position0, off)[0][0].double().cpu().numpy()
            # Ego-Agent rechnet hier nur die ersten Schritte (t+1); sonst ist das die ganze Bahn
            worst = max(worst, float(np.abs(masked[keep] - removed[:, :masked.shape[1]]).max()))
        return {"weglassen_maske_gegen_streichen_m": worst}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="H6: Gradient und Gewicht gegen Verschieben und Weglassen (nur val).")
    parser.add_argument("--modelle", nargs="+", required=True, help=f"aus: {', '.join(MODELS)}")
    parser.add_argument("--output-dir", default="outputs/abschluss_20261115/erklaerung")
    parser.add_argument("--stride", type=int, default=6, help="jede n-te val-Szene")
    parser.add_argument("--max-ziele", type=int, default=12, help="Zielpersonen je Szene")
    parser.add_argument("--naechste", type=int, default=6, help="nächste Nachbarn je Zielperson (0 = alle Personen)")
    parser.add_argument("--verschiebungen", type=float, nargs="+", default=list(SHIFTS_M), help="in Metern")
    parser.add_argument("--variante", type=int, default=0,
                        help="0 = Hauptlauf; n > 0 = Gegenprobe mit anderer Rauschziehung und anderer Zukunft "
                             "(eigener Ausgabeordner)")
    parser.add_argument("--teil", default="0/1", help="i/n: dieser Prozess rechnet jede n-te Szene ab der i-ten")
    parser.add_argument("--max-szenen", type=int, help="nur die ersten Szenen (Probelauf)")
    parser.add_argument("--pruefen", type=int, default=1, help="Zahl der Szenen mit Gegenprobe Maske gegen Streichen")
    parser.add_argument("--num-threads", type=int, default=1)
    args = parser.parse_args(argv)
    part, parts = (int(value) for value in args.teil.split("/"))
    if not 0 <= part < parts:
        raise SystemExit("--teil i/n braucht 0 <= i < n")
    torch.set_num_threads(args.num_threads)
    began = time.perf_counter()
    explainer = Explainer(args)
    output = Path(args.output_dir)
    output = output if output.is_absolute() else ROOT / output
    stamp_file = output / "lauf.json"
    output.mkdir(parents=True, exist_ok=True)
    if stamp_file.exists():
        if json.loads(stamp_file.read_text(encoding="utf-8"))["stamp_id"] != explainer.stamp_id:
            raise SystemExit(f"{stamp_file} gehört zu einem Lauf mit anderen Einstellungen; anderen Ausgabeordner wählen")
    else:
        stamp_file.write_text(json.dumps({"stamp_id": explainer.stamp_id, **explainer.stamp}, indent=2,
                                         ensure_ascii=False), encoding="utf-8")
    label = f"[{'+'.join(explainer.names)} {args.teil}]"
    numbers = list(range(len(explainer.runner.indices)))[part::parts]
    print(f"{label} {len(numbers)} Szenen, Modelle geladen in {time.perf_counter() - began:.0f} s", flush=True)
    for name in explainer.names:
        folder = output / "teile" / name
        folder.mkdir(parents=True, exist_ok=True)
        persons = np.array([explainer.runner.layout.scenes[number]["personen"] for number in numbers])
        for number in np.array(numbers)[np.argsort(np.abs(persons - np.median(persons)), kind="stable")][:args.pruefen]:
            print(f"{label} {name} Gegenprobe Szene {explainer.runner.indices[number]}: "
                  f"{json.dumps(explainer.check(int(number), name))}", flush=True)
        done = 0
        for number in numbers:
            index = explainer.runner.indices[number]
            path = folder / f"szene_{index:04d}.npz"
            if path.exists():
                continue
            started = time.perf_counter()
            result = explainer.scene(number, name)
            temporary = path.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, **result)
            temporary.replace(path)
            done += 1
            print(f"{label} {name} Szene {index} in {time.perf_counter() - started:.1f} s; "
                  f"seit Start {(time.perf_counter() - began) / 60:.1f} min", flush=True)
        print(f"{label} {name} fertig: {done} Szenen neu gerechnet", flush=True)


if __name__ == "__main__":
    main()
