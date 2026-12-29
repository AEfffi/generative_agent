"""Nachbarrosen von MoFlow-Original im ersten vorhergesagten Schritt, auf denselben Fällen wie bei unseren Modellen.

    .venv/bin/python -m moflow_baseline.explain_t1 --phase teacher --teil 0/3

Szenen, Zielpersonen, Nachbarn, feste Zukunft, Startwert und Richtungen stehen in den Dateien des Laufs unserer Modelle
(``REFERENCE``). Gerechnet wird nur die Weite der Arbeit, 10 cm; 30 und 50 cm würden den Lauf verdreifachen. Eingriffe und
Gradient rechnen dessen Funktionen ``interventions`` und ``gradients_t1``, gezogen wird mit den Funktionen der Autoren
(``predict.draw``). Neu ist nur der Adapter dazwischen:

* Rauschen: das der normalen Vorhersage (Startwert je Szene), bei jedem Eingriff dasselbe. Der Grundlauf muss die für die
  Auswertung gespeicherten Bahnen treffen.
* Weglassen: Der Autorencode kennt keine Maske für Personen. Der Nachbar wird deshalb wirklich gestrichen, aus der
  Umgebung und, wenn er selbst vorhergesagt wird, mit seinem Rauschen auch aus dem Decoder.
* Gradient: dieselben Ziehfunktionen ohne ihre ``no_grad``-Hülle.
* Attention: ``gewicht`` = erste Schicht des Kontext-Encoders, Mittel über die Köpfe (Hauptlesart, wie bei Ego-MoFlow).
  Daneben ``gewicht_decoder`` = Attention zwischen den Personen im letzten Decoder-Block (nur er wirkt), beim Teacher
  über die 10 Schritte gemittelt, und ``gewicht_rollout`` = Attention Rollout über die 6 Encoder-Schichten.

Solo-MoFlow braucht keinen Lauf: Das Netz bekommt nur die Person selbst. Regeln: ``docs/Auftrag_Baselines_Nachbaranalyse_2026-12-26.md``.
"""
from __future__ import annotations

import argparse
import json
import time
from contextlib import contextmanager
from unittest import mock

import numpy as np
import torch

from .data import read_scenes
from .network import ORIGINAL, FlowMatcher
from .predict import draw, inputs, load
from .run import DATA_DIR, prepare_process, verify_original
from .shared import MODEL_SEED, RUNS, best, resolve, sha256, shown

from model_comparison import explain_t1_run as t1  # noqa: E402  erst nach dem Autorencode laden

REFERENCE = "outputs/abschluss_20261115/nachbarrose_t1_punkt"  # Lauf unserer Modelle, legt alle Fälle fest
TRACKS = "outputs/moflow_baseline/auswertung_val/bahnen"  # gespeicherte Vorhersagen für den Abgleich
OUTPUT = "outputs/moflow_baseline/nachbarrose_t1_punkt"
SHIFTS = (0.1,)
NAMES = {"teacher": "original_teacher", "student": "original_student"}


def check_packages() -> None:
    """Netz und Ziehen müssen aus dem Autorencode kommen, nicht aus dem gleichnamigen ``moflow_official``."""
    import sys

    for name in ("models.flow_matching", "models.imle", "models.backbone_eth_ucy", "models.motion_decoder.mtr_decoder",
                 "utils.normalization", "trainer.denoising_model_trainers", "trainer.imle_trainers", "data.dataloader_eth_ucy"):
        if not str(sys.modules[name].__file__).startswith(str(ORIGINAL)):
            raise RuntimeError(f"{name} kommt nicht aus dem Autorencode")


@contextmanager
def fixed_draw(noise: torch.Tensor):
    """Die einzige Rauschziehung der Vorhersage gibt genau ``noise`` zurück."""
    original, calls = torch.randn, []

    def fixed(size, device=None):
        if tuple(int(n) for n in size) != tuple(noise.shape):
            raise RuntimeError(f"Rauschen der Form {tuple(size)} statt {tuple(noise.shape)}")
        calls.append(1)
        return noise.clone()

    torch.randn = fixed
    try:
        yield
    finally:
        torch.randn = original
    if len(calls) != 1:
        raise RuntimeError(f"Eine Rauschziehung erwartet, gezählt {len(calls)}")


BARE = {name: getattr(FlowMatcher, name).__wrapped__ for name in ("sample", "bwd_sample_t")}


def differentiable():
    """Ziehen des Teachers ohne ``no_grad`` und ``inference_mode``; die Rechnung selbst bleibt die der Autoren."""
    return mock.patch.multiple(FlowMatcher, **BARE)


class OriginalAdapter:
    """``run(position [B,A,8,2], off [B,A])`` -> Bahnen ``[B,A,12,2]`` der festen Zukunft und Gewichte ``[B,1,i,j]``.

    Je Zeile fehlt höchstens eine Person. Personen ohne Vorhersage (nur Umgebung) stehen im Ergebnis auf null.
    """

    budget = 40_000  # Stapelzeilen mal Personen², wie bei unserem Student (immer alle 20 Vorschläge)

    def __init__(self, net, scene: dict, future: int):
        self.net, self.valid, self.rows, self.future = net, scene["past_valid"], torch.from_numpy(scene["rows"]), future
        self.position = scene["past"][None].clone()
        network = net.model.model
        size = ((1, 20, len(self.rows), network.model_cfg.MODEL_OUT_DIM) if net.phase == "teacher"
                else (1, 1, network.dim))
        torch.manual_seed(MODEL_SEED + scene["index"])  # wie predict.predict_scene
        self.noise = torch.randn(size)
        self.extra: dict[str, torch.Tensor] = {}

    def run(self, position, off):
        gone = torch.full((len(position),), -1) if off is None else torch.where(off.any(1), off.int().argmax(1), -1)
        if off is not None and int(off.sum(1).max()) > 1:
            raise ValueError("Höchstens eine Person je Zeile weglassen")
        out = position.new_zeros((*position.shape[:2], 12, 2))
        predicted = torch.isin(gone, self.rows)
        for group in (gone < 0, predicted, (gone >= 0) & ~predicted):  # gleiche Personenzahl je Stapel
            lines = torch.nonzero(group)[:, 0]
            if len(lines):
                chosen, track = self._predict(position[lines], gone[lines])
                out[lines[:, None], chosen] = track
        if off is None:
            return out, self._weights(position)
        return out, None

    def _predict(self, position, gone):
        """Vorhergesagte Personen ``[b,n]`` und ihre Bahnen ``[b,n,12,2]``, wenn je Zeile Person ``gone`` fehlt."""
        everyone = torch.arange(position.shape[1])
        keep = torch.stack([everyone[everyone != g] for g in gone])
        chosen = torch.stack([self.rows[self.rows != g] for g in gone])
        line = torch.arange(len(gone))[:, None]
        x_data = inputs(self.net, position[line, keep], self.valid[keep], chosen - ((gone[:, None] >= 0) & (chosen > gone[:, None])).long())
        if self.net.phase == "teacher":
            noise = torch.stack([self.noise[0][:, self.rows != g] for g in gone])
        else:
            noise = self.noise.expand(len(gone), -1, -1)
        with fixed_draw(noise):
            futures = draw(self.net, x_data)[:, self.future]
        return chosen, futures.reshape(*chosen.shape, 12, 2) + position[line, chosen, -1][:, :, None]

    @torch.no_grad()
    def _weights(self, position):
        """Attention des Grundlaufs, aus den Eingaben der Schichten nachgerechnet (Post-Norm: Eingabe = Query, Key, Value)."""
        network, seen = self.net.model.model, {}
        encoder = network.context_encoder
        layers = [*encoder.agent_social_encoder.transformer_encoder.layers, *encoder.transformer_encoder.layers]
        watched = {**{f"encoder_{i}": layer for i, layer in enumerate(layers)}, "decoder": network.motion_decoder.self_attn_A[-1]}
        hooks = [layer.register_forward_pre_hook(lambda module, args, name=name: seen.setdefault(name, []).append(args[0].detach()))
                 for name, layer in watched.items()]
        try:
            with torch.enable_grad(), differentiable():  # ohne die verkürzte Rechnung von PyTorch, die Schichten überspringt
                self._predict(position.detach().clone().requires_grad_(True), torch.tensor([-1]))
        finally:
            for hook in hooks:
                hook.remove()

        def attention(name, values):  # [Zeile, i, j], Mittel über die Köpfe
            return watched[name].self_attn(values, values, values, need_weights=True, average_attn_weights=True)[1]

        agents = position.shape[1]
        maps = [attention(f"encoder_{i}", seen[f"encoder_{i}"][0])[0] for i in range(len(layers))]
        rollout = torch.eye(agents)
        for value in maps:
            rollout = (0.5 * value + 0.5 * torch.eye(agents)) @ rollout
        decoder = torch.zeros((agents, agents))
        decoder[self.rows[:, None], self.rows] = torch.stack([attention("decoder", x)[self.future] for x in seen["decoder"]]).mean(0)
        self.extra = {"gewicht_decoder": decoder, "gewicht_rollout": rollout}
        return maps[0][None, None]


def explain_scene(net, scene: dict, reference: dict, stamp: dict, stored: dict) -> dict[str, np.ndarray]:
    """Eine Szene im Dateiformat von ``explain_t1_run`` (dieselben Felder, dazu zwei weitere Lesarten der Attention)."""
    old = json.loads(str(reference["meta"]))
    targets, senders, future = reference["ziel"], reference["sender"], int(old["zukunft"])
    if old["modell_seed"] != MODEL_SEED + scene["index"] or old["start_frame"] != scene["start_frame"]:
        raise ValueError(f"Szene {scene['index']}: andere Szene oder anderer Startwert als im Lauf unserer Modelle")
    valid = scene["past_valid"].numpy()
    if not (np.array_equal(valid, reference["gueltig"]) and np.array_equal(scene["ids"][senders], reference["sender_id"])
            and np.array_equal(scene["past"].numpy()[valid], reference["beobachtet"][valid])
            and np.isin(targets, scene["rows"]).all()):
        raise ValueError(f"Szene {scene['index']}: Personen oder Orte weichen vom Lauf unserer Modelle ab")
    adapter = OriginalAdapter(net, scene, future)
    began = time.perf_counter()
    with differentiable():
        base, weights, jacobian = t1.gradients_t1(adapter, adapter.position, targets)
    seconds = [time.perf_counter() - began]
    gap = float(np.abs(base.numpy()[scene["rows"]] - stored[NAMES[net.phase]][future]).max())
    if gap > t1.BASE_TOLERANCE_M:
        raise ValueError(f"Szene {scene['index']}: Grundlauf weicht um {gap:.2e} m von der gespeicherten Vorhersage ab")
    began = time.perf_counter()
    result = t1.interventions(adapter, adapter.position, base, targets, senders, np.asarray(stamp["richtungen"]),
                              SHIFTS, stamp["verschiebungsart"])
    seconds.append(time.perf_counter() - began)

    def cut(matrix):  # [i,j] -> [Ziel, Sender, 1]: ein Gewicht für alle zwölf Schritte
        return matrix.numpy()[targets][:, senders, None].astype(np.float32)

    same = ("ziel", "sender", "ziel_id", "sender_id", "abstand_m", "rang", "begegnung", "sender_punkte", "anker", "beobachtet", "gueltig")
    return {**{key: reference[key] for key in same}, "jacobi": jacobian[:, :, senders], "bahn": base.numpy()[targets].astype(np.float32),
            "grundlauf_abweichung_m": np.array(gap), "sekunden": np.array(seconds), "gewicht": cut(weights[0]),
            **{key: cut(value) for key, value in adapter.extra.items()}, **result}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Nachbarrosen von MoFlow-Original bei t+1 (nur Validierungssatz).")
    parser.add_argument("--phase", choices=tuple(NAMES), required=True)
    parser.add_argument("--teil", default="0/1", help="i/n: dieser Prozess rechnet den i-ten von n Teilen")
    parser.add_argument("--szenen", type=int, nargs="+", help="nur diese Szenen (Probe)")
    parser.add_argument("--output-dir", default=OUTPUT)
    parser.add_argument("--runs", default=RUNS)
    own = parser.parse_args(argv)
    part, parts = (int(value) for value in own.teil.split("/"))
    prepare_process()
    verify_original()
    check_packages()
    torch.set_num_threads(1)
    runs, name = resolve(own.runs), NAMES[own.phase]
    net = load(runs, "scene", own.phase)
    net.model.requires_grad_(False)  # abgeleitet wird nur nach den Eingaben
    checkpoint = best(runs, "scene", own.phase)
    checkpoint = {"pfad": shown(checkpoint), "sha256": sha256(checkpoint)}
    reference, output = resolve(REFERENCE), resolve(own.output_dir)
    stamp = json.loads((reference / "lauf.json").read_text(encoding="utf-8"))
    folder = output / "teile" / name
    folder.mkdir(parents=True, exist_ok=True)
    if stamp["verschiebungen_m"][0] != SHIFTS[0]:
        raise SystemExit("Die erste Weite des Laufs unserer Modelle muss 10 cm sein")
    settings = {"grundlage": REFERENCE, "stempel_der_grundlage": stamp["stamp_id"], "verschiebungen_m": list(SHIFTS),
                "sonst": "Szenen, Zielpersonen, Nachbarn, Zukunft, Startwert, Richtungen wie in der Grundlage"}
    (output / "lauf.json").write_text(json.dumps(settings, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    scenes = {scene["index"]: scene for scene in read_scenes(resolve(DATA_DIR) / "bi2009_val.pkl")}
    persons = [len(scenes[index]["ids"]) if index in scenes else 0 for index in stamp["indizes"]]
    indices = [stamp["indizes"][number] for number in t1.assign(persons, part, parts)]
    if own.szenen:
        indices = [index for index in indices if index in own.szenen]
    began = time.perf_counter()
    for done, index in enumerate(indices, 1):
        path = folder / f"szene_{index:04d}.npz"
        if path.exists():
            continue
        with np.load(reference / "teile" / "student" / path.name) as file:
            old = {key: file[key] for key in file.files}
        meta = {**json.loads(str(old["meta"])), "modell": name, "checkpoint": checkpoint, "rechner": t1.machine(),
                "verschiebungen_m": list(SHIFTS)}
        meta.pop("abgleich", None)
        started, result = time.perf_counter(), {}
        if not meta["leer"]:
            with np.load(resolve(TRACKS) / path.name) as file:
                stored = {name: file[name]}
            result = explain_scene(net, scenes[index], old, stamp, stored)
        temporary = path.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **result, meta=np.array(json.dumps(meta)))
        temporary.replace(path)
        note = "ohne Zielperson" if meta["leer"] else (f"{meta['personen']} Personen, Grundlauf {1e6 * float(result['grundlauf_abweichung_m']):.1f} µm, "
                                                      f"Nullzeile {1e6 * float(result['null_m']):.1f} µm")
        print(f"[{name} {own.teil}] {done}/{len(indices)} Szene {index} in {time.perf_counter() - started:.0f} s ({note}), "
              f"seit Start {(time.perf_counter() - began) / 60:.1f} min", flush=True)
    print(f"[{name} {own.teil}] fertig", flush=True)


if __name__ == "__main__":
    main()
