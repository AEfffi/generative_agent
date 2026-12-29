"""Prüft den Anschluss von MoFlow-Original an die Nachbarrose mit den fertigen Gewichten (je Netz unter einer Minute).

    .venv/bin/python -m moflow_baseline.check_explain student

Verglichen wird mit Vorhersagen, die den Adapter nicht benutzen: Die veränderte Szene geht als eigene Szene durch
``inputs`` und ``draw``, beim Entfernen ist die Person dort nie vorhanden.
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from . import explain_t1 as e
from .check import require, say
from .predict import draw, inputs, load, solo
from .shared import MODEL_SEED, RUNS, resolve

SCENES = (168, 12, 132)  # 6, 16 und 17 Personen
FUTURE = 7


def alone(net, scene: dict, past, noise, gone: int | None = None):
    """Vorhersage einer veränderten Szene ohne den Adapter: Bahnen ``[n,12,2]`` der Personen in ``rows`` ohne ``gone``."""
    keep = [i for i in range(len(past)) if i != gone]
    rows = [int(i) for i in scene["rows"] if i != gone]
    x_data = inputs(net, past[None, keep], scene["past_valid"][None, keep], torch.tensor([[keep.index(i) for i in rows]]))
    if gone is None:
        torch.manual_seed(MODEL_SEED + scene["index"])  # das eigene Ziehen der Autoren
        futures = draw(net, x_data)
    else:
        with e.fixed_draw(noise):
            futures = draw(net, x_data)
    return rows, futures.reshape(len(rows), 20, 12, 2)[:, FUTURE] + past[rows, -1][:, None]


def check_network(net, scenes: dict) -> None:
    moved = left = slope = 0.0
    kinds = {"vorhergesagt": 0, "nur Umgebung": 0}
    for index in SCENES:
        scene = scenes[index]
        adapter = e.OriginalAdapter(net, scene, FUTURE)
        agents, rows = len(scene["ids"]), scene["rows"].tolist()
        outside = [i for i in range(agents) if i not in rows]
        persons = rows[:2] + outside[:2]
        position = adapter.position.expand(2 * len(persons), -1, -1, -1).clone()
        off = torch.zeros(position.shape[:2], dtype=torch.bool)
        for line, person in enumerate(persons):
            position[line, person, -1] += torch.tensor([0.06, -0.08])
            off[len(persons) + line, person] = True
            kinds["vorhergesagt" if person in rows else "nur Umgebung"] += 1
        result = adapter.run(position, off)[0].detach()
        for line, person in enumerate(persons):
            kept, track = alone(net, scene, position[line], None)
            moved = max(moved, float((result[line, kept] - track).abs().max()))
            noise = adapter.noise if net.phase == "student" else adapter.noise[:, :, [i != person for i in rows]]
            kept, track = alone(net, scene, adapter.position[0], noise, person)
            left = max(left, float((result[len(persons) + line, kept] - track).abs().max()))
    say(f"Verschieben: höchstens {1e6 * moved:.1f} µm neben der eigenständigen Vorhersage")
    say(f"Entfernen:   höchstens {1e6 * left:.1f} µm daneben ({kinds['vorhergesagt']} vorhergesagte Personen, {kinds['nur Umgebung']} nur in der Umgebung)")
    require(max(moved, left) < 1e-5 and min(kinds.values()) > 0, "Eingriff weicht von der eigenständigen Vorhersage ab")

    scene = scenes[SCENES[0]]
    adapter, step = e.OriginalAdapter(net, scene, FUTURE), 0.005
    with e.differentiable():
        _, weights, jacobian = e.t1.gradients_t1(adapter, adapter.position, scene["rows"])
    agents = len(scene["ids"])
    position = adapter.position.expand(4 * agents, -1, -1, -1).clone()
    for person in range(agents):
        for axis in range(2):
            position[4 * person + 2 * axis, person, -1, axis] += step
            position[4 * person + 2 * axis + 1, person, -1, axis] -= step
    track = adapter.run(position, torch.zeros(position.shape[:2], dtype=torch.bool))[0].detach()[:, scene["rows"], 0]
    ratio = ((track[0::2] - track[1::2]) / (2 * step)).reshape(agents, 2, -1, 2).permute(2, 3, 0, 1).numpy()  # [Z,Δ,S,xy]
    exact = jacobian[:, :, :, -1]
    slope = float(np.linalg.norm(ratio - exact) / np.linalg.norm(exact))
    say(f"Gradient:    {100 * slope:.2f} % neben dem Differenzenquotienten mit ±5 mm")
    require(slope < 0.03 and np.abs(exact).max() > 1e-4, "Gradient passt nicht zu kleinen Verschiebungen")
    check_attention(net, adapter, weights)


def check_attention(net, adapter, weights) -> None:
    """Die abgelesenen Gewichte ergeben, wieder in die Schicht eingesetzt, genau deren Ausgabe."""
    network, seen = net.model.model, {}
    encoder = network.context_encoder
    layers = {"Encoder": encoder.agent_social_encoder.transformer_encoder.layers[0], "Decoder": network.motion_decoder.self_attn_A[-1]}
    def keep(name):
        def hook(module, args, out):  # gibt nichts zurück, sonst würde es die Ausgabe der Schicht ersetzen
            seen.setdefault(name, (args[0].detach(), out.detach()))
        return hook

    hooks = [layer.register_forward_hook(keep(name)) for name, layer in layers.items()]
    with torch.enable_grad(), e.differentiable():
        adapter._predict(adapter.position.clone().requires_grad_(True), torch.tensor([-1]))
    for hook in hooks:
        hook.remove()
    for name, layer in layers.items():
        x, out = seen[name]
        require(not layer.norm_first, "Post-Norm erwartet")
        mixed, attention = layer.self_attn(x, x, x, need_weights=True, average_attn_weights=False)
        z = layer.norm1(x + mixed)
        again = layer.norm2(z + layer.linear2(layer.activation(layer.linear1(z))))
        gap = float((again - out).abs().max())
        require(gap < 1e-4, f"{name}: Schicht nicht nachgerechnet ({gap:.1e})")
        require(torch.allclose(attention.sum(-1), torch.ones(()), atol=1e-5), f"{name}: Gewichte summieren sich nicht zu eins")
        if name == "Encoder":
            require(attention[0].mean(0).shape == weights[0].shape and torch.allclose(attention[0].mean(0), weights[0], atol=1e-6), "Encoder: anderes Gewicht als im Lauf")
        say(f"Attention:   {name} nachgerechnet (größte Abweichung {gap:.1e}), {attention.shape[1]} Köpfe, {attention.shape[-1]} Personen")


def check_base(net, scenes: dict, limit: int) -> None:
    """Der Grundlauf trifft die für die Auswertung gespeicherten Bahnen."""
    gaps = []
    for index in sorted(scenes)[::max(1, len(scenes) // limit)]:
        path = resolve(e.TRACKS) / f"szene_{index:04d}.npz"
        if path.exists() and len(scenes[index]["rows"]):
            adapter = e.OriginalAdapter(net, scenes[index], FUTURE)
            off = torch.zeros(adapter.position.shape[:2], dtype=torch.bool)
            with np.load(path) as file:
                stored = file[e.NAMES[net.phase]][FUTURE]
            gaps.append(float(np.abs(adapter.run(adapter.position, off)[0][0, scenes[index]["rows"]].detach().numpy() - stored).max()))
    say(f"Grundlauf:   höchstens {1e6 * max(gaps):.1f} µm neben den gespeicherten Bahnen ({len(gaps)} Szenen)")
    require(max(gaps) < e.t1.BASE_TOLERANCE_M and len(gaps) >= 10, "Grundlauf weicht ab")


def check_solo(net, scenes: dict) -> None:
    """Solo-MoFlow: Kein Nachbar ändert die Vorhersage, auch wenn er um einen Meter verschoben wird."""
    pairs = 0
    for index in SCENES:
        past, valid = scenes[index]["past"], scenes[index]["past_valid"]
        torch.manual_seed(0)
        base = solo(net, past, valid)
        for person in range(len(past)):
            moved = past.clone()
            moved[person, -1] += torch.tensor([0.6, -0.8])
            torch.manual_seed(0)
            other = solo(net, moved, valid)
            rest = [i for i in range(len(past)) if i != person]
            require(torch.equal(other[rest], base[rest]) and not torch.equal(other[person], base[person]), "Solo-MoFlow reagiert auf einen Nachbarn")
            pairs += len(rest)
    say(f"Solo-MoFlow: {pairs} Paare, Reaktion auf jeden Nachbarn genau null, auf die eigene Verschiebung nicht")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Prüft den Anschluss von MoFlow-Original an die Nachbarrose.")
    parser.add_argument("phase", choices=("teacher", "student", "solo"))
    own = parser.parse_args(argv)
    e.prepare_process()
    e.verify_original()
    e.check_packages()
    torch.set_num_threads(1)
    scenes = {scene["index"]: scene for scene in e.read_scenes(resolve(e.DATA_DIR) / "bi2009_val.pkl")}
    net = load(resolve(RUNS), "solo" if own.phase == "solo" else "scene", "student" if own.phase == "solo" else own.phase)
    net.model.requires_grad_(False)
    if own.phase == "solo":
        check_solo(net, scenes)
        return
    check_network(net, scenes)
    check_base(net, scenes, 60 if own.phase == "student" else 25)
    say("alles in Ordnung")


if __name__ == "__main__":
    main()
