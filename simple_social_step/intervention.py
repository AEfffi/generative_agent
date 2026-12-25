"""Nachbarwirkung in Schritt h: Gate-Eingriff j->i und Rohpositionsgradienten.

Der Eingriff schaltet *nur* den lokalen Nachrichtenpfad sender -> receiver im
gewaehlten physischen Schritt h ab (Gate am Nachrichtenausgang, Nenner fest).
Frueher im Hidden State gespeicherte Information ueber j bleibt erhalten,
ebenso Pfade ueber andere Personen. Das ist weder eine vollstaendige Entfernung
des Nachbareinflusses noch ein Nachweis menschlicher Kausalitaet.

Kommandozeile (Pilotbilder aus der Validierung)::

    .venv/bin/python -m simple_social_step.intervention \
        --checkpoint outputs/simple_social_step/pilot/checkpoint_best.pt --split val --step 3
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .common import load_checkpoint, now_iso, project_path, resolve_device, write_json
from .data import DataSettings, SceneInputs, build_split, collate_scenes, loader_config, _WithRecording
from .model import SceneState, SocialGRU, edge_gate


@dataclass
class GateEffect:
    step: int
    batch_index: int
    receiver: int
    sender: int
    direct_vector_m: np.ndarray  # [2] Aenderung der Verschiebung in Schritt h
    direct_cm: float
    steps: list[int]  # h .. horizon
    receiver_divergence_m: np.ndarray  # [T'] |Eingriff - Original| fuer i
    max_other_divergence_m: np.ndarray  # [T'] groesste Abweichung anderer Personen
    original_positions: np.ndarray  # [A,T',2]
    intervened_positions: np.ndarray  # [A,T',2]
    snapshot_position: np.ndarray  # [A,2] Zustand unmittelbar vor h
    distance_m: float  # |x_j - x_i| unmittelbar vor h
    pair_weight: float  # w_ij in Schritt h

    def to_json(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "receiver": self.receiver,
            "sender": self.sender,
            "direct_vector_cm": (self.direct_vector_m * 100).tolist(),
            "direct_cm": self.direct_cm,
            "steps": self.steps,
            "receiver_divergence_cm": (self.receiver_divergence_m * 100).tolist(),
            "max_other_divergence_cm": (self.max_other_divergence_m * 100).tolist(),
            "distance_m": self.distance_m,
            "pair_weight": self.pair_weight,
        }


@torch.no_grad()
def state_before_step(model: SocialGRU, inputs: SceneInputs, step_h: int) -> SceneState:
    """Freier Rollout bis unmittelbar vor Schritt h (h 1-basiert)."""
    if step_h < 1:
        raise ValueError("step_h ist 1-basiert")
    state = model.encode_history(inputs.past_position, inputs.past_valid, inputs.agent_mask)
    if step_h > 1:
        state = model.continue_rollout(state, inputs.agent_mask, step_h - 1).final_state
    return state


@torch.no_grad()
def gate_effect(
    model: SocialGRU,
    inputs: SceneInputs,
    batch_index: int,
    receiver: int,
    sender: int,
    step_h: int,
    horizon: int = 12,
    snapshot: SceneState | None = None,
) -> GateEffect:
    """Original gegen einmalig abgeschaltete Kante sender -> receiver in Schritt h."""
    if snapshot is None:
        snapshot = state_before_step(model, inputs, step_h)
    if snapshot.step != step_h - 1:
        raise ValueError("Snapshot gehoert nicht zu Schritt h")
    mask = inputs.agent_mask
    batch_size, num_agents, _ = snapshot.position.shape
    original = model.continue_rollout(
        snapshot.clone(), mask, horizon, return_trace=True, trace_pairs=True
    )
    gate = edge_gate(
        batch_size, num_agents, batch_index, receiver, sender,
        device=snapshot.position.device, dtype=snapshot.position.dtype,
    )
    intervened = model.continue_rollout(snapshot.clone(), mask, horizon, gates={step_h: gate})

    b = batch_index
    direct = (intervened.displacements[b, receiver, 0] - original.displacements[b, receiver, 0])
    divergence = (intervened.positions[b] - original.positions[b]).norm(dim=-1)  # [A,T']
    valid = mask[b].bool().clone()
    others = valid.clone()
    others[receiver] = False
    other_divergence = (
        divergence[others].max(dim=0).values if bool(others.any())
        else torch.zeros_like(divergence[receiver])
    )
    weight = original.trace[0]["pair_weight"]
    return GateEffect(
        step=int(step_h),
        batch_index=b,
        receiver=int(receiver),
        sender=int(sender),
        direct_vector_m=direct.cpu().numpy(),
        direct_cm=float(direct.norm() * 100),
        steps=list(range(step_h, horizon + 1)),
        receiver_divergence_m=divergence[receiver].cpu().numpy(),
        max_other_divergence_m=other_divergence.cpu().numpy(),
        original_positions=original.positions[b].cpu().numpy(),
        intervened_positions=intervened.positions[b].cpu().numpy(),
        snapshot_position=snapshot.position[b].cpu().numpy(),
        distance_m=float((snapshot.position[b, sender] - snapshot.position[b, receiver]).norm()),
        pair_weight=float(weight[b, receiver, sender]) if weight is not None else 0.0,
    )


@torch.no_grad()
def direct_effect_matrix(
    model: SocialGRU, state: SceneState, agent_mask: torch.Tensor, batch_index: int = 0
) -> torch.Tensor:
    """Direkte Effekte aller Kanten j->i im naechsten Schritt: [A_i, A_j, 2] (Meter).

    Pro Sender j wird die ganze Spalte g[:, j] abgeschaltet. Weil im
    simultanen Update die Verschiebung von i in diesem Schritt nur von der
    eigenen Nachricht abhaengt, ist das fuer jeden Empfaenger i exakt der
    Einzelkanten-Effekt von j->i.
    """
    batch_size, num_agents, _ = state.position.shape
    mask = agent_mask.bool()
    base = model.step(state, mask).displacement[batch_index]
    effects = torch.zeros((num_agents, num_agents, 2), device=state.position.device)
    for sender in torch.nonzero(mask[batch_index]).flatten().tolist():
        gate = torch.ones(
            (batch_size, num_agents, num_agents),
            device=state.position.device, dtype=state.position.dtype,
        )
        gate[batch_index, :, sender] = 0.0
        changed = model.step(state, mask, gate=gate).displacement[batch_index]
        effects[:, sender] = changed - base
    effects[torch.arange(num_agents), torch.arange(num_agents)] = 0.0
    effects = effects * mask[batch_index][:, None, None] * mask[batch_index][None, :, None]
    return effects


def local_position_jacobian(
    model: SocialGRU,
    state: SceneState,
    agent_mask: torch.Tensor,
    batch_index: int,
    receiver: int,
) -> torch.Tensor:
    """d Verschiebung_i(Schritt) / d Position_j (Zustand davor): [A, 2_aus, 2_ein].

    Partielle Ableitung nach den aktuellen Rohpositionen bei festgehaltener
    Geschwindigkeit und festgehaltenen Hidden States (lokaler Schrittpfad).
    Einheit Meter pro Meter, gerichtet und nicht normiert.
    """
    position = state.position.detach().clone().requires_grad_(True)
    local = SceneState(
        position=position,
        velocity=state.velocity.detach(),
        velocity_known=state.velocity_known,
        hidden=state.hidden.detach(),
        step=state.step,
    )
    displacement = model.step(local, agent_mask).displacement[batch_index, receiver]
    rows = [
        torch.autograd.grad(displacement[component], position, retain_graph=component == 0)[0][
            batch_index
        ]
        for component in range(2)
    ]
    return torch.stack(rows, dim=1)


def past_position_gradient(
    model: SocialGRU,
    inputs: SceneInputs,
    batch_index: int,
    receiver: int,
    step_h: int,
    component: int,
) -> torch.Tensor:
    """d Verschiebung_i(h)[component] / d beobachtete Rohposition: [A, P, 2].

    Voller Rechenweg: Merkmalsbildung, Normierung, History-GRU, freier Rollout
    bis h und Distanzgewichtung sind differenzierbar. Unbeobachtete Punkte sind
    keine Eingabe und erhalten exakt 0.
    """
    past = inputs.past_position.detach().clone().requires_grad_(True)
    output = model.rollout(past, inputs.past_valid, inputs.agent_mask, horizon=step_h)
    target = output.displacements[batch_index, receiver, step_h - 1, component]
    gradient = torch.autograd.grad(target, past)[0][batch_index]
    return gradient * inputs.past_valid[batch_index][..., None].to(gradient.dtype)


# ---------------------------------------------------------------------- #
# Beobachtungsbasierte Auswahl fuer Pilotbilder
# ---------------------------------------------------------------------- #
def select_scene_and_receiver(
    dataset, near_radius_m: float = 1.5, min_targets: int = 5
) -> tuple[int, int, dict[str, Any]]:
    """Szene/Empfaenger nur aus der Beobachtung am Anker waehlen.

    Kriterium: Zielperson mit den meisten anderen Personen innerhalb
    ``near_radius_m`` am Anker; Gleichstand -> mehr Personen innerhalb 3 m,
    dann kleinerer Datensatzindex und kleinere Personenkennung. Keine Nutzung
    der Zukunft und keiner Modellfehler.
    """
    best: tuple | None = None
    for index, scene in enumerate(dataset.scenes):
        target = scene["target_mask"]
        if int(target.sum()) < min_targets:
            continue
        anchor = scene["past_traj_original_scale"][:, -1, :2]
        distance = torch.cdist(anchor, anchor)
        distance.fill_diagonal_(float("inf"))
        near = (distance < near_radius_m).sum(dim=1)
        wide = (distance < 3.0).sum(dim=1)
        for agent in torch.nonzero(target).flatten().tolist():
            key = (int(near[agent]), int(wide[agent]), -index, -int(scene["agent_ids"][agent]))
            if best is None or key > best[0]:
                best = (key, index, agent)
    if best is None:
        raise ValueError("keine Szene erfuellt das Auswahlkriterium")
    key, index, agent = best
    return index, agent, {
        "criterion": (
            f"Zielperson mit den meisten Personen innerhalb {near_radius_m} m am Anker "
            f"(Szenen mit mindestens {min_targets} Zielpersonen); nur Beobachtung"
        ),
        "neighbours_within_radius": key[0],
        "neighbours_within_3m": key[1],
    }


def select_oncoming_pair(
    dataset,
    step_h: int,
    dt: float,
    max_lateral_m: float = 0.6,
    max_cosine: float = -0.5,
    min_speed_mps: float = 0.3,
    window_steps: int = 2,
) -> tuple[int, int, int, dict[str, Any]] | None:
    """Frontale Begegnung kurz nach Schritt h, nur aus der Beobachtung am Anker.

    Empfaenger i: Zielperson mit bekannter Geschwindigkeit. Sender j: Person,
    die i entgegenkommt (Kosinus der Geschwindigkeiten < ``max_cosine``), vor
    i liegt und seitlich hoechstens ``max_lateral_m`` versetzt ist. Die
    voraussichtliche Begegnungszeit (Abstand in Laufrichtung / Annaeherungs-
    geschwindigkeit, Constant-Velocity-Schaetzung aus den letzten beiden
    beobachteten Punkten) muss in [h*dt, (h+window_steps)*dt] liegen.
    Ausgewaehlt wird das Paar mit dem kleinsten seitlichen Versatz; bei
    Gleichstand der kleinere Datensatzindex. Keine Zukunft, kein Modellfehler.
    """
    lower, upper = step_h * dt, (step_h + window_steps) * dt
    best: tuple | None = None
    for index, scene in enumerate(dataset.scenes):
        past = scene["past_traj_original_scale"][..., :2]
        valid = scene["past_valid_mask"]
        known = valid[:, -1] & valid[:, -2]
        position = past[:, -1]
        velocity = (past[:, -1] - past[:, -2]) / dt
        speed = velocity.norm(dim=-1)
        usable = known & (speed > min_speed_mps)
        for receiver in torch.nonzero(scene["target_mask"] & usable).flatten().tolist():
            heading = velocity[receiver] / speed[receiver]
            for sender in torch.nonzero(usable).flatten().tolist():
                if sender == receiver:
                    continue
                cosine = float(velocity[sender] @ heading / speed[sender])
                if cosine >= max_cosine:
                    continue
                offset = position[sender] - position[receiver]
                along = float(offset @ heading)
                lateral = abs(float(offset[0] * heading[1] - offset[1] * heading[0]))
                closing = float((velocity[receiver] - velocity[sender]) @ heading)
                if along <= 0 or closing <= 0 or lateral > max_lateral_m:
                    continue
                encounter = along / closing
                if not lower <= encounter <= upper:
                    continue
                key = (-lateral, -index)
                if best is None or key > best[0]:
                    best = (key, index, receiver, sender, along, lateral, encounter, cosine)
    if best is None:
        return None
    _, index, receiver, sender, along, lateral, encounter, cosine = best
    return index, receiver, sender, {
        "criterion": (
            "Frontale Begegnung aus der Beobachtung am Anker: entgegenkommende Person "
            f"(Kosinus < {max_cosine}) vor der Zielperson, seitlicher Versatz <= {max_lateral_m} m, "
            f"geschaetzte Begegnung {lower:.1f}-{upper:.1f} s nach dem Anker; kleinster Versatz"
        ),
        "gap_along_m": along,
        "lateral_offset_m": lateral,
        "estimated_encounter_s": encounter,
        "velocity_cosine": cosine,
    }


def _single_scene(dataset, index: int, device: torch.device):
    batch = collate_scenes([_WithRecording(dataset, [index])[0]])
    return batch, batch.inputs.to(device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--step", type=int, default=3, help="physischer Schritt h (1..12)")
    parser.add_argument("--scene-index", type=int, default=None, help="Datensatzindex; Standard: Kriterium")
    parser.add_argument("--receiver", type=int, default=None, help="Personenslot in der Szene")
    parser.add_argument("--sender", type=int, default=None, help="Standard: aus dem Kriterium")
    parser.add_argument(
        "--selection",
        choices=("oncoming", "dense"),
        default="oncoming",
        help="oncoming: frontale Begegnung; dense: dichteste Umgebung (Sender = groesster Effekt)",
    )
    parser.add_argument("--aggregate-scenes", type=int, default=60)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    device = resolve_device(args.device)
    model, payload = load_checkpoint(args.checkpoint, device)
    settings = payload["settings"]
    data_settings = DataSettings.from_dict(settings["data"])
    dataset = build_split(data_settings, args.split, loader_config(data_settings))
    horizon = int(data_settings.future_frames)
    step_h = int(args.step)
    if not 1 <= step_h <= horizon:
        raise ValueError(f"--step muss in 1..{horizon} liegen")
    output_dir = (
        project_path(args.output_dir) if args.output_dir
        else project_path(args.checkpoint).parent / f"intervention_{args.split}_h{step_h}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    criterion_sender = None
    if args.scene_index is not None and args.receiver is not None:
        scene_index, receiver = args.scene_index, args.receiver
        selection = {"criterion": "manuell vorgegeben"}
    else:
        found = None
        if args.selection == "oncoming":
            found = select_oncoming_pair(dataset, step_h, float(data_settings.dt))
        if found is not None:
            scene_index, receiver, criterion_sender, selection = found
        else:
            scene_index, receiver, selection = select_scene_and_receiver(dataset)
    batch, inputs = _single_scene(dataset, scene_index, device)
    snapshot = state_before_step(model, inputs, step_h)
    matrix = direct_effect_matrix(model, snapshot, inputs.agent_mask, 0)
    receiver_row = matrix[receiver]  # [A,2]
    magnitudes = receiver_row.norm(dim=-1) * 100
    distances = (snapshot.position[0] - snapshot.position[0, receiver]).norm(dim=-1)
    valid = inputs.agent_mask[0].clone()
    valid[receiver] = False
    ranking = sorted(
        (
            {
                "sender": int(j),
                "agent_id": int(batch.meta.agent_ids[0, j]),
                "direct_cm": float(magnitudes[j]),
                "direct_vector_cm": (receiver_row[j] * 100).tolist(),
                "distance_m": float(distances[j]),
            }
            for j in torch.nonzero(valid).flatten().tolist()
        ),
        key=lambda item: -item["direct_cm"],
    )
    if args.sender is not None:
        sender = int(args.sender)
        sender_rule = "manuell vorgegeben"
    elif criterion_sender is not None:
        sender = int(criterion_sender)
        sender_rule = "entgegenkommende Person aus dem Beobachtungskriterium (nicht nach Effekt gewaehlt)"
    else:
        sender = ranking[0]["sender"]
        sender_rule = (
            "Nachbar mit dem groessten direkten Effekt unter allen Sendern dieser Szene "
            "(modellbasierte Auswahl, nicht repraesentativ)"
        )
    nearest = min(ranking, key=lambda item: item["distance_m"])["sender"]
    effects = {
        "selected": gate_effect(model, inputs, 0, receiver, sender, step_h, horizon, snapshot),
    }
    if nearest != sender:
        effects["nearest"] = gate_effect(model, inputs, 0, receiver, nearest, step_h, horizon, snapshot)

    jacobian = local_position_jacobian(model, snapshot, inputs.agent_mask, 0, receiver)
    past_gradient = torch.stack(
        [past_position_gradient(model, inputs, 0, receiver, step_h, c) for c in range(2)], dim=0
    )  # [2_aus, A, P, 2_ein]

    with torch.no_grad():
        full = model.rollout(inputs.past_position, inputs.past_valid, inputs.agent_mask, horizon)
    np.savez_compressed(
        output_dir / "intervention.npz",
        past_position=inputs.past_position[0].cpu().numpy(),
        past_valid=inputs.past_valid[0].cpu().numpy(),
        agent_mask=inputs.agent_mask[0].cpu().numpy(),
        future_position=batch.targets.future_position[0].numpy(),
        future_valid=batch.targets.future_valid[0].numpy(),
        target_mask=batch.targets.target_mask[0].numpy(),
        free_rollout=full.positions[0].cpu().numpy(),
        original_positions=effects["selected"].original_positions,
        intervened_positions=effects["selected"].intervened_positions,
        snapshot_position=effects["selected"].snapshot_position,
        direct_effect_matrix_m=matrix.cpu().numpy(),
        local_jacobian=jacobian.detach().cpu().numpy(),
        past_gradient=past_gradient.detach().cpu().numpy(),
    )

    aggregate = aggregate_direct_effects(
        model, dataset, step_h, device, max_scenes=args.aggregate_scenes
    )
    with (output_dir / "direct_effects_by_distance.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset_index", "receiver", "sender", "receiver_is_target", "distance_m", "direct_cm"])
        writer.writerows(aggregate)

    report = {
        "created": now_iso(),
        "checkpoint": str(project_path(args.checkpoint)),
        "checkpoint_update": payload.get("update"),
        "run_label": payload.get("run_label"),
        "split": args.split,
        "dataset_index": scene_index,
        "scene_id": batch.meta.scene_id[0],
        "recording_name": batch.meta.recording_name[0],
        "start_frame": batch.meta.start_frame[0],
        "receiver": receiver,
        "receiver_agent_id": int(batch.meta.agent_ids[0, receiver]),
        "sender": sender,
        "sender_agent_id": int(batch.meta.agent_ids[0, sender]),
        "step_h": step_h,
        "step_time_s": round(step_h * data_settings.dt, 3),
        "scene_selection": selection,
        "sender_selection": sender_rule,
        "effects": {name: effect.to_json() for name, effect in effects.items()},
        "sender_rank_by_direct_effect": next(
            rank for rank, item in enumerate(ranking, start=1) if item["sender"] == sender
        ),
        "sender_ranking": ranking,
        "local_jacobian_note": (
            "d Verschiebung_i(h) / d Position_j unmittelbar vor h, Geschwindigkeit und "
            "Hidden States festgehalten; [Sender, Ausgabe x/y, Eingabe x/y], Meter/Meter"
        ),
        "past_gradient_note": (
            "d Verschiebung_i(h)[x bzw. y] / d beobachtete Rohposition [Ausgabe, Person, "
            "Zeit, x/y], voller Rechenweg; ungueltige Punkte exakt 0"
        ),
        "aggregate": {
            "scenes": min(args.aggregate_scenes, len(dataset)),
            "pairs": len(aggregate),
            "file": "direct_effects_by_distance.csv",
        },
        "interpretation_limits": [
            "Das Gate entfernt nur den lokalen Nachrichtenpfad j->i in Schritt h.",
            "Information ueber j im Hidden State und Pfade ueber andere Personen bleiben.",
            "Kein Nachweis menschlicher Kausalitaet; Aussage ueber dieses Modell.",
        ],
    }
    write_json(output_dir / "intervention.json", report)
    print(
        f"Szene {scene_index} ({batch.meta.recording_name[0]}, Frame {batch.meta.start_frame[0]}), "
        f"Empfaenger {receiver}, Sender {sender}, h={step_h}: direkter Effekt "
        f"{effects['selected'].direct_cm:.2f} cm, Abweichung bei 4.8 s "
        f"{effects['selected'].receiver_divergence_m[-1] * 100:.2f} cm -> {output_dir}"
    )


@torch.no_grad()
def aggregate_direct_effects(
    model: SocialGRU, dataset, step_h: int, device: torch.device, max_scenes: int = 60
) -> list[tuple]:
    """Direkte Effekte aller Kanten in Schritt h fuer eine feste Szenenauswahl.

    Szenen: jede ``len/max_scenes``-te Szene in Datensatzreihenfolge
    (gleichmaessig, nicht nach Ergebnis ausgewaehlt).
    """
    count = min(int(max_scenes), len(dataset))
    indices = np.linspace(0, len(dataset) - 1, count).round().astype(int).tolist()
    rows: list[tuple] = []
    for index in indices:
        batch, inputs = _single_scene(dataset, index, device)
        state = state_before_step(model, inputs, step_h)
        matrix = direct_effect_matrix(model, state, inputs.agent_mask, 0)
        distance = torch.cdist(state.position[0], state.position[0])
        mask = inputs.agent_mask[0]
        target = batch.targets.target_mask[0]
        for receiver in torch.nonzero(mask).flatten().tolist():
            for sender in torch.nonzero(mask).flatten().tolist():
                if receiver == sender:
                    continue
                rows.append(
                    (
                        index,
                        receiver,
                        sender,
                        int(bool(target[receiver])),
                        round(float(distance[receiver, sender]), 4),
                        round(float(matrix[receiver, sender].norm() * 100), 5),
                    )
                )
    return rows


if __name__ == "__main__":
    main()
