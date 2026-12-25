"""Verlustbausteine für gemeinsame Szenen, alles in Metern.

Die Bahnen liegen wie im MoFlow-Teacher relativ zum eigenen Anker vor
(``[B,K,A,T,2]``, Anker = letzter beobachteter Punkt). Die Funktionen importieren
nichts aus ``moflow_official`` und lassen sich einzeln prüfen.
"""

from __future__ import annotations

import torch

# Wie im alten Kollisionsterm (``moflow_official/models/trajectory_losses.py``): Proben kurz
# vor und nach der engsten Stelle geben auch bei exakt symmetrischen Kreuzungen einen
# Gradienten; die Probe nach der Begegnung zählt mehr.
PROBE_SHARE = 0.25
PROBE_BEFORE = 0.25
PROBE_AFTER = 0.75


def _check_trajectory(relative: torch.Tensor) -> None:
    if relative.ndim != 5 or relative.shape[-1] != 2:
        raise ValueError(f"Bahnen brauchen die Form [B,K,A,T,2], nicht {tuple(relative.shape)}")


def pair_segment_distances(relative, anchor_abs, *, probe_m=None, eps=1e-9):
    """Engster Abstand je Paar und Abschnitt bei gleichzeitiger linearer Bewegung.

    Abschnitte: Anker → Punkt 1 → … → Punkt T. Rückgabe ``[B,K,A,A,T]`` in beiden
    Reihenfolgen (Diagonale bedeutungslos). Mit ``probe_m`` zusätzlich die Abstände
    kurz vor und nach der engsten Stelle.
    """
    _check_trajectory(relative)
    absolute = relative + anchor_abs[:, None, :, None]
    first = anchor_abs[:, None, :, None].expand(-1, relative.shape[1], -1, 1, -1)
    start = torch.cat((first, absolute[..., :-1, :]), dim=-2)
    rel_start = start[:, :, :, None] - start[:, :, None, :]
    rel_delta = (absolute[:, :, :, None] - absolute[:, :, None, :]) - rel_start
    delta_sq = rel_delta.square().sum(-1).clamp_min(eps)
    fraction = (-(rel_start * rel_delta).sum(-1) / delta_sq).clamp(0.0, 1.0)

    def distance_at(value):
        return ((rel_start + value[..., None] * rel_delta).square().sum(-1) + eps).sqrt()

    closest = distance_at(fraction)
    if probe_m is None:
        return closest
    step = (0.5 * probe_m / delta_sq.sqrt()).clamp(max=0.1).detach()
    center = fraction.detach()
    return (closest, distance_at((center - step).clamp(0.0, 1.0)),
            distance_at((center + step).clamp(0.0, 1.0)))


def _anchor_distance(anchor_abs, eps=1e-9):
    return ((anchor_abs[:, :, None] - anchor_abs[:, None, :]).square().sum(-1) + eps).sqrt()


def _hinge(distance, clearance, radius):
    return torch.relu((clearance - distance) / radius).square()


def person_collision_penalty(relative, anchor_abs, prediction_mask, *, hard_radius_m, soft_radius_m,
                             soft_weight, ignore_preexisting=True, eps=1e-9):
    """Strafe je Person und Zukunft ``[B,K,A]``: Summe über alle Partner und Abschnitte.

    Harte Grenze ``hard_radius_m`` (aus den Daten: 1-%-Quantil des nächsten Nachbarn),
    dazu die weiche Grenze ``soft_radius_m`` mit dem kleinen Gewicht ``soft_weight``.
    Waren zwei Personen am Anker schon näher, zählt nur weitere Annäherung. Jede Person
    trägt ihre eigenen Verletzungen voll; der alte Term teilte durch alle Paar-Abschnitte
    der Szene und wurde dadurch in dichten Szenen praktisch wirkungslos.
    """
    _check_trajectory(relative)
    batch, _, agents, _, _ = relative.shape
    if tuple(anchor_abs.shape) != (batch, agents, 2) or tuple(prediction_mask.shape) != (batch, agents):
        raise ValueError("Anker [B,A,2] und Maske [B,A] passen nicht zu den Bahnen")
    hard, soft = float(hard_radius_m), float(soft_radius_m)
    if not 0.0 < hard <= soft:
        raise ValueError("Es muss 0 < harte Grenze <= weiche Grenze gelten")
    anchor = torch.nan_to_num(anchor_abs.to(device=relative.device, dtype=relative.dtype))
    mask = prediction_mask.to(device=relative.device, dtype=torch.bool)
    closest, before, after = pair_segment_distances(torch.nan_to_num(relative), anchor, probe_m=soft, eps=eps)
    start = _anchor_distance(anchor, eps)

    def violation(radius):
        clearance = torch.full_like(start, radius)
        if ignore_preexisting:
            clearance = torch.minimum(clearance, start)
        clearance = clearance[:, None, :, :, None]
        probe = PROBE_BEFORE * _hinge(before, clearance, radius) + PROBE_AFTER * _hinge(after, clearance, radius)
        return _hinge(closest, clearance, radius) + PROBE_SHARE * probe

    total = violation(hard)
    if soft_weight:
        total = total + float(soft_weight) * violation(soft)
    eye = torch.eye(agents, dtype=torch.bool, device=relative.device)
    pair = mask[:, :, None] & mask[:, None, :] & ~eye
    total = torch.where(pair[:, None, :, :, None], total, torch.zeros_like(total))
    return total.sum(dim=(-1, -2))


def _wall_parts(relative, anchor_abs, walls):
    """Absolute Punkte, Wandspalten und Maske „Punkt im Wandbereich“ für die Wandfunktionen."""
    _check_trajectory(relative)
    batch, _, agents, _, _ = relative.shape
    if tuple(anchor_abs.shape) != (batch, agents, 2) or tuple(walls.shape) != (batch, 6):
        raise ValueError("Anker [B,A,2] und Wände [B,6] passen nicht zu den Bahnen")
    anchor = torch.nan_to_num(anchor_abs.to(device=relative.device, dtype=relative.dtype))
    walls = walls.to(device=relative.device, dtype=relative.dtype)
    known_row = torch.isfinite(walls).all(-1)
    # Szenen ohne Wand bekommen harmlose Platzhalter (Abstände ungleich 0): Sonst entstünden
    # dort NaN, die trotz Maske über den Gradienten ins ganze Modell liefen.
    placeholder = torch.tensor([0.0, 0.0, 0.0, 1.0, 2.0, 3.0], device=walls.device, dtype=walls.dtype)
    walls = torch.where(known_row[:, None], walls, placeholder)
    absolute = torch.nan_to_num(relative) + anchor[:, None, :, None]
    column = [walls[:, index] for index in range(6)]
    x_min, x_max, wall_low, edge_low, edge_high, wall_high = (value[:, None, None, None] for value in column)
    known = known_row[:, None, None, None]
    x = absolute[..., 0].detach()
    inside = known & (x >= x_min) & (x <= x_max)
    anchor_x = anchor[..., 0][:, None, :, None]
    anchor_inside = known & (anchor_x >= x_min) & (anchor_x <= x_max)
    return absolute, anchor, (x_min, x_max, wall_low, edge_low, edge_high, wall_high), inside, anchor_inside


def wall_penalty(relative, anchor_abs, prediction_mask, walls):
    """Wandstrafe je Person und Zukunft ``[B,K,A]``: Summe über die Zukunftspunkte.

    ``walls`` ``[B,6]`` wie ``walls.WALL_COLUMNS``, NaN = keine Wand. Bestraft wird jeder Punkt
    im Wandbereich, der weiter nach außen liegt als die Randlinie echter Menschen, quadratisch
    und so skaliert, dass ein Punkt genau auf der Wandlinie 1 kostet (dahinter mehr). Stand die
    Person am Anker schon jenseits der Randlinie, zählt nur der Weg weiter nach außen.
    """
    absolute, anchor, columns, inside, anchor_inside = _wall_parts(relative, anchor_abs, walls)
    _, _, wall_low, edge_low, edge_high, wall_high = columns
    mask = prediction_mask.to(device=relative.device, dtype=torch.bool)
    if tuple(mask.shape) != tuple(anchor.shape[:2]):
        raise ValueError("Maske [B,A] passt nicht zu den Bahnen")
    y = absolute[..., 1]
    anchor_y = anchor[..., 1][:, None, :, None]
    limit_low = torch.where(anchor_inside, torch.minimum(edge_low, anchor_y), edge_low)
    limit_high = torch.where(anchor_inside, torch.maximum(edge_high, anchor_y), edge_high)
    low = torch.relu((limit_low - y) / (edge_low - wall_low)).square()
    high = torch.relu((y - limit_high) / (wall_high - edge_high)).square()
    total = torch.where(inside, low + high, torch.zeros_like(y))
    return torch.where(mask[:, None, :, None], total, torch.zeros_like(total)).sum(-1)


@torch.no_grad()
def wall_crossing(relative, anchor_abs, cohort, walls):
    """Treffer ``[B,K,A]``: ein Zukunftspunkt im Wandbereich liegt hinter einer Wandlinie.

    Personen, deren Anker schon im Wandbereich hinter einer Wand liegt, zählen nicht.
    """
    absolute, anchor, columns, inside, anchor_inside = _wall_parts(relative, anchor_abs, walls)
    _, _, wall_low, _, _, wall_high = columns
    y = absolute[..., 1]
    behind = inside & ((y < wall_low) | (y > wall_high))
    anchor_y = anchor[..., 1][:, None, :, None]
    already = anchor_inside & ((anchor_y < wall_low) | (anchor_y > wall_high))
    usable = cohort.to(device=relative.device, dtype=torch.bool)[:, None, :] & ~already[..., 0]
    return behind.any(-1) & usable


@torch.no_grad()
def person_contact(relative, anchor_abs, cohort, threshold_m):
    """Treffer ``[B,K,A]``: Person kommt einem Partner aus ``cohort`` näher als ``threshold_m``.

    Wie Messung A (``model_comparison/real_distances.py``): engster Abstand über alle
    Abschnitte ab dem Anker; Paare, die am Anker schon so nah waren, zählen nicht.
    """
    closest = pair_segment_distances(relative, anchor_abs, eps=1e-12).amin(-1)
    start = (anchor_abs[:, :, None] - anchor_abs[:, None, :]).norm(dim=-1)
    eye = torch.eye(cohort.shape[-1], dtype=torch.bool, device=cohort.device)
    usable = cohort[:, :, None] & cohort[:, None, :] & ~eye & (start >= threshold_m)
    return ((closest < threshold_m) & usable[:, None]).any(-1)


def _mean_off_diagonal(values):
    """Mittel über k ≠ k' der beiden letzten Achsen."""
    modes = values.shape[-1]
    off = ~torch.eye(modes, dtype=torch.bool, device=values.device)
    return values[..., off].mean(-1)


def scene_energy_score(prediction, target, point_mask, eps=1e-6):
    """Energy-Score je Szene ``[B]`` über die K gemeinsamen Zukünfte.

    Norm: Wurzel aus dem mittleren Quadratabstand über alle gültigen Personen-Zeitpunkte
    der Szene, also eine nur skalierte euklidische Norm; der Score bleibt damit strikt
    eigentlich. Erster Teil: jede einzelne Zukunft nah an der echten Szene. Zweiter Teil:
    die Zukünfte streuen untereinander so stark, wie es die echte Unsicherheit verlangt.
    """
    _check_trajectory(prediction)
    batch, modes = prediction.shape[:2]
    weight = point_mask.to(prediction.dtype)[:, None, :, :, None]
    count = point_mask.sum(dim=(-1, -2)).to(prediction.dtype).clamp_min(1)
    error = ((prediction - target[:, None]) * weight).square().sum(dim=(-1, -2, -3))
    accuracy = (error / count[:, None] + eps).sqrt().mean(-1)
    if modes < 2:
        return accuracy
    flat = (prediction * weight).reshape(batch, modes, -1)
    spread_sq = (flat[:, :, None] - flat[:, None]).square().sum(-1)
    spread = (spread_sq / count[:, None, None] + eps).sqrt()
    return accuracy - 0.5 * _mean_off_diagonal(spread)


def kinematic_series(relative, previous_rel, dt, order):
    """Geschwindigkeit (``order=1``) oder Beschleunigung (``order=2``) je Zukunftsschritt.

    Grundlage sind Vorpunkt (relativ zum Anker), Anker (0) und die T Zukunftspunkte, die
    Folge hat also genau T Werte; der erste hängt nur über Punkt 1 von der Vorhersage ab.
    """
    zeros = torch.zeros_like(relative[..., :1, :])
    path = torch.cat((previous_rel[..., None, :], zeros, relative), dim=-2)
    if order == 1:
        return torch.diff(path[..., 1:, :], dim=-2) / dt
    if order == 2:
        return torch.diff(path, n=2, dim=-2) / dt ** 2
    raise ValueError("order muss 1 (Geschwindigkeit) oder 2 (Beschleunigung) sein")


def kinematic_energy_score(prediction, target, previous_rel, person_mask, *, dt, order=2, eps=1e-6):
    """Energy-Score der Geschwindigkeits- oder Beschleunigungsfolge je Person.

    Gemittelt über die Personen in ``person_mask`` (vollständige Zukunft und Vorpunkt).
    Die echte Folge enthält Messrauschen; der Term bekommt daher nur ein kleines Gewicht.
    """
    _check_trajectory(prediction)
    batch, modes, agents, steps, _ = prediction.shape
    predicted = kinematic_series(prediction, previous_rel[:, None].expand(batch, modes, agents, 2), dt, order)
    real = kinematic_series(target, previous_rel, dt, order)
    accuracy = ((predicted - real[:, None]).square().sum(dim=(-1, -2)) / steps + eps).sqrt().mean(1)
    score = accuracy
    if modes >= 2:
        flat = predicted.permute(0, 2, 1, 3, 4).reshape(batch, agents, modes, steps * 2)
        spread = ((flat[:, :, :, None] - flat[:, :, None]).square().sum(-1) / steps + eps).sqrt()
        score = accuracy - 0.5 * _mean_off_diagonal(spread)
    weight = person_mask.to(prediction.dtype)
    return (score * weight).sum() / weight.sum().clamp_min(1)


def anchor_nearest_neighbour(scenes) -> torch.Tensor:
    """Abstand jeder Kontextperson zum nächsten Nachbarn am Anker [m].

    Dieselbe Größe wie ``model_comparison.dataset_card.nearest_neighbour_distances``; ihr
    1-%-Quantil ist die harte Kontaktgrenze (``nn_p1``).
    """
    chunks = []
    for scene in scenes:
        position = scene["past_traj_original_scale"][scene["context_mask"]][:, -1, :2]
        if len(position) < 2:
            continue
        distance = torch.cdist(position, position)
        distance.fill_diagonal_(float("inf"))
        chunks.append(distance.min(dim=1).values)
    return torch.cat(chunks) if chunks else torch.zeros(0)


@torch.no_grad()
def causal_pair_weights(past_original, future_valid, *, dt, bandwidth_m, radius_m, past_valid=None):
    """D3 (28.11.): Paargewichte je Zukunftsschritt, nur aus der Vergangenheit (konstante Geschwindigkeit).

    ``past_original``: ``[B,A,P,6]`` wie ``past_traj_original_scale`` (Kanäle 0:2 Lage in Metern,
    4:6 Geschwindigkeit in m/s). ``future_valid``: ``[B,A,F]``, bekannte Zukunftspunkte.
    Jede Person läuft vom Anker mit ihrer letzten Geschwindigkeit weiter; zwei Personen bekommen im
    Schritt f das Gewicht exp(−d²/(2·Breite²)), wenn beide Punkte bekannt sind und ihr Abstand d dort
    höchstens ``radius_m`` ist, sonst 0. Weder die echte noch die vorhergesagte Zukunft geht ein.
    Rückgabe ``[B,F,A,A]``: symmetrisch, Diagonale 0, alle Werte ≥ 0.
    """
    if past_original.ndim != 4 or past_original.shape[-1] < 6:
        raise ValueError(f"past_original braucht die Form [B,A,P,6], nicht {tuple(past_original.shape)}")
    if future_valid.ndim != 3 or tuple(future_valid.shape[:2]) != tuple(past_original.shape[:2]):
        raise ValueError(f"future_valid braucht die Form [B,A,F] passend zu {tuple(past_original.shape[:2])}, "
                         f"nicht {tuple(future_valid.shape)}")
    for name, value in (("dt", dt), ("bandwidth_m", bandwidth_m), ("radius_m", radius_m)):
        if not (float(value) > 0 and float(value) < float("inf")):
            raise ValueError(f"{name} muss endlich und positiv sein, nicht {value}")
    device = future_valid.device
    agents, steps = int(future_valid.shape[1]), int(future_valid.shape[2])
    anchor = torch.nan_to_num(past_original[:, :, -1, :2].to(device=device, dtype=torch.float32))
    vel = torch.nan_to_num(past_original[:, :, -1, 4:6].to(device=device, dtype=torch.float32))
    if past_valid is not None and past_valid.shape[-1] >= 2:
        vel_ok = past_valid.to(device=device, dtype=torch.bool)[:, :, -2:].all(dim=-1)
        vel = torch.where(vel_ok[..., None], vel, torch.zeros_like(vel))
    times = torch.arange(1, steps + 1, device=device, dtype=torch.float32) * float(dt)
    pos_cvm = anchor[:, None, :, :] + times[None, :, None, None] * vel[:, None, :, :]  # [B,F,A,2]
    # Genaue Abstände statt der Matrixform |x|² + |y|² − 2xy (die rundet bei großen Lagen und kleinen Abständen).
    dist = torch.cdist(pos_cvm, pos_cvm, compute_mode="donot_use_mm_for_euclid_dist")  # [B,F,A,A]
    valid_bf = future_valid.to(dtype=torch.bool).transpose(1, 2)  # [B,F,A]
    eye = torch.eye(agents, dtype=torch.bool, device=device)[None, None]
    pair_ok = valid_bf[:, :, :, None] & valid_bf[:, :, None, :] & ~eye & (dist <= float(radius_m))
    weights = torch.where(pair_ok, torch.exp(-0.5 * (dist / float(bandwidth_m)).square()), torch.zeros_like(dist))
    return 0.5 * (weights + weights.transpose(-1, -2))  # exakt symmetrisch, auch auf der GPU


def weighted_relative_error(diff, pair_weights, *, eps=1e-12):
    """D3 (28.11.): gewichteter mittlerer quadrierter Fehler der Paar-Relativvektoren je Szene und Ziehung [m²].

    ``diff``: ``[B,D,A,F,2]`` Vorhersage minus echte Bahn, außerhalb der bekannten Punkte 0.
    ``pair_weights``: ``[B,F,A,A]`` aus ``causal_pair_weights``. Wert je (Szene, Ziehung):
    Σ_f Σ_i≠j W·‖e_i − e_j‖² / Σ_f Σ_i≠j W, ohne Paare 0. Gerechnet über die Laplace-Form
    2·(Σ_i Grad_i·‖e_i‖² − Σ_i ⟨e_i, (W e)_i⟩) auf um das Gradmittel zentrierten Fehlern: Das ändert weder
    Wert noch Gradient (gleicher Versatz aller Personen fällt aus jeder Differenz heraus), vermeidet aber
    Auslöschung in float32 und braucht kein ``[N,A,A,F,2]``. Rückgabe ``[B,D]``.
    """
    if diff.ndim != 5 or diff.shape[-1] != 2:
        raise ValueError(f"diff braucht die Form [B,D,A,F,2], nicht {tuple(diff.shape)}")
    batch, draws, agents, steps, _ = diff.shape
    if tuple(pair_weights.shape) != (batch, steps, agents, agents):
        raise ValueError(f"pair_weights braucht die Form {(batch, steps, agents, agents)}, "
                         f"nicht {tuple(pair_weights.shape)}")
    W = pair_weights.to(device=diff.device, dtype=diff.dtype)  # [B,F,A,A]
    deg = W.sum(dim=-1)  # [B,F,A]
    deg_step = deg.sum(dim=-1)  # [B,F]
    denom = deg_step.sum(dim=-1)  # [B]
    e = diff.permute(0, 3, 2, 1, 4)  # [B,F,A,D,2]
    e_bar = (deg[:, :, :, None, None] * e).sum(dim=2, keepdim=True) / deg_step[:, :, None, None, None].clamp_min(eps)
    e_c = e - e_bar
    We = torch.bmm(W.reshape(batch * steps, agents, agents),
                   e_c.reshape(batch * steps, agents, draws * 2)).reshape(batch, steps, agents, draws, 2)
    term_diag = (deg[:, :, :, None] * e_c.square().sum(dim=-1)).sum(dim=(1, 2))  # [B,D]
    term_cross = (e_c * We).sum(dim=-1).sum(dim=(1, 2))  # [B,D]
    numer = (2.0 * (term_diag - term_cross)).clamp_min(0.0)
    has_pairs = denom > eps
    return torch.where(has_pairs[:, None], numer / denom[:, None].clamp_min(eps), torch.zeros_like(numer))


__all__ = [
    "anchor_nearest_neighbour", "causal_pair_weights", "kinematic_energy_score", "kinematic_series",
    "pair_segment_distances", "person_collision_penalty", "person_contact", "scene_energy_score",
    "wall_crossing", "wall_penalty", "weighted_relative_error",
]
