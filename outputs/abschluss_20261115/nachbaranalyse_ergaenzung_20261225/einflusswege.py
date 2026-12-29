"""Rein lesend, nur val: Auf welchem Weg wirkt ein Nachbar im MoFlow-Student auf den ersten vorhergesagten Schritt?

Ein Nachbar j wird wie in der Nachbaranalyse um 10 cm verschoben (nur der letzte Ort). Danach wird im ersten Schritt des
Decoders jeweils nur EIN Weg mit den veränderten Werten gerechnet, alle anderen behalten die Werte ohne Verschiebung:
  attention  nur Nachbar j als Sender in der abgelesenen Attention (Reichweite 4 m)
  vorher     nur der eigene Plan der Zielperson (dorthin gelangt j über Encoder und Planblock, beide ohne Reichweite)
  mittel     nur Schwerpunkt der Szene und Mittel der Zustände aller Personen
  dritte     nur die Pläne der übrigen Personen, die als Sender in der Attention stehen
"alles" muss die gespeicherte Rose ergeben (Abweichung wird je Szene ausgegeben).

    PYTHONPATH=.:src .venv/bin/python -B -W ignore outputs/abschluss_20261115/nachbaranalyse_ergaenzung_20261225/einflusswege.py alle 0,6,12,18

Vier der 24 Richtungen (0, 90, 180, 270 Grad), 58 Szenen, etwa 2,5 min. Schreibt wege_alle.npy in diesen Ordner.
"""
import json, math, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch
from model_comparison import explain_t1_run as t1
from model_comparison.explain_run import FixedNoise
from model_comparison.gradient_window import normalized_past, past_features

ROOT = Path("."); OUT = Path(__file__).resolve().parent; torch.set_num_threads(3); T0 = time.time()
STORE = ROOT / "outputs/abschluss_20261115/nachbarrose_t1_punkt/teile/student"
SCENES = [int(p.stem[-4:]) for p in sorted(STORE.glob("szene_*.npz")) if len(np.load(p, allow_pickle=True).files) > 1] if sys.argv[1] == "alle" else [int(a) for a in sys.argv[1].split(",")]; DIRS = [int(a) for a in sys.argv[2].split(",")]
run = t1.Explainer(SimpleNamespace(modelle=["student"], stride=6, max_ziele=12, naechste=6, max_szenen=None, nur_stempel=False, device="cpu", richtungen=24,
                                   verschiebungen=[.1], verschiebungsart="punkt", referenz="", streng=False))
adapter = run.adapters["student"]; model = adapter.runtime.model; dec = adapter.decoder; cfg = adapter.runtime.cfg; D = dec.dim
assert dec.use_scene_center and dec.use_scene_hidden and dec.hierarchical_local_residual and not dec.local_pair_attention
print("geladen", round(time.time() - T0), "s, Reichweite", dec.social_radius, "m", flush=True)


def until_decoder(position):
    """Alles bis zum Decoder rechnen: Plan je Person [R,A,D] (gewählte Zukunft), letzter Ort und Geschwindigkeit."""
    rows = len(position); batch = adapter.batch; valid = batch["past_valid_mask"].bool().expand(rows, -1, -1)
    features = past_features(position, valid, float(cfg.target_dt))
    data = {k: (v.expand(rows, *v.shape[1:]) if torch.is_tensor(v) and v.ndim >= 1 and v.shape[0] == 1 else v) for k, v in batch.items()}
    data["past_traj_original_scale"] = features; data["past_traj"] = normalized_past(features, valid, cfg.past_traj_min, cfg.past_traj_max)
    seen = {}

    def stop(query, time_emb=None, prediction_mask=None, *, anchor_abs=None, initial_velocity=None, social_edge_mask=None, **_):
        assert social_edge_mask is None
        seen.update(plan=dec.plan_encoder(query, time_emb, prediction_mask=prediction_mask)[:, adapter.future], pos=anchor_abs, vel=initial_velocity, mask=prediction_mask)
        n, k, a, _d = query.shape
        return query.new_zeros((n, k, a, dec.future_frames, 2)), query
    old = dec.forward; dec.forward = stop
    try:
        with FixedNoise(adapter.noise):
            model(data, num_to_gen=1)
    finally:
        dec.forward = old
    return seen["plan"], seen["pos"], seen["vel"], seen["mask"]


def message(recv, send, pos_r, pos_s, vel_r, vel_s, mask, own):
    """Attention wie JointAutoregressiveDecoder._social_message, aber Empfänger und Sender getrennt; ``own`` = Werte der Person selbst."""
    q, k, v = dec.social_query(recv), dec.social_key(send), dec.social_value(send)
    logits = torch.einsum("nid,njd->nij", q, k)
    ko, vo = dec.social_key(own), dec.social_value(own); eye = torch.eye(recv.shape[1], dtype=torch.bool)[None]
    logits = torch.where(eye, (q * ko).sum(-1)[:, :, None].expand_as(logits), logits) / math.sqrt(D)
    rel, rv = pos_s[:, None] - pos_r[:, :, None], vel_s[:, None] - vel_r[:, :, None]
    rel, rv = rel.masked_fill(eye[..., None], 0), rv.masked_fill(eye[..., None], 0)
    dist = (rel.square().sum(-1, keepdim=True) + 1e-12).sqrt(); w = dec.pair_bias.weight[0]
    bias = (rel * w[:2]).sum(-1) + (rv * w[2:4]).sum(-1) + dist.squeeze(-1) * w[4] + dec.pair_bias.bias[0]
    speed = rv.square().sum(-1, keepdim=True).clamp_min(1e-6); dot = (rel * rv).sum(-1, keepdim=True)
    ttc = (-dot / speed).clamp(0.0, dec.ttc_horizon); close = ((rel + ttc * rv).square().sum(-1, keepdim=True) + 1e-12).sqrt()
    if dec.use_ttc_pair_features:
        bias = bias + dec.ttc_pair_bias(torch.cat((-dot / dist.clamp_min(1e-6), ttc / dec.ttc_horizon, close), -1)).squeeze(-1)
    logits = logits + bias; valid = mask[:, :, None] & mask[:, None, :]
    pair = (valid & (dist.squeeze(-1) <= dec.social_radius)) | (valid & eye)
    logits = logits.masked_fill(~pair, -torch.finfo(logits.dtype).max); weight = torch.softmax(logits, -1)
    weight = torch.where(pair, weight, torch.zeros_like(weight)); weight = weight / weight.sum(-1, keepdim=True).clamp_min(1e-12)
    out = torch.einsum("nij,njd->nid", weight.masked_fill(eye, 0), v) + torch.diagonal(weight, dim1=1, dim2=2)[..., None] * vo
    return dec.social_output(out).masked_fill(~mask[..., None], 0), weight


def state(pos, vel, center, mask):
    return dec.state_encoder(torch.cat((pos - center[:, None], vel), -1)).masked_fill(~mask[..., None], 0)


def mean(x, mask):
    return (x * mask[..., None]).sum(1) / mask.sum(1).clamp_min(1)[:, None]


def finish(plan, st, msg, vel, mask, hbar=None):
    step = dec.step_embedding.weight[0].view(1, 1, D).expand_as(plan)
    hidden = dec.rollout_cell(torch.cat((plan, st, msg, step), -1).reshape(-1, 4 * D), plan.reshape(-1, D)).reshape(plan.shape).masked_fill(~mask[..., None], 0)
    own_mean = mean(hidden, mask); use = own_mean if hbar is None else hbar; wide = use[:, None].expand_as(hidden)
    g = dec.max_acceleration * torch.tanh(dec.global_acceleration_head(torch.cat((plan, wide), -1)))
    l = dec.local_residual_max_acceleration * torch.tanh(dec.local_residual_head(torch.cat((hidden - wide, st, msg), -1)))
    acc = dec.max_acceleration * torch.tanh((g + l) / dec.max_acceleration)
    return dec.target_dt * (vel + dec.target_dt * acc), own_mean


@torch.no_grad()
def paths(p0, x0, v0, m0, p1, x1, v1, sender):
    """Antwort [R,A,2] je Weg; Zeile r hat Nachbar sender[r] verschoben. *0 ohne, *1 mit Verschiebung."""
    R, A = len(p1), p1.shape[1]; e = lambda x: x.expand(R, *x.shape[1:]); p0, x0, v0, mask = e(p0), e(x0), e(v0), e(m0)
    step = dec.step_embedding.weight[0].view(1, 1, D); c0, c1 = mean(x0, mask), mean(x1, mask)
    s0, s1 = state(x0, v0, c0, mask), state(x1, v1, c1, mask); t0, t1_ = p0 + s0 + step, p1 + s1 + step
    msg0, _ = message(t0, t0, x0, x0, v0, v0, mask, t0); base, h0 = finish(p0, s0, msg0, v0, mask)
    msg1, _ = message(t1_, t1_, x1, x1, v1, v1, mask, t1_); full, h1 = finish(p1, s1, msg1, v1, mask)
    pick = torch.zeros((R, A, 1), dtype=torch.bool); pick[torch.arange(R), sender] = True
    out = {"alles": full - base}
    # nur Nachbar j als Sender in der Attention (eigener Plan, Ort und Geschwindigkeit von j verändert, Schwerpunkt fest)
    sj = state(x1, v1, c0, mask); send = torch.where(pick, p1 + sj + step, t0)
    m, _ = message(t0, send, x0, torch.where(pick, x1, x0), v0, torch.where(pick, v1, v0), mask, t0)
    out["attention"] = finish(p0, s0, m, v0, mask, h0)[0] - finish(p0, s0, msg0, v0, mask, h0)[0]
    # nur der Plan der Zielperson selbst
    tp = p1 + s0 + step; m, _ = message(tp, t0, x0, x0, v0, v0, mask, tp); out["vorher"] = finish(p1, s0, m, v0, mask, h0)[0] - base
    # nur Schwerpunkt und Mittel der Zustände
    sc = state(x0, v0, c1, mask); tc = p0 + sc + step; m, _ = message(tc, tc, x0, x0, v0, v0, mask, tc); out["mittel"] = finish(p0, sc, m, v0, mask, h1)[0] - base
    # nur die Pläne der übrigen Personen als Sender
    send = torch.where(pick, t0, p1 + s0 + step); m, _ = message(t0, send, x0, x0, v0, v0, mask, t0); out["dritte"] = finish(p0, s0, m, v0, mask, h0)[0] - base
    return out


results = []; worst = 0.0
for SC in SCENES:
    f = np.load(STORE / f"szene_{SC:04d}.npz", allow_pickle=True); n = list(run.runner.indices).index(SC)
    index, item, ids, anchor, future, targets, senders, *_ = run.selection(n)
    assert np.array_equal(ids[targets], f["ziel_id"]) and np.array_equal(ids[senders], f["sender_id"])
    seed, memory = run.model_seed(index), {}; batches = run.runner.batches(index, ids); official = run.runner.predict("student", batches, seed, None, memory)
    position = adapter.setup(batches, memory.get("student"), seed, future if official.shape[0] > 1 else 0, str(item["recording_name"]))
    with torch.no_grad():
        p0, x0, v0, m0 = until_decoder(position)
        # eigene Attention gegen die des Modells prüfen
        c = mean(x0, m0); tok = p0 + state(x0, v0, c, m0) + dec.step_embedding.weight[0].view(1, 1, D)
        mine, weight = message(tok, tok, x0, x0, v0, v0, m0, tok)
        real, rw, _ = dec._social_message(tok[:, None], x0[:, None], v0[:, None], m0, torch.ones((1, *weight.shape[1:]), dtype=torch.bool))
        assert float((mine - real[:, 0]).abs().max()) < 1e-4 and float((weight - rw[:, 0]).abs().max()) < 1e-5
        plan = [(s, d) for s in range(len(senders)) for d in range(len(DIRS))]
        got = {k: np.full((len(targets), len(senders), len(DIRS), 2), np.nan) for k in ("alles", "attention", "vorher", "mittel", "dritte")}
        for start in range(0, len(plan), 12):
            part = plan[start:start + 12]; x = position.expand(len(part), -1, -1, -1).clone()
            who = torch.as_tensor([int(senders[s]) for s, _ in part])
            for r, (s, d) in enumerate(part):
                x[r, int(senders[s]), -1] += torch.as_tensor(run.directions[DIRS[d]] * .1, dtype=x.dtype)
            p1, x1, v1, _ = until_decoder(x)
            for key, value in paths(p0, x0, v0, m0, p1, x1, v1, who).items():
                for r, (s, d) in enumerate(part):
                    got[key][:, s, d] = value[r, torch.as_tensor(targets)].double().numpy()
    own = targets[:, None] == senders[None]
    for v in got.values(): v[own] = np.nan
    stored = f["schub"][:, :, DIRS, 0, 0].astype(float); gap = np.nanmax(np.abs(got["alles"] - stored)); worst = max(worst, gap)
    results.append(dict(scene=SC, dist=np.linalg.norm(x0[0].numpy()[targets][:, None] - x0[0].numpy()[senders][None], axis=-1), weight=weight[0].numpy()[np.ix_(targets, senders)], got=got, own=own, ziel_id=f["ziel_id"], sender_id=f["sender_id"], dirs=DIRS))
    print(f"Szene {SC}: {len(targets)} Ziele, {len(senders)} Nachbarn, größte Abweichung zur gespeicherten Rose {1e6 * gap:.2f} µm, {time.time() - T0:.0f} s", flush=True)
np.save(OUT / (sys.argv[3] if len(sys.argv) > 3 else "wege_alle.npy"), np.array(results, dtype=object), allow_pickle=True)
print("größte Abweichung insgesamt", 1e6 * worst, "µm")
