"""Unabhaengige Nachrechnung von 2.3.1 SPDiff (eq:spdiff_lstm ... eq:spdiff_verlust) am eingefrorenen
v1-Checkpoint. Liest nur, schreibt nichts ins Repo."""
import math, sys, json, hashlib
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
torch.set_grad_enabled(False); torch.set_num_threads(2)
from spdiff_baseline.common import load_checkpoint
from simple_social_step.data import DataSettings, loader_config, build_split, train_normalization, collate_scenes

CK = ROOT / "outputs/spdiff_baseline/full_seed42_server_20261027/checkpoint_best.pt"
R = {}
R["sha256"] = hashlib.sha256(CK.read_bytes()).hexdigest()
model, payload = load_checkpoint(CK)
R["payload_keys"] = sorted(k for k in payload if k not in ("model", "optimizer", "scheduler"))
for key in ("epoch", "update", "updates_done", "best_update", "seed", "step"):
    if key in payload:
        R["payload_" + key] = payload[key] if not isinstance(payload[key], torch.Tensor) else payload[key].item()
cfg = model.config
R["config"] = cfg.to_dict()

# ---------------------------------------------------------------- (a) Parameter
def count(module):
    return sum(p.numel() for p in module.parameters())
layer = model.social_layers[0]
R["params"] = {
    "gesamt": count(model),
    "lstm": count(model.history_cell),
    "eingang": count(model.input),
    "je_schicht": count(layer),
    "msg": count(layer.messages), "msg_teile": [p.numel() for p in layer.messages.parameters()],
    "koeff": count(layer.force_coefficients),
    "upd": count(layer.update), "upd_teile": [p.numel() for p in layer.update.parameters()],
    "aus": count(model.output), "kappa": model.social_scale.numel(),
    "kappa_wert": float(model.social_scale),
    "schichten": len(model.social_layers),
}
R["params"]["summe_formel"] = 19200 + 5440 + 3 * (12672 + 195 + 12416) + 4290 + 1

# ---------------------------------------------------------------- Daten
man = json.loads((CK.parent / "run_manifest.json").read_text())
dset = DataSettings.from_dict({**man["settings"]["data"], "directory": str(ROOT / man["settings"]["data"]["directory"])})
lcfg = loader_config(dset)
train = build_split(dset, "train", lcfg)
norm = train_normalization(lcfg)
R["normalisierung_gleich"] = all(norm[k] == payload["normalization"][k] for k in ("position_min", "position_max", "velocity_min", "velocity_max"))
val = build_split(dset, "val", lcfg)
sizes = []
for idx in range(len(val)):
    item = val[idx]; item = {**item, "dataset_index": idx, "recording_name": "val"}
    n = int(collate_scenes([item]).inputs.agent_mask.sum())
    sizes.append((n, idx))
sizes.sort()
pick = [sizes[0][1], sizes[len(sizes) // 2][1], sizes[-1][1]]
# eine Szene mit Luecke in der Vergangenheit dazu
for n, idx in sizes:
    b = collate_scenes([{**val[idx], "dataset_index": idx, "recording_name": "val"}])
    pv = b.inputs.past_valid[0][b.inputs.agent_mask[0]]
    if bool((~pv[:, :-1]).any()) and n >= 5 and idx not in pick:
        pick.append(idx); break
pick = [pick[int(sys.argv[1])]]
R["szenen"] = [(idx, dict((i, n) for n, i in sizes)[idx]) for idx in pick]

def scene(idx):
    return collate_scenes([{**val[idx], "dataset_index": idx, "recording_name": "val"}])

# ---------------------------------------------------------------- unabhaengige Umsetzung (double)
P = {k: v.double() for k, v in model.state_dict().items()}
DT = 0.4; SIG = 1.5; AREF = float(cfg.acceleration_scale_mps2); N = cfg.diffusion_steps
VREF = float(max(abs(x) for x in norm["velocity_min"] + norm["velocity_max"]))
R["v_ref"] = VREF; R["a_ref"] = AREF
pmin = torch.tensor(norm["position_min"], dtype=torch.float64); pmax = torch.tensor(norm["position_max"], dtype=torch.float64)

# eq:spdiff_kosinus
nn_ = torch.arange(0, N + 1, dtype=torch.float64)
raw = torch.cos((nn_ / N + 0.008) / 1.008 * math.pi / 2) ** 2 / math.cos(0.008 / 1.008 * math.pi / 2) ** 2
beta = (1 - raw[1:] / raw[:-1]).clamp(1e-8, 0.999)
abar = torch.cumprod(1 - beta, 0)            # abar[n-1] = alpha_bar_n
R["abar_50"] = float(abar[-1]); R["abar_50_modell"] = float(model.alpha_bar[-1])
R["abar_max_rel_abw"] = float(((model.alpha_bar.double() - abar).abs() / abar).max())
R["beta_50"] = float(beta[-1])

def silu(x): return x * torch.sigmoid(x)

def kin(pos, valid):
    """eq:geschwindigkeit + eq:spdiff_kinematik je Fenster: pos [A,T,2], valid [A,T] bool."""
    A, T, _ = pos.shape
    v = torch.zeros_like(pos); a = torch.zeros_like(pos)
    mv = torch.zeros(A, T, dtype=torch.bool); ma = torch.zeros(A, T, dtype=torch.bool)
    for t in range(1, T):
        mv[:, t] = valid[:, t] & valid[:, t - 1]
        v[:, t] = torch.where(mv[:, t, None], (pos[:, t] - pos[:, t - 1]) / DT, 0.0)
    for t in range(2, T):
        ma[:, t] = mv[:, t] & mv[:, t - 1]
        a[:, t] = torch.where(ma[:, t, None], (v[:, t] - v[:, t - 1]) / DT, 0.0)
    return v, a, mv, ma

def lstm(x, h, c):
    """eq:spdiff_lstm mit Torreihenfolge i, f, c, o."""
    W, U, bx, bh = P["history_cell.weight_ih"], P["history_cell.weight_hh"], P["history_cell.bias_ih"], P["history_cell.bias_hh"]
    d = h.shape[-1]
    z = x @ W.T + bx + h @ U.T + bh
    ig, fg, cc, og = torch.sigmoid(z[:, :d]), torch.sigmoid(z[:, d:2*d]), torch.tanh(z[:, 2*d:3*d]), torch.sigmoid(z[:, 3*d:])
    c2 = fg * c + ig * cc
    return og * torch.tanh(c2), c2

def history(win_pos, win_valid, p_now):
    """eq:spdiff_fenster + eq:spdiff_encoder."""
    v, a, mv, ma = kin(win_pos, win_valid)
    A = win_pos.shape[0]
    h = torch.zeros(A, 64, dtype=torch.float64); c = torch.zeros_like(h)
    for t in range(win_pos.shape[1]):
        phi = torch.cat(((win_pos[:, t] - p_now) / SIG, v[:, t] / VREF, a[:, t] / AREF,
                         mv[:, t, None].double(), ma[:, t, None].double(), win_valid[:, t, None].double()), -1)
        hn, cn = lstm(phi, h, c)
        m = win_valid[:, t, None].double()
        h = m * hn + (1 - m) * h; c = m * cn + (1 - m) * c
    return h

def lin(x, pre): return x @ P[pre + ".weight"].T + P[pre + ".bias"]

def kraftschicht(l, h, p, v, at, mask):
    """eq:spdiff_paar_geo + eq:spdiff_kraftschicht; Achsen [i, j]."""
    pre = f"social_layers.{l}"
    A = h.shape[0]
    dp = p[None, :, :] - p[:, None, :]          # [i,j] = p_j - p_i
    dv = v[None, :, :] - v[:, None, :]
    da = at[None, :, :] - at[:, None, :]
    g = torch.stack(((dp * dp).sum(-1) / SIG**2, (dv * dv).sum(-1) / VREF**2,
                     (dp * dv).sum(-1) / (SIG * VREF), (da * da).sum(-1)), -1)
    hi = h[:, None, :].expand(A, A, -1); hj = h[None, :, :].expand(A, A, -1)
    m = silu(lin(silu(lin(torch.cat((hi, hj, g), -1), pre + ".messages.0")), pre + ".messages.2"))
    pair = mask[:, None] & mask[None, :] & ~torch.eye(A, dtype=torch.bool)
    w = torch.exp(-(dp * dp).sum(-1) / (2 * SIG**2)) * pair
    den = 1 + w.sum(-1, keepdim=True)
    mbar = (w[..., None] * m).sum(1) / den
    cf = torch.tanh(lin(m, pre + ".force_coefficients"))
    f = (w[..., None] * (cf[..., 0:1] * dp / SIG + cf[..., 1:2] * dv / VREF + cf[..., 2:3] * da)).sum(1) / den
    upd = lin(silu(lin(torch.cat((h, mbar), -1), pre + ".update.0")), pre + ".update.2")
    hn = h + upd
    return torch.where(mask[:, None], hn, 0.0), torch.where(mask[:, None], f, 0.0)

def entrauscher(at, n, st, hhist):
    """eq:spdiff_zeit_ein + 3 Kraftschichten + eq:spdiff_schritt (erste Zeile). n in 1..50."""
    mask = st["mask"]
    at = torch.where(mask[:, None], at, 0.0)
    rho = (n - 1) / (N - 1)
    om = torch.tensor([1, 2, 4, 8], dtype=torch.float64) * math.pi
    eta = torch.cat((torch.sin(rho * om), torch.cos(rho * om)))[None].expand(at.shape[0], -1)
    pnorm = 2 * (st["p"] - pmin) / (pmax - pmin) - 1
    phi = torch.cat((hhist, at, st["v"] / VREF, st["a"] / AREF, st["vbar"] / VREF,
                     st["mv"][:, None].double(), st["ma"][:, None].double(), eta, pnorm), -1)
    assert phi.shape[-1] == 84
    h = silu(lin(phi, "input.0"))
    fs = torch.zeros_like(at)
    for l in range(3):
        h, f = kraftschicht(l, h, st["p"], st["v"], at, mask)
        fs = fs + f
    out = lin(silu(lin(h, "output.0")), "output.2") + P["social_scale"] / 3 * fs
    return torch.where(mask[:, None], out, 0.0)

def startzustand(pos, valid, mask):
    v, a, mv, ma = kin(pos, valid)
    cnt = mv.sum(1).clamp_min(1)[:, None].double()
    vbar = v.sum(1) / cnt                       # m^v_{k-7} = 0, also Summe ueber k-6..k
    return {"win_p": pos.clone(), "win_v": valid.clone(), "mask": mask, "p": pos[:, -1].clone(),
            "v": v[:, -1].clone(), "a": a[:, -1].clone(), "mv": mv[:, -1].clone(), "ma": ma[:, -1].clone(), "vbar": vbar}

def stufen(S):
    return [int(round(x)) + 1 for x in torch.linspace(N - 1, 0, S).round().tolist()]

def ddim_schritt(st, eps0, S):
    hh = history(st["win_p"], st["win_v"], st["p"])
    mask = st["mask"]
    seq = stufen(S)
    at = torch.where(mask[:, None], eps0, 0.0)
    for r, n in enumerate(seq):
        x0 = entrauscher(at, n, st, hh)
        if r == len(seq) - 1:
            at = x0
        else:
            ab, abn = abar[n - 1], abar[seq[r + 1] - 1]
            e = (at - ab.sqrt() * x0) / (1 - ab).sqrt()
            at = abn.sqrt() * x0 + (1 - abn).sqrt() * e
        at = torch.where(mask[:, None], at, 0.0)
    return AREF * at

def euler(st, acc):
    mask = st["mask"]
    acc = torch.where(mask[:, None], acc, 0.0)
    v = torch.where(mask[:, None], st["v"] + acc * DT, 0.0)
    p = torch.where(mask[:, None], st["p"] + v * DT, 0.0)
    return {"win_p": torch.cat((st["win_p"][:, 1:], p[:, None]), 1), "win_v": torch.cat((st["win_v"][:, 1:], mask[:, None]), 1),
            "mask": mask, "p": p, "v": v, "a": acc, "mv": mask.clone(), "ma": st["mv"] & mask, "vbar": st["vbar"]}

def rollout(pos, valid, mask, noise, S):
    """noise [H,A,2] -> [A,H,2]."""
    st = startzustand(pos, valid, mask); out = []
    for h in range(noise.shape[0]):
        st = euler(st, ddim_schritt(st, noise[h], S)); out.append(st["p"])
    return torch.stack(out, 1)

# ---------------------------------------------------------------- (b) Vergleiche
R["stufen_50"] = (stufen(50)[:3], stufen(50)[-2:], len(stufen(50)))
R["stufen_3"] = stufen(3); R["stufen_5"] = stufen(5)
md = model.double()
gen = torch.Generator().manual_seed(7)
res = {}
for idx in pick:
    b = scene(idx)
    pos = b.inputs.past_position[0].double(); valid = b.inputs.past_valid[0]; mask = b.inputs.agent_mask[0]
    A = pos.shape[0]
    stS = md.encode_history(pos[None], valid[None], mask[None])
    st = startzustand(pos, valid & mask[:, None], mask)
    r = {"N": int(mask.sum())}
    r["start_p"] = float((stS.position[0] - st["p"]).abs().max())
    r["start_v"] = float((stS.velocity[0] - st["v"]).abs().max())
    r["start_a"] = float((stS.acceleration[0] - st["a"]).abs().max())
    r["vbar"] = float((stS.intent_velocity[0] - st["vbar"]).abs().max())
    r["mv_ma_gleich"] = bool((stS.velocity_known[0] == st["mv"]).all() and (stS.acceleration_known[0] == st["ma"]).all())
    hh = history(st["win_p"], st["win_v"], st["p"])
    r["lstm"] = float((md.history_embedding(stS)[0] - hh).abs().max())
    at = torch.randn(A, 2, generator=gen, dtype=torch.float64)
    worst = 0.0
    for n in (1, 13, 25, 38, 50):
        ref = md.denoise(at[None], torch.tensor([n - 1]), stS)[0]
        worst = max(worst, float((ref - entrauscher(at, n, st, hh)).abs().max()))
    r["entrauscher"] = worst
    noise = torch.randn(12, A, 2, generator=gen, dtype=torch.float64)
    mine = rollout(pos, valid & mask[:, None], mask, noise, 50)
    ref = md.sample(pos[None], valid[None], mask[None], horizon=12, num_samples=1, sampling_steps=50,
                    initial_noise=noise[None, None])[0, 0]
    r["rollout50_m"] = float((ref - mine)[mask].abs().max())
    mine3 = rollout(pos, valid & mask[:, None], mask, noise, 3)
    ref3 = md.sample(pos[None], valid[None], mask[None], horizon=12, num_samples=1, sampling_steps=3,
                     initial_noise=noise[None, None])[0, 0]
    r["rollout3_m"] = float((ref3 - mine3)[mask].abs().max())
    # float32-Modell wie in der Auswertung
    m32 = load_checkpoint(CK)[0]
    ref32 = m32.sample(pos[None].float(), valid[None], mask[None], horizon=12, num_samples=1, sampling_steps=50,
                       initial_noise=noise[None, None].float())[0, 0]
    r["rollout50_float32_m"] = float((ref32.double() - mine)[mask].abs().max())
    res[idx] = r
R["vergleich"] = res


print(json.dumps({"szene": pick, **res[pick[0]]}))
