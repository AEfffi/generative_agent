"""Prüfung 2.2.2 Agenten-Policy: Text-Gleichungen gegen Code und last.pt (nur lesen)."""
import sys, torch
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from agent_based_pedestrians.run_train import load_policy, RealSource as SceneSource
from agent_based_pedestrians.scenes import load_real_data, ego_anchor_view
from agent_based_pedestrians.model import EgoPolicy
from agent_based_pedestrians.config import ModelConfig
from agent_based_pedestrians.data import Observation
from agent_based_pedestrians.geometry import Walls
from agent_based_pedestrians.rollout import rollout
torch.manual_seed(0); torch.set_num_threads(2)
RUN = ROOT / "outputs/agent_based_pedestrians/schritt_20261114/ego_all_distance_track_fill_bw6_seed42"
model, payload = load_policy(RUN / "checkpoints/last.pt")
model = model.double()
cfg = model.config
print("config:", cfg)
print("epoch in payload:", payload.get("epoch"), "keys:", [k for k in payload if k not in ("model", "optimizer")])
# 1. Parameter
tot = 0
for name, p in model.named_parameters():
    print(f"  {name:28s} {tuple(p.shape)!s:14s} {p.numel()}")
    tot += p.numel()
print("Summe:", tot)
for mod in ["history_cell", "pair", "message", "score", "head"]:
    print(mod, sum(p.numel() for p in getattr(model, mod).parameters()))
print("Buffer:", [n for n, _ in model.named_buffers()])
fresh = EgoPolicy(ModelConfig(**payload["model_config"]))
print("Nullstart head[-1]:", float(fresh.head[-1].weight.abs().max()), float(fresh.head[-1].bias.abs().max()),
      "| head[0] nicht null:", float(fresh.head[0].weight.abs().max()) > 0)

# 2. Text-Gleichungen nachbauen
def gru(x, h, cell):
    Wi, Wh, bi, bh = cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh
    gi = x @ Wi.T + bi; gh = h @ Wh.T + bh
    ir, iz, inn = gi.chunk(3, -1); hr, hz, hn = gh.chunk(3, -1)
    r = torch.sigmoid(ir + hr); z = torch.sigmoid(iz + hz)
    n = torch.tanh(inn + r * hn)
    return (1 - z) * n + z * h

def text_step(obs):
    B, A, P, _ = obs.history.shape
    dt, pp, vp, sd = cfg.dt, cfg.position_scale_m, cfg.velocity_scale_mps, cfg.bandwidth_m
    out = torch.zeros(B, A, 2, dtype=torch.float64)
    for b in range(B):
        act = [i for i in range(A) if obs.agents[b, i]]
        mp = {i: obs.valid[b, i].clone() for i in act}
        pt, vt, h = {}, {}, {}
        for i in act:  # eq:policy_auffuellung
            p = obs.history[b, i].clone()
            for t in range(P - 2, -1, -1):
                if not mp[i][t]:
                    p[t] = p[t + 1]
            v = torch.zeros_like(p); v[1:] = (p[1:] - p[:-1]) / dt
            pt[i], vt[i] = p, v
            hh = torch.zeros(64, dtype=torch.float64)  # eq:policy_encoder, Nullstart je Aufruf
            for t in range(P):
                phi = torch.cat((p[t] / pp, v[t] / vp, mp[i][t:t + 1].double()))
                hh = gru(phi, hh, model.history_cell)
            h[i] = hh
        mv = {i: (mp[i][-1] & mp[i][-2]).double() for i in act}
        W = obs.walls
        for i in act:
            pi = pt[i][-1]
            num = torch.zeros(32, dtype=torch.float64); den = 1.0
            for j in act:
                if j == i:
                    continue
                pj = pt[j][-1]
                g = torch.cat(((pj - pi) / sd, (vt[j][-1] - vt[i][-1]) / vp, mv[i][None], mv[j][None],
                               ((pt[j] - pi) / pp).flatten(), (vt[j] / vp).flatten(), mp[j].double()))
                assert g.numel() == 46
                psi = torch.relu(model.pair[0](torch.cat((h[i], g))))
                m = model.message(psi); gam = torch.sigmoid(model.score(psi))[0]
                w = torch.exp(-((pj - pi) ** 2).sum() / (2 * sd ** 2)) * gam
                num = num + w * m; den = den + w
            mbar = num / den
            feats = []
            for r in range(2):  # eq:policy_waende
                if not W.valid[b, r]:
                    feats.append(torch.zeros(6, dtype=torch.float64)); continue
                s0, s1 = W.segments[b, r, 0].double(), W.segments[b, r, 1].double(); ds = s1 - s0
                lam = torch.clamp(((pi - s0) @ ds) / (ds @ ds), 0, 1)
                d = s0 + lam * ds - pi
                feats.append(torch.cat((d.norm()[None] / pp, d / pp, W.normals[b, r].double(), torch.ones(1, dtype=torch.float64))))
            x = torch.cat((h[i], mbar, *feats))
            rr = model.head[2](torch.relu(model.head[0](x)))  # eq:policy_schritt
            out[b, i] = vt[i][-1] * dt + rr
    return out

data = load_real_data()
src = SceneSource(data)
maxdiff = 0.0
with torch.no_grad():
    for n, (obs, targets, meta) in enumerate(src.batches("val", 6, indices=list(range(0, 600, 25)))):
        obs = Observation(obs.history.double(), obs.valid, obs.agents,
                          Walls(obs.walls.segments.double(), obs.walls.normals.double(), obs.walls.valid))
        for off in (0, 5):
            view, _ = ego_anchor_view(obs, targets.__class__(targets.position.double(), targets.valid, targets.strict), off)
            a = model(view).displacement
            t = text_step(view)
            maxdiff = max(maxdiff, float((a - t)[view.agents].abs().max()))
        print("batch", n, "N_max", obs.agents.shape[1], "Personen je Szene", obs.agents.sum(1).tolist(), "max |Code - Text| bisher", maxdiff)
        if n == 1:
            break
    # ganze Vorhersage: 12 Schritte nur mit den Gleichungen aus dem Text, auch die Fortschreibung der Vergangenheit
    schlimm, zahl = 0.0, []
    for obs, targets, meta in src.batches("val", 4, indices=[0, 100, 225, 350]):
        obs = Observation(obs.history.double(), obs.valid, obs.agents,
                          Walls(obs.walls.segments.double(), obs.walls.normals.double(), obs.walls.valid))
        ref = rollout(model, obs).positions
        o, eigen = obs, []
        for k in range(12):
            ort = torch.where(o.agents[..., None], o.history[:, :, -1], 0.0) + text_step(o)
            o = Observation(torch.cat((o.history[:, :, 1:], ort[:, :, None]), 2),
                            torch.cat((o.valid[:, :, 1:], o.agents[..., None]), 2), o.agents, o.walls)
            eigen.append(ort)
        schlimm = max(schlimm, float((torch.stack(eigen, 2) - ref)[obs.agents].abs().max())); zahl += obs.agents.sum(1).tolist()
    print("policy: ein Schritt, 12 Szenen, größte Abweichung [m]", maxdiff, "| 12 Schritte, 4 Szenen mit Personen", zahl, "größte Abweichung [m]", schlimm)
