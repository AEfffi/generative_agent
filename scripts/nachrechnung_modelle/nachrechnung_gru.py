"""Unabhängige Nachrechnung der Social-GRU (eq:gru_zelle, eq:gru_normierung bis eq:gru_schritt) mit den Gewichten
des eingefrorenen Endmodells. Nur die Gleichungen aus Kapitel 2, kein Modellcode. Liest nur.

Verglichen wird die ganze Vorhersage (12 Schritte) mit simple_social_step.model.SocialGRU.rollout, einmal in doppelter
Genauigkeit und einmal in float32 wie in der Auswertung.

Aufruf von der Projektwurzel: .venv/bin/python -B <dieser Ordner>/nachrechnung_gru.py 164,2,58,289
"""
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
torch.set_grad_enabled(False)
torch.set_num_threads(2)
from agent_based_pedestrians.run_train import RealSource  # noqa: E402  (nur Daten)
from agent_based_pedestrians.scenes import load_real_data  # noqa: E402  (nur Daten)
from simple_social_step.model import SocialGRU, SocialGRUConfig  # noqa: E402  (nur als Vergleich)

payload = torch.load(ROOT / "downloads/simple_social_step/full_pairgate_seed42/checkpoint_best.pt", map_location="cpu", weights_only=True)
P = {k: v.double() for k, v in payload["model"].items()}
G = {k: torch.tensor(v, dtype=torch.float64) for k, v in payload["normalization"].items() if k.split("_")[0] in ("position", "velocity")}
DT, SIGMA_D = 0.4, 1.5


def sig(x):
    return 1 / (1 + torch.exp(-x))


def silu(x):
    return x * sig(x)


def gru(x, h, zelle):  # eq:gru_zelle
    (Wr, Wz, Wn), (Ur, Uz, Un) = P[zelle + ".weight_ih"].chunk(3), P[zelle + ".weight_hh"].chunk(3)
    (bxr, bxz, bxn), (bhr, bhz, bhn) = P[zelle + ".bias_ih"].chunk(3), P[zelle + ".bias_hh"].chunk(3)
    r = sig(Wr @ x + bxr + Ur @ h + bhr)
    z = sig(Wz @ x + bxz + Uz @ h + bhz)
    n = torch.tanh(Wn @ x + bxn + r * (Un @ h + bhn))
    return (1 - z) * n + z * h


def norm(c, art):  # eq:gru_normierung
    return 2 * (c - G[art + "_min"]) / (G[art + "_max"] - G[art + "_min"]) - 1


def phi(p, v, mv):  # eq:gru_merkmale
    return torch.cat((norm(p, "position"), mv * norm(v, "velocity"), torch.tensor([mv], dtype=torch.float64)))


def vorhersage(X, M):
    """X [N,8,2], M [N,8] bool -> [N,12,2]."""
    N = X.shape[0]
    p, v, mv, h = [], [], [], []
    for i in range(N):  # eq:gru_encoder
        hi = P["initial_hidden"].clone()
        vi, mi = torch.zeros(2, dtype=torch.float64), 0.0
        for u in range(8):
            mi = float(u > 0 and bool(M[i, u]) and bool(M[i, u - 1]))
            vi = (X[i, u] - X[i, u - 1]) / DT if mi else torch.zeros(2, dtype=torch.float64)
            if M[i, u]:
                hi = gru(phi(X[i, u], vi, mi), hi, "history_cell")
        p.append(X[i, 7]); v.append(vi); mv.append(mi); h.append(hi)
    bahn = []
    for _ in range(12):
        p2, v2, h2 = [], [], []
        for i in range(N):
            zaehler, nenner = torch.zeros(32, dtype=torch.float64), 1.0
            for j in range(N):
                if j == i:
                    continue
                d = p[j] - p[i]
                g = torch.cat((d / SIGMA_D, 2 * (mv[j] * v[j] - mv[i] * v[i]) / (G["velocity_max"] - G["velocity_min"]),
                               torch.tensor([mv[j], mv[i]], dtype=torch.float64)))  # eq:gru_paar_geo
                psi = silu(P["pair_geometry.weight"] @ g + P["pair_sender.weight"] @ h[j] + P["pair_receiver.weight"] @ h[i]
                           + P["pair_geometry.bias"])  # eq:gru_paar
                m = P["pair_output.1.weight"] @ psi + P["pair_output.1.bias"]
                gamma = sig(P["pair_score.weight"][0] @ psi + P["pair_score.bias"][0])
                w = math.exp(-float(d @ d) / (2 * SIGMA_D ** 2)) * gamma  # eq:gru_aggregation
                zaehler, nenner = zaehler + w * m, nenner + w
            hn = gru(torch.cat((phi(p[i], v[i], mv[i]), zaehler / nenner)), h[i], "step_cell")  # eq:gru_schritt
            r = P["head.2.weight"] @ silu(P["head.0.weight"] @ hn + P["head.0.bias"]) + P["head.2.bias"]
            neu = p[i] + mv[i] * v[i] * DT + r
            p2.append(neu); v2.append((neu - p[i]) / DT); h2.append(hn)
        p, v, h, mv = p2, v2, h2, [1.0] * N
        bahn.append(torch.stack(p))
    return torch.stack(bahn, 1)


config = SocialGRUConfig(**payload["model_config"])
assert (config.bandwidth_m, config.dt) == (SIGMA_D, DT)
code = SocialGRU(config, payload["normalization"]); code.load_state_dict(payload["model"]); code.eval()
quelle = RealSource(load_real_data())
for index in [int(x) for x in sys.argv[1].split(",")]:
    for obs, _, _ in quelle.batches("val", 1, indices=[index]):
        n = int(obs.agents[0].sum())
        X, M = obs.history[0, :n], obs.valid[0, :n]
        eigen = vorhersage(X.double(), M)
        maske = torch.ones(1, n, dtype=torch.bool)
        f32 = code.float().rollout(X[None].float(), M[None], maske, horizon=12).positions[0].double()
        f64 = code.double().rollout(X[None].double(), M[None], maske, horizon=12).positions[0]
        print(f"Social-GRU Szene {index}: {n} Personen, {int((~M).sum())} fehlende Punkte, größte Abweichung [m] "
              f"float64 {float((eigen - f64).abs().max()):.2e}, float32 {float((eigen - f32).abs().max()):.2e}, "
              f"Kontrolle: weiteste Bewegung {float((eigen[:, -1] - X[:, -1].double()).norm(dim=-1).max()):.2f} m", flush=True)
