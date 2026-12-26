"""Unabhängige Nachrechnung von Ego-MoFlow (CAT-K A mit Schrittwahl nach eq:ego_vorausschau_wahl) mit den Gewichten des
eingefrorenen Endmodells. Nur die Gleichungen aus Kapitel 2 und Anhang A, kein Modellcode. Liest nur.

Netz: Kontext-Encoder wie MoFlow (eq:moflow_roh, eq:moflow_enc_ein, eq:moflow_encoder), Student-Eingabe (eq:moflow_student_bb),
vier MTR-Blöcke (eq:ego_mtr_decoder), Regressionskopf. Dann Abstandssumme und Vorauswahl (eq:ego_medoid), Vorausschau
(eq:ego_vorausschau, eq:ego_vorausschau_min) und Wahl (eq:ego_vorausschau_wahl), zwölf Schritte im Closed-Loop.
Verglichen wird mit den eingefrorenen Klassen der Endauswertung: OracleChooser (K = 1) und SafeDrawChooser (K = 20, hier
einzelne Welten mit denselben Zufallszahlen).

Aufruf von der Projektwurzel: .venv/bin/python -B <dieser Ordner>/nachrechnung_ego.py 164,2,58,289 [float64]
Ohne float64 rechnet der Modellcode in einfacher Genauigkeit wie in der Auswertung.
"""
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT)]
from nachrechnung_moflow import encoder, mlp, te  # noqa: E402  (eigene Bausteine, nicht aus dem Modellcode)
from agent_based_pedestrians.run_train import RealSource  # noqa: E402  (nur Daten)
from agent_based_pedestrians.scenes import load_real_data  # noqa: E402  (nur Daten)
from ego_moflow.decide import rollout as code_rollout  # noqa: E402  (nur als Vergleich)
from model_comparison import ego_moflow_orakel as orakel  # noqa: E402  (nur als Vergleich)
from model_comparison import ego_moflow_orakel_welten as sichere  # noqa: E402  (nur als Vergleich)
from model_comparison import ego_moflow_welten as welten  # noqa: E402  (nur als Vergleich)
from model_comparison import thinning_run  # noqa: E402  (nur Laden des Vergleichs)

torch.set_grad_enabled(False)
torch.set_num_threads(2)
PFAD = ROOT / "outputs/ego_moflow/ego_moflow_w6b_20261205/w6b_a_seed42/checkpoints/last.pt"
payload = torch.load(PFAD, map_location="cpu", weights_only=False)
P = {"model." + k: v.double() for k, v in payload["model"].items()}
ZETA0, S = payload["z"].double(), payload["scales"]
G = {k: torch.tensor(S[k], dtype=torch.float64) for k in ("feature_min", "feature_max", "fut_min", "fut_max")}
DT, H_VOR, K_TOP, L_MOD = 0.4, 5 * 0.4, 15, 20
D_KON = json.loads((ROOT / "outputs/abschluss_20261115/endtabelle/lauf_ego_voraus.json").read_text())["kontakt_m"]


def geschwindigkeit(X, M):
    """eq:geschwindigkeit: [N,8,2], null wo ein Punkt fehlt."""
    v = torch.zeros_like(X)
    for u in range(1, 8):
        beide = M[:, u] & M[:, u - 1]
        v[:, u] = torch.where(beide[:, None], (X[:, u] - X[:, u - 1]) / DT, 0.0)
    return v


def vorschlaege(X, M):
    """u [N,20,2] in Metern aus einem Fenster."""
    N = X.shape[0]
    roh = torch.cat((X, X - X[:, 7:8], geschwindigkeit(X, M)), -1)
    ein = 2 * (roh - G["feature_min"]) / (G["feature_max"] - G["feature_min"]) - 1
    ein = torch.where(M[..., None], ein, -2.0)
    c = encoder(ein[None], torch.ones(1, N, dtype=torch.bool), P)[0]                       # [N,128]
    e_zeta = mlp(ZETA0, P, "model.noisy_vec_mlp.", [0, 2])
    fus = mlp(torch.cat((c, e_zeta.expand(N, -1)), -1), P, "model.init_emb_fusion_mlp.", [0, 3], norm_at=1)
    H = mlp(fus[:, None] + P["model.motion_query_embedding.weight"][None], P, "model.pe_mlp.", [0, 2])  # [N,20,128]
    for l in range(4):
        H = te(H, P, f"model.motion_decoder.self_attn_K.{l}.", 8)                           # über die Modi einer Person
        H = te(H[:, :, None], P, f"model.motion_decoder.self_attn_A.{l}.", 8)[:, :, 0]      # eine einzige Person
    aus = mlp(H, P, "model.reg_head.", [0, 2, 4])
    return (aus + 1) / 2 * (G["fut_max"] - G["fut_min"]) + G["fut_min"]


def rangfolge(u):
    """eq:ego_medoid: Abstandssumme D, kleinste zuerst, bei Gleichstand der kleinere Index."""
    D = [sum(float((u[a] - u[b]).norm()) for b in range(L_MOD)) for a in range(L_MOD)]
    return sorted(range(L_MOD), key=lambda a: (D[a], a))


def abstand(i, u, p, v):
    """eq:ego_vorausschau mit eq:ego_vorausschau_min für jeden Vorschlag von Person i."""
    d = torch.full((L_MOD,), math.inf, dtype=torch.float64)
    for j in range(len(p)):
        if j == i:
            continue
        r, w = p[j] - p[i], v[j] - u / DT
        h0 = 0.0 if float(r.norm()) >= D_KON else DT
        w2 = (w * w).sum(-1)
        h = torch.where(w2 > 0, (-(w @ r) / w2.clamp_min(1e-300)), h0).clamp(h0, H_VOR)
        d = torch.minimum(d, (r + h[:, None] * w).norm(dim=-1))
    return d


def vorhersage(X, M, welt=None):
    """[N,12,2]; welt = Startwert der Zufallszahlen für K = 20, sonst K = 1."""
    N, bahn, wahl = X.shape[0], [], []
    if welt is not None:
        erster, zweiter = torch.Generator().manual_seed(welt), torch.Generator().manual_seed(welt + 10 ** 8)
    for _ in range(12):
        u, p, v = vorschlaege(X, M), X[:, 7], geschwindigkeit(X, M)[:, 7]
        if welt is not None:
            zug = torch.randint(0, K_TOP, (N, 1), generator=erster)[:, 0].tolist()
            schluessel = torch.rand((N, K_TOP), generator=zweiter)
        a_wahl = []
        for i in range(N):
            top, d = rangfolge(u[i])[:K_TOP], abstand(i, u[i], p, v)
            zulaessig = [a for a in top if float(d[a]) >= D_KON]
            if not zulaessig:
                a = max(top, key=lambda b: float(d[b]))                                     # erster Höchstwert der Rangfolge
            elif welt is None:
                a = zulaessig[0]
            else:
                a = top[zug[i]]
                if a not in zulaessig:
                    a = min(zulaessig, key=lambda b: float(schluessel[i, top.index(b)]))
            a_wahl.append(a)
        neu = p + torch.stack([u[i, a] for i, a in enumerate(a_wahl)])                      # alle gehen gleichzeitig
        X, M = torch.cat((X[:, 1:], neu[:, None]), 1), torch.cat((M[:, 1:], torch.ones(N, 1, dtype=torch.bool)), 1)
        bahn.append(neu); wahl.append(a_wahl)
    return torch.stack(bahn, 1), torch.tensor(wahl).T


basis, _ = thinning_run.load_ego_moflow("egomf_w6b_a", PFAD)
DOPPELT = len(sys.argv) > 2 and sys.argv[2] == "float64"
if DOPPELT:
    basis.student.double(); basis.z = basis.z.double()
fest = orakel.OracleChooser(basis, "schonend", 5, K_TOP, D_KON)
ziehen = sichere.SafeDrawChooser(basis, K_TOP, 5, D_KON, D_KON)
quelle = RealSource(load_real_data())
for index in [int(x) for x in sys.argv[1].split(",")]:
    for obs, _, _ in quelle.batches("val", 1, indices=[index]):
        n = int(obs.agents[0].sum())
        X, M = obs.history[0, :n].double(), obs.valid[0, :n]
        if DOPPELT:
            obs = replace(obs, history=obs.history.double())
        eigen, wahl = vorhersage(X, M)
        ref, ref_wahl = code_rollout(fest, obs)
        zeile = (f"Ego-MoFlow Szene {index}: {n} Personen, {int((~M).sum())} fehlende Punkte | K = 1: größte Abweichung "
                 f"{float((eigen - ref[0, :n].double()).abs().max()):.2e} m, andere Wahl {int((wahl != ref_wahl[0, :n]).sum())} von {n * 12}")
        for w in (0, 19):
            start = welten.world_seed(42 + index, w)
            eigen, wahl = vorhersage(X, M, start)
            ziehen.reseed(start); ziehen.log = []
            ref, ref_wahl = code_rollout(ziehen, obs)
            zeile += (f" | K = 20, Welt {w + 1}: {float((eigen - ref[0, :n].double()).abs().max()):.2e} m, "
                      f"andere Wahl {int((wahl != ref_wahl[0, :n]).sum())}")
        print(zeile, flush=True)
