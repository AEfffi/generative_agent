"""Rechnet jede Zelle aus tabellen.tex unabhängig nach (26.12.2026, Claude): direkt aus den Rohdateien der Nachbarrosen, nur mit den Formeln aus Kapitel 3,
ohne Projektcode und ohne die gespeicherten Auswertungen. Nur val, kein Modelllauf, wenige Sekunden.

    .venv/bin/python -B -W ignore output/overleaf/kapitel4_endauswertung_2026-12-26/pruefe_tabellen.py
"""
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MAIN = ROOT / "outputs/abschluss_20261115/nachbarrose_t1_punkt"
EGO = ROOT / "outputs/ego_moflow/ego_moflow_orakel_20261211/nachbarrose_t1_punkt"
MODELS = {"gru": "Social-GRU", "agent_s42": "Agenten-Policy", "spdiff": "SPDiff", "teacher_d1_s42": "MoFlow-Teacher", "student": "MoFlow-Student",
          "egomf_w6b_a_orakel": "Ego-MoFlow"}
frozen = json.loads((ROOT / "docs/Endstand_Liste_Testlauf_2026-12-23.json").read_text())["checkpoints"]
stamp = json.loads((MAIN / "lauf.json").read_text())
E, EPS = np.array(stamp["richtungen"]), 0.1
STEP = stamp["verschiebungen_m"].index(EPS)
D_KON, D_WAND, X_MAX = 0.2750649154186249, 0.1773190501332283, 4.25


@lru_cache(maxsize=None)
def valid_directions(index, width, raw):
    """eq:gueltige_richtung für alle Personen einer Szene, je Person 24 Richtungen."""
    p = np.frombuffer(raw).reshape(-1, 2)
    moved = p[:, None] + EPS * E                                                     # [N,24,2]
    before = np.linalg.norm(p[:, None] - p, axis=-1)                                  # [N,N]
    after = np.linalg.norm(moved[:, :, None] - p, axis=-1)                           # [N,24,N]
    fine = ~(after < np.minimum(D_KON, before)[:, None]) | np.eye(len(p), dtype=bool)[:, None]
    wall, walls = np.minimum(p[:, 1], width - p[:, 1]), np.minimum(moved[..., 1], width - moved[..., 1])
    checked = (np.abs(p[:, 0]) <= X_MAX)[:, None] & (np.abs(moved[..., 0]) <= X_MAX)
    return fine.all(2) & ~(checked & (walls < np.minimum(D_WAND, wall)[:, None]))


def rows(model):
    base = EGO if model.startswith("egomf") else MAIN
    assert json.loads((base / "lauf.json").read_text()) == stamp
    files, table = sorted((base / "teile" / model).glob("szene_*.npz")), {}
    assert len(files) == 63
    for path in files:
        with np.load(path, allow_pickle=False) as f:
            meta = json.loads(str(f["meta"]))
            if meta["leer"]:
                continue
            assert meta["checkpoint"]["sha256"] == frozen["egomf_w6b_a_o2s_top15" if model.startswith("egomf") else model]["sha256"], path
            obs, seen, sender = f["beobachtet"].astype(float), f["gueltig"].astype(bool), f["sender"].astype(int)
            last = np.where(seen[:, -1:], obs[:, -1], np.nan)
            ok = valid_directions(meta["index"], 3.0 if "-300-" in meta["aufnahme"] else 3.6, last.tobytes())[sender]
            push, weight = f["schub"][:, :, :, STEP, 0].astype(float), f["gewicht"][:, :, 0].astype(float)
            jac, gone = f["jacobi"][:, :, :, -1].astype(float), f["weg"][:, :, 0].astype(float)
            for z, i in enumerate(f["ziel"].astype(int)):
                S = np.flatnonzero((sender != i) & ok.any(1))
                R = ok[S]
                length = np.linalg.norm(push[z, S], axis=-1)                         # eq:reaktion
                linear = np.linalg.norm(np.einsum("xsk,dk->sdx", jac[z][:, S], E), axis=-1)
                rel, points = last[sender[S]] - last[i], np.flatnonzero(seen[i])
                ahead = np.sign(obs[i, points[-1], 0] - obs[i, points[0], 0]) * rel[:, 0]
                table[meta["index"], int(f["ziel_id"][z])] = {
                    "D": (length * R).sum(1) / R.sum(1), "G": (linear * R).sum(1) / R.sum(1), "E": np.linalg.norm(gone[z, S], axis=-1), "W": weight[z, S],
                    "zaehlt": (np.where(R, length, 0).max(1) >= 1e-5).sum() >= 3, "ids": f["sender_id"][S],
                    "180": ahead > 0, "90": ahead > np.abs(rel[:, 1]), "2m": np.linalg.norm(rel, axis=-1) <= 2}
    return table


data = {m: rows(m) for m in MODELS}
keys = sorted(k for k in data["gru"] if all(t[k]["zaehlt"] for t in data.values()))
ref = [data["gru"][k] for k in keys]
size = np.array([len(r["ids"]) for r in ref])
assert (len(data["gru"]), len(keys), size.sum()) == (633, 609, 22089) and all(np.array_equal(t[k]["ids"], r["ids"]) for t in data.values() for k, r in zip(keys, ref))
even = {a: np.mean([r[a].mean() for r in ref]) for a in ("180", "90", "2m")}
pi = {(m, q): [t[k][q] / t[k][q].sum() for k in keys] for m, t in data.items() for q in "DGEW" if (m, q) != ("spdiff", "W")}   # eq:anteile
inside = lambda p, a: np.mean([x[r[a]].sum() for x, r in zip(p, ref)])  # noqa: E731
cover = lambda p, q: 100 * np.mean([np.minimum(x, y).sum() for x, y in zip(p, q)])  # noqa: E731
same = lambda p, q: 100 * np.mean([x.argmax() == y.argmax() for x, y in zip(p, q)])  # noqa: E731

want = {}
for m, label in MODELS.items():
    want["quotient", label] = [inside(pi[m, q], a) / even[a] if (m, q) in pi else None for a in even for q in "DGW"]
    for goal, block in (("D", "Maßstab Punktverschiebung"), ("E", "Maßstab Entfernen")):
        cells = [f(pi[m, goal], pi[m, q]) if (m, q) in pi and q != goal else None for f in (same, cover) for q in "DGW"]
        want[block, label] = cells + [cover(pi[m, goal], [np.full(n, 1 / n) for n in size])]
want["quotient", "Nachbaranteil"] = [100 * even[a] for a in even]
want["quotient", "Obergrenze"] = [1 / even[a] for a in even]
want["zeile", "Umkreis"] = [100 * np.mean([r["2m"][x.argmax()] for x, r in zip(pi[m, "D"], ref)]) for m in MODELS] + [100 * even["2m"]]

text = (HERE / "tabellen.tex").read_text()
block, seen, bad = "quotient", 0, 0
for line in text.splitlines():
    if line.startswith("% ---------- 2"):
        block = "zeile"
    if "multicolumn{8}" in line:
        block = re.search(r"Maßstab \w+", line)[0]
    name = line.lstrip("% ").removeprefix(r"\quad ").split(" & ")[0].split(" $")[0]
    if (block, name) not in want or " & " not in line:
        continue
    cells = [re.search(r"(--|\d+\{,\}\d+)", c)[0] for c in line.split(" & ")[1:]]
    target = want.pop((block, name))
    assert len(cells) == len(target), line
    for cell, value in zip(cells, target):
        digits = len(cell.split("}")[-1])
        good = cell == "--" if value is None else cell != "--" and cell == f"{value:.{digits}f}".replace(".", "{,}")
        seen, bad = seen + 1, bad + (not good)
        if not good:
            print("ABWEICHUNG", block, name, cell, value)
chance = 100 * np.mean(1 / size)
ratio = lambda m, q, a: inside(pi[m, q], a) / even[a]  # noqa: E731
prose = text.split(r"\paragraph{Vergleich")[1].split("% Beleg")[0]                   # Zahlen im Absatz, in der Reihenfolge des Texts
numbers = re.findall(r"\$(\d+\{,\}\d+|\d+(?=\\,))", prose)
expected = [(1 / even["180"], 2), (100 * even["180"], 0), *[(ratio(*k), 2) for k in (
    ("gru", "D", "180"), ("agent_s42", "D", "180"), ("teacher_d1_s42", "W", "2m"), ("student", "W", "2m"), ("teacher_d1_s42", "D", "2m"),
    ("teacher_d1_s42", "W", "90"), ("student", "W", "90"), ("teacher_d1_s42", "D", "90"), ("student", "D", "90"),
    ("egomf_w6b_a_orakel", "G", "2m"), ("egomf_w6b_a_orakel", "D", "2m"))]]
assert numbers == [f"{v:.{d}f}".replace(".", "{,}") for v, d in expected], (numbers, expected)
assert f'{ratio("student", "D", "2m"):.2f}' == f'{ratio("teacher_d1_s42", "D", "2m"):.2f}'   # „nur 1,57-mal“ gilt für beide
print(f"{len(numbers)} Zahlen im Absatz stimmen")
assert f"${chance:.1f}".replace(".", "{,}") in text.split("Eine zufällige Wahl")[1][:80]
assert not want, f"nicht in der Tabelle gefunden: {list(want)}"
print(f"{seen} Zellen geprüft, {bad} Abweichungen; {len(keys)} Zielpersonen, {size.sum()} Paare, zufällige Wahl {chance:.2f} %")
print("Zielpersonen mit mindestens einem Nachbarn im Bereich in %:", {a: round(100 * float(np.mean([r[a].any() for r in ref])), 1) for a in even})
raise SystemExit(bad > 0)
