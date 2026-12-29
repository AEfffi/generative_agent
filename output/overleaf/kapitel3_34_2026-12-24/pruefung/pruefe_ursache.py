"""Warum weicht der Gradient bei einem Nachbarn von der Punktverschiebung ab? (3.4.2, 24.12.2026; MoFlow-Student, val)

Vermutung: Die Zeit bis zur größten Annäherung und der erwartete Mindestabstand (zwei der acht Größen im Zuschlag b_ij, eq:moflow_ttc) hängen nicht linear
vom letzten Ort ab, erstere ist auf 0 bis 4,8 s begrenzt. Gegenversuch: Diese beiden Größen im ersten Decoderschritt auf ihrem Wert ohne Verschiebung festhalten.
Dazu die Reaktion bei vielen Weiten in der Richtung der stärksten Reaktion, des größten Gradienten und jeweils entgegengesetzt (für das Bild).

    PYTHONPATH=.:src nice -n 15 .venv/bin/python -B -W ignore output/overleaf/kapitel3_34_2026-12-24/pruefung/pruefe_ursache.py 258 192 177 [fein]

Kein Training, nur val, ein Nachbar. Ausgabe ursache_<Ziel>_<Nachbar>.json.
"""
import json, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch, torch.nn.functional as F
from model_comparison import explain_t1_run as t1

SCENE, ME, YOU = map(int, sys.argv[1:4]); HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[3]; torch.set_num_threads(2); T0 = time.time()
W = (.001, .002, .003, .005, .0075, .01, .015, .02, .03, .04, .05, .06, .08, .1)
FINE = sys.argv[4:] == ["fein"]                                               # für das Bild: alle 2,5 mm, um die Schwelle enger (siehe unten)
run = t1.Explainer(SimpleNamespace(modelle=["student"], stride=6, max_ziele=12, naechste=6, max_szenen=None, nur_stempel=False, device="cpu", richtungen=24, verschiebungen=[.1], verschiebungsart="punkt", referenz="", streng=False))
old = np.load(ROOT / f"outputs/abschluss_20261115/nachbarrose_t1_punkt/teile/student/szene_{SCENE:04d}.npz")
n = list(run.runner.indices).index(SCENE); index, item, ids, anchor, future, targets, senders, *_ = run.selection(n)
me, you = np.flatnonzero(ids == ME), np.flatnonzero(ids == YOU); seed, memory, adapter = run.model_seed(index), {}, run.adapters["student"]
batches = run.runner.batches(index, ids); official = run.runner.predict("student", batches, seed, None, memory)
position = adapter.setup(batches, memory.get("student"), seed, future if official.shape[0] > 1 else 0, str(item["recording_name"]))

# Merkmale im ersten Decoderschritt mitschreiben oder festhalten: (Annäherungstempo, Zeit bis zur größten Annäherung / 4,8 s, erwarteter Mindestabstand)
# Das Modell lädt den Decoder unter einem eigenen Modulnamen, deshalb aus den geladenen Modulen nehmen.
found = {id(m.JointAutoregressiveDecoder): m.JointAutoregressiveDecoder for name, m in list(sys.modules.items()) if name.endswith("joint_autoregressive_decoder")}
assert len(found) == 1, found; Dec = next(iter(found.values()))
state = dict(mode="aus", call=0, kept=None); real_social = Dec._social_message; real_linear = torch.nn.Linear.forward; layer = {}
def linear(self, x):
    if self is layer.get("ttc") and state["mode"] != "aus" and state["call"] == 1:
        if state["mode"] == "merken": state["kept"] = x[:1].detach().clone()
        else:                                                                 # "fest": Zeit und Abstand, "zeit"/"abstand": nur eine der beiden Größen
            hold = state["kept"].expand(x.shape[0], *x.shape[1:]); x = x.clone()
            for c in {"fest": (1, 2), "zeit": (1,), "abstand": (2,)}[state["mode"]]: x[..., c] = hold[..., c]
    return real_linear(self, x)
def social(self, *a, **k):
    layer["ttc"] = self.ttc_pair_bias; state["call"] += 1
    return real_social(self, *a, **k)
Dec._social_message, torch.nn.Linear.forward = social, linear
def forward(moves, grad=False):
    state["call"] = 0; x = position.expand(len(moves), -1, -1, -1).clone()
    for r, m in enumerate(moves): x[r, int(you[0]), -1] += torch.as_tensor(m, dtype=x.dtype)
    if grad: x = x.requires_grad_(True)
    with torch.set_grad_enabled(grad): y, _ = adapter.run(x, None if grad else torch.zeros((len(moves), x.shape[1]), dtype=torch.bool))
    return x, y[:, int(me[0]), 0]
def jacobian():
    x, y = forward([(0., 0.)], True); return np.stack([torch.autograd.grad(y[0, c], x, retain_graph=True)[0][0, int(you[0]), -1].numpy() for c in range(2)]).astype(float)
def react(moves):
    out = []
    for s in range(0, len(moves), 7):
        _, y = forward([(0., 0.)] + moves[s:s + 7]); out += (y[1:] - y[:1]).double().numpy().tolist()
    return np.linalg.norm(np.array(out), axis=1) * 1000
E = run.directions; mm = lambda J: 100 * np.linalg.norm(E @ J.T, axis=1); z, k = old["ziel_id"].tolist().index(ME), old["sender_id"].tolist().index(YOU)
state["mode"] = "merken"; J = jacobian(); assert state["call"] == 12 and state["kept"] is not None, state["call"]; print("Aufrufe je Lauf", state["call"], "| Merkmale", tuple(state["kept"].shape), "| Gradient wie gespeichert:", float(np.abs(J - old["jacobi"][z][:, k, -1]).max()))
state["mode"] = "aus"
measured = 1000 * np.linalg.norm(old["schub"][z, k, :, 0, 0].astype(float), axis=-1); top, steep = int(measured.argmax()), int(mm(J).argmax())
# Merkmale aus den Orten: Zeit bis zur größten Annäherung und erwarteter Mindestabstand bei Verschiebung um w in Richtung e
P0 = position[0].double().numpy(); pi, pj, vi = P0[int(me[0]), -1], P0[int(you[0])], (P0[int(me[0]), -1] - P0[int(me[0]), -2]) / .4
def cpa(e, w):
    p = pj[-1] + w * e; r, u = p - pi, (p - pj[-2]) / .4 - vi; t = float(np.clip(-(r @ u) / max(u @ u, 1e-6), 0, 4.8)); return t, float(np.hypot(*(r + t * u)))
fine = np.arange(0, .1, 1e-5); active = np.array([cpa(E[top], w)[0] > 0 for w in fine]); limit = float(fine[active.argmax()]) if active.any() and not active[0] else None
if FINE:
    W = sorted({.001, .002, .003, *np.round(np.arange(.005, .1001, .0025), 5).tolist(), *([round(limit + x, 5) for x in (-.001, -.0005, -.0002, .0002, .0005, .001)] if limit else []), *(np.round(np.arange(.0065, .01, .00025), 5).tolist() if limit and limit < .01 else [])})
want = sorted({top, (top + 12) % 24, steep, (steep + 12) % 24}); line = {15 * q: react([tuple(E[q] * w) for w in W]).tolist() for q in want}
state["mode"] = "fest"; J2 = jacobian(); fixed = react([tuple(e * .1) for e in E]); fixed_line = react([tuple(E[top] * w) for w in W])
single = {}
if FINE:
    for mode in ("zeit", "abstand"): state["mode"] = mode; single[mode] = react([tuple(E[top] * w) for w in W]).tolist()
state["mode"] = "aus"
to = pi - pj[-1]; near = E @ to > 0
out = dict(szene=SCENE, ziel=ME, nachbar=YOU, abstand_m=float(np.hypot(*to)), richtung_zum_ziel_grad=float(np.degrees(np.arctan2(to[1], to[0])) % 360), relativgeschwindigkeit=float(np.hypot(*((pj[-1] - pj[-2]) / .4 - vi))),
           staerkste_grad=15 * top, steilste_grad=15 * steep, weiten_mm=[1000 * w for w in W], reaktion_mm=line, gradient_mm_je_10cm=mm(J).tolist(), gemessen_mm=measured.tolist(), gradient_fest_mm_je_10cm=mm(J2).tolist(), gemessen_fest_mm=fixed.tolist(), reaktion_fest_mm=fixed_line.tolist(), reaktion_nur_eine_fest_mm=single, schwelle_mm=None if limit is None else 1000 * limit,
           cpa_ohne=cpa(E[0], 0.), cpa_10cm=[cpa(e, .1) for e in E], naeher=near.tolist())
(HERE / f"ursache_{ME}_{YOU}.json").write_text(json.dumps(out, indent=1))
print(f"Abstand {out['abstand_m']:.2f} m, zum Ziel {out['richtung_zum_ziel_grad']:.0f} Grad, |vrel| {out['relativgeschwindigkeit']:.3f} m/s, ohne Verschiebung t = {out['cpa_ohne'][0]:.2f} s, Mindestabstand {out['cpa_ohne'][1]:.3f} m")
print("Schwelle", out["schwelle_mm"], "mm | Reaktion in stärkster Richtung als Vektor in mm:", (1000 * old["schub"][z, k, top, 0, 0]).round(2), "| Geschwindigkeit der Zielperson", vi.round(2)); print("Weiten mm", np.round(out["weiten_mm"], 2).tolist())
print("mit festgehaltenen Merkmalen:", np.round(fixed_line, 2))
for mode, v in single.items(): print("nur", mode, "festgehalten:", np.round(v, 2))
for q, v in line.items(): print(f"{q:4d} Grad ({'näher' if near[q // 15] else 'weiter'}), Gradient {mm(J)[q // 15]:.2f}:", np.round(v, 2), "| t bei 1/3/10 cm", [round(cpa(E[q // 15], w)[0], 2) for w in (.01, .03, .1)], "dmin", [round(cpa(E[q // 15], w)[1], 2) for w in (.01, .03, .1)])
for name, g, m in (("normal", mm(J), measured), ("festgehalten", mm(J2), fixed)): print(f"{name:12s} Gradient Mittel {g.mean():.2f} max {g.max():.2f} | gemessen Mittel {m.mean():.2f} max {m.max():.2f} | näher {m[near].max():.2f} weiter {m[~near].max():.2f}")
print("gemessen", measured.round(2)); print("Gradient", mm(J).round(2)); print("Zeit", round(time.time() - T0), "s")
