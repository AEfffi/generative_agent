"""Anteile der Einflusswege im MoFlow-Student auf den 609 gemeinsamen Zielpersonen (95-%-Bereich mit 8-s-Blöcken wie in 4.2.4).

Vorher einflusswege.py und sichtfeld_modelle.py (gemeinsam.npy) laufen lassen, dann:
    PYTHONPATH=.:src .venv/bin/python -B -W ignore outputs/abschluss_20261115/nachbaranalyse_ergaenzung_20261225/einflusswege_auswertung.py wege_24.npy
Ohne Angabe wird der erste Lauf mit vier Richtungen gelesen (wege_alle.npy, schreibt einflusswege.json); mit wege_24.npy
alle 24 Richtungen (schreibt einflusswege_24.json). Zählen soll der Lauf mit 24 Richtungen, wie in 4.2.4.
"""
import json, sys
from pathlib import Path
import numpy as np
RUN = Path("outputs/abschluss_20261115/nachbarrose_t1_punkt"); sys.path.insert(0, str(RUN.resolve()))
import attention_flaeche as af
from model_comparison.explain_t1_run import DIRECTIONS
from model_comparison.thinning_report import Blocks
S = Path(__file__).resolve().parent; vg = af.vg; W = {"attention": "abgelesene Attention", "vorher": "Encoder und Planblock", "mittel": "Schwerpunkt und Mittel der Zustände", "dritte": "über andere Personen"}
SOURCE = sys.argv[1] if len(sys.argv) > 1 else "wege_alle.npy"; TARGET = "einflusswege.json" if SOURCE == "wege_alle.npy" else f"einflusswege_{SOURCE[5:-4]}.json"
R = np.load(S / SOURCE, allow_pickle=True); info = np.load(S / "gemeinsam.npy", allow_pickle=True)[0]
shifts = tuple(json.loads((RUN / "lauf.json").read_text())["verschiebungen_m"]); level = shifts.index(.1); bands = af.eb.wall_bands()
want = {k: n for n, k in enumerate(info["key"])}; slot = {}
for r in R:
    ids = [int(v) for v in r["ziel_id"]]; keys = [k[1] for k in want if k[0] == r["scene"]]
    slot[r["scene"]] = "id" if set(keys) <= set(ids) else "platz" if set(keys) <= set(range(len(ids))) else None
print("Schlüsselart je Szene:", {v: list(slot.values()).count(v) for v in set(slot.values())})
T = [None] * len(want)
for r in R:
    d = np.load(RUN / f"teile/student/szene_{r['scene']:04d}.npz", allow_pickle=True); meta = json.loads(str(d["meta"])); band = bands[f"{(3.0 if '-300-' in meta['aufnahme'] else 3.6):.1f}"]
    ok = vg.validity(d["beobachtet"].astype(float), d["gueltig"].astype(bool), band, DIRECTIONS[24], shifts, np.r_[np.zeros(7), 1.0])[..., level][d["sender"].astype(int)][:, r["dirs"]]
    for z, person in enumerate(r["ziel_id"]):
        n = want.get((r["scene"], int(person)))
        if n is None: continue
        use = ~r["own"][z] & ok.any(1); gate = ok[use]; g = {k: np.where(gate[..., None], v[z][use], 0) for k, v in r["got"].items()}
        L = np.linalg.norm(g["alles"], axis=-1); c = gate.sum(1); unit = g["alles"] / L[..., None].clip(1e-15)
        T[n] = dict(dist=r["dist"][z][use], full=L.sum(1) / c, att=np.nan_to_num(r["weight"][z][use]), along={w: (g[w] * unit).sum(-1).sum(1) / c for w in W}, alone={w: np.linalg.norm(g[w], axis=-1).sum(1) / c for w in W},
                    left=np.linalg.norm(g["alles"] - sum(g[w] for w in W), axis=-1).sum(1) / c)
missing = sum(t is None for t in T); print("Zielpersonen", len(T), "fehlend", missing, "Szenen", len({k[0] for k in want})); assert missing == 0
blocks = Blocks({"record": {"aufnahme": info["aufnahme"], "start": info["start"]}}, frames=20, draws=2000, seed=42); own = blocks.of(info["aufnahme"], info["start"])
def interval(v):
    v = np.asarray(v, float); keep = np.isfinite(v); a, ra = blocks.mean(np.where(keep, v, 0.0), own); b, rb = blocks.mean(keep.astype(float), own)
    lo, hi = np.quantile(ra / rb, [.025, .975]); return [float(100 * a / b), float(100 * lo), float(100 * hi)]
f = lambda x: f"{x[0]:5.1f} ({x[1]:.1f} bis {x[2]:.1f})"
out = {"zielpersonen": len(T), "richtungen_grad": [15 * int(i) for i in R[0]["dirs"]], "verschiebung_m": .1, "wege": {}, "abstand": {}, "attention_gegen": {}}
print("\nAnteil an der gesamten Reaktion in %")
for w, name in W.items(): out["wege"][w] = interval([t["along"][w].sum() / t["full"].sum() for t in T]); print(f"  {name:38s}", f(out["wege"][w]))
out["rest"] = interval([1 - sum(t["along"][w].sum() for w in W) / t["full"].sum() for t in T]); print("  Rest", f(out["rest"]))
# Betrag statt Vorzeichen: Wie gut ergeben die vier Einzelreaktionen zusammen die gesamte Reaktion?
out["rest_betrag"] = interval([t["left"].sum() / t["full"].sum() for t in T]); print("  Rest als Betrag", f(out["rest_betrag"]))
# Gegenprobe ohne Projektion: Längen der vier Einzelreaktionen, auf 100 % gebracht
out["wege_laenge"] = {w: interval([t["alone"][w].sum() / sum(t["alone"][v].sum() for v in W) for t in T]) for w in W}
print("Zur Probe mit Längen statt Projektion: " + ", ".join(f"{W[w]} {out['wege_laenge'][w][0]:.1f}" for w in W))
out["laengen_zur_reaktion"] = interval([sum(t["alone"][w].sum() for w in W) / t["full"].sum() for t in T]); print("  Summe der Längen gegen die gesamte Reaktion", f(out["laengen_zur_reaktion"]))
for lo, hi in ((0, 2), (2, 4), (4, 99)):
    sel = [(t["dist"] > lo) & (t["dist"] <= hi) for t in T]; e = out["abstand"][f"{lo}-{hi}"] = {"reaktion": interval([t["full"][s].sum() / t["full"].sum() for t, s in zip(T, sel)]), "attention_gewicht": interval([t["att"][s].sum() / t["att"].sum() if t["att"].sum() else np.nan for t, s in zip(T, sel)])}
    total = sum(t["full"][s].sum() / t["full"].sum() for t, s in zip(T, sel))
    for w in W: e[w] = 100 * float(sum(t["along"][w][s].sum() / t["full"].sum() for t, s in zip(T, sel)) / total)
    print(f"Nachbarn {lo} bis {hi} m: Reaktion {f(e['reaktion'])}, Attention-Gewicht {f(e['attention_gewicht'])} | davon über " + ", ".join(f"{W[w]} {e[w]:.0f}" for w in W))
close = [t["dist"] <= 4 for t in T]
out["attention_bis_4m"] = 100 * float(sum(t["along"]["attention"][s].sum() / t["full"].sum() for t, s in zip(T, close)) / sum(t["full"][s].sum() / t["full"].sum() for t, s in zip(T, close)))
print(f"Nachbarn bis 4 m zusammen: {out['attention_bis_4m']:.1f} % der Reaktion über die Attention")
cover = lambda a, b: float(np.minimum(a / a.sum(), b / b.sum()).sum()); same = lambda a, b: float(np.argmax(a) == np.argmax(b))
print("\nAbgelesene Attention gegen ...   Deckung | gleicher einflussreichster Nachbar")
for key, name, get in (("alles", "die ganze Reaktion", lambda t: t["full"]), ("weg_attention", "den Weg über die Attention", lambda t: t["alone"]["attention"]), ("weg_vorher", "Encoder und Planblock", lambda t: t["alone"]["vorher"])):
    good = [t["att"].sum() > 0 and get(t).sum() > 0 for t in T]; out["attention_gegen"][key] = {"deckung": interval([cover(t["att"], get(t)) if g else np.nan for t, g in zip(T, good)]), "gleicher": interval([same(t["att"], get(t)) if g else np.nan for t, g in zip(T, good)]), "gleich_verteilt": interval([cover(np.ones(len(t["full"])), get(t)) if g else np.nan for t, g in zip(T, good)]), "zielpersonen": int(sum(good))}
    print(f"  {name:28s}", f(out["attention_gegen"][key]["deckung"]), "|", f(out["attention_gegen"][key]["gleicher"]), "| n", sum(good), "| gleich verteilte Anteile", f(out["attention_gegen"][key]["gleich_verteilt"]))
out["groesster_anteil_median"] = {"ganze Reaktion": 100 * float(np.median([t["full"].max() / t["full"].sum() for t in T])), "Attention-Gewicht": 100 * float(np.median([t["att"].max() / t["att"].sum() for t in T if t["att"].sum() > 0])),
                                  **{W[w]: 100 * float(np.median([t["alone"][w].max() / t["alone"][w].sum() for t in T if t["alone"][w].sum() > 0])) for w in W}}
print("\nGrößter Anteil eines Nachbarn, Median in %:", {k: round(v, 1) for k, v in out["groesster_anteil_median"].items()})
(S / TARGET).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
