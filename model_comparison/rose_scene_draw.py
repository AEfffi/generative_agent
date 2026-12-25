"""Nachbarrosen einer Zielperson zeichnen: Szenenbild, GIF über die Zeit, GIF über die Schubweite, Rosen einzeln.

    D=outputs/abschluss_20261115/rosen_szene_103
    .venv/bin/python -m model_comparison.rose_scene_draw $D --bild 103                # ein Zeitpunkt, Gangansicht
    .venv/bin/python -m model_comparison.rose_scene_draw $D --gif                     # alle Zeitpunkte als GIF
    .venv/bin/python -m model_comparison.rose_scene_draw $D --gif-weiten 103          # ein Zeitpunkt, alle Schubweiten
    .venv/bin/python -m model_comparison.rose_scene_draw $D --einzeln 103             # die Rosen als Polarbilder
    .venv/bin/python -m model_comparison.rose_scene_draw $D --zahlen                  # Tabelle aller Pfeile (CSV)
    .venv/bin/python -m model_comparison.rose_scene_draw $D --gif --nur-pfeile        # statt Rosen nur die Pfeile
    .venv/bin/python -m model_comparison.rose_scene_draw $D --bild 103 --nur-pfeile --gewicht  # Beispielbild mit Attention

Mit den Modellen wird hier nichts gerechnet. Alles kommt aus ``teile/<modell>/bild_<index>.npz`` von
``rose_scene_run.py``; Neuzeichnen dauert Sekunden. Was die Rose ist und wie sie aussieht, steht an drei Stellen:

* ``Stil``: Farben, Größen und Schalter (Gradient, Hälften, Pfeile, Zahlen ein/aus; Bildausschnitt; Tempo des GIFs).
* ``make_rose()``: Die gemessenen Richtungen bestimmen eine glatte Rose (Fourier-Reihe). Ihre Maxima je
  Hälfte bestimmen die zwei blauen Pfeile. Die Zahlentabelle enthält das Maximum des Fits (``staerke_mm``)
  und den größten gemessenen Ausschlag (``maximum_messpunkte_mm``).
* ``Frame.top()``: wer eine Rose bekommt. Standard: die 10 Personen, die Z am stärksten bewegen (``--top``,
  ``--auswahl``), je Modell und Bild neu bestimmt. Alle anderen sind nur als Punkt mit ihrer Bahn markiert.

Rosengröße (``--groesse``)
--------------------------
``wurzel`` (Standard): Die Form jeder Rose ist maßstabsgetreu (näher/weiter, Gradient und Pfeile im selben Maßstab).
Ihre Größe wächst aber nur mit der Wurzel ihrer Stärke: 4-mal so stark = doppelt so groß, höchstens ``rose_max_m``.
So bleibt eine sehr starke Rose klein genug, und schwache sind noch zu sehen. Die Zahl an der Rose ist ihre Stärke
in mm; die Kreise unten rechts sind die Größenlegende. ``linear``: Radius proportional zur Stärke.

Achsenkreuz (``--achse``), alles aus denselben gespeicherten Schüben (die Richtungen liegen im Weltsystem):

* ``linie`` (Standard): x zeigt vom Nachbarn N zur Zielperson Z. Plus-Hälfte = näher, Minus-Hälfte = weiter.
  Hängt nur am Paar, gilt also auch auf freier Fläche, im Kreisbogen oder in einem anderen Gang.
* ``kurs``: x = Laufrichtung von Z (aus den letzten beiden beobachteten Punkten). Plus = Schub in Laufrichtung.
* ``gang``: x = Gangachse (parallel zu den Wänden), in die Richtung, in die Z geht. Nur im Korridor sinnvoll.

Maßstab (``--massstab``): ``gemeinsam`` (eine Bezugsstärke für alle Bilder und Modelle), ``je_meter`` (Stärke ÷
Schubweite; dann ist die Gradient-Rose bei jeder Weite gleich groß und man sieht nur, was sich nichtlinear ändert;
Standard bei ``--gif-weiten``), ``einzeln`` (jede Rose gleich groß, nur Formen vergleichen).

Nur Pfeile (``--nur-pfeile``, 25.11.): Szenenbild und GIFs zeigen statt der Rosen nur Kennzahl (b) wie in der
Auswertung, ohne Glättung: je Hälfte die stärkste gültige der gemessenen Richtungen (blau, echt) und die stärkste
Richtung des Gradienten (orange), abgelesen über alle Richtungen der Hälfte (Regel R1, vom Nutzer am 25.11.
bestätigt). Zeigt der Gradient in eine ungültige Richtung, ist er dünn gestrichelt und die Hälfte wird nicht gewertet.
Gültig (``Frame.valid_directions``) heißt: Der Schub darf N an keinem der beobachteten Punkte einer Person näher
bringen als ``KONTAKT_M`` und keiner Wand näher als ``WAND_M``, sofern es dadurch enger wird als echt. Die Pfeillänge
wächst mit der Wurzel der Stärke; der gemeinsame Maßstab richtet sich nach dem längsten Pfeil (echt oder Gradient).
Die Rose selbst (``--einzeln``, ``--zahlen``) bleibt unverändert.

Im Pfeil-Modus wird die Zukunft von Z (echt und Vorhersage) nur bis zum Messpunkt t+1 gezeichnet; jedes Bild rechnet
ohnehin mit der echten Vergangenheit, nie mit früheren Vorhersagen (offen, nicht geschlossen). ``--ganze-zukunft``
zeigt wieder alle 12 Schritte.

Gewicht (``--gewicht``, nur mit ``--nur-pfeile``, 25.11.): zusätzlich das Gewicht des Modells (MoFlow: Attention
des Decoders; Social-GRU und Policy: Paargewicht) als grüne Linie N→Z, Strichstärke ∝ Gewicht, und sein Rang
„Att. r“. Nachbarn unter den ``gewicht_top`` größten Gewichten, die keine Pfeile haben, bekommen einen Ring. Das
Gewicht hat keine Richtung, deshalb nur Linie und Rang. Gedacht als einzelnes Beispielbild (Entscheidung 25.11.:
„Auswertung + ein Bild“); die Auswertung selbst ist der Rangvergleich in
``outputs/abschluss_20261115/nachbarrose_erster_blick_20261125/attention_rang.py``.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as effects  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, Patch, Rectangle, Wedge  # noqa: E402
from PIL import Image  # noqa: E402

DT_S = 0.4
FINE = np.radians(np.arange(0.0, 360.0, 0.5))  # Raster, auf dem die Rose und ihr Maximum gesucht werden
LABELS = {"student": "MoFlow Student", "teacher_d1_s42": "MoFlow Teacher (s42)",
          "teacher_d1_s43": "MoFlow Teacher (s43)", "gru": "Social-GRU",
          **{f"agent_s{seed}": f"Agenten-Policy (s{seed})" for seed in (42, 43, 44, 45, 46)}}
ORDER = ("teacher_d1_s42", "teacher_d1_s43", "student", "gru", "agent_s42", "agent_s43", "agent_s44", "agent_s45",
         "agent_s46")
AXES = {  # Name, Plus-Hälfte, Minus-Hälfte, Erklärung der grauen Hälfte
    "linie": ("Linie N→Z", "näher", "weiter", "graue Hälfte: Schub zu Z hin (näher)"),
    "kurs": ("Laufrichtung von Z", "mit Z", "gegen Z", "graue Hälfte: Schub in Laufrichtung von Z"),
    "gang": ("Gangachse", "gangab", "gangauf", "graue Hälfte: Schub entlang des Gangs in Gehrichtung von Z"),
}
CRITERIA = {  # Auswahl der Rosen: Name im Bild
    "schub": "stärkster Schub",
    "weg": "Weglassen",
    "gradient": "Gradient s·σ₁",
}
# Gültigkeitsregel der Schubrichtungen (wie gueltige_richtungen.py und die Auswertung der Nachbarrose, 25.11.)
KONTAKT_M = 0.2750649154186249  # Kontaktgrenze: 1-%-Quantil des Abstands zum nächsten Nachbarn am Anker in train
WAND_M = 0.1773190501332283  # 1-%-Quantil des Wandabstands am Anker in train (gueltige_richtungen.py)


@dataclass(frozen=True)
class Stil:
    """Aussehen und Schalter. Ändern hier oder über ``replace(STIL, ...)``; die Rechnung bleibt davon unberührt."""
    blau: str = "#2a78d6"  # echte Antwort (Rose, Pfeile)
    orange: str = "#eb6834"  # Gradient
    tinte: str = "#0b0b0b"
    gedaempft: str = "#52514e"
    flaeche: str = "#fcfcfb"
    gitter: str = "#d9d8d3"
    haelfte: str = "#e6e5e0"  # Plus-Hälfte
    andere: str = "#a9a8a3"  # Personen ohne Rose
    wand: str = "#8a8984"
    aussen: str = "#ecebe6"  # Fläche außerhalb des Gangs (vor, hinter und neben den Wänden)
    groesse: str = "wurzel"  # „wurzel“ oder „linear“ (siehe Kopf der Datei)
    rose_m: float = 0.22  # Radius (m) einer Rose mit der Bezugsstärke
    rose_max_m: float = 0.42  # größter Radius bei „wurzel“
    bezug_mm: float | None = None  # Bezugsstärke; None = Median der gezeichneten Rosen, gerundet auf 1, 2 oder 5
    rose_einzeln_m: float = 0.3  # Maßstab „einzeln“: Radius jeder Rose (m)
    top: int = 10  # so viele Personen bekommen eine Rose (je Modell und Bild)
    auswahl: str = "schub"  # wonach: „schub“ (größter Radius der Rose), „weg“ (Weglassen), „gradient“ (s·σ₁)
    kamera: str = "gang"  # „gang“: ganzer Gang fest; „folgen“: fährt mit Z mit; „fest“: um alle Rosen
    aussen_m: float = 0.8  # Kamera „gang“: so viel Fläche vor und hinter dem Gang (m)
    rand_y_m: float = 0.45  # Kamera „gang“: Rand über und unter den Wänden (m)
    vorne_m: float = 5.0  # Kamera „folgen“: so weit vor Z (in Gehrichtung) reicht das Bild (m)
    hinten_m: float = 3.0  # … und so weit hinter Z
    hoehe_m: float = 4.2  # Kamera „folgen“: Bildhöhe (m)
    fourier: int = 8  # Ordnung der Fourier-Reihe zwischen den Messrichtungen
    zeige_gradient: bool = True
    zeige_haelfte: bool = True
    zeige_pfeile: bool = True
    zeige_linie: bool = True  # gepunktete Linie N→Z
    zeige_messpunkte: bool = False  # die 24 gemessenen Richtungen als Punkte auf der Rose
    zeige_zahlen: bool = True  # Stärke (mm) an jeder Rose
    zeige_vorhersage: bool = True  # vorhergesagte Bahn von Z (Grundlauf)
    zeige_echt: bool = True  # gemessene Bahn von Z in den nächsten 12 Schritten
    zeige_andere: bool = True  # Personen ohne Rose als Punkt
    rand_m: float = 1.3  # Kamera „fest“: Rand um alle Rosen
    breite_zoll: float = 12.5
    dpi: int = 100
    fps: float = 1.0  # Bilder je Sekunde im Zeit-GIF (echt liegen 0,4 s dazwischen)
    start_halten_s: float = 2.0  # erstes Bild so lange zeigen
    ende_halten_s: float = 3.0  # letztes Bild so lange zeigen
    messgrenze_m: float = 1e-5  # wie H6: Antworten darunter zählen nicht und bekommen keine Rose
    mindestabstand_m: float = 0.5  # wie H6: nach dem Näher-Schub noch mindestens so weit auseinander
    nur_pfeile: bool = False  # Szenenbild und GIFs: statt der Rosen nur die Pfeile aus Kennzahl (b), gültige Richtungen
    zeige_gewicht: bool = False  # nur Pfeile: Gewicht/Attention als grüne Linie N→Z und Rang „Att. r“ (Beispielbild, 25.11.)
    gruen: str = "#1baf7a"  # Gewicht/Attention (dritte Farbe nach Blau und Orange; Violett lag zu nah am Blau)
    nur_messpunkt: bool = False  # Zukunft von Z (echt und Vorhersage) nur bis zum Messpunkt zeichnen (Pfeil-Modus)
    gewicht_top: int = 3  # so viele Nachbarn mit dem größten Gewicht bekommen eine Linie, auch ohne Pfeile
    pfeil_m: float = 0.4  # nur Pfeile: Länge (m) des stärksten blauen Pfeils bei der Bezugsstärke
    pfeil_max_m: float = 0.8  # nur Pfeile: größte Länge bei „wurzel“ (ein Pfeil ist dünner als eine Rose, darum länger)

    def masse(self) -> tuple[float, float]:
        """(Größe bei der Bezugsstärke, Deckel) in Bildmetern: Rosenradius oder, bei ``nur_pfeile``, Pfeillänge."""
        return (self.pfeil_m, self.pfeil_max_m) if self.nur_pfeile else (self.rose_m, self.rose_max_m)


STIL = Stil()


# Rechnen (nur aus gespeicherten Schüben) --------------------------------------------------------

def design(theta: np.ndarray, order: int) -> np.ndarray:
    columns = [np.ones_like(theta)]
    for k in range(1, order + 1):
        columns += [np.cos(k * theta), np.sin(k * theta)]
    return np.stack(columns, axis=-1)


def wrap(angle):
    """Winkel nach (−π, π]."""
    return (np.asarray(angle) + np.pi) % (2 * np.pi) - np.pi


def axis_gap_deg(first: float, second: float) -> float:
    """Winkelabstand zweier Achsen (Richtung egal) in Grad, 0–90."""
    return float(abs(np.degrees((first - second + np.pi / 2) % np.pi - np.pi / 2)))


@dataclass
class Rose:
    theta: np.ndarray  # Weltwinkel des feinen Rasters
    r: np.ndarray  # Verschiebung des vorhergesagten Punkts von Z je Schubrichtung (m)
    theta_measured: np.ndarray
    r_measured: np.ndarray
    gradient: np.ndarray  # Vorhersage des Gradienten s·|J u| (m)
    axis: float  # Weltwinkel der x-Achse; sie zeigt in die Plus-Hälfte
    plus: tuple[float, float]  # (Weltwinkel, Stärke in m) des stärksten Schubs in der Plus-Hälfte
    minus: tuple[float, float]
    gradient_arrow: tuple[float, float]  # (Weltwinkel von ±v₁ in der Plus-Hälfte, Stärke s·σ₁)
    line_ratio: float  # A = r(+x) / r(−x)
    removal: float  # Wirkung des Weglassens (m)
    shift: float

    @property
    def peak(self) -> float:
        """Maximum der geglätteten Fourier-Kurve auf dem feinen Winkelraster (m)."""
        return float(self.r.max())

    def strength(self, criterion: str) -> float:
        if criterion == "schub":
            return self.peak
        if criterion == "weg":
            return self.removal
        if criterion == "gradient":
            return self.gradient_arrow[1]
        raise ValueError(f"Unbekannte Auswahl {criterion}")

    def angle(self, which: str) -> float:
        """Winkel des Pfeils zur Achse in Grad: 0 = genau entlang ±x, 90 = seitlich."""
        theta, _ = self.plus if which == "plus" else self.minus
        offset = 0.0 if which == "plus" else np.pi
        return float(abs(np.degrees(wrap(theta - self.axis - offset))))

    def ratio(self, which: str) -> float:
        strength = (self.plus if which == "plus" else self.minus)[1]
        return strength / max(self.gradient_arrow[1], 1e-15)

    def hits(self, which: str) -> bool:
        """„Gradient trifft“ wie im Briefing: höchstens 45° neben ±v₁ und Stärke ½–2× s·σ₁."""
        theta = (self.plus if which == "plus" else self.minus)[0]
        return axis_gap_deg(theta, self.gradient_arrow[0]) <= 45.0 and 0.5 <= self.ratio(which) <= 2.0


def make_rose(vectors: np.ndarray, directions: np.ndarray, jacobian: np.ndarray, shift: float, axis: float,
              removal: float, order: int = 8, fine: np.ndarray = FINE) -> Rose:
    """``vectors`` [D,2]: Änderung des Punkts von Z je Schubrichtung (m); ``jacobian`` [Δx/Δy, x/y] der starren
    Verschiebung. Die Fourier-Reihe glättet die Vektoren (nicht nur ihre Länge) zwischen den Messrichtungen."""
    measured = np.arctan2(directions[:, 1], directions[:, 0])
    # Eine vollständige Harmonische braucht zwei Koeffizienten, der Mittelwert einen weiteren.
    order = min(order, (len(measured) - 1) // 2)
    coefficients = np.linalg.pinv(design(measured, order)) @ vectors.astype(np.float64)
    r = np.linalg.norm(design(fine, order) @ coefficients, axis=-1)
    plus_half = np.cos(fine - axis) > 0
    best_plus, best_minus = np.argmax(np.where(plus_half, r, -np.inf)), np.argmax(np.where(~plus_half, r, -np.inf))
    matrix = jacobian.astype(np.float64)
    unit = np.stack([np.cos(fine), np.sin(fine)], axis=1)
    gradient = np.linalg.norm(unit @ matrix.T, axis=-1) * shift
    _, singular, rows = np.linalg.svd(matrix)
    first = rows[0] if rows[0] @ np.array([np.cos(axis), np.sin(axis)]) >= 0 else -rows[0]
    ends = np.linalg.norm(design(np.array([axis, axis + np.pi]), order) @ coefficients, axis=-1)
    return Rose(theta=fine, r=r, theta_measured=measured, r_measured=np.linalg.norm(vectors, axis=-1),
                gradient=gradient, axis=float(axis), plus=(float(fine[best_plus]), float(r[best_plus])),
                minus=(float(fine[best_minus]), float(r[best_minus])),
                gradient_arrow=(float(np.arctan2(first[1], first[0])), float(shift * singular[0])),
                line_ratio=float(ends[0] / max(ends[1], 1e-15)), removal=float(removal), shift=float(shift))


@dataclass
class Arrows:
    """Kennzahl (b) wie in der Auswertung: nur die gemessenen Richtungen (keine Glättung). Je Hälfte die stärkste
    Richtung, echt nur über gültige Richtungen, Gradient (s·|J u|) über alle Richtungen der Hälfte: Der Gradient wird
    abgelesen, dabei wird niemand geschoben. Liegt seine Richtung auf einer ungültigen Richtung, ist die Hälfte nicht
    bewertbar (Regel R1, 25.11.): Sonst müsste der Gradient auf eine Ersatzrichtung ausweichen und landete oft genau
    dort, wo auch die echte Antwort nur noch hin kann (Randfehler, ``randfehler.py``). Plus-Hälfte = weniger als 90° von
    der Achse, wie bei der Rose; Schlüssel „plus“/„minus“ wie dort."""
    axis: float  # Weltwinkel der x-Achse; sie zeigt in die Plus-Hälfte
    theta: np.ndarray  # [D] Weltwinkel der gemessenen Richtungen
    r: np.ndarray  # [D] echte Antwort (m)
    gradient: np.ndarray  # [D] Vorhersage des Gradienten (m)
    valid: np.ndarray  # [D] Richtung gültig?
    removal: float
    shift: float

    def half(self, which: str) -> np.ndarray:
        """Alle Richtungen der Hälfte; genau 90° zählt wie in der Auswertung zur Minus-Hälfte (weiter)."""
        plus = np.abs(wrap(self.theta - self.axis)) < np.pi / 2
        return plus if which == "plus" else ~plus

    def pick(self, which: str) -> np.ndarray:
        """Gültige Richtungen der Hälfte."""
        return self.valid & self.half(which)

    def _best(self, values: np.ndarray, pick: np.ndarray) -> int | None:
        return int(np.flatnonzero(pick)[np.argmax(values[pick])]) if pick.any() else None

    def real(self, which: str) -> tuple[float, float] | None:
        """(Weltwinkel, Stärke in m) der stärksten gültigen Richtung der Hälfte; None ohne gültige Richtung."""
        best = self._best(self.r, self.pick(which))
        return None if best is None else (float(self.theta[best]), float(self.r[best]))

    def grad(self, which: str) -> tuple[float, float]:
        """(Weltwinkel, Stärke in m) der stärksten Richtung des Gradienten in der Hälfte, über alle Richtungen."""
        best = self._best(self.gradient, self.half(which))
        return float(self.theta[best]), float(self.gradient[best])

    def grad_valid(self, which: str) -> bool:
        """Ist die Richtung des Gradienten-Pfeils der Hälfte selbst gültig?"""
        return bool(self.valid[self._best(self.gradient, self.half(which))])

    def judged(self, which: str) -> bool:
        """Bewertbar: echte Antwort vorhanden und die Richtung des Gradienten selbst gültig (Regel R1)."""
        return bool(self.real(which) is not None and self.grad_valid(which))

    def mean(self, which: str) -> tuple[float, float] | None:
        """Durchschnitt der Hälfte (echt, Gradient) über ihre gültigen Richtungen, nur als Länge."""
        pick = self.pick(which)
        return (float(self.r[pick].mean()), float(self.gradient[pick].mean())) if pick.any() else None

    @property
    def peak(self) -> float:
        """Stärkste gültige echte Antwort (m), 0 ohne gültige Richtung."""
        return float(self.r[self.valid].max()) if self.valid.any() else 0.0

    @property
    def complete(self) -> bool:
        """Hat jede Hälfte mindestens eine gültige Richtung?"""
        return bool(self.pick("plus").any() and self.pick("minus").any())

    @property
    def longest(self) -> float:
        """Längster gezeichneter Pfeil (m): stärkste gültige echte Antwort oder stärkste Richtung des Gradienten.
        Danach richtet sich die Pfeillänge, damit ein weit überschätzender Gradient nicht aus dem Bild läuft."""
        return max(self.peak, float(self.gradient.max()))

    def strength(self, criterion: str) -> float:
        if criterion == "schub":
            return self.peak
        if criterion == "weg":
            return self.removal
        if criterion == "gradient":
            return float(self.gradient.max())
        raise ValueError(f"Unbekannte Auswahl {criterion}")

    def gap(self, which: str) -> float:
        """Winkel zwischen echtem Pfeil und Gradienten-Pfeil der Hälfte in Grad (NaN ohne gültige Richtung)."""
        real, grad = self.real(which), self.grad(which)
        return float(abs(np.degrees(wrap(real[0] - grad[0])))) if real else float("nan")

    def ratio(self, which: str) -> float:
        real, grad = self.real(which), self.grad(which)
        return real[1] / max(grad[1], 1e-15) if real else float("nan")

    def hits(self, which: str) -> bool:
        """Gradient trifft wie in der Auswertung: bewertbar (R1), Richtung höchstens 45° daneben, Stärke ½–2-mal."""
        return bool(self.judged(which) and self.gap(which) <= 45.0 and 0.5 <= self.ratio(which) <= 2.0)

    @property
    def line_ratio(self) -> float:
        """A = stärkste Antwort näher ÷ stärkste Antwort weiter (aus den Maxima der Hälften)."""
        plus, minus = self.real("plus"), self.real("minus")
        return plus[1] / max(minus[1], 1e-15) if plus and minus else float("nan")


def nice(value: float) -> float:
    """Auf 1, 2 oder 5 mal eine Zehnerpotenz runden (für Bezugsstärke und Legende)."""
    if not value > 0:
        return 1e-3
    exponent = np.floor(np.log10(value))
    base = value / 10.0 ** exponent
    step = 1.0 if base < 1.5 else 2.0 if base < 3.5 else 5.0 if base < 7.5 else 10.0
    return float(step * 10.0 ** exponent)


def radius_of(strength: float, reference: float, style: Stil) -> float:
    """Gezeichneter Radius (m) einer Rose der Stärke ``strength`` (gleiche Einheit wie ``reference``)."""
    ratio = max(float(strength), 0.0) / max(float(reference), 1e-15)
    base, cap = style.masse()
    if style.groesse == "linear":
        return base * ratio
    if style.groesse == "wurzel":
        return float(min(base * np.sqrt(ratio), cap))
    raise ValueError(f"Unbekannte Rosengröße {style.groesse}")


def size_factor(rose: Rose, scale_mode: str, reference: float, style: Stil) -> float:
    """Bildmeter je Meter Antwort für diese Rose (Rose, Gradient und Pfeile werden alle damit gezeichnet). Bei
    Pfeilen richtet sich die Größe nach dem längsten Pfeil (echt oder Gradient), damit keiner ausufert."""
    peak = max(rose.longest if isinstance(rose, Arrows) else rose.peak, 1e-15)
    if scale_mode == "einzeln":
        return style.rose_einzeln_m / peak
    value = peak / rose.shift if scale_mode == "je_meter" else peak
    return radius_of(value, reference, style) / peak


# Daten ----------------------------------------------------------------------------------------

@dataclass
class Frame:
    model: str
    index: int
    meta: dict
    ids: np.ndarray
    target: int
    senders: np.ndarray
    sender_ids: np.ndarray
    distance: np.ndarray
    h6: np.ndarray  # [S] gehört der Sender zur H6-Auswahl?
    past: np.ndarray  # [A,P,2]
    valid: np.ndarray  # [A,P]
    prediction: np.ndarray  # [A,F,2]
    truth: np.ndarray  # [A,F,2] gemessene Zukunft (Weltkoordinaten); NaN, wenn nicht gespeichert
    truth_valid: np.ndarray  # [A,F]
    push: np.ndarray  # [S,Richtung,Weite,F,2]
    removal: np.ndarray  # [S,F,2]
    jacobian: np.ndarray  # [F,Δx/Δy,S,x/y]
    weights: np.ndarray  # [F,S] Modellgewicht vom Sender zur Zielperson im Grundlauf
    directions: np.ndarray
    shifts: np.ndarray
    walls: np.ndarray
    walls_valid: np.ndarray
    cache: dict = field(default_factory=dict, repr=False, compare=False)
    kind: str = "bahn"  # Verschiebungsart des Laufs: ganze Bahn starr oder nur der letzte Punkt (27.11.)

    @classmethod
    def load(cls, path: Path, model: str) -> "Frame":
        with np.load(path) as file:
            data = {key: file[key] for key in file.files}
        meta = json.loads(str(data["meta"]))
        past = data["beobachtet"].astype(np.float64)
        truth = data.get("zukunft_echt", np.full_like(data["vorhersage"], np.nan)).astype(np.float64)
        weight_shape = (data["vorhersage"].shape[1], len(data["sender"]))
        weights = np.asarray(data["gewicht"], dtype=np.float64) if "gewicht" in data else np.full(weight_shape, np.nan)
        if weights.shape != weight_shape:
            raise ValueError(f"{path}: Gewicht hat Form {weights.shape}, erwartet {weight_shape}")
        return cls(model=model, index=int(meta["index"]), meta=meta, ids=data["ids"], target=int(data["ziel"]),
                   senders=data["sender"], sender_ids=data["sender_id"], distance=data["abstand_m"],
                   h6=data.get("h6", np.ones(len(data["sender"]), dtype=bool)).astype(bool), past=past,
                   valid=data["gueltig"], prediction=data["vorhersage"].astype(np.float64), truth=truth,
                   truth_valid=data.get("zukunft_gueltig", np.zeros(truth.shape[:2], dtype=bool)).astype(bool),
                   push=data["schub"].astype(np.float64), removal=data["weg"].astype(np.float64),
                   jacobian=data["jacobi"].astype(np.float64), weights=weights, directions=data["richtungen"],
                   shifts=data["verschiebungen_m"], walls=data["waende"], walls_valid=data["waende_gueltig"],
                   kind=meta.get("verschiebungsart", "bahn"))

    def anchor(self, row: int) -> np.ndarray:
        """Letzter beobachteter Punkt (wie in H6: auch der Anker des Achsenkreuzes)."""
        return self.past[int(row), -1]

    def heading(self, row: int) -> np.ndarray:
        points = self.past[int(row)][self.valid[int(row)]]
        step = points[-1] - points[-2] if len(points) >= 2 else np.zeros(2)
        return step / np.linalg.norm(step) if np.linalg.norm(step) > 1e-6 else np.array([1.0, 0.0])

    def course(self, row: int) -> np.ndarray:
        """Gehrichtung über alle beobachteten Punkte (erster → letzter gültiger). Für Beschreibungen wie vorn/links oder
        langsamer/seitlich robuster als ``heading``: Beim Gehen pendelt man, der letzte Schritt allein schwankt in dichten
        Szenen um ±25° (Szene 257, Zielperson 135: −18° bis +33°)."""
        points = self.past[int(row)][self.valid[int(row)]]
        step = points[-1] - points[0] if len(points) >= 2 else np.zeros(2)
        return step / np.linalg.norm(step) if np.linalg.norm(step) > 1e-6 else self.heading(row)

    def axis(self, mode: str, sender: int) -> float:
        if mode == "linie":
            vector = self.anchor(self.target) - self.anchor(self.senders[sender])
        elif mode == "kurs":
            vector = self.heading(self.target)
        elif mode == "gang":
            vector = np.array([1.0 if self.heading(self.target)[0] >= 0 else -1.0, 0.0])
        else:
            raise ValueError(f"Unbekannte Achse {mode}")
        return float(np.arctan2(vector[1], vector[0]))

    def level(self, shift: float) -> int:
        found = np.flatnonzero(np.isclose(self.shifts, shift))
        if not len(found):
            raise SystemExit(f"Schubweite {shift} m nicht gerechnet; vorhanden: {list(self.shifts)}")
        return int(found[0])

    def roses(self, mode: str, shift: float, step: int, order: int) -> list[Rose]:
        if not 1 <= step <= self.push.shape[3]:
            raise ValueError(f"Vorhersageschritt {step} liegt außerhalb von 1 bis {self.push.shape[3]}")
        key = (mode, round(float(shift), 6), int(step), int(order))
        if key not in self.cache:
            level, k = self.level(shift), step - 1
            self.cache[key] = [make_rose(self.push[sender, :, level, k], self.directions, self.jacobian[k, :, sender],
                                         shift, self.axis(mode, sender), float(np.linalg.norm(self.removal[sender, k])),
                                         order)
                               for sender in range(len(self.senders))]
        return self.cache[key]

    def wall_gap(self, points: np.ndarray) -> np.ndarray:
        """Abstand [...] zur nächsten Wand (m): positiv im Gang, negativ jenseits der Wand; NaN, wo in x keine Wand
        steht. Braucht die zwei Längswände des Gangs, sonst überall NaN (dann gibt es keine Wandregel)."""
        walls = self.walls[self.walls_valid.astype(bool)].astype(np.float64)
        gap = np.full(points.shape[:-1], np.nan)
        if len(walls) != 2:
            return gap
        middle = walls[..., 1].mean()
        x, y = points[..., 0], points[..., 1]
        for segment in walls:
            height = segment[:, 1].mean()
            here = (x >= segment[:, 0].min()) & (x <= segment[:, 0].max())
            gap = np.where(here, np.fmin(gap, y - height if height < middle else height - y), gap)
        return gap

    def blocked(self, shift: float) -> tuple[np.ndarray, np.ndarray]:
        """([S,D], [S,D]): Würde der starre Schub N an einem seiner gültigen beobachteten Punkte einer Person (Z oder
        Dritte) näher bringen als ``KONTAKT_M`` bzw. einer Wand näher als ``WAND_M``? Nur, wenn es dadurch enger wird
        als echt: Wer schon echt so nah war, macht eine Richtung nicht ungültig, die ihn wieder wegschiebt.
        Bei ``kind == "punkt"`` wird nur der letzte Punkt verschoben; die anderen bleiben echt und sperren nie."""
        key = ("gesperrt", round(float(shift), 6))
        if key not in self.cache:
            people = np.zeros((len(self.senders), len(self.directions)), dtype=bool)
            wall = np.zeros_like(people)
            directions = self.directions.astype(np.float64)
            for slot, row in enumerate(int(value) for value in self.senders):
                mine = self.valid[row].astype(bool)
                if not mine.any():
                    continue
                others = np.arange(len(self.past)) != row
                both = mine[None] & self.valid[others].astype(bool)  # [M,P]
                old = np.linalg.norm(self.past[row][None] - self.past[others], axis=-1)  # [M,P]
                if self.kind == "bahn":
                    moved = self.past[row][None] + shift * directions[:, None]  # [D,P,2]
                else:  # nur der letzte Punkt
                    moved = np.repeat(self.past[row][None], len(directions), axis=0)
                    moved[:, -1] += shift * directions
                new = np.linalg.norm(moved[:, None] - self.past[others][None], axis=-1)  # [D,M,P]
                people[slot] = (both[None] & (new < KONTAKT_M) & (new < old[None])).any(axis=(1, 2))
                old_wall, new_wall = self.wall_gap(self.past[row]), self.wall_gap(moved)  # [P], [D,P]
                wall[slot] = (mine[None] & (new_wall < WAND_M) & (new_wall < old_wall[None])).any(axis=1)
            self.cache[key] = (people, wall)
        return self.cache[key]

    def valid_directions(self, shift: float) -> np.ndarray:
        """[S,D]: Schubrichtung gültig (weder in eine Person noch in eine Wand, siehe ``blocked``)?"""
        people, wall = self.blocked(shift)
        return ~(people | wall)

    def arrows(self, mode: str, shift: float, step: int) -> list[Arrows]:
        """Kennzahl (b) je Sender aus den gemessenen Richtungen, nur gültige (siehe ``Arrows``)."""
        if not 1 <= step <= self.push.shape[3]:
            raise ValueError(f"Vorhersageschritt {step} liegt außerhalb von 1 bis {self.push.shape[3]}")
        key = ("pfeile", mode, round(float(shift), 6), int(step))
        if key not in self.cache:
            level, k = self.level(shift), step - 1
            directions = self.directions.astype(np.float64)
            theta = np.arctan2(directions[:, 1], directions[:, 0])
            valid = self.valid_directions(shift)
            self.cache[key] = [
                Arrows(axis=self.axis(mode, sender), theta=theta,
                       r=np.linalg.norm(self.push[sender, :, level, k], axis=-1),
                       gradient=shift * np.linalg.norm(directions @ self.jacobian[k, :, sender].T, axis=-1),
                       valid=valid[sender], removal=float(np.linalg.norm(self.removal[sender, k])), shift=float(shift))
                for sender in range(len(self.senders))]
        return self.cache[key]

    def influence(self, shift: float, step: int = 1) -> np.ndarray:
        """[S] Einfluss je Sender (m, 28.11.): echte Antwort von Z im Mittel über die gültigen Richtungen, also die Fläche
        unter der blauen Rose, wenn man sie über den Richtungen aufrollt, geteilt durch die Zahl der Richtungen; NaN ohne
        gültige Richtung. Anteil = Einfluss ÷ Summe über alle Sender. Z selbst wird nie verschoben und zählt nicht mit."""
        return np.array([item.r[item.valid].mean() if item.valid.any() else np.nan
                         for item in self.arrows("linie", shift, step)])

    def items(self, mode: str, shift: float, step: int, style: Stil) -> list:
        """Was im Szenenbild je Sender gezeichnet wird: Pfeile (``style.nur_pfeile``) oder Rosen."""
        return self.arrows(mode, shift, step) if style.nur_pfeile else self.roses(mode, shift, step, style.fourier)

    def top(self, roses: list, style: Stil) -> list[int]:
        """Sender mit Rose: die ``style.top`` stärksten nach ``style.auswahl`` über der Messgrenze, stärkster zuerst."""
        values = np.array([rose.strength(style.auswahl) for rose in roses])
        peaks = np.array([rose.peak for rose in roses])
        chosen = [int(sender) for sender in np.argsort(-values, kind="stable")
                  if values[sender] >= style.messgrenze_m and peaks[sender] >= style.messgrenze_m]
        return chosen[:style.top]

    def counts(self, sender: int, shift: float, rose, style: Stil) -> bool:
        """Zählt das Paar in der Auswertung? Rose: Messgrenze und Mindestabstand nach dem Näher-Schub wie in H6.
        Pfeile: Messgrenze und in beiden Hälften mindestens eine gültige Richtung (die Gültigkeit ersetzt die H6-Regel)."""
        if isinstance(rose, Arrows):
            return bool(rose.peak >= style.messgrenze_m and rose.complete)
        return bool(rose.peak >= style.messgrenze_m and self.distance[sender] - shift >= style.mindestabstand_m)

    def corridor(self) -> tuple[float, float, float, float] | None:
        """(x_min, x_max, y_min, y_max) des Gangs aus den Wänden, sonst None."""
        walls = self.walls[self.walls_valid.astype(bool)]
        if not len(walls):
            return None
        return (float(walls[..., 0].min()), float(walls[..., 0].max()), float(walls[..., 1].min()),
                float(walls[..., 1].max()))


def load_run(folder: Path, models: list[str] | None, *, common_only: bool = True) -> tuple[dict, dict[str, dict[int, Frame]]]:
    """Gemeinsame Bilder für Modelltafeln, auf Wunsch alle fertigen Bilder je Modell für Einzelvergleiche."""
    stamp = json.loads((folder / "lauf.json").read_text(encoding="utf-8"))
    available = [name for name in ORDER if (folder / "teile" / name).is_dir()]
    chosen = [name for name in (models or available) if name in available]
    if not chosen:
        raise SystemExit(f"Keine Modelle in {folder / 'teile'}")
    frames = {name: {int(path.stem.split("_")[1]): Frame.load(path, name)
                     for path in sorted((folder / "teile" / name).glob("bild_*.npz"))} for name in chosen}
    if not common_only:
        finished = {name: items for name, items in frames.items() if items}
        if not finished:
            raise SystemExit("Noch keine fertigen Szenen in den gewählten Modellordnern")
        return stamp, finished
    common = sorted(set.intersection(*(set(value) for value in frames.values())))
    if not common:
        raise SystemExit("Keine Szene, die alle gewählten Modelle haben")
    return stamp, {name: {index: frames[name][index] for index in common} for name in chosen}


def reference_strength(run: dict[str, dict[int, Frame]], indices: list[int], mode: str, shifts: list[float],
                       step: int, scale_mode: str, style: Stil, select_shift: float | None = None) -> float:
    """Bezugsstärke der Rosengröße, gleich für alle Modelle und Bilder, gerundet auf 1, 2 oder 5.

    So gewählt, dass die stärkste gezeichnete Rose gerade ``rose_max_m`` groß wird (bei „wurzel“: Bezug =
    Stärke · (rose_m / rose_max_m)², bei „linear“: Stärke · rose_m / rose_max_m). Durch das Runden kann eine
    Rose knapp an die Grenze stoßen.
    """
    if style.bezug_mm is not None and scale_mode == "gemeinsam":
        return style.bezug_mm / 1000.0
    values = []
    for frames in run.values():
        for index in indices:
            frame = frames[index]
            for shift in shifts:
                roses = frame.items(mode, shift, step, style)
                chooser = roses if select_shift is None else frame.items(mode, select_shift, step, style)
                for sender in frame.top(chooser, style):
                    item = roses[sender]
                    values.append((item.longest if isinstance(item, Arrows) else item.peak)
                                  / (shift if scale_mode == "je_meter" else 1.0))
    values = [value for value in values if value > 0]
    if not values:
        return 1e-3
    base, cap = style.masse()
    ratio = base / cap
    return nice(max(values) * (ratio ** 2 if style.groesse == "wurzel" else ratio))


# Zeichnen -------------------------------------------------------------------------------------

def de(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def mm(value_m: float) -> str:
    """Stärke in mm, mit so vielen Stellen, dass auch kleine Werte lesbar bleiben."""
    value = value_m * 1000.0
    return de(value, 0 if value >= 20 else 1 if value >= 0.95 else 2 if value >= 0.095 else 3)


def arrow(ax, start, end, color, dashed=False, width=1.4):
    ax.annotate("", xy=end, xytext=start, zorder=6, annotation_clip=True,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=width, ls=(0, (3, 2)) if dashed else "-",
                                mutation_scale=7, shrinkA=0, shrinkB=0))


def draw_rose(ax, center: np.ndarray, rose: Rose, size: float, style: Stil, faint: bool = False) -> None:
    """Eine Rose in Weltkoordinaten um den Nachbarn. ``size`` rechnet Antwort (m) in Bildmeter um."""
    alpha = 0.4 if faint else 1.0
    unit = np.stack([np.cos(rose.theta), np.sin(rose.theta)], axis=1)
    if style.zeige_haelfte:  # nur so groß wie die echte Rose, auch wenn der Gradient weit darüber hinausgeht
        degrees = np.degrees(rose.axis)
        ax.add_patch(Wedge(center, size * rose.peak * 1.15, degrees - 90, degrees + 90, facecolor=style.haelfte,
                           edgecolor="none", alpha=0.6 * alpha, zorder=2))
    if style.zeige_gradient:
        curve = center + size * rose.gradient[:, None] * unit
        ax.plot(*np.vstack([curve, curve[:1]]).T, color=style.orange, lw=1.0, ls=(0, (3, 2)), alpha=alpha, zorder=4)
    curve = center + size * rose.r[:, None] * unit
    ax.fill(*curve.T, color=style.blau, alpha=0.12 * alpha, lw=0, zorder=3)
    ax.plot(*np.vstack([curve, curve[:1]]).T, color=style.blau, lw=1.3, alpha=alpha, zorder=5)
    if style.zeige_messpunkte:
        points = center + size * rose.r_measured[:, None] * np.stack(
            [np.cos(rose.theta_measured), np.sin(rose.theta_measured)], axis=1)
        ax.scatter(*points.T, s=6, color=style.blau, edgecolor=style.flaeche, linewidth=0.4, zorder=6, alpha=alpha)
    if style.zeige_pfeile and not faint:
        for theta, strength in (rose.plus, rose.minus):
            arrow(ax, center, center + size * strength * np.array([np.cos(theta), np.sin(theta)]), style.blau)
        if style.zeige_gradient:
            theta, strength = rose.gradient_arrow
            for sign in (1.0, -1.0):
                arrow(ax, center, center + sign * size * strength * np.array([np.cos(theta), np.sin(theta)]),
                      style.orange, dashed=True, width=1.0)


def draw_arrows(ax, center: np.ndarray, item: Arrows, size: float, style: Stil) -> float:
    """Kennzahl (b) um den Nachbarn: je Hälfte der Gradient (orange, breit) und darüber die echte Antwort (blau,
    schmal). Liegen beide übereinander, sieht man blau mit orangem Rand. Zeigt der Gradient in eine ungültige
    Richtung, ist er dünn gestrichelt (die Hälfte wird nicht bewertet). Gibt zurück, wie weit die Pfeile unter den
    Nachbarn reichen (m), damit die Zahl darunter frei steht."""
    below = 0.0
    for which in ("plus", "minus"):
        valid = item.grad_valid(which)
        for found, color, width, dashed in ((item.grad(which), style.orange, 2.6 if valid else 1.1, not valid),
                                            (item.real(which), style.blau, 1.3, False)):
            if found is None:
                continue
            theta, strength = found
            end = center + size * strength * np.array([np.cos(theta), np.sin(theta)])
            arrow(ax, center, end, color, dashed=dashed, width=width)
            below = max(below, float(center[1] - end[1]))
    return below


def view_corridor(frame: Frame, style: Stil):
    """Kamera „gang“: der ganze Gang, dazu ``aussen_m`` vor und hinter ihm; für alle Bilder gleich."""
    box = frame.corridor()
    if box is None:
        return view_of([frame], style)
    x0, x1, y0, y1 = box
    return (x0 - style.aussen_m, x1 + style.aussen_m), (y0 - style.rand_y_m, y1 + style.rand_y_m)


def view_for(frame: Frame, style: Stil):
    """Kamera „folgen“: fester Ausschnitt um Z; der Gang bleibt in der Mitte, solange Z mindestens 1 m vom Rand ist."""
    target = frame.anchor(frame.target)
    box = frame.corridor()
    middle = float((box[2] + box[3]) / 2) if box else float(target[1])
    half = style.hoehe_m / 2
    centre = float(np.clip(middle, target[1] - half + 1.0, target[1] + half - 1.0))
    ahead, behind = (style.vorne_m, style.hinten_m) if frame.heading(frame.target)[0] >= 0 else (style.hinten_m, style.vorne_m)
    return (float(target[0] - behind), float(target[0] + ahead)), (centre - half, centre + half)


def view_of(frames: list[Frame], style: Stil):
    """Kamera „fest“: ein Bildausschnitt über alle Bilder, Z und alle Personen mit Rose, mindestens der Gang."""
    points = [frame.anchor(frame.target) for frame in frames]
    for frame in frames:
        roses = frame.items("linie", float(frame.shifts[0]), 1, style)
        points += [frame.anchor(frame.senders[sender]) for sender in frame.top(roses, style)]
    points = np.stack(points)
    low, high = points.min(0) - style.rand_m, points.max(0) + style.rand_m
    boxes = [frame.corridor() for frame in frames if frame.corridor() is not None]
    if boxes:
        low[1], high[1] = min(low[1], min(b[2] for b in boxes) - 0.3), max(high[1], max(b[3] for b in boxes) + 0.3)
    return (float(low[0]), float(high[0])), (float(low[1]), float(high[1]))


def visible(point: np.ndarray, view) -> bool:
    (x0, x1), (y0, y1) = view
    return bool(x0 <= point[0] <= x1 and y0 <= point[1] <= y1)


def draw_scene(ax, frame: Frame, roses: list[Rose], chosen: list[int], factor, style: Stil, step: int, view) -> int:
    """Gang, alle Personen, Rosen der Auswahl und Z. Gibt zurück, wie viele Rosen außerhalb des Bildes lägen."""
    (x0, x1), (y0, y1) = view
    box = frame.corridor()
    ax.set_facecolor(style.flaeche)
    if box is not None:  # außerhalb des Gangs grau, der Gang selbst hell, die Wände als dicke Linien
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=style.aussen, edgecolor="none", zorder=0))
        ax.add_patch(Rectangle((box[0], box[2]), box[1] - box[0], box[3] - box[2], facecolor=style.flaeche,
                               edgecolor="none", zorder=0))
        for segment, ok in zip(frame.walls, frame.walls_valid):
            if ok:
                ax.plot(segment[:, 0], segment[:, 1], color=style.wand, lw=3.0, solid_capstyle="butt", zorder=1)
        for x, side in ((box[0], "right"), (box[1], "left")):
            if x0 < x < x1:
                ax.text(x + (-0.08 if side == "right" else 0.08), (box[2] + box[3]) / 2, "Gangende", rotation=90,
                        ha=side, va="center", fontsize=6.5, color=style.wand, zorder=1)
    with_rose = {int(frame.senders[sender]) for sender in chosen}
    for row in range(len(frame.ids)):  # alle Personen mit Anker: Bahn und Punkt
        if row == frame.target or not frame.valid[row, -1] or (row not in with_rose and not style.zeige_andere):
            continue
        points = frame.past[row][frame.valid[row]]
        color = style.gedaempft if row in with_rose else style.andere
        ax.plot(*points.T, color=color, lw=0.8, alpha=0.6, zorder=2)
        ax.scatter(*points[-1], s=14 if row in with_rose else 9, color=color, zorder=7, linewidth=0)
    target = frame.anchor(frame.target)
    outside = 0
    weights = frame.weights[step - 1]
    weighted = bool(style.zeige_gewicht and np.isfinite(weights).any())
    weight_rank = np.empty(len(weights), dtype=int)  # 1 = größtes Gewicht zu Z
    weight_rank[np.argsort(-np.nan_to_num(weights, nan=-1.0), kind="stable")] = np.arange(1, len(weights) + 1)
    for sender in chosen:
        rose, center = roses[sender], frame.anchor(frame.senders[sender])
        if not visible(center, view):
            outside += 1
            continue
        size = factor(rose)
        if style.zeige_linie and not weighted:
            ax.plot(*np.stack([center, target]).T, color=style.gedaempft, lw=0.6, ls=(0, (1, 2.5)), zorder=2)
        if isinstance(rose, Arrows):
            reach = max(draw_arrows(ax, center, rose, size, style), 0.06)
        else:
            draw_rose(ax, center, rose, size, style, faint=not frame.counts(sender, rose.shift, rose, style))
            reach = max(size * rose.peak, 0.1)
        if style.zeige_zahlen:
            label_x = float(np.clip(center[0], x0 + 0.2, x1 - 0.2))  # am Bildrand nach innen rücken, sonst abgeschnitten
            ax.text(label_x, center[1] - reach - 0.04, mm(rose.peak), ha="center", va="top", fontsize=6.5,
                    color=style.tinte, zorder=8, clip_on=True,
                    path_effects=[effects.withStroke(linewidth=2.2, foreground=style.flaeche)])
            if weighted:
                ax.text(label_x, center[1] - reach - 0.2, f"Att. {weight_rank[sender]}", ha="center", va="top",
                        fontsize=6.2, color=style.gedaempft, zorder=8, clip_on=True,
                        path_effects=[effects.withStroke(linewidth=2.2, foreground=style.flaeche)])
    if weighted:  # Gewicht als Linie N→Z: alle mit Pfeilen und die Gewichts-Spitze, auch ohne Pfeile
        strongest = float(np.nanmax(weights)) if np.isfinite(weights).any() and np.nanmax(weights) > 0 else 1.0
        extra = [int(sender) for sender in np.argsort(-np.nan_to_num(weights, nan=-1.0))[:style.gewicht_top]
                 if int(sender) not in chosen]
        for sender in list(chosen) + extra:
            center = frame.anchor(frame.senders[sender])
            if not visible(center, view) or not np.isfinite(weights[sender]):
                continue
            ax.plot(*np.stack([center, target]).T, color=style.gruen, alpha=0.45, solid_capstyle="round", zorder=2,
                    lw=0.3 + 4.7 * float(weights[sender]) / strongest)
            if sender in extra:  # die Attention nennt ihn, der Eingriff nicht: Ring statt Pfeil
                ax.scatter(*center, s=70, facecolor="none", edgecolor=style.gruen, linewidth=1.3, zorder=7)
                ax.text(center[0], center[1] - 0.14, f"Att. {weight_rank[sender]}", ha="center", va="top", fontsize=6.2,
                        color=style.gedaempft, zorder=8, clip_on=True,
                        path_effects=[effects.withStroke(linewidth=2.2, foreground=style.flaeche)])
    past = frame.past[frame.target][frame.valid[frame.target]]
    ax.plot(*past.T, color=style.tinte, lw=1.6, zorder=8)
    if style.zeige_echt and frame.truth_valid[frame.target].any():
        horizon = step if style.nur_messpunkt else None  # nur bis zum Messpunkt (t+1), sonst alle 12 Schritte
        truth = np.vstack([target, frame.truth[frame.target][:horizon][frame.truth_valid[frame.target][:horizon]]])
        ax.plot(*truth.T, color=style.gedaempft, lw=1.1, zorder=8, marker="o", markersize=2.2)
    if style.zeige_vorhersage:
        path = np.vstack([target, frame.prediction[frame.target][:step if style.nur_messpunkt else None]])
        ax.plot(*path.T, color=style.tinte, lw=1.0, ls=(0, (2, 2)), zorder=8)
        ax.scatter(*frame.prediction[frame.target, step - 1], s=24, facecolor=style.flaeche, edgecolor=style.tinte,
                   linewidth=1.1, zorder=9)
    ax.scatter(*target, s=55, color=style.tinte, edgecolor=style.flaeche, linewidth=1.4, zorder=10)
    ax.text(target[0], target[1] + 0.16, "Z", ha="center", va="bottom", fontsize=9, fontweight="bold", color=style.tinte,
            zorder=10, path_effects=[effects.withStroke(linewidth=2.5, foreground=style.flaeche)])
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=7, colors=style.gedaempft)
    for spine in ax.spines.values():
        spine.set_color(style.gitter)
    return outside


def summary(frame: Frame, roses: list[Rose], chosen: list[int], shift: float, style: Stil, names: tuple[str, str],
            outside: int, step: int = 1) -> str:
    if not chosen:
        return "keine Antwort über der Messgrenze"
    counted = [roses[sender] for sender in chosen if frame.counts(sender, shift, roses[sender], style)]
    noun = "Nachbarn mit Pfeilen" if style.nur_pfeile else "Rosen"
    text = f"{len(chosen)} {noun} · stärkste {mm(max(roses[sender].peak for sender in chosen))} mm"
    if counted:
        plus, minus = sum(rose.hits("plus") for rose in counted), sum(rose.hits("minus") for rose in counted)
        if style.nur_pfeile:  # nur bewertbare Hälften zählen (Regel R1)
            judged = [sum(rose.judged(which) for rose in counted) for which in ("plus", "minus")]
        else:
            judged = [len(counted)] * 2
        text += (f" · Gradient trifft {names[0]} {plus}/{judged[0]}, {names[1]} {minus}/{judged[1]}"
                 f" · A (Median) {de(float(np.median([rose.line_ratio for rose in counted])), 2)}")
    weights = frame.weights[step - 1]
    if style.nur_pfeile and style.zeige_gewicht and np.isfinite(weights).any():
        rank = int(np.sum(np.nan_to_num(weights, nan=-1.0) > np.nan_to_num(weights[chosen[0]], nan=-1.0))) + 1
        text += f" · stärkster Nachbar bei der Attention auf Rang {rank}"
    if outside:
        text += f" · {outside} außerhalb des Bildes"
    return text


def size_legend(fig, ax, view, reference: float, scale_mode: str, style: Stil, rect) -> None:
    """Größenlegende: Kreise für ⅕, 1 und 3 Bezugsstärken, im selben Maßstab (Meter) wie die Szenenbilder."""
    ax.apply_aspect()
    width_in = fig.get_size_inches()[0] * ax.get_position().width
    inch_per_m = width_in / (view[0][1] - view[0][0])
    legend = fig.add_axes(rect)
    legend.set_axis_off()
    figure_in = fig.get_size_inches()
    width_m, height_m = rect[2] * figure_in[0] / inch_per_m, rect[3] * figure_in[1] / inch_per_m
    legend.set_xlim(0, width_m)
    legend.set_ylim(0, height_m)
    unit = "mm" if scale_mode == "gemeinsam" else "mm je m Schub"
    values = [nice(reference / 5), reference, nice(3 * reference)]
    radii = [radius_of(value, reference, style) for value in values]
    middle = 0.06 + (0.1 if style.nur_pfeile else max(radii))
    x = 0.05
    for value, radius in zip(values, radii):  # Kreis (oder Pfeil), rechts daneben die Stärke
        if style.nur_pfeile:
            arrow(legend, (x, middle), (x + radius, middle), style.blau, width=1.3)
            x += radius
        else:
            x += radius
            legend.add_patch(Circle((x, middle), radius, facecolor=style.blau, alpha=0.12, edgecolor="none"))
            legend.add_patch(Circle((x, middle), radius, facecolor="none", edgecolor=style.blau, lw=1.2))
            x += radius
        legend.text(x + 0.04, middle, f"{value * 1000:g}".replace(".", ","), ha="left", va="center",
                    fontsize=7.5, color=style.tinte)
        x += 0.42
    growth = "wächst mit der Wurzel der Stärke" if style.groesse == "wurzel" else "proportional zur Stärke"
    what = (f"Länge des längsten Pfeils in {unit}\n({growth};\nalle Pfeile eines Nachbarn im selben Maßstab)"
            if style.nur_pfeile else f"Rosengröße in {unit}\n({growth})")
    legend.text(0.02, height_m, what, ha="left", va="top", fontsize=7, color=style.gedaempft, linespacing=1.3)


def scene_figure(frames: dict[str, Frame], mode: str, shift: float, step: int, scale_mode: str, reference: float,
                 view, style: Stil, start: int, stamp: dict, title_extra: str = "", select_shift: float | None = None):
    models = list(frames)
    frame0 = next(iter(frames.values()))
    if view is None:  # Kamera „folgen“
        view = view_for(frame0, style)
    (x0, x1), (y0, y1) = view
    row_height = (style.breite_zoll - 0.8) * (y1 - y0) / (x1 - x0) + 0.32  # 0,8 Zoll für Achsenzahlen und Ränder
    top_in, bottom_in = 0.62, 1.55
    height = row_height * len(models) + top_in + bottom_in
    fig, axes = plt.subplots(len(models), 1, figsize=(style.breite_zoll, height), squeeze=False, sharex=True)
    fig.patch.set_facecolor(style.flaeche)
    label, plus, minus, half = AXES[mode]

    def factor_of(rose):
        return size_factor(rose, scale_mode, reference, style)

    for ax, model in zip(axes[:, 0], models):
        frame = frames[model]
        roses = frame.items(mode, shift, step, style)
        chooser = roses if select_shift is None else frame.items(mode, select_shift, step, style)
        chosen = frame.top(chooser, style)
        outside = draw_scene(ax, frame, roses, chosen, factor_of, style, step, view)
        ax.set_title(LABELS.get(model, model), loc="left", fontsize=9.5, color=style.tinte, fontweight="bold")
        ax.set_title(summary(frame, roses, chosen, shift, style, (plus, minus), outside, step), loc="right", fontsize=8,
                     color=style.gedaempft)
    seconds, total = (frame0.index - start) * DT_S, (int(stamp["bis"]) - start) * DT_S
    box = frame0.corridor()
    corridor = "" if box is None else f", Gang {de(box[3] - box[2], 1)} m breit"
    choice = "" if style.auswahl == "schub" else f" (gewählt nach {CRITERIA[style.auswahl]})"
    what = (f"Pfeile für die {style.top} stärksten Nachbarn{choice} · je Hälfte die stärkste gültige der "
            f"{len(frame0.directions)} gemessenen Richtungen · Zahl = stärkste gültige Antwort in mm" if style.nur_pfeile
            else f"Rosen für die {style.top} stärksten Nachbarn{choice} · Zahl an der Rose = Maximum der geglätteten "
                 "Kurve in mm")
    fig.suptitle(f"Echte Messdaten (bi2009, val): Aufnahme {frame0.meta['aufnahme']}{corridor} · Zielperson "
                 f"{int(frame0.ids[frame0.target])} · Szene {frame0.index} · t = {de(seconds, 1)} s von {de(total, 1)} s\n"
                 f"Schub {de(shift * 100, 0)} cm · Antwort: Verschiebung des Punkts von Z bei t+{step} ({de(step * DT_S, 1)} s)"
                 f" · Achse: {label}{title_extra}\n{what}",
                 fontsize=9.5, color=style.tinte, y=1 - 0.08 / height)
    if style.nur_pfeile:
        handles = [Line2D([], [], color=style.blau, lw=1.4, marker=">", markersize=4,
                          label=f"echt: stärkste Schubrichtung je Hälfte ({plus} / {minus}), Länge = Antwort"),
                   Line2D([], [], color=style.orange, lw=2.6, marker=">", markersize=5,
                          label="Gradient: seine stärkste Richtung je Hälfte (abgelesen, über alle Richtungen)"),
                   Line2D([], [], color=style.orange, lw=1.1, ls=(0, (3, 2)),
                          label="gestrichelt: Gradient zeigt in ungültige Richtung, Hälfte nicht gewertet"),
                   Line2D([], [], color=style.gedaempft, lw=0.8, ls=(0, (1, 2.5)),
                          label=f"Linie N→Z (trennt {plus} und {minus})"),
                   Line2D([], [], lw=0, label=f"nur gültige Richtungen (N nicht näher als {de(KONTAKT_M * 100, 0)} cm an "
                                              f"Personen, {de(WAND_M * 100, 0)} cm an Wänden)")]
        if style.zeige_gewicht:  # die gepunktete Linie N→Z wird zur Gewichtslinie
            handles[3] = Line2D([], [], color=style.gruen, lw=3.0, alpha=0.45,
                                label="Gewicht/Attention N→Z (Strich ∝ Gewicht, größtes im Bild = dickster); Att. r = Rang")
            handles.insert(4, Line2D([], [], color=style.gruen, lw=0, marker="o", markersize=7, markerfacecolor="none",
                                     label=f"Ring: unter den {style.gewicht_top} größten Gewichten, aber ohne Pfeil"))
    else:
        handles = [Line2D([], [], color=style.blau, lw=1.6, label="gemessene Antworten, mit Fourier-Reihe geglättet"),
                   Line2D([], [], color=style.blau, lw=1.6, alpha=0.4,
                          label=f"blass: zählt nicht (nach Schub < {de(style.mindestabstand_m, 1)} m an Z)"),
                   Line2D([], [], color=style.orange, lw=1.1, ls=(0, (3, 2)), label="Gradient (linear), Pfeil ±v₁"),
                   Line2D([], [], color=style.blau, lw=1.4, marker=">", markersize=4,
                          label=f"stärkster Schub je Hälfte ({plus} / {minus})"),
                   Patch(facecolor=style.haelfte, label=half)]
    handles += [  # zweite Spalte: die Szene (Z und die anderen)
        Line2D([], [], color=style.tinte, lw=1.6, label="bisheriger Weg von Z (Eingabe der Modelle)"),
        Line2D([], [], color=style.gedaempft, lw=1.1, marker="o", markersize=2.5, label="gemessene Zukunft von Z (echt)"),
        Line2D([], [], color=style.tinte, lw=1.0, ls=(0, (2, 2)), marker="o", markersize=4,
               markerfacecolor=style.flaeche, label=f"Vorhersage von Z, Kreis = t+{step}"),
        Line2D([], [], color=style.andere, lw=0, marker="o", markersize=4,
               label=f"andere Personen (ohne {'Pfeile' if style.nur_pfeile else 'Rose'})"),
        Patch(facecolor=style.aussen, label="außerhalb des Gangs")]
    fig.tight_layout(rect=(0, bottom_in / height, 1, 1 - top_in / height), h_pad=0.4)
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.01, 0.06 / height), ncol=2, frameon=False,
               fontsize=7.5, columnspacing=2.0, handlelength=1.8, labelspacing=0.35)
    if scale_mode != "einzeln":
        size_legend(fig, axes[0, 0], view, reference, scale_mode, style,
                    (0.745, 0.05 / height, 0.25, (bottom_in - 0.3) / height))
    return fig


def polar_figure(frames: dict[str, Frame], mode: str, shift: float, step: int, style: Stil, start: int):
    """Die Rosen als eigene Polarbilder: Zeilen = Modelle, Spalten = Personen mit Rose (Rang über alle Modelle)."""
    models = list(frames)
    first = frames[models[0]]
    all_roses = {model: frames[model].roses(mode, shift, step, style.fourier) for model in models}
    best: dict[int, int] = {}
    for model in models:
        for rank, sender in enumerate(frames[model].top(all_roses[model], style)):
            best[sender] = min(best.get(sender, rank), rank)
    order = sorted(best, key=lambda sender: (best[sender], first.distance[sender]))[:style.top]
    if not order:
        raise SystemExit("Keine Rose über der Messgrenze")
    label, plus, minus, half = AXES[mode]
    fig, axes = plt.subplots(len(models), len(order), subplot_kw={"projection": "polar"},
                             figsize=(2.5 * len(order), 3.4 * len(models) + 0.8), squeeze=False)
    fig.patch.set_facecolor(style.flaeche)
    for column, sender in enumerate(order):
        top = 1.12 * max(max(all_roses[model][sender].peak, all_roses[model][sender].gradient.max())
                         for model in models) * 1000
        for row, model in enumerate(models):
            ax, rose = axes[row, column], all_roses[model][sender]
            psi = wrap(rose.theta - rose.axis)
            sort = np.argsort(psi)
            ax.set_facecolor(style.flaeche)
            ax.set_theta_zero_location("N")
            ax.set_ylim(0, max(top, 1e-6))
            if style.zeige_haelfte:
                ax.fill_between(np.linspace(-np.pi / 2, np.pi / 2, 100), 0, top, color=style.haelfte, alpha=0.45, lw=0)
            if style.zeige_gradient:
                ax.plot(psi[sort], rose.gradient[sort] * 1000, color=style.orange, lw=1.2, ls=(0, (4, 3)))
            ax.plot(psi[sort], rose.r[sort] * 1000, color=style.blau, lw=1.6)
            if style.zeige_messpunkte:
                ax.scatter(wrap(rose.theta_measured - rose.axis), rose.r_measured * 1000, s=9, color=style.blau,
                           edgecolor=style.flaeche, linewidth=0.6, zorder=5)
            arrows = [(rose.plus, style.blau, "-"), (rose.minus, style.blau, "-")]
            if style.zeige_gradient:
                theta, strength = rose.gradient_arrow
                arrows += [((theta, strength), style.orange, "--"), ((theta + np.pi, strength), style.orange, "--")]
            for (theta, strength), color, line in arrows:
                ax.annotate("", xy=(wrap(theta - rose.axis), strength * 1000), xytext=(0, 0),
                            arrowprops=dict(arrowstyle="-|>", color=color, lw=1.3, ls=line, mutation_scale=9))
            ax.set_xticks(np.radians([0, 90, 180, 270]))
            ax.set_xticklabels([plus, "", minus, ""], fontsize=6.5, color=style.gedaempft)
            ax.tick_params(axis="y", labelsize=5.5, colors=style.gedaempft)
            ax.grid(color=style.gitter, lw=0.5)
            ax.spines["polar"].set_color(style.gitter)
            counted = frames[model].counts(sender, shift, rose, style)
            head = f"#{first.sender_ids[sender]}, {de(first.distance[sender], 2)} m\n" if row == 0 else ""
            ax.set_title(f"{head}{plus} {mm(rose.plus[1])} mm, {rose.angle('plus'):.0f}° · "
                         f"{minus} {mm(rose.minus[1])} mm, {rose.angle('minus'):.0f}°\n"
                         f"Gradient {mm(rose.gradient_arrow[1])} mm · A {de(rose.line_ratio, 2)}"
                         f"{'' if counted else ' · zählt nicht'}", fontsize=6.5, color=style.tinte, pad=6)
    for row, model in enumerate(models):
        axes[row, 0].set_ylabel(LABELS.get(model, model), fontsize=8, labelpad=26, color=style.tinte)
    seconds = (first.index - start) * DT_S
    fig.suptitle(f"Nachbarrosen von Zielperson {int(first.ids[first.target])}, Szene {first.index} (t = {de(seconds, 1)} s), "
                 f"Schub {de(shift * 100, 0)} cm, Antwort bei t+{step}: Radius in mm, oben = {plus} ({label}); "
                 f"blau Fourier-Fit der Schübe, orange gestrichelt Gradient", fontsize=9, color=style.tinte, y=0.998)
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=2.5)
    return fig


def figure_image(fig, style: Stil) -> Image.Image:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=style.dpi, facecolor=style.flaeche)
    plt.close(fig)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def save_gif(images: list[Image.Image], path: Path, style: Stil) -> None:
    """GIF mit einer gemeinsamen Farbtafel (aus dem ersten Bild), damit die Farben nicht flackern."""
    size = images[0].size
    images = [image if image.size == size else image.resize(size) for image in images]
    palette = images[0].quantize(colors=192, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    frames = [palette] + [image.quantize(palette=palette, dither=Image.Dither.NONE) for image in images[1:]]
    duration = [int(1000 / style.fps)] * len(frames)
    duration[0] = max(duration[0], int(1000 * style.start_halten_s))
    duration[-1] = max(duration[-1], int(1000 * style.ende_halten_s))
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=duration, loop=0, optimize=True)


def write_numbers(run: dict[str, dict[int, Frame]], mode: str, step: int, style: Stil, path: Path, start: int):
    """Alle Personen und Pfeile als Tabelle (mit Rang des Einflusses); dazu eine Übersicht über die Rosen."""
    fields = ["modell", "szene", "t_s", "person", "abstand_m", "h6", "schub_cm", "einfluss_rang", "rose", "zaehlt",
              "staerke_mm", "plus_mm", "plus_grad", "minus_mm", "minus_grad", "gradient_mm", "gradient_grad",
              "trifft_plus", "trifft_minus", "A_linie", "weglassen_mm", "maximum_messpunkte_mm"]
    rows, overview = [], []
    for model, frames in run.items():
        first = next(iter(frames.values()))
        for shift in first.shifts:
            collected = []
            for index, frame in frames.items():
                roses = frame.roses(mode, float(shift), step, style.fourier)
                chosen = frame.top(roses, style)
                values = np.array([rose.strength(style.auswahl) for rose in roses])
                rank = np.empty(len(roses), dtype=int)
                rank[np.argsort(-values, kind="stable")] = np.arange(1, len(roses) + 1)
                for sender, rose in enumerate(roses):
                    counted = frame.counts(sender, float(shift), rose, style)
                    gradient_angle = float(abs(np.degrees(wrap(rose.gradient_arrow[0] - rose.axis))))
                    rows.append([model, index, de((index - start) * DT_S, 1), int(frame.sender_ids[sender]),
                                 round(float(frame.distance[sender]), 3), int(frame.h6[sender]),
                                 round(float(shift) * 100, 1), int(rank[sender]), int(sender in chosen), int(counted),
                                 round(rose.peak * 1000, 4), round(rose.plus[1] * 1000, 4), round(rose.angle("plus"), 1),
                                 round(rose.minus[1] * 1000, 4), round(rose.angle("minus"), 1),
                                 round(rose.gradient_arrow[1] * 1000, 4), round(gradient_angle, 1),
                                 int(rose.hits("plus")), int(rose.hits("minus")), round(rose.line_ratio, 4),
                                 round(rose.removal * 1000, 4), round(float(rose.r_measured.max()) * 1000, 4)])
                    if counted and sender in chosen:
                        collected.append(rose)
            if collected:
                overview.append((model, float(shift), len(collected), np.median([r.line_ratio for r in collected]),
                                 np.mean([r.hits("plus") for r in collected]), np.mean([r.hits("minus") for r in collected]),
                                 np.median([r.angle("minus") for r in collected]),
                                 np.median([r.ratio("plus") for r in collected])))
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter=";")
        writer.writerow(fields)
        writer.writerows(rows)
    return overview


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Nachbarrosen zeichnen (aus rose_scene_run.py).")
    parser.add_argument("ordner", help="Ausgabeordner von rose_scene_run.py")
    parser.add_argument("--modelle", nargs="+", help="Reihenfolge und Auswahl (Standard: alle vorhandenen)")
    parser.add_argument("--achse", choices=sorted(AXES), default="linie")
    parser.add_argument("--weite", type=float, default=0.3, help="Schubweite in m für Bild und Zeit-GIF")
    parser.add_argument("--schritt", type=int, default=1, help="Vorhersageschritt der Antwort (1 = t+1, 12 = t+12)")
    parser.add_argument("--massstab", choices=("gemeinsam", "je_meter", "einzeln"))
    parser.add_argument("--groesse", choices=("wurzel", "linear"), default=STIL.groesse, help="Rosengröße")
    parser.add_argument("--bezug-mm", type=float, help="Bezugsstärke der Rosengröße (Standard: Median, gerundet)")
    parser.add_argument("--top", type=int, default=STIL.top, help="so viele Personen bekommen eine Rose")
    parser.add_argument("--auswahl", choices=sorted(CRITERIA), default=STIL.auswahl, help="wonach die Rosen gewählt werden")
    parser.add_argument("--kamera", choices=("gang", "folgen", "fest"), default=STIL.kamera)
    parser.add_argument("--fps", type=float, default=STIL.fps, help="Bilder je Sekunde im GIF")
    parser.add_argument("--bild", type=int, help="Szene für ein Einzelbild")
    parser.add_argument("--gif", action="store_true", help="GIF über alle Szenen")
    parser.add_argument("--gif-weiten", type=int, help="GIF über die Schubweiten für diese Szene")
    parser.add_argument("--einzeln", type=int, help="die Rosen dieser Szene als Polarbilder")
    parser.add_argument("--zahlen", action="store_true",
                        help="CSV aller Pfeile mit Maximum der Fourier-Kurve (staerke_mm) und maximum_messpunkte_mm")
    parser.add_argument("--messpunkte", action="store_true", help="die gemessenen Richtungen als Punkte zeigen")
    parser.add_argument("--gewicht", action="store_true",
                        help="mit --nur-pfeile: Gewicht/Attention als grüne Linie N→Z und Rang (Beispielbild)")
    parser.add_argument("--nur-pfeile", action="store_true",
                        help="Szenenbild und GIFs: statt der Rosen nur die Pfeile aus Kennzahl (b), gültige Richtungen")
    parser.add_argument("--ganze-zukunft", action="store_true",
                        help="mit --nur-pfeile: Zukunft von Z über alle 12 Schritte statt nur bis zum Messpunkt")
    parser.add_argument("--ziel", help="Ausgabeordner der Bilder (Standard: <ordner>/bilder)")
    args = parser.parse_args(argv)
    folder = Path(args.ordner)
    stamp, run = load_run(folder, args.modelle)
    style = replace(STIL, zeige_messpunkte=args.messpunkte, groesse=args.groesse, bezug_mm=args.bezug_mm, top=args.top,
                    auswahl=args.auswahl, kamera=args.kamera, fps=args.fps, nur_pfeile=args.nur_pfeile,
                    zeige_gewicht=args.gewicht, nur_messpunkt=args.nur_pfeile and not args.ganze_zukunft)
    output = Path(args.ziel) if args.ziel else folder / "bilder"
    output.mkdir(parents=True, exist_ok=True)
    indices = sorted(next(iter(run.values())))
    start = int(stamp["von"])
    tag = f"{args.achse}_{int(round(args.weite * 100))}cm_t{args.schritt}"
    arrows = ("_pfeile" + ("_gewicht" if style.zeige_gewicht else "")) if style.nur_pfeile else ""  # nur Szenenbild/GIFs
    all_frames = [frame for frames in run.values() for frame in frames.values()]
    view = {"gang": lambda: view_corridor(all_frames[0], style), "fest": lambda: view_of(all_frames, style),
            "folgen": lambda: None}[style.kamera]()
    done = []
    if args.bild is not None or args.gif:
        scale_mode = args.massstab or "gemeinsam"
        reference = reference_strength(run, indices, args.achse, [args.weite], args.schritt, scale_mode, style)
        print(f"Bezugsstärke der {'Pfeile' if style.nur_pfeile else 'Rosen'}: {mm(reference)} mm "
              f"({'Länge' if style.nur_pfeile else 'Radius'} {de(style.masse()[0], 2)} m)")
        if args.bild is not None:
            fig = scene_figure({model: run[model][args.bild] for model in run}, args.achse, args.weite, args.schritt,
                               scale_mode, reference, view, style, start, stamp)
            path = output / f"szene_{args.bild:04d}_{tag}{arrows}.png"
            fig.savefig(path, dpi=style.dpi * 1.4, facecolor=style.flaeche)
            plt.close(fig)
            done.append(path)
        if args.gif:
            images = [figure_image(scene_figure({model: run[model][index] for model in run}, args.achse, args.weite,
                                                args.schritt, scale_mode, reference, view, style, start, stamp), style)
                      for index in indices]
            path = output / f"zeit_{tag}{arrows}.gif"
            save_gif(images, path, style)
            done.append(path)
    if args.gif_weiten is not None:
        scale_mode = args.massstab or "je_meter"
        shifts = [float(value) for value in next(iter(run.values()))[args.gif_weiten].shifts]
        reference = reference_strength(run, [args.gif_weiten], args.achse, shifts, args.schritt, scale_mode, style,
                                       select_shift=args.weite)
        images = [figure_image(scene_figure({model: run[model][args.gif_weiten] for model in run}, args.achse, shift,
                                            args.schritt, scale_mode, reference, view, style, start, stamp,
                                            " · Größe je Meter Schub" if scale_mode == "je_meter" else "",
                                            select_shift=args.weite), style)
                  for shift in shifts]
        path = output / f"weiten_szene_{args.gif_weiten:04d}_{args.achse}_t{args.schritt}{arrows}.gif"
        save_gif(images, path, replace(style, fps=min(style.fps, 0.8)))
        done.append(path)
    if args.einzeln is not None:
        fig = polar_figure({model: run[model][args.einzeln] for model in run}, args.achse, args.weite, args.schritt,
                           style, start)
        path = output / f"einzeln_szene_{args.einzeln:04d}_{tag}.png"
        fig.savefig(path, dpi=style.dpi * 1.3, facecolor=style.flaeche)
        plt.close(fig)
        done.append(path)
    if args.zahlen:
        path = output / f"zahlen_{args.achse}_t{args.schritt}.csv"
        overview = write_numbers(run, args.achse, args.schritt, style, path, start)
        done.append(path)
        plus, minus = AXES[args.achse][1:3]
        print(f"Übersicht über {len(indices)} Szenen, gezeichnete Rosen über Messgrenze und Mindestabstand. "
              "staerke_mm ist das Maximum der Fourier-Kurve.")
        print(f"  {'Modell':22s} {'Schub':>6s} {'Rosen':>5s} {'A Median':>8s} {'trifft ' + plus:>14s} "
              f"{'trifft ' + minus:>14s} {minus + '-Winkel':>14s} {plus + ' ÷ Grad.':>14s}")
        for model, shift, count, ratio, hit_plus, hit_minus, angle, strength in overview:
            print(f"  {LABELS.get(model, model):22s} {shift * 100:4.0f}cm {count:5d} {ratio:8.2f} {100 * hit_plus:13.0f}% "
                  f"{100 * hit_minus:13.0f}% {angle:13.0f}° {strength:14.2f}")
    for path in done:
        print(f"geschrieben: {path}")
    if not done:
        parser.print_help()


if __name__ == "__main__":
    main()
