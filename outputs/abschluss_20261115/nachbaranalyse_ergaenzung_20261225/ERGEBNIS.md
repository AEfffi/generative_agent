# Ergänzung zur Nachbaranalyse (25.12.2026, abends)

Nur Validierungssatz, gespeicherte Rosen und ein Lauf mit dem eingefrorenen MoFlow-Student (58 Szenen, alle 24 Richtungen; ein erster Lauf mit vier Richtungen ergab fast dasselbe). Kein Training, test nicht gelesen.
609 Zielpersonen wie in 4.2.4, Verschiebung 10 cm, erster vorhergesagter Schritt, 95-%-Bereiche mit 17 Zeitblöcken.

## 1. Warum verteilt sich die Wirkung bei MoFlow über die ganze Szene, die Attention aber nicht?

Ein Nachbar wirkt im Student auf vier Wegen. Abgelesen wird nur der erste.

| Weg | Reichweite | Anteil an der Reaktion |
|---|---|---:|
| Attention im Decoder (abgelesen) | 4 m | 26,1 % (23,9 bis 28,3) |
| Encoder und Planblock | alle Personen der Szene | 57,3 % (53,7 bis 60,8) |
| Schwerpunkt der Szene und Mittel der Zustände | alle Personen der Szene | 13,1 % (11,5 bis 14,8) |
| über andere Personen, die selbst in der Attention stehen | alle Personen der Szene | 3,4 % (3,0 bis 3,8) |

| Abstand des Nachbarn | Reaktion | Gewicht der Attention | Reaktion läuft davon über die Attention |
|---|---:|---:|---:|
| bis 2 m | 39 % | 81 % | 52 % |
| 2 bis 4 m | 31 % | 19 % | 18 % |
| über 4 m | 29 % | 0 % | 0 % |

- **Die Attention ist personenspezifisch.** Ihr größter Anteil für einen Nachbarn liegt im Median bei 28 %, bei der gesamten Reaktion sind es 12 %.
- **Auf ihrem eigenen Weg passt sie gut:** Deckung 78 % (77 bis 78), gleich verteilte Anteile kämen dort auf 35 %. Mit der gesamten Reaktion sind es 46 %, gleich verteilte Anteile kommen auf 69 %.
- **Bei Social-GRU und Agenten-Policy** gibt es im ersten Schritt nur einen Weg zwischen Personen, die gewichtete Nachricht (`simple_social_step/model.py`, `social_message`;
  `agent_based_pedestrians/model.py`). Darum passen die Paargewichte dort (Deckung 94 und 88 %).
- **Rechenweg:** Je Verschiebung bekommt nur ein Weg die veränderten Werte, alle anderen behalten die Werte ohne Verschiebung. Anteil = Reaktion dieses Wegs in Richtung der gesamten
  Reaktion. Die vier Einzelreaktionen ergeben zusammen fast genau die gesamte Reaktion (Betrag des Rests 0,6 %), und die gesamte Reaktion stimmt auf 3 µm mit der gespeicherten Rose überein.
- **Gegenprobe ohne Projektion:** Die Längen der vier Einzelreaktionen summieren sich auf 158 % der gesamten Reaktion, die Wege heben sich also teilweise auf. Nach Längen aufgeteilt sind es 22, 45, 22
  und 11 %. Encoder und Planblock liegen in beiden Fällen vorn, die genauen Prozentwerte hängen vom Rechenweg ab.
- **Kein ursächlicher Beleg für das Gewicht allein:** Der Weg über die Attention enthält auch den veränderten Plan, den Ort und die Geschwindigkeit des Nachbarn.
- **Grenzen:** eine Diagnose für dieses eine Modell, nur der Student und nur der erste Schritt. Anteile nach Abstand stimmen mit 4.2.4 überein (39, 29 und 81 %).
  Wie sich die 57 % auf Encoder und Planblock aufteilen, ist nicht getrennt.

Der Vorschlag für 4.2.4 und der Abschnitt für den Anhang stehen jetzt in `output/overleaf/kapitel4_ergaenzungen_2026-12-25/`. Erste, überholte Fassung:

> Beim MoFlow-Student läuft nur ein Viertel der Reaktion (26 %) über diese Attention. Der größte Teil (57 %) erreicht die Zielperson schon über Encoder und Planblock, die keine
> Reichweite haben, weitere 13 % über Mittelwerte aller Personen der Szene.

Dateien: `einflusswege.py`, `einflusswege_auswertung.py` (mit `wege_24.npy` aufrufen), `einflusswege_24.json/.txt/.log`. Der erste Lauf mit vier Richtungen liegt in `einflusswege.json/.txt/.log`.

## 2. Unterscheiden sich die Modelle im Sichtfeld?

Gepaart über dieselben Zielpersonen (`sichtfeld_modelle.py`, `sichtfeld_modelle.txt`), Mittelwerte wie im Entwurf zu 4.2.5.

- **Drei Gruppen im Sichtfeld:** Social-GRU und Agenten-Policy (94 und 92 %), MoFlow und Ego-MoFlow (76 bis 78 %), SPDiff (66 %). Jeder Unterschied zwischen den Gruppen ist gesichert,
  auch im 90°-Sektor.
- **Umkreis von 2 m:** Agenten-Policy 86, SPDiff 72, Social-GRU 69, MoFlow und Ego-MoFlow 39 bis 41 %. Auch diese Stufen sind gesichert.
- **Kein gesicherter Unterschied:** Ego-MoFlow gegen Teacher und Student in allen drei Bereichen, Teacher gegen Student im 90°-Sektor und im Umkreis.
